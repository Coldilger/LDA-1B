"""Experiments 6-7 (LDA-1B, RoboCasa): graded and horizon-shifted forecast
replacement, world model on (README.md).

1. Closed loop. Each condition's episodes are paired by scene seed with
   `control` (own forecast fed back through the same hook, same seeds);
   stratified bootstrap over the three scene sets, exact McNemar, Holm over
   the conditions. Checks: `control` vs Experiment 1's `wm_on` (same mode,
   no fixed seeds); Experiment 8's cell AB (`cflABcan`, forecast generated
   under another task in the same scene) is listed as the "same scene,
   other task" row, paired with `control` as well.
2. Single decision. d(donor, own) = mean over the 12 executed steps of the
   L2 distance (29 used dimensions, normalised) between the action from the
   donor and from the own forecast, same action noise; floor d(own2, own)
   with a second own forecast (another seed). Per-episode means, then mean
   over episodes with a bootstrap CI (episodes resampled within scene set)
   of donor - floor. Also the relative change of the next-observation
   tokens (donor vs own; reseeded vs own) and the share of fallbacks.

    python analyze_exp67.py [--prefix exp67]   # markdown; writes exp67_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from collections import defaultdict

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
EPISODES = HERE.parent / "closed_loop" / "episodes"
RECORDS = HERE.parents[2] / "outputs" / "exp67" / "records"

CONDS = {  # tag -> (label, advisor's point)
    "own_m2": ("own forecast, 2 decisions earlier", "6"),
    "own_m1": ("own forecast, 1 decision earlier", "6"),
    "own_p1": ("own forecast, 1 decision later (lookahead)", "6"),
    "own_p2": ("own forecast, 2 decisions later (lookahead)", "6"),
    "bank_same_task": ("same task, another scene of the set", "1"),
    "EXP8_AB": ("same scene, another task (Experiment 8, AB)", "1"),
    "bank_other_scene": ("other scene and task (milk to microwave)", "1"),
    "real_m12": ("real frame t-12 (previous decision)", "6"),
    "real_0": ("real frame t (now)", "6"),
    "real_p4": ("real frame t+4", "6"),
    "real_p16": ("real frame t+16 (trained horizon, oracle)", "6"),
    "real_p48": ("real frame t+48", "6"),
    "real_p96": ("real frame t+96", "6"),
}


def outcomes(label: str) -> dict[int, bool]:
    out = {}
    for f in sorted(EPISODES.glob(f"{label}_[0-9]*.txt")):
        for line in f.read_text().split("\n"):
            if line.strip():
                _, seed, ok = line.split()
                out[int(seed)] = ok == "1"
    return out


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def boot(keys, vals, n_boot=10000, seed=0):
    strata = np.array([k // 1000 for k in keys])
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    rng = np.random.default_rng(seed)
    bs = [vals[np.concatenate([rng.choice(g, len(g)) for g in groups])].mean() for _ in range(n_boot)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired(base: dict, cond: dict):
    seeds = sorted(set(base) & set(cond))
    if not seeds:
        return None
    x = np.array([base[s] for s in seeds], float)
    y = np.array([cond[s] for s in seeds], float)
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return {"n": len(seeds), "base": int(x.sum()), "cond": int(y.sum()), "diff": float(y.mean() - x.mean()),
            "ci": boot(seeds, y - x), "p": mcnemar(b, c), "lost": b, "gained": c,
            "only_in_one": len(set(base) ^ set(cond))}


def holm(ps):
    order, out, run = sorted(ps, key=ps.get), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = run
    return out


def decisions(label: str):
    eps = {}
    for d in sorted(RECORDS.glob(f"{label}_[0-9]*")):
        for f in sorted(d.glob("episode_*.npz")):
            recs = np.load(f, allow_pickle=True)["records"]
            if len(recs) == 0:
                continue
            row = np.array([[r["d_donor"], r["d_floor"], r["fc_rel_donor"], r["fc_rel_seed"], r["fallback"],
                             r["seconds"]] for r in recs], float)
            eps[int(f.stem.split("_")[1])] = row.mean(0).tolist() + [len(recs)]
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="exp67")
    a = ap.parse_args()
    lab = lambda t: "cflABcan" if t == "EXP8_AB" else f"{a.prefix}_{t}"
    control = outcomes(lab("control"))
    summary = {"prefix": a.prefix, "closed_loop": {}, "single_decision": {}}
    r = paired(outcomes("wm_on"), control)
    summary["control_vs_wm_on"] = r
    if r:
        print(f"Check: wm_on {r['base']}/{r['n']} vs control {r['cond']}/{r['n']}, {100 * r['diff']:+.1f} pp "
              f"[{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}], p = {r['p']:.3g}\n")
    reps = {t: paired(control, outcomes(lab(t))) for t in CONDS}
    reps = {t: v for t, v in reps.items() if v}
    adj = holm({t: v["p"] for t, v in reps.items()})
    print("## Closed loop, paired with `control`\n")
    print("| condition | point | n | control | condition | diff [95% CI] | McNemar p | Holm p | lost / gained |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t, (name, pt) in CONDS.items():
        if t not in reps:
            print(f"| `{t}` {name} | {pt} | — | | | pending | | | |")
            continue
        v = reps[t]
        print(f"| `{t}` {name} | {pt} | {v['n']} | {v['base']} | {v['cond']} | {100 * v['diff']:+.1f} pp "
              f"[{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] | {v['p']:.3g} | {adj[t]:.3g} | "
              f"{v['lost']} / {v['gained']} |")
        summary["closed_loop"][t] = v | {"holm_p": adj[t]}

    print("\n## Single decision (same state, same action noise)\n")
    print("| condition | episodes | decisions | d(donor, own) | floor d(own2, own) | donor − floor [95% CI] | "
          "token change donor / reseed | fallback | s / decision |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in ("control",) + tuple(k for k in CONDS if k != "EXP8_AB"):
        eps = decisions(lab(t))
        if not eps:
            continue
        keys = sorted(eps)
        m = np.array([eps[k] for k in keys])
        diff = m[:, 0] - m[:, 1]
        lo, hi = boot(keys, diff)
        s = {"episodes": len(keys), "decisions": int(m[:, 6].sum()), "d_donor": float(m[:, 0].mean()),
             "d_floor": float(m[:, 1].mean()), "diff": float(diff.mean()), "diff_ci": (lo, hi),
             "fc_rel_donor": float(m[:, 2].mean()), "fc_rel_seed": float(m[:, 3].mean()),
             "fallback": float(np.average(m[:, 4], weights=m[:, 6])), "seconds": float(np.average(m[:, 5], weights=m[:, 6]))}
        summary["single_decision"][t] = s
        print(f"| `{t}` | {s['episodes']} | {s['decisions']} | {s['d_donor']:.4f} | {s['d_floor']:.4f} | "
              f"{s['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {s['fc_rel_donor']:.2f} / {s['fc_rel_seed']:.2f} | "
              f"{100 * s['fallback']:.1f}% | {s['seconds']:.2f} |")
    (HERE / f"{a.prefix}_summary.json").write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
