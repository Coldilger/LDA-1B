"""Advisor's point 10 for LDA-1B: does the forecast's effect (Experiment 1,
authors' policy without forecast vs. world-model-on) depend on task type?

Six trained RoboCasa GR1 tasks, two types (thesis Section 4.5):
  place-and-close (pick, place, then close a door/drawer: two checked
  subgoals with sustained contact): CupToDrawer, PotatoToMicrowave,
  BottleToCabinet;
  pick-and-place (one subgoal): PlateToBowl, TrayToPot, CuttingboardToBasket.
CupToDrawer reuses Experiment 1's 150 pairs (episodes/baseline_*,
episodes/wm_on_*); the other five tasks have 50 pairs each (scene seeds
1000-1049, episodes/t10<task>_{baseline,wm_on}_1000.txt).

Episodes are paired by (task, scene seed). Per task: Wilson CIs, paired
difference with a bootstrap stratified by seed base, exact McNemar, Holm
over the six tasks. Per type: pooled paired difference (bootstrap
stratified by task and seed base) and exact McNemar on pooled pairs.
Type-level differences weight each task equally (mean of per-task
differences). Interaction: (place-and-close diff) - (pick-and-place diff)
with a bootstrap CI over episodes; tasks are fixed, so it says nothing about
other tasks of the same type.

    python analyze_point10.py [--boot 10000]
"""

import argparse
import json
import pathlib

import numpy as np

from paired_stats_robocasa import load, mcnemar_exact, wilson

HERE = pathlib.Path(__file__).resolve().parent

TASKS = [  # (name, env task, type, baseline label, wm_on label)
    ("CupToDrawer", "PnPCupToDrawerClose", "place-and-close", "baseline", "wm_on"),
    ("PotatoToMicrowave", "PnPPotatoToMicrowaveClose", "place-and-close",
     "t10potato_baseline", "t10potato_wm_on"),
    ("BottleToCabinet", "PnPBottleToCabinetClose", "place-and-close",
     "t10bottle_baseline", "t10bottle_wm_on"),
    ("PlateToBowl", "PosttrainPnPNovelFromPlateToBowlSplitA", "pick-and-place",
     "t10platebowl_baseline", "t10platebowl_wm_on"),
    ("TrayToPot", "PosttrainPnPNovelFromTrayToPotSplitA", "pick-and-place",
     "t10traypot_baseline", "t10traypot_wm_on"),
    ("CuttingboardToBasket", "PosttrainPnPNovelFromCuttingboardToBasketSplitA",
     "pick-and-place", "t10boardbasket_baseline", "t10boardbasket_wm_on"),
]


def holm(ps):
    order = np.argsort(ps)
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def boot_diff(x, y, strata, rng, n_boot):
    groups = [np.flatnonzero(strata == g) for g in np.unique(strata)]
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        d[b] = y[i].mean() - x[i].mean()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    rows, data = [], {}
    for name, env, typ, lb, lc in TASKS:
        base, cond = load(lb), load(lc)
        seeds = sorted(set(base) & set(cond))
        assert len(set(base) ^ set(cond)) == 0, name
        x = np.array([base[s][1] for s in seeds], float)
        y = np.array([cond[s][1] for s in seeds], float)
        strata = np.array([f"{name}/{base[s][0]}" for s in seeds])
        data[name] = (typ, x, y, strata)
        d = boot_diff(x, y, strata, rng, a.boot)
        b = int(((x == 1) & (y == 0)).sum())
        c = int(((x == 0) & (y == 1)).sum())
        rows.append(dict(task=name, env=env, type=typ, n=len(seeds),
                         baseline=int(x.sum()), wm_on=int(y.sum()),
                         diff_pp=100 * (y.mean() - x.mean()),
                         ci_pp=[100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)],
                         baseline_only=b, wm_on_only=c, p=mcnemar_exact(b, c)))
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = ph

    print("| task | type | n | no forecast | forecast on | paired diff [95% CI] | discordant (no-fc only / fc only) | McNemar p | Holm p |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['task']} | {r['type']} | {r['n']} | {r['baseline']}/{r['n']} = {100 * r['baseline'] / r['n']:.0f}% "
              f"| {r['wm_on']}/{r['n']} = {100 * r['wm_on'] / r['n']:.0f}% "
              f"| {r['diff_pp']:+.1f} pp [{r['ci_pp'][0]:+.1f}, {r['ci_pp'][1]:+.1f}] "
              f"| {r['baseline_only']} / {r['wm_on_only']} | {r['p']:.3f} | {r['p_holm']:.3f} |")

    types, boots = {}, {}
    for typ in ("place-and-close", "pick-and-place"):
        parts = [v for v in data.values() if v[0] == typ]
        x = np.concatenate([p[1] for p in parts])
        y = np.concatenate([p[2] for p in parts])
        s = np.concatenate([p[3] for p in parts])
        # each task weighted equally: mean of per-task differences
        tasks = [p for p in parts]
        diff_eq = float(np.mean([p[2].mean() - p[1].mean() for p in tasks]))
        dboot = np.mean([boot_diff(p[1], p[2], p[3], rng, a.boot) for p in tasks], axis=0)
        boots[typ] = dboot
        b = int(((x == 1) & (y == 0)).sum())
        c = int(((x == 0) & (y == 1)).sum())
        lo0, hi0 = wilson(int(x.sum()), len(x))
        lo1, hi1 = wilson(int(y.sum()), len(y))
        types[typ] = dict(n=len(x), baseline=int(x.sum()), wm_on=int(y.sum()),
                          baseline_wilson=[100 * lo0, 100 * hi0], wm_on_wilson=[100 * lo1, 100 * hi1],
                          pooled_diff_pp=100 * (y.mean() - x.mean()),
                          task_mean_diff_pp=100 * diff_eq,
                          task_mean_ci_pp=[100 * np.percentile(dboot, 2.5), 100 * np.percentile(dboot, 97.5)],
                          baseline_only=b, wm_on_only=c, p=mcnemar_exact(b, c))
    print("\n| type | tasks | pairs | no forecast | forecast on | paired diff, task-weighted [95% CI] | discordant | McNemar p (pooled) |")
    print("|---|---|---|---|---|---|---|---|")
    for typ, t in types.items():
        print(f"| {typ} | 3 | {t['n']} | {t['baseline']}/{t['n']} = {100 * t['baseline'] / t['n']:.1f}% "
              f"| {t['wm_on']}/{t['n']} = {100 * t['wm_on'] / t['n']:.1f}% "
              f"| {t['task_mean_diff_pp']:+.1f} pp [{t['task_mean_ci_pp'][0]:+.1f}, {t['task_mean_ci_pp'][1]:+.1f}] "
              f"| {t['baseline_only']} / {t['wm_on_only']} | {t['p']:.3f} |")
    inter = boots["place-and-close"] - boots["pick-and-place"]
    inter_pt = types["place-and-close"]["task_mean_diff_pp"] - types["pick-and-place"]["task_mean_diff_pp"]
    ci = [100 * np.percentile(inter, 2.5), 100 * np.percentile(inter, 97.5)]
    p_boot = min(1.0, 2 * min((inter <= 0).mean(), (inter >= 0).mean()))
    print(f"\ninteraction (place-and-close effect - pick-and-place effect): {inter_pt:+.1f} pp "
          f"[bootstrap 95%: {ci[0]:+.1f}, {ci[1]:+.1f}], two-sided bootstrap p = {p_boot:.3f}")

    json.dump(dict(tasks=rows, types=types,
                   interaction=dict(diff_pp=inter_pt, ci_pp=ci, p_boot=p_boot)),
              open(HERE / "point10_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
