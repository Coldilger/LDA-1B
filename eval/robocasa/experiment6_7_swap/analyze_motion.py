"""Why do real frames without a future hurt (real:0, real:-12)? Reads the
saved records (own and donor action chunk of the same state and noise).

Per decision, separately for the arm (dims 0-13), hand (14-25) and waist
(26-28) dimensions, over the 12 executed steps of the normalised chunk:
  travel   = sum over steps of |a[t+1] - a[t]|   (motion inside the chunk)
  ratio    = travel of the donor chunk / travel of the own chunk (group means)
  along    = projection of (donor - own) at the last step on the own chunk's
             direction a_own[11] - a_own[0], / |that direction|; < 0 = the
             donor makes the chunk shorter along its own direction
  d        = mean L2(donor, own), the share of the group in d^2
Executed travel: the path of the executed (donor) arm chunks per episode, to
compare runs: control's is the same for own (control) and needs no pairing.

    python analyze_motion.py   # markdown; writes motion_summary.json
"""
from __future__ import annotations
import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
REC = HERE.parents[2] / "outputs" / "exp67" / "records"
TAGS = ("control", "own_m2", "own_m1", "own_p1", "own_p2", "bank_same_task", "bank_other_scene",
        "real_m12", "real_0", "real_p4", "real_p16", "real_p48", "real_p96")
GROUPS = {"arm": slice(0, 14), "hand": slice(14, 26), "waist": slice(26, 29)}
K_PHASE = 20  # decisions 0..19 = first third of the 60

def travel(a): return np.abs(np.diff(a, axis=-2)).sum((-2, -1))

out = {}
for t in TAGS:
    rows = {g: [] for g in GROUPS}; ex = {}; early = []
    for d in sorted(REC.glob(f"exp67_{t}_[123]*")):
        for f in sorted(d.glob("episode_*.npz")):
            z = np.load(f, allow_pickle=True); recs = z["records"]
            if len(recs) == 0: continue
            o = np.stack([r["action_own"] for r in recs]); x = np.stack([r["action_donor"] for r in recs])
            g_id = int(f.stem.split("_")[1])
            ex[g_id] = (float(travel(x[..., :14]).sum()), float(travel(x[..., 14:26]).sum()), bool(z["success"]))
            for g, s in GROUPS.items():
                oo, xx = o[..., s], x[..., s]
                dv = oo[:, -1] - oo[:, 0]; n = np.linalg.norm(dv, axis=-1) + 1e-8
                al = ((xx[:, -1] - oo[:, -1]) * dv).sum(-1) / n ** 2
                rows[g].append(np.stack([travel(oo), travel(xx), np.where(n > 0.05, al, np.nan),
                                         ((xx - oo) ** 2).sum(-1).mean(-1),
                                         np.linalg.norm(xx[:, 0] - oo[:, 0], axis=-1)], 1))
    res = {"episodes": len(ex)}
    for g in GROUPS:
        m = np.concatenate(rows[g])
        res[g] = {"travel_own": float(m[:, 0].mean()), "travel_donor": float(m[:, 1].mean()),
                  "ratio": float(m[:, 1].mean() / m[:, 0].mean()), "along": float(np.nanmean(m[:, 2])),
                  "share_d2": float(m[:, 3].mean()), "first_step_d": float(m[:, 4].mean())}
    tot = sum(res[g]["share_d2"] for g in GROUPS) + 1e-12
    for g in GROUPS: res[g]["share_d2"] /= tot
    v = np.array([(a, h, s) for a, h, s in ex.values()], float)
    res["executed_arm_path"] = float(v[:, 0].mean()); res["executed_hand_path"] = float(v[:, 1].mean())
    res["by_episode"] = {str(k): ex[k] for k in sorted(ex)}
    out[t] = res

ctl = out["control"]["by_episode"]
print("| condition | eps | arm travel ratio donor/own | arm 'along' | hand ratio | d^2 share arm / hand / waist | "
      "executed arm path vs control (same scenes) | executed hand path vs control |")
print("|---|---|---|---|---|---|---|---|")
for t, r in out.items():
    c = [s for s in r["by_episode"] if s in ctl]
    ra = np.mean([r["by_episode"][s][0] for s in c]) / np.mean([ctl[s][0] for s in c])
    rh = np.mean([r["by_episode"][s][1] for s in c]) / np.mean([ctl[s][1] for s in c])
    r["path_vs_control"], r["hand_path_vs_control"] = float(ra), float(rh)
    print(f"| `{t}` | {r['episodes']} | {r['arm']['ratio']:.3f} | {r['arm']['along']:+.3f} | {r['hand']['ratio']:.3f} | "
          f"{r['arm']['share_d2']:.2f} / {r['hand']['share_d2']:.2f} / {r['waist']['share_d2']:.2f} | {ra:.3f} | {rh:.3f} |")
for r in out.values(): r.pop("by_episode")
(HERE / "motion_summary.json").write_text(json.dumps(out, indent=1))
