"""Relative L2 change of the executed action (12 steps x 29 dims) between the
donor and the own forecast on the same state and noise, in F1-VLA's definition
(|a_donor - a_own| / |a_own| per decision, then mean over decisions), from the
Exp 6-7 records (9000 decisions per condition; mode = world model on).
Reseed = own forecast with another sampling seed.   python analyze_rel_action.py"""
import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
REC = HERE.parents[2] / "outputs" / "exp67" / "records"
out = {}
print("| condition | n | mean | median | p90 | p99 | max | reseed mean | token change donor (mean) |\n|---|---|---|---|---|---|---|---|---|")
for t in ("control", "own_m1", "own_p1", "bank_same_task", "bank_other_scene", "real_m12", "real_0", "real_p4", "real_p16", "real_p48", "real_p96"):
    x, s, f = [], [], []
    for d in sorted(REC.glob(f"exp67_{t}_[123]*")):
        for p in sorted(d.glob("episode_*.npz")):
            for r in np.load(p, allow_pickle=True)["records"]:
                n = np.linalg.norm(r["action_own"]) + 1e-8
                x.append(np.linalg.norm(r["action_donor"] - r["action_own"]) / n)
                s.append(np.linalg.norm(r["action_own2"] - r["action_own"]) / n); f.append(r["fc_rel_donor"])
    x, s = 100 * np.array(x), 100 * np.array(s)
    out[t] = dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)), p90=float(np.percentile(x, 90)), p99=float(np.percentile(x, 99)), max=float(x.max()), reseed=float(s.mean()), tok=float(np.mean(f)))
    o = out[t]
    print(f"| {t} | {o['n']} | {o['mean']:.2f}% | {o['median']:.2f}% | {o['p90']:.2f}% | {o['p99']:.2f}% | {o['max']:.1f}% | {o['reseed']:.2f}% | {o['tok']:.2f} |")
(HERE / "rel_action_summary.json").write_text(json.dumps(out, indent=1))
