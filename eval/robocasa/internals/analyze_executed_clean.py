"""Executed-dimension action changes, K/V, merger and attention shares of
records_kv-801737.npz WITHOUT the boundary records (2026-12-01). The client makes one
extra server call per episode (gymnasium autoreset, 61 calls), so record i with
i % 61 == 60 is the terminal call and its "next frame" is the reset frame.
The boundaries are checked against the data: the state jump is reported.
    python analyze_executed_clean.py records_kv-801737.npz"""
import sys
import numpy as np
R = list(np.load(sys.argv[1], allow_pickle=True)["records"])
E = (slice(0, 12), slice(0, 29))
print("n", len(R), "keys", sorted(R[0].keys()), "cond", sorted(R[0]["conditions"].keys()))
print("policy cond keys", sorted(R[0]["conditions"]["wm_on"].keys()))
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
P = [r["conditions"]["policy"]["action"][E] for r in R]
jump = np.array([rel(P[i + 1], P[i]) for i in range(len(P) - 1)])
print("mean consecutive change at i%61==59/60/0:", [round(float(jump[[i for i in range(len(jump)) if i % 61 == m]].mean()), 3) for m in (58, 59, 60, 0, 1)], "elsewhere median", round(float(np.median(jump)), 4))
keep = [i for i in range(len(R)) if i % 61 != 60]
print("kept", len(keep), "of", len(R))
c = [jump[i] for i in range(len(jump)) if i % 61 not in (59, 60)]
print("consecutive decisions: median %.2f%% mean %.1f%%" % (100 * np.median(c), 100 * np.mean(c)))
print("| condition | n | mean | median | p90 | p99 | max | >5% of decisions | K | V | next-obs share merger | next tok change | reg/obs/act |")
for n in ("wm_on", "real0", "oracle", "zero", "noise", "shuffle"):
    idx = [i for i in keep if n in R[i]["conditions"]]
    x = np.array([rel(R[i]["conditions"][n]["action"][E], P[i]) for i in idx])
    C = [R[i]["conditions"][n] for i in idx]
    m = lambda f: float(np.mean([f(q) for q in C]))
    at = np.mean([np.mean([[q["mass_reg"], q["mass_obs"], q["mass_act"]] for q in q0["attn"]], 0) for q0 in C], 0)
    print(f"| {n} | {len(x)} | {100*x.mean():.2f}% | {100*np.median(x):.2f}% | {100*np.percentile(x,90):.2f}% | {100*np.percentile(x,99):.1f}% | {100*x.max():.1f}% | {(x>.05).sum()} | "
          f"{m(lambda q:q['kv_rel_to_wm_on']['k']):.3f} | {m(lambda q:q['kv_rel_to_wm_on']['v']):.3f} | {m(lambda q:q['merger']['next_share']):.3f} | {m(lambda q:q['next_rel_to_wm_on']):.3f} | " + " / ".join(f"{z:.3f}" for z in at) + " |")
p = [R[i]["conditions"]["policy"] for i in keep]
print("policy merger share", np.mean([q["merger"]["next_share"] for q in p]).round(3), "K/V", np.mean([[q["kv_rel_to_wm_on"]["k"], q["kv_rel_to_wm_on"]["v"]] for q in p], 0).round(3))
print("nan any:", any(not np.isfinite(r["conditions"][n]["action"]).all() for r in R for n in r["conditions"]))
for k in sorted(R[0].keys()):
    v = R[0][k]
    if not isinstance(v, dict): print("field", k, type(v).__name__, (np.shape(v) if hasattr(v, "shape") else v if not isinstance(v, (list, str)) else str(v)[:80]))
print("merger keys", sorted(p[0]["merger"].keys()), "next stats", {k: (v if np.isscalar(v) else np.shape(v)) for k, v in p[0].items() if k not in ("action", "attn")})
w = [R[i]["conditions"]["wm_on"] for i in keep]
for k in w[0]:
    if k not in ("action", "attn", "merger", "kv_rel_to_wm_on") and np.isscalar(w[0][k]):
        print("wm_on", k, round(float(np.mean([q[k] for q in w])), 4))
for k in ("cos_wm_vs_oracle", "cos_wm_vs_curr", "cos_oracle_vs_curr", "rel_l2_wm_vs_oracle"):
    print(k, "mean", round(float(np.mean([R[i][k] for i in keep])), 3), "median", round(float(np.median([R[i][k] for i in keep])), 3))
