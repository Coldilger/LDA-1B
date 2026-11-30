"""Corrects analyze_internals.py's action numbers (2026-12-01). The action
head outputs 16 steps x 138 dimensions; RoboCasa uses the first 29 dimensions
(model2robocasa_interface: arms 14, hands 12, waist 3) and executes 12 steps.
The other 109 dimensions are padding: they keep the initial noise, which is
the same for all conditions of a decision (same seed) and different between
decisions. Including them divides every relative change by a norm made mostly
of noise, and makes the "consecutive decisions" reference (133%) mostly the
distance between two noise draws.

    python analyze_executed.py records-745580.npz"""
import sys
import numpy as np
R = list(np.load(sys.argv[1], allow_pickle=True)["records"])
E = (slice(0, 12), slice(0, 29))
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))
P = [r["conditions"]["policy"]["action"] for r in R]
print("padding check: policy vs wm_on on dims 29:138, max |diff| per decision, max:",
      max(np.abs(r["conditions"]["wm_on"]["action"][:, 29:] - p[:, 29:]).max() for r, p in zip(R, P)),
      "| std of dims 29: over decisions", float(np.std([p[:, 29:] for p in P])))
print("share of the squared norm in dims 29:138:", np.mean([(p[:, 29:] ** 2).sum() / (p ** 2).sum() for p in P]).round(3))
print("\n| condition | n | mean | median | p90 | max | vs wm_on mean | all-dims mean (old metric) |\n|---|---|---|---|---|---|---|---|")
for n in ("wm_on", "real0", "oracle", "zero", "noise", "shuffle", "curr_zero", "curr_noise", "curr_stale", "curr_other", "img_stale", "img_other"):
    x, y, o = [], [], []
    for r, p in zip(R, P):
        if n in r["conditions"]:
            a = r["conditions"][n]["action"]; x.append(rel(a[E], p[E])); o.append(rel(a, p))
            y.append(rel(a[E], r["conditions"]["wm_on"]["action"][E]))
    if not x:
        continue
    print(f"| {n} | {len(x)} | {100*np.mean(x):.2f}% | {100*np.median(x):.2f}% | {100*np.percentile(x, 90):.2f}% | {100*np.max(x):.1f}% | {100*np.mean(y):.2f}% | {100*np.mean(o):.2f}% |")
for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 60)):
    idx = [i for i in range(len(R)) if lo <= i % 60 < hi]
    print(f"decisions {lo}-{hi-1}:", " ".join(f"{n} {100*np.mean([rel(R[i]['conditions'][n]['action'][E], P[i][E]) for i in idx if n in R[i]['conditions']] or [np.nan]):.2f}%" for n in ("wm_on", "oracle", "curr_zero", "img_stale", "img_other")))
c = [rel(P[i + 1][E], P[i][E]) for i in range(len(P) - 1) if (i + 1) % 60]
cf = [rel(P[i + 1], P[i]) for i in range(len(P) - 1) if (i + 1) % 60]
print("consecutive decisions, executed dims: median", round(100 * float(np.median(c)), 1), "% mean", round(100 * float(np.mean(c)), 1), "% | all dims median", round(100 * float(np.median(cf)), 1), "%")

if "kv_rel_to_wm_on" in R[0]["conditions"]["policy"]:
    print("\n| condition | keys change vs wm_on | values change vs wm_on | next-obs tokens change vs wm_on | next-obs share of merger output | attention reg / obs / action stream |\n|---|---|---|---|---|---|")
    for n in ("wm_on", "policy", "real0", "oracle", "zero", "noise", "shuffle"):
        C = [r["conditions"][n] for r in R if n in r["conditions"]]
        m = lambda f: float(np.mean([f(c) for c in C]))
        at = [np.mean([[q["mass_reg"], q["mass_obs"], q["mass_act"]] for q in c["attn"]], 0) for c in C]
        print(f"| {n} | {m(lambda c: c['kv_rel_to_wm_on']['k']):.3f} | {m(lambda c: c['kv_rel_to_wm_on']['v']):.3f} | {m(lambda c: c['next_rel_to_wm_on']):.3f} | {m(lambda c: c['merger']['next_share']):.3f} | " + " / ".join(f"{z:.3f}" for z in np.mean(at, 0)) + " |")
