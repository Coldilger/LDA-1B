"""Exp 2 for LDA-1B (server_policy_exp2.py): distance of every condition's
executed action chunk (12 steps x 29 dims, normalised absolute joint targets)
to the deployed policy's own chunk on the same observation and noise.

    python analyze_exp2.py [label]   # markdown; writes <label>_summary.json

rel = |a - policy|_F / |policy|_F per decision. The absolute targets make rel
small, so each condition is also given against the references: policy2 (noise
floor), wm_on2 vs wm_on (forecast floor) and the size of the motion inside the
chunk: mot = |a - policy|_F / |policy[11] - policy[0]|_F (decisions where the
latter exceeds 0.05). Statistics are over decisions; intervals come from a
bootstrap over EPISODES (stratified by scene set), because decisions of one
episode are correlated. `oracle_oth` starts at each job's second episode."""
import json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
REC = HERE.parents[2] / "outputs" / "exp2" / "records"
lab = sys.argv[1] if len(sys.argv) > 1 else "exp2_oracle"
eps = []
for d in sorted(REC.glob(f"{lab}_[123]*")):
    for f in sorted(d.glob("episode_*.npz")):
        z = np.load(f, allow_pickle=True); eps.append((int(f.stem.split("_")[1]), z["records"], bool(z["success"])))
print(f"episodes {len(eps)}, decisions {sum(len(r) for _, r, _ in eps)}, fallback {sum(x['fallback'] for _, r, _ in eps for x in r)}, "
      f"success {sum(s for *_, s in eps)}/{len(eps)}")
CONDS = ("policy2", "wm_on", "wm_on2", "oracle", "real0", "oracle_oth")
def stat(get):
    """Per-decision values grouped by episode (empty episodes dropped; the episode -> scene-set map stays aligned),
    mean and a bootstrap interval over episodes, stratified by scene set."""
    per, st = [], []
    for e, r, _ in eps:
        v = [get(x) for x in r if not x["fallback"] and get(x) is not None]
        if v:
            per.append(np.array(v, float)); st.append(e // 1000)
    st = np.array(st); v = np.concatenate(per); rng = np.random.default_rng(0); bs = []
    g = [np.flatnonzero(st == k) for k in sorted(set(st))]
    for _ in range(2000):
        bs.append(np.concatenate([per[i] for idx in g for i in rng.choice(idx, len(idx))]).mean())
    return v, float(v.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
rel = lambda a, b: float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-8))
def mot(a, p):
    m = float(np.linalg.norm(p[11] - p[0])); return float(np.linalg.norm(a - p) / m) if m > 0.05 else None
out = {}
print("\n| condition | n | rel: mean [95% CI] | median | p90 | p99 | max | share >1% | share >5% | vs wm_on: mean | motion units: median |\n|---|---|---|---|---|---|---|---|---|---|---|")
for c in CONDS:
    if not any(c in x for _, r, _ in eps for x in r if not x["fallback"]):
        continue
    v, m, ci = stat(lambda x, c=c: rel(x[c], x["policy"]) if c in x else None)
    w = [rel(x[c], x["wm_on"]) for _, r, _ in eps for x in r if c in x and not x["fallback"] and "wm_on" in x]
    mo = [mot(x[c], x["policy"]) for _, r, _ in eps for x in r if c in x and not x["fallback"]]; mo = [z for z in mo if z is not None]
    out[c] = dict(n=len(v), mean=m, ci=ci, median=float(np.median(v)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)),
                  max=float(v.max()), gt1=float((v > .01).mean()), gt5=float((v > .05).mean()), vs_wm=float(np.mean(w)), mot_median=float(np.median(mo)))
    o = out[c]
    print(f"| {c} | {o['n']} | {100*m:.2f}% [{100*ci[0]:.2f}, {100*ci[1]:.2f}] | {100*o['median']:.2f}% | {100*o['p90']:.2f}% | {100*o['p99']:.2f}% | {100*o['max']:.1f}% | {100*o['gt1']:.1f}% | {100*o['gt5']:.1f}% | {100*o['vs_wm']:.2f}% | {o['mot_median']:.3f} |")
print("\npaired by decision (mean difference of rel, oracle minus X; positive = oracle farther from the policy):")
for x in ("wm_on", "real0", "policy2", "oracle_oth"):
    if not any(x in r and "oracle" in r for _, rr, _ in eps for r in rr if not r["fallback"]):
        continue
    d = stat(lambda r, x=x: rel(r["oracle"], r["policy"]) - rel(r[x], r["policy"]) if x in r and "oracle" in r else None)
    print(f"  oracle - {x}: {100*d[1]:+.3f} pp [{100*d[2][0]:+.3f}, {100*d[2][1]:+.3f}], n={len(d[0])}")
print("\nby decision index (rel mean, %):  " + " ".join(CONDS))
for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 60)):
    print(f"  {lo}-{hi-1}:", " ".join(f"{100*np.mean([rel(x[c], x['policy']) for _, r, _ in eps for x in r if lo <= x['k'] < hi and c in x and not x['fallback']] or [np.nan]):.2f}" for c in CONDS))
(HERE / f"{lab}_summary.json").write_text(json.dumps(out, indent=1))
