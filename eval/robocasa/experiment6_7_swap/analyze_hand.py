"""Hand-closing timing, from the saved records (see analyze_motion.py).
1. Within a decision: own chunk flips the sign of a hand dimension (dims
   14-25; a dim whose own chunk changes sign) -> step of the flip in the own
   chunk vs the donor chunk on the same state and noise (12 if none).
2. Across runs: executed hand command per episode: first decision step where
   each hand dimension's sign differs from its value at the first decision
   (the first hand switch), paired with control on the same scene.
    python analyze_hand.py   # markdown; writes hand_summary.json
"""
import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
REC = HERE.parents[2] / "outputs" / "exp67" / "records"
TAGS = ("control", "own_m1", "own_p1", "bank_same_task", "bank_other_scene", "real_m12", "real_0", "real_p4",
        "real_p16", "real_p48", "real_p96")
H = slice(14, 26)
def load(t):
    for d in sorted(REC.glob(f"exp67_{t}_[123]*")):
        for f in sorted(d.glob("episode_*.npz")):
            z = np.load(f, allow_pickle=True); recs = z["records"]
            if len(recs): yield int(f.stem.split("_")[1]), recs, bool(z["success"])
def flip(chunk):  # chunk (12,) -> first step with a sign different from step 0, or 12
    s = np.sign(chunk); w = np.flatnonzero(s != s[0]); return int(w[0]) if len(w) else 12
first, res = {}, {}
for t in TAGS:
    lag, n_in, only_own, only_don = [], 0, 0, 0; ex = {}
    for g, recs, ok in load(t):
        o = np.stack([r["action_own"][:, H] for r in recs]); x = np.stack([r["action_donor"][:, H] for r in recs])
        for k in range(len(recs)):
            for j in range(12):
                fo, fx = flip(o[k, :, j]), flip(x[k, :, j])
                if fo < 12 or fx < 12:
                    if fo < 12: n_in += 1
                    only_own += int(fo < 12 and fx == 12); only_don += int(fo == 12 and fx < 12)
                    if fo < 12 and fx < 12: lag.append(fx - fo)
        e = x.reshape(-1, 12)  # executed hand command
        sg = np.sign(e); ch = [int(np.flatnonzero(sg[:, j] != sg[0, j])[0]) for j in range(12) if (sg[:, j] != sg[0, j]).any()]
        ex[g] = (min(ch) if ch else len(e), ok)
    res[t] = {"n_flips_own": n_in, "mean_lag_steps_when_both_flip": float(np.mean(lag)) if lag else None,
              "own_flips_donor_does_not": only_own, "donor_flips_own_does_not": only_don,
              "first_switch_mean_step": float(np.mean([v[0] for v in ex.values()]))}
    first[t] = ex
print("| condition | own hand flips | donor does not flip | donor flips, own does not | lag donor-own (steps, both flip) | "
      "first hand switch, mean step (control same scenes) | paired diff |")
print("|---|---|---|---|---|---|---|")
c = first["control"]
for t in TAGS:
    com = sorted(set(first[t]) & set(c)); d = np.array([first[t][s][0] - c[s][0] for s in com], float)
    res[t]["first_switch_diff_vs_control"] = float(d.mean())
    r = res[t]
    lag = "—" if r["mean_lag_steps_when_both_flip"] is None else f"{r['mean_lag_steps_when_both_flip']:+.2f}"
    print(f"| `{t}` | {r['n_flips_own']} | {r['own_flips_donor_does_not']} | {r['donor_flips_own_does_not']} | {lag} | "
          f"{r['first_switch_mean_step']:.1f} | {d.mean():+.1f} |")
(HERE / "hand_summary.json").write_text(json.dumps(res, indent=1))
