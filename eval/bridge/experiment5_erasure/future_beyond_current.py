#!/usr/bin/env python3
"""
Is there information about the future pose change in the features beyond the
current pose? (Experiment 5 follow-up, 2026-12-15.)

erasure_fixed.py erased current pose with LEACE and found that the future
readout disappears, but in LDA-1B erasing a random subspace of the same rank
(116 of 5120 dims, n = 600) also destroys it, so that test cannot separate
"future = current pose in disguise" from "erasing that many directions breaks
the readout". This asks the same question without erasure, with the same
corrected probe and the same episode-level split as Experiment 4:

  a. future change predicted from the TRUE current pose alone (no features):
     how much of the future is implied by where the arm is now;
  b. future change predicted from the features (Experiment 4 number);
  c. residual future = future minus its linear prediction from the true
     current pose (fit on the train split); predicted from the features.
     Gain > 0 here = the features carry future information the current pose
     does not linearly imply.
"""

import argparse
import json

import numpy as np

from erasure_fixed import probe, split_by_episode, ridge_fit_predict, ALPHAS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--current-pose", required=True)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    X = d["features"].astype(np.float64)
    future = d["targets"].astype(np.float64)
    ep = d["episode_ids"]
    current = np.load(args.current_pose, allow_pickle=True)["current_pose"].astype(np.float64)
    tr, va = split_by_episode(ep, args.val_frac, args.seed)

    def std(A):
        mu, sd = A[tr].mean(0, keepdims=True), A[tr].std(0, keepdims=True) + 1e-6
        return (A - mu) / sd

    Xn, Cn = std(X), std(current)
    out = {}
    out["a_future_from_current_pose"] = probe(Cn, future, tr, va, ep, args.seed)
    out["b_future_from_features"] = probe(Xn, future, tr, va, ep, args.seed)

    # residualise the future on the true current pose: alpha by the same
    # grouped CV (probe() picks it), then refit on all train, predict all
    idx = np.where(tr)[0]
    rng = np.random.default_rng(args.seed)
    eps = rng.permutation(np.unique(ep[idx]))
    fold_of = {e: i % 5 for i, e in enumerate(eps)}
    fold = np.array([fold_of[e] for e in ep[idx]])
    best = None
    for alpha in ALPHAS:  # alpha by episode-grouped CV, as in probe()
        errs = []
        for i in range(5):
            vi, ti = idx[fold == i], idx[fold != i]
            m = future[ti].mean(0, keepdims=True)
            p = ridge_fit_predict(Cn[ti], future[ti] - m, Cn[vi], alpha) + m
            errs.append(np.abs(p - future[vi]).mean())
        if best is None or np.mean(errs) < best[0]:
            best = (float(np.mean(errs)), alpha)
    m = future[tr].mean(0, keepdims=True)
    resid = future - (ridge_fit_predict(Cn[tr], future[tr] - m, Cn, best[1]) + m)
    out["residualiser_alpha"] = float(best[1])
    out["c_residual_future_from_features"] = probe(Xn, resid, tr, va, ep, args.seed)
    out["residual_share_of_future_l1_val"] = float(np.abs(resid[va]).mean() / np.abs(future[va] - future[tr].mean(0)).mean())

    print(args.features)
    for k, v in out.items():
        print(f"  {k:<36} {v:+.3f}" if "alpha" not in k and "share" not in k else f"  {k:<36} {v:.4g}")
    if args.json_out:
        json.dump(out, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
