#!/usr/bin/env python3
"""
Test of the suspected ridge-probe flaw (README, 2026-12-13).

`compare_targets.probe` fits ridge without an intercept on standardised
features (train mean exactly 0) and uncentred targets, so its predictions
have mean 0 on the train split and it cannot output the targets' mean; and it
picks alpha by cross-validation over samples, not episodes. This script runs,
on the same features, split and targets:

  original      -- compare_targets.probe, unchanged (should reproduce the
                   recorded gains, e.g. current pose -254% / -144%)
  intercept     -- targets centred on the train mean (= ridge with an
                   unpenalised intercept), alpha CV over samples as before
  intercept+grp -- centred targets and alpha CV folds grouped by episode

Gain = improvement in val L1 over the best constant (train-split mean).
"""

import argparse
import json

import numpy as np

from compare_targets import probe as original_probe
from compare_targets import ridge_fit_predict, split_by_episode

ALPHAS = np.logspace(-1, 6, 22)


def centred_probe(Xn, Y, tr, va, ep, seed, grouped, n_folds=5):
    idx = np.where(tr)[0]
    rng = np.random.default_rng(seed)
    if grouped:
        eps = rng.permutation(np.unique(ep[idx]))
        fold_of_ep = {e: i % n_folds for i, e in enumerate(eps)}
        fold = np.array([fold_of_ep[e] for e in ep[idx]])
        folds = [np.where(fold == i)[0] for i in range(n_folds)]
    else:
        folds = np.array_split(rng.permutation(len(idx)), n_folds)

    def fit(ti, vi, alpha):
        m = Y[ti].mean(0, keepdims=True)
        return ridge_fit_predict(Xn[ti], Y[ti] - m, Xn[vi], alpha) + m

    best_alpha, best_err = None, np.inf
    for alpha in ALPHAS:
        errs = []
        for i in range(n_folds):
            vi = idx[folds[i]]
            ti = idx[np.concatenate([folds[j] for j in range(n_folds) if j != i])]
            errs.append(np.abs(fit(ti, vi, alpha) - Y[vi]).mean())
        if np.mean(errs) < best_err:
            best_alpha, best_err = float(alpha), float(np.mean(errs))
    trv, vav = np.where(tr)[0], np.where(va)[0]
    probe_l1 = float(np.abs(fit(trv, vav, best_alpha) - Y[va]).mean())
    const_l1 = float(np.abs(Y[va] - Y[tr].mean(0, keepdims=True)).mean())
    return probe_l1, const_l1, 100.0 * (const_l1 - probe_l1) / const_l1, best_alpha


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
    cur = np.load(args.current_pose, allow_pickle=True)
    if not np.array_equal(cur["episode_ids"], ep):
        raise SystemExit("episode order mismatch between features and current_pose")
    current = cur["current_pose"].astype(np.float64)

    tr, va = split_by_episode(ep, args.val_frac, args.seed)
    mu, sd = X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6
    Xn = (X - mu) / sd
    print(f"{args.features}: n={len(X)} train={tr.sum()} val={va.sum()} "
          f"episodes={len(np.unique(ep))}")
    print(f"target means (train): current |mean| {np.abs(current[tr].mean(0)).mean():.4f}, "
          f"future |mean| {np.abs(future[tr].mean(0)).mean():.4f}")

    out = {}
    hdr = f"{'target':<9}{'probe':<15}{'probe L1':>10}{'const L1':>10}{'gain %':>9}{'alpha':>9}"
    print(hdr + "\n" + "-" * len(hdr))
    for name, Y in (("current", current), ("future", future)):
        rows = [("original", original_probe(Xn, Y, tr, va, args.seed)),
                ("intercept", centred_probe(Xn, Y, tr, va, ep, args.seed, grouped=False)),
                ("intercept+grp", centred_probe(Xn, Y, tr, va, ep, args.seed, grouped=True))]
        for label, (p, c, g, a) in rows:
            print(f"{name:<9}{label:<15}{p:>10.5f}{c:>10.5f}{g:>9.1f}{a:>9g}")
            out[f"{name}/{label}"] = dict(probe_l1=p, const_l1=c, gain_pct=g, alpha=a)
    if args.json_out:
        json.dump(out, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
