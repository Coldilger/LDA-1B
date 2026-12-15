#!/usr/bin/env python3
"""
Confidence intervals for the Experiment 4 probes and the Experiment 5
"future beyond current pose" test (2026-12-15; advisor's point 3 applied to
the probes: report intervals, not single numbers).

The earlier numbers (probe_fixed.py, future_beyond_current.py) come from one
train/validation split by episode, so they have no interval and use only a
quarter of the episodes for evaluation. Here:

  * cross-fitting by episode: grouped K-fold over episodes, so every episode
    is held out exactly once; repeated with R different fold assignments and
    the held-out errors averaged over repeats;
  * the probe in each fold = the corrected ridge probe (centred targets,
    alpha by episode-grouped inner CV on the training episodes only),
    inputs standardised on the training episodes;
  * gain over the constant predictor (training-fold mean) =
    1 - sum(|probe error|) / sum(|constant error|), pooled over all
    held-out samples;
  * 95% CI by bootstrap over episodes (the unit that is independent).

Rows:
  current       current pose from features
  future        future pose change (5 steps) from features
  future_pose   future change from the TRUE current pose (no model)
  future_both   future change from [true current pose, features]
  conditional   future_both - future_pose, same bootstrap draw (paired):
                > 0 = features add future information beyond the pose
                (conditional probing, Hewitt et al. 2021)
  residual      future minus its ridge prediction from the true current pose
                (fit on the training fold), probed from features
"""

import argparse
import json

import numpy as np

ALPHAS = np.logspace(-1, 6, 22)


def ridge_all_alphas(Xtr, Ytr, Xte):
    """Predictions for every alpha in ALPHAS (dual form, one eigh)."""
    K = Xtr @ Xtr.T
    lam, V = np.linalg.eigh(K)
    lam = np.clip(lam, 0, None)
    VtY = V.T @ Ytr
    Kte = Xte @ Xtr.T @ V
    return [Kte @ (VtY / (lam + a)[:, None]) for a in ALPHAS]


def group_folds(ep_sub, k, rng):
    eps = rng.permutation(np.unique(ep_sub))
    f = {e: i % k for i, e in enumerate(eps)}
    return np.array([f[e] for e in ep_sub])


def fit_predict(Xtr, Ytr, Xte, ep_tr, rng, k_inner):
    """Corrected probe: centred targets, alpha by grouped inner CV."""
    fold = group_folds(ep_tr, k_inner, rng)
    err = np.zeros(len(ALPHAS))
    for i in range(k_inner):
        ti, vi = fold != i, fold == i
        m = Ytr[ti].mean(0, keepdims=True)
        for j, p in enumerate(ridge_all_alphas(Xtr[ti], Ytr[ti] - m, Xtr[vi])):
            err[j] += np.abs(p + m - Ytr[vi]).sum()
    a = int(err.argmin())
    m = Ytr.mean(0, keepdims=True)
    return ridge_all_alphas(Xtr, Ytr - m, Xte)[a] + m, float(ALPHAS[a])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--current-pose", required=True)
    ap.add_argument("--k", type=int, default=4, help="outer folds (4 = a quarter held out, as before)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out")
    args = ap.parse_args()

    d = np.load(args.features, allow_pickle=True)
    X = d["features"].astype(np.float64)
    fut = d["targets"].astype(np.float64)
    ep = d["episode_ids"]
    c = np.load(args.current_pose, allow_pickle=True)
    if not np.array_equal(c["episode_ids"], ep):
        raise SystemExit("episode order mismatch")
    cur = c["current_pose"].astype(np.float64)
    uniq = np.unique(ep)
    print(f"{args.features}: n={len(X)} dim={X.shape[1]} episodes={len(uniq)} "
          f"k={args.k} repeats={args.repeats}", flush=True)

    rows = ["current", "future", "future_pose", "future_both", "residual"]
    # summed absolute error per sample, model and constant, averaged over repeats
    E = {r: np.zeros(len(X)) for r in rows}
    C = {r: np.zeros(len(X)) for r in rows}
    alphas = {r: [] for r in rows}
    rng = np.random.default_rng(args.seed)
    for rep in range(args.repeats):
        fold = group_folds(ep, args.k, rng)
        for i in range(args.k):
            tr, te = fold != i, fold == i

            def std(A):
                mu, sd = A[tr].mean(0, keepdims=True), A[tr].std(0, keepdims=True) + 1e-6
                return (A - mu) / sd

            Xn, Cn = std(X), std(cur)
            XC = np.concatenate([Cn, Xn], 1)
            # residualise the future on the true current pose (training fold fit)
            pr_tr, a_res = fit_predict(Cn[tr], fut[tr], Cn[tr], ep[tr], rng, args.k)
            pr_te = ridge_all_alphas(Cn[tr], fut[tr] - fut[tr].mean(0, keepdims=True), Cn[te])[
                int(np.where(ALPHAS == a_res)[0][0])] + fut[tr].mean(0, keepdims=True)
            res_tr, res_te = fut[tr] - pr_tr, fut[te] - pr_te
            jobs = {
                "current": (Xn, cur, cur[tr], cur[te]),
                "future": (Xn, fut, fut[tr], fut[te]),
                "future_pose": (Cn, fut, fut[tr], fut[te]),
                "future_both": (XC, fut, fut[tr], fut[te]),
                "residual": (Xn, None, res_tr, res_te),
            }
            for r, (inp, _, ytr, yte) in jobs.items():
                p, a = fit_predict(inp[tr], ytr, inp[te], ep[tr], rng, args.k)
                alphas[r].append(a)
                E[r][te] += np.abs(p - yte).mean(1) / args.repeats
                C[r][te] += np.abs(ytr.mean(0, keepdims=True) - yte).mean(1) / args.repeats
        print(f"  repeat {rep + 1}/{args.repeats} done", flush=True)

    # per-episode sums, then bootstrap over episodes
    idx = {e: np.where(ep == e)[0] for e in uniq}
    Ee = {r: np.array([E[r][idx[e]].sum() for e in uniq]) for r in rows}
    Ce = {r: np.array([C[r][idx[e]].sum() for e in uniq]) for r in rows}

    def gain(r, sel):
        return 100.0 * (1.0 - Ee[r][sel].sum() / Ce[r][sel].sum())

    allsel = np.arange(len(uniq))
    brng = np.random.default_rng(args.seed + 1)
    draws = brng.integers(0, len(uniq), size=(args.boot, len(uniq)))
    out = {"features": args.features, "n": int(len(X)), "episodes": int(len(uniq)),
           "k": args.k, "repeats": args.repeats, "boot": args.boot}
    boots = {}
    for r in rows:
        boots[r] = np.array([gain(r, s) for s in draws])
        lo, hi = np.percentile(boots[r], [2.5, 97.5])
        out[r] = {"gain": gain(r, allsel), "ci95": [float(lo), float(hi)],
                  "alpha_median": float(np.median(alphas[r]))}
    diff = boots["future_both"] - boots["future_pose"]
    lo, hi = np.percentile(diff, [2.5, 97.5])
    out["conditional"] = {"gain": gain("future_both", allsel) - gain("future_pose", allsel),
                          "ci95": [float(lo), float(hi)]}
    for r in rows + ["conditional"]:
        g, (lo, hi) = out[r]["gain"], out[r]["ci95"]
        print(f"  {r:<12} {g:+7.1f}%  [{lo:+.1f}, {hi:+.1f}]")
    if args.json_out:
        json.dump(out, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
