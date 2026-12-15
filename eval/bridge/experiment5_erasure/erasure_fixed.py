#!/usr/bin/env python3
"""
Experiment 5 rerun with the corrected Experiment 4 probe (2026-12-15).

The earlier Level A runs (scene_erasure_diagnostic.py) measured pose with the
ridge probe that had no intercept (experiment4_probing/README.md, "Flaw in
the ridge probe"), so their pose numbers (about -255% before and after) carry
no information. This script uses the corrected probe (centred targets = an
unpenalised intercept, regularisation chosen by cross-validation grouped by
episode; the `intercept+grp` probe of probe_fixed.py) and the same
episode-level train/val split as Experiment 4, then asks:

  1. Episode identity erased (LEACE, Belrose et al. 2023, fit on the train
     episodes' one-hot ids): does current or future pose become more
     readable? (Level A, the old question, now with a working probe.)
  2. Current pose erased (LEACE fit on the train split's current pose): is
     the future pose change still readable? If yes, the features carry
     information about the future beyond what the current pose implies; if
     it drops to zero, the "future" readout was the current pose in disguise.
  3. Control for 2: erase a random subspace of the same rank (LEACE fit on
     Gaussian noise of the same width, 5 draws), to separate the effect of
     removing current-pose information from that of removing any directions.

Every eraser is fit on the train split only and applied unchanged to the
held-out episodes. Linear probes only: LEACE guarantees removal of linearly
available information, nothing more.
"""

import argparse
import json
import os
import sys

import numpy as np

from leace import fit_leace

ALPHAS = np.logspace(-1, 6, 22)


def ridge_fit_predict(Xtr, Ytr, Xva, alpha):
    n = Xtr.shape[0]
    K = Xtr @ Xtr.T
    dual = np.linalg.solve(K + alpha * np.eye(n), Ytr)
    return Xva @ (Xtr.T @ dual)


def split_by_episode(episode_ids, val_frac, seed):
    """Identical to experiment4_probing/compare_targets.py (same split)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(episode_ids)
    rng.shuffle(uniq)
    n_val = max(1, int(round(len(uniq) * val_frac)))
    val_eps = set(uniq[:n_val].tolist())
    is_val = np.array([e in val_eps for e in episode_ids])
    return ~is_val, is_val


def probe(Xn, Y, tr, va, ep, seed, n_folds=5):
    """Corrected probe = probe_fixed.centred_probe(grouped=True)."""
    idx = np.where(tr)[0]
    rng = np.random.default_rng(seed)
    eps = rng.permutation(np.unique(ep[idx]))
    fold_of_ep = {e: i % n_folds for i, e in enumerate(eps)}
    fold = np.array([fold_of_ep[e] for e in ep[idx]])
    folds = [np.where(fold == i)[0] for i in range(n_folds)]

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
    return 100.0 * (const_l1 - probe_l1) / const_l1


def episode_id_accuracy(Xn, ep, tr, tr_eps, seed, val_frac):
    """Fresh sub-split of the train episodes' samples (same scheme as
    scene_erasure_diagnostic.py): can a linear classifier still tell the
    train episodes apart? Centred one-hot targets, alpha by CV accuracy."""
    rng = np.random.default_rng(seed)
    tr_idx = np.where(tr)[0]
    order = rng.permutation(len(tr_idx))
    n_sub = int(round(len(tr_idx) * val_frac))
    sva, stra = tr_idx[order[:n_sub]], tr_idx[order[n_sub:]]
    Z = (ep[:, None] == tr_eps[None, :]).astype(np.float64)
    folds = np.array_split(rng.permutation(len(stra)), 5)
    best_alpha, best_acc = None, -1.0
    for alpha in ALPHAS:
        accs = []
        for i in range(5):
            vi = stra[folds[i]]
            ti = stra[np.concatenate([folds[j] for j in range(5) if j != i])]
            m = Z[ti].mean(0, keepdims=True)
            p = ridge_fit_predict(Xn[ti], Z[ti] - m, Xn[vi], alpha) + m
            accs.append(float((p.argmax(1) == Z[vi].argmax(1)).mean()))
        if np.mean(accs) > best_acc:
            best_alpha, best_acc = float(alpha), float(np.mean(accs))
    m = Z[stra].mean(0, keepdims=True)
    p = ridge_fit_predict(Xn[stra], Z[stra] - m, Xn[sva], best_alpha) + m
    return float((p.argmax(1) == Z[sva].argmax(1)).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--current-pose", required=True)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-random", type=int, default=5)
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
    tr_eps = np.unique(ep[tr])
    mu, sd = X[tr].mean(0, keepdims=True), X[tr].std(0, keepdims=True) + 1e-6
    Xn = (X - mu) / sd
    print(f"{args.features}: n={len(X)} dim={X.shape[1]} train={tr.sum()} ({len(tr_eps)} ep) "
          f"val={va.sum()} ({len(np.unique(ep[va]))} ep); current dim {current.shape[1]}, "
          f"future dim {future.shape[1]}", flush=True)

    def row(name, Xe, ep_acc=True):
        r = dict(current=probe(Xe, current, tr, va, ep, args.seed),
                 future=probe(Xe, future, tr, va, ep, args.seed))
        if ep_acc:
            r["episode_acc"] = episode_id_accuracy(Xe, ep, tr, tr_eps, args.seed, args.val_frac)
        r["distortion"] = float(np.linalg.norm(Xe[va] - Xn[va]) / np.linalg.norm(Xn[va]))
        print(f"{name:<34} current {r['current']:+7.1f}%   future {r['future']:+7.1f}%"
              + (f"   episode-id acc {r['episode_acc']:.3f}" if ep_acc else "")
              + f"   distortion {r['distortion']:.3f}", flush=True)
        return r

    out = dict(features=args.features, n=len(X), chance=1.0 / len(tr_eps))
    print(f"(episode-id chance {1.0 / len(tr_eps):.3f})")
    out["before"] = row("before erasure", Xn)

    Z_ep = (ep[tr][:, None] == tr_eps[None, :]).astype(np.float64)
    out["erase_episode"] = row("1. episode identity erased", fit_leace(Xn[tr], Z_ep).erase(Xn))

    out["erase_current"] = row("2. current pose erased", fit_leace(Xn[tr], current[tr]).erase(Xn))

    rng = np.random.default_rng(args.seed + 1)
    rand = []
    for k in range(args.n_random):
        Zr = rng.standard_normal((tr.sum(), current.shape[1]))
        rand.append(row(f"3. random rank-{current.shape[1]} erased ({k})",
                        fit_leace(Xn[tr], Zr).erase(Xn), ep_acc=False))
    out["erase_random"] = rand
    for key in ("current", "future"):
        v = np.array([r[key] for r in rand])
        print(f"   random control {key}: mean {v.mean():+.1f}%  range [{v.min():+.1f}, {v.max():+.1f}]")

    if args.json_out:
        json.dump(out, open(args.json_out, "w"), indent=1)
        print("wrote", args.json_out)


if __name__ == "__main__":
    main()
