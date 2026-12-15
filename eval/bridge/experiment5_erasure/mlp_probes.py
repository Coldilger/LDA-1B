#!/usr/bin/env python3
"""
Nonlinear (MLP) version of the Experiment 4 probes and of the Experiment 5
"future beyond current pose" test (2026-12-15).

Why: the corrected linear probe (probe_fixed.py, erasure_fixed.probe) and
future_beyond_current.py only test LINEARLY available information. A
nonlinear probe answers the objection "the future is there, just not
linearly". The ridge intercept flaw never applied to MLPs (every layer has a
bias), but the earlier MLP runs (experiment4_probing/mlp_current_pose.py,
train_probe.py) used older feature files and picked their stopping epoch on
the validation episodes themselves; this script uses the current feature
files, the same episode split as erasure_fixed.py / future_beyond_current.py,
and never looks at the validation episodes before the final evaluation.

Probe: the ProbeHead of experiment4_probing/train_probe.py (2 hidden layers
of 256, ReLU, dropout 0.1), full-batch AdamW, MSE on standardised targets.
Weight decay and number of epochs are chosen by 5-fold cross-validation
grouped by episode on the training episodes; the probe is then refit on all
training episodes with 3 initialisation seeds, and the mean gain over the
constant predictor (L1 on held-out episodes) is reported with the seed range.

Targets (gain over constant, %):
  a. current pose from features
  b. future pose change from features
  c. future pose change from the TRUE current pose (no model)
  d. conditional probing (Hewitt et al. 2021): future from [true current
     pose, features] minus c. > 0 = features add future information beyond
     the current pose.
  e. residual version: future minus a cross-fitted MLP prediction from the
     true current pose, probed from features (nonlinear analogue of
     future_beyond_current.py's row c).
"""

import argparse
import json

import numpy as np
import torch
from torch import nn

from erasure_fixed import split_by_episode

WDS = [1e-4, 1e-2, 1e-1, 1.0]
MAX_EPOCHS = 300
INIT_SEEDS = [0, 1, 2]


class ProbeHead(nn.Module):
    """Same architecture as experiment4_probing/train_probe.py."""

    def __init__(self, in_dim, out_dim, hidden=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_curve(Xtr, Ytr, Xev, wd, epochs, seed, lr=1e-3):
    """Full-batch training; returns predictions on Xev after every epoch
    (list) so CV can pick the epoch, or only the last one when epochs is
    fixed. Targets are standardised on the training part."""
    torch.manual_seed(seed)
    mu, sd = Ytr.mean(0, keepdims=True), Ytr.std(0, keepdims=True) + 1e-8
    xt = torch.from_numpy(Xtr.astype(np.float32))
    yt = torch.from_numpy(((Ytr - mu) / sd).astype(np.float32))
    xe = torch.from_numpy(Xev.astype(np.float32))
    model = ProbeHead(Xtr.shape[1], Ytr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    preds = []
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        nn.functional.mse_loss(model(xt), yt).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            preds.append(model(xe).numpy().astype(np.float64) * sd + mu)
    return preds


def folds_of(ep, idx, seed, n_folds=5):
    rng = np.random.default_rng(seed)
    eps = rng.permutation(np.unique(ep[idx]))
    f = {e: i % n_folds for i, e in enumerate(eps)}
    fold = np.array([f[e] for e in ep[idx]])
    return [(idx[fold != i], idx[fold == i]) for i in range(n_folds)]


def select(X, Y, tr, ep, seed):
    """(wd, epochs) by episode-grouped 5-fold CV on the training episodes."""
    best = None
    for wd in WDS:
        curve = np.zeros(MAX_EPOCHS)
        for ti, vi in folds_of(ep, np.where(tr)[0], seed):
            preds = train_curve(X[ti], Y[ti], X[vi], wd, MAX_EPOCHS, seed)
            curve += np.array([np.abs(p - Y[vi]).mean() for p in preds])
        e = int(curve.argmin())
        if best is None or curve[e] < best[0]:
            best = (float(curve[e]), wd, e + 1)
    return best[1], best[2]


def gain(X, Y, tr, va, ep, seed):
    """Gain over the constant predictor on held-out episodes, mean and range
    over the initialisation seeds, with the CV-chosen (wd, epochs)."""
    wd, epochs = select(X, Y, tr, ep, seed)
    const = np.abs(Y[va] - Y[tr].mean(0, keepdims=True)).mean()
    gains = []
    for s in INIT_SEEDS:
        p = train_curve(X[tr], Y[tr], X[va], wd, epochs, s)[-1]
        gains.append(100.0 * (const - np.abs(p - Y[va]).mean()) / const)
    return {"mean": float(np.mean(gains)), "min": float(np.min(gains)), "max": float(np.max(gains)),
            "wd": wd, "epochs": epochs}


def cross_fit_residual(C, Y, tr, ep, seed):
    """Y minus an MLP prediction from C. Train samples: out-of-fold
    predictions (5 episode-grouped folds), so the residual is not shrunk by
    in-sample fit; other samples: model fit on all training episodes."""
    wd, epochs = select(C, Y, tr, ep, seed)
    pred = np.zeros_like(Y)
    for ti, vi in folds_of(ep, np.where(tr)[0], seed + 1):
        pred[vi] = train_curve(C[ti], Y[ti], C[vi], wd, epochs, seed)[-1]
    rest = np.where(~tr)[0]
    pred[rest] = train_curve(C[tr], Y[tr], C[rest], wd, epochs, seed)[-1]
    return Y - pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--current-pose", required=True)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--json-out")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    globals()["MAX_EPOCHS"] = args.max_epochs

    d = np.load(args.features, allow_pickle=True)
    X = d["features"].astype(np.float64)
    future = d["targets"].astype(np.float64)
    ep = d["episode_ids"]
    cur = np.load(args.current_pose, allow_pickle=True)
    if not np.array_equal(cur["episode_ids"], ep):
        raise SystemExit("episode order mismatch between features and current_pose")
    current = cur["current_pose"].astype(np.float64)
    tr, va = split_by_episode(ep, args.val_frac, args.seed)

    def std(A):
        return (A - A[tr].mean(0, keepdims=True)) / (A[tr].std(0, keepdims=True) + 1e-6)

    Xn, Cn = std(X), std(current)
    print(f"{args.features}: n={len(X)} dim={X.shape[1]} train={tr.sum()} val={va.sum()}", flush=True)

    out = {"features": args.features, "n": int(len(X)), "max_epochs": args.max_epochs}
    out["a_current_from_features"] = gain(Xn, current, tr, va, ep, args.seed)
    print("a", out["a_current_from_features"], flush=True)
    out["b_future_from_features"] = gain(Xn, future, tr, va, ep, args.seed)
    print("b", out["b_future_from_features"], flush=True)
    out["c_future_from_current_pose"] = gain(Cn, future, tr, va, ep, args.seed)
    print("c", out["c_future_from_current_pose"], flush=True)
    both = gain(np.concatenate([Cn, Xn], 1), future, tr, va, ep, args.seed)
    out["d_future_from_pose_and_features"] = both
    out["d_conditional_gain_pp"] = both["mean"] - out["c_future_from_current_pose"]["mean"]
    print("d", both, "conditional", out["d_conditional_gain_pp"], flush=True)
    resid = cross_fit_residual(Cn, future, tr, ep, args.seed)
    out["e_residual_future_from_features"] = gain(Xn, resid, tr, va, ep, args.seed)
    print("e", out["e_residual_future_from_features"], flush=True)
    if args.json_out:
        json.dump(out, open(args.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
