#!/usr/bin/env python3
"""Join the 16 probe episodes of probe_fixed.slurm (refeat_832298/, scene
seeds 7000..7015) with the extra episodes of probe_more.slurm
(refeat_more_<job>/, seeds 7016..) into features_lda_robocasa_48.npz
(2026-12-15). The 16-episode file features_lda_robocasa.npz is left as is.

    python merge_more.py refeat_832298 refeat_more_*  [--out FILE]
"""

import argparse
import glob
import re

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--out", default="features_lda_robocasa_48.npz")
args = ap.parse_args()

files = sorted({f for d in args.dirs for f in glob.glob(f"{d}/features_ep*.npz")},
               key=lambda f: int(re.search(r"ep(\d+)\.npz$", f).group(1)))
eps = [re.search(r"ep(\d+)\.npz$", f).group(1) for f in files]
if len(set(eps)) != len(eps):
    raise SystemExit(f"duplicate episodes: {eps}")
ds = [np.load(f, allow_pickle=True) for f in files]
out = {k: np.concatenate([d[k] for d in ds]) for k in ("features", "targets", "current_pose", "episode_ids")}
np.savez_compressed(args.out, horizon=5, variant="lda_robocasa", **out)
print("merged", len(files), "episodes", eps[0], "..", eps[-1], {k: v.shape for k, v in out.items()},
      "unique episode ids:", len(np.unique(out["episode_ids"])))
