#!/bin/bash
#SBATCH --job-name=e5_mlp
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/3295540/LDA-1B/eval/bridge/experiment5_erasure/mlp_probes_1500ep-%j.out
# Nonlinear (MLP) probes, Experiments 4-5 (mlp_probes.py): current pose,
# future change, future from the true current pose, conditional probing and
# residual future, same episode split as erasure_fixed.py.
set -u
ulimit -t unlimited
cd /home/3295540/LDA-1B/eval/bridge/experiment5_erasure
E4=../experiment4_probing
/home/3295540/.conda/envs/f1_vla_eval/bin/python mlp_probes.py --features $E4/features_lda_robocasa.npz --current-pose $E4/features_lda_robocasa.npz --max-epochs 1500 --json-out mlp_probes_1500ep.json
