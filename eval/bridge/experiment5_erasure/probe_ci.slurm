#!/bin/bash
#SBATCH --job-name=e4_ci
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home/3295540/LDA-1B/eval/bridge/experiment5_erasure/probe_ci-%j.out
# Experiments 4-5 with intervals (probe_ci.py): cross-fitted corrected ridge
# probe, every episode held out once, 5 repeats, bootstrap over episodes.
# FEATURES / OUT can be overridden (LDA-1B: 48-episode file).
set -u
ulimit -t unlimited
cd /home/3295540/LDA-1B/eval/bridge/experiment5_erasure
E4=../experiment4_probing
/home/3295540/.conda/envs/f1_vla_eval/bin/python probe_ci.py --features ${FEATURES:-$E4/features_lda_robocasa.npz} --current-pose ${FEATURES:-$E4/features_lda_robocasa.npz} --json-out ${OUT:-probe_ci.json}
