#!/bin/bash
#SBATCH --job-name=e5_erase_fix
#SBATCH --partition=medium_cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/home/3295540/LDA-1B/eval/bridge/experiment5_erasure/erasure_fixed-%j.out
# Experiment 5 rerun with the corrected Experiment 4 probe (erasure_fixed.py):
# episode identity / current pose / random subspace erased, then current and
# future pose probed on held-out episodes. Features: the 2026-12-14
# re-extraction in ../experiment4_probing/.
set -u
ulimit -t unlimited
cd /home/3295540/LDA-1B/eval/bridge/experiment5_erasure
E4=../experiment4_probing
[ "${ONLY_FBC:-0}" = 1 ] || /home/3295540/.conda/envs/f1_vla_eval/bin/python erasure_fixed.py --features $E4/features_lda_robocasa.npz --current-pose $E4/features_lda_robocasa.npz --json-out erasure_fixed.json
echo "ERASE_EXIT=$?"
/home/3295540/.conda/envs/f1_vla_eval/bin/python future_beyond_current.py --features $E4/features_lda_robocasa.npz --current-pose $E4/features_lda_robocasa.npz --json-out future_beyond_current.json
