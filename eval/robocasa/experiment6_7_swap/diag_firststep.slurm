#!/bin/bash
#SBATCH --job-name=lda67_1st
#SBATCH --partition=short_gpunew
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/LDA-1B/eval/robocasa/experiment6_7_swap/diag1st-%j.out
# Exactness of the simulated future (lookahead.py), no model. See diag_lookahead.py.
set -u
ulimit -t unlimited
LDA_ROOT=/home/3295540/LDA-1B
ROBOCASA_ROOT=/mnt/beegfsnew/scratch/3295540/robocasa-eval/robocasa-gr1-tabletop-tasks
export PYTHONPATH="$LDA_ROOT:$ROBOCASA_ROOT:${PYTHONPATH:-}"
export DISPLAY=""
export SEED="${SEED:-1000}" N_DEC="${N_DEC:-30}" J="${J:-8}"
export VIDEO_DIR=/mnt/beegfsnew/scratch/3295540/robocasa-eval/videos/diag67_${SLURM_JOB_ID}
mkdir -p "$VIDEO_DIR"
cd "$LDA_ROOT"
/home/3295540/.conda/envs/robocasa/bin/python eval/robocasa/experiment6_7_swap/diag_firststep.py 2>&1 | grep -v "robosuite WARNING"
echo "EXIT=${PIPESTATUS[0]}"
