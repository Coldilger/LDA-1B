#!/bin/bash
#SBATCH --job-name=lda10_diag
#SBATCH --partition=short_gpunew
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/LDA-1B/eval/robocasa/experiment10_displace/diag-%j.out
# Check of the cup displacement hook (diag_displace.py), no model.
set -u
ulimit -t unlimited
LDA_ROOT=/home/3295540/LDA-1B
ROBOCASA_ROOT=/mnt/beegfsnew/scratch/3295540/robocasa-eval/robocasa-gr1-tabletop-tasks
export PYTHONPATH="$LDA_ROOT:$ROBOCASA_ROOT:${PYTHONPATH:-}"
export DISPLAY=""
export SEED="${SEED:-1000}"
export OUT=/home/3295540/LDA-1B/eval/robocasa/experiment10_displace/logs
mkdir -p "$OUT"
cd "$LDA_ROOT"
/home/3295540/.conda/envs/robocasa/bin/python eval/robocasa/experiment10_displace/diag_displace.py 2>&1 | grep -v "robosuite WARNING"
echo "EXIT=${PIPESTATUS[0]}"
