#!/bin/bash
#SBATCH --job-name=lda_probe_more
#SBATCH --partition=medium_gpunew
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/LDA-1B/eval/bridge/experiment4_probing/probe_more-%j.out
# More episodes for the LDA-1B probes (2026-12-15): the probe results of
# probe_fixed.slurm rest on 16 episodes (4 held out). This extracts episodes
# K0..K0+N_EP-1 with the same server, horizon and scene-seed scheme
# (EPISODE_SEED_BASE = 7000 + k), into refeat_more_<job>/; merge_more.py then
# joins them with refeat_832298/ (episodes 0..15).
set -u
ulimit -t unlimited
N_EP="${N_EP:-8}"
K0="${K0:-16}"
LDA_ROOT=/home/3295540/LDA-1B
DIR=$LDA_ROOT/eval/bridge/experiment4_probing
ROBOCASA_ROOT=/mnt/beegfsnew/scratch/3295540/robocasa-eval/robocasa-gr1-tabletop-tasks
CKPT=$LDA_ROOT/checkpoints/LDA-robocasa_run/checkpoints/LDA-robocasa.pt
FEAT=$DIR/refeat_more_$SLURM_JOB_ID
mkdir -p "$FEAT"
export HF_HOME=/mnt/beegfsnew/scratch/3295540/hf_cache
export DISPLAY=""
export PYTHONPATH_BASE="$LDA_ROOT:$ROBOCASA_ROOT:${PYTHONPATH:-}"
cd "$LDA_ROOT"
for k in $(seq $K0 $((K0 + N_EP - 1))); do
  PORT=$((20000 + (SLURM_JOB_ID + k) % 20000))
  LOG=$FEAT/server_$k.log
  /home/3295540/.conda/envs/lda_eval/bin/python eval/robocasa/server_policy_extract_features.py \
    --ckpt_path "$CKPT" --port "$PORT" --episode_id "ep$k" --horizon 5 --out "$FEAT/features_ep$k.npz" > "$LOG" 2>&1 &
  SP=$!
  for i in $(seq 1 180); do
    grep -q "server running" "$LOG" 2>/dev/null && break
    kill -0 "$SP" 2>/dev/null || { echo "SERVER_DIED ep$k"; tail -20 "$LOG"; exit 1; }
    sleep 10
  done
  EPISODE_SEED_BASE=$((7000 + k)) EPISODE_LOG=$FEAT/episodes_$k.txt PYTHONPATH="$PYTHONPATH_BASE" \
  /home/3295540/.conda/envs/robocasa/bin/python eval/robocasa/launcher/run_client.py \
    --args.env_name gr1_unified/PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_Env \
    --args.port "$PORT" --args.n_episodes 1 --args.n_envs 1 --args.max_episode_steps 720 \
    --args.n_action_steps 12 --args.video_out_path /mnt/beegfsnew/scratch/3295540/robocasa-eval/videos/probemore_${SLURM_JOB_ID}_$k \
    --args.pretrained_path "$CKPT" > "$FEAT/client_$k.log" 2>&1
  sleep 3; kill -INT "$SP" 2>/dev/null; sleep 5; kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null
  echo "episode $k: $(grep -c EXTRACT_SAMPLE "$LOG") samples, last save: $(grep EXTRACT_SAVED "$LOG" | tail -1 | cut -c1-160)"
done
echo EXTRACT_DONE
