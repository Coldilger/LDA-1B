#!/bin/bash
#SBATCH --job-name=lda_probe_fix
#SBATCH --partition=medium_gpunew
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/LDA-1B/eval/bridge/experiment4_probing/probe_fixed-%j.out
# Test of the ridge-probe intercept flaw (README, 2026-12-14) for LDA-1B.
# The 2026-08-19 features (16 live RoboCasa episodes, vl_embs mean+std) were
# lost in the October scratch purge, so they are re-extracted with the same
# server (../../robocasa/server_policy_extract_features.py, horizon 5), one
# server per episode as in eval_robocasa_extract_features.slurm, but on fixed
# scene seeds 7000..7015 (the originals were unseeded random scenes, so the
# old numbers can only be matched approximately). Then the original probe
# (compare_targets.py) and the fixed ones (probe_fixed.py) on the same data.
set -u
ulimit -t unlimited
N_EP="${N_EP:-16}"
LDA_ROOT=/home/3295540/LDA-1B
DIR=$LDA_ROOT/eval/bridge/experiment4_probing
ROBOCASA_ROOT=/mnt/beegfsnew/scratch/3295540/robocasa-eval/robocasa-gr1-tabletop-tasks
CKPT=$LDA_ROOT/checkpoints/LDA-robocasa_run/checkpoints/LDA-robocasa.pt
FEAT=$DIR/refeat_$SLURM_JOB_ID
mkdir -p "$FEAT"
export HF_HOME=/mnt/beegfsnew/scratch/3295540/hf_cache
export DISPLAY=""
export PYTHONPATH_BASE="$LDA_ROOT:$ROBOCASA_ROOT:${PYTHONPATH:-}"
cd "$LDA_ROOT"
for k in $(seq 0 $((N_EP - 1))); do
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
    --args.n_action_steps 12 --args.video_out_path /mnt/beegfsnew/scratch/3295540/robocasa-eval/videos/probefix_${SLURM_JOB_ID}_$k \
    --args.pretrained_path "$CKPT" > "$FEAT/client_$k.log" 2>&1
  sleep 3; kill -INT "$SP" 2>/dev/null; sleep 5; kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null
  echo "episode $k: $(grep -c EXTRACT_SAMPLE "$LOG") samples, last save: $(grep EXTRACT_SAVED "$LOG" | tail -1 | cut -c1-160)"
done
cd "$DIR"
PY=/home/3295540/.conda/envs/lda_eval/bin/python
"$PY" - "$FEAT" <<'PYEOF'
import sys, glob, numpy as np
fs = sorted(glob.glob(sys.argv[1] + "/features_ep*.npz"))
ds = [np.load(f, allow_pickle=True) for f in fs]
out = {k: np.concatenate([d[k] for d in ds]) for k in ("features", "targets", "current_pose", "episode_ids")}
np.savez_compressed("features_lda_robocasa.npz", horizon=5, variant="lda_robocasa", **out)
print("merged", len(fs), "episodes:", {k: v.shape for k, v in out.items()})
PYEOF
echo; echo "############ original probe ############"
"$PY" compare_targets.py --features features_lda_robocasa.npz --current-pose features_lda_robocasa.npz
echo; echo "############ fixed probes ############"
"$PY" probe_fixed.py --features features_lda_robocasa.npz --current-pose features_lda_robocasa.npz --json-out probe_fixed_lda.json
echo "PROBE_FIX_EXIT=$?"
