#!/bin/bash
#SBATCH --job-name=lda_exp1_cl
#SBATCH --partition=medium_gpunew
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/LDA-1B/eval/robocasa/closed_loop/cl-%j.out
# Experiment 1 for LDA-1B on RoboCasa at the thesis paired protocol
# (2026-10-29). One script for both conditions so they share every setting:
#   CONDITION=baseline  deployment/model_server/server_policy.py (default path,
#                       world model unused at inference)
#   CONDITION=wm_on     eval/robocasa/server_policy_worldmodel_on.py
# SEED_BASE fixes the scenes: episode k starts from scene seed SEED_BASE + k
# in both conditions (launcher/seeded_episodes.py; the authors' client never
# seeded its env, so earlier runs drew different random scenes per run).
#   CONDITION=conflict  eval/robocasa/server_policy_conflict.py, Experiment 8
#                       (CMODE=probe|cl, see the case block below)
#   CONDITION=wmvg      eval/robocasa/server_policy_wm_steps.py, Experiment 9:
#                       VG_STEPS forecast denoising steps (0 = baseline path),
#                       every decision timed; LABEL defaults to wmvg${VG_STEPS}
# Optional: N_ACT (actions executed per decision, of the 16 planned; default
# 12 as in the authors' README; Experiment 9 replanning), N_EPISODES (default 50), LABEL, ENV_TASK (default the cup-to-drawer
# task of all earlier runs; point 10 runs other GR1 tasks, e.g.
# PnPPotatoToMicrowaveClose).
# Per-episode outcomes go to closed_loop/episodes/<label>_<base>.txt as
# "<k> <scene seed> <success>"; compare with closed_loop/paired_stats_robocasa.py.
set -u
: "${CONDITION:?set CONDITION}"
: "${SEED_BASE:?set SEED_BASE}"
case "$CONDITION" in
  baseline) SERVER=deployment/model_server/server_policy.py ;;
  wm_on)    SERVER=eval/robocasa/server_policy_worldmodel_on.py ;;
  wmvg)     : "${VG_STEPS:?set VG_STEPS}"
            SERVER=eval/robocasa/server_policy_wm_steps.py
            SERVER_EXTRA="--vg_steps $VG_STEPS" ;;
  conflict) : "${CMODE:?set CMODE (probe|cl)}"
            # Experiment 8: server_policy_conflict.py. probe: ALT colon list,
            # records to closed_loop/conflict_records/; cl: TEXT, FC (A|B), ALT
            SERVER=eval/robocasa/server_policy_conflict.py
            mkdir -p /home/3295540/LDA-1B/eval/robocasa/closed_loop/conflict_records
            if [ "$CMODE" = probe ]; then
              LABEL="${LABEL:-conflictprobe}"
              SERVER_EXTRA="--mode probe --alt ${ALT:-can:drawer} --records /home/3295540/LDA-1B/eval/robocasa/closed_loop/conflict_records/probe_${SEED_BASE}_${SLURM_JOB_ID}.jsonl"
            else
              : "${TEXT:?set TEXT}"; : "${FC:?set FC}"
              LABEL="${LABEL:-cfl${TEXT}${FC}${ALT:-can}}"
              SERVER_EXTRA="--mode cl --text_src $TEXT --forecast_src $FC --alt ${ALT:-can}"
            fi ;;
  *) echo "unknown CONDITION: $CONDITION" >&2; exit 2 ;;
esac
ulimit -t unlimited
SERVER_EXTRA="${SERVER_EXTRA:-}"
LABEL="${LABEL:-$CONDITION${VG_STEPS:-}}"
N_EPISODES="${N_EPISODES:-50}"
LDA_ROOT=/home/3295540/LDA-1B
OUT=$LDA_ROOT/eval/robocasa/closed_loop
ROBOCASA_ROOT=/mnt/beegfsnew/scratch/3295540/robocasa-eval/robocasa-gr1-tabletop-tasks
# CKPT (default: the authors' RoboCasa checkpoint) lets Experiment 11 evaluate
# its two finetunes (.../<run>/final_model/pytorch_model.pt; config and
# statistics are read from <run>/, two levels up, as for the default).
CKPT="${CKPT:-$LDA_ROOT/checkpoints/LDA-robocasa_run/checkpoints/LDA-robocasa.pt}"
echo "CKPT=$CKPT ENV_TASK=${ENV_TASK:-PnPCupToDrawerClose}"
PORT=$((20000 + SLURM_JOB_ID % 20000))   # unique per job: two jobs may share a node
SERVER_LOG=$OUT/server-${SLURM_JOB_ID}.log
mkdir -p "$OUT/episodes"
export EPISODE_SEED_BASE=$SEED_BASE
export EPISODE_LOG=$OUT/episodes/${LABEL}_${SEED_BASE}.txt
rm -f "$EPISODE_LOG"
# LOG_OBJS=1: per-episode displacement of every scene object (Experiment 8)
if [ -n "${LOG_OBJS:-}" ]; then export OBJ_LOG=$OUT/episodes/${LABEL}_${SEED_BASE}_objs.jsonl; rm -f "$OBJ_LOG"; fi
export HF_HOME=/mnt/beegfsnew/scratch/3295540/hf_cache
export DISPLAY=""
# Experiment 10: CLIENT=eval/robocasa/experiment10_displace/run_client_displace.py
# with DISPLACE_STEP / DISPLACE_DIST (cup displacement, per-episode log below)
if [ -n "${DISPLACE_STEP:-}" ]; then
  mkdir -p $LDA_ROOT/eval/robocasa/experiment10_displace/logs
  export DISPLACE_STEP DISPLACE_DIST="${DISPLACE_DIST:-0.05}"
  export DISPLACE_LOG=$LDA_ROOT/eval/robocasa/experiment10_displace/logs/${LABEL}_${SEED_BASE}.jsonl
  rm -f "$DISPLACE_LOG"
fi

cd "$LDA_ROOT"
/home/3295540/.conda/envs/lda_eval/bin/python "$SERVER" --ckpt_path "$CKPT" --port "$PORT" $SERVER_EXTRA > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
for i in $(seq 1 180); do
    if grep -q "server running" "$SERVER_LOG" 2>/dev/null; then echo "Server ready after ${i}0s"; break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "SERVER_DIED_EARLY"; cat "$SERVER_LOG"; exit 1; fi
    sleep 10
done

export PYTHONPATH="$LDA_ROOT:$ROBOCASA_ROOT:${PYTHONPATH:-}"
/home/3295540/.conda/envs/robocasa/bin/python \
  "${CLIENT:-eval/robocasa/launcher/run_client.py}" \
  --args.env_name gr1_unified/${ENV_TASK:-PnPCupToDrawerClose}_GR1ArmsAndWaistFourierHands_Env \
  --args.port "$PORT" \
  --args.n_episodes "$N_EPISODES" \
  --args.n_envs 1 \
  --args.max_episode_steps 720 \
  --args.n_action_steps "${N_ACT:-12}" \
  --args.video_out_path /mnt/beegfsnew/scratch/3295540/robocasa-eval/videos/exp_${LABEL}_${SEED_BASE}_${SLURM_JOB_ID} \
  --args.pretrained_path "$CKPT"
CLIENT_EXIT=$?
kill "$SERVER_PID" 2>/dev/null
echo "CLIENT_EXIT=$CLIENT_EXIT CONDITION=$CONDITION LABEL=$LABEL SEED_BASE=$SEED_BASE episodes_logged=$(wc -l < "$EPISODE_LOG")"
exit "$CLIENT_EXIT"
