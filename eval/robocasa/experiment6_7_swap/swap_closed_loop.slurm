#!/bin/bash
#SBATCH --job-name=lda_exp67
#SBATCH --partition=medium_gpunew
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/LDA-1B/eval/robocasa/experiment6_7_swap/logs/swap-%j.out
# Experiments 6-7 for LDA-1B (README.md beside this file): one SWAP condition
# on scene seeds SEED_BASE .. SEED_BASE + N_EPISODES - 1, world model on.
# Same settings as ../closed_loop/closed_loop.slurm (authors' RoboCasa
# checkpoint, cup task, 720 control steps, 12 executed per decision).
#   SWAP        control | own:-2 | own:-1 | own:+1 | own:+2 | bank:same_task |
#               bank:other_scene | real:-12 | real:0 | real:+4 | real:+16 |
#               real:+48 | real:+96
#   SEED_BASE   1000 | 2000 | 3000 (or e.g. 1025 with N_EPISODES=25 to split a set)
#   N_EPISODES  default 50
#   ENV_TASK    default PnPCupToDrawerClose; PnPMilkToMicrowaveClose for the
#               other-scene bank (SWAP=control, LABEL=exp67bank_other)
#   LABEL       default exp67_<swap> (':' -> '_', '+' -> 'p', '-' -> 'm')
#   SERVER_PY   default server_policy_swap.py; server_policy_probe.py with PROBE_MIX / PROBE_PANEL (diagnostic)
#   BANK_STORE  1: save own forecasts (control run -> bank:same_task; bank run)
#   BANK_SAME, BANK_OTHER  bank dirs (default outputs/exp67/banks/exp67_control, .../exp67bank_other)
# Outcomes: ../closed_loop/episodes/<LABEL>_<SEED_BASE>.txt (paired_stats_robocasa.py);
# per-decision records and banks on scratch: outputs/exp67/{records,banks}/.
set -u
: "${SWAP:?set SWAP}"
: "${SEED_BASE:?set SEED_BASE}"
ulimit -t unlimited
N_EPISODES="${N_EPISODES:-50}"
ENV_TASK="${ENV_TASK:-PnPCupToDrawerClose}"
TAG=$(echo "$SWAP" | sed 's/:/_/; s/+/p/; s/-/m/')
LABEL="${LABEL:-exp67_$TAG}"
LDA_ROOT=/home/3295540/LDA-1B
HERE=$LDA_ROOT/eval/robocasa/experiment6_7_swap
OUT=$LDA_ROOT/eval/robocasa/closed_loop
STORE=$LDA_ROOT/outputs/exp67
ROBOCASA_ROOT=/mnt/beegfsnew/scratch/3295540/robocasa-eval/robocasa-gr1-tabletop-tasks
CKPT="${CKPT:-$LDA_ROOT/checkpoints/LDA-robocasa_run/checkpoints/LDA-robocasa.pt}"
PORT=$((20000 + SLURM_JOB_ID % 20000))
SERVER_LOG=$HERE/logs/server-${SLURM_JOB_ID}.log
mkdir -p "$OUT/episodes" "$HERE/logs" "$STORE/records" "$STORE/banks"
export EPISODE_SEED_BASE=$SEED_BASE
export EPISODE_LOG=$OUT/episodes/${LABEL}_${SEED_BASE}.txt
rm -f "$EPISODE_LOG"
export HF_HOME=/mnt/beegfsnew/scratch/3295540/hf_cache
export DISPLAY=""
export SWAP
echo "SWAP=$SWAP LABEL=$LABEL SEED_BASE=$SEED_BASE N_EPISODES=$N_EPISODES ENV_TASK=$ENV_TASK CKPT=$CKPT"

EXTRA="--records $STORE/records/${LABEL}_${SEED_BASE}"
[ "${BANK_STORE:-0}" = 1 ] && EXTRA="$EXTRA --bank_store $STORE/banks/$LABEL"
EXTRA="$EXTRA --bank_same ${BANK_SAME:-$STORE/banks/exp67_control} --bank_other ${BANK_OTHER:-$STORE/banks/exp67bank_other}"

# Experiment 10: DISPLACE_STEP / DISPLACE_DIST turn on the cup displacement in
# run_client_swap.py (SWAP=control or stale:<k_D>:<n>)
if [ -n "${DISPLACE_STEP:-}" ]; then
  mkdir -p $LDA_ROOT/eval/robocasa/experiment10_displace/logs
  export DISPLACE_STEP DISPLACE_DIST="${DISPLACE_DIST:-0.05}"
  export DISPLACE_LOG=$LDA_ROOT/eval/robocasa/experiment10_displace/logs/${LABEL}_${SEED_BASE}.jsonl
  rm -f "$DISPLACE_LOG"
fi
cd "$LDA_ROOT"
/home/3295540/.conda/envs/lda_eval/bin/python "$HERE/${SERVER_PY:-server_policy_swap.py}" --ckpt_path "$CKPT" --port "$PORT" \
  --swap "$SWAP" --seed_base "$SEED_BASE" $EXTRA > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
for i in $(seq 1 180); do
    if grep -q "server running" "$SERVER_LOG" 2>/dev/null; then echo "Server ready after ${i}0s"; break; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "SERVER_DIED_EARLY"; cat "$SERVER_LOG"; exit 1; fi
    sleep 10
done

export PYTHONPATH="$LDA_ROOT:$ROBOCASA_ROOT:${PYTHONPATH:-}"
/home/3295540/.conda/envs/robocasa/bin/python "$HERE/run_client_swap.py" \
  --args.env_name gr1_unified/${ENV_TASK}_GR1ArmsAndWaistFourierHands_Env \
  --args.port "$PORT" \
  --args.n_episodes "$N_EPISODES" \
  --args.n_envs 1 \
  --args.max_episode_steps 720 \
  --args.n_action_steps 12 \
  --args.video_out_path /mnt/beegfsnew/scratch/3295540/robocasa-eval/videos/exp67_${LABEL}_${SEED_BASE}_${SLURM_JOB_ID} \
  --args.pretrained_path "$CKPT"
CLIENT_EXIT=$?
kill "$SERVER_PID" 2>/dev/null
grep -c "done:" "$SERVER_LOG" | sed 's/^/server_episodes_done=/'
echo "CLIENT_EXIT=$CLIENT_EXIT SWAP=$SWAP LABEL=$LABEL SEED_BASE=$SEED_BASE episodes_logged=$(wc -l < "$EPISODE_LOG")"
