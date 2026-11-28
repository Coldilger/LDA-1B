# Experiments 6–7 — Graded and horizon-shifted foresight replacement (LDA-1B, RoboCasa)

**Questions (advisor's points 1 and 6).** (6) Replace the forecast with one
from the same task and scene, another task in the same scene, or an
unrelated scene: how wrong must the forecast be before the action changes?
(7) Feed a forecast made for an earlier or later moment: does the *timing*
of the predicted future matter? Method: interchange interventions (Geiger
et al., 2021), extending Experiment 1's world-model-on composition and
Experiment 2's oracle (the real future frame) into graded scales. Same
design as F1-VLA's `eval/bridge/experiment6_7_swap` (results there:
no replacement changes F1-VLA's success).

## Which mode

The deployed LDA-1B policy (world model off) never reads a forecast: the
policy task's next-observation slot holds learned tokens. Replacing a
forecast therefore cannot change it, by construction. The experiment runs
in the **world-model-on mode** of Experiments 1, 8 and 9 (our composition of
two trained tasks, thesis Section 3.3): `video_gen()` forecasts the latent
next observation (DINOv3 tokens of the frame 16 control steps ahead,
`future_obs_index: 16`), and the inverse-dynamics task predicts the action
chunk from the current observation and that forecast
(`predict_action(..., inverse_dynamics_next_obs_tokens=...)`). In this mode
the world model is the only route by which a predicted future can reach the
action. Reference: world-model-on 62/150 vs deployed 67/150 (Experiment 1).

Everything runs **in the closed loop**: the robot executes the action
decoded with the replaced forecast, on the 150 paired episodes of the
RoboCasa experiments (cup task `PnPCupToDrawerClose`, scene seeds
1000–1049, 2000–2049, 3000–3049; `../closed_loop`). Each condition is
paired with `control` (below). The single-decision effect is recorded in the
same runs.

## What is replaced

At every decision (12 executed control steps of the 16-step chunk):

| `SWAP` | donor of the next-observation tokens | point |
|---|---|---|
| `control` | the decision's own forecast, fed back through the same hook (must reproduce the own action exactly) | check |
| `own:-2`, `own:-1` | this episode's own forecast from 2 / 1 decisions earlier (24 / 12 steps) | 6 (earlier), 1 (same episode) |
| `own:+1`, `own:+2` | the forecast the normal policy makes 1 / 2 decisions later (lookahead) | 6 (later) |
| `bank:same_task` | the control run's own forecast in the next scene of the set (scene seed g+1), same decision index | 1 |
| *(Experiment 8)* | same scene, another task: forecast generated under "pick up the can …" / "close the drawer" — Experiment 8's cell AB, 62/150, +0.0 pp against world-model-on | 1 |
| `bank:other_scene` | own forecast of a run on another trained task, `PnPMilkToMicrowaveClose` (milk, microwave instead of drawer), same scene seed and decision index | 1 |
| `real:-12`, `real:0` | the real camera frame of the previous decision / now | 6 |
| `real:+4` | the real frame 4 steps ahead | 6 |
| `real:+16` | the real frame 16 steps ahead: the horizon LDA-1B was trained to forecast, i.e. a closed-loop oracle | 6 |
| `real:+48`, `real:+96` | real frames 3× / 6× the trained horizon ahead (lookahead) | 6 |

Real frames go through Experiment 2's oracle path
(`predict_action(oracle_future_imgs=...)`): the action head encodes them
with its own DINOv3 exactly as it encodes the current frame. Forecast
donors are used as tokens. Bank donors are time matched (same decision
index), so the graded scale is about scene and task, not about the phase of
the episode; a shorter donor episode gives its last decision (flagged).

**Seeds.** Forecast seed `100000 + 2 (1000 g + k)`, action-noise seed
`200000 + 1000 g + k` for decision k of scene seed g, shared by all
conditions: differences come only from the donor.

**Lookahead.** In the closed loop the future does not exist yet, so it is
simulated (`lookahead.py`, `run_client_swap.py`), as F1-VLA does with a
replayed second environment. Here a second, independent environment (the
twin) is reset on the main episode's scene seed and, before each decision,
put into the main environment's exact current state: MuJoCo's full
integration state (`mj_getState` / `mj_setState`, `mjSTATE_INTEGRATION`),
every numeric leaf of the robosuite env's Python object graph (controller
goals and torques, robot buffers, observable caches, step counters), and the
observation history. The normal policy (own forecast, with the seeds the
control would use at those decisions) then drives the twin step by step,
and the frame h steps ahead is captured. The main environment is never
touched.

**Exactness (no model, 2026-11-28).** `diag_lookahead.py` runs one episode
(scene 1000, 30 decisions, a fixed open-loop arm sweep) plain, with a
lookahead of 8 decisions (96 steps) before every decision, and plain again:

| check | max difference (state / frame) |
|---|---|
| main episode with lookahead vs without | 0 / 0 |
| twin's predicted state at +1 … +8 decisions vs the state the main env then reaches | 0 / 0 at every horizon (job 797379) |
| two resets with the same scene seed | 0 / 0 |

Two earlier versions failed this check and were dropped:
1. Deep-copying the environment chain with the physics shared (job 797325):
   the main episode diverged from the second decision on (robosuite keeps
   numpy views into the sim data and sensor closures bound to the original
   env, which a deep copy breaks).
2. Twin without the Python-state transplant, and with an `mj_forward` after
   `mj_setState` (jobs 797364, 797371, 797377): `mj_forward` re-solves the
   contacts and overwrites the solver's warm start, so the twin started with
   a state off by 8.7 in `qacc_warmstart`; positions differed by 1e-14 for 3
   steps and by 1e-4 after 5, through contacts. Without it, the lockstep test
   `diag_firststep.py` (job 797378) gives 0 at every step;
   `diag_pystate.py` (job 797370) lists the Python leaves that differ without
   the transplant (175) and with it (0).

Time: 3.8 s per 96-step lookahead without the model.

## Recorded per decision

`outputs/exp67/records/<label>_<seed base>/episode_<g>.npz` (scratch): the
action (12 executed steps × 29 used dimensions, normalised) decoded with the
own forecast and with the donor from the same action noise (single-decision
effect `d(donor, own)`), a second own forecast from another seed (noise
floor `d(own2, own)`), the relative change of the next-observation tokens
(donor vs own, and reseeded vs own), fallback flag, lookahead steps,
timing. Episode outcomes: `../closed_loop/episodes/<label>_<seed base>.txt`.

## Files

| file | role |
|---|---|
| `server_policy_swap.py` | policy server: own / reseeded / donor forecasts, records, banks |
| `run_client_swap.py` | the authors' client with the lookahead and request tags |
| `lookahead.py` | environment copy with shared physics, state snapshot |
| `diag_lookahead.py`, `diag_lookahead.slurm` | exactness of the simulated future, no model |
| `diag_firststep.py`, `diag_pystate.py` (+ `.slurm`) | lockstep first-divergence test; Python-state diff |
| `swap_closed_loop.slurm` | one condition × scene set |

## Status

**Lookahead exact** (2026-11-28, no model; section "Exactness" above).

**Smoke runs with the model (2026-11-28, scene seeds 1000–1001, 2 episodes
each; `jobs_smoke.txt`, labels `exp67smoke_*`, `exp67smoke2_*`):** all
`CLIENT_EXIT=0`, 2 episodes logged.
- `control`: `d(donor, own) = 0.0000` over 120 decisions — the hook
  reproduces the own action exactly.
- Fallbacks only where the donor cannot exist: `own:-1` and `real:-12` at
  the first decision, `own:+1` and `real:+16` at the last (1.7%),
  `real:+96` at the last 8 decisions (11.7%; episodes always run 720 steps,
  success does not end them).
- A bug found and fixed here: the first `real:+16` smoke (job 797398,
  cancelled) read the horizon key as "+16" while the client sends "16", so
  every decision fell back to the current frame; rerun 797411 has no
  fallback but the last decision.
- Determinism across jobs: the smoke `bank:same_task` run fell back (smoke
  bank of 2 scenes) to the control run's own forecast for the same scene and
  decision, and got it back to 0.000 relative change (action 1e-5, float16
  storage).
- First single-decision numbers (2 episodes, not results): replaced
  forecasts from the same task move the action about as much as reseeding
  (`d` 0.0014 vs floor 0.0014; `own:+1` +0.0003), the other scene ~2× the
  floor, real frames 4–9× (`real:+16` 0.0073, `real:0` 0.0117).
- Time per episode (H100, incl. lookahead): ~1.7 min without lookahead,
  ~3 min for `real:+16`, ~7 min for `real:+96`.

**Full runs (submitted 2026-11-28 via `~/slurm_util/feeder.sh`, labels
`lda67_*` in `~/slurm_util/queue_done.txt`):** 13 conditions × scene sets
1000/2000/3000 × 50 episodes, plus the other-scene bank (`exp67bank_other`,
`PnPMilkToMicrowaveClose`); `real:+48` and `real:+96` split into 25-episode
jobs (seed bases x000, x025). `bank:same_task` and `bank:other_scene` are
queued by `~/slurm_util/gate_exp67lda.sh` once both banks hold 150
episodes. Analysis: `python analyze_exp67.py`.

**Interim (2026-11-28 23:45, 11 of 42 phase-A jobs done; not results).**
`control` reproduces the own action exactly (d = 0 over 6,000 decisions)
and is 44/100 vs world-model-on 40/100 on the same scenes (p = 0.57).
Closed loop so far, paired with `control`: `own:+1` +2.0 pp (n = 50),
`real:+48` +0.0 pp (n = 50), `real:+96` +10.0 pp [−4, +24] (n = 50,
p = 0.30); none significant. Single decision: own forecasts from 1–2
decisions later move the action little above the floor (+0.0007), real
frames 48/96 steps ahead by +0.006–0.007 (3–4× the floor).
