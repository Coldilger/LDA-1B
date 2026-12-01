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
jobs (seed bases x000, x025). **Finished 2026-11-29.** `bank:same_task` and `bank:other_scene` are
queued by `~/slurm_util/gate_exp67lda.sh` once both banks hold 150
episodes. Analysis: `python analyze_exp67.py`.

## Results (2026-11-30; all 48 jobs `CLIENT_EXIT=0`, 150 episodes per condition)

Check: wm_on 62/150 vs control 62/150, +0.0 pp [-8.7, +8.7], p = 1

### Closed loop, paired with `control`

| condition | point | n | control | condition | diff [95% CI] | McNemar p | Holm p | lost / gained |
|---|---|---|---|---|---|---|---|---|
| `own_m2` own forecast, 2 decisions earlier | 6 | 150 | 62 | 66 | +2.7 pp [-3.3, +8.7] | 0.503 | 1 | 8 / 12 |
| `own_m1` own forecast, 1 decision earlier | 6 | 150 | 62 | 57 | -3.3 pp [-10.0, +3.3] | 0.424 | 1 | 15 / 10 |
| `own_p1` own forecast, 1 decision later (lookahead) | 6 | 150 | 62 | 56 | -4.0 pp [-12.0, +4.0] | 0.418 | 1 | 22 / 16 |
| `own_p2` own forecast, 2 decisions later (lookahead) | 6 | 150 | 62 | 59 | -2.0 pp [-10.0, +6.0] | 0.743 | 1 | 20 / 17 |
| `bank_same_task` same task, another scene of the set | 1 | 150 | 62 | 56 | -4.0 pp [-10.7, +2.7] | 0.362 | 1 | 18 / 12 |
| `EXP8_AB` same scene, another task (Experiment 8, AB) | 1 | 150 | 62 | 62 | +0.0 pp [-8.7, +8.7] | 1 | 1 | 23 / 23 |
| `bank_other_scene` other scene and task (milk to microwave) | 1 | 150 | 62 | 57 | -3.3 pp [-10.7, +4.0] | 0.487 | 1 | 19 / 14 |
| `real_m12` real frame t-12 (previous decision) | 6 | 150 | 62 | 32 | -20.0 pp [-29.3, -10.7] | 7.33e-05 | 0.000953 | 43 / 13 |
| `real_0` real frame t (now) | 6 | 150 | 62 | 35 | -18.0 pp [-26.0, -10.0] | 9.85e-05 | 0.00118 | 37 / 10 |
| `real_p4` real frame t+4 | 6 | 150 | 62 | 49 | -8.7 pp [-16.7, -0.7] | 0.0596 | 0.655 | 27 / 14 |
| `real_p16` real frame t+16 (trained horizon, oracle) | 6 | 150 | 62 | 52 | -6.7 pp [-14.0, +0.7] | 0.121 | 1 | 22 / 12 |
| `real_p48` real frame t+48 | 6 | 150 | 62 | 52 | -6.7 pp [-14.7, +0.7] | 0.132 | 1 | 23 / 13 |
| `real_p96` real frame t+96 | 6 | 150 | 62 | 57 | -3.3 pp [-12.7, +6.0] | 0.59 | 1 | 30 / 25 |

### Single decision (same state, same action noise)

| condition | episodes | decisions | d(donor, own) | floor d(own2, own) | donor − floor [95% CI] | token change donor / reseed | fallback | s / decision |
|---|---|---|---|---|---|---|---|---|
| `control` | 150 | 9000 | 0.0000 | 0.0023 | -0.0023 [-0.0027, -0.0019] | 0.00 / 0.30 | 0.0% | 0.96 |
| `own_m2` | 150 | 9000 | 0.0029 | 0.0021 | +0.0008 [+0.0002, +0.0017] | 0.34 / 0.30 | 3.3% | 0.94 |
| `own_m1` | 150 | 9000 | 0.0022 | 0.0020 | +0.0002 [-0.0001, +0.0004] | 0.32 / 0.30 | 1.7% | 0.97 |
| `own_p1` | 150 | 9000 | 0.0028 | 0.0019 | +0.0008 [+0.0005, +0.0012] | 0.32 / 0.30 | 1.7% | 0.86 |
| `own_p2` | 150 | 9000 | 0.0027 | 0.0018 | +0.0009 [+0.0006, +0.0012] | 0.34 / 0.29 | 3.3% | 0.86 |
| `bank_same_task` | 150 | 9000 | 0.0045 | 0.0020 | +0.0025 [+0.0019, +0.0033] | 0.63 / 0.29 | 0.0% | 0.95 |
| `bank_other_scene` | 150 | 9000 | 0.0046 | 0.0018 | +0.0027 [+0.0021, +0.0035] | 0.59 / 0.30 | 0.0% | 0.96 |
| `real_m12` | 150 | 9000 | 0.0127 | 0.0023 | +0.0104 [+0.0090, +0.0120] | 0.45 / 0.30 | 1.7% | 0.95 |
| `real_0` | 150 | 9000 | 0.0138 | 0.0025 | +0.0113 [+0.0097, +0.0133] | 0.44 / 0.30 | 0.0% | 0.97 |
| `real_p4` | 150 | 9000 | 0.0154 | 0.0026 | +0.0127 [+0.0090, +0.0180] | 0.46 / 0.30 | 0.0% | 0.95 |
| `real_p16` | 150 | 9000 | 0.0054 | 0.0019 | +0.0035 [+0.0030, +0.0041] | 0.45 / 0.29 | 1.7% | 0.95 |
| `real_p48` | 150 | 9000 | 0.0083 | 0.0020 | +0.0064 [+0.0056, +0.0073] | 0.46 / 0.30 | 5.0% | 0.95 |
| `real_p96` | 150 | 9000 | 0.0091 | 0.0019 | +0.0072 [+0.0065, +0.0080] | 0.47 / 0.30 | 11.7% | 0.96 |

(`EXP8_AB` is Experiment 8's own run, not rerun here.)

**What this shows.**
1. **Replaced or re-timed forecasts do not measurably change success.** Own
   forecasts 1-2 decisions earlier or later, another scene's forecast and
   another task's forecast are all within -4.0 ... +2.7 pp of `control`,
   p >= 0.36. The intervals allow losses of up to 12 pp, so this bounds the
   effect, it does not show that there is none.
2. **Real frames that contain no future cost success.** The current frame
   (`real:0`) -18.0 pp [-26.0, -10.0], Holm p = 0.0012, and the previous
   decision's frame (`real:-12`) -20.0 pp [-29.3, -10.7], Holm p = 0.00095,
   are the only two conditions that survive the correction. So in this mode
   the content of the next-observation slot can change success, unlike in
   F1-VLA, where no replacement did.
3. **The true future does not help.** The frame at the trained horizon
   (`real:+16`, oracle) is -6.7 pp [-14.0, +0.7], p = 0.12, i.e. not above
   the own forecast; `real:+4` is -8.7 pp, unadjusted p = 0.060.
4. Single decision: real frames move the action most (`real:-12`, `real:0`,
   `real:+4`: 5-6x the reseeding floor; `real:+16` ~3x, `real:+48` and
   `real:+96` 4-5x); bank donors ~2x, own forecasts 1.1-1.6x.

**Not settled:** why `real:0` and `real:-12` hurt. Diagnostics below.

## Why do real frames without a future hurt? (2026-11-30, in progress)

1. **The input route is not the cause.** `server_policy_probe.py`
   (`PROBE_PANEL=1`, job 801432, 180 decisions, scenes 1000-1002): the
   current frame given as encoded tokens and through the oracle path gives
   the same action (mean distance 9e-6, largest single difference 1.9e-3,
   vs 9.8e-3 to the own forecast's action).
2. **No axis-order bug.** `video_gen` does not transpose the images to
   channels-first, `predict_action` does (authors' commit 24a648c fixed only
   the latter). The result is identical: the forecast is the same to the bit
   with channels-first images (180 decisions), and `diag_axis.py` (job 801468)
   shows that the DINOv3 processor gives the same pixels for both layouts
   (difference 0; with height and width swapped it differs by 4.5).
3. **The arm does not move less.** Saved records (`analyze_motion.py`,
   `analyze_hand.py`; own and donor chunk on the same state and noise): the
   donor's arm travel is 1.00 x the own chunk's in every condition, so a
   "nothing should move" reading is not supported by the arm's path length.
   The chunk end is 4% short along its own direction for `real:0`, `real:-12`
   (3% `real:+4`, 0% `real:+16`).
4. **The distance `d` is 87-100% hand dimensions** (a finger dimension is
   +-1, so one flip is a distance of 2). Flips themselves are rare exceptions:
   109 of 11,669 own hand flips are missing from the `real:0` chunk (20 the
   other way), 64 of 11,560 for `real:-12` (5), 212 of 11,945 for `real:+4`
   (11); other conditions are mostly balanced. So a missed hand opening or
   closing is a candidate, but the records are observational.

| condition | eps | arm travel ratio donor/own | arm 'along' | hand ratio | d^2 share arm / hand / waist | executed arm path vs control (same scenes) | executed hand path vs control |
|---|---|---|---|---|---|---|---|
| `control` | 150 | 1.000 | +0.000 | 1.000 | 0.00 / 0.00 / 0.00 | 1.000 | 1.000 |
| `own_m2` | 150 | 0.999 | -0.001 | 0.998 | 0.00 / 1.00 / 0.00 | 1.000 | 0.998 |
| `own_m1` | 150 | 1.000 | -0.000 | 0.998 | 0.00 / 1.00 / 0.00 | 1.000 | 1.005 |
| `own_p1` | 150 | 1.000 | -0.001 | 1.001 | 0.13 / 0.87 / 0.00 | 1.002 | 0.988 |
| `own_p2` | 150 | 1.000 | -0.001 | 0.998 | 0.07 / 0.93 / 0.00 | 1.001 | 0.980 |
| `bank_same_task` | 150 | 1.000 | +0.001 | 0.997 | 0.01 / 0.99 / 0.00 | 1.000 | 1.001 |
| `bank_other_scene` | 150 | 0.996 | -0.003 | 1.005 | 0.02 / 0.98 / 0.00 | 0.999 | 1.009 |
| `real_m12` | 150 | 1.003 | -0.037 | 0.995 | 0.03 / 0.97 / 0.00 | 0.997 | 0.894 |
| `real_0` | 150 | 1.001 | -0.040 | 0.992 | 0.02 / 0.98 / 0.00 | 0.997 | 0.908 |
| `real_p4` | 150 | 1.005 | -0.029 | 0.976 | 0.01 / 0.99 / 0.00 | 1.002 | 0.949 |
| `real_p16` | 150 | 1.009 | +0.002 | 1.002 | 0.02 / 0.98 / 0.00 | 1.007 | 1.010 |
| `real_p48` | 150 | 1.008 | -0.004 | 1.011 | 0.04 / 0.96 / 0.00 | 1.003 | 0.949 |
| `real_p96` | 150 | 1.011 | -0.005 | 1.007 | 0.11 / 0.89 / 0.00 | 1.010 | 0.944 |

| condition | own hand flips | donor does not flip | donor flips, own does not | lag donor-own (steps, both flip) | first hand switch, mean step (control same scenes) | paired diff |
|---|---|---|---|---|---|---|
| `control` | 12113 | 0 | 0 | +0.00 | 2.6 | +0.0 |
| `own_m1` | 12175 | 12 | 8 | +0.01 | 2.6 | +0.0 |
| `own_p1` | 12083 | 4 | 9 | -0.00 | 2.5 | -0.1 |
| `bank_same_task` | 12171 | 19 | 13 | +0.00 | 2.5 | -0.1 |
| `bank_other_scene` | 12166 | 0 | 34 | -0.03 | 2.5 | -0.1 |
| `real_m12` | 11560 | 64 | 5 | +0.06 | 2.6 | +0.1 |
| `real_0` | 11669 | 109 | 20 | +0.07 | 2.6 | +0.1 |
| `real_p4` | 11945 | 212 | 11 | +0.07 | 2.5 | -0.0 |
| `real_p16` | 12195 | 14 | 15 | +0.01 | 2.4 | -0.1 |
| `real_p48` | 11768 | 17 | 40 | +0.01 | 2.6 | +0.0 |
| `real_p96` | 11789 | 50 | 36 | +0.02 | 2.5 | -0.0 |

("First hand switch" in the second table is dominated by the initial hand
command, 2.6 steps in every condition, and carries no information.)

**Direct test (predictions fixed before seeing outcomes; done 2026-12-01).**
The action of `real:0` was executed only in some dimensions and the own action
in the others, closed loop, 150 scenes each, same seeds (jobs 801469-801474,
all complete; the server asserts at every decision that the rebuilt own chunk
equals the recorded one, no assertion failed). `hand` = dims 14-25 from
`real:0`; `arm` = dims 0-13 (arms) **and 26-28 (waist)** from `real:0`.
Prediction: if the loss sits in the hand, `hand` is near `real:0` (35/150) and
`arm` near `control` (62/150), and vice versa. `python analyze_mix.py`:

| executed from `real:0` | paired with | base | condition | diff [95% CI] | p | Holm p | lost / gained |
|---|---|---|---|---|---|---|---|
| hand dims | `control` | 62 | 59 | -2.0 pp [-6.7, +3.3] | 0.607 | 0.607 | 9 / 6 |
| hand dims | `real:0` | 35 | 59 | +16.0 pp [+8.0, +24.0] | 0.000388 | 0.00116 | 10 / 34 |
| arm + waist dims | `control` | 62 | 30 | -21.3 pp [-30.0, -13.3] | 3.3e-06 | 1.3e-05 | 40 / 8 |
| arm + waist dims | `real:0` | 35 | 30 | -3.3 pp [-7.3, +0.0] | 0.18 | 0.359 | 7 / 2 |

**The loss sits in the arm + waist dimensions, not in the hand.** The arm/waist
part of the `real:0` action reproduces the whole drop; the hand part alone does
not differ measurably from `control`. The guess above (a missed hand opening or
closing) is rejected, although the hand carries 98% of d^2: distance in action
space is a poor guide to what the closed loop depends on. Arms and waist were
not separated. *Why* the arm/waist command is worse is not shown: the chunk end
is ~4% short along its own direction (item 3), which fits a reading "the arm
stops short", but no test of it was run.

The `real:0` action and the own action come from the same state and noise only
at the same decision; the mixed runs therefore differ from both reference runs
in their trajectory after the first decision, as every closed-loop condition does.
