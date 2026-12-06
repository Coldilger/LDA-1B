# LDA-1B on RoboCasa (PnPCupToDrawerClose, GR1): Experiments 8 and 9

Same paired protocol as Experiment 1 (`paired_baseline_vs_wm_on.md`):
150 episodes, scene seeds 1000–1049 / 2000–2049 / 3000–3049 fixed per
episode, `paired_stats_robocasa.py` (Wilson, stratified bootstrap, exact
McNemar). Server variants in `../server_policy_wm_steps.py` and
`../server_policy_conflict.py`, conditions in `closed_loop.slurm`, jobs in
`jobs_exp9.txt` and `~/slurm_util/queue_done.txt`. The world-model-on mode
(video_gen → inverse dynamics) is our composition of two trained tasks,
not an inference mode of the authors.

## Experiment 9 — compute vs. performance (advisor's point 4), 2026-11-20

The forecast's denoising steps are varied (the action is always denoised
with the checkpoint's 4 steps). Latency: every decision of every episode,
H100 NVL (`LATENCY_MS` in the server logs).

| condition | forecast steps | success | paired diff vs no forecast [95% CI] | vs 4 steps [95% CI] | latency median (p95), ms |
|---|---|---|---|---|---|
| no forecast (authors' policy) | 0 | 67/150 = 44.7% | — | — | 256.9 (258.5) |
| world model on | 1 | 57/150 = 38.0% | −6.7 pp [−16.0, +2.0], p = 0.19 | −3.3 pp [−12.7, +6.0], p = 0.57 | 333.8 (336.1) |
| world model on (Exp 1) | 4 | 62/150 = 41.3% | −3.3 pp [−12.7, +6.0], p = 0.58 | — | 430.1 (432.3) |
| world model on | 16 | 63/150 = 42.0% | −2.7 pp [−12.0, +6.0], p = 0.68 | +0.7 pp [−8.0, +9.3], p = 1.00 | 802.6 (806.2) |

Latencies of the 0- and 4-step rows come from 5-episode timing runs on the
same GPU type (`timevg0`, `timevg4`; 304 decisions each); their success
numbers are the 150-episode Experiment 1 runs.

**What this shows.** Generating the forecast costs 77–546 ms per decision
(+30% to +212%) and no amount of it changes success measurably; every
world-model-on variant is within noise of the policy that does not forecast
at all. Consistent with Experiment 1's internals (the action head barely
reacts to the forecast slot).

### Replanning frequency (2026-12-06)

The deployed policy plans 16 actions per decision and executes 12
(`n_action_steps`, authors' README). Here 4, 8 or all 16 are executed
before the next decision (`N_ACT` in `closed_loop.slurm`,
`jobs_exp9_replan.txt`; world model on, 4 forecast steps). Same 150 scenes,
paired with the Experiment 1 world-model-on run (`wm_on`). 9 jobs, all
`CLIENT_EXIT=0`, 50 episodes each; `python paired_stats_robocasa.py wm_on
wm_on_act{4,8,16}`. Latency per decision does not depend on how many
actions are executed; the deployed 430 ms is used for the time per
executed action.

| executed per decision | success | paired diff vs deployed [95% CI] | McNemar p | lost / gained | inference time per executed action, ms |
|---|---|---|---|---|---|
| 4 | 65/150 = 43.3% [35.7, 51.3] | +2.0 pp [−7.3, +11.3] | 0.78 | 25 / 28 | 108 |
| 8 | 56/150 = 37.3% [30.0, 45.3] | −4.0 pp [−13.3, +5.3] | 0.47 | 27 / 21 | 54 |
| **12 (deployed)** | 62/150 = 41.3% [33.8, 49.3] | — | — | — | 36 |
| 16 | 54/150 = 36.0% [28.8, 43.9] | −5.3 pp [−14.0, +3.3] | 0.30 | 27 / 19 | 27 |

**What this shows.** From replanning three times as often as deployed to
executing the whole plan, success stays within noise of the deployed
setting; the intervals do not rule out differences of about ±10 pp.

## Experiment 8 — instruction–foresight conflict (advisor's point 7), 2026-11-20

Design as in F1-VLA's `eval/bridge/experiment8_conflict`. The instruction
reaches LDA's action head directly (the Qwen-VL features of image +
instruction are the MM-DiT's text tokens) and through the forecast
(video_gen is conditioned on the same features). A = the env's
instruction, "unlocked_waist: pick up the cup, place it into the drawer and
close the drawer"; B keeps the prefix and changes only the task words.
Forecast seed and action-noise seed are shared by all cells of a decision.

### Single decisions (1,219 decisions, 20 episodes, seed base 1000)

`conflict_records/probe_1000_777251.jsonl`; `analyze_conflict.py`
(bootstrap over decisions). Noise floor: another forecast seed under A
changes the forecast by 30% and the action by d = 0.0019 [0.0016, 0.0024].

| B | forecast change A→B | d(BB, AA) | d(AB, AA) | d(BA, BB) | follow(AB) | follow(BA) |
|---|---|---|---|---|---|---|
| "…pick up the **can**, place it into the drawer and close the drawer" | 0.165 | 0.099 | 0.0017 | 0.0019 | 0.014 [0.013, 0.016] | 0.016 [0.015, 0.017] |
| "…close the drawer" | 0.128 | 0.040 | 0.0012 | 0.0014 | 0.029 [0.027, 0.030] | 0.030 [0.029, 0.032] |

(d in normalised action units, mean over the 16-step chunk. A first smoke
run whose B lacked the env's prefix is kept apart in
`conflict_records/smoke_noprefix/` and not used.)

### Closed loop (B = can, 150 episodes per cell)

| text read by the action head | forecast generated under | success (task A) | vs text A / forecast A [95% CI] |
|---|---|---|---|
| A | A (= world model on, Exp 1) | 62/150 = 41.3% | — |
| A | B | 62/150 = 41.3% | +0.0 pp [−8.7, +8.7], p = 1.00 |
| B | A | 36/150 = 24.0% | −17.3 pp [−27.3, −7.3], p = 0.0016 |
| B | B | 39/150 = 26.0% | −15.3 pp [−24.7, −6.0], p = 0.0032 |

text B / forecast B → text B / forecast A: −2.0 pp [−8.0, +4.0], p = 0.66.

**What this shows.** The text the action head reads decides the behaviour:
changing it to "can" costs ~16 pp of cup-task success whichever forecast
is used, and swapping the forecast changes nothing (single decisions: a
forecast made under B moves the action as much as a re-drawn forecast
under A; follow 0.01–0.03). The same picture as F1-VLA, the opposite of
mimic-video. RoboCasa scores only task A, so the closed loop shows that A
is carried out less often under B, not where the robot goes instead.

### Closed loop (B = close the drawer, 150 episodes per cell), 2026-12-05

Jobs in `jobs_exp8_drawer.txt`; `analyze_conflict.py --alt drawer`
(`analyze_conflict_drawer-809969.out`).

| text read by the action head | forecast generated under | success (task A) | vs text A / forecast A [95% CI] |
|---|---|---|---|
| A | A (= world model on, Exp 1) | 62/150 = 41.3% [33.8, 49.3] | — |
| A | B | 61/150 = 40.7% [33.1, 48.7] | −0.7 pp [−8.7, +7.3], p = 1.00 |
| B | A | 50/150 = 33.3% [26.3, 41.2] | −8.0 pp [−18.0, +2.0], p = 0.16 |
| B | B | 59/150 = 39.3% [31.9, 47.3] | −2.0 pp [−11.3, +7.3], p = 0.78 |

text B / forecast B → text B / forecast A: −6.0 pp [−12.7, +0.7], p = 0.12.

No cell differs significantly from the control. "Close the drawer" is the
last subgoal of A, so text B does not pull the robot away from A (unlike
B = can, −15 to −17 pp); swapping the forecast again changes nothing
significant. This B cannot separate the two routes and is kept as a past
run, not used in the summary.

### Limitation, and a check with an object that is present (2026-12-04)

The cup scene has no second goal the model can carry out: no can is ever
present (objects: the cup, 1–4 back-edge vegetables, 0–1 toaster, 0–1
plant, the drawer), and RoboCasa scores only task A. B = "…pick up the
**vegetable**, place it into the drawer and close the drawer" was tried as
a B whose object is present: 6 episodes, text B / forecast B, seed base
1000, per-object displacement logged (`LOG_OBJS=1`, `OBJ_LOG` in
`launcher/seeded_episodes.py`; `episodes/cflBBveg_smoke_1000_objs.jsonl`,
job 807130). The cup moved 9–53 cm in 6/6 episodes; a vegetable moved more
than 1.5 cm in 1/6 (a potato, 70 cm, not visibly grasped in the video);
task A succeeded in 1/6. The model does not follow this B either, so no
full run was made.

The forecast swap is small as well (`probe_1000_777251.jsonl`, bootstrap
over decisions): the forecast under B differs from the forecast under A by
0.165 [0.161, 0.169] (B = can) and 0.128 [0.124, 0.133] (B = close the
drawer), relative L2, while a forecast under A with another noise seed
differs by 0.296 [0.290, 0.302]. The experiment therefore shows that the
text LDA-1B reads disturbs the action and the forecast does not, but not
that either drives the robot towards B.
