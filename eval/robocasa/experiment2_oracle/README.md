# Experiment 2 - Oracle injection, LDA-1B (recomputed 2026-12-01)

Replaces the withdrawn numbers of `eval/bridge/experiment2_oracle/ORACLE_EXPERIMENT.md`.
At every decision of a normal rollout (the deployed policy drives the robot),
the action is recomputed on the same observation and the same action noise with
other contents of the next-observation slot (`server_policy_exp2.py`; records:
`outputs/exp2/records`, logs `logs/`):

| condition | slot |
|---|---|
| `policy` (reference) | the deployed policy (no forecast, placeholder tokens) |
| `policy2` | the same, other action noise (noise floor) |
| `wm_on`, `wm_on2` | the model's own forecast, two draws |
| `oracle` | the real frame 16 steps ahead (the trained horizon, from an exact copy of the simulator) |
| `real0` | the current frame |
| `oracle_oth` | the real +16 frame of the previous episode at the same decision |

150 scenes of `PnPCupToDrawerClose` (seeds 1000-1049, 2000-2049, 3000-3049;
jobs 801661-801666, all complete), 9000 decisions (70/150 successes). 8850 are
used: the last decision of an episode has no future (150 `fallback` records);
`oracle_oth` needs a previous episode (8496). Distance: `|a - policy|_F / |policy|_F` over
the executed 12 steps x 29 dims (normalised absolute joint targets, so small
percentages). Intervals: bootstrap over episodes. `python analyze_exp2.py exp2_oracle`
(job 803484, `exp2_oracle_summary.json`).

| condition | n | mean [95% CI] | median | p90 | p99 | max | >1% | >5% |
|---|---|---|---|---|---|---|---|---|
| policy2 | 8850 | 1.58% [1.47, 1.71] | 0.90% | 1.08% | 34.4% | 92.5% | 18.3% | 2.6% |
| wm_on | 8850 | 0.22% [0.20, 0.25] | 0.14% | 0.18% | 0.73% | 47.3% | 0.7% | 0.4% |
| wm_on2 | 8850 | 0.23% [0.20, 0.28] | 0.14% | 0.18% | 0.70% | 66.0% | 0.6% | 0.3% |
| oracle | 8850 | 0.29% [0.25, 0.33] | 0.13% | 0.16% | 2.4% | 72.5% | 2.1% | 0.5% |
| real0 | 8850 | 0.65% [0.58, 0.72] | 0.13% | 0.23% | 20.9% | 91.1% | 3.3% | 1.8% |
| oracle_oth | 8496 | 0.50% [0.41, 0.61] | 0.15% | 0.27% | 7.6% | 113.5% | 2.9% | 1.4% |

Paired by decision: oracle - wm_on +0.065 pp [+0.032, +0.099]; oracle - real0
-0.359 pp [-0.432, -0.286]; oracle - policy2 -1.288 pp [-1.401, -1.194]; oracle -
oracle_oth -0.207 pp [-0.297, -0.134].

**What this shows.** In this frozen-state comparison the true future moves the
action about as little as the model's own forecast and less than another action
noise draw. The current frame and another episode's future move it more than the
true future does, mostly through rare large changes in the tail. All medians are 0.13-0.15%.
**What it does not show.** Distance to the policy's own action is not success:
the closed-loop part is Experiments 6-7 (real current frame -18 pp, although
its median change is also 0.13%).
