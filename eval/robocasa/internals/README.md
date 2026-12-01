# Experiment 1 internals: does LDA-1B's action head use the forecast? (2026-11-07)

Advisor point 2: for each ablation, check shapes, masks, attention, activation
values, and whether the action branch still runs correctly. This is the
LDA-1B counterpart of mimic-video's `experiment1_ablation/ablation_sanity/`
and F1-VLA's `experiment1_ablation/internals/`.

Closed-loop Experiment 1 result being explained
(`../closed_loop/paired_baseline_vs_wm_on.md`): default policy 67/150, world
model on 62/150, paired difference -3.3 pp [-12.7, +6.0], exact McNemar
p = 0.58.

## Setup

- Job 745495, `internals.slurm` + `../server_policy_internals.py` (analysis:
  `analyze_internals.py`, output: `summary-745495.txt`).
- RoboCasa `PnPCupToDrawerClose`, scene seeds 1000-1002 (3 episodes,
  0/3 successes), `n_action_steps=12`, 180 decisions in total.
- The robot is driven by the default policy path. At every decision the
  previous decision's input is re-run through the action head with
  different contents of the next-observation slot, with the same seed (same
  initial action noise) for all conditions:

| condition | next-observation slot | task embedding |
|---|---|---|
| policy | learnable placeholder tokens (default) | `policy_embedding` |
| wm_on | the model's own `video_gen()` forecast (Experiment 1) | `id_embedding` |
| oracle | the real next frame, encoded like the current frame | `id_embedding` |
| zero | zeros, forecast shape | `id_embedding` |
| noise | Gaussian with each forecast token's mean/std | `id_embedding` |
| shuffle | forecast from 60 decisions earlier (another episode) | `id_embedding` |

## Checks

- **Config.** `future_obs_index = 16`, `action_horizon = 16`. The inverse-
  dynamics loss therefore covers the whole 16-step chunk, including the 12
  executed steps; the code default of 5 does not apply to this checkpoint.
- **Shapes.** Forecast `[1, 201, 384]`, current observation `[201, 768]`
  (2 history frames folded into channels as `(c t)`), `obs_merger` input
  `[1, 201, 1152]` = 768 + 384, as the architecture expects.
- **Masks.** `JointAttention` receives no padding mask; the recorded masks
  are all-true in every block, decision and condition.
- **Attention kernel.** Attention weights recomputed from the kernel's q/k/v
  reproduce its output (relative error 0.0000 everywhere).
- **RNG.** The side computations leave the driving policy's CUDA RNG
  untouched in 180/180 decisions.
- **Activations.** The forecast lands in the input range: token norm 6.7
  (forecast) vs 7.1 (real next frame); cosine to the real next frame 0.88.
  After `obs_merger`, the next-observation half contributes 29% of the output
  norm for the forecast and 30% for the real frame (5% for the placeholder).
  No NaN in any condition.
- **Attention.** Action queries put ~16% of attention on register tokens,
  ~41% on observation tokens and ~43% on the action stream, with normalized
  entropy ~0.55, the same in all six conditions to within 0.01 (per-block
  values also match).

## Action branch: the forecast slot barely changes the action

> **Correction 2026-12-01.** The action numbers below are relative L2 over the
> head's full 16 x 138 output. Only 29 of the 138 dimensions are used (arms 14,
> hands 12, waist 3) and 12 of 16 steps executed; the other 109 dimensions
> are padding that keeps the initial noise (89.5% of the squared norm). It
> dilutes every percentage, and the "133% between consecutive decisions"
> reference is mostly the distance between two noise draws. On the executed
> 12 x 29 (`analyze_executed.py`, job 745580, 180 decisions, 3 scenes; change
> vs the `policy` path): wm_on mean 0.22% / median 0.14% / max 5.9%; oracle
> 0.89% / 0.14% / 48.1%; zero 0.16% / 0.11% / 5.9%; noise 0.48% / 0.11% /
> 34.2%; shuffle 0.23% / 0.14% / 5.9%; curr_zero 1.81% / 0.70% / 34.8%;
> img_stale 19.6% / 0.11% / 124%; consecutive decisions 15.6% / 1.0%.
> The typical change stays small, but the tail is not: single decisions change
> by tens of percent, and the closed loop can depend on those (Experiments
> 6-7: `real:0` changes the action by 0.06% in the median and 33% at the 99th
> percentile of 9000 decisions, and costs 18 pp). So "the action head is almost
> independent of the next-observation slot" holds for the typical decision
> only; it does not show that the slot cannot matter for success. Actions are
> absolute joint targets, so percentages are not comparable to F1-VLA's
> (normalised deltas).

Relative L2 change of the 16x138 action chunk vs the `policy` path on the
same state (normalized action units, mean |a| = 0.75):

| condition | mean | max |
|---|---|---|
| wm_on | 0.10% | 5.8% |
| oracle (real next frame) | 0.29% | 17.8% |
| zero | 0.06% | 2.2% |
| noise | 0.11% | 9.6% |
| shuffle | 0.12% | 7.4% |
| reference: consecutive decisions | 133% (median) | |

Replacing a single forecast token with noise changes the action by at most
0.002 (repeat of an identical input: exactly 0).

So the path runs correctly (right shapes, no masks, valid activations that
reach the attention), but the action head's output is almost independent of
what is in the next-observation slot, including the real future frame and
the switch from `policy_embedding` to `id_embedding`. This is consistent with
the non-significant closed-loop difference.

## Positive control: the current observation (job 745580, 2026-11-07)

Question: is the action head insensitive to the forecast in particular, or
to visual tokens in general? Same harness, same 3 scene seeds, 180
decisions, now also replacing the **current** observation on the default
policy path (`summary-745580.txt`):

- `curr_*`: only the current-frame tokens at `obs_merger`'s input, the layer
  the forecast also enters. Their relative change of the input is given.
- `img_*`: the whole image input of the decision, which feeds both the
  Qwen VLM and the action head.
- `curr_self`: the current-frame tokens replaced by themselves (checks the
  replacement hook).

| condition | input change | action change, median | 90th pct | max |
|---|---|---|---|---|
| curr_self (hook check) | 0 | **0 (exactly, 180/180)** | 0 | 0 |
| forecast slot, wm_on / oracle / zero / noise / shuffle (this run) | — | 0.04–0.05% | ≤0.06% | 1.7–14% |
| curr_zero | 100% | 0.24% | 0.33% | 10% |
| curr_noise | 141% | 0.24% | 0.36% | 10% |
| curr_stale (5 decisions earlier, same episode) | 28% | 0.01% | 0.03% | 7% |
| curr_other (another episode) | 56% | 0.02% | 0.03% | 1.7% |
| img_stale (whole image, 5 decisions earlier) | — | 0.05% | **36%** | **46%** |
| img_other (whole image, another episode) | — | 0.10% | **20%** | **44%** |

The whole-image effect depends on where in the episode the decision is
(median action change):

| decision in episode | 0–4 | 5–14 | 15–29 | 30–59 |
|---|---|---|---|---|
| img_stale | — | 28% | 0.9% | 0.02% |
| img_other | 0.7% | 10% | 0.09% | 0.08% |
| curr_zero | 0.29% | 0.26% | 0.25% | 0.24% |
| wm_on | 0.07% | 0.05% | 0.05% | 0.05% |

**What this means.**
1. The measurement can see an effect: changing the image changes the action
   by up to 46%, and the hook check is exact. The positive control passes.
2. The action head barely uses its own visual-token input. Replacing the
   current frame's tokens with zeros or noise changes the action by ~0.25%,
   with another episode's frame by 0.02%. The forecast enters the same input
   and is ignored the same way. So "LDA ignores its forecast" is a special
   case of "the action head ignores the visual tokens it receives through
   `obs_merger`".
3. By elimination, the image reaches the action through the Qwen VLM
   features (the whole-image swap changes both paths, the token swap alone
   does almost nothing). A VLM-only swap was not run.
4. Even the whole image matters mainly early in the episode (decisions
   5–14); from decision 30 on, swapping it changes the action by ~0.02%.

**Side observation.** With the same scene seeds this run succeeded in 2/3
episodes, job 745495 in 0/3. The decision-0 action is identical in both runs;
from decision 1 the observations already differ, so the rollout itself is not
bit-reproducible (likely GPU or simulator nondeterminism, not investigated).
The paired closed-loop protocol pairs scenes, not trajectories, so it is not
affected. Episodes always run the full 720 steps (180 = 3 × 60 decisions in
both runs, despite the successes), so the "same episode" / "another episode"
lags above are correct.

## Keys and values of the observation tokens (job 801737, 2026-12-01)

Ten scenes (1000-1009, 605 decisions, 4/10 successes; `internals_kv.slurm`,
`../server_policy_internals_kv.py`, `python analyze_executed.py
records_kv-801737.npz`, output `kv_analyze-802896.out`). Executed dims only
(12 x 29). K/V change = relative L2 of the observation tokens' keys / values
against `wm_on`, mean over blocks, first denoising step.

| condition | keys | values | next-obs tokens | next-obs share of merger output | attention reg / obs / action stream |
|---|---|---|---|---|---|
| policy | 0.119 | 0.127 | 0.931 | 0.051 | 0.155 / 0.420 / 0.425 |
| real0 | 0.120 | 0.129 | 0.470 | 0.302 | 0.155 / 0.422 / 0.423 |
| oracle | 0.123 | 0.132 | 0.483 | 0.302 | 0.155 / 0.422 / 0.423 |
| zero | 0.130 | 0.138 | 1.000 | 0.000 | 0.154 / 0.421 / 0.425 |
| noise | 0.202 | 0.218 | 1.415 | 0.308 | 0.153 / 0.423 / 0.425 |
| shuffle | 0.129 | 0.139 | 0.638 | 0.284 | 0.157 / 0.417 / 0.426 |
| wm_on (reference) | 0 | 0 | 0 | 0.283 | 0.158 / 0.416 / 0.426 |

The replacement reaches the keys and values: they change by 12-22% of the
reference. The attention shares barely move (<= 0.007). Actions (change vs
`policy`, 605 decisions): wm_on mean 0.31% / median 0.14% / max 39.7%; real0
1.02 / 0.13 / 76.7; oracle 0.70 / 0.13 / 49.1; zero 0.25 / 0.09 / 35.7; noise
0.33 / 0.10 / 41.9; shuffle 0.40 / 0.15 / 52.4; consecutive decisions median
1.0%, mean 15.4%. The typical change is small for every condition; the tail is
tens of percent. The closed loop depends on it (Experiments 6-7).

**Cleaned (2026-12-01, `analyze_executed_clean.py`, `kv_clean-803429.out`).**
The client makes 61 calls per episode, so the 9 records with index % 61 == 60 are
terminal calls whose "next frame" is the reset frame. Without them (596
decisions, shuffle 536) the numbers are almost the same: K/V as above within
0.001, next-observation share of the merger output 28% (forecast) / 30% (real) /
5% (placeholder). Cosine of the forecast tokens: to the real next frame 0.87, to
the current frame 0.87; current to real next frame 0.97. Actions vs `policy`
(median / p99 / max; decisions > 5%): wm_on 0.14% / 1.4% / 39.7% (5), oracle
0.13 / 29.1 / 49.1 (13), zero 0.09 / 0.4 / 35.7 (4), noise 0.10 / 2.3 / 41.9
(5), shuffle 0.15 / 1.8 / 52.4 (5), real0 0.13 / 39.6 / 76.7 (18); consecutive
decisions median 0.97%. No NaN. The earlier "up to 6% for forecast, zero and
shuffle" (3 scenes, 180 decisions) understated the tail.
