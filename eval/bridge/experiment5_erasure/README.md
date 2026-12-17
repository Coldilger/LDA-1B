# Experiment 5 — Concept erasure (LEACE) — LDA-1B

**Status: done (2026-08-19). Decisive result, and it corrects Experiment
4's own interpretation: current pose's "nonlinear" recoverability turns
out to be substantially a nonlinear readout of a LINEAR signal — removing
that linear direction collapses it. Future pose keeps a smaller, more
genuinely uncertain nonlinear residual. See "The decisive test" below.**

## Motivation

Experiment 4 found LDA's current/future pose recoverable by an MLP
(+59-65% over constant) but not by ridge (current: −229%; future: +40.6%,
weaker) — read at the time as "the information is present but only
nonlinearly accessible," a genuinely different story from F1-VLA and
mimic-video (where neither probe family recovers pose at all). That
reading deserved a harder test before being trusted: LEACE is a *linear*
erasure tool, so it can directly ask whether the MLP's advantage survives
once the best *linear* predictor of pose is surgically removed.

## Method: LEACE, not INLP

Same as F1-VLA/mimic-video's own Exp5 (`leace.py`, copied verbatim —
Belrose et al., NeurIPS 2023, arXiv:2306.03819, chosen for closed-form
continuous-target support and provably minimal distortion). Fit only on
the train split, applied unchanged to held-out val features. Self-test on
synthetic data with a known injected direction passes
(`R^2` 0.67 → −0.005 after erasure) before touching real features.

## Level A (replicated as-is): does erasing episode identity help?

`scene_erasure_diagnostic.py`, unmodified from F1/mimic. **Erasure only
partially worked here**: episode-identity accuracy dropped from 98.7% to
55.3% (chance 8.3%) — a real reduction, but nowhere near F1/mimic's
collapse to near-chance, so this run doesn't clear the script's own
"erasure worked" bar. Read together with Experiment 4's own finding, this
is itself informative rather than a failure: if LDA's representation
really does encode information (pose, and apparently some of episode
identity too) through structure a purely linear tool can only partially
reach, a linear eraser leaving substantial residual classifiable signal is
exactly what that predicts, not a bug. Current/future pose gains barely
moved either way (current: −229.2% → −227.3%; future: +40.6% → +37.0%) —
consistent with there not being much of a scene-identity confound to
remove in the first place for this data.

## The decisive test: erase pose's own linear component, re-check the MLP

`nonlinear_erasure_diagnostic.py` (new, LDA-specific). Instead of only
erasing episode identity, fit a *second* LEACE eraser directly against
**current pose** as a continuous 116-D target (LEACE natively supports
this — no one-hot needed), then re-run the MLP probe (same `ProbeHead`
architecture as Experiment 4's) on what's left.

| condition | current MLP gain | future MLP gain |
|---|---|---|
| baseline (no erasure) | **+59.1%** | **+65.7%** |
| after erasing episode identity | +56.9% (≈unchanged) | +61.1% (≈unchanged) |
| **after erasing current-pose's linear component** | **−11.4%** | **+13.4%** |

**Why "baseline (no erasure)" here doesn't exactly match Exp4's own
headline number (+60.2%/+64.9%):** it isn't the same number reused —
`nonlinear_erasure_diagnostic.py` re-does its own episode train/val split
and retrains the MLP from scratch (`torch.manual_seed(args.seed)`,
`split_by_episode(..., args.seed)`) to get an apples-to-apples "no erasure"
reference measured under the identical pipeline as the erased conditions,
rather than reusing Exp4's saved model/split. Landing this close (59.1 vs.
60.2, 65.7 vs. 64.9) is a reassuring, if accidental, answer to a gap Exp4's
own "Not yet done" list named and never got a dedicated run for: an
independent-seed repeat of the MLP result, before trusting it.

**Current pose's MLP recoverability collapses** (+59.1% → −11.4%, a 70.5pp
drop, crossing from clearly-better-than-constant to worse-than-constant)
once its own best linear direction is removed. Since LEACE is a linear
map, only a *linear* eraser was needed to destroy essentially all of what
the *nonlinear* MLP was using — which is the direct, operational
definition of "this signal was linear all along." Episode-identity erasure,
by contrast, barely moved either number, ruling out a scene-identity
confound as the explanation for either result.

**Reading this against Experiment 4's own ridge result is the interesting
part.** Ridge already had every opportunity to use this same linear
direction (it's a linear regression with CV-selected L2 regularization)
and still scored −229%. Two closed-form linear estimators, same
underlying data, opposite readable conclusions about "is there a linear
pose signal" — LEACE's closed-form covariance-based fit (with its own,
different regularization: eigenvalue-floor + shrinkage on `Cov(X)`, not
weight-space L2) evidently found and used a direction the ridge probe's
specific regularization path missed. **This means Experiment 4's own
ridge-vs-MLP comparison was measuring probe-family sensitivity as much as
representation content** — "ridge fails, MLP succeeds" does not reliably
mean "nonlinear," at least not here.

**Future pose tells a less clean story**: +65.7% → +13.4%, a large drop
but not a full collapse. Some of the future-pose MLP signal is explained
by the same linear direction as current pose (unsurprising — future is
`current + delta`, correlated with current by construction), but a
smaller, genuinely uncertain residual (+13.4%, modest but still on the
positive side of the ±15%-ish noise band used elsewhere in this
experiment) may reflect real nonlinear content specific to the *delta*.
Not strong enough to call decisively either way without a repeat.

## Revised reading of Experiment 4

Not retracted, but narrowed: LDA-1B's `vl_embs` does encode pose
information unavailable to F1-VLA's/mimic-video's own world-model-specific
representations — that contrast still stands (LEACE's Level A, and the
plain fact that *some* probe recovers pose here at all, unlike the other
two models). What's revised is *why* ridge failed: not because the
information is fundamentally nonlinear, but because ridge's specific
regularization path underperformed a different linear estimator (LEACE)
on the same question, at least for current pose. `experiment4_probing/README.md`
updated to point here.

## Level B

Not applicable in the form F1/mimic scoped it (erase the pose direction,
re-inject into the frozen action decoder, compare closed-loop success
against Experiment 1's ablation) — LDA-1B's Experiment 1 already ran a
directly analogous real closed-loop test (turn the video_gen/inverse_dynamics
path on) and found it inert (44% vs. 48% baseline), independent of this
representation-level analysis. Re-injecting an erased/restored `vl_embs`
into a decoder that was never conditioned on `vl_embs` at that hook point
in the first place doesn't map onto this architecture's own control flow
the way it does for F1/mimic's ablation hook. Not scoped further.

## Files

- `leace.py` — LEACE fit/erase implementation + synthetic self-test
  (copied verbatim from F1-VLA/mimic-video)
- `scene_erasure_diagnostic.py` — Level A (copied verbatim)
- `nonlinear_erasure_diagnostic.py` — the decisive test (new)

## Not yet done

- [ ] Independent repeat (different seed) of the decisive test before
      treating the −11.4%/+13.4% split as final rather than
      preliminary-but-clear.
- [ ] Understand *why* LEACE's covariance-based fit finds a linear current-
      pose direction ridge's CV-selected L2 regularization misses — a real,
      somewhat surprising methodological finding in its own right, not
      just a footnote.

## Rerun with the corrected probe (2026-12-15, `erasure_fixed.py`, `future_beyond_current.py`)

The earlier Level A numbers were measured with the Experiment 4 ridge probe
that had no intercept, so their pose gains carry no information. Rerun on the
2026-12-14 re-extracted features with the corrected probe (intercept,
episode-grouped CV) and the Experiment 4 episode split. Gains over the
constant on held-out episodes; LEACE fit on the train split only.

| | F1-VLA | mimic-video | LDA-1B |
|---|---|---|---|
| before: current / future | +12.3% / −0.9% | +2.9% / −0.2% | +81.7% / +58.7% |
| episode identity erased (id acc. → ) | −1.1% / −0.4% (1.00 → 0.01) | −6.7% / +0.2% (1.00 → 0.05) | +71.3% / +55.6% (0.98 → 0.57) |
| current pose erased | 0.0% / −1.8% | 0.0% / −0.3% | 0.0% / −0.1% |
| random subspace of the same rank erased, 5 draws (mean) | +10.1% / −0.7% | −2.9% / −0.2% | +21.6% / −9.7% |
| future from the TRUE current pose alone (no features) | +2.6% | +2.1% | +66.3% |
| future minus its linear prediction from the true current pose, from the features | −1.1% | −0.1% | +3.0% |

Reading:

- **F1-VLA:** the little current pose it carries (+12%) goes with episode
  identity (erasing which scene it is removes it); no future information.
- **mimic-video:** current pose at noise level (random erasures move it by
  −16 to +4 points); no future information.
- **LDA-1B:** the pose is not a by-product of scene identity (erasing
  identity, only partly successful, leaves +71% / +56%). Erasing current pose
  removes the future readout, but so does erasing a random subspace of the
  same size (116 of 5120 dims with 600 samples), so the erasure alone cannot
  say why. The residual test answers it: the true current pose alone predicts
  the future change better (+66%) than the features do (+59%), and what the
  current pose does not explain is barely readable from the features (+3%,
  one split, no interval). So LDA-1B's "future" readout is almost entirely
  the current pose implying the next movement, not separate information about
  the future.
- **Caveat for F1-VLA and mimic-video:** on Bridge, even the true current
  pose predicts the 5-step future change only by +2-3%, so this target leaves
  little room for any representation to show future information.

## Nonlinear probes (2026-12-15, `mlp_probes.py`)

Does the conclusion above hold for a nonlinear probe ("the future is there,
just not linearly")? The ridge intercept flaw never applied to MLPs, but the
earlier MLP runs used older feature files and chose their stopping epoch on
the validation episodes. Here: the ProbeHead of
`experiment4_probing/train_probe.py` (2 × 256, ReLU, dropout 0.1), the same
episode split as above, weight decay and epochs chosen by 5-fold CV grouped by
episode on the training episodes only, refit with 3 initialisation seeds
(mean, range in brackets). Conditional probing (Hewitt et al. 2021): future
from [true current pose, features] minus future from the true current pose
alone; > 0 would mean the features add future information. Jobs 836070–836072
(300 epochs max); LDA-1B rerun with up to 1500 epochs (836106) because its CV
hit the 300-epoch cap; the 1500-epoch numbers are shown.

| gain over constant, % | F1-VLA | mimic-video | LDA-1B |
|---|---|---|---|
| current pose from features | +11.4 [+8.1, +14.9] | −24.0 [−33.5, −18.1] | +83.5 [+83.0, +84.2] |
| future change from features | −2.1 | −10.3 | +73.3 |
| future change from the true current pose | +2.7 | +2.2 | +80.0 |
| future from pose + features | −1.7 | −6.1 | +74.8 |
| **conditional gain (pp)** | **−4.4** | **−8.3** | **−5.2** |
| residual future from features | −1.6 | −12.5 | −13.8 |

Reading: no model's features add future information beyond the true current
pose for a nonlinear probe either; adding them to the pose makes the
prediction worse (more inputs to overfit, nothing to gain). LDA-1B's MLP reads
the future change better than ridge did (+73% vs +59%), but the true current
pose through the same MLP does better still (+80%). mimic-video's MLP falls
below the constant (4096 dims, 300 training samples): no pose readable.
F1-VLA's MLP matches the linear probe (+11% vs +12% current pose).
Same caveats: one split; LDA-1B 16 episodes.

## Intervals: every episode held out once (2026-12-15, `probe_ci.py`)

Advisor's point 3 applied to the probes: the numbers above come from one
episode split (a quarter of the episodes evaluated, no interval). Here the
corrected ridge probe is cross-fitted (4 folds by episode, so every episode is
held out once; 5 repeats with different fold assignments, held-out errors
averaged), and the 95% CI comes from a bootstrap over episodes. Gain over
the constant predictor, %; conditional = future from [true pose, features]
minus future from true pose (points, paired bootstrap).

| | F1-VLA (40 ep.) | mimic-video (40 ep.) | LDA-1B (16 ep.) |
|---|---|---|---|
| current pose from features | +5.0 [−0.1, +9.6] | −0.1 [−4.9, +3.9] | +79.3 [+74.2, +83.7] |
| future change from features | −0.0 [−0.2, +0.2] | +0.0 [−0.2, +0.3] | +56.8 [+44.8, +67.0] |
| future change from the true current pose | +0.4 [−1.2, +1.9] | +0.5 [−1.1, +1.8] | +65.7 [+52.6, +76.1] |
| future from pose + features | −0.0 [−0.3, +0.2] | +0.0 [−0.2, +0.3] | +60.4 [+49.1, +69.9] |
| **conditional (points)** | **−0.5 [−1.9, +1.2]** | **−0.5 [−1.8, +1.1]** | **−5.3 [−10.1, −1.2]** |
| residual future from features | +0.3 [−0.1, +0.6] | +0.1 [−0.2, +0.4] | +1.2 [+0.5, +2.3] |

Reading: the single split was favourable for F1-VLA (+12.3% there vs +5.0%
here, interval touching 0) and mimic-video (+2.9% vs −0.1%); these
cross-fitted numbers supersede it. No model's features add future
information beyond the true current pose: the conditional gain is never
positive and is significantly negative for LDA-1B; the residual version
finds at most 1–2%. LDA-1B rests on 16 episodes; an extension to 48
(`experiment4_probing/probe_more.slurm`, scene seeds 7016–7047) is running.

## LDA-1B on 48 episodes (2026-12-17, job 840808, `probe_ci_48.json`)

The LDA-1B column above rested on 16 episodes. 32 more live RoboCasa
episodes were extracted (scene seeds 7016–7047, jobs 836179–836182,
`LDA-1B/eval/bridge/experiment4_probing/probe_more.slurm`) and merged with
the first 16 (`merge_more.py`; 48 episodes × 50 decisions = 2400 samples).
Same cross-fitted probe and intervals.

| LDA-1B | 16 episodes | **48 episodes** |
|---|---|---|
| current pose from features | +79.3 [+74.2, +83.7] | **+86.3 [+82.8, +88.8]** |
| future change from features | +56.8 [+44.8, +67.0] | **+70.1 [+64.8, +74.3]** |
| future change from the true current pose | +65.7 [+52.6, +76.1] | **+68.9 [+60.2, +75.8]** |
| future from pose + features | +60.4 [+49.1, +69.9] | **+72.9 [+67.8, +76.9]** |
| **conditional (points)** | **−5.3 [−10.1, −1.2]** | **+4.0 [+0.4, +8.5]** |
| residual future from features | +1.2 [+0.5, +2.3] | **+10.0 [+7.3, +13.3]** |

Reading:

- The sign of the conditional gain flipped. With 16 episodes, adding the
  5120 features to the true pose made the prediction worse (too few
  episodes to fit that many inputs); with 48, the features add a small,
  significant amount beyond the current pose (+4.0 points; residual +10%).
- So the earlier statement "LDA-1B holds no future information beyond its
  current pose" does not hold on 48 episodes. The hidden state carries the
  pose and a little more about the next movement.
- **What that extra information is, is not tested.** The model sees a
  short history of frames, so its hidden state can hold the recent motion
  (velocity), which the current pose alone does not contain; information
  about where the arm is moving is not the same as a forecast. The direct
  test is a stronger baseline: condition on the current *and the previous*
  pose (both are in the data, consecutive decisions of each episode) and
  see whether the features still add anything.
