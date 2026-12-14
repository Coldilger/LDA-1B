# Experiment 4 — Representation probing (LDA-1B)

**Status: done (2026-08-19), live extraction via RoboCasa. Current AND
future pose are both recoverable by an MLP where ridge (F1-VLA's and
mimic-video's own primary probe) fails badly. Experiment 5's follow-up
narrows *why*: current pose's MLP recoverability turns out to ride on a
linear direction ridge's own regularization missed, not a genuinely
nonlinear encoding — see "Correction from Experiment 5" below before
citing the "nonlinear" framing on its own.**

## What this tests

The direct test of the "training-time representational effect" side of the
central research question: does LDA's frozen backbone already encode useful
future information in its representations, independent of whether the
`policy` inference path (the only one used by default) actually consumes
that information?

## Method

- **Extraction point: `vl_embs`** — the shared Qwen3-VL backbone output
  feeding both the `policy` path and the normally-unused
  `forward_dynamics`/`inverse_dynamics`/`video_gen` heads. Chosen over
  `video_gen()`'s own output because it's available from a single forward
  pass (no 4-step diffusion sampling needed per sample) and is the shared
  representation upstream of all task-specific branching — see
  mimic-video's own `experiment4_probing/README.md` for why
  `dynamics_loss`-adjacent candidates were ruled out. Pooled mean+std over
  the token axis (`server_policy_extract_features.py`), matching F1/mimic's
  own pooling convention: `(B, L, 2560) -> (B, 5120)`.
- **No static RoboCasa dataset exists on this cluster** (same constraint as
  Experiments 1/2), so extraction runs the *normal, unmodified* policy live
  over real RoboCasa episodes and captures `vl_embs` as a side effect —
  robot behavior is completely unaffected, mechanically equivalent to
  F1/mimic's offline extraction, just sourced from live simulation instead
  of a saved file.
- **Pose target**: `state` — concat of
  left_arm/right_arm/left_hand/right_hand/waist proprioception (116-D,
  this humanoid's own available channels), analogous to F1/mimic's 9-D
  end-effector pose. **Future** target is the *delta* K=5 replan-steps
  ahead (`state[t+K] - state[t]`), matching F1/mimic's own reasoning for
  avoiding the "barely moves" degeneracy at an absolute-pose target.
  **Current** pose (`state[t]`) is saved alongside for the decisive control.
- **Probe**: same architecture/protocol as F1/mimic — ridge (closed-form,
  alpha cross-validated within the train split) as the primary linear
  probe, plus an MLP (`ProbeHead`, 2 hidden layers of 256) as a capacity
  check. Episode-level train/val split (never per-sample — see
  `train_probe.py`'s own docstring for why).
- Scripts `train_probe.py`, `positive_control.py`, `compare_targets.py` are
  copied **verbatim** from F1-VLA/mimic-video's own `experiment4_probing/`
  — fully generic over any `{features, targets, current_pose,
  episode_ids, horizon, variant}` .npz, no LDA-specific code in them.
  `server_policy_extract_features.py` and `mlp_current_pose.py` are new,
  LDA/RoboCasa-specific.

## Results (2026-08-19, n=800, 16 episodes × 50 samples)

**Episode identity (sanity control):** 97.0% accuracy vs. 6.25% chance
(15.5x) — the extraction pipeline is not too lossy at the coarse level;
the instrument works.

**Current pose, ridge (the control `compare_targets.py` treats as
decisive):** probe L1 0.575 vs. constant 0.175 — **−229% gain, badly
worse than trivial.** Read naively per `compare_targets.py`'s own verdict
logic (copied from F1/mimic), this would mean "no conclusion about future
information is available" — same failure mode F1-VLA and mimic-video both
hit.

**But unlike F1/mimic, an MLP recovers it.** User's hypothesis, tested
directly (`mlp_current_pose.py`, same `ProbeHead` architecture
`train_probe.py` already uses for the future target): MLP current-pose val
L1 0.0695 vs. constant 0.175 — **+60.2% gain.** Run identically against
F1-VLA's and mimic-video's own already-extracted features as a cross-check:
F1 −0.1%, mimic −7.7% — both still at/below the constant-predictor level.
**The nonlinearity hypothesis is confirmed for LDA specifically, and
refuted for F1/mimic.**

**Future pose delta**, now readable with both controls in hand:

| probe | val L1 | vs. constant/mean | vs. no-motion |
|---|---|---|---|
| ridge | 0.0564 | **+40.6%** | (mean 0.0951, no-motion 0.0808) |
| MLP | 0.0333 | **+64.9%** | |

**Reading:** for LDA-1B's `vl_embs`, both current and future pose are
substantially recoverable — but only nonlinearly. Since the current-pose
control now passes (under the probe family that actually works here), the
future-pose result is credible, not an artifact of pooling or sample count.
This is a genuinely different story from F1-VLA and mimic-video, where
neither current nor future pose is recoverable under *either* probe family
— their world-model-specific representations (`gen_out` tokens,
`crossattn_emb`) appear not to encode pose information at all, while LDA's
shared, general-purpose VLM backbone does, just not along directions a
linear probe can read.

**Caveat on the MLP result's own reliability:** with feature dim 5120 >>
600 train samples, an MLP has ample capacity to overfit — this is exactly
why `train_probe.py`'s own docstring designates ridge, not MLP, as the
*primary* measurement elsewhere in this experiment ("the first run...
produced exactly that, both variants scoring worse than a constant
predictor"). The current-pose MLP number here is taken with early-stopping
on held-out (episode-split) validation loss, same selection rule as
`train_probe.py` already uses, and the gain (+60.2%) is well outside the
±20% band that would suggest pure noise-fitting — but a fully independent
repeat (different seed, ideally more episodes) would strengthen this
further before treating it as final.

## Correction from Experiment 5 (2026-08-19)

Experiment 5's decisive test (erase current-pose's own linear component via
LEACE, re-check the MLP) found that current pose's MLP recoverability
**collapses** (+59.1% → −11.4%) once that one linear direction is removed —
meaning the "nonlinear" framing above was too strong for current pose
specifically. Ridge's own failure (−229%) turns out to reflect that probe's
particular regularization path, not a genuine absence of linear structure:
LEACE, a different linear estimator, found and used a direction ridge
missed. Future pose keeps a smaller, more genuinely uncertain nonlinear
residual (+65.7% → +13.4%, a large drop but not a full collapse). The
cross-model contrast with F1-VLA/mimic-video still stands (their
representations recover pose under no probe family tried; LDA's recovers
under at least one), but the *reason* is narrower than "nonlinear encoding"
— see `../experiment5_erasure/README.md` for the full test.

## Not yet done

- [x] Decide the extraction point (`vl_embs`).
- [x] Implement frozen-feature extraction + probe head training.
- [x] Run live via RoboCasa, report probe accuracy (ridge + MLP) against
      current and future pose.
- [ ] Independent repeat (different seed / more episodes) of the MLP
      current-pose and future-pose results, before citing +60.2%/+64.9% as
      final rather than preliminary-but-well-outside-noise.
- [ ] Cross-model write-up: fold the "MLP recovers pose for LDA but not
      F1/mimic" contrast into F1-VLA's and mimic-video's own
      `experiment4_probing/README.md` (their probing methodology's own
      linear-vs-nonlinear question, answered on their own data too, now
      that the test has been built).

## Ridge intercept flaw: rerun (2026-12-14, job 832298, `probe_fixed.py`)

`ridge_fit_predict` (copied from F1-VLA) has no intercept, and the targets
are not centred, so on standardised features its predictions have mean zero
on the train split and it cannot output the targets' mean. Tested first on
F1-VLA (−254% → +12% for current pose,
[F1-VLA README](https://github.com/Coldilger/F1-VLA/blob/bridge-finetune/eval/bridge/experiment4_probing/README.md)).
Here: features re-extracted (the August files were lost in the October
scratch purge) with the same server, 16 live episodes × 50 samples, but on
fixed scene seeds 7000-7015 (the originals were unseeded, so the old numbers
are matched only approximately). Episode-level split, 12 train / 4 val
episodes.

| target | original | + intercept | + intercept, episode-grouped CV | (August, original) |
|---|---|---|---|---|
| current pose | −254.2% | +82.3% | **+81.7%** | −229% |
| future delta (K = 5) | +48.5% | +58.2% | **+58.7%** | +40.6% |

Reading:

- The original probe reproduces the August pattern (current pose far below
  the constant, future delta positive) on new scenes.
- With the intercept, a *linear* probe reads both current pose (+82%) and
  the future delta (+59%). So the August conclusion "recoverable only
  nonlinearly, ridge fails" was an artefact of the probe: LDA-1B's features
  carry current and future pose linearly as well.
- The future delta was barely affected by the flaw (its mean is near zero),
  as expected; the current pose was.
- Caveat: 16 episodes, 4 of them for validation.
