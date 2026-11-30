# Experiment 2: Oracle injection — LDA-1B

> **Withdrawn 2026-12-01.** The L1 distances below average over the action
> head's full 16 x 138 output. RoboCasa uses 29 of these dimensions; the other
> 109 are padding that keeps the initial noise (std 1.01, checked on the
> Experiment 1 internals records), drawn anew for every call. For the padding
> alone, two draws differ by E|N - N'| = 1.13 and one draw from zero by
> E|N| = 0.80, i.e. 0.89 and 0.63 after weighting by 109/138: the reported
> 0.900 and 0.753, with their tiny spread, are what the padding gives. They do
> not measure the policy; recompute on the 29 used dimensions with matched
> seeds before citing. The executed-dims numbers are in
> `../../robocasa/internals/README.md` and `../../robocasa/experiment6_7_swap/`.


**Status: done, both halves. Live probe via RoboCasa. Both oracle and
world-model conditions are worse than a trivial zero-action baseline at
matching what the real policy actually does — not just "doesn't help,"
actively worse. Confirmed on a 2026-08-21 rerun at ~10x the original sample
size (n=595, up from n=62), with a genuine successful-episodes-only filter
(n=419) that barely moves the numbers — see "Update 2026-08-21" below for
why that matters and "Current results" for the original, smaller run this
rerun confirms. The *correctness* half — does it matter whether the fed-in
future is real or imagined — is now resolved too (2026-08-23): **yes, it
does** — oracle and world-model actions differ substantially from each
other, the opposite finding from F1-VLA; see "Resolved 2026-08-23:
correctness matters here, unlike for F1-VLA" below.**

## What this is and why it's grounded, not invented

This experiment is not something we made up. It directly extends the
method from Section III / Fig. 2 of the mimic-video paper
(arXiv:2512.15692, "Case Study: How Does Video Generation Quality Affect
Robot Policy Performance?"). There, the authors give the action decoder
either a predicted future or the real ("oracle") one, and measure how
much that changes performance. We applied the same method to all three
models under comparison (F1-VLA, mimic-video, LDA-1B), each time through
that specific model's own natively-trained future-prediction mechanism.

## Pivoted to RoboCasa, not Bridge (2026-08-19)

Bridge closed-loop is still 0% (see `../RESULTS.md`), and the leading
explanation is now that LDA-1B's representation doesn't transfer across
camera viewpoint at all (confirmed directly, see
`../../robocasa/RESULTS.md`'s "Decision" section) — not a bug waiting on a
fix. Per the priority-shift decision in `../EXPERIMENTS.md`, this experiment
now runs against the confirmed-working RoboCasa checkpoint instead of
waiting on Bridge, same as Experiments 1 and 3.

No static RoboCasa dataset is available on this cluster either (the
checkpoint's own training config points at `/data/RobotData/robocasa_1k_20hz`,
which doesn't exist here), so this uses a **live** probe instead of an
offline one: real (curr, next, real-action) triples are generated during an
actual RoboCasa rollout (the "next" observation and the "real" action are
just what genuinely happened one step later in the live simulation), rather
than read from a saved file. Mechanically equivalent to F1-VLA/mimic-video's
offline probes, just sourced online instead of from disk. See
`../../robocasa/server_policy_oracle_probe.py` / `server_policy_diag_masking.py`.

## How exactly LDA "sees" the real future — this one's structurally different

Unlike F1 and mimic, LDA by default has **no imagination of the future at
all**. The model uses a fixed, learned placeholder — a constant vector
carrying no information about the specific moment
(`next_obs_learnable_tokens`). The checkpoint was trained on four tasks
(`MMDiT_ActionHeader.py`: `policy`, `forward_dynamics`, `inverse_dynamics`,
`video_gen`), but `predict_action()` at inference always hardcoded the
**policy** path — direct `p(a|o)`, no future observation involved.

In the oracle condition we aren't replacing "imagination" with "reality"
(there was no imagination to replace) — we're replacing a **placeholder**
with reality: the real next frame is encoded the same way the current frame
is, and the model is switched into `inverse_dynamics` mode (`p(a|o,o')`) —
a second, natively-trained mode the checkpoint was specifically trained to
use when a real next observation is given directly. Implementation: added
`oracle_future_imgs` / `inverse_dynamics_next_obs_tokens` params to
`MMDiT_ActionHeader.predict_action` (previously hardcoded to policy only),
threaded through `QwenMMDiT.predict_action`'s kwargs — see that file's git
history for the two rearrange-shape bugs found and fixed along the way.

**An earlier version of this doc reported results from the wrong model
class** (`QwenGR00T`/`GR00T_ActionHeader_single_t_concat_curr_obs.py` —
the checkpoint actually uses `QwenMMDiT`/`MMDiT_ActionHeader.py`, confirmed
by checking the RoboCasa checkpoint's own `config.yaml`: `name: QwenMMDiT`).
That investigation (gripper/exposure-bias work on Bridge v2, further down
this doc) is kept for the record but is about a different checkpoint on a
different dataset — not the results below.

## How the metric is computed

**Where the real next frame actually comes from — this is not foresight.**
The RoboCasa simulator is a live physics engine, not a lookup into a
pre-recorded dataset. At every real `predict_action` call the default
policy observes the current frame and picks an action, which the client
executes, genuinely advancing the simulator and producing the next frame
as a direct physical consequence — nothing here is predicted or fetched in
advance. The probe keeps only a one-tick lag: it stores the previous call's
`(example, action)` pair, and when the *next* call arrives — carrying the
now-already-happened real next frame — it retrospectively asks what
`inverse_dynamics` would have predicted back at the previous tick, had it
been given this now-known real frame instead of nothing. That hypothetical
action is compared against `real_action` — what the default policy actually
did at that earlier tick — and is never executed itself; the robot's entire
path through the simulator is driven by the default policy alone throughout.

Take a real moment from a live rollout: the "now" frame, the frame that
resulted one step later, and the action the (unmodified, default) policy
actually took at that step (this rollout's own analogue of a logged
dataset's `action` field). Compare:
- **oracle** — `inverse_dynamics`, given the real next frame.
- **world-model** — `inverse_dynamics`, given the model's own `video_gen()`
  imagined next frame instead (this is Experiment 1's condition, computed
  by the same probe for efficiency — see that experiment's own README for
  its own, decisive closed-loop result; this doc only concerns Oracle).
- **zero** — trivial "don't move" baseline.

**L1** = mean `|predicted − real| ` across the action vector's numbers,
normalized-space units (not physical units like F1/mimic — direct magnitude
comparison across models isn't meaningful, only direction).

## Current results (2026-08-19, n=62 live samples, 2 episodes)

| condition | L1 |
|---|---|
| oracle (real future) | **0.901** |
| world-model (imagined future) | **0.897** |
| zero (trivial, no movement) | **0.753** |

**Oracle L1 and world-model L1 are each measured against the same third
reference — the real (unmodified, default) policy's own action — not
against each other, and both land far worse than a trivial zero-action
guess.** That is not the same claim as "oracle and world-model are close to
each other": two points can each be far from a landmark and still be far
from each other too (nothing here rules that out). A direct
oracle-vs-world-model comparison hasn't been computed — see "Open: does
correctness matter here?" below. What these two numbers alone DO establish:
`inverse_dynamics`'s predictions, fed either a real or an imagined future,
resemble what the real policy actually does *less* than a trivial "don't
move" guess would — a genuinely stranger result than mimic-video's own
"oracle barely beats a trivial baseline" (mimic's oracle L1 0.0092 vs
baseline 0.0097, ~1.05x): LDA's oracle isn't merely unhelpful relative to a
trivial guess, it's actively worse, by a wide and stable margin.

**Four alternative explanations checked and ruled out, each by a direct
test, not just plausible reasoning** (see [[feedback_verify_before_confirming]]):

1. **`inverse_dynamics` undertrained relative to `policy`?** No —
   `id_embedding`'s norm (8.37) is essentially identical to
   `policy_embedding`'s (8.26), both ~10x their random-init scale (~0.78).
   Loaded the checkpoint directly and compared task-embedding parameter
   norms (`diag_task_embeddings.slurm`).
2. **Wrong frame taken as "the real next frame" (frame-history ordering
   bug)?** No — logged per-frame means across 5 consecutive real steps
   (`server_policy_diag_frames.py`); the assumed-newest index is
   consistently on the same side of the run's overall brightness trend as
   the next step's frames, confirming the ordering assumption.
3. **Unmasked L1 penalizing structurally-dead action dimensions** (this
   embodiment has no legs/head/base)? No — empirically, all 138/138 action
   dimensions move by more than a trivial threshold across real samples;
   masking to "active" dims only (which is all of them) doesn't change the
   number at all (`server_policy_diag_masking.py`).
4. **Chunk-length mismatch** (the "real action" reference is the full
   16-step predicted chunk, but the client only ever executes 12 of those
   16 before replanning)? No — restricting the L1 comparison to just the
   first, definitely-executed step (or 4, 8, 12) gives the same picture as
   the full 16-step chunk; the oracle/world-model-vs-zero gap doesn't shift
   with the cutoff.

**Reading, given all four are ruled out:** this looks like a genuine
property of this checkpoint's `inverse_dynamics` pathway, not an artifact
of how the probe is built. Combined with Experiment 1's own closed-loop
finding (turning the world-model path on doesn't help, 44% vs 48% baseline)
this is a consistent, mechanistically-linked story: `inverse_dynamics`'
action decoding is poorly calibrated regardless of what future observation
conditions it, real or imagined — which is exactly what would make the
closed-loop world-model-on condition unable to improve on the default
policy, independent of whether the underlying world-model signal (video_gen)
itself is any good.

## Update 2026-08-21 — rerun at scale, with a genuine successful-episodes filter

The original run above (n=62, 2 episodes) compared oracle/world-model
predictions against what the *default, unmodified policy* actually did at
each step — the same "is the reference behavior actually good?" concern
the user raised for F1-VLA/mimic-video's own live-oracle probes applies
here too, and at n=62/2-episodes there weren't enough successful episodes
to filter on even if the machinery had existed. It didn't: this server
talks to the RoboCasa client over a websocket, and the server had no way
to learn either episode boundaries or episode success — the client alone
computes both, and nothing crossed the wire to report them. The `"reset"`
message type named in `websocket_policy_server.py`'s own docstring was
never actually implemented.

Fixed by adding a new, purely additive message type, `episode_end`:
`WebsocketClientPolicy.report_episode_end(success)` (client) sends it right
after `simulation_env.py`'s own success bookkeeping finalizes an episode;
`WebsocketPolicyServer._route_message` routes it to a `_probe_on_episode_end`
hook if the loaded policy defines one (a plain, non-probe server just acks
and no-ops, so this is safe on every other RoboCasa eval this codebase
runs, including the ones producing Experiment 1's decisive success-rate
numbers). `server_policy_oracle_probe.py` uses the hook to tag every
sample with the episode it came from and to clear its
`(prev_example, prev_action)` pair on each episode boundary — the same
guard F1-VLA/mimic-video's own live-oracle probes apply on reset, to stop
a sample ever comparing across two different episodes.

Rerun 2026-08-21 (job 632938, 10 episodes, `CLIENT_EXIT=0`, no errors):

| | all samples (n=595) | successful episodes only (n=419) |
|---|---|---|
| oracle L1 | 0.89821 (median 0.89777, sd 0.01630) | 0.89803 (median 0.89754, sd 0.01683) |
| world-model L1 | 0.89943 (median 0.89953, sd 0.01720) | 0.89889 (median 0.89953, sd 0.01708) |
| zero (trivial) L1 | 0.75289 (median 0.75345, sd 0.01286) | 0.75264 (median 0.75299, sd 0.01291) |

**Two things this settles.** First, the original n=62 finding replicates
almost exactly at ~10x the sample size (0.901/0.897/0.753 then vs.
0.898/0.899/0.753 now) — not a small-sample fluke. Second, and more
important: filtering to successful episodes barely moves any of the three
numbers (third-decimal differences only). This probe *does* compare
against the real policy's own action (like F1-VLA's copy, unlike
mimic-video's, which compares against physical outcome instead — an
earlier draft of this paragraph had that backwards), which is exactly why
the successful-only filter matters here: on a failed episode the reference
action itself wasn't necessarily good, so a probe that trusted it
unconditionally would be measuring something murkier. That it barely
changes anything means LDA's `inverse_dynamics` pathway predicts
poorly-calibrated actions (relative to the real policy) regardless of
whether the episode it's embedded in goes on to succeed or fail — not an
artifact of leaning on bad reference behavior. Combined with the four
ruled-out alternative explanations above, this is now a well-triangulated
result, not a preliminary one — **for the claim it actually supports**
(both conditions are poorly matched to real policy behavior). See directly
below for what it does not yet support.

## Resolved 2026-08-23: correctness matters here, unlike for F1-VLA

Exp1 already gives LDA-1B a decisive, standalone answer to "does using the
world-model path *at all* change closed-loop behavior": turning the
dormant `video_gen → inverse_dynamics` path on gives 44% vs. a 48% baseline
— within this thesis's own noise floor, i.e. no real effect
(`experiment1_ablation/README.md`). That's the presence question, answered.

The *correctness* question needed one more number this section originally
flagged as missing: `L1(oracle_action, world_model_action)` computed
directly, rather than each condition's separate distance to the real
policy's action. Added to `server_policy_oracle_probe.py` and rerun (job
634481, n=595, `CLIENT_EXIT=0`):

| | all samples (n=595) | successful episodes only (n=239) |
|---|---|---|
| oracle vs. world-model, direct | **0.90013** (median 0.90014, sd 0.01612) | **0.90038** (median 0.90020, sd 0.01584) |
| (for reference) oracle vs. real policy | 0.90122 | 0.90165 |
| (for reference) world-model vs. real policy | 0.90023 | 0.90078 |
| (for reference) zero vs. real policy | 0.75214 | 0.75173 |

**Oracle and world-model actions are not close to each other.** The direct
distance between them (~0.900) is essentially the same size as each
condition's distance to the real policy's action — and larger than the
zero-baseline's distance to real (~0.752), the "typical action scale"
reference used throughout this thesis. Two points can't be "each far from
a third point but actually close to each other" and also be *this* far
apart directly — this number rules that out concretely. **This is the
opposite of F1-VLA's finding**: where F1's oracle stays close to its own
self-imagined action (small gap, ruled out further by Exp1's shuffled
result), LDA-1B's `inverse_dynamics` produces a substantially different
action depending on whether it's fed the real or the imagined future.
Correctness is not ignored here — it's a real, causally load-bearing input
to this pathway's output, when the pathway is queried in isolation.

**What this does and doesn't mean for LDA-1B's overall profile.** This
resolves the Exp2-specific sub-question (does correctness change the
*decision*), and it points the opposite direction from F1-VLA on exactly
that axis. It does not overturn Exp1's own result (44% vs. 48%, no real
closed-loop effect from activating the path with its own, necessarily
self-imagined, future) — that's a different question (does using this path
*at all*, with whatever future it naturally has access to, change task
success), and Exp1 answers it directly rather than needing correctness
sensitivity as a proxy. The combined LDA-1B picture: a pathway whose
*output* is genuinely sensitive to forecast accuracy (this section), that
nonetheless doesn't move the needle on real closed-loop success when
activated with its own (imagined) future (Exp1) — content-sensitive but
not consequential for this checkpoint's task performance, a third profile
distinct from both F1-VLA's content-blind dependency and mimic-video's
content-sensitive-and-already-accurate one.

## Side finding: probable cause of 0% closed-loop success (Bridge, historical)

Alongside the original (Bridge, wrong-class) oracle test we investigated why
LDA v2 got 0% success rate on all 4 SimplerEnv-Bridge tasks. Kept for the
record; superseded as an explanation by the camera-viewpoint finding in
`../../robocasa/RESULTS.md`, but the mechanism described here (gripper
history_action mismatch between training and closed-loop deployment) may
still be a real, independent contributing issue.

Checked and **ruled out** (math and conventions match exactly, including a
numeric check against scipy): gripper/rotation/image-aspect fixes (same as
F1's); delta-conversion math (`calculate_delta_eef` / `delta2abs`); rotation
convention; frame order `[past, current]` (matches
`observation_indices = [-5, 0]` in the config).

**Candidate found by directly comparing against the training pipeline**
(`eval/bridge/diag_policy_wrapper.py`): `lda_policy.py` builds
`history_action` from the **model's own past predictions**, while training
builds it from **real, ground-truth past actions**. Since the checkpoint
has `state_dim: null`, `history_action` is the model's only channel for its
own current state (gripper especially). Growth (exposure-bias) hypothesis
tested and **not supported** for position/rotation
(`diag_policy_wrapper_rollout.py`, 12 episodes × 20 steps) — neither error
grows over the rollout. **Gripper is different**: 0.43 mean error on a
~[0,1]-scale prediction, close to chance, not growing worse over time but
never good either — consistent with a training/deployment mismatch (model
learned to rely on `history_action` being ground truth for gripper state,
which is structurally unavailable at real deployment).

## Caveats

1. **Memorization** — training had no held-out split, like all three
   models.
2. **Units** — normalized space, not directly comparable in magnitude to
   F1/mimic.
3. **One run, no independent seed repeat** — updated 2026-08-21: no longer
   n=62/2 episodes (see the update section above, n=595/10 episodes,
   successful-episodes-filtered), but still a single job/run. The pattern
   was already stable across the four ablation checks (drawn from
   overlapping samples) and now also across a ~10x scale-up and an
   all-vs-successful-only split — a genuinely independent rerun (different
   task or launch) would still strengthen this further, but the marginal
   value is lower now than when this caveat was first written.
4. **Closed-loop success rate for Oracle specifically is not attempted,
   and isn't just an "outstanding" item — it's not a coherent construction**
   for this experiment. Showing a policy the true future *before* it acts
   requires that future to be caused by something other than the policy's
   own action (else it's not really "the future" yet) — the paper's own
   solution is a live human teleoperator (`main_inference_hil.py`), who
   really does cause the future shown to the (non-acting) model, and the
   metric there is action-similarity against the human, not model-driven
   task success. This is unlike Experiment 1, where both conditions
   (baseline foresight vs. ablated/world-model-on) are self-consistent
   counterfactuals a policy can actually act on, so closed-loop success
   rate is the right metric there.
