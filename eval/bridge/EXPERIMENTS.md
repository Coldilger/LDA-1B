# Experiments — index

## Central research question

Does the world-model computation performed at inference time carry causal
weight for action selection — or is the benefit entirely a training-time
representational effect?

Each experiment below attacks this question from a different angle, across
all three models under comparison (F1-VLA, mimic-video, LDA-1B). This repo
is LDA-1B's fork; the same five experiments also live in the F1-VLA and
mimic-video forks, each with a model-specific implementation.

**LDA-1B-specific note (updated 2026-08-19):** Bridge closed-loop is still
0% (root-caused 2026-08-14 to a missing proprioception channel, retrain with
real state input landed but didn't fix it — see `RESULTS.md`), and the
leading explanation is now that LDA-1B's representation doesn't transfer
across camera viewpoint at all (egocentric-trained, Bridge is third-person;
supported by a real Bridge 0% result plus a RoboCasa camera-swap test, the
latter with a self-occlusion caveat as of 2026-08-22 — see
`../robocasa/RESULTS.md`'s "Decision" section) — not
a bug waiting on a fix. **Decision: Experiments 1/2/4(/5) below now run
against the confirmed-working RoboCasa checkpoint instead of waiting on
Bridge**, same as Experiment 3 already does, accepting the dataset mismatch
as a stated tradeoff. Bridge's 0% stays documented, just no longer blocks
the rest of this repo's experiments.

## Experiments

- [`experiment1_ablation/`](experiment1_ablation/) — **Ablation of the
  world-model signal.** One hypothesis, two opposite interventions:
  suppress the foresight signal where the model normally uses it (F1,
  mimic-video), or turn it on where the model normally doesn't (LDA-1B).
  **Done, real closed-loop, via RoboCasa.** Rerun 2026-11 on 150 seeded,
  paired scenes: forecast on 62/150 vs. the authors' policy 67/150
  (−3.3 pp [−12.7, +6.0], p = 0.58) — no measurable effect
  (`../robocasa/closed_loop/paired_baseline_vs_wm_on.md`; the first
  unseeded 44% vs. 48% compared different scenes).
- [`experiment2_oracle/`](experiment2_oracle/) — **Oracle injection**
  (run on RoboCasa: `../robocasa/experiment2_oracle/README.md`). **The
  earlier result (oracle and forecast actions 0.90 vs. 0.75 L1 from a
  zero-action baseline, "oracle and world-model actions far apart",
  "opposite finding from F1-VLA") is withdrawn (2026-12-01):** it averaged
  over all 138 output dimensions, 109 of them padding noise redrawn at every
  call. **Recomputed** on the executed 12 × 29 dimensions with matched
  noise (150 scenes, 8850 decisions): the real frame 16 steps ahead changes
  the action by 0.29% of its norm, the model's own forecast by 0.22%,
  another action noise draw by 1.58% — the slot's content matters no more
  than noise in a typical decision, as for F1-VLA.
- [`experiment3_cost/`](experiment3_cost/) — **Cost per decision.**
  Characterizes how much inference-time compute each model actually spends
  on its world-model computation. LDA-1B's default path has no extra
  inference-time cost (the visual-forecasting head is a training-time
  co-objective, unused at inference by default) — but activating it (Exp1's
  world-model-on condition) costs ~68% more per decision (428.2ms vs.
  254.7ms median, measured 2026-08-23, previously never instrumented).
  **Latency measured 2026-08-19 / 2026-08-23** via the confirmed-working
  RoboCasa checkpoint (Bridge still has nothing working to time) — see
  `experiment3_cost/README.md`.
- [`experiment4_probing/`](experiment4_probing/) — **Representation
  probing.** Freezes each model's backbone and trains a small probe head to
  predict future end-effector pose from a single frozen hidden state.
  **Done (2026-08-19), live extraction via RoboCasa, extraction point
  `vl_embs`.** Unlike F1-VLA and mimic-video, both current and future pose
  ARE recoverable by an MLP where ridge fails. Experiment 5 then found this
  is substantially a linear signal ridge's own regularization missed, not
  a genuinely nonlinear encoding — see `experiment4_probing/README.md`.
- [`experiment5_erasure/`](experiment5_erasure/) — **Concept erasure
  (LEACE).** Level A (erase episode identity, same as F1-VLA/mimic-video):
  only partially erased (98.7%→55.3%, not to chance) — consistent with the
  representation not being purely linear in how it encodes things.
  **Decisive test (LDA-specific): erase current pose's own linear
  component, re-check the MLP.** Current pose's MLP recoverability
  collapses (+59.1%→−11.4%) — a linear direction ridge missed accounted
  for nearly all of it. Future pose keeps a smaller, less certain
  nonlinear residual (+65.7%→+13.4%). See `experiment5_erasure/README.md`.

## Follow-up experiments (advisor's list) — status 2026-12-06

Run on RoboCasa (PnPCupToDrawerClose, 150 seeded paired scenes; Wilson /
bootstrap 95% CIs, exact McNemar), except Experiment 12. Thesis chapter 6.

- [`../robocasa/experiment6_7_swap/`](../robocasa/experiment6_7_swap/) —
  **Experiments 6–7** (points 1 and 6), forecast-on mode. Done: other
  forecasts and the real future make no significant difference (control
  62/150); a real frame t−12 or t in the slot costs 18–20 pp, the loss sits
  in the arm and waist commands.
- [`../robocasa/closed_loop/RESULTS_exp8_exp9.md`](../robocasa/closed_loop/RESULTS_exp8_exp9.md)
  — **Experiment 8** (point 7): the text the action head reads disturbs
  the action (B = can: −15 to −17 pp), the forecast does not; limitation:
  the cup scene has no second goal the model can carry out. **Experiment 9**
  (point 4): forecast steps 0/1/4/16 flat (67/57/62/63 of 150); replanning
  frequency (4 / 8 / 12 deployed / 16 of 16 actions executed): 65 / 56 /
  62 / 54 of 150, all paired differences contain 0 (+2.0 to −5.3 pp).
- [`../robocasa/experiment11/`](../robocasa/experiment11/) — **Experiment
  11** (point 5). Done: action-only 42/150 vs. co-trained 24/150 (forecast off) and
  28/150 (forecast on, +2.7 pp vs. off, p = 0.52).
- [`experiment12_audit/`](experiment12_audit/) — **Experiment 12**
  (point 9). Done: 90° orientation bug in our Bridge wrapper; fixed, still
  0/288.
- [`../robocasa/closed_loop/RESULTS_by_task_type.md`](../robocasa/closed_loop/RESULTS_by_task_type.md)
  — **Point 10**, supplementary (separate task sample): no forecast effect
  on six tasks or two types.
- Experiment 10 (perturbed starts, point 8): not started.
