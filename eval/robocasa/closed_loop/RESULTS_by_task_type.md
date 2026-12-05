# LDA-1B on RoboCasa GR1: Experiment 1 by task and task type (advisor's point 10), 2026-12-03

**Status (2026-12-05): supplementary.** The advisor's point 10 asks for a
comparison by task type within the task samples the experiments use. LDA-1B's
sample is one task (PnPCupToDrawerClose), so that comparison is not possible;
the five tasks below are a separate sample, used in no other experiment, and
the result is reported only as a supplementary check (thesis Section 4.5).

Question: does the forecast's effect depend on the kind of task? Experiment 1
(authors' policy without forecast vs. world-model-on: video_gen → inverse
dynamics, our composition of two trained tasks) is repeated on five more of
the 24 tasks the `LDA-robocasa` checkpoint was trained on.

Task types (thesis Section 4.5): the 6 trained "...Close" tasks need the
object placed **and** a door or drawer closed (two checked subgoals with
sustained contact), the 18 `PosttrainPnPNovel...SplitA` tasks are
single-stage pick-and-place. Three tasks of each type:

- place-and-close: PnPCupToDrawerClose (Experiment 1's 150 pairs, scene seeds
  1000–1049 / 2000–2049 / 3000–3049), PnPPotatoToMicrowaveClose,
  PnPBottleToCabinetClose;
- pick-and-place: PosttrainPnPNovelFromPlateToBowlSplitA,
  PosttrainPnPNovelFromTrayToPotSplitA,
  PosttrainPnPNovelFromCuttingboardToBasketSplitA.

The five new tasks: 50 scenes each (seeds 1000–1049), same scene in both
conditions. Runs: `closed_loop.slurm` with `ENV_TASK`, jobs in
`jobs_point10.txt`, logs `episodes/t10<task>_{baseline,wm_on}_1000.txt`
(all 10 runs `CLIENT_EXIT=0`, 50 episodes each). Analysis:
[`analyze_point10.py`](analyze_point10.py) (Wilson, paired bootstrap
stratified by task and seed base, exact McNemar, Holm over the six tasks;
type-level differences weight the three tasks equally), output
`analyze_point10-805997.out`, numbers in `point10_summary.json`.

## Result

| task | type | n | no forecast | forecast on | paired diff [95% CI] | discordant (no-fc only / fc only) | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|
| CupToDrawer | place-and-close | 150 | 67/150 = 45% | 62/150 = 41% | -3.3 pp [-12.7, +6.0] | 29 / 24 | 0.583 | 1.000 |
| PotatoToMicrowave | place-and-close | 50 | 19/50 = 38% | 22/50 = 44% | +6.0 pp [-8.0, +22.0] | 6 / 9 | 0.607 | 1.000 |
| BottleToCabinet | place-and-close | 50 | 37/50 = 74% | 31/50 = 62% | -12.0 pp [-24.0, +0.0] | 8 / 2 | 0.109 | 0.656 |
| PlateToBowl | pick-and-place | 50 | 26/50 = 52% | 25/50 = 50% | -2.0 pp [-20.0, +16.0] | 11 / 10 | 1.000 | 1.000 |
| TrayToPot | pick-and-place | 50 | 19/50 = 38% | 21/50 = 42% | +4.0 pp [-10.0, +18.0] | 6 / 8 | 0.791 | 1.000 |
| CuttingboardToBasket | pick-and-place | 50 | 30/50 = 60% | 27/50 = 54% | -6.0 pp [-26.0, +14.0] | 15 / 12 | 0.701 | 1.000 |

| type | tasks | pairs | no forecast | forecast on | paired diff, task-weighted [95% CI] | discordant | McNemar p (pooled) |
|---|---|---|---|---|---|---|---|
| place-and-close | 3 | 250 | 123/250 = 49.2% | 115/250 = 46.0% | -3.1 pp [-10.2, +4.0] | 43 / 35 | 0.428 |
| pick-and-place | 3 | 150 | 75/150 = 50.0% | 73/150 = 48.7% | -1.3 pp [-11.3, +8.7] | 32 / 30 | 0.899 |

interaction (place-and-close effect - pick-and-place effect): -1.8 pp [bootstrap 95%: -14.2, +10.4], two-sided bootstrap p = 0.798

No task and neither type shows an effect of the forecast: every per-task CI
contains 0 (largest: BottleToCabinet −12.0 pp, McNemar p = 0.11, Holm 0.66),
both type-level differences are small (−3.1 and −1.3 pp), and the difference
between the types is −1.8 pp [−14.2, +10.4]. The no-forecast success rates
differ between tasks (38–74%), so the null is not a floor or ceiling effect.

Caveats: 50 pairs per new task detect only large per-task effects (CI
half-width ~15 pp); three tasks per type, chosen by us, so the type contrast
says nothing about other tasks of the same type; place-and-close confounds
long-horizon with contact-rich (Section 4.5).
