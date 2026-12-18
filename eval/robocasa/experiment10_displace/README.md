# Experiment 10 — unexpected object displacement (LDA-1B, RoboCasa)

Design: `thesis/notes/exp10_design.md` (advisor's point 8). Mid-episode
displacement of the cup (as in the robustness tests of Diffusion Policy,
Chi et al., 2023), paired on the 150 seeded cup scenes; forecast off vs on
(authors' checkpoint) and a stale forecast (`stale:<k_D>:<n>` in
`../experiment6_7_swap/server_policy_swap.py`) against the forecast-route
control.

Code: `displace_rc.py` (hook on the gym-level env: after low-level step
`DISPLACE_STEP` the cup is moved `DISPLACE_DIST` m sideways from the robot's
base, perpendicular to the base-to-cup line; left on even scene seeds, right
on odd; not moved if grasped), `run_client_displace.py` (authors' client with
the hook, for `../closed_loop/closed_loop.slurm` via `CLIENT=`), and the same
hook in `../experiment6_7_swap/run_client_swap.py` when `DISPLACE_STEP` is set.

## Check of the hook (2026-12-08, job 814190, `diag_displace.py`, no model)

Scene 1000, the policy replaced by "hold the current pose", displacement
5 cm after step 24 (end of decision 2), against the same run with 0 cm:

- frames of decisions 0-1 identical to the undisplaced run (the hook changes
  nothing before T_D);
- cup moved by 0.0500 m in xy at decision 2 onward, height change 5e-9 m,
  drift over the next 4 decisions 1.5e-8 m (it stays where it is put);
- the frame after the displacement differs (mean |diff| 1.46 grey levels).

## Pilot (2026-12-14, jobs 828479-828483, forecast off = deployed baseline, scenes 1000-1049)

One decision = 12 low-level steps, so T_D = 24 is the end of decision 2 and
T_D = 72 the end of decision 6. Policy noise is not seeded, so only rates are
compared (no paired test). Reference: `baseline_1000.txt` 24/50 (48%).

| T_D | dist | success | Wilson 95% | note |
|---|---|---|---|---|
| 24 | 0 cm | 24/50 | 48% [35, 61] | no-op hook, same rate as baseline |
| 24 | 3 cm | 21/50 | 42% [29, 56] | |
| 24 | 6 cm | 6/50 | 12% [6, 24] | |
| 72 | 3 cm | 13/50 | 26% [16, 40] | |
| 72 | 6 cm | 4/50 | 8% [3, 19] | 3 scenes already grasped, not moved |

First grasp (`first_grasp_step`, robosuite `_check_grasp` on the cup) in the
no-op run: every scene, earliest step 75, median 82, i.e. decision 6-7. So
T_D = 24 is well before the grasp and T_D = 72 is right before it.

Two things the pilot shows about the hook (observations, not tested further):

- At T_D = 72 the hand is already at the cup: in 11/50 (3 cm) and 16/50 (6 cm)
  scenes the grasp check fires at step 72 itself, i.e. the teleported cup
  lands in contact with the fingers. That is a collision with the hand, not
  an unexpected change the policy has to plan around, so T_D = 72 is not used.
- At T_D = 24 with 6 cm the direction matters: on even seeds (sign +1) the cup
  is moved towards the hand (median hand-to-cup distance at step 24: 8.5 cm
  after vs 13.4 cm before) and in 12/25 of those scenes the grasp check fires
  early (steps 44-69); 1 of these 12 succeeds. At 3 cm this does not happen.

## Main runs (queued 2026-12-14)

Step 24, 6 cm, scene sets 1000/2000/3000 (150 scenes), via the submit feeder
(labels `ldae10_*`); outcomes in `../closed_loop/episodes/<label>_<base>.txt`.

| label | server | forecast | displaced |
|---|---|---|---|
| `e10_off_d6` | `closed_loop.slurm`, `CONDITION=baseline` | off (deployed) | 6 cm |
| `e10_on_d6` | `closed_loop.slurm`, `CONDITION=wm_on` | on | 6 cm |
| `e10_control_d6` | `swap_closed_loop.slurm`, `SWAP=control` | on, own forecast via the swap hook | 6 cm |
| `e10_stale_d6` | `swap_closed_loop.slurm`, `SWAP=stale:2:2` | decisions 2-3 get decision 1's forecast | 6 cm |
| `e10_stale_d0` | `swap_closed_loop.slurm`, `SWAP=stale:2:2` | same | 0 cm |

Undisplaced references are existing runs: `baseline_*`, `wm_on_*`,
`exp67_control_*`. Tests: (on − off | displaced) vs (on − off | not
displaced); (stale − control | displaced) vs (stale_d0 − control | not
displaced). Policy noise is unseeded, so pairs are by scene only.

## Results (2026-12-18, jobs 834616-836601, 150 cup scenes, step 24, 6 cm)

Scripts: `analyze_exp10.py` (run from `../closed_loop/episodes`; Wilson 95%
intervals, paired bootstrap over scenes with 20,000 resamples, exact
McNemar), `analyze_direction.py` (hand motion). The cup was moved in all 150
scenes of every displaced condition (no grasp before step 24).

| condition | not displaced | displaced 6 cm |
|---|---|---|
| forecast off (deployed) | 67/150, 44.7% [36.9, 52.7] (`baseline_*`) | 30/150, 20.0% [14.4, 27.1] |
| forecast on | 62/150, 41.3% [33.8, 49.3] (`wm_on_*`) | 27/150, 18.0% [12.7, 24.9] |
| forecast on, own forecast via swap hook (control) | 62/150, 41.3% (`exp67_control_*`) | 32/150, 21.3% [15.5, 28.6] |
| stale forecast, decisions 2-3 | 60/150, 40.0% [32.5, 48.0] | 32/150, 21.3% [15.5, 28.6] |

Paired differences (percentage points, 95% bootstrap interval):

| difference | not displaced | displaced | interaction (displaced − not) |
|---|---|---|---|
| on − off | −3.3 [−12.7, +6.0] | −2.0 [−10.0, +6.0] | +1.3 [−11.3, +14.0] |
| stale − control | −1.3 [−7.3, +4.7] (10 vs 12 discordant) | 0.0 [−4.7, +4.7] (6 vs 6) | +1.3 [−6.7, +9.3] |

The displacement itself costs about 24 points with the forecast off or on
(off −24.7 [−34.0, −16.0], on −23.3 [−32.7, −14.0], both McNemar p < 0.001).
Neither difference changes with the displacement: no sign that the forecast
helps more, or that a stale forecast hurts more, when the robot has to adapt.

The stale forecast was applied: in the per-decision records
(`outputs/exp67/records/e10_stale_*`) the forecast given at decisions 2-3
differs from the fresh one by 46% (relative L2), and by 0 at decision 4. But it
changes the executed action by about as much as redrawing the forecast's own
noise (mean action distance 0.0024 vs 0.0021 at decisions 2-3, displaced and
not). The swap server seeds the policy noise per decision, so stale and control
runs are identical up to step 24 and stay within 1 mm of each other until a
median of step 75; their hand motion towards the cup's new side over decisions
2-3 differs by 0.00 cm [−0.01, +0.01]. On vs off are not noise-paired (the
deployed server is unseeded) and differ by +0.00 cm [−0.32, +0.33] over the
same window. All conditions move the hand about 2.2-2.4 cm towards the new side
within these 2 decisions.

Observation, not tested further: the stale forecast is as far from the fresh
one without a displacement (45%) as with one (46%), so over 1-2 decisions the
forecast's own drift is larger than what a 6 cm cup move adds to it.
