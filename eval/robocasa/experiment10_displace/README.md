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
