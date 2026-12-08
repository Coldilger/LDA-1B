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

## Results

Pending (pilot of size and time, then the closed-loop runs).
