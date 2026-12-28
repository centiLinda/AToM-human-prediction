---
venue: ICRA
year: 2025
repo: centiLinda__AToM-human-prediction
url: https://github.com/centiLinda/AToM-human-prediction
commit: 47513bb
paper: "AToM: Adaptive Theory-of-Mind-Based Human Motion Prediction in Long-Term Human-Robot Interactions"
languages: Python, C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/run_rounds.py, docker/evaluate.py, docker/sf_scene.py, docker/fetch_weights.sh, docker/paper_values.json
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: "none (simulation); optional public weights of the two neural baselines, 43 MB"
demo: the paper's 8 rounds of scenario 1 with AToM, Social Force and constant velocity, compared with Fig. 2; all three scenarios and all baselines by environment variables
run_command: docker build -t osrr/centilinda__atom-human-prediction:demo . && docker run --rm osrr/centilinda__atom-human-prediction:demo
result: partial
result_detail: "All 3 scenarios run (3 identical repetitions of AToM); 4 of 11 fixed checks pass. S1 AToM prediction error 0.40 m (paper 0.30), below constant velocity (0.54, paper 0.55) and Social Force; S2 0.50 m (paper 0.23), worse than constant velocity 0.37 (0.30 and better than 0.37 if the first prediction of each round is left out, see Test of this branch); S1 detour 0.18 m (paper 0.42); S3 11.1 steps to goal in 14 of 15 rounds (paper 11.2), 1 round stuck; Social Force collisions of Fig. 3 not reproduced (0 of 7)"
fixes: PATH_TO_YOUR_WS replaced in the image; Enter prompt and restart scripts replaced by a step driver; catkin_make_isolated instead of catkin_make; metrics written here (none upstream); ROS apt source moved to packages.ros.org; python-dateutil pinned for pandas
image_size: 3.6 GB
build_minutes: 3
work_minutes: 155
date: "2026-12-28"
---

## Summary

The released code builds and runs headless in all three simulated scenarios of the paper, with AToM and all four baselines. The paper gives its simulation results only as curves (Fig. 2) and bars (Fig. 3), so the values were read from the figures.

- **Prediction error, scenario 1:** AToM is better than every baseline, as in the paper, but its mean error is 0.40 m against 0.30 m, and it does not fall steadily over the rounds.
- **Prediction error, scenario 2:** AToM's error is 0.50 m against 0.23 m in the paper, and it is worse than constant velocity (0.37 m), which contradicts the paper's ordering. This depends on our definition of the error: see "Test of this branch".
- **Robot detour and distance, scenario 1:** the detour is less than half of the paper's (0.18 m against 0.42 m) and the minimum distance is 1.38 m against 1.92 m. The released planner constant `sigma_side = 0.66` explains part of this (see Result).
- **Scenario 3:** AToM needs 11.1 steps on average where the robot reaches the goal (paper 11.2), but the robot stays stuck in the doorway in one of 15 rounds. The seven Social Force collisions of Fig. 3 do not occur; that robot stops in the doorway instead.

The pass criterion was written before the first run and was not changed; 4 of its 11 checks pass, so the demo prints FAIL and the result is `partial`.

## Repository

ROS 1 packages: `helpers` (messages, `trigger.py`), `ilq_solver` (modified ILQGames library, Unscented Kalman Filter, one prediction node per scenario) and `simu_1`, `simu_2`, `simu_3` (scripted human, robot, planner, plots, baselines). There are no tests, no metric scripts and no recorded results. MIT licence.

## Steps

1. **Paper.** arXiv 2502.05792; the figures were taken from the arXiv source. There are no tables with simulation results.
2. **Criterion.** Thresholds were written before any code was run: kept with the raw runs. They are listed with their outcome under Result.
3. **Definition of the prediction error.** The paper does not give the horizon or the end of the ground truth. Definitions were compared on the constant velocity baseline only, which does not depend on the solver, before AToM was run. Prediction points 1 to 9, compared up to the end of the round and averaged over all pairs, reproduce the paper's constant velocity curve of scenario 1 within 0.02 m per round and that of Human 2 in scenario 2 within 0.01 m. The addendum first said "points 0 to 9" by mistake; this was corrected after a constant velocity run and before any AToM run.
4. **Build.** `ros:noetic-ros-base-focal`; the image's apt source answers 403 and is replaced by `packages.ros.org`. `catkin_make` does not fit, because `ilq_solver/CMakeLists.txt` globs `${CMAKE_SOURCE_DIR}/src`; `catkin_make_isolated` works.
5. **Runner.** `docker/run_rounds.py` starts the authors' nodes unmodified, sets `/trigger` for each step, keeps the prediction node alive over the rounds as `restart_simu_*.sh` does, and records every message. The plot node is not started.
6. **Problems on the way.** pandas needed `python-dateutil>=2.8.1`; PySocialForce writes `file.log` in the working directory, which must be writable.
7. **Neural baselines.** Inference only. Trajectron++: `eth_attention_radius_3` from the branch `eccv2020` of its repository; its configuration equals the bundled `config.json` except `batch_size` (257 against 256). MemoNet: `training_trajectory/model_encdec_trajectory` from the Google Drive folder in its README.
8. **Repetitions.** Three repetitions of AToM per scenario gave identical trajectories, predictions and parameters, so the other methods were run once or twice. A build without optimisation flags (`BUILD_TYPE=` empty) gives the same trajectories, predictions and parameters in all three scenarios, so the compiler settings do not explain the differences from the paper.

## Result

Means over the rounds; paper values read from the figures.

| Scenario 1 (8 rounds) | AToM | paper | CV | paper | SF | paper | Trajectron++ | paper | MemoNet | paper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prediction error (m) | 0.401 | 0.303 | 0.541 | 0.551 | 1.891 | 0.519 | 0.650 | 0.593 | 1.634 | 1.070 |
| Detour (m) | 0.177 | 0.425 | 0.187 | 0.301 | 0.337 | 0.420 | 0.184 | 0.331 | 0.301 | 0.419 |
| Minimum distance (m) | 1.383 | 1.924 | 1.404 | 1.540 | 1.629 | 1.706 | 1.404 | 1.639 | 1.686 | 2.105 |

| Scenario 2 (8 rounds) | AToM | paper | CV | paper | SF | paper | Trajectron++ | paper | MemoNet | paper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prediction error, Human 1 (m) | 0.498 | 0.228 | 0.372 | 0.344 | 1.410 | 0.712 | 0.473 | 0.547 | 1.101 | 0.880 |
| Prediction error, Human 2 (m) | 0.264 | 0.082 | 0.019 | 0.018 | 0.875 | 0.411 | 0.212 | 0.363 | 0.473 | 0.462 |
| Detour (m) | 0.560 | 0.841 | 0.655 | 0.838 | 0.598 | 0.825 | 0.636 | 0.801 | 0.643 | 0.854 |
| Minimum distance (m) | 0.481 | 0.575 | 0.489 | 0.510 | 0.561 | 0.543 | 0.458 | 0.364 | 0.497 | 0.500 |

AToM prediction error per round:

| Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Scenario 1 | 0.69 | 0.25 | 0.39 | 0.33 | 0.34 | 0.54 | 0.28 | 0.37 |
| paper | 0.61 | 0.52 | 0.28 | 0.23 | 0.24 | 0.22 | 0.19 | 0.14 |
| Scenario 2, Human 1 | 0.49 | 0.76 | 0.28 | 0.31 | 0.37 | 0.39 | 0.62 | 0.76 |
| paper | 0.47 | 0.32 | 0.23 | 0.26 | 0.20 | 0.08 | 0.15 | 0.12 |

Scenario 3 (15 rounds):

| | AToM | paper | SF | paper |
| --- | --- | --- | --- | --- |
| Steps to goal, rounds that reach it | 11.14 (14 rounds) | 11.2 | 10.50 (10 rounds) | 12.6 |
| Rounds stuck in the doorway | 1 | 0 | 5 | 0 |
| Rounds with distance below 0.5 m | 0 | 0 | 0 | 7 |
| Rounds with "Bump into human!" (step refused by `robot.py`) | 1 | not given | 0 | not given |

Without any waiting human (the code as launched): AToM 11.27 steps, all 15 rounds reach the goal, 2 rounds with a refused step; Social Force 5 rounds stuck.

Checks fixed before the first run (output of `docker/evaluate.py`):

```
FAIL C1 S1 AToM ADE within 30 % of the paper and falling: mean 0.401 (paper 0.303), round 1 0.695, last 0.372
ok   C2 S1 AToM ADE below cv: 0.401 / 0.541
ok   C2 S1 AToM ADE below sf: 0.401 / 1.891
FAIL C3 S1 AToM detour within 25 % of the paper: 0.177 (paper 0.425)
FAIL C3 S1 AToM min_dist within 25 % of the paper: 1.383 (paper 1.924)
FAIL C2 S2 AToM ADE below cv: 0.498 / 0.372
ok   C2 S2 AToM ADE below sf: 0.498 / 1.410
FAIL C3 S2 AToM detour within 25 % of the paper: 0.560 (paper 0.841)
ok   C3 S2 AToM min_dist within 25 % of the paper: 0.481 (paper 0.575)
FAIL C4 S3 AToM time to goal within 1 step of 11.2, no collision: 12.07 steps, 1 collision rounds
FAIL C5 S3 SF has more collisions and is slower than AToM: 0 / 1 rounds, 15.33 / 12.07 steps
[demo] RESULT: FAIL (4 of 11 checks)
```

A round that never reaches the goal counts as 25 steps, the limit of the runner. This was decided after the stuck round was seen; leaving such rounds out gives 11.14 steps, and C4 would still fail because of the refused step in round 13.

### Why the numbers differ (diagnosis after the scored runs, not part of the criterion)

- **Social Force.** PySocialForce 1.1.2 passes the whole configuration to `PedState` (`simulator.py`), which looks for `max_speed_multiplier` at the top level, so the authors' values under `[scene]` have no effect: the multiplier is 1.3 and the step 0.4 s, and a pedestrian covers at most 0.52 of its speed per step. With the `[scene]` section in effect (`docker/sf_scene.py`) the error is 0.570 m in scenario 1 (paper 0.519) and 0.843 m in scenario 2 (paper 0.712). The paper's numbers therefore fit a library in which this section is used.
- **Planner.** The paper's detours are larger for every method, also for constant velocity, whose predictions are the same as in the paper. With `sigma_side = 1.0` instead of the released 0.66 in `mpc.py`, constant velocity gives minimum distances 1.92, 1.85, 1.93 m in rounds 1-3 (paper 1.92, 1.85, 1.93), and Social Force with its `[scene]` section gives 2.39, 2.18, 2.07, 1.85, 1.53, 1.17 m in rounds 1-6 (paper 2.38, 2.19, 2.08, 1.84, 1.53, 1.16) and a mean error of 0.520 m (paper 0.519). Rounds 7-8, and rounds 4-8 of constant velocity, still differ. Was the paper run with other planner constants than the released ones? This looks likely but is not confirmed.
- **AToM.** The wider planner does not bring AToM closer: 0.503 m in scenario 1 and 0.854 m in scenario 2. The paper says that the process and measurement noise were set to empirical values; the released filter is created anew at every step with identity covariances (`exec/simple_2_agent_exchange.cpp`, `kalman/StandardBase.hpp`). Did the paper use other values? Not confirmed.
- **Does the adaptation help?** With the same solver restarted in every round ("frozen"), the error is 0.440 m in scenario 1 (0.401 m with adaptation over the rounds) and 0.605 m in scenario 2 (0.498 m).
- **Doorway.** In the stuck rounds the planner repeats one step that `robot.py` refuses as too close to the lower wall ("Bump into wall!", 62 times with Social Force, 15 with AToM). Once the human stands at its goal nothing changes any more.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/centiLinda__AToM-human-prediction.git
cd centiLinda__AToM-human-prediction
docker build -t osrr/centilinda__atom-human-prediction:demo .
docker run --rm osrr/centilinda__atom-human-prediction:demo          # scenario 1, about 6 minutes

# everything (about 1.5 hours); <out> must be writable by uid 1000
docker/fetch_weights.sh <weights>
docker run --rm -v <out>:/out -v <weights>:/weights:ro -e ATOM_OUT=/out -e SCENARIOS="1 2 3" \
  -e METHODS="atom sf cv frozen sf_scene trajectron memonet" osrr/centilinda__atom-human-prediction:demo
```

`WAIT_RULE=never` runs scenario 3 without a waiting human; `SIGMA_SIDE=1.0` runs the planner diagnosis on a temporary copy of `mpc.py`.

## Limitations / notes

- Paper values were read from the curves (error about 0.02 m).
- Scenario 3: the authors set `/moving` by hand when the human waits, and the schedule is not published. The rule used here was fixed beforehand: in rounds 1-5 the human waits before the doorway until the robot is through; in rounds 6-10 only if the robot is at least as far; in rounds 11-15 never.
- Scenario 2 is evaluated on its first 8 steps (8 m at 1 m/s), because the robot does not always stop within 0.3 m of the goal.
- The weights used by the authors for Trajectron++ and MemoNet have other folder names than the public ones; that they are the same files is likely (MemoNet's Human 2 curve agrees within 0.05 m) but not confirmed.
- The user study (Fig. 6) needs people, a robot and a motion capture system and was not attempted.
- Runs were limited to 2 CPUs (`--cpus=2`), the build to 2 jobs; no GPU was used. The nodes wait for each other in every step, so the load of the host does not change the result; the median step took 0.3 s.

## Reviewer note (2026-12-28)

- All means of the three scenarios (first repetition of every method) were computed again from the recorded positions with separate code: equal to the tables. The three AToM repetitions are identical, so they show
  that the run is repeatable, not how much it varies.
- More support for other planner constants in the paper: with `sigma_side = 1.0` the mean detours of the baselines also come close to the paper. Scenario 1: constant velocity 0.308 m (paper 0.301, released value 0.187),
  Social Force with `[scene]` 0.403 (0.420). Scenario 2: constant velocity 0.811 (0.838, released value 0.655), Social Force 0.767 (0.825). AToM stays far away (0.266, paper 0.425). Found after the scored runs.
- `partial` stays: 4 of 11 preset checks pass.

## Test of this branch

Extra analysis of 2026-12-28, made after the scored runs. The criterion and its result (4 of 11) are unchanged.

**First prediction of each round.** The paper does not define the prediction error exactly. If the first prediction of every round is left out, the constant velocity curve of scenario 1 agrees within 0.01 m in every round (0.02 m before), and Social Force with `[scene]` in effect and `sigma_side = 1.0` agrees within 0.01 m in all 8 rounds as well (up to 0.07 m before). So the paper probably used this definition. The recorded runs then give:

| Mean prediction error (m), first prediction left out | AToM | frozen | constant velocity | paper, AToM | paper, constant velocity |
| --- | --- | --- | --- | --- | --- |
| Scenario 1 | 0.327 | 0.290 | 0.551 | 0.303 | 0.551 |
| Scenario 2, Human 1 | 0.296 | 0.346 | 0.369 | 0.228 | 0.344 |
| Scenario 2, Human 2 | 0.176 | 0.431 | 0.018 | 0.082 | 0.018 |
| Scenario 1, `sigma_side = 1.0` | 0.384 | - | 0.551 | 0.303 | 0.551 |
| Scenario 2, Human 1, `sigma_side = 1.0` | 0.657 | - | 0.369 | 0.228 | 0.344 |

- With the released planner, AToM is then better than constant velocity for Human 1 in scenario 2, as in the paper. With `sigma_side = 1.0` it is not.
- The advantage of the adaptation over the rounds in scenario 1 (0.401 against 0.440 m above) turns around (0.327 against 0.290 m).
- With this definition the first check (C1) and the comparison with constant velocity in scenario 2 (C2) would pass, 6 of 11 in total.
- `docker/evaluate.py` now also prints these values (`ade_no1`, `ade_h2_no1`), for information only.

**Scenario 3 with `sigma_side = 1.0`.** AToM reaches the goal in all 15 rounds, in 11.6 steps on average, with no refused step near the human. Social Force still stays stuck (8 rounds with `[scene]` in effect).

**Setting of the filter.** In the three executables the filter is built with `ukf(1.0)`, and the comment beside it says `alpha=0.1`. One extra run with 0.1, planned before the run and with nothing else changed, does not come closer to the paper: 0.509 m in scenario 1 and 0.478 m in scenario 2 (0.435 and 0.278 m with the first prediction left out). The commented-out line `this->V.setIdentity()` has no effect on this filter: `V` is used only by the extended Kalman filters.

**PySocialForce.** Neither PyPI release (0.2.1, 1.1.2) nor any commit of the repository since the `[scene]` section exists uses `max_speed_multiplier` from `[scene]`. A few forks do; there `simulator.py` has `PedState(state, groups, self.scene_config)`.

**Speed estimates.** In scenario 2 the speed limit that AToM estimates for Human 1 at the end of rounds 1 to 7 is 0.45, 0.54, 0.68, 0.78, 0.89, 1.02, 1.09 m/s; the simulated speeds are 0.5 to 1.1 m/s in steps of 0.1. In round 8 it is 0.71 (1.2).

**Final test.** Fresh clone of this branch, built without cache in 3 minutes (`--cpus=1.5 --memory=24g`, no GPU). The default demo gives the values of scenario 1 above for AToM, Social Force and constant velocity, and ends with `FAIL (2 of 5 checks)`. The same image with `-e SIGMA_SIDE=1.0 -e METHODS="atom sf_scene cv"` gives the `sigma_side = 1.0` values of scenario 1 again and ends with `FAIL (2 of 4 checks)`. The other scenarios and the neural baselines were not repeated for this test.
