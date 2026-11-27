# RL planner (exploratory, not wired into the rover)

A PPO policy that drives toward the ArUco direction using only what the camera
pipeline gives: remembered hazard points (`HazardMemory`, confirm=2, placed by
dead reckoning from the commanded speed), the gyro heading relative to the goal
heading, and the last command. No LiDAR, no pixels.

Code: `sim/rl/zane_env.py` (env + shared sim loop + seek runner, self-check in
`__main__`), `sim/rl/train.py`, `sim/rl/evaluate.py`, policy `sim/rl/zane_ppo.zip`
(3M steps, ~16 min on CPU).

## Setup
- 2-D world: 4-14 random paver blocks (0.13 x 0.20 m) and ~20% craters
  (r 0.12-0.22 m) 0.9-3.6 m ahead; goal 4 m out, +-0.5 m sideways. Success =
  bucket tip within 0.35 m of the goal spot; any body overlap = contact (episode ends).
- Camera: perfect detector, 66 deg HFOV (rover_params.yaml), 0.7-1.5 m from
  the lens, one frame late, 3 cm noise, no occlusion.
- Plant: course_sim's - 0.575x real speed, 0.15 s lag, measured turn deadband,
  1 deg/m drift, gyro noise/bias. 240 s limit.
- Observation: 36 x 10 deg range bins to remembered hazards (2 m cap), sin/cos
  goal bearing, goal-in-view flag, last command. Action: 0-0.12 m/s, +-0.9 rad/s.
- Reward: 10 x progress (true distance, training only), -10 contact, +10 goal, -0.01/step.

## Result (100 held-out layouts, seeds 10000-10099)

| driver | reached | contact | timed out | median time (reached) |
|---|---|---|---|---|
| RL (PPO) | 31% | 39% | 30% | 53 s |
| MarkerSeeker, camera-only* | 22% | 78% | 0% | 64 s |

\* `SeekConfig(camera_hazards=True, camera_only_obstacles=True, lidar_bumper=0,
lidar_odometry=False, max_backups=0)`. Both reached on 21 layouts.

## Why both are poor: dead-reckoning drift
The seek, same layouts, one change at a time:

| change | reached | contact |
|---|---|---|
| baseline | 22% | 78% |
| real speed = commanded (no position drift) | 78% | 21% |
| camera sees from 0.3 m (not 0.7) | 28% | 65% |
| both | 86% | 12% |

Position comes from the commanded speed; the rover makes 0.575x of it, so the
memory places obstacles behind where they are and the driver turns back into
them. The camera's near blind zone matters much less. Fixing position (scan
odometry, ground-plane visual odometry, or scaling the command by the measured
factor) is worth far more than a learned planner.

## Honest limits
- RL trades contacts for timeouts: it is more cautious, not clearly better. 31% is not deployable.
- Sim is optimistic: perfect detector, no occlusion, no slip, no false positives.
- One training run, one seed, no tuning; no rocks beyond craters/blocks; no walls.
- The reward uses the true goal distance; the policy does not.
- The policy was trained against the 0.575 factor; a fresh battery changes it.
