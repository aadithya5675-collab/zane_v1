# Navigation changes — October 2026

Work done on the laptop only, against pure-Python modules and the 2-D
ray-cast simulator. **Nothing here has been run on the rover. Every
behavioural change is unverified on hardware** and has a switch in
`rover_params.yaml` so it can be turned off on the floor.

A one-time backup of the untouched tree is at
`../zane_v1_backup_original` (also: the tree was clean at commit `78665f6`,
pushed to `origin/master`, before any of this started).

Hard constraints held throughout: `shadow_mode` still defaults true; scan
watchdog, command watchdog, fail-closed hardware PWM and the IMU-dropout
fallback are untouched; no speed limit raised and no stop distance lowered;
nothing in navigation reads arena-wall returns; pure modules import no ROS.

---

## 1. Benchmark

`tools/benchmark_nav.py` drives the **production** `prepare_scan` and
`LocalPlanner` through 10 scripted scenes (single box, offset box, slalom,
doorway, wall with a side gap, wedged in a corner, four random clutter
fields) in `test/sim_world.py`'s ray-caster. To keep it honest about turning
the plant is not ideal: one cycle of command latency, a 0.15 s first-order
motor lag, 1 cm range noise, a third of beams dropped (as the RPLIDAR does),
gyro noise. `--phantoms N` adds N two-beam glints per scan (which despeckle
cannot remove). Results vary noticeably with the noise seed, so decisions
were taken on four seeds, not one.

Companion tools: `tools/trace_scenario.py` (print every state change in one
scene), `tools/turn_bench.py` (IMU-turn accuracy in open space),
`tools/duty_table.py` (commanded twist → duty → modelled wheel motion).

### Before / after (per run of 10 scenes, mean of seeds 0–3)

"Baseline" is the new code with every new switch off and
`despeckle_method: matrix`. Its seed-0 run is identical to a run on the
untouched code (661.3 s, same counts), which also shows the switches really
restore the old behaviour.

| Metric | Baseline | New defaults | Baseline + 3 phantoms/scan | New + temporal filter + 3 phantoms/scan |
|---|---|---|---|---|
| Scenes reached (of 40) | 35 | 38 | 34 | 40 |
| Total time, s | 691 | 666 | 754 | 632 |
| Stops | 212 | 110 | 215 | 97 |
| Re-plans | 209 | 118 | 251 | 109 |
| Rotation, deg | 3957 | 1878 | 5080 | 1834 |
| Time in HALT, s | 74 | 29 | 70 | 24 |
| Time in TURN, s | 59 | 40 | 87 | 37 |
| Time TRAPPED, s | 1.5 | 0.2 | 7.7 | 0.1 |
| Collisions | 0 | 0 | 0 | 0 |
| Near-miss steps (< 5 cm true clearance) | 0 | 0 | 0 | 0 |
| Closest true clearance, m | 0.063 | 0.066 | 0.063 | 0.061 |
| CPU per scan (laptop), mean ms | 9.3 | 2.3 | 9.5 | 4.9 |

A scene that is not reached counts its full time limit (90–180 s), and most
of the remaining time is cruising at the unchanged 0.12 m/s, so "total time"
moves less than stops, HALT time and rotation do. The baseline failed
`corner_start` on every seed (never escaped in 120 s, ~2700° of rotation);
the new defaults escape it on every seed. The two failures left are both
`clutter_0`, and the baseline fails that scene on those seeds too:
* Seed 3: the rover is squeezed between boxes (see section 5).
* Seed 2: a full 70° turn the other way, allowed since the mission fix
  below, sent the rover on a long detour and it ran out of time. Before that
  fix, 39/40 were reached. The fix was kept because without it the full
  two-cycle mission times out.

### Full mission (MuJoCo, `sim/run.py`, two cycles, 600 s limit)

The first full-mission run of the new code **timed out** on the diagram
layout, where the backup completes it. Two causes, both fixed and
re-checked:

1. The direction hold, set by an open-loop right pivot, refused a measured
   135° left turn towards the goal. Each further right pivot renewed the
   hold, and the rover went 225° the long way round. Fix: full other-way
   turns are allowed (table below).
2. `ObstacleMap` ray clearing erased low rocks (see `sim/planning.py`).
   Fix: off by default.

| Layout | Legacy planner + legacy map | New defaults |
|---|---|---|
| diagram (seed 1), the slow test | DONE 382 s | DONE 388 s |
| random seed 2 | timeout, 1 arrival, **30 wall hits** | timeout, 2 arrivals, 0 wall hits |
| random seed 3 | timeout, 2 arrivals | timeout, 2 arrivals |
| random seed 4 | timeout, 3 arrivals | **DONE 401 s** |

No rock touches in any of these. Random layouts are hard for both versions.
The new code is no worse on any of them and better on two, but four
episodes is a small sample.

How each change was kept or dropped: each was benchmarked alone against the
baseline and left out of the full set one at a time. Kept: direction hold
(taking it out → 8/10), scaled hold check (taking it out → 9/10, 345 stops),
shorter blocked turns, margin escape, short-straight rejection, hunting
detection, scan settling once its minimum was raised to 0.2 s. Kept
available but **off**: `turn_profile` (worse in 4 of 4 seeds; 711 vs 646 s
mean) and `replan_while_moving` (neutral). The raw runs are in
`tools/bench_results/`.

Per-scan CPU is `prepare_scan` + `plan()` on this laptop (i7-class, Python
3.12). The Pi 5 will be slower — expect roughly 3–5x — **unverified**; check
with `tools/bench_planner.py` on the Pi.

---

## 2. What changed, file by file

### `rover_obstacle_avoidance/scan_geometry.py`
* **`despeckle()` grid hash** (`method='grid'`, default). Points are hashed
  into cells one `radius` wide and compared only with the 3x3 neighbourhood;
  protected near points are never tested. Output is **identical** to the old
  all-pairs matrix (tested on random clouds). Laptop timings:

  | points | matrix | grid |
  |---|---|---|
  | 450 | 4.7 ms | 0.7 ms |
  | 1050 | 25.4 ms | 1.9 ms |
  | 1800 | 79.9 ms | 6.7 ms |

  `method='matrix'` is still there (`despeckle_method: matrix`).
* **`ScanFilter`** — temporal persistence. A return beyond `protect_within`
  survives only if the previous scan had one within `temporal_radius`
  (0.15 m) of it, after rotating the previous scan by the measured yaw change.
  Near returns are never delayed. First scan after start or a gap passes
  unfiltered. With 3 phantoms/scan it cut benchmark time 11–21% and recovered
  failed scenes; with no phantoms it changes nothing. Costs ~2.5 ms/scan on
  the laptop (pure-Python inner loop).
* `prepare_scan()` gained `despeckle_method`, `scan_filter`, `rotation`,
  `self_extra` — all defaulting to the old behaviour when not passed.

### `rover_obstacle_avoidance/local_planner.py`
New `PlannerConfig` settings (node picks them up automatically):

| Setting | Default | What it does |
|---|---|---|
| `settle_mode` | `scan` | Stop waiting at a halt once two consecutive scans agree on the lane ahead (±`settle_range_tolerance` 0.03 m) and the gyro reads < `settle_yaw_rate` 0.05 rad/s; never before `settle_min_time` 0.20 s, never after `settle_time` 0.35 s. `fixed` = old timer. Without an IMU it waits at least 2 × min. |
| `turn_profile` | **false** | Cap turn rate at √(2·`turn_decel`·error) and finish early by measured rate × `turn_lead_time`. Better in isolation (turn_bench: worst overshoot 2.2°→1.6°, 6.3°→3.6° at double lag) but worse in the full benchmark: the early finish left turns ~5–8° short and the rover missed gaps it had aimed at. Left off; try it if floor logs show overshoot. At current gains the decel cap never binds. |
| `turn_shorten_when_blocked` | true | A measured turn whose remaining sweep is found blocked (often 1–2° of scan noise) now stops where the body still fits instead of being abandoned with a 3 s cooldown — the cooldown handed control to the open-loop pivots, which flip direction. |
| `hold_turn_direction` | true | For `turn_direction_hold` (4 s) after committing to a turn direction, pivots the other way are refused unless nothing else is feasible; if that leaves nothing and reverse had been withheld (`max_backoff`), reverse is offered again first. A measured turn the other way is still allowed when the body can sweep the *whole* way to an open bearing (only partial other-way turns are see-saws). Released on open floor. **Biggest single win**: without it 8/10 scenes; the corner scene see-sawed ±30° for two minutes. Also fixes the two dead-reckoned dead-end tests that were `xfail` since 2026-09-18. |
| `replan_while_moving` | **false** | When an arc's commit expires with the lane still past `stop_distance`, choose the next one from the moving scan instead of halting. Neutral in simulation (614 vs 615 s), so off. |
| `margin_escape` | true | Points already inside the inflated footprint made every primitive "collide" at its first pose, including moving away. They now only block manoeuvres that bring the true body closer to them. |
| `scaled_hold_check` | true | **Bug fix.** A held manoeuvre was re-checked against 40% of `min_progress` (8.8 cm), but a reverse at 0.025 m/s can only cover 7.5 cm in the horizon, so every reverse was dropped the cycle after it was chosen ("REVERSE no longer clear" loops). Now scaled the way `score()` scales it. Also: reversing past `max_backoff` (last resort only) no longer counts as progress for the stuck detector. |
| `reject_short_straight` | true | Just outside `stop_distance` (typically right after backing off), straight-on won because it goes furthest, then crossed `stop_distance` 5 cm later: forward–stop–reverse for minutes. Straight is not offered when it would reach `stop_distance` within `commit_time`. |
| `detect_hunting` | true | Third stuck test: ≥ `hunting_rotation` (1.5 rad) turned since last progress while the heading stayed within `hunting_span` (0.8 rad). The old tests (turned > 1.2 circles, or barely turned) both miss a see-saw. |
| `goal_turn_when_behind` | true | Only when `course_is_goal` (set by `GoalPlanner` in `sim/autonomy.py`). See below. |

### GoalPlanner with the goal behind (`local_planner.py`, `sim/autonomy.py`)
`_cruise` treated an error over `realign_max_error` (100°) as "adopt this
heading as the new course" and drove straight forward — away from the goal.
For a goal that reset could not even stick, since the goal bearing is
recomputed every cycle. Now: `LocalPlanner.course_is_goal` (False by default,
True in `GoalPlanner`) separates goal-seeking from restoring the original
heading. With a goal behind, the planner starts an IMU turn towards it, as
far as the body can sweep; restoring the start line keeps the old rule.

### `rover_obstacle_avoidance/lidar_navigator_node.py`
New node parameters: `despeckle_method` (`grid`), `temporal_filter` (true),
`temporal_radius` (0.15), `temporal_reset_gap` (0.3 s — a longer scan gap
resets the filter). The filter's rotation comes from `/imu/yaw` when fresh,
otherwise from the last commanded rate (zero in shadow / paused). Watchdogs
and shadow handling untouched.

### `rover_obstacle_avoidance/imu_node.py`, `mpu6050.py`
Calibration read 500 samples back to back with no pacing, so it covered a
fraction of a second and re-read the same register contents. Now
`paced_samples()` (pure, in `mpu6050.py`, clock/sleep injectable) schedules
reads on a fixed timetable at the chip's sample rate (200 Hz → 2.5 s for 500
samples). **Startup now takes ~2.5 s longer.** Unverified on hardware.

### `rover_obstacle_avoidance/rover_motor_driver.py`
The multi-line f-string (Python 3.12-only syntax) is now a plain
concatenation. A test parses every package source with
`feature_version=(3, 10)`; all pass, so it should load on Humble's Python
3.10 (not run on 3.10 itself — only parsed).

### `sim/planning.py` — `ObstacleMap`
* Hits must be independent: a cell only gains a hit if
  `min_hit_interval` (0.25 s) has passed since its last one, or the rover has
  moved `min_hit_move` (0.10 m). Three scans of one glint no longer make a
  rock.
* Free-space ray clearing (`clear_rays`) — **implemented but OFF by
  default.** Cells along each ray, up to two cells short of the return,
  lose `free_decrement`, except cells within ~1.5 cells of anything hit this
  scan. In the full MuJoCo mission it was harmful: a 20–40 cm rock is not in
  every beam's path at every range, so rays passing over it erased it. With
  the legacy planner it turned a completed diagram mission into a timeout
  with 139 wall hits. A 2-D LiDAR over low rocks cannot prove a cell is
  free.
* Optional `decay_per_s` (0 = off; rocks do not move).
* With the defaults, only the independent-hit rule changes behaviour.
  `ObstacleMap(min_hit_interval=0, min_hit_move=0)` restores the old map.
* `add_scan(points, pose, t=None)`: without `t`, calls are 0.1 s apart.
  `Stage1` now passes its clock.

### `test_cases/wall_filter/wall_filter.py` and `sim/autonomy.py`
* **Wired in.** `Stage1._travel` splits every scan with `WallFilter` before
  the obstacle map, the recovery check or the planner sees it. Uncertainty
  grows with metres driven since the last accepted marker fix
  (`since_fix_m`). The virtual fence (from pose + known arena size) is what
  keeps the rover off the walls. `Stage1(wall_filter=False)` turns it off.
* **Rocks near walls kept.** Before, everything inside a band that grows to
  60 cm on a stale pose was "wall", so a rock 30 cm from the wall was
  discarded. Now (`fit_walls`, on) each wall's returns are fitted with a
  robust line (offset + slope, which absorbs a pose that is shifted and
  rotated) and only points within `line_tolerance` (6 cm) of that line, or
  beyond it, are wall. When too few points of a wall are visible to fit
  (glass walls, out of view) only the base 15 cm band applies.
* In the sim the glass walls are invisible to the LiDAR, so this is mostly
  a no-op there; it matters on the real arena.

### Frame convention (documented in `wall_filter.Arena`)
**One arena frame:** origin at a corner, x along the 9 m length 0→9, y
across the 5 m width 0→5, z up — as `sim/arena.py`, `planning.py`,
`autonomy.py` already used. `wall_filter.Arena()` now defaults to it;
`Arena.centred()` gives the old y ∈ [−2.5, 2.5] frame, which the existing
wall-filter tests now request explicitly. `localization.py` is
frame-agnostic (it solves in whatever frame `MarkerMap` positions are given
in); its tests use the centred frame, which is fine as long as the marker map
and everything downstream agree. **For the rover, survey marker positions in
the corner frame.** `test_cases/mission/mission.py` still uses its own
centred layout and is superseded by `sim/arena.py`, as its header says.

### Tests changed
* `test/test_october_changes.py` — new, 44 tests: one or more per change
  above, each also checking that its switch turns it off.
* `test/test_closed_loop.py` — the two dead-reckoned dead-end `xfail` marks
  removed (they now pass).
* `test/test_configuration.py` — compares string settings too.
* `test_cases/wall_filter/test_wall_filter.py` — legacy frame made explicit;
  9 new tests (frame, rocks near walls on stale poses, unseen walls).
* `test_cases/mission/test_mission.py` — "too much alignment wedges the
  rover" said to revisit once the planner improved. It did: with the new
  defaults the rover gets through. Split into: the old planner (flags off)
  still wedges; the current one does not.
* `sim/test_sim.py` — 7 new: independent hits, moving counts, ray clearing
  (opt-in), ray clearing off by default, grazing rays, decay, Stage1
  discarding walls before mapping.

### Final test results (laptop, Python 3.12)

| Suite | Result |
|---|---|
| `src/rover_obstacle_avoidance` | 299 passed (was 253 + 2 xfail) |
| `test_cases/` | 93 passed |
| `sim/` including the slow two-cycle mission | 62 passed |

---

## 3. Low-speed duty mapping — review, no change made

From `tools/duty_table.py` (production `DutyProfile` + the sim's ESC model,
which is itself an estimate — **unverified**):

| case | cmd v | cmd ω | L duty | R duty | modelled v | modelled ω | radius (cmd) |
|---|---|---|---|---|---|---|---|
| cruise | 0.120 | 0 | 7.992 | 7.992 | 0.163 | 0 | — |
| reverse | −0.025 | 0 | 7.100 | 7.100 | −0.125 | 0 | — |
| turn floor | 0 | 0.22 | 7.156 | 7.844 | 0 | 0.265 | — |
| pivot | 0 | 0.60 | 7.080 | 7.920 | 0 | 0.347 | — |
| arc r=0.35 | 0.100 | 0.29 | 7.903 | 8.017 | 0.150 | 0.062 | 2.42 (0.35) |
| arc r=1.5 | 0.100 | 0.07 | 7.947 | 7.973 | 0.150 | 0.014 | 10.4 (1.5) |

* **Deadband jump.** Any demand above 1% jumps straight to `min_forward_duty`
  (7.8) / `min_reverse_duty` (7.2). So the planner's "gentle" 0.025 m/s
  reverse is ~0.125 m/s at the wheel (5x) and 0.12 m/s cruise ~0.16.
* **Turn rates are compressed.** `turn_min_speed` 0.22 and `pivot_speed` 0.6
  differ 2.7x as commands but ~1.3x as modelled rates, because both sit near
  the bottom of the band. The IMU loop hides this for turns to a heading;
  open-loop pivots (no IMU) will not turn what the planner thinks.
* **Arcs are much wider than planned — the important one.** Mixing adds
  ±ω/2 of the *normalised* demand to each side, and with the deadband offset
  both sides end up near the same duty: the 0.35 m arc models as ~2.4 m.
  The planner's collision sweep assumes the tight arc, so on the floor the
  body can track straighter — *towards* what it was arcing away from — than
  the sweep predicted. The floor runs so far have been fine, which suggests
  the real ESC is less flat than the model, but this is the first thing to
  measure. Fix options once measured: lower `max_angular` (normalisation) so
  arc demands are larger, or add a per-side minimum differential. Not
  changed blind.

---

## 4. Hardware test checklist (in this order)

Capture for every stage: `ros2 bag record /scan /imu/yaw /cmd_vel_safe
/nav_status` and the navigator's console log with `log_evaluations:=true`.

**A. Wheels raised (motors on, rover on a stand)**
1. Start `imu_node` alone: the "calibrating gyro" line is now followed ~2.5 s
   later by the bias line. Bias should be near the old −0.117 deg/s; spread
   < 3 deg/s.
2. Launch the stack with `shadow_mode:=false enable_motor_output:=true`,
   wheels off the ground, a box ~0.4 m in front. Expect HALT, then a TURN
   (`/nav_status turn_left=`), and the turn ending without reversing
   direction. Wave a hand in and out at 2–3 m: it should not cause stops
   (temporal filter) but a hand at 0.6 m must stop it at once.
3. Measure per-scan time on the Pi: `python3 tools/bench_planner.py
   /tmp/scan_sens.json` (recorded scans). Want worst frame well under 100 ms.

**B. Shadow mode on the floor (default `shadow_mode`)**
4. Carry/push the rover through: open floor, box ahead, corner, doorway.
   In `/nav_status` look for: fewer `HALT` reasons "settling" (scan-based
   settle), no `PIVOT_LEFT`/`PIVOT_RIGHT` alternation within 4 s, and
   `holding the other turn direction` appearing in evaluations.
5. Confirm a person walking past at 2–4 m does not appear as a stop.

**C. Slow floor run** (`forward_speed` unchanged at 0.12; stand by to lift)
6. Single box, then a corner. Log: number of HALTs, total time to get past,
   whether any turn ends > 3° from its target (`turn_left=` at the HALT).
7. If turns overshoot: try `turn_profile:=true`. If the rover re-plans too
   eagerly after stopping: `settle_mode:=fixed`. If it backs up too far:
   `scaled_hold_check:=false` restores the old (dropped-reverse) behaviour.
8. Measure on tape: real speed at cruise, real reverse speed, real radius of
   `ARC_LEFT_0.35` (drive it 3 s with `tools/motor_tuner.py`-style commands)
   — to check section 3.

**Rollback**: every change has a switch (tables above). To restore the
planner exactly as it was: `settle_mode: fixed`, `turn_shorten_when_blocked:
false`, `hold_turn_direction: false`, `margin_escape: false`,
`scaled_hold_check: false`, `reject_short_straight: false`,
`detect_hunting: false`, `goal_turn_when_behind: false`,
`temporal_filter: false`, `despeckle_method: matrix`.

---

## 5. Uncertain, or unverifiable without the rover

* All benchmark numbers come from a 2-D simulator with a guessed motor lag
  (0.15 s) and a guessed ESC model. The memory of tuning that made the real
  rover worse applies: these are reasons to try, not proof.
* Real motor/ESC lag, and therefore whether `turn_profile` should be on.
* Whether scan-quality settling is too eager on the real LiDAR (its noise is
  not the simulator's).
* Real phantom-return rate in the arena; the temporal filter only helps if
  phantoms exist, and costs one scan (0.1 s) of latency on far objects.
* The arc-radius discrepancy (section 3) — modelled, not measured.
* Per-scan CPU time on the Pi 5.
* IMU calibration pacing — exercised with a fake clock only; no I2C here.
* Python 3.10 compatibility — sources parse under the 3.10 grammar; not run
  on a 3.10 interpreter or on Humble.
* `ObstacleMap` ray clearing assumes every return comes from something at
  LiDAR height. In simulation it did erase low rocks, which is why it is off.
  Do not turn it on without knowing the real beam geometry over sand.
* The wall line fit assumes walls are straight in the scan; a bowed glass
  panel or a wall with a post could leave a few returns as "obstacles".
* One remaining benchmark failure (seed 3, `clutter_0`): the rover is
  squeezed sideways between two boxes with the lane-ahead reading flickering
  0.3–0.8 m under beam dropout. The baseline fails it too.
* `test_cases/mission/test_mission.py`'s own `GoalSeekingPlanner` does not
  set `course_is_goal`; only `sim/autonomy.py`'s `GoalPlanner` does.

---

## 6. Driving to the marker — heading seek (2026-10-25)

Replaces the planner-driven seek, which could not get past the first row
of blocks on the floor (drives 6–10). The operator's algorithm, implemented
as stated:

* The camera gives the marker's **direction only** — never distance.
  `aruco_target` no longer computes range; `marker_node` publishes the line
  of sight on `/target/ray` (PoseStamped: position = camera, yaw =
  direction, stamp = frame capture time). `/target/pose` is gone.
* `target` = gyro heading when the frame was taken + bearing: one heading,
  kept for the whole run, refreshed by every steady sighting (frames taken
  while turning faster than 0.2 rad/s are skipped).
* The 360° search happens only until the first sighting.
* Once the LiDAR has found the marker's board on the line of sight (below),
  the board's position is kept too — dead-reckoned from the gyro heading
  and the commanded speed — and `target` is the heading to it from wherever
  the rover is. A heading alone goes stale after a big sideways move near
  the marker: in simulation a 0.85 m sidestep left it pointing past the
  marker, out of the camera's view, and the rover drove on for metres.
* Every leg is a gyro turn or a straight drive. Face the target; drive if
  the lane is clear; if blocked, a **sidestep**: turn a little to one side,
  drive until the LIVE scan says the lane along the target is past the
  obstacle, turn back. The sidestep is planned from the still scan (every
  10–90° either side, shortest leg + angle + how short the lane after it
  is) with the exact body: turn out, leg, turn back, lane.
* Arrival without camera distance: the LiDAR surface the camera's line of
  sight meets is the board if it is ≥ `seek_mount_min_width` (0.22 m)
  across. Drive 10's scan: board 0.31 m, paver blocks 0.10–0.17 m. The
  rover drives up to the board and stops 0.15 m short (bucket to board).
* Decisions use every scan taken while standing still (rotated together by
  the gyro), so a corner flickering on the lane edge cannot flip them.
* Reverses only when no turn and no forward move fits.
* Body: exact (51 × 46 cm, margin 0) for every turn and collision check.
  Only "drive straight or sidestep" widens the lane 2 cm a side
  (`seek_lane_clearance`), because a straight drive holds its line to about
  that; in drive 10 the straight lane cleared a block by 1.5 mm. Choosing
  where to drive or turn back counts the 2 cm along the whole body, so it
  never picks a spot that grazes; a drive under way counts it only ahead of
  the bucket, so a corner it is passing does not read as "0.00 m ahead".
* After each sighting with the board found, the camera's parallax (it is
  0.30 m ahead of the turning centre) is removed using where the line of
  sight meets the board.

Files: `marker_seek.py` (rewritten), `aruco_target.py`, `marker_node.py`,
`lidar_navigator_node.py` (seek wiring, `/target/ray`, status shows
`target=` and `marker=`), `scan_geometry.py` (`lane_obstruction`,
`pivot_clearance` moved here from the planner), `rover_params.yaml`,
`tools/marker_calibrate.py`. Tests: `test/test_marker_seek.py` (rewritten),
`test/course_sim.py` and `test/data/drive10_start.json` — the real course
from drive 10's first scan, as solids, driven closed loop with motor lag,
gyro bias and noise, camera latency and 1 cm LiDAR noise.

Simulated on the drive-10 course: right 15° past row 1, drive, left 50°
past row 2, turn back, approach the board, stop 0.14 m from it — about
35 s, no contact, no reversing. Over 36 variations (start moved up to
±12 cm and ±12°, motor lag 0.10–0.25 s, drift ±2°/m, three noise seeds) all
36 reached the board in 30–47 s (median 36), with no contact, no reversing
and no stop for something brushing the body. From the rover's position on
2026-10-25 15:20 (a stationary shadow check on the Pi, rebuilt as a course
the same way): 20° right, 55–60° left, arrive in 33–37 s.

**Floor checklist (seek)** — record `/target/ray` instead of `/target/pose`:
1. Rover still at the start: `/nav_status` shows `seek=SETTLE`, then a
   `target=` within a degree or two of `yaw + bearing` on `/target/status`.
2. First moves: a turn of a few degrees to face the marker, then the
   sidestep (`TURN … sidestep NNdeg right`), then `SIDESTEP FORWARD`, then
   `past it after …: back to the marker heading`.
3. Watch for: a turn ending more than ~3° from its goal (`turn_left=`), a
   sidestep leg that "ran long", and any `BACKUP`.
4. At the board: `ARRIVED … marker board 0.1x m from the bucket`. If it
   instead sidesteps round the board, the board reads narrower than
   0.22 m — lower `seek_mount_min_width` (blocks are ≤ 0.17 m).

### Drive 11 (2026-10-25, first floor run of the heading seek)

Row 1 and row 2 went as designed: face the marker, 20° right past row 1,
drive, 60° left past row 2, back to the marker heading — the remembered
heading held to within a degree through every turn. Two faults:

1. **Turns crawled.** Measured turn rate for a commanded one, on the spot:
   0.20–0.25 rad/s → 2–4°/s, ~0.33 → 6–13°/s, 0.6 → 30°/s (about
   (command − 0.27) × 1.6). The planner's 0.22 rad/s floor and proportional
   taper left the last ~12° of every turn crawling — 13 s of the run at
   1.8°/s, one 23° turn took 6 s. The seeker now never commands less than
   `seek_turn_min_rate` 0.38 rad/s, calls the stop `seek_turn_lead_time`
   0.18 s early, and raises its floor while the gyro says a turn is not
   moving. The simulator's plant now has this measured response.
2. **Wrong way round after row 2.** Facing the marker in row 2's 53 cm gap,
   with the right-hand block's corner 3 cm inside the path, every move left
   was "blocked" by the full 2 cm lane allowance against the gap's left
   block 17 cm away; the only plan left was 70° right for 1.1 m round the
   far side of two blocks, which ran long. The allowance now grows with
   distance — none at the bucket, 2 cm a metre ahead — and the same scans
   give 15° left for 0.40 m through the gap
   (`test_drive11_row2_it_goes_a_little_left_through_the_gap`).
3. **Tight is allowed, room is preferred.** With the allowance gone at the
   bucket, the planner happily took passes of 7–14 mm in simulation. Each
   sidestep now costs up to `seek_sidestep_snug_cost` (0.3 m of leg) more
   the nearer than `seek_sidestep_comfort` (3 cm) its leg or the first
   0.8 m after turning back passes anything, so a roomier way wins when
   there is one; row 2's gap still gets the 15° left move. The simulator's
   LiDAR noise is now 5 mm, as measured off flat faces in drive 11's scans
   (3–10 mm), not 1 cm.

### Drive 12 (2026-10-25)

Turns were quick now (a 4° correction in 0.2 s, 50° in under 2 s) and row 1
went cleanly. After the left sidestep past row 2 it turned back on the
remembered heading — the marker out of view during the sidestep — and the
camera then put the marker 8.7° further right: 19 cm of sideways travel
changes the angle to a marker 1.5 m away. Turning to face that left the
corner of row 2's right-hand block 2 cm in front of the bucket and 6 cm
inside the body's width: wedged, so it backed off, then worked round the far
left and reached the board side-on, out of the camera's view, and timed out.

Cause: the board's position was unknown until then. From the start the
camera's line of sight meets a 14 cm row-2 block first (the LiDAR is lower
than the camera, which sees over it), and the board finder gave up at the
first surface it met. It now passes over narrower surfaces to the first one
board-wide on the line of sight; from drive 11 and 12's starts it finds the
board at 2.42–2.44 m in 22/24 and 28/39 scans, so the position is known from
the first second and the heading stays right through every sidestep. On a
course rebuilt from drive 12's first scan: 27–31 s, no back-offs, one left
sidestep past row 2.

### Drive 13 (2026-10-25) — stop facing the marker

The operator's verdict: navigation right, but when it stopped the front did
not face the marker. It ended in front of the board facing 90° away: after a
long detour left round row 2 the remembered board position (dead-reckoned,
no encoders) had drifted, the marker was not seen for the last 50 s, and it
drove on the wrong remembered heading until time ran out. Three changes:

1. **Faces the marker on arrival.** Arriving while driving can leave it up
   to 5° off; it now turns to face the marker (within the 3° turn
   tolerance) before holding still, up to `seek_face_turns` tries.
2. **Looks round when the memory has failed** (new state `LOOK`). Facing,
   or driving at, the remembered marker heading with the marker unseen for
   `seek_relook_after` (10 s) and still unseen after `seek_relook_wait`
   (1 s) of looking — and no board along that heading in the LiDAR within
   1 m (close up the camera loses the marker but the memory is fine) — it
   turns on the spot in 45° steps until the camera finds it, then carries
   on. At most one lap, then not again for 20 s. It never happens while the
   marker is in view.
3. **Camera mounted 3.9° left.** At the start of drives 11, 12 and 13 the
   camera put the marker 3.7–4.0° right of the middle of its board as the
   LiDAR saw it; `camera_yaw_deg: 3.9` corrects it, so "facing the marker"
   by the camera is facing it.

Simulated with the rover 30% slower and 30% faster than it is commanded (the
dead reckoning wrong both ways), on the drive 10 and drive 12 courses: all
12 runs reach the board and stop with the front within 3.5° of the marker.

Also measured, not changed: straight drives show the LiDAR mounted about 1°
off the rover's axis (fixed blocks slide back at +0.8–1.2°).

## 7. Gazebo simulation running the real code (2026-11-05)

The Unreal renderer is gone (commit `a0771cb`; its build output went to
the Recycle Bin and the UE 5.8 install is the operator's to uninstall).
In its place, `sim/gazebo/`: Gazebo Harmonic in WSL Ubuntu 24.04 running
this package **unchanged** against emulated hardware, the way the drone
swarm's simulation runs PX4's real firmware. `sim/gazebo/README.md` has the
diagram, install and run.

* `rover_motor_driver` drives software PWM through lgpio exactly as
  `rover_params.yaml` configures it; in the simulation `lgpio` is
  `sim/gazebo/zane_gazebo/hw/lgpio.py`, whose pins are files that the
  emulated ESC samples once per 20 ms pulse. Duty → volts is fitted to the
  floor's speed table; each wheel is a JointController whose force law is
  the OG555's torque–speed line (kt·ke/R), with gearbox friction, rotor
  inertia and the ESC's current limit.
* `imu_node` and the `MPU6050` class talk I2C through `smbus2`; in the
  simulation that is an emulated bus with a register-level MPU6050 behind
  it (reset NAK window, sleep, accelerometer standby, DLPF, ±500 °/s,
  16 bit, 1.8 °/s zero-rate offset, noise) fed by Gazebo's IMU.
* `/scan` comes from `rplidar_sim`, which samples Gazebo's lidar as the A1
  spins (13.6 rev/s, 8 kHz, 5 mm noise, 8 % dropout, all measured on this
  unit) and bins it with sllidar_node's own angle compensation. This is the
  one piece that is a model rather than the real driver.
* `marker_node` reads the simulated webcam from a topic.

Changes to this package, all inert on the rover:

| File | Change |
|---|---|
| `launch/rover_navigation.launch.py` | `use_sim_time` (default false), `params_file` (default the package's `rover_params.yaml`), `start_lidar` (default true) |
| `marker_node.py` | `video_device: ros:<topic>` reads frames from a sensor_msgs/Image topic; `/dev/video0` is untouched |
| `aruco_target.py` | on OpenCV before 4.7 (no `ArucoDetector`), the same detector through `cv2.aruco.detectMarkers` |

The world is drive 12's first scan rebuilt in 3-D (blocks 0.20 m, the
board 0.31 m with the marker where the camera, corrected for its 3.9°
mounting yaw, saw it).

**Calibrated to the floor** (`sim/gazebo/tools/calibrate.py`, through the
real `DutyProfile`): the seven straight duty→speed points of 2026-10-24
match exactly, and drive 11's turn table within 0.003–0.034 rad/s
(commanded 0.30/0.38/0.45/0.60/0.80 → floor 0.048/0.176/0.288/0.528/0.848,
sim 0.054/0.190/0.308/0.562/0.851 rad/s). A rigid tyre turned 2.2–2.6× too
fast; the fit needed tyre slip (WheelSlip, 0.64 × F/N) with sideways μ
0.46 — skid-steer tyres slip hard in a pivot and hardly at all rolling.

**Calibrated run** (headless, ground truth from Gazebo): 20° right past
row 1, 60° left round row 2, 25° right past row 3 — the shape of drives
12 and 13 — ARRIVED at 46.4 s, bucket 0.142 m from the board, the front
3.9° off the marker (3 cm off the centre line), no contact (closest
4.4 cm). Simulation runs at about 0.7× real time with the camera and LiDAR
rendering.

Not verified: the block and board heights, the camera's height and tilt,
and the body mass are estimates (the scan only sees the scan plane; nobody
has weighed the rover). The sand is not in this world — the MuJoCo arena
remains the place for that.

## 8. The 2026 arena, the v2 rear excavator, the digital-twin layout (2026-11-05)

**Arena.** `sim/gazebo/zane_gazebo/zane_gazebo/arena.py` builds the 2026 Caterpillar
Autonomy Challenge arena from the rulebook (9 × 5 m of sand; start zone 2 × 2 m with a
random pose and heading; obstacle zone x 0–5 with ≥3 rocks of 30–40 cm and ≥3 craters
≤50 cm, drawn at random ≥0.75 m apart; excavation zone x 5–9; construction zone 2.6 × 2.0 m
with the 1.5 × 0.9 m berm target; the central column; markers only where the rules allow).
`sim.launch.py world:=arena [seed:=N] [glass_walls:=true] [target:=schematic]`. Craters are
real depressions in a terrain mesh. `test_arena.py` checks 40 seeds against the rules (it
caught two generator bugs: a crowded field leaving only two craters, and spacing checked
before rounding). The run monitor judges travel automation as the rulebook does — first run,
seed 7: excavation zone at 52.8 s, 0 rocks, 0 craters, 300/300.

The MuJoCo arena (`sim/arena.py`) still follows the earlier edition's drawing (construction
zone beside the start); it was not changed.

**v2 rear excavator (CAD).** The master Fusion design `Rover Test'27` already has a
lead-screw lift and a servo bucket at the front; in a branch (a copy — the master was read,
never changed or saved) they move to the back and are made to dig: lift travel −25…+30 mm
(was 0…+30) on longer rods and screw, a printed rod tie plate, the superseded fixed brackets
removed, the electronics moved to the front. Fusion's interference analysis finds no clash
in the dig, carry or dump poses; the lip now reaches 15 mm below the tyres (it was 8.6 mm
above them) and carries 52 mm clear. Archive, STEP, STLs and the scripts that built it:
`cad/`. Not yet: the bucket's revolute joint (add in the Fusion UI), any mass (the CAD's
materials are placeholders), and the planner's footprint, which has no rear overhang
(`Footprint` only knows `front_extra`).

**Layout and documentation.** A new top-level `README.md` maps the repository and the
rules; the previous one is `docs/rover_software.md` unchanged but for a note.
`docs/DIGITAL_TWIN.md` is the twin's architecture, status, phases and the measurements
still needed.

**Electronics and sensors in the v2 CAD.** Every electronic part is now a real-size model
in `Zane v2 - rear excavator`, under `Electronics & sensors`. The parts are the RPLIDAR A1M8 on
a new printed adapter plate, the Pi 5 with its Active Cooler on standoffs, the webcam on a new
printed bracket, the GY-521, the LiDAR's USB board, the 6S battery and both ESCs under the
deck, and the 5 A buck beside the Pi. The lift driver and the servo BEC are added as proposals.
Each part's material density gives it its datasheet or estimated mass: 1.11 kg in all. No part
clashes with the rover in any mechanism pose, and nothing comes within 5 mm of the LiDAR's scan
plane: the v2 webcam sits below it. Scripts: `cad/fusion/09_*.py` and `10_*.py`; the archive,
STEP, `parts.json` and the two new printed STLs were exported again.

**Arena marker bug (found by running seed 57039).** Every marker model in the arena used a
texture called `marker.png`. Gazebo caches textures by name, so the start-wall marker (id 1)
was drawn with id 0's pattern. The seek drove to the wall and "arrived" after 0.24 m. Marker
textures, meshes and materials are now named after their model, and a test decodes every
texture to its own id. After the fix the same arena scores 280/300: one rock brushed at 55.6 s,
and the rover stopped 0.14 m from the board. `sim/gazebo/tools/camcap.py` takes screenshots
from cameras spawned into the world, for when the Gazebo window can't open.

**The excavator is out of the CAD and the simulation (2026-11-05).** A team-mate is
designing a new excavation and dump mechanism; until it arrives the twin is the base rover.
CAD: `cad/fusion/11_remove_excavator.py` takes the lead-screw lift, the carriage, the servo,
the bucket, their joint and rigid group, the rear lift holes and the two proposed excavator
electronics out of the v2 design; `12_fill_old_lift_holes.py` fills the master's ten front
lift holes, so the deck is a plain 3.03 mm plate. No clashes; the exports are now
`cad/zane_v2_base/` (the excavator's files and scripts are in git history). The change is
saved in Fusion as version 3 and the document renamed `Zane v2 - base rover` (at the
owner's OK). Simulation: the rover model
loses the bucket, its collision box, the servo and the bucket brackets (trimmed from the
frame mesh for Gazebo only; `sim/assets/rover_v2`, which MuJoCo uses, is untouched); mass
3.71 → 3.38 kg. The outline stays 51 cm (the front tyres reach the front), so the planner's
footprint still fits; the webcam keeps its place. `run_monitor` reports `front_to_board_m`.

Also: `wait_ready` could abort during Python's shutdown after succeeding (exit -6), and the
rover's code then never started -- it now leaves with `os._exit`. `sim.launch.py set:=`
tries parameters for one run; `tools/arena_batch.sh` runs the arena over many seeds and
tabulates the judge's verdict (the autonomy scoreboard).

**Seek: no marker → gyro 0 (2026-11-05, the operator's rule).** "We can't be sure the bot
sees the ArUco at the start; if it doesn't, it should move so the gyro is at 0." The search
still turns round once, looking. If that full turn finds nothing, or there is no room to
turn, the target becomes gyro `fallback_heading` (0, the heading the rover started on) and is
driven like the marker heading — the same turn-and-drive legs round obstacles — with the
camera looking all the while; the first sighting takes over. It never "arrives" on gyro 0.
Found by the arena scoreboard: on seed 57039 the old search turned 237° the long way, drifted
parallel to the start-zone wall 5 cm off its side, where no pivot fits, and stopped there
for good ("a corner would hit turning either way"); with a heading to go for, the sidestep
planner turns as little as fits and drives out (test). Also new, the last forward move
before backing off: wedged with no turn, sidestep or open heading, turn as far as fits and
drive a short leg out (`wiggle`). Switches: `seek_search_then_heading`, `seek_wiggle`
(false = the old behaviour). Tests: four new, two old ones now name the switch they need;
the package's 385 pass. **Not run on the rover yet.**

**The arena, closer to the real thing.** Rocks are irregular boulders (noise-shaped meshes,
the drawn size exactly, 3 cm buried, a granite texture) and collide as those meshes, not
ellipsoids; the judge counts a rock contact against each rock's true outline between the
sand and the deck's height, not a box around it (the box made seed 57039's "rock brushed" a
possible false penalty). Craters are as deep as dry sand can hold (walls ≤ the ~33° angle of
repose: 4–10 cm, cosine bowls, a 1.5 cm rim) — the first ones were up to 25 cm deep with
63° walls and a 35° rim the rover stalled against on two seeds. The sand can be tilled (±1 cm
swells, `ZANE_ARENA_RELIEF=1`) but is flat by default: with the relief the simulated rover
could not pivot at all (seed 7: 4 cm in 240 s, flat: arrived in 63 s) — Gazebo's tyre
cylinders on uneven mesh facets, not what a real rover does. Its friction stays at the floor calibration's 0.9 (0.75, a guess for sand, stopped
the rover pivoting at all — sand needs its own fit from sand runs); the sun casts shadows,
there is a sky, plywood walls, a concrete column. Layouts per seed are unchanged.

`wait_ready`'s clean exit had to be inside `main()`: the installed console script calls
`main()` and exits normally, so the first fix never ran.

**Scoreboard, 2026-11-05** (`arena_batch.sh`, GPU, seeds 57039 7 101 2026 4242, base rover):

| | excavation zone | points (of 1500) | rock contacts | crater crossings |
|---|---|---|---|---|
| morning: old search, old arena | 1/5 | 300 | 0 | 0 |
| new search, real rocks/craters, margin 0 | 2/5 | 520 | 4 | 1 |
| same, **margin 0.03** (`set:=lidar_navigator.margin=0.03`) | 2/5 | 600 | **0** | 1 |

Seed 57039 went 0 → 300 (the gyro-0 fallback). A 3 cm margin took every rock contact away
(seed 7: 4 → 0) and made runs faster; it is **not** in `rover_params.yaml` — the operator
chose zero margin, so that is theirs to change. The three failures all stall at craters the
LiDAR cannot see (seeds 101, 2026; 4242 twice, once a Gazebo crash). In Gazebo the rover also
cannot pivot with its tyres on sloped mesh (the reason the tilled relief is off); Bullet
contacts (`ZANE_ARENA_COLLIDER=bullet`) were worse (crash, rover could hardly move), so the
default stays. Craters are the next autonomy problem.

**Planner margin 0 → 0.03 m (operator, 2026-11-05)**, in `rover_params.yaml`, after the
scoreboard above (0 cm: 4 rock contacts over 5 arenas; 3 cm: none, and faster). On the
rover this keeps 3 cm between the body and anything the LiDAR sees. **Trade-off:** drive 11's
row-2 gap on the floor course (53 cm, 3.5 cm a side) no longer fits — the planner now goes
round instead (that test now pins margin 0); the arena's gaps (≥75 cm) are unaffected. Also
in `PlannerConfig` (the config test requires yaml = defaults). 385 tests pass; three tests
marked expected-to-fail now pass. Rollback: `margin: 0.0` in both.

**Camera hazards, stage 1 (2026-11-05; plan: `docs/CAMERA_HAZARDS.md`).** The operator wants
the camera to find rocks and craters too. Pure modules: `camera_ground.py` (a pixel's ray cut
with the ground plane from the camera's height and tilt; a crater box → a ring on the sand),
`hazard_memory.py` (hazards kept in the gyro frame, handed back near the rover). The seek
plans around them like LiDAR returns but never takes them for the board, and the stall test
uses the LiDAR only (`seek_camera_hazards`, **off by default**). The navigator listens on
`/camera/hazards` (PoseArray, body frame). In the sim, `hazard_oracle` publishes what a
perfect detector would see through the webcam (`sim.launch.py hazards:=oracle`). Scoreboard,
same 5 arenas, margin 3 cm: LiDAR only 2/5, 600 points; **with camera hazards 4/5, 1200
points, 0 rock contacts, 0 crater crossings**. The fifth (seed 101) froze mid-drive on flat
sand: a Gazebo contact glitch, under investigation. Stage 2–3 (a YOLO detector trained on
sim images, sized for the Pi 5) next. 396 rover tests pass.

**Sim tyres are spheres** (the tyre's radius) — a cylinder on sloped mesh terrain could not
pivot. Refitted to drive 11's turn table: `mu_lateral` 0.50, `slip_longitudinal` 1.2 (squared
error 0.0022, the cylinder's 0.0018); straight runs still exact. `ZANE_TYRE=cylinder` for
the old shape.

**Found: at crawl duties the drive is weak.** At the seek's driving duties each OG555 gives
~0.07 N·m in the model (4 wheels ≈ 4 N against 33 N of rover: a ~7° slope). Turns raise their
effort when stuck; straight drives do not. Worth checking on real sand.

**Camera hazard detector — rocks, craters, obstacles (2026-11-06, overnight; operator: "use
camera not only for crater detection, but also for obstacle detection … tested in the bot by
morning").** `docs/CAMERA_HAZARDS.md`, `docs/MORNING_TEST.md`.
* `hazard_detector.py`: YOLO11n (320 px, ONNX, ~10 MB) through ONNX Runtime (OpenCV 4.6 cannot
  read it), boxes → ground points with the camera's height and tilt; the marker's board left
  out. Runs inside `marker_node` on the frames it already grabs, 3 Hz, its own thread; boxes
  on the debug stream; `/camera/hazards` grouped per detection with the class.
* The navigator plans round them (`seek_camera_hazards`, launch `camera_hazards:=true`
  default) except rocks/obstacles the LiDAR already sees (`seek_hazard_lidar_gate` 0.15 m).
* Trained on 2 100 Gazebo images (`gen_dataset.py`, auto-labelled, random light) on the
  Windows GPU (`train_hazards.py`): mAP50 0.94 on held-out arenas.
* `tools/camera_ground_calibrate.py`: the camera's tilt from a flat marker and a taped height.
* Simulation, the same code and config: **5/5 arenas, 1500/1500, 0 rock contacts, 0 crater
  crossings** (LiDAR only: 4/5, 1140, 3 crossings). Floor course arrives (75 s vs 69 s).
* Sim: ground collision is a plane (the mesh froze the rover), shadows off in batches (driver
  resets), random light for the dataset, `hazards:=camera|oracle|none`.
**Not run on the rover.** Needs onnxruntime on the Pi and the camera measured first.

## 9. Straight to the camera run: camera on, LiDAR odometry (2026-11-19)

Operator: "jump lidar to image processing used run" -- the next rover session drives with the
camera, so the software was checked against every 2026-11-06 drive first
(`docs/CAMERA_HAZARDS.md`, "Replay of the real drives"; plan: `docs/MORNING_TEST.md`).

| Change | Default | Back to the old behaviour |
|---|---|---|
| The navigator plans round what the camera finds | `camera_hazards:=true` (both launch files, `tools/drive_record.sh`) | `camera_hazards:=false` (watch-only) |
| Seek position from LiDAR scan matching (`scan_odometry.py`), gyro heading | `seek_lidar_odometry: true` | `seek_lidar_odometry: false` (commanded speed x time) |
| With it, sidestep legs measured instead of counted from the command | `seek_measured_legs: true` | `seek_measured_legs: false` |
| The detector sees 416 x 256 (the frame's shape) instead of a grey-barred 416 square: same accuracy, ~2/3 of the work | `hazard_rect: true` | `hazard_rect: false` |
| A camera hazard is planned round only once seen in 2 frames | `seek_hazard_confirm: 2` (SeekConfig) | `seek_hazard_confirm: 1` |

* Why the odometry: commanded-speed dead reckoning was 0.15-3.8 m off on the five bags (the rover
  made 0.069 m/s for 0.12), which moves every camera hazard once it leaves the frame and cuts
  sidestep legs short; the matcher agrees with the scan-to-map path to 0-6 cm (median). Closed
  loop at the real speed: the crater course is passed only with it.
* New tools: `tools/replay_camera.py` (a frame dump through the rover's camera code, scored
  against its LiDAR), `fit_camera_pose.py auto` (camera pose from detector boxes + LiDAR, no
  reading by eye; `--height` from a tape), `tools/camera_run_check.sh` (whole stack, motors off:
  detection time, rates, pose and switches in use), `sim/gazebo/tools/odometry_check.py`.
  `capture_pairs.py` now adds to a folder instead of overwriting. `sim.launch.py set:=` takes
  list values (`marker_node.hazard_classes=[rock,crater,obstacle]`).
* Simulation with both on: see `docs/CAMERA_HAZARDS.md` (arena scoreboard, lab twins).
**Not run on the rover.** Low rocks have no truth in the lab; the Pi's time at 416 px is unmeasured.
