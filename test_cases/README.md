# Test cases — candidate algorithms for the Caterpillar Autonomy Challenge

Built and simulated ahead of hardware time, so a bench session is spent
measuring rather than writing. Nothing here is wired into `src/` yet — it is
deliberately separate, so the production stack stays exactly as it is until
something has been proved on the rover.

```bash
python3 -m pytest test_cases/ -q          # everything, ~4 minutes
```

## What's here, and what it's worth

| Folder | Answers | Points at stake |
|---|---|---|
| `crater_detection/` | Can one tilted LiDAR see 40–50 cm craters? | −30 per crater crossed; a stuck rover ends the run |
| `speed_tuning/` | How fast can it cross without hitting things? | time is the denominator of *both* berm scores |
| `wall_filter/` | Can we prove we don't navigate by the walls? | disqualification rule |
| `localization/` | Where is the rover, with markers only behind it? | Travel Automation, 250 |
| `mission/` | Does a goal bearing actually get it there? | Travel Automation, 250 |

---

## 1. Crater detection — `crater_detection/`

A planar LiDAR cannot see a hole. Tilt it nose-down and it can: the scanner
sweeps a *plane*, and a plane cut by the ground is a **straight line**, so a
tilted LiDAR draws a line across the sand at a fixed distance ahead. Every
beam then has a range it *should* return over flat ground — shorter means
something standing up, longer or missing means the ground has fallen away.

```
expected range  r(phi) = h / (sin(tilt) * cos(phi))
ground line at  x = h * cot(tilt)        (constant for every beam)
```

**Two results that contradict intuition**, both measured in `study_tilt.py`:

1. **A shallow tilt misses shallow craters.** A crater is a dish, not a step,
   and a beam descending more gently than the far wall rises just grazes the
   rim. At 7° the 5 cm and 8 cm craters were missed *completely*. 10° caught
   everything. Roughly, you need `tan(tilt) > depth / radius`.
2. **Mounting higher makes it worse.** Sensitivity is `dr/r = d/h`, so raising
   the LiDAR shrinks the signal being measured. At 0.45 m nothing was detected
   at any tilt. Height buys lookahead and spends sensitivity.

Two configurations work, both with **zero false alarms** over 2 cm of
simulated sand roughness:

| | height | tilt | `far_tolerance` | lookahead | 5 cm crater |
|---|---|---|---|---|---|
| **A** | 0.15 m (as now) | 10° | 0.15 | 0.85 m | 14 returns |
| **B** | 0.35 m | 15° | 0.08 | 1.31 m | 7 returns |

**A needs no mechanical change beyond a wedge.** B gives half a metre more
warning — which is what buys driving speed — at the cost of a raised mount
and a tolerance nearer the noise floor.

`GroundMemory` carries detected craters forward as the rover drives, because
the scan line is one line: a hole seen at 0.85 m has left the scan entirely
by the time the rover could fall into it.

**Monday:** `capture_on_pi.py --calibrate` fits the *actual* tilt from the
returns themselves (more trustworthy than a protractor), measures real
flat-ground scatter, and tells you what to set `far_tolerance` to. Then
`--watch` prints live counts so you can wave a bucket at it.

> The one thing simulation cannot settle is what tilled sand looks like to
> this scanner. That number decides between seeing every hole and chasing
> every hump, and it should come from a capture, not from the table above.

## 2. Speed tuning — `speed_tuning/`

Both construction scores are `volume ÷ (minutes × mass)` and
`volume ÷ (minutes × Wh)`. **Time is in the denominator of everything.**
Meanwhile touching a rock costs 30 points, one-off. The planner was tuned to
never touch anything at any cost in time — the wrong trade for a 10-minute
scored run.

Crossing 7.5 m of obstacle zone, three random fields each:

| forward | stop | settle | crossed | mean time | collisions | closest |
|---|---|---|---|---|---|---|
| **0.12** (as shipped) | 0.45 | 0.35 | 2/3 | **63.7 s** | 0 | 0.31 m |
| 0.20 | 0.50 | 0.30 | 3/3 | 42.7 s | 0 | 0.33 m |
| **0.30** | 0.60 | 0.20 | **3/3** | **30.9 s** | **0** | 0.31 m |
| 0.40 | 0.80 | 0.15 | 3/3 | 23.6 s | 0 | 0.35 m |
| 0.50 | 0.95 | 0.10 | 2/3 | 17.1 s | 0 | 0.39 m |

**0.30 m/s halves the crossing time with zero collisions**, and the closest
approach doesn't get worse — the larger stopping distance compensates.

Caveat worth taking seriously: this is simulation on hard ground. The
organisers' own guide says *"many teams exhibited trouble with mobility"* on
the sand. Going faster is a drivetrain question too.

## 3. Wall filter — `wall_filter/`

> *"The walls shall not be used for the purposes of mapping autonomous
> navigation and collision avoidance."*
> *"Failure to divulge the method of autonomy sensing shall result in
> disqualification."*

The planner today treats every return as an obstacle, and in a 9×5 m arena
the walls are most of every scan. `test_without_the_filter_the_planner_is_steering_by_walls`
demonstrates it: in an empty arena, **every one of 300+ returns is wall**.

Once the rover knows where it is, it knows where the walls are *without
sensing them*, so those returns can be identified and discarded before the
planner sees them. The judge's question then has a clean answer.

The dangerous failure is the opposite one — discarding a boulder that sits
against a wall — so the filter keeps anything further inside the arena than
the tolerance, whatever else is true. The tolerance widens as the pose goes
stale, and `confident()` returns false when the pose is too old to filter
safely at all.

## 4. Localization — `localization/`

The rules force the architecture. Markers may **only** go in the starting
zone (plus one on its wall), so every fiducial is *behind* the rover once it
sets off. GPS and compasses are banned. IMUs are allowed — and the MPU6050
contains no magnetometer at all, which is the shortest possible answer to
that judge's question.

- `pose_from_markers` solves position **and heading** from two or more
  markers, via planar Procrustes. Heading is the one that matters: 10° of yaw
  error is 1.6 m of cross-track by the far wall.
- `PoseTracker` dead-reckons on gyro + odometry and blends in marker fixes,
  rejecting any that disagrees with dead reckoning by more than a metre —
  the guard against a misread tag id.

**Two findings worth acting on during the 10-minute setup window:**

- **Spread the markers across the full width.** A wide baseline beats a
  narrow one for heading, for the same reason a wide baseline beats a narrow
  one for stereo. Don't put all five on one convenient post.
- **Point a camera backwards.** `test_a_backward_camera_keeps_markers_in_view_much_longer`
  shows a forward camera sees **zero** starting-zone markers once the rover
  has left the starting zone, while a backward one keeps the whole
  constellation in frame across the arena. Cheapest accuracy win available.

## 5. Mission sequencer — `mission/`

The planner has no goal by design. This is the layer above: which zone the
rover is heading for, and what it does on arrival.

**The integration is one line.** The local planner already steers toward a
preferred bearing (`desired_bearing`); feed it the bearing to the goal
instead of the bearing back onto its start line, and the footprint sweep, gap
reasoning, IMU turns and bounded retreat all work unchanged, now in service
of getting somewhere.

**But one setting has to change, and it is not obvious:** `weight_alignment`
must come **down from 1.4 to ~0.6**. 1.4 was tuned for a course preference,
which decays as the rover comes back on line. A goal bearing doesn't decay —
it points just as hard from 1 m as from 6 m — so at 1.4 it overrides the
obstacle reasoning. Started at y=1.2 with a boulder at (4.2, 1.8), the rover
drove straight at the goal, wedged at x=3.07 and stayed there for the rest of
the run. Measured usable band across nine starting positions and headings:
**0.5–0.7 reach the zone from every start; 0.8 fails one; 0.4 fails one.**

Both failure and fix have tests, so neither can be mistaken for arbitrary.

---

## Honest limitations

- **The zone boundaries in `mission.py` are assumed.** The arena diagram in
  the rules is a vector drawing that could not be extracted, so they're the
  standard Lunabotics layout scaled to 9×5 m. **Check them against the
  diagram before driving** — everything else here is geometry over those
  numbers.
- **A naive goal bearing is tuning-sensitive.** 0.5–0.7 is a usable band, not
  a comfortable one. A proper waypoint planner over the detected obstacle map
  would be robust where this is merely adequate — and the rules do ask for
  *"navigational planning based on location and obstacles/traversable area"*.
- **Sand is absent from all of this.** Wheel slip, traction and sinkage are
  the organisers' stated common failure and nothing here models them.
- **No excavation or dumping exists**, in software or hardware. That gates
  Full Autonomy entirely and is most of the available points.

## Monday, in order

1. `capture_on_pi.py --calibrate --height 0.15 --tilt 10` on flat ground
2. `--watch`, then wave a bucket at the reported lookahead distance
3. Set `far_tolerance` from what step 1 reported
4. Raise `forward_speed` toward 0.30 and re-run the arena suite in `src/`
5. Print ArUco markers and check `pose_from_markers` against a tape measure
