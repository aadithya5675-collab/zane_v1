"""Camera-only driving for Zane as a gymnasium env, on the fast 2-D course sim.

One loop drives either the RL policy (``ZaneEnv``) or the hand-written seek
(``run_seeker``), so both see the same layouts, sensors and plant:

* World: random paver blocks (0.13 x 0.20 m, any yaw) and a few craters
  (octagons the body must not cover) between 0.9 and 3.6 m ahead; the goal
  (the ArUco board's spot, no solid) ~4 m out.
* Camera hazards: a perfect detector of obstacle outline points inside the
  camera's cone (66 deg HFOV, rover_params.yaml) 0.7-1.5 m from the lens
  (hazard_max_range), one frame late, 3 cm of noise, no occlusion. They go
  into the real ``HazardMemory`` (confirm=2) placed by dead reckoning from the
  *commanded* speed -- the rover makes 0.575x of it -- so memory drifts as on
  the floor. No LiDAR at all.
* Goal: direction only. When the board is in view its bearing sets a gyro
  heading; out of view the heading is held and compared with the gyro.
* Plant: course_sim's -- 0.15 s lag, the measured turn deadband, 0.575 speed,
  1 deg/m drift, gyro noise and bias.

Observation (all camera/gyro derived): 36 range bins (10 deg each, 2 m cap)
from the body centre to the remembered hazard points, sin/cos of the goal
bearing, a goal-in-view flag, the last command. Action: linear 0-0.12 m/s,
angular +-0.9 rad/s (PlannerConfig forward_speed / max_arc_angular).
"""
import math
import os
import sys

import gymnasium as gym
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                    'src', 'rover_obstacle_avoidance')
sys.path[:0] = [ROOT, os.path.join(ROOT, 'test')]

from rover_obstacle_avoidance.hazard_memory import HazardMemory  # noqa: E402
from rover_obstacle_avoidance.local_planner import PlannerConfig  # noqa: E402
from rover_obstacle_avoidance.marker_seek import Sighting  # noqa: E402
from rover_obstacle_avoidance.rover_geometry import normalise_angle  # noqa: E402
from course_sim import turn_response  # noqa: E402

# The 2026-12-04 rover as rover_params.yaml has it (the defaults were the old
# 42 x 46 cm body with a 3 cm skin): 63.8 x 52.5 cm tyre to tyre, the bucket
# at the BACK 22.2 cm past the rear tyres (86 cm overall), 12 cm margin.
_CFG = PlannerConfig(length=0.638, width=0.525, margin=0.12, front_extra=0.0,
                     rear_extra=0.222)
FRONT = _CFG.length / 2.0 + _CFG.front_extra    # as sim_world.body_collides
REAR = _CFG.length / 2.0 + _CFG.rear_extra
HALF_W = _CFG.width / 2.0
CAMERA_X = FRONT - 0.05                          # lens 5 cm behind the front edge
# The webcam as calibrated on 2026-12-08 (fx 712 on 1280 px: 84 deg; the
# frame's bottom edge 0.31 m from the lens; distances good to ~1.5 m)
HALF_FOV = math.atan(640 / 712.0)
CAM_NEAR, CAM_FAR = 0.31, 1.5
MARKER_RANGE = 5.0
DT = 0.1
MAX_STEPS = 2400                                 # 240 s
V_MAX, W_MAX = _CFG.forward_speed, _CFG.max_arc_angular
SPEED_SCALE, LAG = 0.575, 0.15
DRIFT, GYRO_NOISE, GYRO_BIAS = math.radians(1.0), math.radians(0.2), math.radians(0.05)
BINS, RAY_CAP = 36, 2.0
GOAL_REACH = 0.35                                # m, bucket tip to the goal spot


def _outline(cx, cy, hx, hy, yaw, step=0.02):
    """Points every ``step`` round a rectangle's edge."""
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy], [-hx, -hy]])
    pts = []
    for a, b in zip(corners, corners[1:]):
        n = max(2, int(np.hypot(*(b - a)) / step) + 1)
        pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    pts = np.vstack(pts)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.column_stack((cx + c * pts[:, 0] - s * pts[:, 1],
                            cy + s * pts[:, 0] + c * pts[:, 1]))


def make_layout(seed):
    """(obstacle points N x 2, goal xy) for one random course."""
    rng = np.random.default_rng(seed)
    goal = np.array([4.0, rng.uniform(-0.5, 0.5)])
    pts, centres = [], []
    target = int(rng.integers(4, 15))
    for _ in range(200):
        if len(centres) >= target:
            break
        c = np.array([rng.uniform(0.9, 3.6), rng.uniform(-1.3, 1.3)])
        if np.hypot(*(c - goal)) < 0.45 or any(np.hypot(*(c - o)) < 0.25 for o in centres):
            continue
        centres.append(c)
        if rng.random() < 0.2:                   # a crater: its rim
            r = rng.uniform(0.12, 0.22)
            t = np.linspace(0, 2 * math.pi, max(12, int(2 * math.pi * r / 0.02)), endpoint=False)
            pts.append(np.column_stack((c[0] + r * np.cos(t), c[1] + r * np.sin(t))))
        else:
            pts.append(_outline(c[0], c[1], 0.10, 0.065, rng.uniform(-math.pi, math.pi)))
    return np.vstack(pts), goal


def collides(pose, obstacles):
    """The true body over any obstacle point (2 cm spacing, as body_collides' 1 cm)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = obstacles[:, 0] - x, obstacles[:, 1] - y
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return bool(np.any((lx <= FRONT) & (lx >= -REAR) & (np.abs(ly) <= HALF_W)))


class Course:
    """One episode of the shared loop: the world, the sensors and the plant."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed + 7919)
        self.obstacles, self.goal = make_layout(seed)
        self.pose = (0.0, 0.0, 0.0)
        self.history = [self.pose]
        self.est = [0.0, 0.0]                    # dead-reckoned, commanded speed
        self.v_act = self.w_act = 0.0
        self.last_cmd = (0.0, 0.0)
        self.memory = HazardMemory(confirm=2)
        self.target = None                       # goal heading, gyro frame
        self.steps = 0
        self.yaw = self._gyro()
        self.seen_goal = False

    def _gyro(self):
        return normalise_angle(self.pose[2] + GYRO_BIAS * self.steps * DT
                               + self.rng.normal(0.0, GYRO_NOISE))

    def tip_gap(self):
        x, y, yaw = self.pose
        return math.hypot(self.goal[0] - x - FRONT * math.cos(yaw),
                          self.goal[1] - y - FRONT * math.sin(yaw))

    def sense(self):
        """Camera frame (one cycle old): hazard points and goal sighting."""
        x, y, yaw = self.history[max(0, len(self.history) - 2)]
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = self.obstacles[:, 0] - x, self.obstacles[:, 1] - y
        bx, by = c * dx + s * dy, -s * dx + c * dy
        ax = bx - CAMERA_X
        rng_ = np.hypot(ax, by)
        keep = (rng_ >= CAM_NEAR) & (rng_ <= CAM_FAR) & (np.abs(np.arctan2(by, ax)) <= HALF_FOV)
        hazards = np.column_stack((bx[keep], by[keep])) + self.rng.normal(0, 0.03, (int(keep.sum()), 2))
        gx, gy = self.goal[0] - x, self.goal[1] - y
        gbx, gby = c * gx + s * gy - CAMERA_X, -s * gx + c * gy
        bearing = math.atan2(gby, gbx)
        sighting = None
        if 0.25 <= math.hypot(gbx, gby) <= MARKER_RANGE and abs(bearing) <= HALF_FOV:
            sighting = Sighting(bearing, (CAMERA_X, 0.0))
        return hazards, sighting

    def move(self, linear, angular):
        """Apply a command for one cycle; returns (collided, reached)."""
        blend = 1.0 - math.exp(-DT / LAG)
        self.v_act += (linear * SPEED_SCALE - self.v_act) * blend
        self.w_act += (turn_response(angular) - self.w_act) * blend
        x, y, h = self.pose
        x += self.v_act * math.cos(h) * DT
        y += self.v_act * math.sin(h) * DT
        self.pose = (x, y, normalise_angle(h + (self.w_act + DRIFT * self.v_act) * DT))
        self.history.append(self.pose)
        self.steps += 1
        new_yaw = self._gyro()
        mid = self.yaw + 0.5 * normalise_angle(new_yaw - self.yaw)
        self.est[0] += linear * DT * math.cos(mid)
        self.est[1] += linear * DT * math.sin(mid)
        self.yaw = new_yaw
        self.last_cmd = (linear, angular)
        return collides(self.pose, self.obstacles), self.tip_gap() <= GOAL_REACH

    # --- the policy's view: memory and gyro, nothing privileged
    def observe(self):
        hazards, sighting = self.sense()
        if len(hazards):
            # the frame is one cycle old; its yaw is close enough at these rates
            self.memory.add(hazards, (self.est[0], self.est[1], self.yaw), self.steps * DT)
        self.memory.forget_old(self.steps * DT)
        if sighting is not None:
            self.target = normalise_angle(self.yaw + sighting.bearing)
            self.seen_goal = True
        rays = np.full(BINS, RAY_CAP)
        near = self.memory.near((self.est[0], self.est[1], self.yaw), RAY_CAP + 0.5)
        if len(near):
            d = np.hypot(near[:, 0], near[:, 1])
            b = ((np.arctan2(near[:, 1], near[:, 0]) + math.pi) / (2 * math.pi) * BINS).astype(int) % BINS
            np.minimum.at(rays, b, np.minimum(d, RAY_CAP))
        rel = 0.0 if self.target is None else normalise_angle(self.target - self.yaw)
        return np.concatenate((rays / RAY_CAP, [math.sin(rel), math.cos(rel),
                               float(sighting is not None),
                               self.last_cmd[0] / V_MAX, self.last_cmd[1] / W_MAX])).astype(np.float32)


class ZaneEnv(gym.Env):
    """PPO's view of a Course. ``seeds`` fixes the layouts (eval); else random."""

    def __init__(self, seeds=None):
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (BINS + 5,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.seeds = list(seeds) if seeds is not None else None
        self._i = 0
        self.course = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.seeds is not None:
            s = self.seeds[self._i % len(self.seeds)]
            self._i += 1
        else:
            s = int(self.np_random.integers(100_000, 10_000_000))   # never the eval seeds
        self.course = Course(s)
        self._gap = self.course.tip_gap()
        return self.course.observe(), {'seed': s}

    def step(self, action):
        a = np.clip(action, -1, 1)
        hit, reached = self.course.move((a[0] + 1) / 2 * V_MAX, a[1] * W_MAX)
        gap = self.course.tip_gap()
        # reward may use the true gap (training only); the observation never does
        reward = 10.0 * (self._gap - gap) - 0.01
        self._gap = gap
        if hit:
            reward -= 10.0
        if reached:
            reward += 10.0
        truncated = self.course.steps >= MAX_STEPS
        info = {'collided': hit, 'reached': reached, 'time': self.course.steps * DT}
        return self.course.observe(), reward, hit or reached, truncated and not (hit or reached), info


LIDAR_RANGE = 3.0


def run_seeker(seed, lidar=False, **config):
    """The hand-written seek on layout ``seed``: (reached, collided, time).
    Camera-only, or with ``lidar``: every obstacle point within LIDAR_RANGE
    all round as the scan (the 2026-12-09 rover: its plane 30 cm up sees the
    blocks; the camera's hazards are then not needed), no marker -- along
    the start heading -- and 'reached' = through the field (x >= 3.6 m). ``config``: SeekConfig
    overrides (e.g. speed_scale=0.575)."""
    from rover_obstacle_avoidance.marker_seek import MarkerSeeker, SeekConfig
    base = ({'camera_hazards': False, 'camera_only_obstacles': False, 'max_backups': 3}
            if lidar else {'camera_hazards': True, 'camera_only_obstacles': True,
                           'lidar_bumper': 0, 'max_backups': 0})
    seeker = MarkerSeeker(planner_config=_CFG, seek_config=SeekConfig(**{
        **base, 'lidar_odometry': False, **config}))
    course = Course(seed)
    empty = np.empty((0, 2))
    for _ in range(MAX_STEPS):
        hazards, sighting = course.sense()
        scan = empty
        if lidar:
            x, y, yaw = course.pose
            dx, dy = course.obstacles[:, 0] - x, course.obstacles[:, 1] - y
            c, s_ = math.cos(yaw), math.sin(yaw)
            bx, by = c * dx + s_ * dy, -s_ * dx + c * dy
            near = np.hypot(bx, by) < LIDAR_RANGE
            scan = np.column_stack((bx[near], by[near])) + course.rng.normal(0, 0.01, (int(near.sum()), 2))
        elif len(hazards):
            seeker.add_hazards(hazards, age=DT)
        if lidar:                       # no marker: along the start heading, as on the rover
            sighting = None
        d = seeker.update(scan, DT, yaw=course.yaw, sighting=sighting,
                          sighting_age=DT if sighting else None)
        hit, reached = course.move(d.linear, d.angular)
        if lidar:
            reached = course.pose[0] >= 3.6          # through the field
        if hit or reached:
            return reached, hit, course.steps * DT
    return False, False, course.steps * DT


if __name__ == '__main__':
    # self-check: the start is clear, a straight drive meets the goal or a block,
    # and the env runs an episode end to end
    for s in range(50):
        obs, goal = make_layout(s)
        assert not collides((0.0, 0.0, 0.0), obs), s
    env = ZaneEnv(seeds=[3])
    o, _ = env.reset()
    assert o.shape == env.observation_space.shape
    done = False
    while not done:
        o, r, term, trunc, info = env.step(np.array([1.0, 0.0]))
        done = term or trunc
    print('straight drive:', info)
    print('seek on seed 3:', run_seeker(3))
