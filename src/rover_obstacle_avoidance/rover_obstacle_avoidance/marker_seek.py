"""Drive to the marker by gyro heading: camera for direction, LiDAR for room.

The operator's algorithm (2026-10-25). The camera detects the marker and
says in which direction -- which gyro angle -- to go. The gyro turns the
rover to exact angles without overshoot, and that angle is kept in mind, so
after any number of turns round obstacles the rover still knows where the
marker is. The LiDAR detects obstacles and finds the gaps, nothing else. The
camera is never used to measure distance.

So the one thing kept about the marker is ``target``: its heading in the
gyro's frame, the gyro heading when the frame was taken plus the marker's
bearing in that frame. Every sighting refreshes it; losing the marker keeps
it. Once the LiDAR has found the marker's board on the camera's line of
sight (below), where the board is is kept too -- in a frame dead-reckoned
from the gyro heading and the commanded speed -- and ``target`` is the
heading to it from wherever the rover now is. A heading alone goes stale
when the rover moves sideways: in simulation a 0.85 m sidestep near the
marker left the remembered heading pointing past it, with the marker out of
the camera's view, and the rover drove on along it for metres. Every leg of
the course is then the same loop:

    face the target            gyro turn, no overshoot
    clear ahead?   ->  drive straight along it
    blocked?       ->  sidestep: turn a little to one side, drive forward
                       until the way along the target is past what blocked
                       it, turn back to the target
    repeat

That is the operator's course in their words: turn a little right and cross
layer 1, turn back to the marker angle, blocked by layer 2 so turn a little
left and cross it, turn back, see the marker, and near it turn a little right
round the block beside it and stop at the marker.

The sidestep is planned from the stationary scan before it starts: every
angle from 10 to 90 degrees either side, and for each the shortest straight
leg after which the lane along the target is clear past the obstacle and the
body can turn back without a corner touching. The cheapest -- leg length
plus ``sidestep_angle_cost`` per radian turned -- wins. It is then driven
closed-loop: the turn back comes when the LIVE scan says the target lane is
past the obstacle and the turn is clear, before or after the planned length.

Stopping at the marker, with no camera distance: the camera says which way
it is, and the LiDAR finds what stands there. In drive 10 (2026-10-25) the
camera's line of sight met a flat face 31 cm across at 2.7 m: the marker's
board. The paver blocks are 10-17 cm. So a surface the line of sight meets
that is at least ``mount_min_width`` across is the board. The rover drives up
to it and stops ``arrive_gap`` short of it, bucket to board. Anything
narrower in the way is an obstacle and gets the sidestep, even with the
marker right behind it. Two blocks closer together than ``board_link`` would
pass for a board; on this course none are.

The body is the exact measured footprint, with no margin, for every turn and
every collision check. Only the choice "drive straight along the target, or
sidestep" widens the lane by ``lane_clearance`` each side ahead of the
bucket, because a straight drive holds its line to about that: in drive 10
the straight lane cleared the layer-1 block by 1.5 mm.

States (Decision.state, and seek= in /nav_status):

``WAIT``      no gyro heading; holds still. Everything here is gyro angles.
``SEARCH``    marker never seen: turn on the spot in ``search_step`` steps,
              looking after each. Only until the first sighting -- after that
              the target is never forgotten. Never drives forward. If a full
              turn finds nothing, or there is no room to turn, the target
              becomes gyro ``fallback_heading`` (``search_then_heading``),
              driven like the marker heading until the first sighting.
``TURN``      gyro turn to a heading: the target, or a sidestep heading.
``SETTLE``    still for ``settle_time`` before deciding: a clean scan and a
              sharp camera frame.
``DRIVE``     straight along the target until something is in the way, or up
              to the board.
``SIDESTEP``  straight along the sidestep heading until the target lane is
              past the obstacle.
``BACKUP``    straight back ``backup_distance``. Only when no forward move of
              any kind is possible.
``LOOK``      facing where the marker is remembered, and it is not there:
              not seen for ``relook_after`` and still not seen after a
              moment's look. The remembered position has drifted (no wheel
              encoders: drive 13 ended in front of the board facing 90 deg
              away from it), so turn on the spot until the camera finds it.
``ARRIVED``   at the board, turned to face the marker; holds still.
"""
from collections import deque
import math

import numpy as np

from rover_obstacle_avoidance.hazard_memory import HazardMemory
from rover_obstacle_avoidance.local_planner import Decision, PlannerConfig
from rover_obstacle_avoidance.rover_geometry import Footprint, normalise_angle
from rover_obstacle_avoidance.scan_geometry import (free_distance,
                                                    lane_obstruction,
                                                    nearest_open_heading,
                                                    pivot_clearance)
from rover_obstacle_avoidance.scan_odometry import ScanOdometry

WAIT = 'WAIT'
SEARCH = 'SEARCH'
TURN = 'TURN'
SETTLE = 'SETTLE'
DRIVE = 'DRIVE'
SIDESTEP = 'SIDESTEP'
BACKUP = 'BACKUP'
LOOK = 'LOOK'
ARRIVED = 'ARRIVED'

_ANGLE_STEP = math.radians(5.0)
_LEG_STEP = 0.05


class SeekConfig:
    """Tunables for the seek behaviour; the node maps parameters onto it.

    The body, speeds and turn controller come from PlannerConfig, so one
    place says how big the rover is and how it turns.
    """

    def __init__(self, **kwargs):
        self.marker_timeout = 0.5      # s: an older sighting is not "in view"
        # Frames taken while the rover turned faster than this are not used:
        # smeared, and the heading that goes with them is uncertain by the
        # turn rate times the camera's latency.
        self.sight_max_rate = 0.2      # rad/s
        self.search_step = 0.52        # rad (30 deg) per search step
        self.search_dwell = 0.5        # s still after each step, to look
        # Before the first step: the camera opens alongside the gyro and can
        # be a second or two later, so a marker in view at the start must
        # not be turned away from before the camera has had a look.
        self.first_look = 3.0          # s
        self.search_rest = 3.0         # s pause after a full fruitless turn
        self.step_timeout = 4.0        # s before a search step is given up
        self.settle_time = 0.3         # s still before each decision
        # The remembered marker is wrong when the rover faces it and does not
        # see it: unseen this long, then still unseen after relook_wait of
        # looking, it turns round in relook_step steps to find it -- at most
        # once a lap, then not again for relook_quiet. Never when the board
        # is right there in the LiDAR (the camera loses it close up).
        self.relook_after = 10.0       # s since the marker was last seen
        self.relook_wait = 1.0         # s of looking first
        self.relook_step = 0.79        # rad (45 deg): the camera sees 85
        self.relook_quiet = 20.0       # s
        self.face_turns = 3            # tries to face the marker on arrival
        # A turn that has not moved a degree in this long is not going to:
        # a small correction can fail to break the wheels free, and the
        # planner's 10 s turn timeout three times over is half a minute.
        self.turn_stall_time = 1.5     # s
        # Drive 11 (2026-10-25), measured turn rates for a commanded rate on
        # the spot: 0.20-0.25 rad/s -> 2-4 deg/s, 0.33 -> 6-13, 0.6 -> 30.
        # Roughly (command - 0.27) x 1.6. The planner's 0.22 floor and its
        # proportional taper left the last 12 deg of every turn crawling:
        # 13 s of that run were spent at 1.8 deg/s. So the floor is where
        # this rover still turns, the stop is called a little earlier, and
        # a turn the gyro says is not moving raises the floor.
        self.turn_min_rate = 0.38      # rad/s commanded, never less
        self.turn_lead_time = 0.18     # s of rotation still in flight
        self.turn_stuck_rate = 0.05    # rad/s measured: "not moving"
        self.turn_floor_step = 0.04    # rad/s added each 0.4 s stuck
        self.align_tolerance = 0.05    # rad (3 deg): facing the target
        self.drive_tolerance = 0.09    # rad (5 deg) drift before correcting
        # steer while driving (2026-12-12): angular = gain * heading error,
        # capped at steer_max; stop to turn only past steer_tolerance. 0 = off
        # (stop-turn-drive for every drive_tolerance, the dithering in arena_tof4-12)
        self.drive_steer_gain = 0.0
        self.steer_max = 0.25          # rad/s
        self.steer_tolerance = 0.35    # rad (20 deg)
        self.stop_distance = 0.30      # m, bucket to obstacle: stop driving
        self.go_margin = 0.10          # m more than that to start a drive
        self.lane_clearance = 0.02     # m each side a metre ahead, see _lane
        self.lane_limit = 3.0          # m, longest lane worth measuring
        # The target lane must reach this far past the face of what blocked
        # it before the rover turns back: a paver block is 8-15 cm deep.
        self.pass_through = 0.25       # m
        self.rejoin_reach = 1.0        # m of target lane always turns back
        self.sidestep_min_angle = 0.17     # rad (10 deg)
        self.sidestep_max_angle = 1.57     # rad (90 deg)
        self.sidestep_max_leg = 1.5        # m
        self.sidestep_angle_cost = 0.5     # m of leg one radian is worth
        # Turning back into a lane that ends a few centimetres on just means
        # stopping again: each metre the lane falls short of
        # sidestep_wanted_lane costs this much leg. A lane ending at the
        # board falls short of nothing.
        self.sidestep_wanted_lane = 1.0    # m
        self.sidestep_short_lane_cost = 0.5
        # Tight is allowed -- row 2's gap leaves 3.5 cm a side -- but room is
        # preferred: a sidestep whose leg or first stretch after turning back
        # passes nearer than sidestep_comfort to anything costs up to
        # sidestep_snug_cost more, so a roomier way wins when there is one.
        # (Sim with the LiDAR's 5 mm noise: without it, passes of 7-14 mm.)
        self.sidestep_comfort = 0.03       # m
        self.sidestep_snug_cost = 0.3      # m of leg
        self.min_leg = 0.05            # m driven before turning back counts
        self.leg_clearance = 0.05      # m, bucket to obstacle on a sidestep
        # Drift off a sidestep's heading before stopping to correct it (drive
        # uses drive_tolerance): a wobbling rover otherwise stops every few cm.
        self.sidestep_tolerance = 0.09 # rad
        self.leg_overrun = 0.30        # m past the plan before re-planning
        self.fallback_reach = 0.5      # m wanted when no sidestep fits
        self.mount_min_width = 0.22    # m: a surface this wide is the board
        self.board_corridor = 0.06     # m either side of the line of sight
        self.board_link = 0.05         # m between points of one surface
        self.arrive_gap = 0.15         # m, bucket to board, to stop at
        # The camera loses the marker close up (it overfills the frame), so
        # the board is still trusted this long after the last sighting.
        self.arrive_memory = 5.0       # s
        # A sighting whose line of sight misses the remembered board by more
        # than this means the board was something else: forget it.
        self.board_agreement = 0.10    # rad (6 deg)
        # The operator's rule (2026-11-05): the marker may not be in sight
        # from the start. When the first full search turn finds nothing, or
        # there is no room to turn, head for gyro ``fallback_heading`` (0:
        # the heading the rover started on) with the same turn-and-drive legs
        # round obstacles, looking all the while; the first sighting takes
        # over. Never "arrives" on it. Off: the old search (turn on the spot
        # until the marker is seen, never driving).
        self.search_then_heading = True
        self.fallback_heading = 0.0    # rad, gyro frame
        # No search turn at all: straight off along fallback_heading (with
        # search_then_heading), e.g. "drive forward, avoid obstacles".
        self.skip_search = False
        # Wedged: no turn to the target fits either way and no sidestep or
        # open heading does (the arena sim, seed 57039: a 237 deg search
        # drifted the rover parallel to the start-zone wall, 5 cm off, where
        # the corners cannot swing). Turn as far as fits -- at least
        # wiggle_min_angle -- and drive a short leg out, before backing off.
        self.wiggle = True
        self.wiggle_min_angle = 0.14   # rad (8 deg)
        self.wiggle_max_angle = 0.79   # rad (45 deg)
        self.wiggle_leg = 0.35         # m
        self.max_wiggles = 4           # in a row, before backing off
        # Camera hazards (docs/CAMERA_HAZARDS.md): rocks and craters the
        # camera placed on the ground, remembered in the gyro frame and
        # planned around like LiDAR returns -- never taken for the board.
        self.camera_hazards = False
        self.hazard_radius = 2.5       # m: remembered hazards handed back
        self.hazard_max_age = 90.0     # s unseen before one is dropped
        # [half angle deg, near m, far m] where the camera sees the ground
        # reliably: a remembered hazard there missing from 3 frames running
        # is dropped (sun3: a person walked off, the rover waited "boxed in").
        # half angle 0 = off (a ROS list parameter cannot default to []).
        self.hazard_clear_view = [0.0, 0.0, 0.0]
        # s boxed in (no way forward, backups used up) before the remembered
        # hazards are dropped and the camera's fresh view decides. 0 = wait.
        self.boxed_forget = 0.0
        self.boxed_relook = 2.5        # s still after forgetting, for fresh camera frames
        # Blocked: first try a grid A* path (grid_path.py) -- several legs
        # where one sidestep cannot get past -- driving its first leg, at most
        # grid_leg_max, then planning again; grid_goal m along the heading.
        self.grid_path = False
        # m: a camera detection replaces what is remembered up to this far
        # behind it on its bearings (the same thing, placed farther before);
        # 0 = keep all.
        self.hazard_replace_behind = 0.0
        self.grid_goal = 2.5
        self.grid_leg_max = 1.0
        self.grid_refused_s = 15.0     # s a refused leg's spot stays walled for the planner
        # ToF crater check (2026-12-10): a VL53L0X under the camera looks down
        # ``tof_angle_deg`` at the ground just ahead. It decides THAT there is
        # a crater (a reading ``tof_drop`` m longer than flat ground, or no
        # echo); the camera's crater boxes only give WHERE and HOW BIG and are
        # not planned round on their own. On a hit: back off ``tof_backup`` m,
        # remember the crater (the camera's, if one lies at the spot, else a
        # ``crater_radius`` ring just past it) and plan round it.
        # Goal points (mission.py, 2026-12-11): the seek drives to each in
        # turn (the start frame), round what blocks; the last within
        # goal_radius -- or passed, within goal_lateral of its line -- is
        # ARRIVED. left_cost > 1: round obstacles on the right when both
        # sides are open (grid path and sidesteps; operator).
        self.goal_radius = 0.35
        self.waypoint_radius = 0.30
        self.goal_lateral = 1.0
        self.left_cost = 1.0
        self.tof_crater = False
        self.tof_x = 0.32              # m: the sensor ahead of the body origin
        self.tof_height = 0.10         # m above the ground
        self.tof_angle_deg = 45.0      # below horizontal
        self.tof_drop = 0.10           # m longer than flat = a crater (operator: path bumps stay under)
        self.tof_confirm = 4           # readings in a row (~0.13 s at 30 Hz): one glitch is not a crater
        self.tof_learn = 15            # readings standing still that set 'flat'
        self.tof_backup = 0.25         # m backed off on a hit
        self.crater_radius = 0.25      # m, a crater the camera did not size
        self.crater_match = 0.5        # m: a camera crater this near the spot is it
        # the path planner over (x, y, heading) with the real footprint
        # (grid_path.plan_oriented) instead of the circle (map1/map2)
        self.grid_oriented = False
        # m of safety skin for turning on the spot; < 0 = the driving margin
        self.turn_margin = -1.0
        # Camera frames a hazard must be seen in before it is planned around
        # (hazard_memory.py): a one-off false detection never is. 1 = at once.
        self.hazard_confirm = 2
        # s an unconfirmed hazard (seen fewer than hazard_confirm frames) lasts
        self.hazard_unconfirmed_age = 3.0
        # The LiDAR is the authority where it can see: a camera rock or
        # obstacle with any point this close to a LiDAR return is the thing
        # the LiDAR already has, placed less exactly -- dropped (on drive 11-13's
        # course, gaps 3.5 cm a side, the camera's copies closed them). Craters
        # (the LiDAR cannot see a hole) and rocks under its scan plane stay.
        self.hazard_lidar_gate = 0.15  # m
        # Position from LiDAR scan matching (scan_odometry.py) instead of the
        # commanded speed, which the real rover does not make (0.069 m/s for
        # 0.12 on 2026-11-06): what the camera saw stays where it was once it
        # leaves the frame. Falls back to the command when a scan will not match.
        self.lidar_odometry = False
        # Real speed / commanded speed, for dead reckoning without LiDAR (no
        # encoders): position and sidestep legs follow what the rover really
        # covers. Measure it: drive a timed straight run, tape the distance.
        self.speed_scale = 1.0
        # Obstacles from the camera alone (operator 2026-11-27): the LiDAR still
        # measures position (lidar_odometry) but its returns are not planned
        # round, except inside lidar_bumper m of it (a last-resort stop the
        # camera cannot give: it sees nothing nearer than ~0.7 m). 0 = none.
        self.camera_only_obstacles = False
        self.lidar_bumper = 0.45
        # With lidar_odometry: a sidestep leg's length measured, not counted
        # from the command -- on a tired battery the rover makes ~0.6x the
        # commanded speed and counted legs turn back before they are past.
        self.measured_legs = True
        self.backup_distance = 0.15    # m
        # m known free behind beyond the backup itself before reversing (was
        # 0.05): behind is only the LiDAR's and what the camera saw earlier
        self.backup_spare = 0.05
        self.max_backups = 3           # in a row, before waiting
        self.stall_time = 3.0          # s driving with the scan unchanged
        self.stall_tolerance = 0.03    # m
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise AttributeError(f'unknown seek setting: {key}')
            setattr(self, key, value)


class Sighting:
    """Which way the marker is from the camera, in the body frame.

    ``bearing`` (rad, positive left) is the direction of the line of sight
    and ``origin`` (x, y, m) where the camera sits on the body. There is no
    distance: the camera is not trusted with one.
    """

    def __init__(self, bearing, origin=(0.0, 0.0)):
        self.bearing = float(bearing)
        self.origin = (float(origin[0]), float(origin[1]))

    def __repr__(self):
        return (f'Sighting({math.degrees(self.bearing):+.1f}deg from '
                f'({self.origin[0]:.2f}, {self.origin[1]:.2f}))')


def find_board(points, origin, bearing, corridor=0.06, link=0.05,
               min_width=0.22, reach=0.6, tries=6):
    """Find the marker's board on the line of sight.

    Points within ``corridor`` of the line from ``origin`` along ``bearing``
    are where the line of sight meets things, nearest first. Each meets a
    surface: every point joined to it by steps of at most ``link``, out to
    ``reach``. The board is the nearest surface at least ``min_width``
    across (its longest extent, so it holds when the board is seen at an
    angle). Narrower ones in front of it are passed over: the camera sees
    the marker over a paver block the LiDAR, lower down, hits first -- from
    the start of drive 10 the line of sight met a 14 cm block at 1.25 m and
    the 31 cm board at 2.47 m.

    Returns ``(mask, index)`` -- the board's points and the point where the
    line of sight meets it -- or None if no surface on it is wide enough.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if points.size == 0:
        return None
    cos_b, sin_b = math.cos(bearing), math.sin(bearing)
    dx = points[:, 0] - origin[0]
    dy = points[:, 1] - origin[1]
    along = dx * cos_b + dy * sin_b
    across = -dx * sin_b + dy * cos_b
    on_line = np.flatnonzero((along > 0.0) & (np.abs(across) <= corridor))
    on_line = on_line[np.argsort(along[on_line])]
    seen = np.zeros(points.shape[0], dtype=bool)
    for seed in on_line:
        if tries <= 0:
            break
        if seen[seed]:
            continue
        tries -= 1
        mask = _surface(points, int(seed), link, reach)
        seen |= mask
        surface = points[mask]
        # Longest extent: the point furthest from any member, then the
        # point furthest from that. Exact for a straight face.
        far = surface[np.argmax(np.hypot(surface[:, 0] - surface[0, 0],
                                         surface[:, 1] - surface[0, 1]))]
        width = float(np.max(np.hypot(surface[:, 0] - far[0],
                                      surface[:, 1] - far[1])))
        if width >= min_width:
            return mask, int(seed)
    return None


def _surface(points, seed, link, reach):
    """Mask of the points joined to ``seed`` by steps of at most ``link``."""
    nearby = np.flatnonzero(np.hypot(points[:, 0] - points[seed, 0],
                                     points[:, 1] - points[seed, 1]) <= reach)
    local = points[nearby]
    member = np.zeros(nearby.size, dtype=bool)
    start = int(np.flatnonzero(nearby == seed)[0])
    member[start] = True
    frontier = [start]
    while frontier:
        here = local[frontier.pop()]
        new = np.flatnonzero(~member & (np.hypot(local[:, 0] - here[0],
                                                 local[:, 1] - here[1])
                                        <= link))
        member[new] = True
        frontier.extend(new.tolist())
    mask = np.zeros(points.shape[0], dtype=bool)
    mask[nearby[member]] = True
    return mask


class _Leg:
    """A planned sidestep: turn to ``heading``, drive ``length``, turn back."""

    def __init__(self, heading, length, alpha, lane0, cost):
        self.heading = heading         # gyro-frame heading of the leg (rad)
        self.length = length           # m planned
        self.alpha = alpha             # rad off the target, unsigned
        self.lane0 = lane0             # m of target lane when planned
        self.cost = cost
        self.driven = 0.0              # m so far: measured, or commanded x time


class MarkerSeeker:
    """Turn sightings, gyro headings and scans into a Decision each cycle."""

    def __init__(self, planner_config=None, seek_config=None):
        self.planner_config = planner_config or PlannerConfig()
        pc = self.planner_config
        self.footprint = Footprint(pc.length, pc.width, pc.margin,
                                   front_extra=pc.front_extra,
                                   rear_extra=pc.rear_extra)
        self.config = seek_config or SeekConfig()
        # Turning on the spot gets its own skin (turn_margin): a four-wheel
        # pivot is precise and slow, and the full driving margin made every
        # turn near an obstacle 'a corner would hit' (cal1, sun runs).
        # the oriented planner's hard limit round the real outline (its legs
        # are driven against it; the full margin is its soft preference)
        self.tight_footprint = Footprint(pc.length, pc.width, 0.04, front_extra=pc.front_extra,
                                         rear_extra=pc.rear_extra)
        tm = self.config.turn_margin
        self.turn_footprint = self.footprint if tm < 0 else Footprint(
            pc.length, pc.width, tm, front_extra=pc.front_extra, rear_extra=pc.rear_extra)
        #: Marker heading in the gyro frame (rad); None until first seen --
        #: or the fallback heading while ``heading_only``.
        self.target = None
        #: True while ``target`` is the fallback heading, not the marker.
        self.heading_only = False
        self._wiggles = 0
        #: Camera hazards in the gyro frame (used when ``camera_hazards``).
        self.hazards = HazardMemory(max_age=self.config.hazard_max_age,
                                    confirm=self.config.hazard_confirm,
                                    unconfirmed_age=self.config.hazard_unconfirmed_age)
        self._lidar_now = np.empty((0, 2))
        self._n_lidar = 0              # points[:n] are the LiDAR's
        self.state = WAIT
        self.status = 'starting'
        self._clock = 0.0
        self._dt = 0.1
        self._executed = True
        self._yaw = None
        self._rate = 0.0
        self._yaws = deque()
        self._poses = deque()          # (clock, x, y): where it was, for late camera frames
        # Position (gyro frame, m) -- dead-reckoned, or scan-matched with
        # lidar_odometry -- and the board's, if found.
        self._pose = [0.0, 0.0]
        self._odometry = ScanOdometry() if self.config.lidar_odometry else None
        self._moved = (0.0, 0.0)       # m, gyro frame: the last cycle's motion
        self._last_linear = 0.0
        self._marker_xy = None
        self._last_seen = None
        self._ray = None
        self._ray_board = None
        self._board = None
        self._turn_goal = None
        self._turn_reason = ''
        self._turn_elapsed = 0.0
        self._turn_start = 0.0
        self._turn_after = None
        self._turn_floor = self.config.turn_min_rate
        self._stuck_for = 0.0
        self._settle_left = 0.0
        self._settle_after = None
        self._settle_clouds = []
        self._leg = None
        self._refused = []             # (clock, x, y, yaw): where path legs were refused
        self.goals = []                # [(x, y)] still to reach, start frame
        self.goal_reached = False
        self._goal_from = (0.0, 0.0)
        self._tof = None               # latest ToF range (m; nan = no echo)
        self._tof_flat = []            # readings standing still
        self._tof_base = None          # flat-ground range, learned
        self._tof_quiet = -1.0         # no new ToF crater before this clock
        self._cam_craters = []         # (clock, world points): the camera's crater boxes
        self._aligns = 0
        self._backups = 0
        self._backup_left = 0.0
        self._blocked_ahead = False
        self._search_goal = None
        self._search_elapsed = 0.0
        self._search_dwell = self.config.first_look
        self._search_rest = 0.0
        self._search_turned = 0.0
        self._search_side = 1.0
        self._face_tries = 0
        self._look_waited = False
        self._relook_quiet_until = float('-inf')
        self._look_goal = None
        self._look_from = 0.0
        self._look_elapsed = 0.0
        self._look_dwell = 0.0
        self._look_turned = 0.0
        self._look_side = 1.0
        self._motion = deque()

    # ------------------------------------------------------------- update
    def update(self, points, dt, yaw=None, sighting=None, sighting_age=None,
               executed=True):
        """One cycle.

        ``yaw`` is the gyro heading (rad) or None. ``sighting`` is anything
        with ``bearing`` and ``origin`` (see :class:`Sighting`), and
        ``sighting_age`` how long ago its frame was taken (s). ``executed``
        says whether the command reaches the wheels.
        """
        self._clock += dt
        self._dt = dt
        self._executed = executed
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if not executed:
            self._motion.clear()
        if yaw is None:
            # Every heading here is a gyro angle: without one, hold still.
            self._yaw = None
            self._yaws.clear()
            if self.state != ARRIVED:
                self.state = WAIT
                self._leg = None
                self.status = 'no gyro heading: holding still'
            self._last_linear = 0.0
            return self._stop(self.state, self.status)
        yaw = normalise_angle(float(yaw))
        before = (self._pose[0], self._pose[1])
        if self._yaw is not None and self._last_linear:
            # No encoders: the last command, along the measured heading.
            mid = self._yaw + 0.5 * normalise_angle(yaw - self._yaw)
            self._pose[0] += self._last_linear * self.config.speed_scale * dt * math.cos(mid)
            self._pose[1] += self._last_linear * self.config.speed_scale * dt * math.sin(mid)
        if self._odometry is not None:
            matched = self._odometry.step(points, yaw, self._pose)
            # only while driving: standing or pivoting in clutter the match
            # crept 0.45 m (autorun_1212_170712), and the body did not move
            if matched is not None and self._last_linear != 0.0:
                self._pose[0], self._pose[1] = matched
        self._moved = (self._pose[0] - before[0], self._pose[1] - before[1])
        self._note_yaw(yaw)
        self._poses.append((self._clock, self._pose[0], self._pose[1]))
        while self._poses and self._clock - self._poses[0][0] > 2.0:
            self._poses.popleft()
        if self.config.camera_only_obstacles:
            points = points[np.hypot(points[:, 0], points[:, 1]) < self.config.lidar_bumper]
        self._n_lidar = points.shape[0]
        self._lidar_now = points
        if self.config.camera_hazards:
            self.hazards.forget_old(self._clock)
            extra = self.hazards.near((self._pose[0], self._pose[1], self._yaw),
                                      self.config.hazard_radius)
            if len(extra):
                points = np.vstack([points, extra])
        self._take_sighting(points, sighting, sighting_age)
        if self._marker_xy is not None:
            self.target = math.atan2(self._marker_xy[1] - self._pose[1],
                                     self._marker_xy[0] - self._pose[0])
        if self.goals or self.goal_reached:
            self._follow_goals()
            if self.goal_reached:
                self.state = ARRIVED
                self._last_linear = 0.0
                return self._stop(ARRIVED, 'goal reached')
        self._board = self._find_board(points)
        if self.state == WAIT:
            self._start_settle(SEARCH, 'gyro heading received')
        decision = self._tof_check(points) if self.config.tof_crater else None
        if decision is None:
            decision = self._run(points)
        self._last_linear = decision.linear if executed else 0.0
        return decision

    def add_hazards(self, points, age=0.0, groups=None, kinds=None):
        """Camera hazards (N x 2, body frame when the frame was taken,
        ``age`` s ago): remembered where they are. Ignored unless
        ``camera_hazards``, or before the gyro heading is known.

        ``groups`` (one id per point: which detection) and ``kinds`` (its
        class: 0 rock, 1 crater, 2 obstacle) let a rock or obstacle the LiDAR
        already sees be dropped whole (``hazard_lidar_gate``)."""
        if not self.config.camera_hazards or self._yaw is None:
            return
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        view = self.config.hazard_clear_view
        view = (math.radians(view[0]), view[1], view[2]) if view[0] > 0 else None
        if groups is not None and kinds is not None and len(points):
            groups = np.asarray(groups)
            kinds = np.asarray(kinds)
            lidar = self._lidar_now
            keep = np.ones(len(points), dtype=bool)
            gate = self.config.hazard_lidar_gate
            cfg_camera_only = self.config.camera_only_obstacles   # no LiDAR to defer to
            for g in np.unique(groups):
                member = groups == g
                if kinds[member][0] == 1 or not len(lidar) or cfg_camera_only:
                    continue                    # a crater: the LiDAR is blind to it
                pts = points[member]
                near = np.min(np.hypot(pts[:, None, 0] - lidar[None, :, 0],
                                       pts[:, None, 1] - lidar[None, :, 1]), axis=1)
                if np.any(near < gate):
                    keep[member] = False
            points = points[keep]
            groups = groups[keep]
            kinds = kinds[keep]
        when = self._clock - max(0.0, float(age))
        then = self._yaw_at(when)
        yaw = self._yaw if then is None else then
        # where it was when the frame was taken (~1 s ago with the depth
        # model), not where it is: camera and LiDAR in step (operator)
        px, py = self._pose_at(when)
        if self.config.tof_crater and self.tof_live() and groups is not None and kinds is not None and len(points):
            kinds = np.asarray(kinds)[:len(points)] if len(kinds) >= len(points) else None
            gid = np.asarray(groups)
            if kinds is not None and len(gid) == len(points):
                # the camera's craters: WHERE and HOW BIG only, kept for the ToF
                c, s_ = math.cos(yaw), math.sin(yaw)
                for g in np.unique(gid[kinds[:len(gid)] == 1]) if (kinds == 1).any() else []:
                    pts = points[gid == g]
                    self._cam_craters.append((self._clock, np.column_stack(
                        (px + c * pts[:, 0] - s_ * pts[:, 1], py + s_ * pts[:, 0] + c * pts[:, 1]))))
                keep = kinds != 1
                points, groups = points[keep], gid[keep]
        if groups is not None and len(points) and self.config.hazard_replace_behind > 0:
            gid = np.asarray(groups)
            if len(gid) == len(points):
                self.hazards.replace_behind(
                    [points[gid == g] for g in np.unique(gid)],
                    (px, py, yaw),
                    depth=self.config.hazard_replace_behind)
        self.hazards.add(points, (px, py, yaw), self._clock, view)

    # -------------------------------------------------------------- goals
    def set_goals(self, goals):
        """Drive to these points (start frame) in turn; see goal_radius."""
        self.goals = [(float(x), float(y)) for x, y in goals]
        self.goal_reached = False
        self._goal_from = (self._pose[0], self._pose[1])

    def _follow_goals(self):
        cfg = self.config
        px, py = self._pose
        while self.goals:
            gx, gy = self.goals[0]
            fx, fy = self._goal_from
            lx, ly = gx - fx, gy - fy
            span = max(math.hypot(lx, ly), 1e-6)
            along = ((px - fx) * lx + (py - fy) * ly) / span
            lateral = abs((px - fx) * ly - (py - fy) * lx) / span
            last = len(self.goals) == 1
            near = math.hypot(gx - px, gy - py) < (cfg.goal_radius if last else cfg.waypoint_radius)
            if near or (along >= span and lateral < cfg.goal_lateral):
                self._goal_from = self.goals.pop(0)
                self.goal_reached = last
                continue
            self.target = math.atan2(gy - py, gx - px)
            self.heading_only = True
            return

    # ---------------------------------------------------------------- ToF
    def set_tof(self, metres):
        """The latest ToF range (m); nan or inf when there is no echo."""
        self._tof = float(metres)
        self._tof_new = True
        self._tof_clock = self._clock

    def tof_flat(self):
        """Flat-ground range: learned standing still, else from the mount."""
        if self._tof_base is not None:
            return self._tof_base
        return self.config.tof_height / math.sin(math.radians(self.config.tof_angle_deg))

    def tof_live(self):
        """A ToF reading in the last 0.5 s. Without one the camera's craters
        are planned round again (2026-12-10: the ToF bus failed mid-run and
        nothing watched for craters)."""
        return self._tof is not None and self._clock - getattr(self, '_tof_clock', -1e9) < 0.5

    def _tof_check(self, points):
        cfg = self.config
        r = self._tof
        if not self.tof_live() or self._yaw is None:
            return None
        still = not self._executed or (self._last_linear == 0.0 and abs(self._rate) < 0.05)
        if self._tof_base is None and still and math.isfinite(r):
            self._tof_flat.append(r)
            if len(self._tof_flat) >= cfg.tof_learn:
                self._tof_base = float(np.median(self._tof_flat))
        moving = self.state in (DRIVE, SIDESTEP)   # not turning: the beam sweeps, the body stays (arena_tof9/10)
        hole = not math.isfinite(r) or r > self.tof_flat() + cfg.tof_drop
        if getattr(self, '_tof_new', False):          # count readings, not planner cycles
            self._tof_new = False
            self._tof_run = getattr(self, '_tof_run', 0) + 1 if (moving and hole) else 0
        if not (moving and self._tof_run >= cfg.tof_confirm and self._clock >= self._tof_quiet):
            return None
        self._tof_run = 0
        # where the beam meets the ground, in the gyro frame
        reach = cfg.tof_x + cfg.tof_height / math.tan(math.radians(cfg.tof_angle_deg))
        c, s_ = math.cos(self._yaw), math.sin(self._yaw)
        sx, sy = self._pose[0] + c * reach, self._pose[1] + s_ * reach
        self._cam_craters = [k for k in self._cam_craters if self._clock - k[0] < 60.0]
        best, sized = None, None
        for _, pts in self._cam_craters:
            d = float(np.min(np.hypot(pts[:, 0] - sx, pts[:, 1] - sy)))
            if d <= cfg.crater_match and (best is None or d < best):
                best, sized = d, pts
        if sized is None:                      # not sized by the camera: a ring just past the spot
            cx, cy = sx + c * cfg.crater_radius, sy + s_ * cfg.crater_radius
            t = np.linspace(0, 2 * math.pi, 24, endpoint=False)
            sized = np.column_stack((cx + cfg.crater_radius * np.cos(t),
                                     cy + cfg.crater_radius * np.sin(t)))
        for _ in range(max(1, cfg.hazard_confirm)):   # confirmed at once: the ToF saw it
            self.hazards.add(sized, (0.0, 0.0, 0.0), self._clock)
        self._tof_quiet = self._clock + 3.0
        self._leg = None
        self._backup_left = cfg.tof_backup
        self.state = BACKUP
        why = 'no echo' if not math.isfinite(r) else f'{r:.2f}m for {self.tof_flat():.2f}'
        self._backup_why = (f'ToF: crater ahead ({why}), '
                            f'{"camera-sized" if best is not None else "default size"}')
        return self._backup(points)

    def resume(self):
        """Start afresh from a stop (navigation re-enabled), keeping target."""
        self._leg = None
        self._backups = 0
        self._aligns = 0
        self._face_tries = 0
        self.state = WAIT

    def _run(self, points):
        handler = {SEARCH: self._search, TURN: self._turn,
                   SETTLE: self._settle, DRIVE: self._drive,
                   SIDESTEP: self._sidestep, BACKUP: self._backup,
                   LOOK: self._look, ARRIVED: self._arrived}[self.state]
        return handler(points)

    # ------------------------------------------------------------ heading
    def _note_yaw(self, yaw):
        if self._yaws:
            self._rate = normalise_angle(yaw - self._yaws[-1][1]) / max(
                1e-3, self._clock - self._yaws[-1][0])
            if self.target is None and self.state == SEARCH:
                self._search_turned += abs(normalise_angle(
                    yaw - self._yaws[-1][1]))
        self._yaw = yaw
        self._yaws.append((self._clock, yaw))
        while self._yaws and self._clock - self._yaws[0][0] > 2.0:
            self._yaws.popleft()

    def _yaw_at(self, when):
        """Gyro heading at ``when`` on this clock, interpolated; or None."""
        samples = self._yaws
        if not samples or when < samples[0][0] - 0.15:
            return None
        if when <= samples[0][0]:
            return samples[0][1]
        for (t0, y0), (t1, y1) in zip(samples, list(samples)[1:]):
            if t0 <= when <= t1:
                share = (when - t0) / max(1e-6, t1 - t0)
                return normalise_angle(y0 + share * normalise_angle(y1 - y0))
        return samples[-1][1]

    def _pose_at(self, when):
        """(x, y) at ``when`` on this clock, interpolated; or now."""
        samples = self._poses
        if not samples or when >= samples[-1][0]:
            return self._pose[0], self._pose[1]
        if when <= samples[0][0]:
            return samples[0][1], samples[0][2]
        for (t0, x0, y0), (t1, x1, y1) in zip(samples, list(samples)[1:]):
            if t0 <= when <= t1:
                f = (when - t0) / max(1e-6, t1 - t0)
                return x0 + f * (x1 - x0), y0 + f * (y1 - y0)
        return self._pose[0], self._pose[1]

    def _rate_near(self, when, half=0.15):
        """Turn rate (rad/s, unsigned) around ``when``."""
        before = self._yaw_at(when - half)
        after = self._yaw_at(min(self._clock, when + half))
        if before is None or after is None:
            return float('inf')
        span = min(self._clock, when + half) - (when - half)
        return abs(normalise_angle(after - before)) / max(1e-3, span)

    # ------------------------------------------------------------- marker
    def _take_sighting(self, points, sighting, age):
        """Fold a fresh, steady sighting into ``target``."""
        cfg = self.config
        self._ray = None
        self._ray_board = None
        if (sighting is None or age is None or age > cfg.marker_timeout
                or self._yaw is None):
            return
        when = self._clock - max(0.0, float(age))
        then = self._yaw_at(when)
        if then is None or self._rate_near(when) > cfg.sight_max_rate:
            return
        # The line of sight as it was, in today's body frame: the rover may
        # have turned a little since the frame was taken.
        turned = normalise_angle(then - self._yaw)
        cos_t, sin_t = math.cos(turned), math.sin(turned)
        ox, oy = getattr(sighting, 'origin', (0.0, 0.0))
        origin = (cos_t * ox - sin_t * oy, sin_t * ox + cos_t * oy)
        bearing = normalise_angle(sighting.bearing + turned)
        # The camera sits ahead of the turning centre, so its bearing is not
        # quite the rover's. Where its line of sight meets the board the
        # LiDAR fixes that exactly; without the board, the camera's own
        # bearing is used -- right far away, a few degrees off close up, and
        # re-measured as the rover closes in.
        centre = bearing
        board = find_board(points[:self._n_lidar], origin, bearing,
                           cfg.board_corridor, cfg.board_link,
                           cfg.mount_min_width)
        cos_y, sin_y = math.cos(self._yaw), math.sin(self._yaw)
        if board is not None:
            # On the line of sight at the board's depth -- not the hit point
            # itself, which can sit anywhere across the corridor.
            hit = points[board[1]]
            depth = ((hit[0] - origin[0]) * math.cos(bearing)
                     + (hit[1] - origin[1]) * math.sin(bearing))
            mx = origin[0] + depth * math.cos(bearing)
            my = origin[1] + depth * math.sin(bearing)
            centre = math.atan2(my, mx)
            self._marker_xy = (self._pose[0] + cos_y * mx - sin_y * my,
                               self._pose[1] + sin_y * mx + cos_y * my)
        elif self._marker_xy is not None:
            # No board on this line of sight. Keep the remembered one only
            # if the camera still looks at it.
            dx = self._marker_xy[0] - self._pose[0]
            dy = self._marker_xy[1] - self._pose[1]
            bx = cos_y * dx + sin_y * dy - origin[0]
            by = -sin_y * dx + cos_y * dy - origin[1]
            if abs(normalise_angle(math.atan2(by, bx) - bearing)) \
                    > cfg.board_agreement:
                self._marker_xy = None
        self.target = normalise_angle(self._yaw + centre)
        self.heading_only = False
        self._last_seen = self._clock
        self._look_waited = False
        self._ray = (origin, bearing)
        self._ray_board = board

    def _find_board(self, points, this_scan=True):
        """The board's points (mask over ``points``), or None.

        Along this cycle's line of sight when the marker is in view, else
        along the target heading from the turning centre. ``this_scan``
        says ``points`` is the scan the sighting was matched against, whose
        board is already known.
        """
        cfg = self.config
        if (self._last_seen is None
                or self._clock - self._last_seen > cfg.arrive_memory):
            return None
        if self._ray is not None and this_scan:
            board = self._ray_board
        else:
            origin, bearing = (self._ray if self._ray is not None else
                               ((0.0, 0.0), self._target_bearing()))
            board = find_board(points[:self._n_lidar], origin, bearing,
                               cfg.board_corridor, cfg.board_link,
                               cfg.mount_min_width)
        return None if board is None else board[0]

    def _is_board(self, index):
        return (index is not None and self._board is not None
                and index < len(self._board) and bool(self._board[index]))

    @property
    def marker_in_view(self):
        """True when this cycle's sighting was used."""
        return self._ray is not None

    # ------------------------------------------------------------ helpers
    def _stop(self, state, reason, action='STOP', ahead=float('inf')):
        self.status = reason
        return Decision(0.0, 0.0, state, action, reason, front_distance=ahead)

    def _target_bearing(self):
        return normalise_angle(self.target - self._yaw)

    def _lane(self, points, heading=0.0):
        """Straight-drive lane along ``heading``: room, and what ends it.

        The exact body, plus up to ``lane_clearance`` each side ahead of the
        bucket: none at the bucket, all of it a metre on, because a straight
        drive wanders off its heading by about that much over a metre. Drive
        11 (2026-10-25): with the full 2 cm everywhere, a block 24.8 cm off
        the centre of a leg 17 cm away blocked every move left out of row
        2's 53 cm gap, and the only plan left was 70 deg the wrong way.
        """
        return lane_obstruction(points, self.footprint, heading=heading,
                                limit=self.config.lane_limit,
                                clearance=self.config.lane_clearance)

    def _can_turn(self, points, bearing):
        return (pivot_clearance(points, self.turn_footprint, bearing)
                >= abs(normalise_angle(bearing))
                - self.planner_config.turn_tolerance)

    def _turn_command(self, error):
        """Rate that closes ``error`` without overshooting.

        The planner's profile (proportional, capped by what can be shed
        before the goal) but never below ``_turn_floor``: under it this
        rover does not turn. While the gyro says it is not moving, the
        floor rises (and stays risen for the rest of the run).
        """
        pc = self.planner_config
        cfg = self.config
        if abs(self._rate) < cfg.turn_stuck_rate and self._executed:
            self._stuck_for += self._dt
            if self._stuck_for >= 0.4:
                self._stuck_for = 0.0
                self._turn_floor = min(pc.pivot_speed, self._turn_floor
                                       + cfg.turn_floor_step)
        else:
            self._stuck_for = 0.0
        ceiling = pc.pivot_speed
        if pc.turn_profile:
            ceiling = min(ceiling, math.sqrt(2.0 * pc.turn_decel * abs(error)))
        magnitude = max(self._turn_floor, min(ceiling,
                                              pc.turn_gain * abs(error)))
        return math.copysign(min(pc.pivot_speed, magnitude), error)

    def _turn_arrived(self, error):
        """Done, counting the rotation still in flight."""
        pc = self.planner_config
        if abs(error) <= pc.turn_tolerance:
            return True
        if self._rate * error <= 0.0:
            return False
        return (abs(error) - abs(self._rate) * self.config.turn_lead_time
                <= pc.turn_tolerance)

    def _signature(self, points):
        """Nearest return in each of eight sectors, for the stall test."""
        if points.shape[0] == 0:
            return np.full(8, np.inf)
        angles = np.arctan2(points[:, 1], points[:, 0])
        ranges = np.hypot(points[:, 0], points[:, 1])
        sector = ((angles + math.pi) / (math.pi / 4.0)).astype(int) % 8
        out = np.full(8, np.inf)
        np.minimum.at(out, sector, ranges)
        return out

    def _stalled(self, points):
        """Driving with the scan unchanged for ``stall_time``: stuck."""
        cfg = self.config
        if not self._executed:
            self._motion.clear()
            return False
        # the LiDAR's own returns: remembered hazards move with dead
        # reckoning even when the wheels are stuck
        signature = self._signature(points[:self._n_lidar])
        self._motion.append((self._clock, signature))
        while (len(self._motion) > 1
               and self._clock - self._motion[1][0] >= cfg.stall_time):
            self._motion.popleft()
        then, old = self._motion[0]
        if self._clock - then < cfg.stall_time:
            return False
        usable = np.isfinite(old) & np.isfinite(signature) & (old < 4.0)
        if usable.sum() < 2:
            return False
        return float(np.max(np.abs(signature[usable] - old[usable]))) \
            < cfg.stall_tolerance

    # --------------------------------------------------------- transitions
    def _start_settle(self, after, reason, wait=None):
        self.state = SETTLE
        self._settle_left = self.config.settle_time if wait is None else wait
        self._settle_after = after
        self._settle_clouds = []
        self._motion.clear()
        return self._stop(SETTLE, reason)

    def _start_turn(self, heading, reason, after, points):
        self.state = TURN
        self._turn_goal = normalise_angle(heading)
        self._turn_reason = reason
        self._turn_after = after
        self._turn_elapsed = 0.0
        self._turn_start = self._yaw
        self._stuck_for = 0.0
        self._motion.clear()
        return self._turn(points)

    # ------------------------------------------------------------- states
    def _settle(self, points):
        self._settle_clouds.append((self._yaw, points[:self._n_lidar]))
        hazards = points[self._n_lidar:]
        self._settle_left -= self._dt
        if self._settle_left > 1e-9:
            return self._stop(SETTLE, self.status)
        # Decide on every scan taken while still, not just the last: a
        # corner on the edge of the lane is in one scan and not the next
        # (sim: 1 cm of noise flipped drive-or-sidestep on a block 1.5 cm
        # off the body's path).
        points = self._merged(self._settle_clouds)
        self._n_lidar = points.shape[0]
        if len(hazards):
            points = np.vstack([points, hazards])
        self._board = self._find_board(points, this_scan=False)
        after = self._settle_after
        if after == SEARCH and self.target is None:
            self.state = SEARCH
            return self._search(points)
        if after == SIDESTEP and self._leg is not None:
            self.state = SIDESTEP
            return self._sidestep(points)
        return self._decide(points)

    def _merged(self, clouds):
        """Every point seen while standing still, in today's body frame."""
        out = []
        for yaw, cloud in clouds:
            turn = normalise_angle(yaw - self._yaw)
            cos_t, sin_t = math.cos(turn), math.sin(turn)
            x, y = cloud[:, 0], cloud[:, 1]
            out.append(np.column_stack((cos_t * x - sin_t * y,
                                        sin_t * x + cos_t * y)))
        return np.vstack(out) if out else np.empty((0, 2))

    def _turn(self, points):
        pc = self.planner_config
        self._turn_elapsed += self._dt
        error = normalise_angle(self._turn_goal - self._yaw)
        reason = self._turn_reason
        if self._turn_arrived(error):
            return self._start_settle(self._turn_after, f'{reason}: done')
        if self._turn_elapsed > pc.turn_timeout:
            return self._start_settle(
                None, f'{reason}: gave up {math.degrees(error):+.0f}deg short')
        if (self._executed
                and self._turn_elapsed >= self.config.turn_stall_time
                and abs(normalise_angle(self._yaw - self._turn_start))
                < math.radians(1.0)):
            return self._start_settle(
                None, f'{reason}: not turning, {math.degrees(error):+.0f}deg '
                      f'to go')
        if not self._can_turn(points, error):
            return self._start_settle(
                None, f'{reason}: a corner would hit with '
                      f'{math.degrees(error):+.0f}deg to go')
        angular = self._turn_command(error)
        self.status = f'{reason}: {math.degrees(error):+.0f}deg to go'
        return Decision(0.0, angular, TURN,
                        'TURN_LEFT' if angular > 0.0 else 'TURN_RIGHT',
                        self.status, turn_remaining=error)

    def _decide(self, points):
        """From a still scan: face the target, drive, sidestep or arrive."""
        cfg = self.config
        if self.target is None:
            self.state = SEARCH
            return self._search(points)
        bearing = self._target_bearing()
        if cfg.grid_path and abs(bearing) > cfg.align_tolerance and self._leg is None:
            # Plan from the way it faces: turning back to the heading first
            # undid each path leg and, near what it had just gone round, was
            # refused -- 'a corner would hit', backing off, boxed in (grid1).
            # The path aims at the heading itself; None = straight along it.
            lane0, _ = self._lane(points, bearing)
            leg = self._plan_path(points, bearing, lane0)
            if leg is not None:
                self._leg = leg
                return self._start_turn(
                    leg.heading, f'path: leg {math.degrees(normalise_angle(leg.heading - self.target)):+.0f}deg '
                                 f'for {leg.length:.2f}m', SIDESTEP, points)
        if abs(bearing) <= cfg.align_tolerance:
            self._aligns = 0
        elif self._aligns < 3 and self._can_turn(points, bearing):
            # A few tries: a turn can stop a few degrees short. After that
            # the residual is accepted rather than hunted.
            self._aligns += 1
            return self._start_turn(
                self.target, f'facing {self._goal_name()} '
                             f'({math.degrees(bearing):+.0f}deg)',
                None, points)
        facing = abs(bearing) <= cfg.drive_tolerance
        if facing and self._memory_failed(points):
            if not self._look_waited:
                self._look_waited = True
                return self._start_settle(
                    None, 'facing the remembered marker heading: looking',
                    wait=cfg.relook_wait)
            return self._start_look(points)
        # Not turning, so it drives the way it points: judge that lane, not
        # the one along the target a degree or two off it.
        ahead, hit = self._lane(points)
        if facing and self._is_board(hit):
            if ahead <= cfg.arrive_gap:
                return self._arrive(points, ahead)
            return self._start_drive(points, 'the marker board is ahead')
        if (facing and not self._blocked_ahead
                and ahead >= cfg.stop_distance + cfg.go_margin):
            return self._start_drive(points, f'{ahead:.2f}m clear ahead')
        lane, _ = self._lane(points, bearing)
        if self._blocked_ahead:
            lane = 0.0
        self._blocked_ahead = False
        leg = self._plan_path(points, bearing, lane) if cfg.grid_path else None
        if leg is not None:
            self._leg = leg
            return self._start_turn(
                leg.heading, f'path: leg {math.degrees(normalise_angle(leg.heading - self.target)):+.0f}deg '
                             f'for {leg.length:.2f}m', SIDESTEP, points)
        leg = self._plan_sidestep(points, bearing, lane)
        if leg is not None:
            self._leg = leg
            side = 'left' if normalise_angle(leg.heading - self.target) > 0 \
                else 'right'
            return self._start_turn(
                leg.heading, f'sidestep {math.degrees(leg.alpha):.0f}deg '
                             f'{side} for {leg.length:.2f}m',
                SIDESTEP, points)
        return self._no_way_forward(points, bearing, lane)

    def _start_drive(self, points, reason):
        self.state = DRIVE
        self._aligns = 0
        self._motion.clear()
        self.status = reason
        return self._drive(points)

    def _drive(self, points):
        cfg = self.config
        pc = self.planner_config
        bearing = self._target_bearing()
        steering = cfg.drive_steer_gain > 0
        if abs(bearing) > (cfg.steer_tolerance if steering else cfg.drive_tolerance):
            return self._start_settle(
                None, f'marker heading {math.degrees(bearing):+.0f}deg off: '
                      f'stopping to turn')
        # The same lane the decision to drive was made on: the exact body
        # here let it roll past a corner the decision had seen 2 mm off.
        lane, hit = self._lane(points)
        board = self._is_board(hit)
        if board and lane <= cfg.arrive_gap:
            return self._arrive(points, lane)
        if not board and lane < cfg.stop_distance:
            return self._start_settle(
                None, f'obstacle {lane:.2f}m ahead: stopping to plan')
        if self._stalled(points):
            self._blocked_ahead = True
            return self._start_settle(None, 'not moving: treating the way '
                                            'ahead as blocked')
        if not self.marker_in_view and self._memory_failed(points):
            # Drive 13: 15 s driving on a remembered heading 90 deg off,
            # the marker beside it the whole time.
            return self._start_settle(None, 'the marker should be ahead and '
                                            'is not: stopping to look')
        self._backups = 0
        self._wiggles = 0
        what = 'marker board' if board else 'clear'
        self.status = (f'driving at {self._goal_name()}, {what} {lane:.2f}m '
                       f'ahead' + ('' if self.marker_in_view else
                                   ' (marker out of view)'))
        return Decision(pc.forward_speed, self._steer(bearing), DRIVE, 'FORWARD', self.status,
                        front_distance=lane)

    def _steer(self, error):
        cfg = self.config
        if cfg.drive_steer_gain <= 0:
            return 0.0
        return max(-cfg.steer_max, min(cfg.steer_max, cfg.drive_steer_gain * error))

    def _sidestep(self, points):
        cfg = self.config
        pc = self.planner_config
        leg = self._leg
        off = normalise_angle(leg.heading - self._yaw)
        if abs(off) > max(cfg.sidestep_tolerance, cfg.steer_tolerance if cfg.drive_steer_gain > 0 else 0.0):
            return self._start_turn(leg.heading, 'back onto the sidestep '
                                                 'heading', SIDESTEP, points)
        bearing = self._target_bearing()
        lane, hit = self._lane(points, bearing)
        remaining = leg.lane0 - leg.driven * math.cos(leg.alpha)
        if (leg.driven >= cfg.min_leg
                and self._rejoins(lane, hit, remaining)
                and self._can_turn(points, bearing)):
            self._leg = None
            return self._start_turn(
                self.target, f'past it after {leg.driven:.2f}m: back to the '
                             f'marker heading', None, points)
        if getattr(leg, 'tight', False):
            ahead = free_distance(points, self.tight_footprint, limit=3.0)
            hit = None
        else:
            ahead, hit = self._lane(points)
        if ahead < cfg.leg_clearance:
            if leg.driven < 0.10 and hit is not None and cfg.grid_path:
                # refused at once: the path's circle fits where the body does
                # not -- block that spot for the planner a while, or it plans
                # the same leg again (map1: the same leg ten times)
                c, s_ = math.cos(self._yaw), math.sin(self._yaw)
                hx, hy = points[hit]
                self._refused.append((self._clock, self._pose[0] + c * hx - s_ * hy,
                                      self._pose[1] + s_ * hx + c * hy, self._yaw))
            self._leg = None
            return self._start_settle(None, f'sidestep blocked {ahead:.2f}m '
                                            f'ahead: planning again')
        if leg.driven > leg.length + cfg.leg_overrun:
            self._leg = None
            return self._start_settle(None, 'sidestep ran long without '
                                            'getting past: planning again')
        if self._stalled(points):
            self._leg = None
            self._blocked_ahead = True
            return self._start_settle(None, 'not moving on the sidestep: '
                                            'planning again')
        if self._odometry is not None and cfg.measured_legs:
            # what it really drove along the leg (2026-11-06: 0.069 m/s real
            # for 0.12 commanded)
            leg.driven += (self._moved[0] * math.cos(leg.heading)
                           + self._moved[1] * math.sin(leg.heading))
        elif self._executed:
            leg.driven += pc.forward_speed * cfg.speed_scale * self._dt
        if leg.driven > 0.10:
            self._backups = 0
        needs = max(cfg.stop_distance + cfg.go_margin,
                    remaining + cfg.pass_through)
        self.status = (f'sidestep {leg.driven:.2f}/{leg.length:.2f}m, marker '
                       f'lane {lane:.2f}m (needs {needs:.2f})')
        return Decision(pc.forward_speed, self._steer(off), SIDESTEP, 'FORWARD',
                        self.status, front_distance=ahead)

    def _backup(self, points):
        cfg = self.config
        pc = self.planner_config
        rear = free_distance(points, self.footprint, reverse=True,
                             limit=cfg.lane_limit)
        if self._backup_left <= 0.0 or rear < 0.05:
            return self._start_settle(None, 'backed off: planning again')
        if self._executed:
            self._backup_left -= pc.reverse_speed * self._dt
        self.status = (f'{getattr(self, "_backup_why", "no way forward")}: backing off, '
                       f'{max(0.0, self._backup_left):.2f}m to go')
        return Decision(-pc.reverse_speed, 0.0, BACKUP, 'REVERSE',
                        self.status, front_distance=rear)

    def _arrive(self, points, lane):
        """At the board: turn to face the marker squarely, then hold.

        Arriving while driving can leave it up to drive_tolerance off; the
        operator wants the front facing the marker when it stops.
        """
        cfg = self.config
        bearing = self._target_bearing()
        if (abs(bearing) > cfg.align_tolerance
                and self._face_tries < cfg.face_turns
                and self._can_turn(points, bearing)):
            self._face_tries += 1
            return self._start_turn(
                self.target, f'at the marker: turning '
                             f'{math.degrees(bearing):+.0f}deg to face it',
                None, points)
        self.state = ARRIVED
        self._leg = None
        return self._stop(ARRIVED, f'arrived: marker board {lane:.2f}m from '
                                   f'the bucket, facing it '
                                   f'({math.degrees(bearing):+.0f}deg)',
                          ahead=lane)

    def _arrived(self, points):
        return self._stop(ARRIVED, self.status)

    def _memory_failed(self, points):
        """Facing the remembered marker, long unseen, and no board there."""
        cfg = self.config
        if (self._last_seen is None or self._clock < self._relook_quiet_until
                or self._clock - self._last_seen < cfg.relook_after):
            return False
        # The camera loses the marker close up; if the LiDAR sees a board
        # along the remembered heading close by, the memory is fine.
        board = find_board(points[:self._n_lidar], (0.0, 0.0),
                           self._target_bearing(),
                           cfg.board_corridor, cfg.board_link,
                           cfg.mount_min_width)
        if board is None:
            return True
        hit = points[board[1]]
        return math.hypot(hit[0], hit[1]) > 1.0

    def _start_look(self, points):
        self.state = LOOK
        self._look_goal = None
        self._look_turned = 0.0
        self._look_dwell = 0.0
        self._look_waited = False
        return self._look(points)

    def _look(self, points):
        """Turn round on the spot until the camera finds the marker again."""
        cfg = self.config
        if self._ray is not None:
            self._relook_quiet_until = self._clock + cfg.relook_quiet
            return self._start_settle(None, 'marker found again')
        if self._look_goal is None:
            if self._look_dwell > 0.0:
                self._look_dwell -= self._dt
                turned = math.degrees(self._look_turned)
                return self._stop(LOOK, f'looking for the marker '
                                        f'({turned:.0f}deg turned)',
                                  action='LOOK')
            if self._look_turned >= 2.0 * math.pi - 0.5 * cfg.relook_step:
                self._relook_quiet_until = self._clock + cfg.relook_quiet
                return self._start_settle(None, 'looked all round, no '
                                                'marker: going on memory')
            step = self._look_side * cfg.relook_step
            if not self._can_turn(points, step):
                if self._can_turn(points, -step):
                    self._look_side = -self._look_side
                    step = -step
                else:
                    self._relook_quiet_until = (self._clock
                                                + cfg.relook_quiet)
                    return self._start_settle(None, 'no room to look '
                                                    'round: going on memory')
            self._look_goal = normalise_angle(self._yaw + step)
            self._look_from = self._yaw
            self._look_elapsed = 0.0
            self._stuck_for = 0.0
        self._look_elapsed += self._dt
        error = normalise_angle(self._look_goal - self._yaw)
        if (self._turn_arrived(error)
                or self._look_elapsed > cfg.step_timeout
                or not self._can_turn(points, error)):
            self._look_turned += abs(normalise_angle(self._yaw
                                                     - self._look_from))
            self._look_goal = None
            self._look_dwell = cfg.search_dwell
            return self._stop(LOOK, 'look step done', action='LOOK')
        angular = self._turn_command(error)
        self.status = (f'looking for the marker: turning '
                       f'{"left" if angular > 0 else "right"}')
        return Decision(0.0, angular, LOOK,
                        'LOOK_LEFT' if angular > 0.0 else 'LOOK_RIGHT',
                        self.status)

    def _search(self, points):
        """Step round on the spot, looking after each step. First time only."""
        cfg = self.config
        if self.target is not None:
            return self._start_settle(None, 'marker found: the search is '
                                            'over')
        if self._search_rest > 0.0:
            self._search_rest -= self._dt
            return self._stop(SEARCH, f'search: full turn, no marker; again '
                                      f'in {max(0.0, self._search_rest):.1f}s')
        if self._search_goal is None:
            if cfg.skip_search and cfg.search_then_heading:
                return self._head_for_fallback('no search (skip_search)')
            if self._search_dwell > 0.0:
                self._search_dwell -= self._dt
                turned = math.degrees(self._search_turned)
                return self._stop(SEARCH, f'search: looking ({turned:.0f}deg '
                                          f'turned)', action='LOOK')
            if self._search_turned >= 2.0 * math.pi:
                if cfg.search_then_heading:
                    return self._head_for_fallback('search: full turn, no '
                                                   'marker')
                self._search_turned = 0.0
                self._search_rest = cfg.search_rest
                return self._stop(SEARCH, 'search: full turn, no marker')
            step = self._search_side * cfg.search_step
            if not self._can_turn(points, step):
                if self._can_turn(points, -step):
                    self._search_side = -self._search_side
                    step = -step
                elif cfg.search_then_heading:
                    return self._head_for_fallback('search: no room to turn')
                else:
                    return self._stop(SEARCH, 'search: a corner would hit '
                                              'turning either way')
            self._search_goal = normalise_angle(self._yaw + step)
            self._search_elapsed = 0.0
            self._stuck_for = 0.0
        self._search_elapsed += self._dt
        error = normalise_angle(self._search_goal - self._yaw)
        if (self._turn_arrived(error)
                or self._search_elapsed > cfg.step_timeout
                or not self._can_turn(points, error)):
            self._search_goal = None
            self._search_dwell = cfg.search_dwell
            return self._stop(SEARCH, 'search: step done, looking',
                              action='LOOK')
        angular = self._turn_command(error)
        self.status = (f'search: turning {"left" if angular > 0 else "right"}'
                       f', {math.degrees(self._search_turned):.0f}deg so far')
        return Decision(0.0, angular, SEARCH,
                        'SEARCH_LEFT' if angular > 0.0 else 'SEARCH_RIGHT',
                        self.status)

    def _head_for_fallback(self, why):
        """No marker: take the fallback gyro heading as the target."""
        self.target = normalise_angle(self.config.fallback_heading)
        self.heading_only = True
        self._search_goal = None
        return self._start_settle(
            None, f'{why}: heading for gyro '
                  f'{math.degrees(self.target):+.0f}deg until the marker is '
                  f'seen')

    def _goal_name(self):
        if self.heading_only:
            return f'gyro {math.degrees(self.target):+.0f}deg'
        return 'the marker heading'

    # ------------------------------------------------------------ planning
    def _rejoins(self, lane, hit, remaining):
        """Is a target lane of ``lane`` past an obstacle ``remaining`` ahead?

        Past it when the lane reaches ``pass_through`` beyond the obstacle's
        face, or is long anyway, or ends at the marker's board.
        """
        cfg = self.config
        if self._is_board(hit) or lane >= cfg.rejoin_reach:
            return True
        return lane >= max(cfg.stop_distance + cfg.go_margin,
                           remaining + cfg.pass_through)

    def _plan_path(self, points, bearing, lane0):
        """The first leg of a grid A* path (grid_path.py) round what blocks:
        several legs where one sidestep cannot get past (a slalom). Each leg
        is driven as a sidestep (its turn, lane and 'past it' checks); at its
        end the seek plans again. None: no path, or a first leg the body's
        own checks refuse -- then the sidestep planner as before."""
        from rover_obstacle_avoidance.grid_path import plan
        cfg = self.config
        pc = self.planner_config
        # spots where a leg was refused lately: a 50 cm wall across the
        # heading it was refused on, for grid_refused_s
        self._refused = [r for r in self._refused if self._clock - r[0] < cfg.grid_refused_s]
        extra = []
        c, s_ = math.cos(self._yaw), math.sin(self._yaw)
        for _, wx, wy, hyaw in self._refused:
            for k in np.linspace(-0.25, 0.25, 11):
                px_ = wx - math.sin(hyaw) * k - self._pose[0]
                py_ = wy + math.cos(hyaw) * k - self._pose[1]
                extra.append((c * px_ + s_ * py_, -s_ * px_ + c * py_))
        if extra:
            points = np.vstack([points, np.array(extra)])
        if cfg.grid_oriented:
            return self._plan_oriented(points, bearing, lane0)
        way = plan(points, bearing, radius=pc.width / 2.0 + pc.margin, goal=cfg.grid_goal,
                   left_cost=cfg.left_cost)
        if not way:
            return None
        # for the map (map_view): the path in the start frame, as planned
        c, s_ = math.cos(self._yaw), math.sin(self._yaw)
        self.path_world = [(self._pose[0], self._pose[1])] + [
            (self._pose[0] + c * a - s_ * b, self._pose[1] + s_ * a + c * b) for a, b in way]
        x, y = way[0]
        heading = math.atan2(y, x)
        if abs(normalise_angle(heading - bearing)) < math.radians(5):
            return None                    # straight along the heading: face it and drive
        if abs(normalise_angle(heading - bearing)) > math.radians(100):
            return None                    # not a way round, a way back (mission4: +150 deg, then boxed in)
        if not self._can_turn(points, heading):
            return None
        reach, _ = self._lane(points, heading)
        length = min(math.hypot(x, y), cfg.grid_leg_max, reach - cfg.leg_clearance)
        if length < 0.10:
            return None
        return _Leg(normalise_angle(self._yaw + heading), length,
                    abs(normalise_angle(heading - bearing)), lane0, 0.0)

    def _plan_oriented(self, points, bearing, lane0):
        """First leg of grid_path.plan_oriented -- the rover's real shape and
        heading -- as a leg: the turn to its heading, then its straight run."""
        from rover_obstacle_avoidance.grid_path import plan_oriented
        cfg = self.config
        pc = self.planner_config
        fp = self.footprint
        way = plan_oriented(points, bearing, fp.front, fp.rear, fp.half_width,
                            margin=pc.margin, turn_margin=max(cfg.turn_margin, 0.0)
                            if cfg.turn_margin >= 0 else pc.margin, goal=cfg.grid_goal)
        if not way:
            return None
        turn, length = way[0]
        # for the map: the legs in the start frame
        x, y, yaw = self._pose[0], self._pose[1], self._yaw
        self.path_world = [(x, y)]
        for t, l in way:
            yaw += t
            x, y = x + l * math.cos(yaw), y + l * math.sin(yaw)
            self.path_world.append((x, y))
        if not self._can_turn(points, turn):
            return None
        reach = free_distance(points, self.tight_footprint, heading=turn, limit=3.0)
        length = min(length, cfg.grid_leg_max, reach - cfg.leg_clearance)
        if length < 0.05:
            return None
        leg = _Leg(normalise_angle(self._yaw + turn), length,
                   abs(normalise_angle(turn - bearing)), lane0, 0.0)
        leg.tight = True                   # driven against the planner's hard limit
        return leg

    def _plan_sidestep(self, points, bearing, lane0):
        """Cheapest "turn alpha, drive L, turn back" past what blocks.

        ``bearing`` is the target's body bearing and ``lane0`` the target
        lane from here. Every candidate is checked with the exact body: the
        turn out, the leg, the turn back, and the target lane at the end.
        Cost is the leg, plus ``sidestep_angle_cost`` per radian, plus
        ``sidestep_short_lane_cost`` per metre the lane after turning back
        falls short of ``sidestep_wanted_lane``.
        """
        cfg = self.config
        tolerance = self.planner_config.turn_tolerance
        best = None
        marker = self._marker_body()
        angles = np.arange(cfg.sidestep_min_angle,
                           cfg.sidestep_max_angle + 1e-6, _ANGLE_STEP)
        for alpha in angles:
            if best is not None and (_LEG_STEP + cfg.sidestep_angle_cost
                                     * alpha) >= best.cost:
                break
            for side in (-1.0, 1.0):                 # right first: the operator's preference
                heading = normalise_angle(bearing + side * alpha)
                if not self._can_turn(points, heading):
                    continue
                reach, _ = self._lane(points, heading)
                longest = min(cfg.sidestep_max_leg, reach - cfg.leg_clearance)
                cos_h, sin_h = math.cos(heading), math.sin(heading)
                back = normalise_angle(bearing - heading)
                for length in np.arange(_LEG_STEP, longest + 1e-6, _LEG_STEP):
                    floor = (length + cfg.sidestep_angle_cost * alpha) * (cfg.left_cost if side > 0 else 1.0)
                    if best is not None and floor >= best.cost:
                        break
                    if marker is not None:
                        # The board's bearing from the end of the leg.
                        back = normalise_angle(math.atan2(
                            marker[1] - length * sin_h,
                            marker[0] - length * cos_h) - heading)
                    # The scan as seen from the end of the leg, facing along
                    # the leg.
                    shifted = points - (length * cos_h, length * sin_h)
                    local = np.column_stack(
                        (shifted[:, 0] * cos_h + shifted[:, 1] * sin_h,
                         -shifted[:, 0] * sin_h + shifted[:, 1] * cos_h))
                    lane, hit = self._lane(local, back)
                    remaining = lane0 - length * math.cos(alpha)
                    if not self._rejoins(lane, hit, remaining):
                        continue
                    short = (0.0 if self._is_board(hit) else
                             max(0.0, cfg.sidestep_wanted_lane - lane))
                    cost = floor + cfg.sidestep_short_lane_cost * short
                    if best is not None and cost >= best.cost:
                        continue
                    room = min(self._side_room(points, heading, length),
                               self._side_room(local, back, min(lane, 0.8)))
                    cost += cfg.sidestep_snug_cost * max(
                        0.0, 1.0 - room / cfg.sidestep_comfort)
                    if best is not None and cost >= best.cost:
                        continue
                    if (pivot_clearance(local, self.turn_footprint, back)
                            < abs(back) - tolerance):
                        continue
                    best = _Leg(normalise_angle(self._yaw + heading), length,
                                alpha, lane0, cost)
        return best

    def _side_room(self, points, heading, length):
        """Least gap beside the body over a straight move of ``length``.

        Everything alongside the swept strip, from the back at the start to
        the bucket at the end, by how far it is off the side; what is
        straight ahead of the body is the lane's business, not this.
        """
        fp = self.footprint
        cos_h, sin_h = math.cos(heading), math.sin(heading)
        along = points[:, 0] * cos_h + points[:, 1] * sin_h
        lateral = np.abs(-points[:, 0] * sin_h + points[:, 1] * cos_h)
        beside = ((along >= -fp.rear) & (along <= fp.front + length)
                  & (lateral > fp.half_width))
        if not beside.any():
            return float('inf')
        return float(np.min(lateral[beside])) - fp.half_width

    def _marker_body(self):
        """The remembered board in today's body frame, or None."""
        if self._marker_xy is None:
            return None
        dx = self._marker_xy[0] - self._pose[0]
        dy = self._marker_xy[1] - self._pose[1]
        cos_y, sin_y = math.cos(self._yaw), math.sin(self._yaw)
        return (cos_y * dx + sin_y * dy, -sin_y * dx + cos_y * dy)

    def _no_way_forward(self, points, bearing, lane0):
        """No sidestep fits: head for the most open way, else back off."""
        cfg = self.config
        if cfg.grid_oriented:
            # the oriented planner found no way: no blind 'most open way' or
            # wiggle (ori4: 'most open way' was straight at the low rock the
            # camera had just stopped it for) -- back off if behind is known
            # free, else wait and look again
            open_bearing, reach = 0.0, 0.0
        else:
            open_bearing, reach = nearest_open_heading(
                points, self.footprint, preferred=bearing,
                needed=cfg.fallback_reach, limit=cfg.sidestep_max_leg)
        if (reach >= cfg.leg_clearance + 0.10
                and self._can_turn(points, open_bearing)):
            alpha = abs(normalise_angle(open_bearing - bearing))
            self._leg = _Leg(normalise_angle(self._yaw + open_bearing),
                             reach - cfg.leg_clearance, alpha, lane0,
                             float('inf'))
            way = math.degrees(open_bearing)
            return self._start_turn(
                self._leg.heading, f'no sidestep fits: heading for the most '
                                   f'open way ({way:+.0f}deg, {reach:.2f}m)',
                SIDESTEP, points)
        wiggle = None if cfg.grid_oriented else self._wiggle(points, bearing, lane0)
        if wiggle is not None:
            return wiggle
        rear = free_distance(points, self.footprint, reverse=True,
                             limit=cfg.lane_limit)
        if (self._backups < cfg.max_backups
                and rear >= cfg.backup_distance + cfg.backup_spare):
            self._backups += 1
            self._backup_left = cfg.backup_distance
            self._backup_why = 'no way forward'
            self.state = BACKUP
            return self._backup(points)
        cfg_forget = cfg.boxed_forget
        if cfg_forget > 0:
            since = getattr(self, '_boxed_since', None)
            if since is None or self._clock - since > 2 * cfg_forget:
                self._boxed_since = since = self._clock   # a new spell of waiting
            elif self._clock - since >= cfg_forget:
                # Waited long enough: what is remembered may be stale or false
                # (sun3, sun5-8: boxed in for good). Start the memory afresh --
                # what is really there is seen again within ~2 frames -- and
                # allow backing off again.
                # only what the camera sees again: ahead (beside and behind
                # stay -- it reversed into a forgotten low rock, 2026-12-09)
                self.hazards.forget_ahead((self._pose[0], self._pose[1], self._yaw),
                                          math.radians(42.0))
                self._backups = 0
                self._boxed_since = None
                # ...and hold still while the camera looks again: what only it
                # sees (a low rock under the LiDAR's plane) comes back after
                # ~2 confirmed frames; deciding at once drove into it (fuse1)
                return self._start_settle(None, 'boxed in: forgetting the remembered '
                                                'hazards, looking again',
                                          wait=cfg.boxed_relook)
        return self._start_settle(None, 'boxed in: waiting for room')

    def _wiggle(self, points, bearing, lane0):
        """Wedged: turn as far as fits and drive a short leg out.

        Nothing else fits -- no turn to the target, no sidestep, no open
        heading -- typically the body parallel to a wall a few centimetres
        off, where a pivot swings a corner into it. A small turn still fits
        (the rear corner swings in later than the front one), and a leg
        driven at that angle takes the body away from the wall, after which
        the turn fits. Towards the target first. None if no wiggle fits.
        """
        cfg = self.config
        if not cfg.wiggle or self._wiggles >= cfg.max_wiggles:
            return None
        first = 1.0 if bearing >= 0.0 else -1.0
        for side in (first, -first):
            room = pivot_clearance(points, self.turn_footprint,
                                   side * cfg.wiggle_max_angle)
            angle = room - self.planner_config.turn_tolerance
            if angle < cfg.wiggle_min_angle:
                continue
            ahead, _ = self._lane(points, side * angle)
            length = min(cfg.wiggle_leg, ahead - cfg.leg_clearance)
            if length < 0.10:
                continue
            self._wiggles += 1
            alpha = abs(normalise_angle(side * angle - bearing))
            self._leg = _Leg(normalise_angle(self._yaw + side * angle),
                             length, alpha, lane0, float('inf'))
            return self._start_turn(
                self._leg.heading,
                f'wedged: turning {math.degrees(side * angle):+.0f}deg (as '
                f'far as fits) to drive {length:.2f}m out', SIDESTEP, points)
        return None
