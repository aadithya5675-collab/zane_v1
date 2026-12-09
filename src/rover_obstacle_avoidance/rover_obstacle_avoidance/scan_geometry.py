"""Turn a LaserScan into obstacle points, and find the openings between them.

Pure and hardware-free so the reasoning can be replayed against recorded
scans without a rover or a ROS graph.

Two things about this sensor drive the design:

*A beam that returns nothing has proved its ray is clear.* On this RPLIDAR
roughly a third of beams come back non-finite even in Sensitivity mode, and
reading those as unknown-and-therefore-blocked leaves the rover convinced it
is walled in on open floor. Missing returns are dropped, not feared.

*The rover can see its own body.* The LiDAR sits at the centre of a 55x50 cm
deck, so mounting posts and battery corners are inside the footprint and come
back as obstacles welded to the rover. Those are filtered geometrically, by
the footprint, rather than by a hand-written angle mask, because a mask goes
stale the moment anything on the deck is moved.

Gap analysis here answers "is there an opening, and is it wide enough" from
the chord between the obstacles that bound it. That is a candidate generator:
the authoritative test is always sweeping the full footprint along the
trajectory, which :mod:`local_planner` does.
"""
import math

import numpy as np

from rover_obstacle_avoidance.rover_geometry import normalise_angle


class Gap:
    """An angular opening bounded by two obstacle returns.

    ``width`` is the *aperture*: how much room there is across the opening,
    measured perpendicular to the direction the rover would drive through it.
    That is not the same as the straight-line chord between the two shoulders,
    and the difference is not academic. Two returns at nearly the same bearing
    but very different ranges -- the near edge of a table and the far wall
    behind it -- are metres apart, so the chord calls them a wide opening,
    while the space between them lies along the line of sight and the rover
    would drive straight into the near one. Projecting onto the perpendicular
    collapses that case to nothing, which is the truth.

    The angular span is no use on its own either: ten degrees is a doorway at
    3 m and a crack at 0.3 m.
    """

    def __init__(self, right_angle, left_angle, right_point, left_point,
                 width, depth, chord=None):
        self.right_angle = float(right_angle)
        self.left_angle = float(left_angle)
        self.right_point = right_point
        self.left_point = left_point
        self.width = float(width)
        self.depth = float(depth)
        #: Raw distance between the shoulders, kept for diagnostics.
        self.chord = float(width if chord is None else chord)

    @property
    def angular_span(self):
        """Angular width of the opening, measured anticlockwise.

        Always the anticlockwise sweep from the right shoulder to the left
        one, never the shorter of the two arcs. The distinction decides
        correctness: obstacles are paired in ascending bearing, so the free
        arc is by construction the one that runs anticlockwise between them.
        Taking the short way instead makes the pair that wraps past the scan's
        seam -- the two ends of a wall right across the rover's path -- report
        the opening as lying straight ahead, through the wall.
        """
        return (self.left_angle - self.right_angle) % (2.0 * math.pi)

    @property
    def centre_angle(self):
        """Bearing of the middle of the opening, wrap-safe."""
        return normalise_angle(self.right_angle + self.angular_span / 2.0)

    def admits(self, required_width):
        """Report whether the aperture admits a body ``required_width`` wide."""
        return self.width >= required_width

    def __repr__(self):
        return (f'Gap(centre={math.degrees(self.centre_angle):.1f}deg, '
                f'width={self.width:.2f}m, chord={self.chord:.2f}m, '
                f'depth={self.depth:.2f}m)')


def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max,
                   yaw_offset=0.0):
    """Convert raw scan ranges to an (N, 2) array of points in the body frame.

    Non-finite beams and beams outside the sensor's declared window are
    dropped. ``yaw_offset`` rotates the laser's zero onto the rover's forward
    axis; this LiDAR is mounted facing backwards, so the rover runs it at pi.
    """
    values = np.asarray(ranges, dtype=float)
    if values.size == 0:
        return np.empty((0, 2), dtype=float)
    index = np.arange(values.size, dtype=float)
    angles = angle_min + index * angle_increment + yaw_offset
    good = (np.isfinite(values) & (values > max(range_min, 0.0))
            & (values < range_max))
    values = values[good]
    angles = angles[good]
    return np.column_stack((values * np.cos(angles), values * np.sin(angles)))


def drop_self_returns(points, footprint, extra=0.02):
    """Remove returns from the rover's own structure.

    Anything inside the body rectangle cannot be an obstacle the rover could
    drive into -- it is already carrying it. ``extra`` widens the rectangle
    slightly so a post sitting flush with the deck edge is caught too.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if points.size == 0:
        return points
    inside = ((points[:, 0] <= footprint.front + extra)
              & (points[:, 0] >= -footprint.rear - extra)
              & (np.abs(points[:, 1]) <= footprint.half_width + extra))
    return points[~inside]


def _grid_buckets(points, cell):
    """Hash ``points`` into square cells ``cell`` wide: {(i, j): [index]}."""
    keys = np.floor(points / cell).astype(np.int64)
    buckets = {}
    for index, key in enumerate(map(tuple, keys.tolist())):
        buckets.setdefault(key, []).append(index)
    return buckets


def _count_within(buckets, cloud, px, py, cell, radius_sq, skip, enough):
    """Count points of ``cloud`` within the radius of (px, py), up to enough."""
    cx, cy = int(math.floor(px / cell)), int(math.floor(py / cell))
    found = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for other in buckets.get((cx + dx, cy + dy), ()):
                if other == skip:
                    continue
                ox, oy = cloud[other]
                if (ox - px) * (ox - px) + (oy - py) * (oy - py) <= radius_sq:
                    found += 1
                    if found >= enough:
                        return found
    return found


def despeckle(points, radius=0.12, min_neighbours=1, protect_within=1.0,
              method='grid'):
    """Drop isolated far returns, which on this sensor are usually noise.

    Beams diverge with distance, so a lone return at 6 m is far more likely to
    be a glancing reflection than a real object, while a lone return at 0.6 m
    may be a chair leg the rover is about to hit. Points closer than
    ``protect_within`` are therefore kept regardless: dropping a real near
    obstacle is a collision, dropping a real far one only costs a re-plan.

    ``method`` only changes how neighbours are counted; both give identical
    results. ``'matrix'`` is the original all-pairs distance matrix, N x N
    every scan. ``'grid'`` hashes the points into cells one ``radius`` wide,
    so each point is compared only with its own and the eight adjacent
    cells, and protected near points are never tested at all.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    count = points.shape[0]
    if count <= min_neighbours:
        return points
    ranges = np.hypot(points[:, 0], points[:, 1])
    near = ranges <= protect_within
    if method == 'matrix':
        deltas = points[:, None, :] - points[None, :, :]
        dists = np.hypot(deltas[:, :, 0], deltas[:, :, 1])
        np.fill_diagonal(dists, np.inf)
        neighbours = (dists <= radius).sum(axis=1)
        return points[near | (neighbours >= min_neighbours)]
    if method != 'grid':
        raise ValueError(f'unknown despeckle method: {method!r}')
    keep = near.copy()
    candidates = np.nonzero(~near)[0]
    if candidates.size == 0 or radius <= 0.0:
        return points[keep]
    buckets = _grid_buckets(points, radius)
    cloud = points.tolist()
    radius_sq = radius * radius
    for index in candidates.tolist():
        px, py = cloud[index]
        keep[index] = _count_within(buckets, cloud, px, py, radius, radius_sq,
                                    index, min_neighbours) >= min_neighbours
    return points[keep]


class ScanFilter:
    """Require a far return to persist across two consecutive scans.

    A glint or a speck of dust shows up in one scan and is gone the next; a
    rock is in both. Points within ``protect_within`` pass immediately,
    whatever the history says, because a near obstacle seen once is worth
    stopping for. A far point survives only if the previous scan had a
    return within ``radius`` of it, after rotating the previous scan by
    however far the body turned in between.

    The first scan, and the first after :meth:`reset`, passes unfiltered:
    with no history there is nothing to confirm against, and refusing
    everything would blind the rover for a cycle at start-up.
    """

    def __init__(self, radius=0.15, protect_within=1.0):
        self.radius = float(radius)
        self.protect_within = float(protect_within)
        self._previous = None

    def reset(self):
        """Forget the history, e.g. after a scan dropout."""
        self._previous = None

    def apply(self, points, rotation=0.0):
        """Filter ``points``; ``rotation`` is the body yaw change since the
        previous scan, positive left."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        previous = self._previous
        self._previous = points
        if previous is None or points.shape[0] == 0:
            return points
        near = np.hypot(points[:, 0], points[:, 1]) <= self.protect_within
        if previous.shape[0] == 0:
            return points[near]
        # The body turned by +rotation, so the previous scan's points sit at
        # -rotation in the current body frame.
        c, s = math.cos(rotation), math.sin(rotation)
        prev = np.column_stack((c * previous[:, 0] + s * previous[:, 1],
                                -s * previous[:, 0] + c * previous[:, 1]))
        keep = near.copy()
        far_idx = np.nonzero(~near)[0]
        if far_idx.size:
            buckets = _grid_buckets(prev, self.radius)
            cloud = prev.tolist()
            radius_sq = self.radius * self.radius
            for slot in far_idx.tolist():
                px, py = points[slot]
                keep[slot] = _count_within(buckets, cloud, px, py, self.radius,
                                           radius_sq, -1, 1) >= 1
        return points[keep]


def prepare_scan(ranges, angle_min, angle_increment, range_min, range_max,
                 footprint, yaw_offset=0.0, max_range=None, despeckle_radius=0.12,
                 protect_within=1.0, despeckle_method='grid', scan_filter=None,
                 rotation=0.0, self_extra=0.02):
    """Full scan pipeline: raw ranges to trustworthy obstacle points.

    ``scan_filter`` is an optional :class:`ScanFilter`; it runs last, on the
    despeckled points, with ``rotation`` the yaw change since the last scan.
    """
    points = scan_to_points(ranges, angle_min, angle_increment, range_min,
                            range_max, yaw_offset)
    points = drop_self_returns(points, footprint, extra=self_extra)
    if max_range is not None and points.size:
        keep = np.hypot(points[:, 0], points[:, 1]) <= max_range
        points = points[keep]
    if despeckle_radius > 0.0:
        points = despeckle(points, radius=despeckle_radius,
                           protect_within=protect_within,
                           method=despeckle_method)
    if scan_filter is not None:
        points = scan_filter.apply(points, rotation=rotation)
    return points


def free_distance(points, footprint, heading=0.0, limit=5.0, reverse=False):
    """How far the rover can slide along ``heading`` before its body touches.

    This is the straight-corridor question -- "how much room is straight ahead
    of me in this direction" -- solved in closed form rather than by stepping:
    a point obstructs only if it falls within the swept lane, and then the
    distance available is how far along the lane it sits, less the half-length
    already sticking out in front.
    """
    return lane_obstruction(points, footprint, heading, limit, reverse)[0]


def lane_obstruction(points, footprint, heading=0.0, limit=5.0,
                     reverse=False, clearance=0.0, clearance_over=1.0):
    """:func:`free_distance`, and the index of the point that ends the lane.

    The index is None when nothing in range is in the lane. Knowing *which*
    point blocks lets a caller ask what it belongs to -- the marker's board,
    say, rather than an obstacle in front of it.

    ``clearance`` widens the lane each side, growing from nothing at the
    leading edge to the full amount ``clearance_over`` metres ahead of it:
    the room a straight drive needs because its heading wanders a little,
    which matters in proportion to how far it goes. Nothing beside the body
    gets any -- driving straight never brings the flank nearer to it.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if points.size == 0:
        return limit, None
    cos_t, sin_t = math.cos(heading), math.sin(heading)
    along = points[:, 0] * cos_t + points[:, 1] * sin_t
    lateral = -points[:, 0] * sin_t + points[:, 1] * cos_t
    if reverse:
        along = -along
    half_lane = footprint.half_width + footprint.margin
    # Sliding along ``heading`` the leading edge is the bucket end when going
    # forwards and the rear when reversing. For bearings well off the nose
    # this is approximate (the body is not rotated to face them), as before.
    lead = footprint.rear if reverse else footprint.front
    in_lane = (np.abs(lateral) <= half_lane) & (along > 0.0)
    if clearance > 0.0:
        ahead = along - (lead + footprint.margin)
        band = clearance * np.clip(ahead / clearance_over, 0.0, 1.0)
        in_lane |= (ahead > 0.0) & (np.abs(lateral) <= half_lane + band)
    if not in_lane.any():
        return limit, None
    candidates = np.flatnonzero(in_lane)
    index = int(candidates[np.argmin(along[candidates])])
    nearest = float(along[index])
    distance = max(0.0, min(limit, nearest - lead - footprint.margin))
    if distance >= limit:
        return limit, None
    return distance, index


def pivot_clearance(points, footprint, bearing, step=0.05):
    """Return how far the body can turn on the spot towards ``bearing``.

    Turning in place sweeps the corners through a circle (0.38 m radius for
    this body) while the sides are only 0.23 m out, so a rover that fits
    where it stands does not necessarily fit turned forty degrees. Every
    intermediate angle is checked, not just the destination: what stops a
    turn is usually something the corner meets on the way round.
    """
    bearing = normalise_angle(bearing)
    if abs(bearing) < 1e-9:
        return 0.0
    direction = 1.0 if bearing > 0.0 else -1.0
    steps = max(1, int(math.ceil(abs(bearing) / step)))
    cleared = 0.0
    for index in range(1, steps + 1):
        angle = direction * min(abs(bearing), index * step)
        if footprint.collides(points, (0.0, 0.0, angle)):
            return cleared
        cleared = abs(angle)
    return cleared


def find_gaps(points, required_width, max_range=4.0, min_depth=0.0):
    """Find every opening wide enough for a body of ``required_width``.

    Obstacles are taken in bearing order and each neighbouring pair is treated
    as the two shoulders of a possible opening. The chord between them is the
    real squeeze width. A pair whose chord is long because one shoulder is far
    away is a genuine discontinuity -- a doorway, or the end of a wall -- and
    is exactly the opening the rover should be interested in.

    With no obstacles at all the whole scan is one gap, reported with an
    infinite width, because there is nothing to squeeze between.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if points.size:
        ranges = np.hypot(points[:, 0], points[:, 1])
        points = points[ranges <= max_range]
    if points.shape[0] == 0:
        return [Gap(-math.pi, math.pi, None, None, float('inf'), max_range)]

    angles = np.arctan2(points[:, 1], points[:, 0])
    order = np.argsort(angles)
    angles = angles[order]
    points = points[order]
    ranges = np.hypot(points[:, 0], points[:, 1])

    count = points.shape[0]
    if count == 1:
        # One obstacle bounds nothing: everything except that bearing is free,
        # so pairing it with itself would otherwise claim a zero-width slot.
        return [Gap(angles[0], angles[0] + 2.0 * math.pi - 1e-6, points[0],
                    points[0], float('inf'), float(ranges[0]))]

    gaps = []
    for index in range(count):
        nxt = (index + 1) % count
        right_point = points[index]
        left_point = points[nxt]
        chord_vector = left_point - right_point
        chord = float(np.hypot(*chord_vector))
        if chord < required_width:
            continue
        # Aperture: the chord projected across the line the rover would take
        # through the middle of the opening. See the note on Gap.width.
        span = (angles[nxt] - angles[index]) % (2.0 * math.pi)
        centre = angles[index] + span / 2.0
        width = abs(float(-chord_vector[0] * math.sin(centre)
                          + chord_vector[1] * math.cos(centre)))
        if width < required_width:
            continue
        # Depth is how far in the shallower shoulder sits: an opening is only
        # useful if the rover can get to it, and the nearer shoulder is what
        # it must pass.
        depth = float(min(ranges[index], ranges[nxt]))
        if depth < min_depth:
            continue
        gaps.append(Gap(angles[index], angles[nxt], right_point, left_point,
                        width, depth, chord=chord))
    return gaps


def best_gap(gaps, preferred_heading=0.0, footprint=None, points=None,
             heading_weight=0.9, width_weight=0.4, reach_weight=1.0,
             forward_arc=1.92, reach_limit=3.0, width_limit=2.0):
    """Pick the opening that leads somewhere, not merely the widest hole.

    An opening is only worth aiming at if the rover can actually travel
    through it, so when a ``footprint`` and the ``points`` are supplied each
    candidate is scored by how far the body could slide along its bearing
    before touching anything. Judging openings on aperture and depth alone
    picks gaps that are wide at the mouth and blocked a foot beyond: measured
    on a real scan, a 1.09 m opening was chosen over the alternatives with
    0.54 m of drivable lane behind it.

    Openings behind the rover are considered only when nothing ahead will do.
    In a cluttered room the roomiest direction is almost always the one the
    rover came from, and a planner that aims at it every time a chair gets in
    the way spends the afternoon reversing instead of getting anywhere.

    Ties are broken on reach and then on bearing, never on the order gaps
    happened to be found in. That order runs anticlockwise from -pi, so the
    first gap in the list is always the rightmost one -- which quietly turned
    every genuinely even choice into a right turn.
    """
    if not gaps:
        return None

    forward = [gap for gap in gaps
               if abs(normalise_angle(gap.centre_angle - preferred_heading))
               <= forward_arc]
    candidates = forward or list(gaps)

    scored = []
    for gap in candidates:
        offset = abs(normalise_angle(gap.centre_angle - preferred_heading))
        width = min(gap.width, width_limit)
        if footprint is not None and points is not None:
            reach = free_distance(points, footprint, heading=gap.centre_angle,
                                  limit=reach_limit)
        else:
            reach = min(gap.depth, reach_limit)
        score = (reach_weight * reach
                 + width_weight * width
                 - heading_weight * offset)
        # Sorting on the tuple makes the tie-break explicit: best score, then
        # the opening with the most room, then the one needing least turning.
        scored.append(((score, reach, -offset), gap))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def nearest_open_heading(points, footprint, preferred=0.0, needed=0.9,
                         step=math.radians(5.0), limit=1.5):
    """The bearing closest to ``preferred`` with at least ``needed`` room.

    For steering to a goal. Blending room and turning into one score let a
    long empty lane far off course beat a gap towards the goal (floor runs
    turned 47-110 deg away from a marker that was nearly dead ahead) and a
    short dead end at the goal beat a real gap beside it. Here the rule is
    the plain one: the nearest direction to the goal that the body can
    actually travel ``needed`` metres along. Ties go to the smaller turn.
    With no such direction anywhere, the roomiest one.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    steps = int(math.ceil(math.pi / step))
    best_any = (preferred, -1.0)
    for k in range(steps + 1):
        found = []
        for sign in ((1,) if k == 0 else (1, -1)):
            offset = min(math.pi, k * step) * sign
            bearing = normalise_angle(preferred + offset)
            reach = free_distance(points, footprint, heading=bearing,
                                  limit=limit)
            if reach >= needed:
                found.append((-abs(bearing), reach, bearing))
            if reach > best_any[1]:
                best_any = (bearing, reach)
        if found:
            # Equally far from the goal either way: the smaller turn from
            # where the rover is facing, then the one with more room.
            _, reach, bearing = max(found)
            return bearing, reach
    return best_any


def best_heading(points, footprint, preferred=0.0, arc=1.92,
                 step=0.175, limit=4.0, reach_weight=1.0,
                 heading_weight=0.9, min_useful_reach=0.6):
    """Find the bearing with the most room the body could actually use.

    Sweeps candidate bearings and measures, for each, how far the rover could
    slide that way before the body touches anything. Because that measurement
    uses the footprint's own width, a bearing only reports room if the rover
    genuinely fits down it -- so "is there an opening" and "is it wide enough
    for me" are the same question, answered once.

    This exists because pairing obstacle returns into gaps is fragile. It
    needs two returns that happen to be adjacent in bearing with a wide enough
    chord between them, and in a room of chairs and tables there often are
    none at all: on the scene that prompted this, gap-finding produced nothing
    while there was a perfectly good way round to the left. With no opening to
    aim at, the planner fell back on straight ahead -- the one direction known
    to be blocked -- and then preferred whichever manoeuvre turned least,
    nudging the rover into the obstacle a few degrees at a time.

    ``arc`` limits how far round the rover will look, so a blocked path does
    not send it back the way it came; in a cluttered room the emptiest bearing
    is nearly always behind you.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)

    def sweep(span, penalty):
        best_bearing, best_score, best_reach = preferred, -float('inf'), 0.0
        # Round up and clamp, so the far end of the span is always sampled.
        # Truncating instead left a full sweep reaching only +/-170 degrees,
        # and directly behind -- the one open direction in a dead end -- was
        # never looked at.
        steps = int(math.ceil(span / step))
        for index in range(-steps, steps + 1):
            offset = max(-span, min(span, index * step))
            bearing = normalise_angle(preferred + offset)
            reach = free_distance(points, footprint, heading=bearing,
                                  limit=limit)
            score = reach_weight * reach - penalty * abs(offset)
            # Ties go to the bearing needing least turning, never to whichever
            # was swept first: the sweep runs one way round, so an
            # order-dependent tie-break silently favours one side, and that is
            # how a planner ends up turning the same way every time.
            key = (score, reach, -abs(offset))
            if key > (best_score, best_reach, -abs(
                    normalise_angle(best_bearing - preferred))):
                best_bearing, best_score, best_reach = bearing, score, reach
        return best_bearing, best_reach

    bearing, reach = sweep(arc, heading_weight)
    if reach < min_useful_reach:
        # Nothing ahead is worth driving at, so look all the way round -- and
        # weigh the turn far more lightly while doing it. At full penalty a
        # turn-around is charged nearly three points, which no amount of room
        # can outbid, so the sweep kept answering "straight ahead" while the
        # rover sat in a dead end nudging at the closed wall. Once it is
        # established that nothing ahead will do, where the room is matters
        # more than how far round it lies.
        wide_bearing, wide_reach = sweep(math.pi, heading_weight * 0.3)
        if wide_reach > reach:
            return wide_bearing, wide_reach
    return bearing, reach


class SelfMask:
    """The rover's own parts the LiDAR sees, learned while it stands still.

    Cables, a strap or the bucket arm sit just outside the footprint and stay
    put in the body frame; they read as obstacles 6-8 cm off the side and
    refused every turn (2026-12-09 rep1: battery leads by the LiDAR; boxed in
    23 s at the start). While ``learning``, returns within ``band`` m of the
    outline are counted on a ``cell`` m body grid; cells seen in ``share`` of
    the scans are the rover and their returns (and the neighbouring cells')
    are dropped from then on. People stand farther off than ``band``.
    """

    def __init__(self, footprint, band=0.12, cell=0.02, share=0.7):
        self.fp, self.band, self.cell, self.share = footprint, band, cell, share
        self.counts = {}
        self.scans = 0
        self.mask = set()

    def _near(self, points):
        fp = self.fp
        x, y = points[:, 0], points[:, 1]
        return ((x < fp.front + self.band) & (x > -fp.rear - self.band)
                & (np.abs(y) < fp.half_width + self.band))

    def learn(self, points):
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        self.scans += 1
        cells = {(int(round(px / self.cell)), int(round(py / self.cell)))
                 for px, py in pts[self._near(pts)]}
        for c in cells:
            self.counts[c] = self.counts.get(c, 0) + 1

    def freeze(self):
        """Fix the mask from what was learned; returns how many cells."""
        need = self.share * max(self.scans, 1)
        own = {c for c, n in self.counts.items() if n >= need}
        self.mask = {(a + da, b + db) for a, b in own for da in (-1, 0, 1) for db in (-1, 0, 1)}
        return len(own)

    def apply(self, points):
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        if not self.mask or not len(pts):
            return pts
        keep = [(int(round(px / self.cell)), int(round(py / self.cell))) not in self.mask
                for px, py in pts]
        return pts[np.array(keep, dtype=bool)]
