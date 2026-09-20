"""Can the rover know where it is with markers only in the starting zone?

The rules put every fiducial behind the rover once it sets off, so this is
really a test of how fast the estimate decays once the markers are gone, and
how much a backward-facing camera buys by keeping them in view.

Run:  python3 -m pytest test_cases/localization/ -q
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from localization import (MarkerMap, PoseTracker, normalise,  # noqa: E402
                          pose_from_markers, position_from_markers)

#: Five markers along the starting-zone edge, which is the most the rules
#: allow if no beacons are used. Spread across the 5 m width for the longest
#: possible baseline -- a tight cluster gives a poor heading fix.
START_MARKERS = MarkerMap({
    0: (0.0, -2.0), 1: (0.0, -1.0), 2: (0.0, 0.0),
    3: (0.0, 1.0), 4: (0.0, 2.0),
})


def observe(pose, marker_map, ids=None, noise=0.0, seed=0, max_range=None):
    """Synthesise what the camera would report from ``pose``.

    Returns ``{id: (x, y)}`` in the robot frame, which is the form solvePnP
    gives. Range-dependent noise, because a tag at 6 m is measured far worse
    than one at 1 m and pretending otherwise flatters the result.
    """
    x, y, yaw = pose
    rng = np.random.default_rng(seed)
    cos_y, sin_y = math.cos(-yaw), math.sin(-yaw)
    out = {}
    for marker_id, (mx, my) in marker_map.positions.items():
        if ids is not None and marker_id not in ids:
            continue
        dx, dy = mx - x, my - y
        rx = cos_y * dx - sin_y * dy
        ry = sin_y * dx + cos_y * dy
        distance = math.hypot(rx, ry)
        if max_range is not None and distance > max_range:
            continue
        if noise > 0.0:
            scale = noise * max(distance, 0.5)
            rx += rng.normal(0.0, scale)
            ry += rng.normal(0.0, scale)
        out[marker_id] = (rx, ry)
    return out


# ------------------------------------------------------------- the geometry
def test_one_marker_and_a_known_heading_gives_a_position():
    truth = (2.0, 0.5, 0.3)
    seen = observe(truth, START_MARKERS, ids={2})
    got = position_from_markers(seen, START_MARKERS, yaw=truth[2])
    assert got == pytest.approx(truth[:2], abs=1e-9)


def test_two_markers_give_heading_as_well():
    """The important one: an absolute heading, independent of the gyro."""
    truth = (3.0, -0.4, -0.55)
    seen = observe(truth, START_MARKERS, ids={0, 4})
    got = pose_from_markers(seen, START_MARKERS)
    assert got is not None
    assert got[0] == pytest.approx(truth[0], abs=1e-9)
    assert got[1] == pytest.approx(truth[1], abs=1e-9)
    assert normalise(got[2] - truth[2]) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize('yaw', [0.0, 0.7, -1.2, 2.5, math.pi])
def test_heading_is_recovered_at_any_orientation(yaw):
    truth = (2.5, 0.0, yaw)
    got = pose_from_markers(observe(truth, START_MARKERS), START_MARKERS)
    assert normalise(got[2] - yaw) == pytest.approx(0.0, abs=1e-9)


def test_one_marker_alone_cannot_give_heading():
    """Stated so nobody expects it to. A point has no orientation."""
    seen = observe((2.0, 0.0, 0.2), START_MARKERS, ids={2})
    assert pose_from_markers(seen, START_MARKERS) is None


def test_markers_all_in_one_spot_are_refused():
    """A zero baseline cannot give a heading, and must say so."""
    clustered = MarkerMap({0: (0.0, 0.0), 1: (0.0, 0.01)})
    seen = observe((2.0, 0.0, 0.1), clustered)
    assert pose_from_markers(seen, clustered) is None


def test_unknown_tags_are_ignored_not_believed():
    """A stray tag in the hall must not move the rover's idea of where it is."""
    truth = (2.0, 0.3, 0.1)
    seen = observe(truth, START_MARKERS, ids={0, 4})
    seen[77] = (1.0, 1.0)              # somebody else's marker
    got = pose_from_markers(seen, START_MARKERS)
    assert got[0] == pytest.approx(truth[0], abs=1e-9)


# ------------------------------------------------------- accuracy with range
@pytest.mark.parametrize('distance', [1.0, 3.0, 5.0, 7.0])
def test_accuracy_degrades_with_range_but_stays_usable(distance):
    """How good is a fix from the far side of the arena?

    Markers are only in the starting zone, so by the excavation zone the
    rover is looking back 7 m at a 25 cm tag. This says what that is worth.
    """
    truth = (distance, 0.0, 0.0)
    errors = []
    for seed in range(30):
        seen = observe(truth, START_MARKERS, noise=0.01, seed=seed)
        got = pose_from_markers(seen, START_MARKERS)
        errors.append(math.hypot(got[0] - truth[0], got[1] - truth[1]))
    mean = sum(errors) / len(errors)
    # 1 percent of range per axis per marker, five markers averaged.
    assert mean < 0.1 * distance, (
        f'at {distance} m the mean position error was {mean:.3f} m')


def test_heading_from_a_wide_baseline_beats_a_narrow_one():
    """Why the markers should be spread across the starting zone edge.

    Worth knowing during the 10 minute setup window, when it is tempting to
    put all five markers on one convenient post.
    """
    wide = MarkerMap({0: (0.0, -2.0), 1: (0.0, 2.0)})
    narrow = MarkerMap({0: (0.0, -0.15), 1: (0.0, 0.15)})
    truth = (5.0, 0.0, 0.0)
    wide_error, narrow_error = [], []
    for seed in range(40):
        w = pose_from_markers(observe(truth, wide, noise=0.01, seed=seed), wide)
        n = pose_from_markers(observe(truth, narrow, noise=0.01, seed=seed),
                              narrow)
        wide_error.append(abs(normalise(w[2])))
        narrow_error.append(abs(normalise(n[2])))
    assert sum(wide_error) / len(wide_error) < sum(narrow_error) / len(narrow_error)
    assert START_MARKERS.spread() == pytest.approx(4.0)


# --------------------------------------------------------------- the tracker
def test_dead_reckoning_alone_drifts():
    """States the problem the markers exist to solve."""
    tracker = PoseTracker(START_MARKERS)
    tracker.set_pose(0.5, 0.0, 0.0)
    # A gyro 0.5 deg/s out, driving 9 m at 0.3 m/s: 30 s of drift.
    for _ in range(300):
        tracker.predict(distance=0.3 * 0.1,
                        delta_yaw=math.radians(0.5) * 0.1)
    assert abs(tracker.y) > 1.0, 'this test no longer demonstrates drift'
    assert tracker.since_fix > 8.0


def test_marker_fixes_hold_the_estimate_together():
    """The same run, with the markers visible behind the rover."""
    tracker = PoseTracker(START_MARKERS)
    truth = [0.5, 0.0, 0.0]
    tracker.set_pose(*truth)
    for step in range(300):
        truth[0] += 0.3 * 0.1 * math.cos(truth[2])
        truth[1] += 0.3 * 0.1 * math.sin(truth[2])
        # The gyro is biased; the rover does not really turn.
        tracker.predict(distance=0.3 * 0.1,
                        delta_yaw=math.radians(0.5) * 0.1)
        if step % 10 == 0:
            tracker.update(observe(tuple(truth), START_MARKERS,
                                   noise=0.01, seed=step))
    error = math.hypot(tracker.x - truth[0], tracker.y - truth[1])
    assert error < 0.35, (
        f'with marker fixes the estimate was still {error:.2f} m out')
    assert tracker.fixes > 20


def test_a_misread_tag_is_rejected_rather_than_believed():
    """One bad detection must not throw the pose across the arena."""
    tracker = PoseTracker(START_MARKERS)
    tracker.set_pose(4.0, 0.0, 0.0)
    before = tracker.pose
    # A marker reported as if the rover were somewhere else entirely.
    tracker.update({0: (0.2, 0.0), 4: (0.2, 0.3)})
    assert tracker.rejected == 1
    assert tracker.pose == before


def test_the_first_fix_is_taken_outright():
    """Nothing to blend with, so the initial lock must not be damped."""
    tracker = PoseTracker(START_MARKERS)
    truth = (1.5, 0.4, 0.2)
    tracker.update(observe(truth, START_MARKERS))
    assert tracker.locked
    assert tracker.x == pytest.approx(truth[0], abs=1e-6)
    assert tracker.yaw == pytest.approx(truth[2], abs=1e-6)


def test_since_fix_reports_how_stale_the_estimate_is():
    """The planner should be able to ask how much to trust this."""
    tracker = PoseTracker(START_MARKERS)
    tracker.set_pose(0.5, 0.0, 0.0)
    for _ in range(50):
        tracker.predict(distance=0.03, delta_yaw=0.0)
    assert tracker.since_fix == pytest.approx(1.5, abs=1e-6)
    tracker.update(observe((2.0, 0.0, 0.0), START_MARKERS))
    assert tracker.since_fix == 0.0


# ------------------------------------------- the backward-facing camera case
def test_a_backward_camera_keeps_markers_in_view_much_longer():
    """The cheapest accuracy win available, quantified.

    Every marker is in the starting zone, so a forward-facing camera loses
    them the moment the rover sets off and never sees them again. A camera
    looking back keeps the whole constellation in frame across the arena.
    """
    forward_visible = backward_visible = 0
    for x in np.arange(1.0, 8.0, 0.5):
        pose = (float(x), 0.0, 0.0)
        # A 60 degree half-angle field of view, markers behind the rover.
        seen = observe(pose, START_MARKERS)
        for _, (mx, my) in seen.items():
            bearing = math.atan2(my, mx)
            if abs(bearing) < math.radians(60):
                forward_visible += 1
            if abs(normalise(bearing - math.pi)) < math.radians(60):
                backward_visible += 1
    assert forward_visible == 0, (
        'a forward camera should never see a starting-zone marker once the '
        'rover has left the starting zone')
    assert backward_visible > 50, (
        'a backward camera should see the constellation across the arena')
