"""The generated arenas obey the 2026 rulebook, for any seed."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from zane_gazebo import arena  # noqa: E402

SEEDS = range(40)


@pytest.mark.parametrize('seed', SEEDS)
def test_layout_follows_the_rules(seed):
    layout = arena.generate(seed)
    obstacle_rocks = [r for r in layout['rocks'] if r['zone'] == 'obstacle']
    assert len(obstacle_rocks) >= 3                       # p. 8 item 4
    assert len(layout['craters']) >= 3                    # p. 8 item 5
    for r in obstacle_rocks:
        assert 0.30 <= r['d'] <= 0.40                     # 30-40 cm across
        assert arena.zone_at(r['x'], r['y']) == 'obstacle'
        assert not arena.START.contains(r['x'], r['y'], margin=-r['d'] / 2)
    for r in layout['rocks']:
        if r['zone'] == 'excavation':
            assert r['d'] <= 0.40                         # no bigger than the others
            assert arena.zone_at(r['x'], r['y']) == 'excavation'
    for c in layout['craters']:
        assert c['d'] <= 0.50 and c['depth'] <= 0.30      # <= 40-50 cm; 30 cm bed
        assert arena.zone_at(c['x'], c['y']) == 'obstacle'
    things = layout['rocks'] + layout['craters']
    for i, a in enumerate(things):                        # a slalom exists
        for b in things[i + 1:]:
            gap = math.hypot(a['x'] - b['x'], a['y'] - b['y']) - a['d'] / 2 - b['d'] / 2
            assert gap >= arena.PASS_GAP - 1e-6
    s = layout['start']
    assert arena.START.contains(s['x'], s['y'], margin=0.4)


def test_markers_where_the_rules_allow():
    layout = arena.generate(7)
    on_walls = 0
    for m in layout['markers']:
        assert m['z'] <= 0.60                              # within 60 cm of height
        if m['kind'] == 'wall':
            on_walls += 1
            assert m['x'] == 0.0 and m['y'] <= arena.START.y1   # the start-zone wall
        else:
            assert arena.zone_at(m['x'], m['y']) not in ('obstacle', 'construction')
    assert on_walls <= 1


def test_each_marker_model_shows_its_own_id(tmp_path):
    """Gazebo caches textures and meshes by file name: two marker models
    sharing 'marker.png' both showed the first one's pattern (seed 57039:
    the start-wall marker read as id 0 and the seek stopped at it)."""
    cv2 = pytest.importorskip('cv2')
    models = tmp_path / 'models'
    arena.marker_models(str(models), [0, 1], arena._marker_png, arena._page_obj,
                        arena._board_sdf)
    seen = {}
    for model in sorted(os.listdir(models)):
        meshes = models / model / 'meshes'
        for name in os.listdir(meshes):
            assert name not in seen, f'{name} in both {seen.get(name)} and {model}'
            seen[name] = model
        sdf = (models / model / 'model.sdf').read_text()
        pngs = [n for n in os.listdir(meshes) if n.endswith('.png')]
        assert len(pngs) == 1 and pngs[0] in sdf
        image = cv2.imread(str(meshes / pngs[0]), cv2.IMREAD_GRAYSCALE)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        if hasattr(cv2.aruco, 'ArucoDetector'):
            _, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(image)
        else:
            _, ids, _ = cv2.aruco.detectMarkers(image, dictionary)
        found = [int(i) for i in __import__('numpy').asarray(ids).ravel()] if ids is not None else []
        assert found == [int(model.split('_id')[1].split('_')[0])]


def test_target_sizes():
    assert arena.generate(1)['target']['length'] == 1.5
    schematic = arena.generate(1, target='schematic')['target']
    assert (schematic['length'], schematic['width']) == (1.9, 1.03)
    t = arena.generate(1)['target']
    assert arena.CONSTRUCTION.contains(t['x'] - t['length'] / 2, t['y'] - t['width'] / 2)
    assert arena.CONSTRUCTION.contains(t['x'] + t['length'] / 2, t['y'] + t['width'] / 2)


def test_terrain_has_the_craters():
    layout = arena.generate(3)
    vertices, uvs, normals, faces = arena.terrain(layout, grid=0.05)
    for c in layout['craters']:
        near = ((vertices[:, 0] - c['x']) ** 2 + (vertices[:, 1] - c['y']) ** 2
                < (0.05 + 0.025) ** 2)
        assert vertices[near, 2].min() < -0.6 * c['depth']
    assert len(faces) == 2 * (180 * 100)


# ------------------------------------------------- realism (2026-11-05)
@pytest.mark.parametrize('seed', range(8))
def test_crater_walls_are_no_steeper_than_dry_sand_holds(seed):
    """Dry sand's angle of repose is ~33 deg: a bowl dug in it cannot have
    steeper walls (the first craters had 63 deg walls and a 35 deg rim the
    rover stalled against)."""
    import numpy as np
    layout = arena.generate(seed)
    vertices, _, normals, _ = arena.terrain(layout, grid=0.01, relief=False)
    slope = np.degrees(np.arccos(np.clip(normals[:, 2], -1.0, 1.0)))
    assert slope.max() < 35.0
    for c in layout['craters']:
        assert 0.04 <= c['depth'] <= 0.41 * c['d'] / 2


def test_a_rock_mesh_is_exactly_the_drawn_size():
    import numpy as np
    for k in range(5):
        v, uvs, normals, faces = arena.rock_mesh(np.random.default_rng(k), 0.35, 0.25)
        span = np.ptp(v, axis=0)
        assert span[0] == pytest.approx(0.35, abs=1e-6)
        assert span[1] == pytest.approx(0.85 * 0.35, abs=1e-6)
        assert v[:, 2].max() == pytest.approx(0.25, abs=1e-6)
        assert v[:, 2].min() == pytest.approx(-0.03, abs=1e-6)
        assert len(faces) == 1280 and np.isfinite(normals).all()


def test_the_judge_gets_each_rocks_true_outline(tmp_path):
    sand = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'models', 'cac2026_sand', 'sand_albedo.jpg')
    _, layout = arena.build(str(tmp_path), 7, sand)
    course = arena.course_json(layout, {'back': -0.21, 'front': 0.30, 'half_width': 0.23})
    rocks = [b for b in course['blocks'] if b['kind'] == 'rock']
    assert rocks
    for block in rocks:
        outline = block['outline']
        assert len(outline) >= 6
        for x, y in outline:
            # inside the drawn d x 0.85 d box, whatever the rock's turn
            assert math.hypot(x - block['x'], y - block['y']) <= math.hypot(
                block['length'], block['depth']) / 2 * 1.01
    world = open(os.path.join(str(tmp_path), 'cac2026_arena.sdf')).read()
    assert 'rock_0.obj' in world and '<ellipsoid>' not in world
