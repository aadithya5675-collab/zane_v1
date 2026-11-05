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
        assert ids is not None and int(ids[0][0]) == int(model.split('_id')[1].split('_')[0])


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
