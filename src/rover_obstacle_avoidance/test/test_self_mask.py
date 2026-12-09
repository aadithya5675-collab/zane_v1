"""SelfMask: the rover's own parts the LiDAR sees are learned and ignored;
something that comes and goes, or stands off, is not."""
import numpy as np

from rover_obstacle_avoidance.rover_geometry import Footprint
from rover_obstacle_avoidance.scan_geometry import SelfMask


def test_cables_by_the_lidar_are_learned_a_person_is_not():
    fp = Footprint(0.638, 0.525, 0.12, front_extra=0.0, rear_extra=0.222)
    m = SelfMask(fp)
    cables = np.array([(-0.12, 0.32), (0.08, 0.34)])          # rep1, 6-8 cm off the side
    passer = np.array([(-0.40, 0.33)])                          # in the band half the time
    far = np.array([(-0.40, 0.49)])                             # outside the band
    for i in range(20):
        m.learn(np.vstack([cables, far] + ([passer] if i % 2 else [])))
    assert m.freeze() == 2
    left = m.apply(np.vstack([cables, passer, far, [(1.0, 0.0)]]))
    assert sorted(map(tuple, left.round(2))) == [(-0.4, 0.33), (-0.4, 0.49), (1.0, 0.0)]
