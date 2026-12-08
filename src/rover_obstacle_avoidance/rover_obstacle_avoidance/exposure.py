"""Ground-metered exposure: the webcam's own auto exposure meters the whole
frame, so in sunlight the bright sky leaves the ground dark, or a sunlit
patch blows out and the depth model sees no texture there (2026-12-08
outdoor runs). This meters only the bottom of the frame -- the ground the
rover is about to cross, where obstacles stand -- and steers the manual
exposure (V4L2 units of 100 us) toward a target brightness, backing off
whenever ground pixels clip."""
import numpy as np


def next_exposure(ground_gray, exposure, target=110.0, lo=1.0, hi=300.0,
                  clip_frac=0.02, gain=0.5):
    """The exposure for the next frames from the metered band (uint8 gray).
    Multiplicative steps (light is a ratio), half the full correction a time
    so it settles without hunting; at most x2 / /2 per step."""
    g = np.asarray(ground_gray)
    mean = max(float(g.mean()), 1.0)
    ratio = (target / mean) ** gain
    if (g >= 250).mean() > clip_frac:           # clipping: always darker
        ratio = min(ratio, 0.8)
    ratio = min(max(ratio, 0.5), 2.0)
    return float(min(max(exposure * ratio, lo), hi))


def _self_check():
    dark = np.full((50, 50), 40, np.uint8)
    assert next_exposure(dark, 100) > 100
    bright = np.full((50, 50), 200, np.uint8)
    assert next_exposure(bright, 100) < 100
    clipped = np.full((50, 50), 100, np.uint8)
    clipped[:5] = 255                            # 10 % blown out, mean below target
    assert next_exposure(clipped, 100) < 100
    assert next_exposure(np.zeros((5, 5), np.uint8), 250) == 300   # clamped at hi
    # a scene twice as bright as wanted settles near half the exposure
    e = 100.0
    for _ in range(20):
        e = next_exposure(np.full((9, 9), min(255, 220 * e / 100), np.uint8), e)
    assert 45 < e < 55, e


if __name__ == '__main__':
    _self_check()
    print('self-check ok')
