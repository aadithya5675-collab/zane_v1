"""Procedural boulders: irregular, fractured, textured, sized to the rules.

Each rock starts as a fine icosphere and is shaped the way real boulders are:
a lumpy low-frequency body, a handful of flat fracture faces, weathered
(slightly rounded) edges, and a flattened base that sits buried in the sand.
It is written as an OBJ with smooth per-vertex normals and seamless UVs, so
MuJoCo shades it smoothly and the texture does not tear.

Collision uses the convex hull MuJoCo builds from the same mesh, which for a
boulder is what a tyre or a bucket actually meets.
"""
import io
import math

import cv2
import numpy as np
import trimesh

#: Colour families, (base RGB 0-1, speckle strength). Granite, a warm
#: sandstone, and a dark basalt -- the kinds of rock a quarry supplies.
KINDS = {
    'granite': ((0.56, 0.54, 0.51), 0.55),
    'sandstone': ((0.62, 0.50, 0.38), 0.25),
    'basalt': ((0.30, 0.29, 0.28), 0.35),
}


def _vertex_smooth(mesh, values, rounds):
    """Average a per-vertex quantity over its neighbours ``rounds`` times."""
    adj = mesh.vertex_neighbors
    for _ in range(rounds):
        values = np.array([values[n].mean(axis=0) if len(n) else values[k]
                           for k, n in enumerate(adj)])
    return values


def rock_mesh(rng, diameter, height, bury):
    """A boulder ``diameter`` across that stands ``height`` above the sand,
    with ``bury`` more below it. Origin at the sand surface under its centre.
    """
    ico = trimesh.creation.icosphere(subdivisions=4)
    v = ico.vertices.copy()
    # Low-frequency body: a sum of broad bumps on the sphere.
    r = np.ones(len(v))
    for _ in range(36):
        c = rng.standard_normal(3)
        c /= np.linalg.norm(c)
        width = rng.uniform(0.2, 0.6)
        r += rng.uniform(-0.13, 0.15) * np.exp(-(1 - v @ c) / (width * width))
    # Mid-frequency roughness, smoothed so it reads as weathered stone.
    noise = rng.standard_normal(len(v)) * 0.06
    noise = _vertex_smooth(ico, noise[:, None], 2)[:, 0]
    fine = rng.standard_normal(len(v)) * 0.012
    v = v * (r + noise + fine)[:, None]
    # Fracture faces: a few shallow cuts, then round the edges -- weathered,
    # not sawn.
    for _ in range(int(rng.integers(2, 5))):
        n = rng.standard_normal(3)
        n[2] = abs(n[2]) * 0.8
        n /= np.linalg.norm(n)
        d = rng.uniform(0.78, 0.95) * np.percentile(v @ n, 99)
        s = v @ n
        over = s > d
        v[over] -= (s[over] - d)[:, None] * n * 0.85
    v = 0.55 * v + 0.45 * _vertex_smooth(ico, v, 2)
    # Aspect: boulders are rarely round.
    aspect = rng.uniform(0.75, 1.0)
    v[:, 1] *= aspect
    # Base: squash everything below the equator flat-ish, then scale.
    z = v[:, 2]
    z_lo, z_hi = np.percentile(z, 3), z.max()
    v[:, 2] = np.where(z < z_lo, z_lo + (z - z_lo) * 0.2, z)
    ext = v.max(axis=0) - v.min(axis=0)
    centre = (v.max(axis=0) + v.min(axis=0)) / 2
    v -= centre
    scale_xy = diameter / max(ext[0], ext[1])
    v[:, 0] *= scale_xy
    v[:, 1] *= scale_xy
    v[:, 2] = (v[:, 2] - v[:, 2].min()) / np.ptp(v[:, 2]) * (height + bury) - bury
    yaw = rng.uniform(0, 2 * math.pi)
    c, s = math.cos(yaw), math.sin(yaw)
    v[:, :2] = v[:, :2] @ np.array([[c, s], [-s, c]])
    mesh = trimesh.Trimesh(v, ico.faces, process=False)
    return mesh


def rock_obj(mesh):
    """OBJ text with smooth normals and seamless spherical UVs.

    UVs are assigned per face corner and unwrapped across the seam, so no
    triangle stretches across the whole texture; the texture wraps.
    """
    v = mesh.vertices
    n = mesh.vertex_normals
    centre = v.mean(axis=0)
    d = v - centre
    u = (np.arctan2(d[:, 1], d[:, 0]) / (2 * math.pi)) % 1.0
    w = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])) / math.pi + 0.5
    out = io.StringIO()
    for p in v:
        out.write(f'v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n')
    for q in n:
        out.write(f'vn {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}\n')
    faces = mesh.faces
    uv_face = u[faces]
    # unwrap: if a triangle spans the seam, lift its small u values by 1
    wrap = (uv_face.max(axis=1) - uv_face.min(axis=1)) > 0.5
    uv_face = np.where(wrap[:, None] & (uv_face < 0.5), uv_face + 1.0, uv_face)
    # texture repeats twice around so the grain is fine enough
    k = 0
    for f, us in zip(faces, uv_face):
        for a, uu in zip(f, us):
            out.write(f'vt {2 * uu:.5f} {w[a]:.5f}\n')
        out.write(f'f {f[0] + 1}/{k + 1}/{f[0] + 1} {f[1] + 1}/{k + 2}/{f[1] + 1} '
                  f'{f[2] + 1}/{k + 3}/{f[2] + 1}\n')
        k += 3
    return out.getvalue().encode()


def rock_texture(rng, kind, size=512):
    """A seamless (wrapping) stone albedo as PNG bytes."""
    base, speckle = KINDS[kind]

    def wrap_noise(cells, amp):
        lattice = rng.standard_normal((cells, cells)).astype(np.float32)
        big = cv2.resize(np.tile(lattice, (3, 3)), (3 * size, 3 * size),
                         interpolation=cv2.INTER_CUBIC)
        return amp * big[size:2 * size, size:2 * size]

    tone = (wrap_noise(4, 0.07) + wrap_noise(12, 0.05) + wrap_noise(40, 0.035)
            + wrap_noise(128, 0.03))
    img = np.empty((size, size, 3), np.float32)
    tint = np.array(base, np.float32)
    for ch in range(3):
        img[..., ch] = tint[ch] * (1.0 + tone)
    # mineral speckle: dark and light grains
    grains = rng.random((size, size)).astype(np.float32)
    img[grains > 1 - 0.035 * speckle] *= 1.45
    img[grains < 0.06 * speckle] *= 0.45
    # a few veins
    for _ in range(int(rng.integers(0, 3))):
        pts = np.cumsum(rng.normal(0, 6, (60, 2)), axis=0) + rng.uniform(0, size, 2)
        pts = (pts % size).astype(np.int32)
        cv2.polylines(img, [pts], False,
                      tuple(float(c) * 1.25 for c in tint), 2, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    img = np.clip(img, 0, 1)
    png = cv2.imencode('.png', cv2.cvtColor((img * 255).astype(np.uint8),
                                            cv2.COLOR_RGB2BGR))[1]
    return png.tobytes()
