"""The link from the simulator to the Unreal Engine renderer.

The physics stays here (MuJoCo, the M-sand bed, the particles, the rover's
electrics); Unreal only draws. Two things cross over:

* a **scene folder**, written once per arena: every visible part as a small
  binary mesh (``.zmesh``) with its material, the sand's albedo, the grain
  shapes and colours, and ``scene.json`` tying them together;
* a **shared-memory block** (``ZaneArenaLink``), rewritten every frame: the
  moving bodies' poses, the sand heights and their tint, the particles, the
  webcam's pose and the status panel. Unreal writes the keys pressed in its
  window back into the same block.

Everything that crosses is already in Unreal's frame -- centimetres, and
left-handed (y negated) -- so the C++ side only copies. A MuJoCo rotation R
becomes S R S with S = diag(1, -1, 1), which for a quaternion (w, x, y, z) is
(w, -x, y, -z). Triangle order is kept: mirroring the coordinates keeps each
face's physical winding, which is what Unreal's front face is.
"""
import json
import math
import mmap
import os
import shutil
import struct
import time

import cv2
import mujoco
import numpy as np

import terrain as T
from arena import LENGTH, WIDTH

NAME = 'ZaneArenaLink'
MAGIC = b'ZANELINK'
VERSION = 1
HEADER_BYTES = 4096
MAX_BODIES = 32
MAX_GRAINS = 4096
MAX_KEYS = 64
HUD_BYTES = 4096
CREASE_DEG = 30.0              # normals split at edges sharper than this
SCENE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'unreal', 'Scene')

# Header fields: name -> (offset, struct format). The C++ reader in
# unreal/ZaneArena/Source/ZaneArena/ZaneLink.h mirrors this table.
FIELDS = {
    'magic': (0, '8s'),
    'version': (8, 'I'),
    'total_bytes': (12, 'I'),
    'seq': (16, 'I'),                 # odd while Python writes
    'scene_id': (20, 'I'),            # a new arena: reload scene_dir
    'terrain_version': (24, 'I'),     # the heights changed
    'ncol': (28, 'I'),
    'nrow': (32, 'I'),
    'n_bodies': (36, 'I'),
    'grain_capacity': (40, 'I'),
    'grain_count': (44, 'I'),
    'sim_time': (48, 'd'),
    'res_cm': (56, 'f'),
    'grain_radius_cm': (60, 'f'),
    'cam_pos': (64, '3f'),            # the rover's webcam, UE frame
    'cam_forward': (76, '3f'),
    'cam_up': (88, '3f'),
    'cam_fovy': (100, 'f'),
    'hud_len': (104, 'I'),
    'key_head': (108, 'I'),           # written by Unreal
    'ue_heartbeat': (112, 'I'),       # written by Unreal
    'py_heartbeat': (116, 'I'),
    'off_bodies': (120, 'I'),
    'off_heights': (124, 'I'),
    'off_shade': (128, 'I'),
    'off_grain_idx': (132, 'I'),
    'off_grain_pos': (136, 'I'),
    'off_hud': (140, 'I'),
    'off_keys': (144, 'I'),
    'command': (148, 'I'),            # written by Unreal: 1 = new arena
    'view_request': (152, 'I'),       # (counter << 8) | view: 1 follow, 2 overview, 3 webcam, 4 fly
    'view_yaw': (156, 'f'),           # deg; NaN = leave as is
    'view_pitch': (160, 'f'),
    'view_dist': (164, 'f'),          # cm
    'in_seq': (168, 'I'),             # written by Unreal every frame: held keys
    'in_drive': (172, 'f'),           # W/S  -1..1
    'in_steer': (176, 'f'),           # A/D  -1..1 (+ = left)
    'in_bucket': (180, 'f'),          # R/F  -1..1 (+ = curl)
    'in_flags': (184, 'I'),           # 1 handbrake (Space), 2 precise (Shift)
    'telemetry': (256, '16f'),        # for Unreal's gauges, see TELEMETRY
    'scene_dir': (512, '1024s'),      # UTF-8, NUL padded
}

# The gauges' numbers, in order (Unreal's ZaneLinkLayout::Telemetry mirrors it).
TELEMETRY = ('speed', 'left', 'right', 'duty_left', 'duty_right', 'bucket_deg',
             'bucket_target_deg', 'payload_kg', 'volts', 'soc', 'wh', 'slip',
             'sink_mm', 'sim_rate', 'mode', 'amps')

# Unreal's look for each MuJoCo material, by name or prefix. Colours come
# from the MJCF; these add what MuJoCo's lighting model has no word for.
SURFACES = {
    'concrete': dict(roughness=0.82, uv_per_m=1 / 3.0),
    'timber': dict(roughness=0.62, uv_per_m=1 / 1.2),
    'glass': dict(kind='glass', roughness=0.05),
    'alu': dict(roughness=0.30, metallic=1.0),
    'deck': dict(roughness=0.42, metallic=0.9),
    'motor': dict(roughness=0.35, metallic=0.3),
    'mount': dict(roughness=0.55),
    'servo': dict(roughness=0.45),
    'lidar': dict(roughness=0.30),
    'bucket': dict(roughness=0.55),
    'tyre': dict(roughness=0.90),
    'hub': dict(roughness=0.38),
    'rock_': dict(roughness=0.86),
    'mat_aruco': dict(roughness=0.75),
}

# ------------------------------------------------------------ frame change
_MIRROR = np.array([100.0, -100.0, 100.0])


def to_ue(points):
    """MuJoCo metres -> Unreal centimetres, y mirrored. (..., 3)."""
    return np.asarray(points, float) * _MIRROR


def dir_to_ue(vectors):
    """A direction (not scaled), y mirrored."""
    return np.asarray(vectors, float) * np.array([1.0, -1.0, 1.0])


def quat_to_ue(q):
    """MuJoCo (w, x, y, z) -> Unreal FQuat order (x, y, z, w), mirrored."""
    w, x, y, z = q
    return np.array([-x, y, -z, w])


def quat_rotate_ue(q, v):
    """Rotate v by an Unreal-order quaternion (x, y, z, w) -- FQuat's math,
    kept here so the tests can check what the C++ side will compute."""
    qv, w = np.asarray(q[:3], float), float(q[3])
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def _mat3_to_quat(mat):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat, float).ravel())
    return q


def _relative(pos_b, quat_b, pos_g, quat_g):
    """Pose of g in b's frame, MuJoCo convention."""
    inv = np.zeros(4)
    mujoco.mju_negQuat(inv, quat_b)
    rel_q = np.zeros(4)
    mujoco.mju_mulQuat(rel_q, inv, quat_g)
    rel_p = np.zeros(3)
    mujoco.mju_rotVecQuat(rel_p, np.asarray(pos_g) - np.asarray(pos_b), inv)
    return rel_p, rel_q


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------ mesh files
def write_zmesh(path, pos, normals, faces, uvs=None):
    """Write a mesh already in Unreal's frame. Layout: 'ZMSH', u32 version,
    nverts, ntris, flags (1 = has UVs); f32 pos*3, f32 normal*3, [f32 uv*2],
    u32 index*3."""
    pos = np.ascontiguousarray(pos, np.float32)
    normals = np.ascontiguousarray(normals, np.float32)
    faces = np.ascontiguousarray(faces, np.uint32)
    flags = 1 if uvs is not None else 0
    with open(path, 'wb') as f:
        f.write(b'ZMSH')
        f.write(struct.pack('<4I', 1, len(pos), len(faces), flags))
        f.write(pos.tobytes())
        f.write(normals.tobytes())
        if uvs is not None:
            f.write(np.ascontiguousarray(uvs, np.float32).tobytes())
        f.write(faces.tobytes())


def read_zmesh(path):
    """The inverse of write_zmesh (for the tests)."""
    with open(path, 'rb') as f:
        raw = f.read()
    assert raw[:4] == b'ZMSH'
    _, nv, nt, flags = struct.unpack_from('<4I', raw, 4)
    at = 20
    pos = np.frombuffer(raw, np.float32, nv * 3, at).reshape(nv, 3)
    at += nv * 12
    nrm = np.frombuffer(raw, np.float32, nv * 3, at).reshape(nv, 3)
    at += nv * 12
    uv = None
    if flags & 1:
        uv = np.frombuffer(raw, np.float32, nv * 2, at).reshape(nv, 2)
        at += nv * 8
    faces = np.frombuffer(raw, np.uint32, nt * 3, at).reshape(nt, 3)
    return pos, nrm, uv, faces


def _weld(pos, nrm, uv):
    """Merge face corners that share position, normal and UV."""
    cols = [pos, nrm] + ([uv] if uv is not None else [])
    key = np.round(np.hstack(cols), 6)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    return (pos[first], nrm[first], None if uv is None else uv[first],
            inverse.reshape(-1, 3))


def model_mesh(m, k):
    """MuJoCo mesh k in its own (recentred) frame, MuJoCo units:
    (positions, normals, uvs or None, faces), corners welded."""
    va, fa, na = m.mesh_vertadr[k], m.mesh_faceadr[k], m.mesh_normaladr[k]
    vn, fn, nn = m.mesh_vertnum[k], m.mesh_facenum[k], m.mesh_normalnum[k]
    vert = m.mesh_vert[va:va + vn]
    face = m.mesh_face[fa:fa + fn]
    normal = m.mesh_normal[na:na + nn]
    fnorm = m.mesh_facenormal[fa:fa + fn]
    if m.mesh_texcoordadr[k] < 0:
        # CAD parts: MuJoCo keeps one normal per vertex, averaged across
        # sharp edges, which smears the shading of sheet metal. Split the
        # normals at creases instead.
        import trimesh
        mesh = trimesh.Trimesh(vert, face, process=False)
        shaded = trimesh.graph.smooth_shade(mesh, angle=math.radians(CREASE_DEG),
                                            facet_minarea=None)
        return (np.asarray(shaded.vertices), np.asarray(shaded.vertex_normals), None,
                np.asarray(shaded.faces))
    pos = vert[face].reshape(-1, 3)
    nrm = normal[fnorm].reshape(-1, 3)
    uv = None
    if m.mesh_texcoordadr[k] >= 0:
        ta, tn = m.mesh_texcoordadr[k], m.mesh_texcoordnum[k]
        tex = m.mesh_texcoord[ta:ta + tn]
        uv = tex[m.mesh_facetexcoord[fa:fa + fn]].reshape(-1, 2)
    return _weld(pos, nrm, uv)


def box_mesh(half):
    """A box with outward faces and UVs in metres along each face."""
    pos, nrm, uv, faces = [], [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = sign
            u_ax, v_ax = [a for a in range(3) if a != axis]
            if sign < 0:
                u_ax, v_ax = v_ax, u_ax
            base = len(pos)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[axis] = sign * half[axis]
                p[u_ax] = du * half[u_ax]
                p[v_ax] = dv * half[v_ax]
                pos.append(p)
                nrm.append(n)
                uv.append((p[u_ax], p[v_ax]))
            faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    pos, faces = np.array(pos), np.array(faces)
    # make every face wind counter-clockwise seen from outside
    for f in faces:
        a, b, c = pos[f]
        if np.dot(np.cross(b - a, c - a), a + b + c) < 0:
            f[1], f[2] = f[2], f[1]
    return pos, np.array(nrm), np.array(uv), faces


def cylinder_mesh(radius, half, segments=32):
    """A capped cylinder along z, UVs in metres."""
    pos, nrm, uv, faces = [], [], [], []
    ang = np.linspace(0, 2 * math.pi, segments + 1)
    for k, a in enumerate(ang):
        c, s = math.cos(a), math.sin(a)
        for z in (-half, half):
            pos.append((radius * c, radius * s, z))
            nrm.append((c, s, 0))
            uv.append((a * radius, z))
        if k < segments:
            i = 2 * k
            faces += [(i, i + 2, i + 3), (i, i + 3, i + 1)]
    for z, sign in ((-half, -1.0), (half, 1.0)):
        centre = len(pos)
        pos.append((0, 0, z))
        nrm.append((0, 0, sign))
        uv.append((0, 0))
        for a in ang[:-1]:
            pos.append((radius * math.cos(a), radius * math.sin(a), z))
            nrm.append((0, 0, sign))
            uv.append((radius * math.cos(a), radius * math.sin(a)))
        for k in range(segments):
            a, b = centre + 1 + k, centre + 1 + (k + 1) % segments
            faces.append((centre, a, b) if sign > 0 else (centre, b, a))
    return np.array(pos), np.array(nrm), np.array(uv), np.array(faces)


def plane_mesh(hx, hy):
    """A quad facing +z, UVs in metres."""
    pos = np.array([(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)], float)
    nrm = np.tile([0.0, 0.0, 1.0], (4, 1))
    uv = pos[:, :2].copy()
    return pos, nrm, uv, np.array([(0, 1, 2), (0, 2, 3)])


def save_mesh(path, pos, nrm, uv, faces):
    """Convert a MuJoCo-frame mesh to Unreal's and write it."""
    write_zmesh(path, to_ue(pos), dir_to_ue(nrm), faces, uv)


# ------------------------------------------------------------ textures
def texture_png(m, tex_id, path):
    """Write MuJoCo texture ``tex_id`` as an image, row 0 on top (the row
    MuJoCo samples at v = 0, as Unreal does)."""
    w, h, c = m.tex_width[tex_id], m.tex_height[tex_id], m.tex_nchannel[tex_id]
    adr = m.tex_adr[tex_id]
    img = m.tex_data[adr:adr + w * h * c].reshape(h, w, c)
    if c == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif c == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(path, img)


def _wrap_blur(img, sigma):
    """Gaussian blur that wraps round the edges (a seamless tile)."""
    fy = np.fft.fftfreq(img.shape[0])[:, None]
    fx = np.fft.fftfreq(img.shape[1])[None, :]
    g = np.exp(-2 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * g)).astype(np.float32)


def grain_mosaic(soil, size=2048, tile_m=0.2, seed=11):
    """A seamless close-up of the bed: M-sand as it lies, grain by grain.

    Grains are drawn down to 0.5 mm (5 pixels at 0.1 mm a pixel), sized from
    the soil's grading -- every one under 4.75 mm, most below a millimetre --
    and coloured from its rock's minerals, over a matrix of the finer
    fraction. Each grain is an angular chip, a tilted flat facet standing
    proud of its neighbours; the gaps between them are shaded as the fines
    in the crevices are. Returns (albedo RGB 0..1, height mm), both
    ``size`` square, tiling seamlessly.
    """
    rng = np.random.default_rng(seed)
    mm = tile_m * 1000.0 / size                     # mm per pixel
    # the fines between the grains are grains too, 0.1-0.5 mm: speckle of
    # the same minerals, a little muted, in 0.3 mm blocks
    small = size // 3
    speck = soil.grain_colours(rng, small * small).reshape(small, small, 3).astype(np.float32)
    speck = cv2.resize(speck, (size, size), interpolation=cv2.INTER_NEAREST)
    matrix = np.array(soil.colour, np.float32) * 0.9
    albedo = matrix + 0.55 * (speck - speck.reshape(-1, 3).mean(axis=0))
    albedo = cv2.GaussianBlur(albedo, (0, 0), 0.6)
    height = 0.04 * _wrap_blur(rng.standard_normal((size, size)).astype(np.float32), 2.0)
    # grains until they cover the surface ~1.4 times (they overlap and pile)
    target = 2.2 * (tile_m * 1000.0) ** 2
    diameters = []
    covered = 0.0
    while covered < target:
        d = soil.grading.sample(rng, 20000, d_min=0.5, by='surface')
        diameters.append(d)
        covered += float((np.pi / 4.0 * d * d).sum())
    d_all = np.concatenate(diameters)
    d_all = d_all[:np.searchsorted(np.cumsum(np.pi / 4.0 * d_all ** 2), target) + 1]
    colours = soil.grain_colours(rng, len(d_all)).astype(np.float32)
    for d, colour in zip(d_all, colours):
        r = 0.5 * d / mm
        n = int(rng.integers(5, 9))
        ang = np.sort(rng.uniform(0.0, 2.0 * np.pi, n))
        rad = r * rng.uniform(0.65, 1.0, n)
        stretch, turn = rng.uniform(0.65, 1.0), rng.uniform(0.0, np.pi)
        x = rad * np.cos(ang)
        y = rad * np.sin(ang) * stretch
        px = x * np.cos(turn) - y * np.sin(turn)
        py = x * np.sin(turn) + y * np.cos(turn)
        cx, cy = rng.uniform(0.0, size), rng.uniform(0.0, size)
        x0, y0 = int(np.floor(cx - r)) - 1, int(np.floor(cy - r)) - 1
        w = int(2 * r) + 4
        mask = np.zeros((w, w), np.uint8)
        pts = np.stack((px + cx - x0, py + cy - y0), 1)
        cv2.fillPoly(mask, [np.round(pts * 4).astype(np.int32)], 1, cv2.LINE_8, shift=2)
        inside = mask.astype(bool)
        if not inside.any():
            continue
        yy, xx = np.mgrid[0:w, 0:w]
        # a tilted facet, standing a third of its size proud
        sx, sy = rng.uniform(-0.35, 0.35, 2)
        top = d * rng.uniform(0.25, 0.42)
        h = top + (sx * (xx + x0 - cx) + sy * (yy + y0 - cy)) * mm
        rows = np.arange(y0, y0 + w) % size
        cols = np.arange(x0, x0 + w) % size
        region = np.ix_(rows, cols)
        higher = inside & (h > height[region])
        if not higher.any():
            continue
        hr = height[region]
        hr[higher] = h[higher]
        height[region] = hr
        ar = albedo[region]
        # a grain is not one flat colour: a gradient across it, and grit
        across = (sx * (xx - w / 2) + sy * (yy - w / 2)) / max(r, 1.0)
        tone = rng.uniform(0.9, 1.08) * (1.0 + 0.12 * across
                                         + 0.05 * rng.standard_normal((w, w)))
        ar[higher] = colour * tone[higher][:, None]
        albedo[region] = ar
    # fines settle in the crevices: darker the lower the surface lies
    low = np.clip(height / max(float(np.percentile(height, 90)), 1e-6), 0.0, 1.0)
    albedo *= (0.72 + 0.28 * low)[..., None]
    return np.clip(albedo, 0.0, 1.0), height


def mosaic_maps(albedo, height, tile_m=0.2):
    """8-bit images for Unreal from grain_mosaic: the albedo (sRGB, BGR for
    cv2), a tangent-space normal map, and the albedo's mean in linear light
    (what the material divides by, so the tile only modulates the bed)."""
    size = height.shape[0]
    mm = tile_m * 1000.0 / size
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2.0 * mm)
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2.0 * mm)
    n = np.dstack((-gx, -gy, np.ones_like(height)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    normal = cv2.cvtColor(((n * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    # the soil's colours are display (sRGB) values, as everywhere else here
    img = (np.clip(albedo, 0, 1) * 255 + 0.5).astype(np.uint8)
    mean = srgb_to_linear(img.reshape(-1, 3) / 255.0).mean(axis=0)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), normal, [float(c) for c in mean]


def grain_clumps(soil, radius, variants=6, seed=31):
    """How a solver particle is drawn: not one chip the particle's size, but
    the M-sand it stands for (~1800 grains) -- a lumpy core of the fines,
    studded with the grains big enough to see (1.18-4.75 mm, as many of each
    size as the surface they cover). Every grain is an angular chip in one
    of its rock's mineral colours.

    Returns (clumps, palette): each clump (positions, normals, uvs, faces)
    in metres, flat-shaded, its UVs picking a colour from ``palette``
    (64 x RGB 0..1; slots 56-63 are the fines of the core).
    """
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(seed)
    palette = np.empty((64, 3))
    palette[:56] = soil.grain_colours(rng, 56)
    palette[56:] = np.array(soil.colour) * rng.uniform(0.84, 0.96, (8, 1))

    def chip(points, slot):
        hull = ConvexHull(points)
        tri = points[hull.simplices]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        flip = np.einsum('ij,ij->i', n, tri.mean(axis=1) - points.mean(axis=0)) < 0
        tri[flip] = tri[flip][:, ::-1]
        n[flip] *= -1
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        uv = np.tile([(slot + 0.5) / 64.0, 0.5], (len(tri) * 3, 1))
        return tri.reshape(-1, 3), np.repeat(n, 3, axis=0), uv

    clumps = []
    for _ in range(variants):
        parts = []
        # the core: a lumpy ball of fines
        core = rng.standard_normal((40, 3))
        core /= np.linalg.norm(core, axis=1, keepdims=True)
        core *= 0.78 * radius * rng.uniform(0.88, 1.08, (40, 1))
        parts.append(chip(core, int(rng.integers(56, 64))))
        # the visible grains, sticking out of it
        sizes = soil.grading.sample(rng, 26, d_min=1.18, by='surface') / 1000.0
        for d in sizes:
            direction = rng.standard_normal(3)
            direction /= np.linalg.norm(direction)
            centre = direction * (0.78 * radius + rng.uniform(-0.2, 0.25) * d)
            pts = rng.standard_normal((9, 3))
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            pts *= 0.5 * d * np.array([1.0, rng.uniform(0.7, 0.9), rng.uniform(0.5, 0.75)])
            q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
            parts.append(chip(pts @ q.T + centre, int(rng.integers(0, 56))))
        pos = np.vstack([p[0] for p in parts])
        nrm = np.vstack([p[1] for p in parts])
        uv = np.vstack([p[2] for p in parts])
        clumps.append((pos, nrm, uv, np.arange(len(pos)).reshape(-1, 3)))
    return clumps, palette


# ------------------------------------------------------------ the scene
def _surface(name):
    for key, look in SURFACES.items():
        if name.startswith(key):
            return dict(look)
    return {}


def _material(m, g, out_dir, written):
    """Unreal material parameters for geom g."""
    mat = m.geom_matid[g]
    if mat >= 0:
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, mat)
        rgba = np.array(m.mat_rgba[mat], float)
        tex = m.mat_texid[mat][mujoco.mjtTextureRole.mjTEXROLE_RGB.value]
    else:
        name, rgba, tex = '', np.array(m.geom_rgba[g], float), -1
    if mat >= 0 and not np.allclose(m.geom_rgba[g], [0.5, 0.5, 0.5, 1.0]):
        rgba = rgba * np.array(m.geom_rgba[g])      # per-geom tint (rock shades)
    look = _surface(name)
    out = dict(kind=look.get('kind', 'lit'), name=name,
               color=[float(c) for c in srgb_to_linear(np.clip(rgba[:3], 0, 1))],
               opacity=float(rgba[3]), roughness=look.get('roughness', 0.5),
               metallic=look.get('metallic', 0.0), texture='',
               uv_per_m=look.get('uv_per_m', 1.0))
    if tex >= 0:
        tname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXTURE, tex) or f'tex{tex}'
        fname = f'{tname}.png'
        if fname not in written:
            texture_png(m, tex, os.path.join(out_dir, fname))
            written.add(fname)
        out['texture'] = fname
    return out


def _visible(m, g):
    if m.geom_group[g] == 5 or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD:
        return False
    if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) == 'sandchips':
        return False
    return m.geom_matid[g] >= 0 or m.geom_rgba[g][3] > 0


def dynamic_bodies(m):
    """Bodies that move (their tree hangs off a joint), in body order."""
    return [b for b in range(1, m.nbody) if m.body_jntnum[m.body_rootid[b]] > 0]


def export_scene(arena, out_dir=SCENE_DIR, markings=True):
    """Write everything Unreal needs to draw ``arena``; returns the folder.

    The arena must have been stepped (``advance``) so poses are current.
    """
    from arena3d import TEX_DIR, sand_texture
    m, d = arena.model, arena.data
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        if f.endswith(('.zmesh', 'scene.json')) or (f.endswith('.png') and not f.startswith('sand_')):
            os.remove(os.path.join(out_dir, f))
    written = set()
    bodies = dynamic_bodies(m)
    body_index = {b: k for k, b in enumerate(bodies)}
    objects, meshes = [], {}
    for g in range(m.ngeom):
        if not _visible(m, g):
            continue
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f'geom{g}'
        gtype, size = m.geom_type[g], m.geom_size[g]
        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            fname = meshes.get(('mesh', k))
            if fname is None:
                fname = f'{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, k)}.zmesh'
                save_mesh(os.path.join(out_dir, fname), *model_mesh(m, k))
                meshes[('mesh', k)] = fname
        else:
            key = (int(gtype), tuple(np.round(size, 6)))
            fname = meshes.get(key)
            if fname is None:
                if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                    geo = box_mesh(size)
                elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    geo = cylinder_mesh(size[0], size[1])
                elif gtype == mujoco.mjtGeom.mjGEOM_PLANE:
                    geo = plane_mesh(size[0], size[1])
                else:
                    continue                      # nothing else is drawn here
                fname = f'prim{len(meshes)}.zmesh'
                save_mesh(os.path.join(out_dir, fname), *geo)
                meshes[key] = fname
        material = _material(m, g, out_dir, written)
        gpos, gquat = d.geom_xpos[g].copy(), _mat3_to_quat(d.geom_xmat[g])
        b = m.geom_bodyid[g]
        if b in body_index:
            pos, quat = _relative(d.xpos[b], d.xquat[b], gpos, gquat)
        else:
            pos, quat = gpos, gquat
        objects.append(dict(
            name=gname, body=body_index.get(b, -1), mesh=fname,
            pos=[float(v) for v in to_ue(pos)], quat=[float(v) for v in quat_to_ue(quat)],
            material=material, shadow=material['kind'] != 'glass'))

    # the sand bed: albedo (zone markings sprayed on), and the grains
    # themselves close up (a 20 cm tile, cached per rock)
    soil = arena.soil
    q = 512
    albedo = f'sand_albedo_{soil.rock}_{"marked" if markings else "plain"}_{q}.jpg'
    path = os.path.join(out_dir, albedo)
    if not os.path.exists(path):
        img = sand_texture(arena.layout, markings, q, soil)
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    detail = f'sand_grains_v1_{soil.rock}'
    cache = os.path.join(TEX_DIR, detail + '_mean.json')
    if not os.path.exists(cache):
        os.makedirs(TEX_DIR, exist_ok=True)
        tile_albedo, tile_height = grain_mosaic(soil)
        colour, normal, mean = mosaic_maps(tile_albedo, tile_height)
        cv2.imwrite(os.path.join(TEX_DIR, detail + '_albedo.png'), colour)
        cv2.imwrite(os.path.join(TEX_DIR, detail + '_normal.png'), normal)
        with open(cache, 'w') as f:
            json.dump(mean, f)
    with open(cache) as f:
        detail_mean = json.load(f)
    for suffix in ('_albedo.png', '_normal.png'):
        shutil.copyfile(os.path.join(TEX_DIR, detail + suffix), os.path.join(out_dir, detail + suffix))

    # the loose sand: each solver particle drawn as a clump of real grains,
    # coloured through a palette of the rock's minerals; each particle slot
    # gets a slight tint of its own
    sand = arena.sand
    variants = []
    clumps, palette = grain_clumps(soil, sand.radius)
    for k, (pos, nrm, uv, faces) in enumerate(clumps):
        fname = f'grain{k}.zmesh'
        save_mesh(os.path.join(out_dir, fname), pos, nrm, uv, faces)
        variants.append(fname)
    swatch = (np.clip(palette, 0, 1)[None, :, :] * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, f'grain_palette_{soil.rock}.png'),
                cv2.cvtColor(swatch, cv2.COLOR_RGB2BGR))
    rng = np.random.default_rng(6)
    slot_colour = np.repeat(rng.uniform(0.88, 1.12, (sand.capacity, 1)), 3, axis=1)

    cam = m.camera('front').id
    scene = dict(
        version=VERSION, seed=int(arena.seed),
        bodies=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies],
        objects=objects,
        soil=dict(name=soil.name, rock=soil.rock,
                  fineness_modulus=round(soil.grading.fineness_modulus, 2),
                  grains_per_particle=soil.grains_per_parcel(sand.radius)),
        terrain=dict(ncol=T.NCOL, nrow=T.NROW, res_cm=T.RES * 100.0, tile=64,
                     albedo=albedo, detail_normal=detail + '_normal.png',
                     detail_albedo=detail + '_albedo.png', detail_mean=detail_mean,
                     detail_per_m=1 / 0.20, length_cm=LENGTH * 100, width_cm=WIDTH * 100),
        grains=dict(capacity=int(sand.capacity), radius_cm=float(sand.radius * 100),
                    variants=variants, palette=f'grain_palette_{soil.rock}.png',
                    colors=[[round(float(c), 4) for c in col] for col in slot_colour]),
        camera=dict(fovy=float(m.cam_fovy[cam])),
        zones=_zones(arena.layout))
    with open(os.path.join(out_dir, 'scene.json'), 'w') as f:
        json.dump(scene, f)
    return out_dir


def _zones(layout):
    """Zone rectangles in Unreal's frame, for labels."""
    out = {}
    for name in ('start', 'construction', 'obstacle', 'excavation', 'berm'):
        z = getattr(layout, name, None)
        if z is None:
            continue
        lo = to_ue([z.x_min, z.y_max, 0.0])
        hi = to_ue([z.x_max, z.y_min, 0.0])
        out[name] = [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]
    return out


# ------------------------------------------------------------ the live link
def layout_offsets():
    """Byte offsets of the data blocks (fixed, so either side may start
    first and a restart can reuse the block)."""
    at = HEADER_BYTES
    offs = {}
    for name, nbytes in (('off_bodies', MAX_BODIES * 7 * 4),
                         ('off_heights', T.NROW * T.NCOL * 4),
                         ('off_shade', T.NROW * T.NCOL * 4),
                         ('off_grain_idx', MAX_GRAINS * 4),
                         ('off_grain_pos', MAX_GRAINS * 3 * 4),
                         ('off_hud', HUD_BYTES),
                         ('off_keys', MAX_KEYS * 4)):
        offs[name] = at
        at += (nbytes + 63) // 64 * 64
    return offs, at


class Link:
    """The shared-memory block, Python's end."""

    def __init__(self, name=NAME):
        """Create (or reopen) the block and write its layout. Refuses if
        another simulator is still writing it: two would fight over one
        Unreal window."""
        self.offsets, self.size = layout_offsets()
        self.mm = mmap.mmap(-1, self.size, tagname=name)
        if self.mm[0:8] == MAGIC:
            beat = self.get('py_heartbeat')
            time.sleep(0.25)
            if self.get('py_heartbeat') != beat:
                self.mm.close()
                raise RuntimeError('another view_unreal.py is already running '
                                   '(close it, or its Unreal window, first)')
        self.mm[:HEADER_BYTES] = bytes(HEADER_BYTES)
        for k, v in self.offsets.items():
            self._set(k, v)
        self._set('version', VERSION)
        self._set('total_bytes', self.size)
        self._set('ncol', T.NCOL)
        self._set('nrow', T.NROW)
        self._set('res_cm', T.RES * 100.0)
        self._view = np.frombuffer(self.mm, np.uint8)
        self.bodies = self._array('off_bodies', np.float32, (MAX_BODIES, 7))
        self.heights = self._array('off_heights', np.float32, (T.NROW, T.NCOL))
        self.shade = self._array('off_shade', np.uint8, (T.NROW, T.NCOL, 4))
        self.grain_idx = self._array('off_grain_idx', np.uint32, (MAX_GRAINS,))
        self.grain_pos = self._array('off_grain_pos', np.float32, (MAX_GRAINS, 3))
        self.keys = self._array('off_keys', np.uint32, (MAX_KEYS,))
        self.key_tail = 0
        # scene ids start somewhere new each run, so an Unreal window that
        # outlives a simulator restart still sees the next scene as new
        self.scene_id = (int(time.time()) % 100000) * 1000
        self.terrain_version = 0
        self.beat = 0
        self._bodies = []
        self.mm[0:8] = MAGIC                  # last: the block is ready

    def _array(self, field, dtype, shape):
        off = self.offsets[field]
        count = int(np.prod(shape))
        return np.frombuffer(self.mm, dtype, count, off).reshape(shape)

    def _set(self, field, *values):
        off, fmt = FIELDS[field]
        struct.pack_into('<' + fmt, self.mm, off, *values)

    def get(self, field):
        """Read one header field."""
        off, fmt = FIELDS[field]
        v = struct.unpack_from('<' + fmt, self.mm, off)
        return v[0] if len(v) == 1 else v

    def publish_scene(self, arena, scene_dir):
        """Point Unreal at a new scene folder; it reloads when scene_id moves."""
        self._bodies = dynamic_bodies(arena.model)
        path = os.path.abspath(scene_dir).encode('utf-8')
        assert len(path) < 1024
        self._set('scene_dir', path)
        self._set('n_bodies', len(self._bodies))
        self._set('grain_capacity', arena.sand.capacity)
        self._set('grain_radius_cm', arena.sand.radius * 100.0)
        arena.terrain.dirty = True
        self.write(arena, '')
        self.scene_id += 1
        self._set('scene_id', self.scene_id)

    def write(self, arena, hud_text):
        """One frame of state (seqlock: seq is odd while this runs)."""
        m, d = arena.model, arena.data
        seq = self.get('seq')
        self._set('seq', seq + 1)
        n = len(self._bodies)
        if n:
            b = np.array(self._bodies)
            self.bodies[:n, :3] = to_ue(d.xpos[b])
            q = d.xquat[b]
            self.bodies[:n, 3:] = np.column_stack((-q[:, 1], q[:, 2], -q[:, 3], q[:, 0]))
        t = arena.terrain
        if t.dirty:
            np.multiply(t.h, 100.0, out=self.heights, casting='unsafe')
            self.shade[..., 0] = np.clip(t.compaction * (255 / 0.012), 0, 255)
            delta = t.h - t.h0
            self.shade[..., 1] = np.clip(delta * (255 / 0.02), 0, 255)
            self.shade[..., 2] = np.clip(-delta * (255 / 0.02), 0, 255)
            self.shade[..., 3] = 255
            t.dirty = False
            self.terrain_version += 1
            self._set('terrain_version', self.terrain_version)
        idx = arena.sand.active_index()[:MAX_GRAINS]
        k = len(idx)
        self.grain_idx[:k] = idx
        self.grain_pos[:k] = to_ue(arena.sand.pos[idx])
        self._set('grain_count', k)
        cam = m.camera('front').id
        xmat = d.cam_xmat[cam].reshape(3, 3)
        self._set('cam_pos', *to_ue(d.cam_xpos[cam]))
        self._set('cam_forward', *dir_to_ue(-xmat[:, 2]))
        self._set('cam_up', *dir_to_ue(xmat[:, 1]))
        self._set('cam_fovy', float(m.cam_fovy[cam]))
        raw = hud_text.encode('utf-8')[:HUD_BYTES - 1]
        off = self.offsets['off_hud']
        self.mm[off:off + len(raw)] = raw
        self._set('hud_len', len(raw))
        self._set('sim_time', float(d.time))
        self.beat += 1
        self._set('py_heartbeat', self.beat)
        self._set('seq', seq + 2)

    VIEWS = {'follow': 1, 'overview': 2, 'webcam': 3, 'fly': 4}

    def request_view(self, view, yaw=None, pitch=None, dist_cm=None):
        """Switch Unreal's camera (for scripted shots); None keeps a value."""
        nan = float('nan')
        self._set('view_yaw', nan if yaw is None else yaw)
        self._set('view_pitch', nan if pitch is None else pitch)
        self._set('view_dist', nan if dist_cm is None else dist_cm)
        self._view_count = getattr(self, '_view_count', 0) + 1
        self._set('view_request', ((self._view_count & 0xFFFFFF) << 8) | self.VIEWS[view])

    def held(self):
        """The keys held in Unreal's window this frame: (seq, drive, steer,
        bucket, handbrake, precise). ``seq`` moves every Unreal frame."""
        flags = self.get('in_flags')
        return (self.get('in_seq'), self.get('in_drive'), self.get('in_steer'),
                self.get('in_bucket'), bool(flags & 1), bool(flags & 2))

    def telemetry(self, values):
        """Write the gauges' numbers (a dict keyed as TELEMETRY)."""
        self._set('telemetry', *(float(values.get(k, 0.0)) for k in TELEMETRY))

    def pressed(self):
        """Key codes Unreal has queued since the last call (GLFW numbering)."""
        head = self.get('key_head')
        out = []
        if head - self.key_tail > MAX_KEYS:
            self.key_tail = head - MAX_KEYS
        while self.key_tail < head:
            out.append(int(self.keys[self.key_tail % MAX_KEYS]))
            self.key_tail += 1
        return out

    def take_command(self):
        """A request from Unreal (1 = new arena), cleared once read."""
        c = self.get('command')
        if c:
            self._set('command', 0)
        return c

    def close(self):
        """Release the block (Unreal keeps its own view until it closes)."""
        self._view = self.bodies = self.heights = self.shade = None
        self.grain_idx = self.grain_pos = self.keys = None
        self.mm.close()
