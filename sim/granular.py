"""Loose M-sand as thousands of particles, in a solver of its own.

MuJoCo treats every grain as a rigid body with six degrees of freedom and
solves all their contacts together; a bucketful of 14 mm grains ran at a third
of real time. Sand does not need that. This is position-based dynamics
(Macklin et al., "Unified particle physics for real-time applications", 2014)
with granular friction, compiled with numba and spread over the CPU's cores:
particles have no rotation, only positions, and contacts are resolved by
moving them apart, a few Jacobi sweeps per step.

COUPLING with MuJoCo is two-way where it matters:
  bucket -> sand   the bucket is a moving collider (its drum, lip and end
                   plates, analytically), so sand rides in it and pours out
  sand -> bucket   the force the bucket must be exerting on the sand in it
                   (momentum balance: m a - m g for every particle it holds
                   that is not on the ground) is handed back as a force and
                   torque on the bucket body, so the servo carries the real
                   weight -- and the slosh -- of its load
  heightfield      particles land on the deformable sand and are merged back
                   into it by the caller once they come to rest

FRICTION follows Macklin: over a step, the part of a particle's motion
relative to what it touches that is tangential is cancelled if it is small
enough to stick (|dx_t| < mu_s * penetration), else reduced (mu_k). The
angle a heap stands at comes out of that and the particle-particle mu.
Rocks and the chassis are not colliders for the particles.
"""
import math

import numba as nb
import numpy as np

HASH_BITS = 15


@nb.njit(cache=True, inline='always')
def _hash(ix, iy, iz, mask):
    return ((ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791)) & mask


@nb.njit(cache=True)
def _build_grid(pos, idx, cell, start, count):
    """Spatial hash of the particles ``idx`` into the caller's tables.

    A counting sort on the hash key (numba's argsort is ten times slower than
    this on a few thousand keys). Returns the particles ordered by key and
    the keys; ``start``/``count`` hold each used cell's run and are left
    for ``_clear_grid`` to empty, touching only the cells used.
    """
    mask = start.shape[0] - 1
    n = idx.shape[0]
    keys = np.empty(n, np.int64)
    for k in range(n):
        i = idx[k]
        key = _hash(int(math.floor(pos[i, 0] / cell)),
                    int(math.floor(pos[i, 1] / cell)),
                    int(math.floor(pos[i, 2] / cell)), mask)
        keys[k] = key
        count[key] += 1
    # the start of each used key's run, in order of first appearance
    cursor = 0
    for k in range(n):
        key = keys[k]
        if start[key] < 0:
            start[key] = cursor
            cursor += count[key]
    order = np.empty(n, np.int64)
    fill = np.zeros(n, np.int64)          # per-run fill, indexed by run start
    for k in range(n):
        s0 = start[keys[k]]
        order[s0 + fill[s0]] = k
        fill[s0] += 1
    return order, keys


@nb.njit(cache=True)
def _clear_grid(keys, start, count):
    for k in range(keys.shape[0]):
        start[keys[k]] = -1
        count[keys[k]] = 0


@nb.njit(cache=True, parallel=True)
def _neighbour_lists(pos, idx, radius, start, count):
    """Each live particle's neighbours closer than 2.2 radius, as CSR over
    positions in ``idx`` (first[k]..first[k + 1] index ``nbr``, which holds
    particle ids). Two parallel passes over the spatial hash -- count, then
    fill -- so each particle writes only its own run: no pair list, no races.
    (The serial pair search this replaces was two thirds of a step.)"""
    cell = 2.0 * radius
    mask = start.shape[0] - 1
    order, keys = _build_grid(pos, idx, cell, start, count)
    n = idx.shape[0]
    reach2 = (2.2 * radius) ** 2
    first = np.zeros(n + 1, np.int64)
    for k in nb.prange(n):
        i = idx[k]
        cx = int(math.floor(pos[i, 0] / cell))
        cy = int(math.floor(pos[i, 1] / cell))
        cz = int(math.floor(pos[i, 2] / cell))
        m = 0
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    key = _hash(cx + dx, cy + dy, cz + dz, mask)
                    s = start[key]
                    if s < 0:
                        continue
                    for q in range(s, s + count[key]):
                        j = idx[order[q]]
                        if j == i:
                            continue
                        d0 = pos[j, 0] - pos[i, 0]
                        d1 = pos[j, 1] - pos[i, 1]
                        d2 = pos[j, 2] - pos[i, 2]
                        if d0 * d0 + d1 * d1 + d2 * d2 < reach2:
                            m += 1
        first[k + 1] = m
    for k in range(n):
        first[k + 1] += first[k]
    nbr = np.empty(first[n], np.int64)
    for k in nb.prange(n):
        i = idx[k]
        cx = int(math.floor(pos[i, 0] / cell))
        cy = int(math.floor(pos[i, 1] / cell))
        cz = int(math.floor(pos[i, 2] / cell))
        at = first[k]
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    key = _hash(cx + dx, cy + dy, cz + dz, mask)
                    s = start[key]
                    if s < 0:
                        continue
                    for q in range(s, s + count[key]):
                        j = idx[order[q]]
                        if j == i:
                            continue
                        d0 = pos[j, 0] - pos[i, 0]
                        d1 = pos[j, 1] - pos[i, 1]
                        d2 = pos[j, 2] - pos[i, 2]
                        if d0 * d0 + d1 * d1 + d2 * d2 < reach2:
                            nbr[at] = j
                            at += 1
    _clear_grid(keys, start, count)
    return first, nbr


@nb.njit(cache=True, inline='always')
def _friction(dx, dy, dz, nx, ny, nz, pen, mu_s, mu_k):
    """Tangential correction for relative motion (dx,dy,dz) along normal n."""
    dn = dx * nx + dy * ny + dz * nz
    tx, ty, tz = dx - dn * nx, dy - dn * ny, dz - dn * nz
    t = math.sqrt(tx * tx + ty * ty + tz * tz)
    if t < 1e-12:
        return 0.0, 0.0, 0.0
    if t < mu_s * pen:
        return -tx, -ty, -tz
    s = min(mu_k * pen / t, 1.0)
    return -tx * s, -ty * s, -tz * s


@nb.njit(cache=True, inline='always')
def _height(h, x, y, res):
    nrow, ncol = h.shape
    fx = min(max(x / res, 0.0), ncol - 1.001)
    fy = min(max(y / res, 0.0), nrow - 1.001)
    j = int(fx)
    i = int(fy)
    tx = fx - j
    ty = fy - i
    top = h[i, j] * (1 - tx) + h[i, j + 1] * tx
    bot = h[i + 1, j] * (1 - tx) + h[i + 1, j + 1] * tx
    return top * (1 - ty) + bot * ty


@nb.njit(cache=True, parallel=True, fastmath=True)
def _step(pos, vel, prev, idx, dt, radius, iters, gravity,
          bpos, brot, bvel, bomg,
          shell, lips, plates, plate_poly, plate_nvert,
          h, res, length, width,
          mu_pp, mu_pb, mu_pg, contact, start, count, delta, cnt, vel0):
    """One step of position-based granular dynamics. See the module doc."""
    n = idx.shape[0]
    r = radius
    for k in nb.prange(n):
        i = idx[k]
        for a in range(3):
            vel0[i, a] = vel[i, a]
        vel[i, 2] -= gravity * dt
        for a in range(3):
            prev[i, a] = pos[i, a]
            pos[i, a] += vel[i, a] * dt
        contact[i] = 0
    first, nbr = _neighbour_lists(pos, idx, r, start, count)
    r_in, r_out, a_lo, a_span = shell[0], shell[1], shell[2], shell[3]
    y_lo, y_hi, half_t = shell[4], shell[5], shell[6]
    r_mid = 0.5 * (r_in + r_out)
    # The shell's sector as two unit vectors: inside it iff the point is
    # anticlockwise of the first and clockwise of the second (span < pi),
    # or either (span >= pi). No atan2 per particle.
    ux0, uz0 = math.cos(a_lo), math.sin(a_lo)
    ux1, uz1 = math.cos(a_lo + a_span), math.sin(a_lo + a_span)
    wide = a_span >= math.pi
    for _ in range(iters):
        # ---- particle-particle: each particle gathers from its neighbours
        # (every pair is evaluated from both ends; Jacobi, so the same answer)
        for k in nb.prange(n):
            i = idx[k]
            dx_ = 0.0
            dy_ = 0.0
            dz_ = 0.0
            c = 0.0
            for q in range(first[k], first[k + 1]):
                j = nbr[q]
                d0 = pos[i, 0] - pos[j, 0]
                d1 = pos[i, 1] - pos[j, 1]
                d2 = pos[i, 2] - pos[j, 2]
                d = math.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
                pen = 2.0 * r - d
                if pen <= 0.0 or d < 1e-9:
                    continue
                nx, ny, nz = d0 / d, d1 / d, d2 / d
                rx = (pos[i, 0] - prev[i, 0]) - (pos[j, 0] - prev[j, 0])
                ry = (pos[i, 1] - prev[i, 1]) - (pos[j, 1] - prev[j, 1])
                rz = (pos[i, 2] - prev[i, 2]) - (pos[j, 2] - prev[j, 2])
                fx, fy, fz = _friction(rx, ry, rz, nx, ny, nz, pen, mu_pp, mu_pp * 0.85)
                dx_ += 0.5 * (pen * nx + fx)
                dy_ += 0.5 * (pen * ny + fy)
                dz_ += 0.5 * (pen * nz + fz)
                c += 1.0
            delta[i, 0] = dx_
            delta[i, 1] = dy_
            delta[i, 2] = dz_
            cnt[i] = c
        # ---- apply, then colliders: bucket, sand, walls (per particle)
        for k in nb.prange(n):
            i = idx[k]
            if cnt[i] > 0:
                s = 1.5 / cnt[i]
                pos[i, 0] += delta[i, 0] * s
                pos[i, 1] += delta[i, 1] * s
                pos[i, 2] += delta[i, 2] * s
            # bucket frame
            w0 = pos[i, 0] - bpos[0]
            w1 = pos[i, 1] - bpos[1]
            w2 = pos[i, 2] - bpos[2]
            lx = brot[0, 0] * w0 + brot[1, 0] * w1 + brot[2, 0] * w2
            ly = brot[0, 1] * w0 + brot[1, 1] * w1 + brot[2, 1] * w2
            lz = brot[0, 2] * w0 + brot[1, 2] * w1 + brot[2, 2] * w2
            ox = 0.0
            oy = 0.0
            oz = 0.0
            rho = math.sqrt(lx * lx + lz * lz)
            if rho < r_out + 0.03 and ly > y_lo - r and ly < y_hi + r:
                within = ly > y_lo and ly < y_hi
                # drum shell: an annulus sector, pushed out to the side it is on
                if within and rho > 1e-9:
                    after = ux0 * lz - uz0 * lx >= 0.0
                    before = lx * uz1 - lz * ux1 >= 0.0
                    if (after and before) or (wide and (after or before)):
                        if rho < r_mid:
                            if rho > r_in - r:
                                sc = (r_in - r) / rho - 1.0
                                ox += lx * sc
                                oz += lz * sc
                        elif rho < r_out + r:
                            sc = (r_out + r) / rho - 1.0
                            ox += lx * sc
                            oz += lz * sc
                # the drum's two rims and the lip flare, as capsules
                if within:
                    for c in range(lips.shape[0]):
                        ax = lips[c, 0]
                        az = lips[c, 1]
                        ex = lips[c, 2] - ax
                        ez = lips[c, 3] - az
                        ee = ex * ex + ez * ez
                        px = lx + ox
                        pz = lz + oz
                        u = 0.0
                        if ee > 1e-12:
                            u = min(max(((px - ax) * ex + (pz - az) * ez) / ee, 0.0), 1.0)
                        qx = px - (ax + u * ex)
                        qz = pz - (az + u * ez)
                        dq = math.sqrt(qx * qx + qz * qz)
                        lim = lips[c, 4] + r
                        if dq < lim and dq > 1e-9:
                            ox += qx / dq * (lim - dq)
                            oz += qz / dq * (lim - dq)
                # end plates: thin convex slabs normal to y
                for pl in range(plates.shape[0]):
                    dy = ly - plates[pl, 0]
                    if abs(dy) < half_t + r:
                        px = lx + ox
                        pz = lz + oz
                        inside = True
                        nv = plate_nvert[pl]
                        for v in range(nv):
                            x0 = plate_poly[pl, v, 0]
                            z0 = plate_poly[pl, v, 1]
                            v1 = v + 1 if v + 1 < nv else 0
                            x1 = plate_poly[pl, v1, 0]
                            z1 = plate_poly[pl, v1, 1]
                            if (x1 - x0) * (pz - z0) - (z1 - z0) * (px - x0) < 0.0:
                                inside = False
                                break
                        if inside:
                            side = 1.0 if dy >= 0.0 else -1.0
                            oy += side * (half_t + r) - dy
            if ox != 0.0 or oy != 0.0 or oz != 0.0:
                cx = brot[0, 0] * ox + brot[0, 1] * oy + brot[0, 2] * oz
                cy = brot[1, 0] * ox + brot[1, 1] * oy + brot[1, 2] * oz
                cz = brot[2, 0] * ox + brot[2, 1] * oy + brot[2, 2] * oz
                pen = math.sqrt(cx * cx + cy * cy + cz * cz)
                nx, ny, nz = cx / pen, cy / pen, cz / pen
                # friction against the moving bucket surface under the particle
                sx = (bvel[0] + bomg[1] * w2 - bomg[2] * w1) * dt
                sy = (bvel[1] + bomg[2] * w0 - bomg[0] * w2) * dt
                sz = (bvel[2] + bomg[0] * w1 - bomg[1] * w0) * dt
                fx, fy, fz = _friction(pos[i, 0] - prev[i, 0] - sx,
                                       pos[i, 1] - prev[i, 1] - sy,
                                       pos[i, 2] - prev[i, 2] - sz,
                                       nx, ny, nz, pen, mu_pb, mu_pb * 0.85)
                pos[i, 0] += cx + fx
                pos[i, 1] += cy + fy
                pos[i, 2] += cz + fz
                contact[i] |= 2
            # the sand surface
            ground = _height(h, pos[i, 0], pos[i, 1], res) + r
            if pos[i, 2] < ground:
                pen = ground - pos[i, 2]
                pos[i, 2] = ground
                fx, fy, fz = _friction(pos[i, 0] - prev[i, 0], pos[i, 1] - prev[i, 1], 0.0,
                                       0.0, 0.0, 1.0, pen, mu_pg, mu_pg * 0.85)
                pos[i, 0] += fx
                pos[i, 1] += fy
                contact[i] |= 1
            # the glass walls
            pos[i, 0] = min(max(pos[i, 0], r), length - r)
            pos[i, 1] = min(max(pos[i, 1], r), width - r)
    for k in nb.prange(n):
        i = idx[k]
        for a in range(3):
            vel[i, a] = (pos[i, a] - prev[i, a]) / dt
    return nbr.shape[0] // 2          # pairs in contact range


@nb.njit(cache=True)
def _reaction(pos, vel, vel0, idx, contact, still, bpos, brot, envelope,
              y_lo, y_hi, mass, dt, gravity, out):
    """Force and torque the held load puts on the bucket; resting timers.

    For each particle in the drum's envelope and clear of the ground,
    m a = F_bucket + F_neighbours + m g, and the neighbour forces cancel over
    the load, so the bucket pushes on it with sum(m (a - g)) and feels the
    opposite. ``out`` gets (fx, fy, fz, tx, ty, tz), torque about ``bpos``.
    """
    for a in range(6):
        out[a] = 0.0
    for k in range(idx.shape[0]):
        i = idx[k]
        s2 = vel[i, 0] ** 2 + vel[i, 1] ** 2 + vel[i, 2] ** 2
        still[i] = still[i] + dt if s2 < 0.04 * 0.04 else 0.0
        if contact[i] & 1:
            continue
        w0 = pos[i, 0] - bpos[0]
        w1 = pos[i, 1] - bpos[1]
        w2 = pos[i, 2] - bpos[2]
        lx = brot[0, 0] * w0 + brot[1, 0] * w1 + brot[2, 0] * w2
        ly = brot[0, 1] * w0 + brot[1, 1] * w1 + brot[2, 1] * w2
        lz = brot[0, 2] * w0 + brot[1, 2] * w1 + brot[2, 2] * w2
        if lx * lx + lz * lz >= envelope * envelope or ly < y_lo - 0.01 or ly > y_hi + 0.01:
            continue
        fx = -mass * (vel[i, 0] - vel0[i, 0]) / dt
        fy = -mass * (vel[i, 1] - vel0[i, 1]) / dt
        fz = -mass * ((vel[i, 2] - vel0[i, 2]) / dt + gravity)
        out[0] += fx
        out[1] += fy
        out[2] += fz
        out[3] += w1 * fz - w2 * fy
        out[4] += w2 * fx - w0 * fz
        out[5] += w0 * fy - w1 * fx


@nb.njit(cache=True)
def _free_slots(slots, pos, idx, radius, clearance, start, count):
    """Which world-frame ``slots`` have no live particle within clearance."""
    free = np.ones(slots.shape[0], np.bool_)
    if idx.shape[0] == 0:
        return free
    mask = start.shape[0] - 1
    cell = 2.0 * radius
    order, keys = _build_grid(pos, idx, cell, start, count)
    c2 = clearance * clearance
    for s in range(slots.shape[0]):
        cx = int(math.floor(slots[s, 0] / cell))
        cy = int(math.floor(slots[s, 1] / cell))
        cz = int(math.floor(slots[s, 2] / cell))
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                for dz in range(-1, 2):
                    key = _hash(cx + dx, cy + dy, cz + dz, mask)
                    st = start[key]
                    if st < 0:
                        continue
                    for q in range(st, st + count[key]):
                        j = idx[order[q]]
                        d0 = pos[j, 0] - slots[s, 0]
                        d1 = pos[j, 1] - slots[s, 1]
                        d2 = pos[j, 2] - slots[s, 2]
                        if d0 * d0 + d1 * d1 + d2 * d2 < c2:
                            free[s] = False
    _clear_grid(keys, start, count)
    return free


class Sand:
    """The pool of loose-sand particles and the bucket they interact with."""

    def __init__(self, capacity, radius, bucket, soil, length, width, iterations=5):
        """``bucket`` is the dict prepare_rover.py wrote (bucket frame)."""
        self.capacity = int(capacity)
        self.radius = float(radius)
        self.soil = soil
        self.length, self.width = float(length), float(width)
        self.iterations = int(iterations)
        # Each particle stands for its share of a loosely packed bed.
        self.volume = 4.0 / 3.0 * math.pi * self.radius ** 3 / 0.60
        self.mass = self.volume * soil.bulk_density
        self.pos = np.zeros((self.capacity, 3))
        self.vel = np.zeros((self.capacity, 3))
        self.prev = np.zeros((self.capacity, 3))
        self.active = np.zeros(self.capacity, np.bool_)
        self.contact = np.zeros(self.capacity, np.int64)
        self.still = np.zeros(self.capacity)
        self.force = np.zeros(3)
        self.torque = np.zeros(3)
        self._start = np.full(1 << HASH_BITS, -1, np.int64)
        self._count = np.zeros(1 << HASH_BITS, np.int64)
        self._delta = np.zeros((self.capacity, 3))
        self._cnt = np.zeros(self.capacity)
        self._vel0 = np.zeros((self.capacity, 3))
        self._out = np.zeros(6)
        self._set_bucket(bucket)
        self.mu_pp = math.tan(math.radians(soil.repose_deg))
        self.mu_pb = soil.steel_friction
        self.mu_pg = math.tan(math.radians(soil.phi_deg))

    def _set_bucket(self, b):
        """Pack the bucket's shape into arrays the solver takes."""
        a0, a1 = math.radians(b['bucket_shell_from_deg']), math.radians(b['bucket_shell_to_deg'])
        lo, hi = min(a0, a1), max(a0, a1)
        y_lo, y_hi = b['bucket_y_range']
        t = b['bucket_plate_thickness']
        r_in, r_out = b['bucket_shell_inner'], b['bucket_shell_outer']
        self.shell = np.array([r_in, r_out, lo % (2 * math.pi), hi - lo, y_lo, y_hi, t / 2])
        r_mid = 0.5 * (r_in + r_out)
        half_shell = 0.5 * (r_out - r_in)
        caps = [(r_mid * math.cos(a), r_mid * math.sin(a),
                 r_mid * math.cos(a), r_mid * math.sin(a), half_shell) for a in (lo, hi)]
        pts = ([(r_mid * math.cos(a0), r_mid * math.sin(a0))]
               + [tuple(p) for p in b['bucket_lip_skin'][1:]] + [tuple(b['bucket_lip_tip'])])
        for (ax, az), (bx, bz) in zip(pts[:-1], pts[1:]):
            caps.append((ax, az + 0.0015, bx, bz + 0.0015, 0.0015))
        self.lips = np.array(caps)
        outline = _simplify(np.array(b['bucket_plate_outline']), 0.0006)
        # counter-clockwise in (x, z) for the inside test
        area = np.sum(outline[:, 0] * np.roll(outline[:, 1], -1)
                      - np.roll(outline[:, 0], -1) * outline[:, 1])
        if area < 0:
            outline = outline[::-1]
        self.plates = np.array([[y_lo + t / 2], [y_hi - t / 2]])
        self.plate_poly = np.ascontiguousarray(np.stack([outline, outline]))
        self.plate_nvert = np.array([len(outline)] * 2, np.int64)
        # Spawn lattice inside the drum.
        pitch = 2.05 * self.radius
        reach = r_in - self.radius - 0.0008
        ys = np.arange(y_lo + t + self.radius + 0.0005, y_hi - t - self.radius, pitch)
        grid = np.arange(-reach, reach + 1e-9, pitch)
        self.slots = np.array([(x, y, z) for x in grid for z in grid for y in ys
                               if math.hypot(x, z) <= reach])
        self.r_in = r_in
        self.envelope = r_out + 0.02
        self.y_range = (y_lo, y_hi)

    # ---------------------------------------------------------- queries
    @property
    def count(self):
        """Particles alive."""
        return int(self.active.sum())

    def active_index(self):
        """Indices of live particles."""
        return np.flatnonzero(self.active).astype(np.int64)

    def local(self, idx, bpos, brot):
        """Positions of particles ``idx`` in the bucket frame."""
        return (self.pos[idx] - bpos) @ brot

    def in_bucket(self, idx, bpos, brot):
        """Which of particles ``idx`` are inside the drum's envelope."""
        loc = self.local(idx, bpos, brot)
        y_lo, y_hi = self.y_range
        return ((np.hypot(loc[:, 0], loc[:, 2]) < self.envelope)
                & (loc[:, 1] > y_lo - 0.01) & (loc[:, 1] < y_hi + 0.01))

    def in_drum(self, idx, bpos, brot):
        """Which of particles ``idx`` are inside the drum's cylinder proper."""
        loc = self.local(idx, bpos, brot)
        y_lo, y_hi = self.y_range
        return ((np.hypot(loc[:, 0], loc[:, 2]) < self.r_in)
                & (loc[:, 1] > y_lo) & (loc[:, 1] < y_hi))

    # ---------------------------------------------------------- changes
    def spawn(self, n, bpos, brot, velocity, heights, res):
        """Create up to ``n`` particles in free drum slots, lowest first.

        Returns how many were made (fewer if the drum is full)."""
        if n <= 0:
            return 0
        world = bpos + self.slots @ brot.T
        idx = self.active_index()
        free = _free_slots(world, self.pos, idx, self.radius, 1.9 * self.radius,
                           self._start, self._count)
        # a slot buried in the heightfield is not free either
        free &= world[:, 2] - self.radius > _heights(heights, world[:, 0], world[:, 1], res)
        order = np.flatnonzero(free)[np.argsort(world[free, 2])]
        idle = np.flatnonzero(~self.active)
        m = min(n, len(order), len(idle))
        if m == 0:
            return 0
        k = idle[:m]
        self.pos[k] = world[order[:m]]
        self.prev[k] = self.pos[k]
        self.vel[k] = velocity
        self.active[k] = True
        self.still[k] = 0.0
        self.contact[k] = 0
        return m

    def emit(self, points, velocities):
        """Create particles at ``points`` moving at ``velocities`` -- sand
        thrown clear of the bed. Returns how many were made (fewer if the
        pool is short)."""
        points = np.asarray(points, float).reshape(-1, 3)
        idle = np.flatnonzero(~self.active)
        m = min(len(points), len(idle))
        if m == 0:
            return 0
        k = idle[:m]
        self.pos[k] = points[:m]
        self.prev[k] = points[:m]
        self.vel[k] = np.asarray(velocities, float).reshape(-1, 3)[:m]
        self.active[k] = True
        self.still[k] = 0.0
        self.contact[k] = 0
        return m

    def remove(self, k):
        """Retire particles ``k``."""
        self.active[k] = False
        self.vel[k] = 0.0

    def step(self, dt, bpos, brot, bvel, bomg, heights, res):
        """Advance all live particles by ``dt``; returns the (force, torque)
        the load puts on the bucket, world frame, torque about ``bpos``."""
        idx = self.active_index()
        if len(idx) == 0:
            self.force[:] = 0.0
            self.torque[:] = 0.0
            return self.force, self.torque
        bpos = np.ascontiguousarray(bpos, dtype=np.float64)
        brot = np.ascontiguousarray(brot, dtype=np.float64)
        _step(self.pos, self.vel, self.prev, idx, dt, self.radius, self.iterations, 9.81,
              bpos, brot,
              np.ascontiguousarray(bvel, dtype=np.float64),
              np.ascontiguousarray(bomg, dtype=np.float64),
              self.shell, self.lips, self.plates, self.plate_poly, self.plate_nvert,
              heights, res, self.length, self.width,
              self.mu_pp, self.mu_pb, self.mu_pg, self.contact,
              self._start, self._count, self._delta, self._cnt, self._vel0)
        y_lo, y_hi = self.y_range
        _reaction(self.pos, self.vel, self._vel0, idx, self.contact, self.still,
                  bpos, brot, self.envelope, y_lo, y_hi, self.mass, dt, 9.81, self._out)
        # PBD accelerations are noisy step to step; the servo answers to the
        # load, not the jitter (20 ms).
        a = min(1.0, dt / 0.02)
        self.force += a * (self._out[:3] - self.force)
        self.torque += a * (self._out[3:] - self.torque)
        return self.force, self.torque


def _simplify(poly, tol):
    """Drop outline vertices that bend it by less than ``tol`` metres.

    The CAD section is a finely tessellated arc; 160 vertices cost more to
    test than they are worth.
    """
    pts = [tuple(p) for p in poly]
    changed = True
    while changed and len(pts) > 8:
        changed = False
        for k in range(len(pts)):
            a, b, c = pts[k - 1], pts[k], pts[(k + 1) % len(pts)]
            ex, ez = c[0] - a[0], c[1] - a[1]
            length = math.hypot(ex, ez)
            if length < 1e-9:
                continue
            if abs(ex * (b[1] - a[1]) - ez * (b[0] - a[0])) / length < tol:
                del pts[k]
                changed = True
                break
    return np.array(pts)


def _heights(h, xs, ys, res):
    """Vectorised bilinear heightfield lookup."""
    nrow, ncol = h.shape
    fx = np.clip(xs / res, 0, ncol - 1.001)
    fy = np.clip(ys / res, 0, nrow - 1.001)
    j, i = fx.astype(int), fy.astype(int)
    tx, ty = fx - j, fy - i
    top = h[i, j] * (1 - tx) + h[i, j + 1] * tx
    bot = h[i + 1, j] * (1 - tx) + h[i + 1, j + 1] * tx
    return top * (1 - ty) + bot * ty
