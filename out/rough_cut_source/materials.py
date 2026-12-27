"""Procedural PBR textures (numpy / scipy / cv2 only). Everything lives on a torus, so every map tiles seamlessly.

Height fields are built in METRES and differentiated at true scale, so normals carry physically sized relief.
Row 0 = v 0 = bottom of a wall: 'down' (gravity) is towards row 0; streaks start high and fade downwards.
nrh = normal.x (+column), normal.y (+row), roughness, height (0 low .. 255 high).
`python3 materials.py [names...]` rebuilds and writes cache/materials_<name>.npz + log/materials_*.png.
"""
import os, sys, time
import numpy as np, cv2
import config as C

VERSION = 5
SIZES = dict(stone_ashlar=(2048, 2.4), stone_carved=(2048, 1.2), wood_old=(1024, 1.0), metal_old=(1024, 0.3),
             cloth_wet=(1024, 0.25), skin_pale=(1024, 0.25), grime=(1024, 4.0))
_fc = {}

# ================================================================ periodic building blocks
def _freq(n):
    if n not in _fc: _fc[n] = (np.fft.rfftfreq(n, 1 / n)[None, :].astype('f4'), np.fft.fftfreq(n, 1 / n)[:, None].astype('f4'))
    return _fc[n]

def noise(n, seed, lo, hi, beta=1.0, ax=1.0, ay=1.0):
    """Band-limited gaussian noise, zero mean / unit std. lo..hi in cycles per tile, amplitude ~ f^-beta (per octave).
    ax > 1 makes features ax times longer along +column, ay > 1 longer along +row (vertical)."""
    import scipy.fft as sf
    fx, fy = _freq(n); f = np.sqrt((fx * ax) ** 2 + (fy * ay) ** 2); f[0, 0] = 1e-3
    A = f ** (-beta - 1) / (1 + (lo / f) ** 6) / (1 + (f / hi) ** 6); A[0, 0] = 0
    r = np.random.RandomState(C.SEED * 1000 + seed).normal(size=(n, n)).astype('f4')
    z = sf.irfft2(sf.rfft2(r, workers=2) * A, s=(n, n), workers=2)
    return ((z - z.mean()) / z.std()).astype('f4')

def warp(img, dx, dy, interp=cv2.INTER_CUBIC):
    """periodic lookup img(col + dx, row + dy), offsets in pixels"""
    n = img.shape[0]; c, r = np.meshgrid(np.arange(n, dtype='f4'), np.arange(n, dtype='f4'))
    return cv2.remap(img, ((c + dx) % n).astype('f4'), ((r + dy) % n).astype('f4'), interp, borderMode=cv2.BORDER_WRAP)

def blur(img, s, sy=None):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, (s if sy is None else sy, s), mode='wrap', truncate=3.0)

def worley(n, count, seed, k=2, wx=None, wy=None, stretch=1.0):
    """(F1.., ids) on the torus; distances in tile units. wx, wy = domain warp in tile units."""
    from scipy.spatial import cKDTree
    r = np.random.RandomState(C.SEED * 1000 + seed); P = r.uniform(0, 1, (count, 2)); P[:, 1] /= stretch
    x, y = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n)
    if wx is not None: x, y = x + wx, y + wy
    Q = np.stack([x % 1.0, (y % 1.0) / stretch], -1).reshape(-1, 2) % [1.0, 1.0 / stretch]
    d, i = cKDTree(P, boxsize=[1.0, 1.0 / stretch]).query(Q, k=k, workers=2)
    return d.reshape(n, n, -1).astype('f4'), i.reshape(n, n, -1), r

def sm(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def lerp(a, b, t):
    return a + (b - a) * (t[..., None] if np.ndim(a) != np.ndim(t) or np.ndim(b) != np.ndim(t) else t)

def pits(n, count, seed, rmin, rmax, power=3.0, rough=0.25):
    """rounded, irregular pits: depth 0..1. radii in tile units, few big / many small."""
    w = noise(n, seed + 1, 20, 200, 0.8) * rmin * rough; w2 = noise(n, seed + 2, 20, 200, 0.8) * rmin * rough
    d, i, r = worley(n, count, seed, 1, w, w2); rad = rmin + (rmax - rmin) * r.uniform(0, 1, count) ** power
    q = d[..., 0] / rad[i[..., 0]].astype('f4'); return np.clip(1 - q * q, 0, 1) ** 0.7

def cracks(n, count, seed, width, warp_amp=0.02, keep=0.4):
    """hairline crack network from warped voronoi borders, broken up by a mask. 0..1; width in tile units"""
    wx = noise(n, seed + 1, 2, 90, 1.0) * warp_amp; wy = noise(n, seed + 2, 2, 90, 1.0) * warp_amp
    d, i, r = worley(n, count, seed, 2, wx, wy)
    a, b = np.minimum(i[..., 0], i[..., 1]), np.maximum(i[..., 0], i[..., 1]); h = ((a * 7919 + b * 104729) % 1009) / 1009.0     # keep only some borders
    m = sm(noise(n, seed + 3, 1, 10, 1.0), -0.3, 0.5) * (h < keep)
    return np.clip(1 - (d[..., 1] - d[..., 0]) / (2 * width), 0, 1) * m

def normal(h, size, strength=1.0):
    """tangent-space normal.xy of a height field in metres (periodic central differences)"""
    c = size / h.shape[0] * 2; gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / c * strength; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / c * strength
    l = 1 / np.sqrt(1 + gx * gx + gy * gy); return -gx * l, -gy * l

def cavity(h, sig):
    """signed local height: < 0 in recesses, > 0 on proud edges (metres)"""
    return h - blur(h, sig)

def srgb(x):
    x = np.clip(x, 0, 1); return np.where(x < 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)

def pack(alb, h, rough, size, strength=1.0, seed=0):
    nx, ny = normal(h, size, strength); a, b = np.percentile(h, (0.3, 99.7)); hh = np.clip((h - a) / (b - a + 1e-9), 0, 1)
    d = np.random.RandomState(seed).uniform(-0.5, 0.5, alb.shape)
    u = lambda v: np.clip(v * 255 + 0.5, 0, 255).astype('u1')
    A = np.clip(srgb(alb) * 255 + 0.5 + d * 0.8, 0, 255).astype('u1')
    return dict(albedo=A, nrh=np.stack([u(nx * 0.5 + 0.5), u(ny * 0.5 + 0.5), u(np.clip(rough, 0.02, 1)), u(hh)], -1), size=float(size))

def col(*c): return np.array(c, 'f4')

# ================================================================ limestone
def _lime_surface(n, size, seed):
    """fine weathered limestone micro relief (metres) + pit mask + crack mask"""
    s = size
    und = noise(n, seed, 2.0 * s, 14 * s, 1.0) * 0.0011                                    # slow undulation
    grain = noise(n, seed + 1, 60 * s, 420 * s, 0.35) * 0.00016                            # granular grit
    bed = noise(n, seed + 2, 14 * s, 170 * s, 0.7, ax=3.4, ay=1.0) * 0.00020              # faint bedding planes
    ero = noise(n, seed + 3, 5 * s, 120 * s, 0.75); ero = np.minimum(ero, 0.35) * 0.0007    # eroded patches: flat plateaus, scooped lows
    p1 = pits(n, int(420 * s * s), seed + 10, 0.0012 / s, 0.0085 / s, 4.0)
    p2 = pits(n, int(9000 * s * s), seed + 20, 0.0007 / s, 0.0022 / s, 2.0)
    pm = sm(noise(n, seed + 30, 1.5 * s, 12 * s, 0.8), -0.5, 1.0)
    ck = cracks(n, max(int(9 * s * s), 3), seed + 40, 0.0007 / s, 0.022 / s, 0.35)
    h = und + grain + bed + ero - p1 * 0.0022 * (0.35 + 0.65 * pm) - p2 * 0.0007 * pm - ck * 0.0016
    return h.astype('f4'), np.maximum(p1 * (0.35 + 0.65 * pm), p2 * pm * 0.7), ck

def _ashlar_layout(n, size, seed):
    """running-bond block layout. returns signed distance to the joint centre line (m), block id, local u, v (0..1)"""
    r = np.random.RandomState(C.SEED * 1000 + seed)
    hs = r.uniform(0.30, 0.40, 7); hs *= size / hs.sum(); ye = np.concatenate([[0], np.cumsum(hs)])
    m = size / n; c, q = np.meshgrid((np.arange(n) + 0.5) * m, (np.arange(n) + 0.5) * m)
    wx = noise(n, seed + 1, 4, 60, 1.1) * 0.0016 + noise(n, seed + 2, 60, 500, 0.6) * 0.0007                                 # hand-cut, slightly wandering edges
    wy = noise(n, seed + 3, 4, 60, 1.1) * 0.0014 + noise(n, seed + 4, 60, 500, 0.6) * 0.0007
    x, y = (c + wx) % size, (q + wy) % size
    row = np.clip(np.searchsorted(ye, y, side='right') - 1, 0, 6); dist = np.minimum(y - ye[row], ye[row + 1] - y); vv = (y - ye[row]) / hs[row]
    bid = np.zeros((n, n), 'i4'); uu = np.zeros((n, n), 'f4'); dx = np.zeros((n, n), 'f4'); bl = np.zeros((n, n), 'f4'); nb = 0; prev = np.array([])
    for i in range(7):
        for _ in range(200):                                                      # joints must not line up with the course below
            k = r.randint(3, 6); L = r.uniform(0.7, 1.5, k); L *= size / L.sum(); e = np.sort((np.cumsum(L) + r.uniform(0, size)) % size)
            d = np.abs(e[:, None] - prev[None]) if len(prev) else np.ones((1, 1)); d = np.minimum(d, size - d)
            if L.min() > 0.36 and L.max() < 0.95 and d.min() > 0.11: break
        prev = e; M = row == i; xx = x[M]; j = np.searchsorted(e, xx, side='right') - 1; a = np.where(j < 0, e[-1] - size, e[np.maximum(j, 0)]); b = np.where(j < 0, e[0], np.where(j + 1 < k, e[(j + 1) % k], e[0] + size))
        dx[M] = np.minimum(xx - a, b - xx); uu[M] = (xx - a) / (b - a); bl[M] = b - a; bid[M] = nb + (j % k); nb += k
    rad = 0.012; ax, ay = np.maximum(rad - dx, 0), np.maximum(rad - dist, 0)         # rounded corners
    d = np.where((ax > 0) & (ay > 0), rad - np.hypot(ax, ay), np.minimum(dx, dist))
    return d.astype('f4'), bid, uu, vv.astype('f4'), nb, r

def _lime_colour(n, size, seed, h, pit, ck, base):
    """weathering shared by both limestones: patina, dirt in recesses, rubbed edges, lichen, deposits"""
    s = size; cav = cavity(h, 0.0045 / s * n)
    v = noise(n, seed + 60, max(1.5 * s, 3.0), 50 * s, 0.7); w = noise(n, seed + 61, 4 * s, 200 * s, 0.7); f = noise(n, seed + 62, 90 * s, 420 * s, 0.2)
    a = base * (1 + 0.085 * v + 0.075 * w + 0.055 * f)[..., None]
    hue = noise(n, seed + 63, max(1.2 * s, 2.6), 16 * s, 0.8); a = a * (1 + hue[..., None] * col(0.035, 0.005, -0.045))
    a = lerp(a, a * col(0.42, 0.40, 0.37), sm(-cav, 0.00015, 0.0013) * 0.75)            # soot and silt held in the recesses
    a = lerp(a, a * col(1.22, 1.20, 1.16), sm(cav, 0.0002, 0.0010) * 0.55)              # rubbed, paler high spots
    a = lerp(a, a * 0.36, np.clip(pit * 1.1, 0, 1) * 0.6); a = lerp(a, a * 0.22, ck * 0.85)
    st = noise(n, seed + 64, 5 * s, 110 * s, 0.7, ax=1.0, ay=11.0); stm = sm(noise(n, seed + 65, 1.2 * s, 6 * s, 1.0), 0.0, 1.4)   # run-off
    a = lerp(a, a * col(0.52, 0.53, 0.50), sm(st, 0.35, 1.9) * stm * 0.6)
    ef = sm(noise(n, seed + 66, 6 * s, 220 * s, 0.75) + 0.5 * v, 1.25, 2.3); a = lerp(a, col(0.46, 0.45, 0.42) * (1 + 0.05 * f[..., None]), ef * 0.42)      # lime efflorescence
    return a, cav, ef, sm(st, 0.35, 1.9) * stm

def _lichen(n, size, seed, count, rmin, rmax):
    w = noise(n, seed + 1, 20 * size, 260 * size, 0.7) * 0.0016 / size; d, i, r = worley(n, count, seed, 1, w, np.roll(w, 211, 0))
    rad = (rmin + (rmax - rmin) * r.uniform(0, 1, count) ** 4) / size; keep = r.uniform(0, 1, count) < 0.55
    q = d[..., 0] / rad[i[..., 0]]; return (sm(1 - q, 0.0, 0.35) * (0.45 + 0.55 * sm(q, 0.3, 0.85)) * keep[i[..., 0]]).astype('f4'), r.uniform(0, 1, count)[i[..., 0]].astype('f4')

def stone_ashlar():
    n, size = SIZES['stone_ashlar']; sd = 100; m = size / n
    d, bid, u, v, nb, r = _ashlar_layout(n, size, sd)
    h0, pit, ck = _lime_surface(n, size, sd + 100)
    joint = 0.0036 + 0.0011 * noise(n, sd + 5, 3, 40, 0.9)                                            # half width 2.5 - 5 mm
    chip = sm(noise(n, sd + 6, 30, 260, 0.75), 0.75, 2.2) * 0.011 + sm(noise(n, sd + 7, 8, 60, 0.8), 1.35, 2.4) * 0.016      # spalled arrises
    e = d - joint - chip; face = sm(e, -0.0007, 0.0035)
    # per block: proud/recessed, slightly tilted, own tooling direction and strength
    off, tx, ty = r.normal(0, 0.0016, nb), r.normal(0, 0.0022, nb), r.normal(0, 0.0018, nb)
    block = off[bid] + tx[bid] * (u - 0.5) + ty[bid] * (v - 0.5); pillow = -0.0022 * np.exp(-np.maximum(e, 0) / 0.012)
    c, q = np.meshgrid(np.arange(n) * m, np.arange(n) * m); tool = np.zeros((n, n), 'f4')
    ang, fr, amp = np.radians(r.choice([38, 52, -45, 62, 84, -60], nb) + r.normal(0, 7, nb)), r.uniform(95, 150, nb), np.clip(r.normal(0.55, 0.4, nb), 0, 1.1)
    jit = noise(n, sd + 8, 8, 70, 0.9); wear = sm(noise(n, sd + 9, 2, 26, 0.9), -0.9, 0.9)
    ph = (c * np.cos(ang[bid]) + q * np.sin(ang[bid])) * fr[bid] + jit * 0.45 + r.uniform(0, 1, nb)[bid]; saw = ph - np.floor(ph)
    stroke = sm(noise(n, sd + 11, 10, 70, 0.6), -1.0, 0.4); tool = (np.minimum(saw / 0.72, (1 - saw) / 0.28) - 0.5) * 0.00085 * amp[bid] * wear * stroke
    stone = block + pillow + h0 * 0.95 + tool
    mort_n = noise(n, sd + 12, 60, 700, 0.45); lost = sm(noise(n, sd + 13, 5, 60, 0.9), 0.3, 1.4)
    mortar = -0.0050 - 0.0055 * lost + mort_n * 0.0007 + noise(n, sd + 14, 20, 160, 0.8) * 0.0008
    h = np.where(face > 0, lerp(np.minimum(mortar, stone), stone, face), mortar).astype('f4')
    pal = np.array([[.315, .280, .215], [.270, .255, .222], [.235, .232, .214], [.222, .236, .196], [.345, .305, .235], [.195, .190, .176], [.285, .262, .205], [.250, .262, .228]])
    pick = pal[r.choice(len(pal), nb, p=[.18, .2, .15, .1, .1, .09, .1, .08])] * r.lognormal(0, 0.10, (nb, 1)); pick = pick * 0.70 + pal.mean(0) * 0.30; base = pick[bid].astype('f4')
    a, cav, ef, st = _lime_colour(n, size, sd + 100, h, pit * face, ck * face, base)
    edge = np.exp(-np.maximum(e, 0) / 0.014) * face; a = lerp(a, a * col(0.62, 0.60, 0.55), edge * 0.45 * sm(jit, -1.2, 0.6))              # grime creeping in from the joints
    fresh = sm(chip, 0.0035, 0.009) * sm(e, -0.001, 0.002) * np.exp(-np.maximum(e, 0) / 0.006); a = lerp(a, a * 1.35, fresh * 0.5)
    mc = col(0.205, 0.190, 0.160) * (1 + 0.13 * mort_n + 0.10 * noise(n, sd + 15, 3, 40, 0.9))[..., None]; mc = lerp(mc, mc * 0.33, lost * 0.8)
    a = lerp(mc, a, face)
    li, lt = _lichen(n, size, sd + 300, 1700, 0.002, 0.016); lm = sm(noise(n, sd + 16, 2, 12, 0.9), 0.2, 1.3) * li
    a = lerp(a, lerp(np.broadcast_to(col(.33, .345, .27), a.shape), np.broadcast_to(col(.21, .235, .145), a.shape), lt), lm * 0.55); h = h + lm * 0.0003
    ro = 0.80 + 0.045 * noise(n, sd + 17, 10, 300, 0.5) - 0.16 * st + 0.06 * ef + 0.08 * (1 - face)
    return pack(a, h, np.clip(ro, 0.5, 0.97), size, 1.15, 1)

def stone_carved():
    n, size = SIZES['stone_carved']; sd = 600
    h, pit, ck = _lime_surface(n, size, sd); g = noise(n, sd + 80, 120, 900, 0.15); h = h * 0.9 + g * 0.00007
    soft = noise(n, sd + 81, 5, 60, 0.9, ax=2.8, ay=1.0); h = h + np.minimum(soft, 0.5) * 0.00045                               # differential weathering along the beds
    base = np.broadcast_to(col(.290, .268, .218), (n, n, 3)); t = noise(n, sd + 82, 3.5, 40, 0.6)
    base = lerp(lerp(base, np.broadcast_to(col(.232, .235, .205), base.shape), sm(t, -0.2, 1.8) * 0.75), np.broadcast_to(col(.335, .298, .228), base.shape), sm(-t, 0.2, 2.0) * 0.75)
    a, cav, ef, st = _lime_colour(n, size, sd, h, pit, ck, base)
    li, lt = _lichen(n, size, sd + 300, 1500, 0.0012, 0.009); lm = sm(noise(n, sd + 83, 2, 14, 0.9), 0.0, 1.2) * li
    a = lerp(a, lerp(np.broadcast_to(col(.35, .355, .29), a.shape), np.broadcast_to(col(.20, .215, .135), a.shape), lt), lm * 0.5); h = h + lm * 0.00025
    ro = 0.79 + 0.05 * noise(n, sd + 84, 8, 300, 0.5) - 0.17 * st + 0.05 * ef
    return pack(a, h.astype('f4'), np.clip(ro, 0.5, 0.96), size, 1.15, 2)

# ================================================================ oak
def wood_old():
    n, size = SIZES['wood_old']; sd = 1100
    # growth rings: a slowly wandering coordinate across the board, grain runs along the columns
    w = noise(n, sd, 1, 7, 1.3, ax=3.2, ay=1.0); w2 = noise(n, sd + 1, 4, 40, 1.1, ax=6, ay=1.0)
    y = np.arange(n)[:, None] / n; q = y * 31 + w * 1.15 + w2 * 0.20; ring = q - np.floor(q); late = sm(ring, 0.25, 0.92) * (1 - sm(ring, 0.93, 1.0))
    rid = np.random.RandomState(sd).normal(size=31)[np.floor(q).astype(int) % 31]
    fib = noise(n, sd + 2, 40, 500, -0.1, ax=20, ay=1.0); fib2 = noise(n, sd + 3, 12, 160, 0.5, ax=16, ay=1.0)
    pore = sm(noise(n, sd + 4, 90, 460, -0.1, ax=15, ay=1.0), 0.95, 1.9) * (0.35 + 0.65 * (1 - late))                  # open vessels in the early wood
    # drying checks: long, thin, tapering
    ck0 = noise(n, sd + 5, 6, 90, 0.35, ax=34, ay=1.0); cm = sm(noise(n, sd + 6, 1, 7, 0.9, ax=2.2, ay=1.0), 0.1, 1.2); check = sm(ck0, 2.05, 2.75) * cm
    big = sm(noise(n, sd + 7, 7, 80, 0.4, ax=20, ay=1.0) - 0.9 * sm(-cm, -0.5, 0.0), 2.5, 3.2)
    check = np.maximum(check, big)
    swell = noise(n, sd + 8, 2, 16, 1.0, ax=2.5, ay=1.0); wear = sm(noise(n, sd + 9, 1.5, 10, 1.0), 0.2, 1.6)
    h = late * 0.00055 * (1 - 0.6 * wear) + fib * 0.00010 + fib2 * 0.00016 + swell * 0.0006 - pore * 0.00055 - check * 0.0034
    dents = pits(n, 60, sd + 30, 0.003, 0.012, 3.0); h = h - dents * 0.0006
    base = lerp(np.broadcast_to(col(.092, .060, .036), (n, n, 3)), np.broadcast_to(col(.050, .031, .019), (n, n, 3)), late)
    base = base * (1 + 0.10 * rid + 0.15 * fib2 + 0.17 * fib + 0.12 * noise(n, sd + 10, 1.5, 9, 1.0))[..., None]
    grey = sm(noise(n, sd + 11, 2, 60, 0.9, ax=5), 0.1, 1.9); base = lerp(base, col(.100, .092, .078) * (1 + 0.16 * fib)[..., None], grey * 0.50)       # silvered, water-leached fibre
    base = lerp(base, base * col(1.45, 1.36, 1.22), wear * 0.40)
    grime = sm(-cavity(h.astype('f4'), 6), 0.00005, 0.0006); base = lerp(base, np.broadcast_to(col(.013, .011, .009), base.shape), np.clip(grime * 0.75 + pore * 0.5 + check * 0.95, 0, 1))
    mould = sm(noise(n, sd + 12, 6, 180, 0.7), 1.3, 2.4); base = lerp(base, np.broadcast_to(col(.075, .085, .060), base.shape), mould * 0.28)
    ro = 0.62 + 0.09 * fib2 * 0.6 - 0.15 * wear + 0.22 * grime + 0.12 * grey + 0.05 * noise(n, sd + 13, 4, 60, 0.7)
    return pack(np.clip(base, .006, 1), h.astype('f4'), np.clip(ro, 0.33, 0.95), size, 1.2, 3)

# ================================================================ iron
def metal_old():
    n, size = SIZES['metal_old']; sd = 1500
    ham = noise(n, sd, 3, 14, 0.6) * 0.00035; fine = noise(n, sd + 1, 50, 400, 0.3)
    rm = noise(n, sd + 2, 2.0, 320, 0.45) + 0.35 * noise(n, sd + 8, 1.5, 6, 0.8); rust = sm(rm + 0.25 * noise(n, sd + 3, 60, 400, 0.3), 0.55, 2.1); deep = sm(rm, 1.4, 2.6); halo = sm(blur(rm.astype('f4'), 9), 0.0, 0.9)
    pt = pits(n, 2600, sd + 10, 0.0012, 0.0065, 3.0); ptm = 0.25 + 0.75 * sm(noise(n, sd + 4, 3, 24, 0.8), -0.4, 0.9)
    flake = noise(n, sd + 5, 18, 160, 0.6); scale = rust * (0.00016 + 0.00012 * flake + 0.00005 * fine)
    scr = np.zeros((n, n), 'f4'); r = np.random.RandomState(sd)                                                      # scratches drawn on a 3x3 torus
    for _ in range(170):
        a = r.normal(0.5, 0.55); L = r.uniform(0.03, 0.35) * n; p = r.uniform(0, n, 2); b = p + L * np.array([np.cos(a), np.sin(a)]); mid = (p + b) / 2 + r.normal(0, 0.03, 2) * L
        t = np.linspace(0, 1, 14)[:, None]; P = (1 - t) ** 2 * p + 2 * t * (1 - t) * mid + t * t * b; g = float(r.uniform(0.25, 1.0))
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                Q = P + (ox, oy)
                if Q[:, 0].max() < 0 or Q[:, 1].max() < 0 or Q[:, 0].min() > n or Q[:, 1].min() > n: continue
                lay = np.zeros_like(scr); cv2.polylines(lay, [np.round(Q * 16).astype('i4')], False, g, 1, cv2.LINE_AA, 4); scr = np.maximum(scr, lay)
    scr = scr * (1 - 0.8 * rust)
    h = ham + fine * 0.000012 * (1 + 2 * rust) + scale - pt * ptm * 0.00028 - scr * 0.00005 - deep * 0.00012 * (1 + 0.5 * flake)
    v = noise(n, sd + 6, 3, 60, 0.8); a = col(.040, .038, .037) * (1 + 0.20 * v + 0.10 * fine)[..., None]
    rc = lerp(np.broadcast_to(col(.112, .050, .022), (n, n, 3)), np.broadcast_to(col(.064, .026, .014), (n, n, 3)), sm(flake + 0.5 * fine, -1.0, 1.0))
    rc = lerp(rc, np.broadcast_to(col(.185, .088, .032), rc.shape), sm(noise(n, sd + 7, 20, 260, 0.6), 1.0, 2.2) * 0.8); a = lerp(a, np.broadcast_to(col(.062, .040, .027), a.shape), halo * 0.55); a = lerp(a, rc, rust * 0.82)
    a = lerp(a, a * 0.4, pt * ptm * 0.7); a = lerp(a, np.broadcast_to(col(.17, .165, .155), a.shape), scr * 0.6)
    worn = sm(cavity(h.astype('f4'), 16), 0.00004, 0.00020) * (1 - rust); a = lerp(a, np.broadcast_to(col(.11, .105, .10), a.shape), worn * 0.45)
    ro = 0.47 + 0.05 * v + 0.30 * rust + 0.12 * pt * ptm - 0.10 * worn - 0.05 * scr + 0.02 * fine
    return pack(a, h.astype('f4'), np.clip(ro, 0.35, 0.82), size, 1.2, 4)

# ================================================================ cloth
def cloth_wet():
    n, size = SIZES['cloth_wet']; sd = 1900; K = 116                          # 116 threads over 25 cm (~2.2 mm yarn), 2/2 twill
    wx = noise(n, sd, 2, 26, 1.0) * 0.0032 + noise(n, sd + 1, 30, 120, 0.4) * 0.0006; wy = noise(n, sd + 2, 2, 26, 1.0) * 0.0032 + noise(n, sd + 3, 30, 120, 0.4) * 0.0006
    x, y = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n); u, v = (x + wx) * K, (y + wy) * K; iu, iv = np.floor(u).astype(int), np.floor(v).astype(int); fu, fv = u - iu - 0.5, v - iv - 0.5
    r = np.random.RandomState(sd); tw, tf = r.normal(1, 0.13, K), r.normal(1, 0.13, K)
    over = lambda a, b: ((a + b) % 4 < 2)                                     # 2/2 twill: which system lies on top
    warp_h = np.sqrt(np.clip(1 - (fu / (0.54 * tw[iu % K])) ** 2, 0, 1)); weft_h = np.sqrt(np.clip(1 - (fv / (0.54 * tf[iv % K])) ** 2, 0, 1))
    lift_u = np.cos(((v - 0.5 + iu) / 4) * 2 * np.pi - np.pi / 4); H1 = warp_h * 0.75 + 0.42 * lift_u; H2 = weft_h * 0.75 - 0.42 * np.cos(((u - 0.5 + iv) / 4) * 2 * np.pi - np.pi / 4)
    top = H1 > H2; H = np.maximum(H1, H2); tid = np.where(top, r.normal(size=K)[iu % K], r.normal(size=K)[iv % K])
    ply = np.where(top, np.sin((v * 1.6 + fu * 2.2) * 2 * np.pi), np.sin((u * 1.6 + fv * 2.2) * 2 * np.pi))          # yarn twist
    fuzz = noise(n, sd + 4, 90, 480, 0.1); felt = sm(noise(n, sd + 5, 4, 70, 0.7), -1.1, 1.1)                       # fulled, matted areas hide the weave
    wv = (H - 0.6) * 0.00026 + ply * 0.000026
    wv = lerp(wv, blur(wv.astype('f4'), 2.2) * 0.8 + fuzz * 0.00004, felt * 0.62)
    pill = pits(n, 900, sd + 30, 0.0016, 0.0052, 3.0, 0.5); pr = sm(noise(n, sd + 6, 2, 14, 0.8), 0.1, 1.3); pill = pill * pr
    cr = noise(n, sd + 7, 2, 12, 1.0); fo = noise(n, sd + 8, 2.5, 26, 1.25, ax=1, ay=2.6); crease = blur(np.maximum(1 - np.abs(fo) / 0.30, 0).astype('f4') ** 2, 5) * sm(cr, -0.4, 1.0)             # soft fold memory
    h = wv + fuzz * 0.000026 + pill * 0.00032 + noise(n, sd + 9, 3, 18, 1.0) * 0.00042 + crease * 0.00040
    wet = sm(noise(n, sd + 10, 3, 60, 0.7) - 0.15 * pill, -0.55, 0.75)
    a = col(.046, .040, .034) * (1 + 0.07 * tid + 0.16 * fuzz + 0.13 * noise(n, sd + 11, 4, 60, 0.6))[..., None]
    a = lerp(a, a * col(1.35, 1.32, 1.25), np.clip(pill * 0.6 + sm(crease, 0.3, 1) * 0.5, 0, 1)); a = lerp(a, a * 0.55, sm(0.45 - H, 0, 0.5) * (1 - 0.5 * felt)); a = lerp(a, a * col(0.50, 0.51, 0.54), wet * 0.55)
    mud = sm(noise(n, sd + 12, 3, 90, 0.8), 1.1, 2.3); a = lerp(a, np.broadcast_to(col(.070, .058, .042), a.shape), mud * 0.5)
    ro = lerp(0.84 + 0.03 * fuzz, 0.40 + 0.05 * fuzz, wet) + 0.05 * mud
    return pack(np.clip(a, .008, 1), h.astype('f4'), np.clip(ro, 0.35, 0.90), size, 1.1, 5)

# ================================================================ skin
def skin_pale():
    n, size = SIZES['skin_pale']; sd = 2300; s = size
    w1, w2 = noise(n, sd, 3, 40, 1.0) * 0.006, noise(n, sd + 1, 3, 40, 1.0) * 0.006
    d, i, _ = worley(n, 9000, sd + 2, 2, w1, w2); fur = np.clip(1 - (d[..., 1] - d[..., 0]) / 0.0052, 0, 1) ** 1.6           # fine polygonal furrows (~2.5 mm)
    d2, _, _ = worley(n, 1500, sd + 3, 2, w1 * 1.6, w2 * 1.6, 2.4); fur2 = np.clip(1 - (d2[..., 1] - d2[..., 0]) / 0.0075, 0, 1) ** 1.8      # directional primary lines
    q = noise(n, sd + 4, 7, 46, 0.9, ax=3.6, ay=1.0) + noise(n, sd + 5, 20, 70, 0.9, ax=3, ay=1.0) * 0.25                              # waterlogged wrinkling, like fingertips after a long bath
    wr = np.abs(q); wrm = sm(noise(n, sd + 6, 1.5, 9, 1.0), -0.2, 1.3); valley = blur((np.exp(-(wr / 0.34) ** 1.5) * wrm).astype('f4'), 2.4)
    po = pits(n, 5200, sd + 10, 0.0011, 0.0027, 2.0, 0.3)
    h = -fur * 0.000030 - fur2 * 0.000045 - po * 0.00008 - valley * 0.00042 + noise(n, sd + 7, 2, 16, 1.2) * 0.00045 + noise(n, sd + 8, 80, 420, 0.2) * 0.000012
    base = np.broadcast_to(col(.430, .425, .392), (n, n, 3)) * (1 + 0.05 * noise(n, sd + 9, 3, 60, 0.8) + 0.03 * noise(n, sd + 12, 60, 400, 0.2))[..., None]
    b1 = sm(noise(n, sd + 13, 1.5, 18, 0.9), 0.0, 1.8); base = lerp(base, np.broadcast_to(col(.300, .270, .300), base.shape), b1 * 0.70)          # livid blotches
    b2 = sm(noise(n, sd + 14, 2, 24, 0.9), 0.6, 2.0); base = lerp(base, np.broadcast_to(col(.360, .375, .285), base.shape), b2 * 0.40)            # greenish-yellow decay tint
    # branching veins: thin zero crossings of two warped fields, blurred because they lie under the surface
    vf = noise(n, sd + 15, 2.5, 12, 1.3) + 0.07 * noise(n, sd + 16, 10, 40, 1.1); vf2 = noise(n, sd + 17, 5, 20, 1.2) + 0.07 * noise(n, sd + 18, 14, 50, 1.0)
    grad = lambda f: np.hypot(np.roll(f, -1, 0) - np.roll(f, 1, 0), np.roll(f, -1, 1) - np.roll(f, 1, 1)) * 0.5 + 1e-3
    ve = np.exp(-(np.abs(vf) / grad(vf) / 3.4) ** 2) * sm(noise(n, sd + 19, 1.5, 7, 0.9), -0.4, 0.9); ve2 = np.exp(-(np.abs(vf2) / grad(vf2) / 2.6) ** 2) * sm(noise(n, sd + 20, 2, 9, 0.9), -0.1, 1.0)
    vein = np.clip(blur(ve.astype('f4'), 3.0) * 1.05 + blur(ve2.astype('f4'), 1.9) * 0.70, 0, 1); h = h + blur(ve.astype('f4'), 5) * 0.00022
    base = lerp(base, np.broadcast_to(col(.170, .185, .250), base.shape), vein * 0.60)
    base = lerp(base, base * col(.60, .54, .54), np.clip(valley * 0.42 + fur2 * 0.14 + fur * 0.10, 0, 1)); base = lerp(base, base * col(.45, .40, .38), po * 0.35)
    spot = pits(n, 130, sd + 40, 0.0014, 0.007, 3.0, 0.5); base = lerp(base, np.broadcast_to(col(.150, .105, .098), base.shape), spot * 0.5)       # petechiae, small dark lesions
    slough = sm(noise(n, sd + 21, 5, 160, 0.75), 1.35, 1.75); base = lerp(base, np.broadcast_to(col(.500, .490, .455), base.shape), slough * 0.30); h = h + blur(slough.astype('f4'), 2) * 0.00003    # macerated white film lifting
    ro = 0.47 + 0.05 * noise(n, sd + 22, 4, 60, 0.8) + 0.07 * fur2 - 0.07 * b1 + 0.08 * slough + 0.05 * valley
    return pack(base, h.astype('f4'), np.clip(ro, 0.34, 0.62), size, 1.25, 6)

# ================================================================ masks, volume noise
def grime():
    n, size = SIZES['grime']; sd = 2700
    a = noise(n, sd, 1.8, 220, 0.80); a = warp(a, noise(n, sd + 1, 2, 12, 1) * 13, noise(n, sd + 2, 2, 12, 1) * 13); R = sm(a, -1.5, 1.7)
    # streaks: each starts at a point (high row) and runs down (towards row 0), widening and fading
    r = np.random.RandomState(sd); G = np.zeros((n, n), 'f4'); wob = noise(n, sd + 3, 2, 20, 1.0) * 7; yy = np.arange(n)
    for _ in range(330):
        c0, r0, L, wd, g = r.uniform(0, n), r.uniform(0, n), n * (0.10 + 0.62 * r.beta(1.3, 2.2)), r.uniform(1.2, 9.0) ** 1.0, r.uniform(0.25, 1.0)
        s = ((r0 - yy) % n) / L; f = np.where(s < 1, np.maximum(1 - s, 0) ** 1.3 * np.minimum(s / 0.02, 1), 0); w = wd * (0.55 + 0.75 * np.minimum(s, 1))
        dc = (np.arange(n)[None] - c0 + n / 2) % n - n / 2; G = np.maximum(G, g * f[:, None] * np.exp(-(dc / w[:, None]) ** 2 * 0.7)) + 0.12 * g * f[:, None] * np.exp(-(dc / (3.2 * w[:, None])) ** 2)
    G = warp(G.astype('f4'), wob, 0 * wob, cv2.INTER_LINEAR); G = np.clip(G * (0.80 + 0.22 * noise(n, sd + 4, 6, 260, 0.6, ax=1, ay=9)), 0, 1)
    m = noise(n, sd + 5, 2, 24, 0.9); d, _, _ = worley(n, 5200, sd + 6, 1, noise(n, sd + 7, 10, 120, 0.8) * 0.004, noise(n, sd + 8, 10, 120, 0.8) * 0.004)
    clump = np.clip(1 - d[..., 0] / 0.0105, 0, 1) ** 0.7; B = np.clip(sm(m + 0.35 * noise(n, sd + 9, 20, 200, 0.6), 0.25, 1.15) * (0.35 + 0.75 * clump), 0, 1)
    p = pits(n, 9000, sd + 20, 0.0007, 0.0030, 5.0, 0.4); A = np.clip(p * (0.3 + 0.7 * sm(noise(n, sd + 10, 3, 30, 0.8), -0.8, 1.0)) + 0.25 * sm(noise(n, sd + 11, 120, 480, 0.1), 0.6, 2.4), 0, 1)
    u = lambda v: np.clip(v * 255 + 0.5, 0, 255).astype('u1')
    return dict(albedo=np.repeat(u(R)[..., None], 3, -1), nrh=np.stack([u(R), u(G), u(B), u(A)], -1), size=float(size))

def build_noise3d(n=64):
    """uint8 (n,n,n,4) tileable fbm: base frequencies 2, 4, 8 cycles and an 'eroded' billow (channel 3) for wisps."""
    f = np.fft.fftfreq(n, 1 / n).astype('f4'); fr = np.fft.rfftfreq(n, 1 / n).astype('f4'); K = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + fr[None, None, :] ** 2); K[0, 0, 0] = 1e-3
    r = np.random.RandomState(C.SEED + 3100); out = []
    def fb(lo, hi, beta):
        A = K ** (-beta) / (1 + (lo / K) ** 8) / (1 + (K / hi) ** 8); A[0, 0, 0] = 0; z = np.fft.irfftn(np.fft.rfftn(r.normal(size=(n, n, n))) * A, s=(n, n, n), axes=(0, 1, 2)); return (z - z.mean()) / z.std()
    for lo in (1.6, 3.6, 7.5): out.append(fb(lo, 22, 2.6 if lo < 3 else 2.4))
    b = np.abs(fb(2.0, 7, 2.2)) * 0.62 + np.abs(fb(5, 14, 2.2)) * 0.28 + np.abs(fb(10, 24, 2.0)) * 0.14; b = (b.mean() - b) / b.std(); out.append(b)
    return np.stack([np.clip(z * 0.19 + 0.5, 0, 1) * 255 for z in out], -1).round().astype('u1')

# ================================================================ cache
def build_one(name): return globals()[name]()

def build_textures(names=None, verbose=True):
    out = {}
    for k in names or SIZES:
        t = time.time(); out[k] = build_one(k)
        np.savez(os.path.join(C.CACHE, 'materials_%s.npz' % k), version=VERSION, **out[k])
        if verbose: print('material %-13s %.1f s' % (k, time.time() - t), flush=True)
    return out

def load_textures():
    out = {}
    for k in SIZES:
        p = os.path.join(C.CACHE, 'materials_%s.npz' % k); ok = False
        if os.path.exists(p):
            try:
                z = np.load(p); ok = int(z['version']) == VERSION
                if ok: out[k] = dict(albedo=z['albedo'], nrh=z['nrh'], size=float(z['size']))
            except Exception: ok = False
        if not ok: out.update(build_textures([k]))
    return out

def load_noise3d(n=64):
    p = os.path.join(C.CACHE, 'materials_noise3d_%d.npy' % n)
    if not os.path.exists(p): np.save(p, build_noise3d(n))
    return np.load(p)

# ================================================================ inspection
def relit(t, light=(-0.75, 0.55, 0.45), eye=(0, -0.3, 1), power=2.6, tint=(1.0, 0.95, 0.86), rep=1):
    """directional raking light + GGX highlight; image row 0 = top"""
    a = (t['albedo'].astype('f4') / 255) ** 2.2; q = t['nrh'].astype('f4') / 255; nx, ny = q[..., 0] * 2 - 1, q[..., 1] * 2 - 1
    N = np.stack([nx, ny, np.sqrt(np.clip(1 - nx * nx - ny * ny, 0.01, 1))], -1); L = np.asarray(light, 'f4'); L = L / np.linalg.norm(L); V = np.asarray(eye, 'f4'); V = V / np.linalg.norm(V); Hh = (L + V) / np.linalg.norm(L + V)
    nl, nh, nv = np.clip(N @ L, 0, 1), np.clip(N @ Hh, 0, 1), np.clip(N @ V, 0.05, 1); al = np.maximum(q[..., 2], 0.05) ** 2; D = al ** 2 / (np.pi * (nh * nh * (al ** 2 - 1) + 1) ** 2); k = al / 2
    sp = 0.04 * D / (4 * (nl * (1 - k) + k) * (nv * (1 - k) + k)); c = (a / np.pi + sp[..., None]) * nl[..., None] * power * np.array(tint) + a * 0.07 * (0.4 + 0.6 * q[..., 3:4])
    im = np.clip(srgb(1 - np.exp(-c * 1.6)) * 255, 0, 255).astype('u1')[::-1]; return np.tile(im, (rep, rep, 1))

def sheet(T, path):
    rows = []
    for k, t in T.items():
        if k == 'grime': im = [np.repeat(t['nrh'][::-1, :, c, None], 3, -1) for c in range(4)]
        else: im = [t['albedo'][::-1], relit(t), relit(t, rep=2), np.concatenate([t['nrh'][::-1, :, :2], np.full(t['nrh'].shape[:2] + (1,), 255, 'u1')], -1)]
        rows.append(np.hstack([cv2.resize(i, (480, 480), interpolation=cv2.INTER_AREA) for i in im]))
    cv2.imwrite(path, np.vstack(rows)[..., ::-1])

if __name__ == '__main__':
    names = sys.argv[1:] or list(SIZES); T0 = time.time(); T = build_textures(names); load_noise3d()
    for k, t in T.items():
        sheet({k: t}, os.path.join(C.ROOT, 'log', 'materials_%s.png' % k))
        if k != 'grime': cv2.imwrite(os.path.join(C.ROOT, 'log', 'materials_%s_close.png' % k), relit(t)[-900:, :900, ::-1])
    print('materials total %.1f s' % (time.time() - T0))
