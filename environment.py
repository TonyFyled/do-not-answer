"""environment.py - the flooded gothic cathedral of DO NOT ANSWER, built procedurally with numpy.

Frames used while modelling
  * world frame   : config.py (x across, y up, z along the nave, altar at -Z)
  * "W" wall frame: x = to the right seen from inside, y up, +z towards the interior, wall face at z = 0
                    (every wall / window / arcade part is modelled in it, then placed with wallM()).
Public API: build_environment(), build_glass_textures(), load_environment(), load_glass().
"""
import os, sys, time, json
from types import SimpleNamespace
import numpy as np
import cv2
from scipy.ndimage import map_coordinates, distance_transform_edt
import config as C
from config import MAT
from meshlib import Mesh, merge, grid_mesh, crease_normals, bake_self_ao, vertex_normals, bevel_box, T, S, R

WALL, CARV, WOOD, IRON, BRASS, WAX = (MAT[k] for k in ('STONE_WALL', 'STONE_CARVED', 'WOOD', 'IRON', 'BRASS', 'WAX'))
CLOTH, FLOOR, DEBRIS = MAT['CLOTH_ROTTEN'], MAT['FLOOR'], MAT['DEBRIS']
VERSION = 1
TAU = 2 * np.pi

# ===================================================================================== generic helpers
_NT = np.random.RandomState(99).rand(32, 32, 32, 3).astype('f4') * 2 - 1
def vnoise(p, f, off=0.0):
    """Smooth lattice vector noise in [-1,1]^3; depends on position only, so split vertices stay welded."""
    c = ((np.asarray(p, 'f8') * f + off + 640.0) % 32).T
    return np.stack([map_coordinates(_NT[..., k], c, order=1, mode='grid-wrap') for k in range(3)], -1)

def orient(m, d):
    """Flip the whole mesh when it faces away from d: (3,) | per-vertex (N,3) | callable(face centres)."""
    p, f = m.pos.astype('f8'), m.idx
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    if callable(d): v = d(p[f].mean(1))
    else:
        d = np.asarray(d, 'f8'); v = d[f].mean(1) if d.ndim == 2 else np.broadcast_to(d, n.shape)
    if (n * v).sum() < 0:
        m.idx = m.idx[:, ::-1].copy(); m.nrm = -m.nrm
    return m

def surf(P, mat=CARV, d=(0, 0, 1), uv=None, close_v=False):
    return orient(grid_mesh(np.asarray(P, 'f8'), mat, uv, False, close_v), d)

def quad(a, b, c, d, mat=WALL, face=(0, 0, 1), n=(2, 2)):
    """Bilinear patch a-b-c-d (perimeter order)."""
    a, b, c, d = (np.asarray(q, 'f8') for q in (a, b, c, d))
    s = np.linspace(0, 1, n[0])[:, None, None]; t = np.linspace(0, 1, n[1])[None, :, None]
    return surf((1 - s) * (1 - t) * a + s * (1 - t) * b + s * t * c + (1 - s) * t * d, mat, face)

def box(x0, x1, y0, y1, z0, z1, mat=WALL, bev=0.012, faces=None):
    m = bevel_box(x1 - x0, y1 - y0, z1 - z0, bev, mat)
    return m.transformed(T((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))

def tube(Cn, A, B, sec, mat=CARV, closed=True, uv=None):
    """Sweep section sec (k,2) along centres Cn (n,3) with frame vectors A, B ((3,) or (n,3))."""
    Cn = np.asarray(Cn, 'f8'); n = len(Cn); sec = np.asarray(sec, 'f8')
    A = np.broadcast_to(np.asarray(A, 'f8'), (n, 3)); B = np.broadcast_to(np.asarray(B, 'f8'), (n, 3))
    off = sec[None, :, 0:1] * A[:, None] + sec[None, :, 1:2] * B[:, None]
    m = grid_mesh(Cn[:, None] + off, mat, uv, False, closed)
    return orient(m, off.reshape(-1, 3))

def frames(P):
    P = np.asarray(P, 'f8'); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    up = np.array([0, 1., 0]) if abs(t[:, 1]).mean() < 0.8 else np.array([1., 0, 0])
    a = np.cross(t, up); a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    return a, np.cross(a, t)

def pipe(P, r, n=6, mat=IRON):
    a, b = frames(P); th = np.arange(n) * TAU / n; r = np.broadcast_to(np.asarray(r, 'f8'), (len(P),))
    off = (np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None]) * r[:, None, None]
    return orient(grid_mesh(np.asarray(P)[:, None] + off, mat, None, False, True), off.reshape(-1, 3))

def lathe(rows, n=16, mat=CARV, at=(0, 0, 0), square=0.0):
    """Surface of revolution around +Y, rows = [(radius, y)...]; square>0 morphs the section to a square."""
    rows = np.asarray(rows, 'f8'); th = np.arange(n) * TAU / n + (TAU / n / 2 if n == 4 else 0)
    k = np.ones(n)
    off = np.stack([np.cos(th) * k, np.zeros(n), np.sin(th) * k], -1)
    P = off[None] * rows[:, None, 0:1]; P[..., 1] = rows[:, None, 1]
    m = grid_mesh(P + np.asarray(at, 'f8'), mat, None, False, True)
    # outward = to the right of the travel direction of the profile when going up
    dr, dy = np.gradient(rows[:, 0]), np.gradient(rows[:, 1])
    nrm = off[None] * dy[:, None, None]; nrm[..., 1] = -dr[:, None]
    return orient(m, nrm.reshape(-1, 3))

def circ(ca, cz, r, d0, d1, n):
    d = np.radians(np.linspace(d0, d1, n)); return [(ca + r * np.cos(x), cz + r * np.sin(x)) for x in d]

def ear_clip(poly):
    """Triangulate a simple CCW polygon (n,2) -> (m,3) indices."""
    P = np.asarray(poly, 'f8'); idx = list(range(len(P))); out = []
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1; best = None
        for k in range(len(idx)):
            i, j, l = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(P[i], P[j], P[l]) <= 1e-12: continue
            others = [q for q in idx if q not in (i, j, l)]
            if others:
                Q = P[others]
                c1 = (P[j][0] - P[i][0]) * (Q[:, 1] - P[i][1]) - (P[j][1] - P[i][1]) * (Q[:, 0] - P[i][0])
                c2 = (P[l][0] - P[j][0]) * (Q[:, 1] - P[j][1]) - (P[l][1] - P[j][1]) * (Q[:, 0] - P[j][0])
                c3 = (P[i][0] - P[l][0]) * (Q[:, 1] - P[l][1]) - (P[i][1] - P[l][1]) * (Q[:, 0] - P[l][0])
                if np.any((c1 >= -1e-12) & (c2 >= -1e-12) & (c3 >= -1e-12)): continue
            a = np.linalg.norm(P[l] - P[i])
            if best is None or a < best[0]: best = (a, k, (i, j, l))
        if best is None: break
        out.append(best[2]); idx.pop(best[1])
    if len(idx) == 3: out.append(tuple(idx))
    return np.array(out, 'i4').reshape(-1, 3)

def extrude(outline, thick, bev=0.006, mat=WOOD, uvrot=True):
    """Extrude a CCW outline in the XY plane to z = +-thick/2 with bevelled edges. uv: u along +Y (grain)."""
    P = np.asarray(outline, 'f8'); n = len(P)
    if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)) < 0: P = P[::-1]
    t0 = P - np.roll(P, 1, 0); t1 = np.roll(P, -1, 0) - P
    t0 /= np.linalg.norm(t0, axis=1, keepdims=True) + 1e-12; t1 /= np.linalg.norm(t1, axis=1, keepdims=True) + 1e-12
    nn = np.stack([(t0 + t1)[:, 1], -(t0 + t1)[:, 0]], -1); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    cosm = np.clip((nn * np.stack([t1[:, 1], -t1[:, 0]], -1)).sum(1), 0.5, 1)
    I = P - nn * (bev / cosm)[:, None]; h = thick / 2; tri = ear_clip(P)
    loops = [(I, h), (P, h - bev), (P, -h + bev), (I, -h)]
    V = np.concatenate([np.c_[L, np.full(n, z)] for L, z in loops]); F = [tri, tri[:, ::-1] + 3 * n]
    k = np.arange(n); k2 = (k + 1) % n
    for a in range(3):
        A, B = a * n, (a + 1) * n
        F += [np.stack([A + k, B + k, B + k2], -1), np.stack([A + k, B + k2, A + k2], -1)]
    per = np.r_[0, np.cumsum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))[:-1]]
    uv = np.concatenate([np.c_[L[:, 1], L[:, 0] + (0 if j in (0, 3) else 0.0)] for j, (L, _) in enumerate(loops)])
    return Mesh(V, np.concatenate(F), None, uv, mat)

def finish(parts, ao=0.8, wob=0.004, freq=1.7, crease=38, rays=40, seed=0, chip=0.0, zfade=None, aomin=0.25):
    """merge -> weathering displacement -> clean -> crease normals -> baked AO."""
    m = merge(parts) if isinstance(parts, (list, tuple)) else parts
    p = m.pos.astype('f8'); d = np.zeros_like(p)
    if wob: d += vnoise(p, freq, seed * 3.7) * wob + vnoise(p, freq * 5.3, seed * 1.3 + 9) * wob * 0.35
    if chip:
        _, inv = np.unique(np.round(p * 20000).astype('i8'), axis=0, return_inverse=True); inv = inv.ravel()
        nn = np.stack([np.bincount(inv, m.nrm[:, k]) for k in range(3)], -1); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9
        q = np.clip(vnoise(p, 2.3, 5 + seed)[:, 0] * 0.6 + vnoise(p, 7.1, 11 + seed)[:, 1] * 0.6 - 0.35, 0, 1)
        d -= nn[inv] * (q * chip)[:, None]
    if zfade is not None: d *= np.clip((zfade - np.abs(p[:, 0:1])) / 0.3, 0, 1)
    p = p + d
    a = np.linalg.norm(np.cross(p[m.idx[:, 1]] - p[m.idx[:, 0]], p[m.idx[:, 2]] - p[m.idx[:, 0]]), axis=1)
    m = Mesh(p, m.idx[a > 1e-9], None, m.uv, m.mat, m.ao)
    m = crease_normals(m, crease)
    if ao:
        bake_self_ao(m, rays, ao, seed); m.ao = np.clip(m.ao, aomin, 1).astype('f4')
    return m

def wallM(side, x, y, z):
    """W frame -> world. side: 'E' east wall, 'W' west wall, 'R' right (+x) wall, 'L' left (-x) wall."""
    return T(x, y, z) @ R('y', {'E': 0, 'W': 180, 'R': -90, 'L': 90}[side])

# ===================================================================================== pointed arches
class Arch:
    """Two-centred pointed arch: half width w, springing height sp, rise h, centre line cx."""
    def __init__(s, w, sp, h, cx=0.0):
        s.w, s.sp, s.h, s.cx = w, sp, h, cx; s.R = (w * w + h * h) / (2 * w); s.c = s.R - w
    def top(s, a=0.0): return s.sp + np.sqrt(max((s.R + a) ** 2 - s.c ** 2, 0))
    def hw(s, y, a=0.0):
        y = np.asarray(y, 'f8'); t = np.maximum(y - s.sp, 0)
        return np.where(y <= s.sp, s.w + a, np.sqrt(np.maximum((s.R + a) ** 2 - t * t, 0)) - s.c)
    def path(s, a=0.0, n=14, y0=None, nj=2):
        """(m,k,2) points: left jamb bottom -> apex -> right jamb bottom, for each outward offset a[k]."""
        a = np.atleast_1d(np.asarray(a, 'f8')); th = np.arccos(np.clip(s.c / (s.R + a), -1, 1))
        q = np.linspace(0, 1, n + 1)[:, None] * th[None]
        L = np.stack([s.c - (s.R + a) * np.cos(q), s.sp + (s.R + a) * np.sin(q)], -1)
        if y0 is not None:
            yy = np.linspace(y0, s.sp, nj + 1)[:-1]
            L = np.concatenate([np.stack(np.broadcast_arrays(-(s.w + a)[None], yy[:, None]), -1), L])
        Rr = L[:-1][::-1].copy(); Rr[..., 0] *= -1
        P = np.concatenate([L, Rr]); P[..., 0] += s.cx; return P

def arch_sweep(arch, prof, n=14, y0=None, nj=2, mat=CARV):
    prof = np.asarray(prof, 'f8'); xy = arch.path(prof[:, 0], n, y0, nj)
    P = np.concatenate([xy, np.broadcast_to(prof[:, 1], xy.shape[:2])[..., None]], -1)
    ref = lambda c: np.stack([arch.cx - c[:, 0], np.where(c[:, 1] > arch.sp, arch.sp - c[:, 1], 0), 0 * c[:, 0]], -1)
    return surf(P, mat, ref)

def wall_face(arch, a, yopen, x0, x1, ybot, ytop, z, n=14, side=1, mat=WALL):
    """Flat wall at plane z between x0..x1, ybot..ytop with a pointed opening (offset a) starting at yopen."""
    out = []; face = (0, 0, side); cols = np.array([0, .4, .76, .93, 1.0])
    ys = arch.path(a, n, yopen, 3)[: 3 + n + 1, 0, 1]; top = ys[-1]
    if yopen > ybot + 1e-6:
        X, Y = np.meshgrid(np.linspace(x0, x1, 7), np.linspace(ybot, yopen, max(2, int((yopen - ybot) / 1.2) + 2)), indexing='ij')
        out.append(surf(np.stack([X, Y, 0 * X + z], -1), mat, face))
    hw = arch.hw(ys, a); hw[-1] = 0
    xl = np.maximum(arch.cx - hw, x0); xr = np.minimum(arch.cx + hw, x1)
    for e0, e1 in ((np.full_like(xl, x0), xl), (np.full_like(xr, x1), xr)):
        X = e0[:, None] + (e1 - e0)[:, None] * cols[None]
        out.append(surf(np.stack([X, np.repeat(ys[:, None], len(cols), 1), 0 * X + z], -1), mat, face))
    if ytop > top + 1e-6:
        d = np.array([.16, .5]); xs = np.unique(np.clip(np.r_[x0, (x0 + arch.cx) / 2, arch.cx - d, arch.cx, arch.cx + d, (x1 + arch.cx) / 2, x1], x0, x1)); H = ytop - top; yr = np.r_[top, top + min(.12, H * .3), top + min(.45, H * .7), np.linspace(top + min(.45, H * .7), ytop, max(2, int(H / 1.5) + 1))[1:]]
        X, Y = np.meshgrid(xs, yr, indexing='ij'); out.append(surf(np.stack([X, Y, 0 * X + z], -1), mat, face))
    return merge(out)

def mould_x(prof, x0, x1, n=2, mat=CARV, face=(0, 0, 1)):
    """Straight horizontal moulding along x; prof = [(z, y)...]."""
    prof = np.asarray(prof, 'f8'); xs = np.linspace(x0, x1, n)
    P = np.stack(np.broadcast_arrays(xs[:, None], prof[None, :, 1], prof[None, :, 0]), -1); return surf(P, mat, face)

def string_course(y, z, x0, x1, d=0.13, h=0.16, n=2):
    p = [(z - .02, y), (z + d * .35, y + h * .02)] + circ(z + d * .55, y + h * .30, d * .45, -80, 60, 5) + [(z + d * .5, y + h * .62), (z + d * .3, y + h * .72), (z - .02, y + h)]
    return mould_x(p, x0, x1, n)

# ===================================================================================== window tracery
SECT = {0: [(1, .28), (.52, .66), (.42, .88), (0, 1.04), (-.42, .88), (-.52, .66), (-1, .28), (-1, -.28), (-.5, -.85), (.5, -.85), (1, -.28)],
        1: [(1, .20), (.42, .95), (-.42, .95), (-1, .20), (-.55, -.9), (.55, -.9)],
        2: [(1, .1), (.38, 1), (-.38, 1), (-1, .1), (0, -1)],
        3: [(1, 0), (0, 1), (-1, 0), (0, -1)], 4: [(1, .66), (0, 1), (-1, .66), (-1, -.66), (0, -1), (1, -.66)]}

def ray_union(th, circles, c0):
    """Outer radius from c0 along angles th of a union of circles [(x,y,r)...]."""
    r = np.full(len(th), 0.02); cs, sn = np.cos(th), np.sin(th)
    for (x, y, q) in circles:
        dx, dy = x - c0[0], y - c0[1]; b = dx * cs + dy * sn; disc = q * q - (dx * dx + dy * dy - b * b)
        r = np.where(disc > 0, np.maximum(r, b + np.sqrt(np.maximum(disc, 0))), r)
    return r

class Tracery:
    """Collects 2D stone bars / cusped plates in window coordinates, for meshing AND for the glass design."""
    def __init__(s, arch, y0, dims=((.17, .42), (.11, .28), (.06, .17)), seed=0, broken=0.0):
        s.arch, s.y0, s.dims = arch, y0, dims; s.bars, s.plates, s.solid, s.iron = [], [], [], []
        s.rs = np.random.RandomState(seed); s.broken = broken
    def bar(s, poly, lvl, closed=False, M=None):
        poly = np.asarray(poly, 'f8')
        if M is not None: poly = poly @ M[:2, :2].T + M[:2, 2]
        s.bars.append((poly, lvl, closed)); return poly
    def region(s, poly, M=None):
        poly = np.asarray(poly, 'f8'); s.solid.append(poly if M is None else poly @ M[:2, :2].T + M[:2, 2])
    def cusp(s, circles, c0, outer, th, M=None, closed=False):
        """Foiled outline (union of circles seen from c0) + the pierced-back spandrel plate out to outer(th)."""
        if s.rs.rand() < s.broken: return
        r = ray_union(th, circles, c0); ro = np.maximum(outer(th), r + 1e-3); u = np.stack([np.cos(th), np.sin(th)], -1)
        A, B = c0 + u * r[:, None], c0 + u * ro[:, None]
        s.bar(A, 2, closed, M)
        if M is not None: A, B = (q @ M[:2, :2].T + M[:2, 2] for q in (A, B))
        s.plates.append((A, B, closed))
    def foil(s, cx, cy, Rr, n, rot=0.0, lvl=1, ring=True, seg=None, inner=None):
        seg = seg or int(np.clip(10 + Rr * 16, 12, 52)); th = np.arange(seg) * TAU / seg
        if ring: s.bar(np.stack([cx + Rr * np.cos(th), cy + Rr * np.sin(th)], -1), lvl, True)
        s.region(np.stack([cx + Rr * np.cos(th), cy + Rr * np.sin(th)], -1))
        if n:
            d, q = {3: (.46, .44), 4: (.50, .42), 5: (.56, .37), 6: (.60, .33), 8: (.66, .27)}[n]
            r0 = Rr if inner is None else inner
            cc = [(cx + d * r0 * np.cos(rot + k * TAU / n), cy + d * r0 * np.sin(rot + k * TAU / n), q * r0) for k in range(n)]
            m = n * (6 if Rr < .35 else 8); s.cusp(cc, np.array([cx, cy]), lambda t: np.full(len(t), Rr), np.arange(m) * TAU / m + rot + TAU / n / 2, None, True)
    def head(s, w, sp, h, cx=0.0, lvl=1, M=None, n=8, cusps=True, nc=19):
        """Pointed head of one light, with trefoil cusping."""
        a = Arch(w, sp, h, cx); P = a.path(0, n)[:, 0]; s.bar(P, lvl, False, M); s.region(np.concatenate([[[cx - w, s.y0 - 1]], P, [[cx + w, s.y0 - 1]]]) if M is None else P, M)
        if not cusps: return
        c0 = np.array([cx, sp + .22 * h]); cc = [(cx - .40 * w, sp + .05 * h, .53 * w), (cx + .40 * w, sp + .05 * h, .53 * w), (cx, sp + .50 * h, .47 * w)]
        def outer(t):
            lo, hi = np.zeros(len(t)), np.full(len(t), 3 * w + h)
            for _ in range(26):
                m = (lo + hi) / 2; x, y = m * np.cos(t), c0[1] + m * np.sin(t); ins = np.abs(x) < a.hw(y); ins &= y < a.top()
                lo, hi = np.where(ins, m, lo), np.where(ins, hi, m)
            return lo
        s.cusp(cc, c0, outer, np.radians(np.linspace(-26, 206, nc)), M)
    def mullion(s, x, y1, lvl=0): s.bar([(x, s.y0 - .5), (x, (s.y0 + y1) / 2), (x, y1)], lvl)
    def saddle(s, x0, x1, y0, y1, step=0.7, r=0.013, vert=True):
        for y in np.arange(y0 + step * .7, y1, step): s.iron.append(((x0, y), (x1, y), r))
        if vert: s.iron.append((((x0 + x1) / 2, y0 - .3), ((x0 + x1) / 2, y1), r))
    def fill(s, ymin, rmin=0.12, nmax=14, foils=True):
        """Greedy maximal tangent circles in what is left of the tracery head (like real flowing tracery eyelets)."""
        px = 70.0; A = s.arch; W = int(2 * A.w * px) + 5; H = int((A.top() - ymin) * px) + 5
        to = lambda P: np.round((np.asarray(P) - [A.cx - A.w, ymin]) * px + 2).astype('i4')
        img = np.zeros((H, W), 'u1'); cv2.fillPoly(img, [to(np.concatenate([[[A.cx - A.w, ymin]], A.path(0, 24)[:, 0], [[A.cx + A.w, ymin]]]))], 1)
        for q in s.solid: cv2.fillPoly(img, [to(q)], 0)
        for (q, l, c) in s.bars: cv2.polylines(img, [to(q)], c, 0, 1)
        img[:3] = 0; out = []
        for _ in range(nmax):
            D = distance_transform_edt(img); k = int(D.argmax()); y, x = divmod(k, W); r = D[y, x] / px
            if r < rmin: break
            u, v = (x - 2) / px - A.w, (y - 2) / px + ymin
            if abs(u) < .10: us = [0.0]
            else: us = [u, -u]
            for uu in us:
                n = 4 if r > .42 else (3 if r > .2 else 0)
                rot = TAU / 8 if n == 4 else TAU / 4
                s.foil(A.cx + uu, v, r, n if foils else 0, rot if uu <= 0 or n == 4 else TAU / 2 - rot, 1); cv2.circle(img, tuple(int(q) for q in to([A.cx + uu, v])), int(r * px) + 1, 0, -1)
        return s
    # ---- geometry
    def mesh(s, z0=0.0, iron=True):
        out = []
        for (P, lvl, closed) in s.bars:
            w, d = s.dims[lvl]; w /= 2; d /= 2
            Q = np.concatenate([P, P[:1]]) if closed else P
            if closed: t0 = P - np.roll(P, 1, 0); t1 = np.roll(P, -1, 0) - P
            else: t1 = np.diff(P, axis=0); t1 = np.concatenate([t1, t1[-1:]]); t0 = np.concatenate([t1[:1], t1[:-1]])
            t0 = t0 / (np.linalg.norm(t0, axis=1, keepdims=True) + 1e-12); t1 = t1 / (np.linalg.norm(t1, axis=1, keepdims=True) + 1e-12)
            t = t0 + t1; t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
            k = 1 / np.clip((t * t1).sum(1), .45, 1); nn = np.stack([-t[:, 1], t[:, 0]], -1) * k[:, None]
            if closed: nn = np.concatenate([nn, nn[:1]])
            sec = np.asarray(SECT[lvl]) * [w, d]
            Cn = np.c_[Q, np.full(len(Q), z0)]
            out.append(tube(Cn, np.c_[nn, 0 * nn[:, 0]], (0, 0, 1), sec, CARV))
        zt = s.dims[1][1] * .30
        for (A, B, closed) in s.plates:
            if closed: A, B = np.concatenate([A, A[:1]]), np.concatenate([B, B[:1]])
            for sg in (1, -1):
                G = np.stack([np.c_[A, np.full(len(A), z0 + sg * zt)], np.c_[B, np.full(len(B), z0 + sg * zt)]], 1)
                out.append(surf(G, CARV, (0, 0, sg)))
        if iron:
            for (a, b, r) in s.iron:
                a, b = np.array([*a, z0 + .03]), np.array([*b, z0 + .03]); out.append(pipe([a, b], r, 4, IRON))
        return merge(out)

def colonnette(x, z, y0, y1, r=0.06, n=8, mat=CARV, base=True, cap=True):
    b = [(1.9 * r, 0), (1.9 * r, .9 * r), (1.7 * r, 1.4 * r), (1.15 * r, 2.0 * r), (1.38 * r, 2.5 * r), (1.0 * r, 3.0 * r)] if base else [(r, 0)]
    H = y1 - y0
    k = [(r, H - 5.2 * r), (1.35 * r, H - 4.95 * r), (1.0 * r, H - 4.7 * r), (1.2 * r, H - 3.2 * r), (2.0 * r, H - 1.7 * r), (1.8 * r, H - 1.5 * r), (2.25 * r, H - 1.1 * r), (2.2 * r, H)] if cap else [(r, H)]
    return lathe(b + k, n, mat, (x, y0, z))

def window_unit(arch, y0, t, ai, tr, rich=1, zg=None, colon=True, n=0):
    """Moulded splayed reveal through a wall of thickness t (faces z=0 and z=-t) + sill + tracery.
    ai = offset of the opening at the inner face. Returns (mesh, sill height at inner face, z of the glass)."""
    zg = -t * .52 if zg is None else zg; f = .16
    pr = [(ai + .10, 0), (ai + .10, .05)] + circ(ai + .05, .045, .05, 60, 200, 4) + [(ai - .02, 0)]          # hood
    if rich: pr += circ(ai - .05, -.06, .055, 60, 230, 5) + [(ai * .80, -.13), (ai * .72, -.15)] + circ(ai * .62, zg * .45, .05, 80, 230, 4)
    pr += [(ai * .42, zg * .52), (.10, zg + f + .06), (.10, zg + f), (0.0, zg + f - .03), (0, zg), (0, zg - f), (.08, zg - f), (.08, zg - f - .04), (ai * .8, -t)]
    yin = y0 - .30
    out = [arch_sweep(arch, pr, n or (10 if arch.w < 2 else 22), yin - .25, 2)]
    ys = lambda z: y0 - .30 * np.clip((z - (zg + f)) / max(-(zg + f), .05), 0, 1) - .25 * np.clip(((zg - f) - z) / (t + zg - f), 0, 1)
    zz = np.array([0, .045, .06, .06, 0, zg * .4, zg + f, zg - f, -t]); yy = ys(zz); yy[:4] = yin - .11, yin - .085, yin - .06, yin - .012; hwv = arch.w + ai + .02
    X = np.repeat(np.linspace(-hwv, hwv, 5)[:, None], len(zz), 1); out.append(surf(np.stack([X + arch.cx, np.repeat(yy[None], 5, 0), np.repeat(zz[None], 5, 0)], -1), CARV, (0, 1, .2)))
    if colon and rich:
        for sg in (-1, 1): out.append(colonnette(arch.cx + sg * (arch.w + ai * .60), zg * .40, yin - .02, arch.sp + .04, .055, 8))
    out.append(tr.mesh(zg))
    return merge(out), yin, zg

def glass_rect(arch, y0, zg):
    """Local (W frame) glass quad exactly bounding the pointed opening."""
    return dict(o=np.array([arch.cx - arch.w, y0 - .06, zg]), u=np.array([2 * arch.w, 0, 0.]), v=np.array([0, arch.top() - y0 + .06, 0.]))

# ---- the window designs (shared by geometry and glass painting) ----
def win_east():
    a = Arch(3.0, 13.2, 6.8); y0 = 5.0; t = Tracery(a, y0, ((.20, .50), (.12, .32), (.065, .19)), 3)
    for x in (-1.8, -.6, .6, 1.8): t.mullion(x, 12.15)
    for x in (-2.4, -1.2, 0, 1.2, 2.4):
        t.head(.6, 12.1, 1.12, x, 0, n=9); t.head(.6, 7.85, .92, x, 1, n=8)
        t.saddle(x - .6, x + .6, 5.0, 7.7, .62); t.saddle(x - .6, x + .6, 8.9, 12.2, .62)
    t.bar([(-3, 8.78), (0, 8.78), (3, 8.78)], 0)
    cy, Rr = 15.90, 2.22
    t.foil(0, cy, Rr, 0, 0, 0, seg=60); t.foil(0, cy, .50, 6, TAU / 4, 0, seg=24)
    broken = {4, 9}
    for k in range(12):
        an = k * 30.0; r = np.radians(an - 90); M = np.eye(3); c_, s_ = np.cos(np.radians(an)), np.sin(np.radians(an)); M[:2, :2] = [[c_, -s_], [s_, c_]]; M[:2, 2] = (0, cy)
        b = np.radians(15.0); q = np.array([np.sin(b), np.cos(b)])
        if k not in broken: t.bar(np.array([q * .5, q * .95, q * 1.44]), 1, False, M)
        else: t.bar(np.array([q * .5, q * .74]), 1, False, M)
        a2 = Arch(.372, 1.42, .44); t.bar(a2.path(0, 6)[:, 0], 1, False, M)
        if k != 9: t.head(.34, 1.42, .40, 0, 2, M, n=6)
        t.foil(*(M[:2, :2] @ (q * 1.985) + M[:2, 2]), .205, 3 if k % 2 else 0, np.radians(an + 75), 1, seg=14)
    t.region(np.stack([Rr * np.cos(np.linspace(0, TAU, 60)), cy + Rr * np.sin(np.linspace(0, TAU, 60))], -1))
    t.fill(12.9, .10, 13); return t

def win_flank():
    a = Arch(.80, 14.6, 2.0); t = Tracery(a, 5.0, ((.13, .36), (.09, .24), (.055, .16)), 4)
    t.head(.80, 14.35, 1.75, 0, 1, n=9); t.head(.80, 9.6, 1.35, 0, 1, n=9); t.bar([(-.8, 10.95), (.8, 10.95)], 1)
    t.saddle(-.8, .8, 5, 9.6, .62); t.saddle(-.8, .8, 11.1, 14.4, .62); return t

def win_two(w, y0, sp, h, seed=0, broken=0.0, step=.7, sub=.0, nfill=6, nf=6, q=8, nc=13):
    """Two lights + foiled oculus: clerestory, aisle, triforium."""
    a = Arch(w, sp, h); k = np.clip(w / 1.35, .38, 1.15); t = Tracery(a, y0, ((.15 * k + .02, .36 * k + .05), (.09 * k + .015, .24 * k + .03), (.05 * k + .012, .14 * k + .02)), seed, broken)
    r = w * .47; ls = sp - .10 * h + sub; lh = w * .5 * 1.45
    t.mullion(0, ls, 0); t.head(w / 2, ls, lh, -w / 2, 0, n=q, nc=nc); t.head(w / 2, ls, lh, w / 2, 0, n=q, nc=nc)
    cy = ls + lh * .62 + r * 1.0                                         # rests on the two heads
    while a.R - np.hypot(a.c, max(cy - a.sp, 0)) < r * .98 and r > .1: r *= .97; cy = ls + lh * .62 + r
    t.foil(0, cy, r, nf, TAU / 4 if nf == 6 else TAU / 8, 1); t.fill(ls, .09 * k + .03, nfill)
    if step: t.saddle(-w, 0, y0, ls, step, vert=False); t.saddle(0, w, y0, ls, step, vert=False)
    return t
def win_clere(broken=0.0, seed=5): return win_two(1.35, 13.75, 17.2, 3.3, seed, broken, nfill=3, q=6, nc=15)
def win_aisle(broken=0.0, seed=6): return win_two(.82, 2.55, 6.1, 1.95, seed, broken, .62, nfill=2, nf=4, q=6)
def win_trif(broken=0.0, seed=7): return win_two(1.08, 10.35, 11.45, 1.45, seed, broken, 0, nfill=0, nf=4, q=5)

def win_chancel():
    a = Arch(1.55, 15.6, 3.5); t = Tracery(a, 5.6, ((.16, .40), (.10, .26), (.06, .16)), 8); w = 1.55 / 3
    for x in (-w, w): t.mullion(x, 14.9)
    for x in (-2 * w, 0, 2 * w): t.head(w, 14.9, .95, x, 0, n=6, nc=15); t.head(w, 9.6, .8, x, 1, n=5, nc=15); t.saddle(x - w, x + w, 5.6, 9.6, .7); t.saddle(x - w, x + w, 10.5, 14.9, .7)
    t.bar([(-1.55, 10.4), (1.55, 10.4)], 0)
    t.foil(0, 17.05, .80, 6, TAU / 4, 0, seg=20); t.fill(14.9, .14, 4); return t

def win_west():
    """Round window: arch object is only used for its bounding box; the opening is a circle of radius 2.15."""
    a = Arch(2.15, 17.6, 2.15); t = Tracery(a, 15.45, ((.17, .40), (.11, .28), (.06, .16)), 9)
    t.foil(0, 17.6, 2.15, 0, 0, 0, seg=56); t.foil(0, 17.6, .55, 4, TAU / 8, 0, seg=24)
    for k in range(8):
        an = np.radians(k * 45 + 22.5); q = np.array([np.cos(an), np.sin(an)]); t.bar([(0 + q[0] * .55, 17.6 + q[1] * .55), (q[0] * 1.35, 17.6 + q[1] * 1.35)], 1)
        an = np.radians(k * 45); t.foil(1.60 * np.cos(an), 17.6 + 1.60 * np.sin(an), .53, 4 if k != 3 else 0, an + TAU / 8, 1, seg=16)
    return t

# ===================================================================================== stained glass
PAL = np.array([(.10, .21, .66), (.29, .45, .70), (.80, .90, .98), (.50, .11, .14), (.38, .27, .52), (.22, .41, .35), (.17, .37, .84), (.66, .76, .85), (.025, .03, .045), (.93, .97, 1.0)])   # sRGB
Z_DEEP, Z_STEEL, Z_ICE, Z_RED, Z_VIOLET, Z_GREEN, Z_COBALT, Z_GRIS, Z_DARK, Z_CLEAR = range(10)
s2l = lambda c: np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055) ** 2.4)
l2s = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)

class Painter:
    """Metric glass canvas (row 0 = bottom): zone map + lead map + painted-line map -> RGBA texture."""
    def __init__(s, tr, seed, circle=None, bright=1.0):
        s.tr, a = tr, tr.arch; s.rs = np.random.RandomState(seed); s.bright = bright
        s.x0, s.x1 = a.cx - a.w, a.cx + a.w; s.yb, s.yt = (tr.y0 - .06, a.top()) if circle is None else (circle[1] - circle[2], circle[1] + circle[2])
        s.s = min(max(1024 / (s.x1 - s.x0), 2048 / (s.yt - s.yb)) * 1.02, 4200 / (s.yt - s.yb)); s.s = max(s.s, 1536 / (s.x1 - s.x0) if s.x1 - s.x0 > 4 else 0)
        s.W, s.H = int(round((s.x1 - s.x0) * s.s)), int(round((s.yt - s.yb) * s.s)); s.zone, s.lead, s.ink = (np.zeros((s.H, s.W), 'u1') for _ in range(3))
        ins = np.zeros((s.H, s.W), 'u1')
        if circle is None: cv2.fillPoly(ins, [s.px(np.concatenate([[[s.x0, s.yb - 1]], a.path(0, 48)[:, 0], [[s.x1, s.yb - 1]]]))], 1)
        else: cv2.circle(ins, tuple(int(q) for q in s.px([circle[0], circle[1]])), int(circle[2] * s.s), 1, -1)
        bars = np.zeros_like(ins)
        for P, lvl, closed in tr.bars: cv2.polylines(bars, [s.px(P)], closed, 1, max(int(tr.dims[lvl][0] * s.s * .94), 1))
        for A, B, closed in tr.plates:
            if not closed: cv2.fillPoly(bars, [s.px(np.concatenate([A, B[::-1]]))], 1)
            else: t = np.zeros_like(ins); cv2.fillPoly(t, [s.px(B)], 1); cv2.fillPoly(t, [s.px(A)], 0); bars |= t
        s.free = ins & (1 - bars); s.D = cv2.distanceTransform(s.free, cv2.DIST_L2, 5) / s.s
        n, s.lab, st, ce = cv2.connectedComponentsWithStats(s.free, connectivity=4); s.regs = []
        for i in range(1, n):
            x, y, w, h, ar = st[i]; q = ar / s.s ** 2
            if q > .004: s.regs.append(SimpleNamespace(i=i, sl=(slice(y, y + h), slice(x, x + w)), x0=x / s.s + s.x0, x1=(x + w) / s.s + s.x0, y0=y / s.s + s.yb, y1=(y + h) / s.s + s.yb, cx=ce[i][0] / s.s + s.x0, cy=ce[i][1] / s.s + s.yb, area=q))
            else: s.zone[s.lab == i] = Z_COBALT
    def px(s, P): return np.round((np.asarray(P, 'f8') - [s.x0, s.yb]) * s.s).astype('i4')
    def t(s, w): return max(int(round(w * s.s)), 1)
    def fill(s, P, z, on=None): cv2.fillPoly(s.zone if on is None else on, [s.px(P)], int(z))
    def came(s, P, closed=False, w=.013): cv2.polylines(s.lead, [s.px(P)], closed, 1, s.t(w))
    def pen(s, P, closed=False, w=.007): cv2.polylines(s.ink, [s.px(P)], closed, 255, s.t(w), cv2.LINE_AA)
    def shape(s, P, z, w=.013): s.fill(P, z); s.came(P, True, w)
    def disc(s, x, y, r, z, w=.013, n=28, ry=None): a = np.arange(n) * TAU / n; s.shape(np.stack([x + r * np.cos(a), y + (ry or r) * np.sin(a)], -1), z, w)
    def grid(s, r):
        yy, xx = np.mgrid[r.sl]; return xx / s.s + s.x0, yy / s.s + s.yb, s.lab[r.sl] == r.i, s.D[r.sl]

    def light(s, r, style, accent=Z_RED, b=.095, ground=(Z_DEEP, Z_COBALT), sp=.118):
        """One tall light: edge fillet, block border, diaper ground, medallions or a standing figure."""
        X, Y, M, D = s.grid(r); Zv = s.zone[r.sl]; L = s.lead[r.sl]; w = .012; xc = (r.x0 + r.x1) / 2; hw = (r.x1 - r.x0) / 2; e = .030
        L[M & (np.abs(D - e) < w / 2)] = 1; L[M & (np.abs(D - b) < w / 2)] = 1; q = (Y - r.y0) / .135 + (X > xc) * .5; blk = np.floor(q).astype(int)
        Zv[M & (D < e)] = Z_GRIS; bz = np.array([Z_STEEL, accent, Z_STEEL, Z_ICE, Z_DEEP, Z_ICE])[blk % 6]; m = M & (D >= e) & (D < b); Zv[m] = bz[m]; L[m & (q % 1 < w / .135)] = 1
        L[M & (D < e) & (((Y - r.y0) / .30) % 1 < w / .30)] = 1
        f = M & (D >= b); ca, sa = np.cos(.95), np.sin(.95); A, B = ((X - xc) * sa + Y * ca) / sp, ((X - xc) * sa - Y * ca) / sp; ia, ib = np.floor(A).astype(int), np.floor(B).astype(int)
        lat = (np.minimum(np.abs(A - np.round(A)), np.abs(B - np.round(B))) < w * .45 / sp)
        if style == 'grisaille':
            Zv[f] = np.where((ia + ib) % 2 == 0, Z_GRIS, Z_ICE)[f]; k = (ia % 4 == 0) & (ib % 4 == 0); Zv[f & k] = Z_COBALT; k = (ia % 4 == 2) & (ib % 4 == 2); Zv[f & k] = np.where((ia // 4 + ib // 4) % 3 == 0, accent, Z_STEEL)[f & k]
            fa, fb = A - ia - .5, B - ib - .5; q = np.hypot(fa, fb); an = np.arctan2(fa, fb); mx = np.maximum(abs(fa), abs(fb)); s.ink[r.sl][f & (np.abs(q - .27 - .10 * np.cos(4 * an)) < .035)] = 210; s.ink[r.sl][f & (mx > .41) & (mx < .435)] = 150
        else: Zv[f] = np.where((ia + ib) % 2 == 0, ground[0], ground[1])[f]; k = (ia % 3 == 0) & (ib % 3 == 0); Zv[f & k] = Z_STEEL; k = (ia % 6 == 1) & (ib % 6 == 4); Zv[f & k] = accent
        L[f & lat] = 1; clip = np.zeros_like(s.lead); keepL, keepZ = s.lead.copy(), s.zone.copy()
        inner = hw - b; H = r.y1 - r.y0
        if style in ('medallion', 'grisaille'):
            R_ = inner * (.96 if style == 'medallion' else .62); n = max(int((H - .5 * hw) / (2.35 * R_ if style == 'medallion' else 1.5)), 1); pit = (H - .75 * hw) / n
            for k in range(n): s.medallion(xc, r.y0 + pit * (k + .5) + .04, R_, (k + int(r.x0 * 3)) % 3, clip, accent)
        elif style == 'figure': s.saint(xc, r.y0 + .16, min(H - 1.25, 2.75), inner, clip, accent)
        use = np.zeros(s.lead.shape, bool); use[r.sl] = (clip[r.sl] > 0) & f; s.lead[~use] = keepL[~use]; s.zone[~use] = keepZ[~use]

    def medallion(s, x, y, R_, kind, clip, accent):
        a = np.linspace(0, TAU, 65)[:-1]
        if kind == 0: r = np.full(64, R_)
        elif kind == 1: r = ray_union(a, [(x + .46 * R_ * np.cos(q), y + .46 * R_ * np.sin(q), .54 * R_) for q in np.arange(4) * TAU / 4], np.array([x, y]))
        else: r = np.minimum(R_ * .78 / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a))), R_ * 1.02)
        u = np.stack([np.cos(a), np.sin(a)], -1); c = np.array([x, y]); P = c + u * r[:, None]; Q = c + u * (r * .84)[:, None]
        s.fill(P, 1, clip); w = .013; tmp = np.zeros_like(s.lead); cv2.fillPoly(tmp, [s.px(P)], 1); s.lead[tmp > 0] = 0; s.shape(P, Z_ICE, w)
        for k in range(0, 64, 4):
            i = (k + np.arange(5)) % 64; s.fill(np.concatenate([P[i], Q[i[::-1]]]), (Z_ICE, Z_STEEL, accent, Z_STEEL)[(k // 4) % 4]); s.came([P[k], Q[k]], False, .010)
        s.came(P, True, w); s.shape(Q, Z_DEEP, w); ri = R_ * .80
        inner = np.zeros_like(s.lead); cv2.fillPoly(inner, [s.px(Q)], 1); zl, zz = s.lead.copy(), s.zone.copy()
        for k in range(3): q = s.rs.uniform(-1, 1); s.came([(x - ri, y + ri * q * .8), (x + ri, y + ri * (q * .8 + s.rs.uniform(-.3, .3)))], False, .010)
        n = s.rs.choice([1, 2, 3], p=[.35, .3, .35]); rob = [Z_ICE, accent, Z_VIOLET, Z_GREEN, Z_COBALT, Z_GRIS]
        s.shape([(x - ri * 1.1, y - ri * 1.1), (x + ri * 1.1, y - ri * 1.1), (x + ri * 1.1, y - ri * .62), (x, y - ri * .55), (x - ri * 1.1, y - ri * .62)], Z_GREEN, .010)
        for k in range(n): s.figure(x + (k - (n - 1) / 2) * ri * .62, y - ri * .74, ri * (1.52 if n < 3 or k == 1 else 1.30), rob[s.rs.randint(6)], rob[s.rs.randint(6)], .010)
        m = inner == 0; s.lead[m] = zl[m]; s.zone[m] = zz[m]

    def figure(s, x, y, h, z1, z2, w=.012, big=False, ws=1.0):
        """Robed, haloed silhouette from a handful of pieces."""
        rs = s.rs; ln = rs.uniform(-.04, .04) * h; sg = rs.choice([-1, 1]); p = lambda *q: [(x + a * h * sg * ws + ln * b, y + b * h) for a, b in q]; hx = x + ln * .87
        s.disc(hx, y + .87 * h, .125 * h * ws, Z_ICE, w); s.disc(hx, y + .87 * h, .092 * h * ws, Z_STEEL, w * .8)
        s.shape(p((-.17, 0), (.17, 0), (.135, .35), (.10, .55), (.145, .70), (.10, .765), (-.10, .765), (-.145, .70), (-.10, .55), (-.135, .35)), z1, w)
        s.shape(p((-.145, .70), (-.10, .765), (.03, .765), (.15, .42), (.19, .02), (.06, .02), (.02, .40), (-.12, .55)), z2, w); s.came(p((.08, .765), (.06, .60), (.17, .22)), False, w * .8)
        s.came(p((-.02, .0), (-.05, .28), (-.02, .48)), False, w * .8); s.disc(x + sg * .02 * h, y + .60 * h, .032 * h, Z_ICE, w * .7, 10); s.disc(hx, y + .865 * h, .056 * h * ws ** .6, Z_GRIS, w * .8, 14, .072 * h * ws ** .5)
        for k in range(7 if big else 4): a = rs.uniform(-.13, .13); s.pen(p((a, .02), (a * .8 + .01, .2), (a * .55, .42), (a * .7, .60)), False, .006)
        fy = y + .865 * h
        for q in (-1, 1): s.pen([(hx + q * .012 * h, fy + .012 * h), (hx + q * .034 * h, fy + .010 * h)], False, .010 * h)
        s.pen([(hx - .014 * h, fy - .034 * h), (hx + .014 * h, fy - .034 * h)], False, .008 * h)

    def saint(s, x, y, h, hw, clip, accent):
        """Standing figure under a gabled canopy between slender shafts."""
        top = y + h + .92; bg = [(x - hw, y), (x + hw, y), (x + hw, y + h + .1), (x, top), (x - hw, y + h + .1)]; s.fill(bg, 1, clip)
        t = np.zeros_like(s.lead); cv2.fillPoly(t, [s.px(bg)], 1); s.lead[t > 0] = 0; s.shape(bg, (Z_DEEP, Z_COBALT, Z_DEEP, Z_VIOLET)[s.rs.randint(4)])
        for yy in np.arange(y + .42, y + h, .29): s.came([(x - hw, yy), (x + hw, yy + s.rs.uniform(-.02, .02))], False, .009)
        for xx in (-.62, .0, .62): s.came([(x + xx * hw, y + .3), (x + xx * hw, y + h * 1.02)], False, .009)
        for sg in (-1, 1):
            s.shape([(x + sg * hw, y), (x + sg * hw * .80, y), (x + sg * hw * .80, y + h), (x + sg * hw, y + h)], Z_ICE, .012)
            for yy in np.arange(y, y + h, .24): s.came([(x + sg * hw, yy), (x + sg * hw * .80, yy)], False, .010)
            s.shape([(x + sg * hw * 1.02, y + h), (x + sg * hw * .78, y + h), (x + sg * hw * .90, y + h + .62)], Z_GRIS, .012); s.shape([(x + sg * hw * .80, y + h - .10), (x, y + h + .80), (x, y + h + .52), (x + sg * hw * .60, y + h - .16)], Z_ICE, .012)
            for q in (.25, .5, .75): s.came([(x + sg * hw * (.80 - .8 * q), y + h - .10 + .90 * q), (x + sg * hw * (.60 - .6 * q), y + h - .16 + .68 * q)], False, .010)
        s.disc(x, y + h + .26, .085, accent, .012, 16)
        for k in range(4): s.shape([(x + (-1 + k * .5) * hw, y), (x + (-.5 + k * .5) * hw, y), (x + (-.5 + k * .5) * hw, y + .16), (x + (-1 + k * .5) * hw, y + .16)], (Z_GRIS, Z_STEEL)[k % 2], .012)
        pr = [(Z_ICE, Z_STEEL), (Z_GRIS, Z_RED), (Z_STEEL, Z_ICE), (Z_ICE, Z_VIOLET), (Z_COBALT, Z_ICE), (Z_GRIS, Z_GREEN)][s.rs.randint(6)]; s.figure(x, y + .17, h * .97, *pr, .013, True, .74)
        for q in (.17, .33, .47, .60): s.came([(x - .14 * h, y + h * q), (x + .14 * h, y + h * (q + s.rs.uniform(-.035, .035)))], False, .008)

    def small(s, r, accent, ground=Z_DEEP):
        """Foils, petals, eyelets: concentric bands around the edge + radial cuts."""
        X, Y, M, D = s.grid(r); Zv = s.zone[r.sl]; L = s.lead[r.sl]; dm = D[M].max(); w = .013; k = s.rs.randint(1000)
        iy, ix = np.unravel_index(np.argmax(np.where(M, D - .35 * np.hypot(X - r.cx, Y - r.cy), -9)), D.shape); cx, cy = X[iy, ix], Y[iy, ix]; an = np.arctan2(Y - cy, X - cx); Zv[M] = ground
        if dm < .07: Zv[M] = (Z_ICE, Z_COBALT, accent)[k % 3]; return
        e = min(.05, dm * .3); L[M & (np.abs(D - e) < w / 2)] = 1; Zv[M & (D < e)] = Z_ICE; per = max(int(8 + 14 * dm), 8); sec = np.floor((an / TAU + .5) * per).astype(int); fr = ((an / TAU + .5) * per) % 1; rr = np.hypot(X - cx, Y - cy); cut = np.minimum(fr, 1 - fr) * TAU / per * rr < w * .45
        m = M & (D >= e); Zv[m] = np.where(sec % 2 == 0, ground, Z_COBALT)[m]; L[M & cut & (rr > dm * .42)] = 1
        if dm > .13: L[m & (np.abs(rr - dm * .72) < w / 2)] = 1; m2 = m & (rr < dm * .72); Zv[m2] = np.where(sec % 2 == 0, accent, Z_STEEL)[m2]
        m3 = m & (rr < dm * .42); Zv[m3] = Z_ICE; L[m3] = 0; L[M & (np.abs(rr - dm * .42) < w / 2)] = 1; s.ink[r.sl][m3 & (np.abs(rr - dm * (.22 + .07 * np.cos(5 * an))) < .006)] = 200

    def finish(s, grime=1.0):
        rs = s.rs; glass = (s.free > 0) & (s.lead == 0); n, lab = cv2.connectedComponents(glass.astype('u1'), connectivity=4); cnt = np.bincount((lab.astype('i8') * 10 + s.zone).ravel(), minlength=n * 10).reshape(n, 10); z = cnt.argmax(1); size = cnt.sum(1) / s.s ** 2
        u = rs.rand(n); z[(u < .013) & (size < .06)] = Z_DARK; z[(u > .991) & (size < .05)] = Z_CLEAR; col = s2l(PAL[z]) * np.exp(rs.normal(0, .26, n))[:, None] * np.exp(rs.normal(0, .09, (n, 3))); col[0] = 0
        img = col[lab].astype('f4'); h, w = lab.shape; D = cv2.distanceTransform(glass.astype('u1'), cv2.DIST_L2, 3) / s.s
        def nz(fx, fy, seed, o=3):
            out = 0; amp = 1.0
            for k in range(o): g = np.random.RandomState(seed + k).rand(max(int(fy * 2 ** k * (s.yt - s.yb)), 2) + 2, max(int(fx * 2 ** k * (s.x1 - s.x0)), 2) + 2).astype('f4'); out = out + amp * (cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) - .5); amp *= .55
            return out
        k = rs.randint(9999); img *= np.clip(1 + .42 * nz(14, 5, k), .4, 1.6)[..., None]                                          # streaky pot-metal glass
        dirt = np.clip(.80 + .60 * nz(1.1, .5, k + 10) + .42 * nz(16, .55, k + 20), .22, 1.06); edge = .50 + .50 * np.clip(D / .022, 0, 1) ** .7            # grime, runs, dark matting by the cames
        run = np.clip(nz(9, .12, k + 30, 2) * 2.2 - .25, 0, .65); fac = (1 - grime * (1 - dirt * edge)) * (1 - grime * run); img *= np.clip(fac, .06, 1.2)[..., None]; img *= (1 - .72 * (s.ink.astype('f4') / 255))[..., None]
        img *= s.bright; img[~glass] = 0; a = glass.astype('f4')
        W, H = 1024, 2048; a2 = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA); c2 = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA) / np.maximum(a2, 1e-3)[..., None]
        out = np.zeros((H, W, 4), 'u1'); out[..., :3] = np.clip(l2s(np.clip(c2, 0, 1)) * 255 + .5, 0, 255); out[..., 3] = np.clip(a2 * 255 + .5, 0, 255); s.pieces = n; return out

def glass_layers():
    """The Painter for each layer: 0 great east window, 1 flanking/west lancets, 2 clerestory, 3 aisle, 4 west rose, 5 chancel side."""
    out = []; p = Painter(win_east(), 11, bright=1.42); acc = [Z_RED, Z_VIOLET, Z_RED, Z_GREEN, Z_RED]
    for r in p.regs:
        i = int(np.clip(round((r.cx + 2.4) / 1.2), 0, 4)); tall = r.y1 - r.y0 > 2.5
        if tall and r.cy < 8.7: p.light(r, 'medallion', acc[i])
        elif tall: p.light(r, 'figure', acc[(i + 1) % 5] if i != 2 else Z_RED, ground=(Z_COBALT, Z_STEEL) if i % 2 else (Z_DEEP, Z_COBALT))
        else: p.small(r, [Z_RED, Z_VIOLET, Z_STEEL][int(abs(np.degrees(np.arctan2(r.cy - 15.9, r.cx))) // 30) % 3] if np.hypot(r.cy - 15.9, r.cx) > .2 else Z_RED)
    out.append(p); p = Painter(win_flank(), 12, bright=1.65)
    for r in p.regs: p.light(r, 'medallion', Z_VIOLET if r.cy > 11 else Z_RED, ground=(Z_COBALT, Z_STEEL)) if r.y1 - r.y0 > 2 else p.small(r, Z_RED)
    out.append(p)
    for win, sd in ((win_clere, 13), (win_aisle, 14)):
        p = Painter(win(), sd)
        for r in p.regs: p.light(r, 'grisaille', Z_RED if sd == 13 else Z_VIOLET, b=.10 if sd == 13 else .085, sp=.135 if sd == 13 else .105) if r.y1 - r.y0 > 1.5 else p.small(r, Z_RED if r.cx > -.05 else Z_VIOLET)
        out.append(p)
    p = Painter(win_west(), 15, circle=(0, 17.6, 2.15), bright=.62)
    for r in p.regs: p.small(r, Z_VIOLET if int(np.degrees(np.arctan2(r.cy - 17.6, r.cx)) // 45) % 2 else Z_RED)
    out.append(p); p = Painter(win_chancel(), 16, bright=1.45)
    for r in p.regs: p.light(r, 'medallion' if r.cy < 10 else 'figure', Z_RED if abs(r.cx) < .3 else Z_GREEN, sp=.11) if r.y1 - r.y0 > 2 else p.small(r, Z_RED)
    out.append(p); return out

def build_glass_textures(): return np.stack([p.finish() for p in glass_layers()])

def load_glass():
    """Cached build_glass_textures()."""
    p = os.path.join(C.CACHE, 'env_glass.npz'); st = _stamp()
    if os.path.exists(p):
        z = np.load(p)
        if str(z['stamp']) == st: return z['tex']
    t = build_glass_textures(); _save(p, dict(stamp=st, tex=t)); return t

# ===================================================================================== clustered piers
class Section:
    """Plan of a compound pier: arcs (cx,cz,r,deg0,deg1,n) joined by hollow points."""
    def __init__(s, arcs, joints=None):
        b, d, sh = [], [], []
        for k, (cx, cz, r, d0, d1, n) in enumerate(arcs):
            a = np.radians(np.linspace(d0, d1, n)); u = np.stack([np.cos(a), np.sin(a)], -1)
            b.append(np.array([cx, cz]) + u * r); d.append(u); sh += [k] * n
            if joints is not None and k < len(joints):
                for (x, z) in joints[k]: b.append(np.array([[x, z]])); v = np.array([[x, z]]); d.append(v / (np.linalg.norm(v) + 1e-9)); sh += [-1]
        s.b, s.d, s.sh, s.arcs = np.concatenate(b), np.concatenate(d), np.array(sh), arcs
    def loft(s, rows, tgt=None, closed=True, mat=CARV, ref=None, damage=None):
        """rows: (y, offset, blend, scale) ; blend moves the outline towards tgt*scale."""
        P = []
        for (y, e, bl, sc) in rows:
            q = s.b + s.d * e
            if damage is not None: q = damage(q, y)
            if bl: q = q * (1 - bl) + tgt * sc * bl
            P.append(np.c_[q[:, 0], np.full(len(q), y), q[:, 1]])
        P = np.array(P); return surf(P, mat, ref or (lambda c: np.stack([c[:, 0], 0 * c[:, 0], c[:, 2]], -1)), None, closed)

LEAF = np.array([(0.0, 0.0, .55), (.02, .28, .90), (.05, .56, 1.0), (.115, .79, .88), (.205, .90, .70), (.272, .85, .46), (.262, .74, .0)])  # (out, up, width)
def leaves(sites, h, w, out):
    """Crocket leaves. sites: [(px,py,pz, angle_deg)] foot points with outward direction; one merged mesh."""
    sec = np.array([(0, -.35), (1, 0), (0, .95), (-1, 0)])
    v = LEAF; lob = 1 + .16 * np.cos(np.arange(len(v)) * np.pi)
    tl = np.stack([np.gradient(v[:, 0] * out / .275), np.gradient(v[:, 1] * h)], -1); tl /= np.linalg.norm(tl, axis=1, keepdims=True)
    nrm = np.stack([tl[:, 1], -tl[:, 0]], -1)                                   # (out,up) normal
    lat = sec[None, :, 0] * (v[:, 2] * lob * w)[:, None]
    th = .24 * w * ((.35 + v[:, 2]) * (v[:, 2] > 0))[:, None] * sec[None, :, 1]
    o = (v[:, 0] * out / .275)[:, None] + nrm[:, 0:1] * th; u = (v[:, 1] * h)[:, None] + nrm[:, 1:2] * th
    ms = []
    base = orient(grid_mesh(np.stack([lat, u, o], -1), CARV, None, False, True), np.stack([lat, nrm[:, 1:2] * sec[None, :, 1], nrm[:, 0:1] * sec[None, :, 1]], -1).reshape(-1, 3) + 1e-6)
    for (x, y, z, a) in sites: ms.append(base.transformed(T(x, y, z) @ R('y', 90 - a)))
    return merge(ms)

def cap_sites(arcs, y, n_of, dr=0.0, phase=0.0, span=95):
    out = []
    for (cx, cz, r, d0, d1, _) in arcs:
        mid, k = (d0 + d1) / 2, n_of(r)
        for a in mid + (np.arange(k) - (k - 1) / 2 + phase) * (2 * span / k):
            if abs(a - mid) > span: continue
            out.append((cx + (r + dr) * np.cos(np.radians(a)), y, cz + (r + dr) * np.sin(np.radians(a)), a))
    return out

ARC_Y = 5.75        # springing of the nave arcade / aisle vaults (top of the abacus)
def pier_section():
    arcs, joints = [], []
    for k in range(8):
        a = k * 45.0; d, r, n = (.605, .165, 11) if k % 2 == 0 else (.585, .105, 9)
        arcs.append((d * np.cos(np.radians(a)), d * np.sin(np.radians(a)), r, a - 112, a + 112, n))
        j = np.radians(a + np.array([16.5, 22.5, 28.5]) + (1.5 if k % 2 == 0 else -1.5)); joints.append([(q * np.cos(x), q * np.sin(x)) for x, q in zip(j, (.51, .49, .51))])
    s = Section(arcs, joints)
    # monotone angle per point for the octagonal plinth / abacus
    n = len(s.b); jm = [i for i in range(n) if s.sh[i] == -1][1::3]; ang = np.interp(np.arange(n), jm, 22.5 + 45 * np.arange(8), left=np.nan, right=np.nan)
    i0, i7 = jm[0], jm[-1]; span = n - i7 + i0
    for i in range(n):
        if i < i0: ang[i] = -22.5 + 45 * (i + n - i7) / span
        elif i > i7: ang[i] = 337.5 + 45 * (i - i7) / span
    a = np.radians(ang); m = np.radians((ang % 45 + 45) % 45 - 0); f = np.cos(np.pi / 8) / np.cos((a + np.pi / 8) % (np.pi / 4) - np.pi / 8)
    s.tgt = np.stack([np.cos(a), np.sin(a)], -1) * f[:, None]                  # unit circum-radius octagon, flats towards the axes
    return s

def roll_rows(y0, y1, e0, bulge, n=5):
    """Convex torus rows between heights y0..y1 starting at offset e0."""
    t = np.linspace(0, np.pi, n); return [(y0 + (y1 - y0) * (1 - np.cos(q)) / 2, e0 + bulge * np.sin(q), 0, 1) for q in t]

def make_pillar(seed=0, broken=()):
    s = pier_section(); F = C.FLOOR_Y
    plinth = [(F, 0, 1, 1.05), (-.10, 0, 1, 1.05), (.12, 0, 1, 1.05), (.17, 0, 1, 1.005), (.185, 0, 1, .985), (.20, 0, 1, .955), (.40, 0, 1, .95), (.435, 0, 1, .92), (.45, 0, 1, .89), (.451, 0, 1, .4)]
    rows = [(.44, .15, 0, 1)] + roll_rows(.47, .575, .135, .045, 5) + [(.60, .095, 0, 1), (.63, .072, 0, 1), (.675, .070, 0, 1)] + roll_rows(.69, .775, .078, .032, 5) + [(.80, .05, 0, 1), (.83, .035, 0, 1), (.86, .004, 0, 1)]
    rows += [(y, 0, 0, 1) for y in (1.15, 1.6, 2.05)] + [(2.50, 0, 0, 1)] + roll_rows(2.51, 2.59, .014, .034, 4) + [(2.61, .02, 0, 1), (2.64, .032, 0, 1)] + [(2.68, 0, 0, 1)]
    rows += [(y, 0, 0, 1) for y in (3.4,)] + [(4.70, 0, 0, 1)] + roll_rows(4.71, 4.79, .008, .034, 4) + [(4.80, .004, 0, 1), (5.08, .026, 0, 1), (5.25, .07, 0, 1), (5.40, .15, 0, 1), (5.41, .172, 0, 1), (5.475, .172, 0, 1)]
    abacus = [(5.45, 0, 1, .4), (5.451, 0, 1, .90), (5.50, 0, 1, .905), (5.525, 0, 1, .875), (5.56, 0, 1, .885), (5.60, 0, 1, .925), (5.63, 0, 1, .985), (5.64, 0, 1, 1.0), (5.72, 0, 1, 1.0), (ARC_Y, 0, 1, .97), (ARC_Y + .001, 0, 1, .2)]
    rs = np.random.RandomState(seed); dmg = None
    if broken:
        ys = sorted({y for k, a, b in broken for y in (a - .02, a + .015, b - .015, b + .02)}); rows = sorted(rows + [(y, 0, 0, 1) for y in ys], key=lambda r: r[0])
        def dmg(q, y):
            q = q.copy()
            for k, a, b in broken:
                if a < y < b:
                    i = np.nonzero(s.sh == k)[0]; c = np.array(s.arcs[k][:2]); u = c / np.linalg.norm(c); e0, e1 = q[i[0]], q[i[-1]]
                    q[i] = e0 + (e1 - e0) * np.linspace(0, 1, len(i))[:, None] + u * rs.uniform(-.012, .012, (len(i), 1))
            return q
    out = [s.loft(rows, s.tgt, damage=dmg), oct_loft(plinth), oct_loft(abacus)]
    nl = lambda r: 5 if r > .13 else 3
    out += [leaves(cap_sites(s.arcs, 4.84, nl, .004), .31, .062, .135), leaves(cap_sites(s.arcs, 5.06, nl, .020, .5), .35, .066, .19)]
    return finish(out, .8, .007, 1.3, 40, 40, seed, chip=.02 + .02 * bool(broken))

def oct_loft(rows, sub=3):
    """Octagonal block, flats facing the axes, each side subdivided (so weathering can bite)."""
    a = np.radians(22.5 + 45 * np.arange(9)); c = np.stack([np.cos(a), np.sin(a)], -1); t = np.arange(8 * sub + 1) / sub; q = np.stack([np.interp(t, np.arange(9), c[:, k]) for k in (0, 1)], -1)
    P = np.array([np.c_[q[:, 0] * k, np.full(len(q), y), q[:, 1] * k] for (y, _, _, k) in rows]); return surf(P, CARV, lambda c: np.stack([c[:, 0], 0 * c[:, 0], c[:, 2]], -1))

def make_vshaft(y0=ARC_Y, y1=C.VAULT_SPRING_Y, courses=(9.98, 13.12), foot=True):
    """Triple vault shaft against a wall at z=0 (W frame); capital + abacus up to y1."""
    arcs = [(.215, .045, .08, -60, 160, 8), (0, .13, .125, -25, 205, 11), (-.215, .045, .08, 20, 240, 8)]
    s = Section(arcs, [[(.115, .06)], [(-.115, .06)]]); n = len(s.b); a = np.linspace(-8, 188, n)
    s.d[s.sh == -1] = (0, 1)
    s.tgt = np.stack([np.clip(1.5 * np.cos(np.radians(a)), -1, 1), np.clip(1.25 * np.sin(np.radians(a)), -.1, 1)], -1) * [.42, .40]
    q = y1 - 15.0
    rows = [(y0, .07, .8, .95), (y0 + .12, .07, .8, .95), (y0 + .16, .075, 0, 1), (y0 + .20, .08, 0, 1), (y0 + .25, .06, 0, 1), (y0 + .28, .035, 0, 1), (y0 + .33, .05, 0, 1), (y0 + .37, .035, 0, 1), (y0 + .40, 0, 0, 1)] if foot else [(y0, 0, 0, 1)]
    for yc in courses: rows += [(yc - .04, 0, 0, 1), (yc - .02, .03, 0, 1), (yc + .05, .055, 0, 1), (yc + .12, .035, 0, 1), (yc + .15, 0, 0, 1)]
    ys = np.arange(y0 + 1.0, y1 - 1.0, 2.2); rows += [(y, 0, 0, 1) for y in ys if all(abs(y - c) > .3 for c in courses)]
    rows = sorted(rows, key=lambda r: r[0])
    rows += [(y1 - .86, 0, 0, 1), (y1 - .84, .03, 0, 1), (y1 - .80, .035, 0, 1), (y1 - .77, .004, 0, 1), (y1 - .55, .02, 0, 1), (y1 - .40, .055, 0, 1), (y1 - .30, .10, 0, 1), (y1 - .28, .12, .5, .86), (y1 - .22, .10, 1, .92), (y1 - .16, 0, 1, 1.02), (y1 - .06, 0, 1, 1.03), (y1, 0, 1, .98), (y1 + .001, 0, 1, .1)]
    ref = lambda c: np.stack([c[:, 0], 0 * c[:, 0], np.maximum(c[:, 2] + .1, .05)], -1)
    out = [s.loft(rows, s.tgt, False, CARV, ref)]
    nl = lambda r: 4 if r > .1 else 2
    out += [leaves(cap_sites(arcs, y1 - .74, nl, .004, 0, 85), .28, .05, .12), leaves(cap_sites(arcs, y1 - .60, nl, .016, .5, 85), .30, .055, .16)]
    return finish(out, .6, .005, 1.3, 40, 32, 3)

def make_respond():
    """Half pier against the aisle outer wall (W frame), floor to aisle springing."""
    arcs = [(.30, .06, .09, -60, 165, 8), (.0, .17, .15, -30, 210, 11), (-.30, .06, .09, 15, 240, 8)]
    s = Section(arcs, [[(.17, .10), (.155, .10)], [(-.155, .10), (-.17, .10)]]); s.d[s.sh == -1] = (0, 1); n = len(s.b); a = np.linspace(-6, 186, n)
    s.tgt = np.stack([np.clip(1.45 * np.cos(np.radians(a)), -1, 1), np.clip(1.25 * np.sin(np.radians(a)), -.1, 1)], -1) * [.52, .46]; F = C.FLOOR_Y
    rows = [(F, 0, 1, 1.05), (.14, 0, 1, 1.05), (.19, 0, 1, .99), (.42, 0, 1, .98), (.46, .1, .8, .95), (.48, .10, 0, 1), (.53, .115, 0, 1), (.58, .10, 0, 1), (.62, .055, 0, 1), (.67, .06, 0, 1), (.72, .075, 0, 1), (.77, .055, 0, 1), (.80, 0, 0, 1)]
    rows += [(y, 0, 0, 1) for y in (1.4,)] + [(2.18, 0, 0, 1), (2.21, .03, 0, 1), (2.26, .045, 0, 1), (2.31, .03, 0, 1), (2.34, 0, 0, 1)] + [(y, 0, 0, 1) for y in (3.6,)]
    rows += [(4.88, 0, 0, 1), (4.90, .03, 0, 1), (4.94, .035, 0, 1), (4.97, .004, 0, 1), (5.20, .02, 0, 1), (5.36, .06, 0, 1), (5.45, .10, 0, 1), (5.47, .12, .5, .86), (5.53, .10, 1, .9), (5.59, 0, 1, 1.0), (5.70, 0, 1, 1.01), (ARC_Y, 0, 1, .97), (ARC_Y + .001, 0, 1, .1)]
    out = [s.loft(rows, s.tgt, False, CARV, lambda c: np.stack([c[:, 0], 0 * c[:, 0], np.maximum(c[:, 2] + .1, .05)], -1))]
    nl = lambda r: 4 if r > .1 else 3
    out += [leaves(cap_sites(arcs, 5.0, nl, .004, 0, 85), .29, .055, .125), leaves(cap_sites(arcs, 5.14, nl, .016, .5, 85), .31, .06, .165)]
    return finish(out, .6, .006, 1.3, 40, 32, 4, chip=.015)

# ===================================================================================== walls of the nave
WZ = 0.55                                     # arcade wall half thickness: nave face at |x| = 5.5-0.55 = 4.95
def arcade_profile():
    half = [(.70, WZ), (.70, WZ + .05)] + circ(.645, WZ + .05, .055, 30, 200, 5) + [(.575, WZ + .01), (.56, WZ)]
    half += [(.50, WZ)] + circ(.455, WZ - .055, .062, 75, 235, 6) + circ(.335, WZ - .06, .07, -20, -100, 4) + [(.30, WZ - .145)]
    half += [(.275, WZ - .15)] + circ(.235, WZ - .205, .062, 75, 235, 6) + circ(.115, WZ - .215, .065, -20, -100, 4) + [(.085, WZ - .30)]
    half += circ(.045, WZ - .36, .062, 80, 250, 6) + [(.03, .12), (.06, .06), (.06, 0)]
    return half + [(a, -z) for a, z in half[::-1][1:]]

def make_arcade(seed=0, chip=0.0):
    """One bay of the nave arcade (W frame, z=0 in the wall centre): arch mouldings + spandrels to y=10.05."""
    a = Arch(2.36, ARC_Y, 3.30); L = 3.0
    out = [arch_sweep(a, arcade_profile(), 12, ARC_Y - .06, 1)]
    for sd in (1, -1): out.append(wall_face(a, .56, ARC_Y - .05, -L, L, ARC_Y - .05, 10.05, sd * WZ, 12, sd))
    return finish(out, .5, .006, 1.3, 38, 40, seed, chip=chip, zfade=3.0)

def make_triforium(broken=0.0, seed=0):
    """Blind triforium band, y 10.0 .. 13.2."""
    out = [string_course(9.98, WZ, -3, 3), string_course(13.12, WZ, -3, 3)]; dep = .42
    for i, cx in enumerate((-1.36, 1.36)):
        a = Arch(1.08, 11.45, 1.45, cx); tr = win_trif(broken, seed + i)
        pr = [(.17, WZ), (.17, WZ + .035)] + circ(.13, WZ + .03, .04, 60, 200, 4) + [(.075, WZ)] + circ(.045, WZ - .05, .05, 70, 240, 6) + [(.03, WZ - .12), (0, WZ - .14), (0, WZ - dep)]
        out += [arch_sweep(a, pr, 8, 10.30, 1), wall_face(a, .10, 10.33, -3 if i == 0 else 0, 0 if i == 0 else 3, 10.0, 13.2, WZ, 8, 1)]
        out += [quad((cx - 1.1, 10.2, WZ - dep), (cx + 1.1, 10.2, WZ - dep), (cx + 1.1, 13.0, WZ - dep), (cx - 1.1, 13.0, WZ - dep), WALL, (0, 0, 1), (3, 3)),
                quad((cx - 1.1, 10.33, WZ - dep), (cx + 1.1, 10.33, WZ - dep), (cx + 1.1, 10.33, WZ + .01), (cx - 1.1, 10.33, WZ + .01), CARV, (0, 1, 0))]
        m = tr.mesh(WZ - .20, False).transformed(T(cx, 0, 0)); m = Mesh(m.pos, m.idx[m.pos[m.idx].min(1)[:, 1] > 10.0], m.nrm, m.uv, m.mat, m.ao); out.append(m)
        for sx in (-1.03, 0, 1.03): out.append(colonnette(cx + sx, WZ - .17, 10.33, 11.40, .055, 6))
    return finish(out, .5, .004, 1.3, 38, 32, seed, zfade=3.0)

def make_clerestory(broken=0.0, seed=0, top=24.9):
    """Clerestory wall with a two-light window, y 13.2 .. top (vault webs hide the upper part)."""
    tr = win_clere(broken, 5 + seed); a = tr.arch; t = 2 * WZ
    m, yin, zg = window_unit(a, tr.y0, t, .30, tr, n=8); up = T(0, 0, WZ)
    out = [m.transformed(up), wall_face(a, .30, yin, -3, 3, 13.2, top, WZ, 8, 1), wall_face(a, .24, tr.y0 - .25, -3, 3, 9.9, top, -WZ, 6, -1)]
    r = glass_rect(a, tr.y0, zg); r['o'] = r['o'] + [0, 0, WZ]
    return finish(out, .5, .004, 1.3, 38, 32, seed, zfade=3.0), r

# ===================================================================================== rib vaults
def vault_f(X0, h):
    Rr = (X0 * X0 + h * h) / (2 * X0); c = Rr - X0; return lambda s: np.sqrt(np.maximum(Rr * Rr - (np.abs(s) * X0 + c) ** 2, 0)), Rr, c
def s_param(X0, h, n):
    f, Rr, c = vault_f(X0, h); th = np.linspace(np.arccos(np.clip(c / Rr, -1, 1)), 0, n + 1); s = (Rr * np.cos(th) - c) / X0; s[0], s[-1] = 0, 1; return s

def rib3(P, side, prof, mat=CARV):
    """Rib along 3D path P hanging below the web; prof = [(s lateral, n downwards)]."""
    P = np.asarray(P, 'f8'); t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); side = np.asarray(side, 'f8')
    D = np.cross(t, side); D /= np.linalg.norm(D, axis=1, keepdims=True)
    mid = np.array([P[:, 0].mean(), P[:, 1].min() - 2, P[:, 2].mean()])
    if ((mid - P) * D).sum() < 0: D = -D
    pr = np.asarray(prof, 'f8'); off = pr[None, :, 0:1] * side + pr[None, :, 1:2] * D[:, None]
    ref = pr[None, :, 0:1] * side + (pr[None, :, 1:2] + .02) * D[:, None]
    return orient(grid_mesh(P[:, None] + off, mat), ref.reshape(-1, 3))

def rib_profile(w, d):
    h = [(-w, -.06), (-w, d * .20), (-w * .55, d * .36), (-w * .42, d * .56)] + circ(0, d * .74, w * .52, 200, 90, 4)
    return h + [(-a, b) for a, b in h[::-1][1:]]
RIB_D, RIB_T, RIB_W, RIB_R = rib_profile(.135, .33), rib_profile(.23, .42), rib_profile(.09, .16), rib_profile(.085, .20)

def boss(r=.36, drop=.30):
    rows = [(.02, -drop), (r * .35, -drop * .97), (r * .5, -drop * .82), (r * .55, -drop * .8), (r * .95, -drop * .62), (r, -drop * .4), (r * .8, -drop * .1), (r * .75, .1)]
    n = 16; m = lathe(rows, n, CARV); a = np.arctan2(m.pos[:, 2], m.pos[:, 0]); q = np.hypot(m.pos[:, 0], m.pos[:, 2]) / r
    m.pos[:, 1] += (.035 * np.cos(8 * a) * np.clip(q * 1.6 - .5, 0, 1)).astype('f4'); m.pos[:, [0, 2]] *= (1 + .10 * np.cos(8 * a) * (q > .6))[:, None]
    return orient(m, (0, -1, 0)) if False else m

def make_vault(X0, Z0, spring, h, dome=.05, n=11, ribs=(RIB_D, RIB_W, RIB_R), rich=True, seed=0):
    f, _, _ = vault_f(X0, h); s = s_param(X0, h, n); g = np.concatenate([-s[::-1], s[1:]]); N = len(g)
    SX, SZ = np.meshgrid(g, g, indexing='ij'); mn, mx = np.minimum(abs(SX), abs(SZ)), np.maximum(abs(SX), abs(SZ))
    Y = spring + f(mn) * (1 - dome * mx ** 2); P = np.stack([SX * X0, Y, SZ * Z0], -1).reshape(-1, 3)
    I, J = np.meshgrid(np.arange(N - 1), np.arange(N - 1), indexing='ij'); a, b, c, d = I * N + J, (I + 1) * N + J, (I + 1) * N + J + 1, I * N + J + 1
    same = ((I < n) == (J < n))[..., None]
    tri = np.where(same[..., None], np.stack([np.stack([a, b, c], -1), np.stack([a, c, d], -1)], 2), np.stack([np.stack([a, b, d], -1), np.stack([b, c, d], -1)], 2)).reshape(-1, 3)
    out = [orient(Mesh(P, tri, None, None, WALL), (0, -1, 0))]
    q = np.concatenate([-s[::-1], s[1:]])
    for sg in (1, -1):
        pp = np.stack([q * X0, spring + f(q) * (1 - dome * q ** 2), sg * q * Z0], -1); sd = np.cross([X0, 0, sg * Z0], [0, 1, 0]); out.append(rib3(pp, sd / np.linalg.norm(sd), ribs[0]))
        out.append(rib3(np.stack([0 * q + sg * (X0 - .02), spring + f(q) * (1 - dome), q * Z0], -1), (1, 0, 0), ribs[1]))
    if rich:
        u = np.linspace(-1, 1, 15); out.append(rib3(np.stack([0 * u, spring + h * (1 - dome * u ** 2), u * Z0], -1), (1, 0, 0), ribs[2])); out.append(rib3(np.stack([u * X0, spring + h * (1 - dome * u ** 2), 0 * u], -1), (0, 0, 1), ribs[2]))
    out.append(boss(.36 if rich else .24, .42 if rich else .30).transformed(T(0, spring + h, 0)))
    return finish(out, 1.2, .012, .8, 30, 32, seed)

def make_trans_rib(X0, spring, h, prof=RIB_T, dome=.05, n=16):
    f, _, _ = vault_f(X0, h); s = s_param(X0, h, n); q = np.concatenate([-s[::-1], s[1:]])
    return finish([rib3(np.stack([q * X0, spring + f(q) * (1 - dome) + .02, 0 * q], -1), (0, 0, 1), prof)], .5, .008, .8, 38, 32)

# ===================================================================================== aisles
AW_T = 1.25                                    # aisle outer wall thickness
def dado(L, y0=.12, n=4, sp=1.06, rise=.52, top=1.86, dep=.24, bench=True, xw=None):
    """Projecting blind arcade with trefoiled heads on a stone bench (W frame, back wall z=0)."""
    out = []; W = xw or (2 * L - 1.0); p = W / n; w = p * .5 - .075; x0 = -W / 2
    if bench:
        F = C.FLOOR_Y
        out.append(mould_x([(.40, F), (.40, y0 - .12), (.37, y0 - .09), (.43, y0 - .06), (.44, y0 - .02), (.42, y0), (0, y0)], -L, L, 5, CARV, (0, 1, 1)))
    for i in range(n):
        cx = x0 + p * (i + .5); a = Arch(w, sp, rise, cx)
        pr = [(.05, dep), (.05, dep + .02)] + circ(.02, dep - .01, .035, 80, 230, 4) + [(.02, dep - .07), (0, dep - .10), (0, .0)]
        out += [arch_sweep(a, pr, 6, sp, 1), wall_face(a, .04, sp, cx - p / 2, cx + p / 2, sp, top, dep, 6, 1, CARV)]
        tr = Tracery(a, y0, ((.1, .1), (.08, .09), (.035, .07))); tr.head(w, sp, rise, cx, 2, nc=13); tr.bars = tr.bars[1:]; out.append(tr.mesh(dep - .10))
    for i in range(n + 1):
        x = x0 + p * i
        out += [colonnette(x, dep - .085, y0, sp - .03, .05, 6), box(x - .085, x + .085, sp - .05, sp + .015, 0, dep + .015, CARV, .012)]
    out.append(string_course(top, dep - .02, x0 - .02, x0 + W + .02, .09, .13)); out.append(quad((x0 - .02, top + .10, dep + .01), (x0 + W + .02, top + .10, dep + .01), (x0 + W + .02, top + .30, 0), (x0 - .02, top + .30, 0), CARV, (0, 1, 1)))
    for sx in (-1, 1): out.append(quad((sx * W / 2 + sx * .02, sp, 0), (sx * W / 2 + sx * .02, sp, dep + .01), (sx * W / 2 + sx * .02, top + .1, dep + .01), (sx * W / 2 + sx * .02, top + .3, 0), CARV, (sx, 0, 0)))
    return out

def make_aisle_window(broken=0.0, seed=0):
    tr = win_aisle(broken, 6 + seed); a = tr.arch; m, yin, zg = window_unit(a, tr.y0, AW_T, .42, tr, zg=-.72)
    out = [m, wall_face(a, .42, yin, -3, 3, C.FLOOR_Y, 10.0, 0, 10, 1), wall_face(a, .33, tr.y0 - .25, -3, 3, C.FLOOR_Y, 10.4, -AW_T, 6, -1)] + dado(3.0)
    return finish(out, .6, .005, 1.3, 38, 32, seed, zfade=3.0, chip=.012), glass_rect(a, tr.y0, zg)

def grille(w, h, arch, z=0.0):
    out = []
    for x in np.arange(-w + .09, w, .155):
        y1 = float(min(arch.sp - .55, arch.top() - .1)); out += [pipe([(x, .02, z), (x, y1, z)], .011, 5), lathe([(.011, 0), (.024, .04), (.012, .09), (.0, .17)], 5, IRON, (x, y1, z))]
    for y in (.35, 1.15, arch.sp - .62): out.append(box(-w, w, y - .02, y + .02, z - .014, z + .014, IRON, .004))
    for x in np.arange(-w + .165, w - .1, .31):
        t = np.linspace(0, 2.6 * np.pi, 13); r = .062 * (1 - t / (3.6 * np.pi)); out.append(pipe(np.stack([x + r * np.cos(t), 1.36 + r * np.sin(t), 0 * t + z], -1), .008, 4))
    return out

def make_chapel(seed=0):
    """Aisle bay opening into a dark side chapel 3.6 m deep with a tomb chest and an iron grille (one leaf ajar)."""
    a = Arch(1.65, 3.3, 2.7); D = 3.6; F = .05                                  # chapel floor stands just above the water
    pr = [(.46, 0), (.46, .05)] + circ(.405, .045, .055, 60, 200, 5) + [(.33, 0)] + circ(.28, -.06, .06, 70, 235, 6) + circ(.17, -.07, .06, -15, -100, 4) + circ(.10, -.21, .06, 70, 235, 6) + [(.06, -.30), (0, -.34), (0, -AW_T)]
    out = [arch_sweep(a, pr, 12, C.FLOOR_Y, 4), wall_face(a, .34, C.FLOOR_Y, -3, 3, C.FLOOR_Y, 10.0, 0, 12, 1)]
    X, zb = 2.4, -AW_T - D
    out += [wall_face(a, 0, F - .1, -X, X, F - .1, 6.7, -AW_T, 12, -1)]
    out += [quad((-X, F, -.14), (X, F, -.14), (X, F, zb), (-X, F, zb), FLOOR, (0, 1, 0), (6, 6)), mould_x([(-.10, -.5), (-.10, F - .10), (-.06, F - .07), (-.055, F - .02), (-.08, F), (-.2, F + .002)], -X, X, 9, CARV, (0, .3, 1))]
    b = Arch(X, 3.6, 2.6); P = b.path(0, 8, F, 2)[:, 0]
    out += [surf(np.stack([np.c_[P, np.full(len(P), z)] for z in np.linspace(-AW_T, zb, 5)], 1), WALL, lambda c: np.stack([-c[:, 0], 3 - c[:, 1], 0 * c[:, 0]], -1)),
            quad((-X, F, zb), (X, F, zb), (X, 6.4, zb), (-X, 6.4, zb), WALL, (0, 0, 1), (4, 4))]
    for z in (-AW_T - .15, zb + .15, -AW_T - D / 2): out.append(rib3(np.c_[b.path(0, 8)[:, 0], np.full(17, z)], (0, 0, 1), RIB_W))
    # tomb chest with recumbent effigy
    zc = -AW_T - 2.1
    out += [box(-1.15, 1.15, F, F + .16, zc - .55, zc + .55, CARV, .02), box(-1.02, 1.02, F + .16, F + .72, zc - .43, zc + .43, CARV, .01), box(-1.14, 1.14, F + .72, F + .86, zc - .54, zc + .54, CARV, .03)]
    for i in range(7):
        t = Tracery(Arch(.11, F + .48, .15, -.87 + i * .29), F + .2, ((.05, .05), (.03, .05), (.02, .04))); t.bar(t.arch.path(0, 4, F + .2, 1)[:, 0], 1); out.append(t.mesh(zc + .435))
    y = F + .86; xs = np.linspace(-.92, .86, 26); u = (xs + .92) / 1.78                                     # effigy: feet at -x, head at +x
    wid = np.interp(u, [0, .04, .12, .45, .62, .74, .80, .84, .88, .95, 1], [.05, .13, .16, .19, .22, .235, .20, .08, .10, .10, .02]); hei = np.interp(u, [0, .03, .07, .3, .6, .74, .82, .85, .92, .97, 1], [.05, .22, .15, .17, .22, .20, .10, .11, .19, .15, .03])
    th = np.linspace(0, np.pi, 11); G = np.stack([np.repeat(xs[:, None], 11, 1), y + hei[:, None] * np.sin(th) ** .8 * (1 + .06 * np.sin(9 * th) * (u < .74)[:, None]), zc + wid[:, None] * np.cos(th)], -1); out.append(surf(G, CARV, (0, 1, 0)))
    out += [box(.60, .95, y, y + .07, zc - .2, zc + .2, CARV, .03)]
    out += [Mesh(m.pos, m.idx, None, m.uv, m.mat, m.ao).transformed(T(0, 0, -.62)) for m in grille(1.62, 2.7, a)]
    return finish(out, .8, .005, 1.3, 38, 32, seed, zfade=3.0, chip=.012, aomin=.15)

def make_aisle_end(seed=0):
    """East/west end wall of an aisle, 6.3 m wide (x -3.15..3.15), with a window."""
    tr = win_aisle(0, 9); a = tr.arch; t = 1.0; m, yin, zg = window_unit(a, tr.y0, t, .36, tr, zg=-.55); L = 3.15
    out = [m, wall_face(a, .36, yin, -L, L, C.FLOOR_Y, 10.4, 0, 12, 1), wall_face(a, .29, tr.y0 - .25, -L, L, C.FLOOR_Y, 10.4, -t, 12, -1)] + dado(L, xw=4.6)
    return finish(out, .6, .005, 1.3, 38, 32, seed), glass_rect(a, tr.y0, zg)

# ===================================================================================== wood: planks, pews
def plank(L, w, t, rs, seg=6, bev=.006, jit=.003, sag=0.0, axis='x', mat=WOOD, taper=0.0, ragged=(0, 0), lite=False):
    """Irregular board, length L along x (centre at origin), width w along y, thickness t along z. uv metres, u along grain."""
    b = min(bev, t * .4); hw, ht = w / 2, t / 2
    sec = np.array([(hw - b, ht), (0, ht), (-hw + b, ht), (-hw, ht - b), (-hw, -ht + b), (-hw + b, -ht), (0, -ht), (hw - b, -ht), (hw, -ht + b), (hw, ht - b), (hw - b, ht)])
    if lite: sec = np.array([(hw, ht), (-hw, ht), (-hw, -ht), (hw, -ht), (hw, ht)])
    x = np.linspace(-L / 2, L / 2, seg + 1); per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(sec, axis=0), axis=1))]
    k = 1 + taper * (x / L); jy, jz = rs.normal(0, jit, (2, seg + 1, 1)); wj = 1 + rs.normal(0, jit * 1.5 / max(w, .02), (seg + 1, 1))
    X = np.repeat(x[:, None], len(sec), 1)
    for e, r in ((0, ragged[0]), (-1, ragged[1])):
        if r: X[e] += (1 if e == 0 else -1) * np.abs(rs.uniform(.1, 1, len(sec))) * r; X[e, -1] = X[e, 0]
    P = np.stack([X, sec[None, :, 0] * k[:, None] * wj + jy, sec[None, :, 1] + jz + sag * (1 - (2 * x[:, None] / L) ** 2)], -1)
    u0, v0 = rs.uniform(0, 7, 2); uv = np.stack([X + u0, np.repeat(per[None] + v0, seg + 1, 0)], -1)
    off = np.stack([0 * X, np.repeat(sec[None, :, 0], seg + 1, 0), np.repeat(sec[None, :, 1], seg + 1, 0)], -1)
    m = [orient(grid_mesh(P, mat, uv), off.reshape(-1, 3))]
    for e, sg in (() if lite else ((0, -1), (-1, 1))):                        # end caps
        c = P[e].mean(0, keepdims=True); V = np.concatenate([P[e], c]); n = len(sec); i = np.arange(n - 1)
        m.append(orient(Mesh(V, np.stack([i, i + 1, np.full(n - 1, n)], -1), None, np.c_[V[:, 1] * .15 + u0, V[:, 2] + v0], mat), (sg, 0, 0)))
    m = merge(m)
    return m if axis == 'x' else m.transformed(R('z', 90) if axis == 'y' else R('y', 90))

def moulded_x(prof, L, rs, seg=5, jit=.002, mat=WOOD):
    """Closed moulded rail along x, prof = [(z,y)...] closed loop."""
    p = np.asarray(prof + prof[:1], 'f8'); x = np.linspace(-L / 2, L / 2, seg + 1); j = rs.normal(0, jit, (seg + 1, 1, 2)); per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    X = np.repeat(x[:, None], len(p), 1); P = np.stack([X, p[None, :, 1] + j[..., 1], p[None, :, 0] + j[..., 0]], -1); c = p[:-1].mean(0)
    off = np.stack([0 * X, np.repeat(p[None, :, 1] - c[1], seg + 1, 0), np.repeat(p[None, :, 0] - c[0], seg + 1, 0)], -1); u0, v0 = rs.uniform(0, 7, 2)
    m = [orient(grid_mesh(P, mat, np.stack([X + u0, np.repeat(per[None] + v0, seg + 1, 0)], -1)), off.reshape(-1, 3))]
    tri = ear_clip(p[:-1] if np.sum(p[:-1, 0] * p[1:, 1] - p[:-1, 1] * p[1:, 0]) > 0 else p[:-1][::-1]); 
    pp = p[:-1] if np.sum(p[:-1, 0] * p[1:, 1] - p[:-1, 1] * p[1:, 0]) > 0 else p[:-1][::-1]
    for sx in (-1, 1): m.append(orient(Mesh(np.c_[np.full(len(pp), sx * L / 2), pp[:, 1], pp[:, 0]], tri, None, np.c_[pp[:, 1] + u0, pp[:, 0] + v0], mat), (sx, 0, 0)))
    return merge(m)

def chaikin(P, it=1, closed=True):
    P = np.asarray(P, 'f8')
    for _ in range(it):
        Q = np.roll(P, -1, 0); N = np.stack([.75 * P + .25 * Q, .25 * P + .75 * Q], 1).reshape(-1, 2)
        P = N if closed else np.concatenate([P[:1], N[1:-3], P[-1:]])
    return P

def simplify(P, tol):
    """Drop points of a closed outline that deviate less than tol from the chord of their neighbours."""
    P = list(map(np.asarray, P))
    while len(P) > 8:
        Q = np.array(P); a, b = np.roll(Q, 1, 0), np.roll(Q, -1, 0); t = b - a; L = np.linalg.norm(t, axis=1) + 1e-9; d = np.abs(t[:, 0] * (Q - a)[:, 1] - t[:, 1] * (Q - a)[:, 0]) / L; k = int(d.argmin())
        if d[k] > tol: break
        P.pop(k)
    return np.array(P)

def pew_end_outline(broken=False, it=2):
    """Half outline (x>=0 = one side), y from the floor; poppy-head finial on top."""
    low = [(.235, 0), (.235, .09), (.215, .12), (.215, .43), (.25, .47), (.252, .52), (.215, .55), (.180, .60), (.166, .69), (.166, .84), (.194, .875), (.194, .950), (.140, .982)]                 # square shoulder that houses the top rail
    pop = [(.055, .945), (.045, .975), (.065, .985), (.115, .985), (.150, 1.02), (.150, 1.065), (.115, 1.085), (.082, 1.07), (.062, 1.09), (.078, 1.13), (.066, 1.175), (.030, 1.215), (0, 1.26)]
    rgt = np.array(low); full = np.array(pop) + [0, .055]
    if broken: full = np.array([(.055, 1.0), (.03, 1.04), (.0, 1.015)])
    lp = np.concatenate([rgt, chaikin(full, it, False) if not broken else full]); lp = lp[lp[:, 0] >= 0]
    l = lp[::-1].copy(); l[:, 0] *= -1; l = l[l[:, 0] < -1e-4]
    return np.concatenate([lp, l])

PEWT = ((.05, .05), (.024, .034), (.02, .03), (.030, .056), (.026, .088))        # tracery sections for carved wood
def wood_tr(t):
    q = t.mesh(0, False); q.mat[:] = WOOD; q.uv = np.c_[q.pos[:, 1], q.pos[:, 0] + q.pos[:, 2]].astype('f4'); return q

def make_pew_end(variant=0, hi=True):
    """Bench end, outline in XY, thickness along z; carved panel and poppy-head on both faces (variant 1: finial snapped off)."""
    broken = variant == 1; o = simplify(pew_end_outline(broken, 2 if hi else 0), .0011 if hi else 1e-5); a = Arch(.105, .60, .19); t = Tracery(a, .16, PEWT); n = 7 if hi else 3
    t.bar(a.path(0, n, .17, 1)[:, 0], 4, True); t.bar([(0, .17), (0, .52)], 4)
    if hi:
        for sx in (-1, 1): t.bar(Arch(.0525, .50, .085, sx * .0525).path(0, 4)[:, 0], 4)
        t.bar(np.stack([.045 * np.cos(np.arange(12) * TAU / 12), .665 + .045 * np.sin(np.arange(12) * TAU / 12)], -1), 4, True)
    if not hi: return finish([extrude(o, .062, .009), wood_tr(t)], .4, .004, 2.1, 35, 32, variant)
    fine = Tracery(a, .16, ((.05, .05), (.016, .082), (.012, .078), (.024, .030), (.016, .080))); q = np.linspace(0, 1, 7)                  # carved lines
    fine.bar([(-.135, .905), (0, .940), (.135, .905)], 4)
    for sx in (-1, 1):
        fine.bar(np.stack([sx * (.150 + .030 * np.sin(q * np.pi)), .20 + .34 * q], -1), 4)
        if not broken: th = np.linspace(-.6, 1.75 * np.pi, 13); r = .034 * (1 - th / 12); fine.bar(np.stack([sx * (.108 + r * np.cos(th)), 1.097 + r * np.sin(th)], -1), 4); fine.bar(np.stack([sx * (.012 + .030 * np.sin(q * np.pi)), 1.040 + .215 * q], -1), 4)
    b1 = extrude(o, .062, .013); b2 = extrude(o * [.985, .997] + [0, .0015], .0665, .010)                                               # double step = rounded, worn arris
    return finish([b1, b2, wood_tr(t), wood_tr(fine)], .25, .0045, 2.6, 42, 48, variant)

PEW_L = C.PEW_X[1] - C.PEW_X[0]
def make_pew(variant=0, seed=0):
    """Gothic pew without its bench ends. Local frame: x 0..PEW_L, y from the flooded floor, back on +z, sitter faces -z."""
    rs = np.random.RandomState(100 + seed + variant * 17); L = PEW_L; out = []; Li = L - .13
    tilt = R('x', 3.5); back = []
    rail = [(-.040, .0), (-.040, .035), (-.030, .05), (-.036, .066), (-.030, .085), (0, .095), (.030, .085), (.036, .066), (.030, .05), (.030, .0)]
    rail_b = [(-.026, 0), (-.026, .085), (-.018, .095), (.018, .095), (.026, .085), (.026, 0)]
    if variant == 2:                                                          # snapped top rail
        a = moulded_x(rail, 1.72, rs); back.append(a.transformed(T(-Li / 2 + .86, .985, 0))); b = moulded_x(rail, 1.05, rs); back.append(b.transformed(T(Li / 2 - .50, .915, .02) @ R('z', -7)))
    elif variant == 3: back.append(moulded_x(rail, 1.95, rs).transformed(T(-Li / 2 + .97, .975, 0) @ R('z', -1.5)))
    else: back.append(moulded_x(rail, Li, rs).transformed(T(0, .985 - .095, 0)))
    if variant in (2,): back[0] = back[0].transformed(T(0, -.095, 0))
    if variant == 3: back[0] = back[0].transformed(T(0, -.09, 0))
    back += [moulded_x(rail_b, Li, rs).transformed(T(0, .50, 0)), moulded_x(rail_b, Li, rs).transformed(T(0, .13, 0))]
    n = 6; pw = Li / n
    for i in range(n + 1):
        if variant == 3 and i > 4: continue
        back.append(plank(.80, .07, .040, rs, 2, axis='y', lite=True).transformed(T(np.clip(-Li / 2 + i * pw, -Li / 2 + .035, Li / 2 - .035), .52, 0)))
    miss = {0: (), 1: (2, 3), 2: (1, 4), 3: (3, 4, 5)}[variant]
    for i in range(n):
        x = -Li / 2 + (i + .5) * pw
        if i not in miss:
            p = plank(.34, pw - .055, .014, rs, 1, .004, axis='y', lite=True).transformed(T(x, .745, .002)); back.append(p)
            a = Arch(pw * .5 - .06, .76, .095, x); t = Tracery(a, .62, PEWT); t.bar(a.path(0, 4, .60, 1)[:, 0], 3); back.append(wood_tr(t))
        elif i == miss[0]: back.append(plank(.30, .10, .013, rs, 2, .004, axis='y', ragged=(.0, .07)).transformed(T(x - .06, .73, .006) @ R('z', 9)))
        if i % 2 == 0 or variant < 2: back.append(plank(.32, pw - .05, .014, rs, 1, .004, axis='y', lite=True).transformed(T(x, .35, .002)))
    out += [m.transformed(T(L / 2, 0, .155) @ tilt @ T(0, 0, -.06)) for m in back]
    # seat (two boards), kneeler / book ledge on the rear side
    if variant != 2: out.append(plank(Li, .20, .032, rs, 5, .008).transformed(T(L / 2, .475, .02) @ R('x', 90)))
    else: out.append(plank(1.3, .20, .032, rs, 5, .008, ragged=(0, .12)).transformed(T(.75, .45, .02) @ R('z', -4) @ R('x', 90)))
    out.append(plank(Li, .19, .032, rs, 5, .008).transformed(T(L / 2, .472, -.18) @ R('x', 90)))
    if variant != 3: out.append(plank(Li - .02, .125, .022, rs, 5, .006).transformed(T(L / 2, .775, .232) @ R('x', 78)))
    for x in (L * .33, L * .67): out.append(plank(.44, .30, .035, rs, 1, axis='y', lite=True).transformed(T(x, .24, .0) @ R('y', 90)))
    if variant == 3: out.append(plank(1.2, .16, .026, rs, 4, ragged=(.05, .10)).transformed(T(L * .74, .47, .12) @ R('y', 24) @ R('z', 5) @ R('x', 74)))
    return finish(out, .5, .004, 2.1, 35, 40, seed + variant)

# ===================================================================================== chancel, east and west walls
CH_X = 5.65; CH_L = 3.5; EY = 24.9             # chancel wall face, half bay, wall top
def make_chancel_bay(seed=0):   # tall three-light window over canopied stalls
    tr = win_chancel(); a = tr.arch; t = 1.2; m, yin, zg = window_unit(a, tr.y0, t, .42, tr); L = CH_L; f = C.CHANCEL_Y
    out = [m, wall_face(a, .42, yin, -L, L, C.FLOOR_Y, EY, 0, 10, 1), wall_face(a, .34, tr.y0 - .25, -L, L, C.FLOOR_Y, EY, -t, 6, -1)]
    out += dado(L, f + .45, 6, f + 1.95, .80, f + 3.15, .34, True, 6.1) + [string_course(4.55, 0, -L, L)]
    for i in range(7):                                                        # little pinnacles between the stall canopies
        x = -3.05 + 6.1 / 6 * i; out += [pinnacle(.075, f + 2.35, f + 3.95, 4, False).transformed(T(x, 0, .34))]
    return finish(out, .6, .005, 1.3, 38, 32, seed, zfade=L, chip=.01), glass_rect(a, tr.y0, zg)

def pinnacle(w, y0, y1, n=4, crockets=True):
    """Square buttress pinnacle with gablets and a crocketed spirelet."""
    H = y1 - y0; yb = y0 + H * .52; k = 2 ** .5
    rows = [(.002, y0 - w * .8), (w * k * .5, y0 - w * .45), (w * k, y0), (w * k, yb - w * .4), (w * 1.28 * k, yb - w * .25), (w * 1.28 * k, yb), (w * .9 * k, yb + w * .1), (w * .10 * k, y1 - w * .6), (w * .34 * k, y1 - w * .5), (w * .34 * k, y1 - w * .25), (.004, y1)]
    m = [lathe(rows, 4, CARV)]
    for sg in range(4):                                                      # gablets
        g = Mesh(np.array([(-w * 1.15, yb - w * .5, w * 1.3), (w * 1.15, yb - w * .5, w * 1.3), (0, yb + w * 1.9, w * 1.3), (0, yb + w * 1.9, 0)]), np.array([(0, 1, 2), (1, 3, 2), (0, 2, 3)]), None, None, CARV); m.append(g.transformed(R('y', 90 * sg)))
    if crockets:
        for j in range(3):
            q = .22 + .24 * j; y = yb + (y1 - yb) * q; r = w * (.9 - .8 * q) 
            for sg in range(4):
                u = np.array([np.cos(np.pi / 4 + sg * np.pi / 2), 0, np.sin(np.pi / 4 + sg * np.pi / 2)]); s_ = w * .34
                v = np.array([u * r * 1.2, u * (r * 1.2 + s_ * 1.5) + [0, s_ * .9, 0], [0, 0, 0] + u * r * .9 + [0, s_ * 1.6, 0]]); sd = np.cross(u, [0, 1, 0]) * s_ * .6
                V = np.concatenate([v - sd, v + sd]); V[1] = V[4] = (V[1] + V[4]) / 2
                m.append(orient(Mesh(V, np.array([(0, 1, 2), (3, 5, 4), (0, 3, 4), (0, 4, 1), (1, 4, 5), (1, 5, 2)]), None, None, CARV), lambda c, o=v.mean(0): c - o))
    return merge(m)

def make_east_wall():
    """East wall inner face, nook shafts, dado and strings. Window meshes are separate protos."""
    te, tf = win_east(), win_flank(); ae = te.arch; out = []; t = 1.4; f = C.CHANCEL_Y; B = 3.30; X = CH_X + .7
    af = lambda s: Arch(.80, tf.arch.sp, tf.arch.h, s * 4.32)
    out += [wall_face(ae, .26, 4.70, -B, B, C.FLOOR_Y, EY, 0, 24, 1), wall_face(ae, .2, 4.75, -B, B, C.FLOOR_Y, EY, -t, 24, -1)]
    for s_ in (-1, 1):
        x0, x1 = (B, X) if s_ > 0 else (-X, -B); out += [wall_face(af(s_), .18, 4.70, x0, x1, C.FLOOR_Y, EY, 0, 12, 1), wall_face(af(s_), .14, 4.75, x0, x1, C.FLOOR_Y, EY, -t, 12, -1)]
        out += [colonnette(s_ * (B - .02), .05, 4.72, 13.2, .085, 10), colonnette(s_ * 5.38, .02, 4.72, 14.6, .07, 9)]
        for y in (7.6, 10.4): out.append(lathe([(.08, y - .06), (.12, y - .03), (.125, y + .03), (.08, y + .06)], 10, CARV, (s_ * (B - .02), 0, .05)))
    out += [string_course(4.50, 0, -CH_X, CH_X, .16, .20)] + dado(CH_X, f + .02, 11, f + 2.0, .85, f + 3.25, .30, False, 11.0)
    for i in range(12): out.append(pinnacle(.07, f + 2.45, f + 4.1, 4, False).transformed(T(-5.5 + i, 0, .30)))
    return finish(out, .7, .004, 1.3, 38, 32, 1)

def make_east_window():
    t = win_east(); m, yin, zg = window_unit(t.arch, t.y0, 1.4, .26, t, zg=-.62); return finish(m, .5, .0025, 1.3, 38, 32, 2), glass_rect(t.arch, t.y0, zg)
def make_flank_window():
    t = win_flank(); m, yin, zg = window_unit(t.arch, t.y0, 1.4, .18, t, zg=-.62); return finish(m, .5, .003, 1.3, 38, 32, 2), glass_rect(t.arch, t.y0, zg)

def make_portal():
    """Great west portal: five orders, trumeau, two iron-strapped doors, tympanum relief."""
    a = Arch(1.75, 3.4, 2.75); d = 1.05; pr = [(1.18, 0), (1.18, .07)] + circ(1.11, .06, .07, 40, 200, 6) + [(1.03, 0)]
    for k in range(4): z = -.02 - k * .235; o = .98 - k * .235; pr += circ(o - .06, z - .06, .062, 70, 235, 6) + circ(o - .165, z - .07, .06, -15, -100, 4) + [(o - .20, z - .215)]
    pr += [(.02, -d + .06), (0, -d + .02), (0, -d - .25)]
    out = [arch_sweep(a, pr, 12, C.FLOOR_Y, 2)]
    for k in range(4):
        for s_ in (-1, 1): out.append(colonnette(s_ * (1.75 + .92 - k * .235), -.06 - k * .235, C.FLOOR_Y + .3, 3.44, .058, 8))
    out += [quad((-1.9, 3.2, -d - .02), (1.9, 3.2, -d - .02), (1.9, 6.4, -d - .02), (-1.9, 6.4, -d - .02), CARV, (0, 0, 1), (5, 5)), box(-1.8, 1.8, 3.18, 3.46, -d - .1, -d + .10, CARV, .03)]
    t = Tracery(a, 3.4, ((.16, .16), (.1, .14), (.05, .10))); t.foil(0, 4.55, .62, 6, TAU / 4, 0); [t.foil(s_ * .98, 3.95, .36, 4, TAU / 8, 1) for s_ in (-1, 1)]; t.fill(3.5, .16, 4); out.append(t.mesh(-d + .01))
    rs = np.random.RandomState(4)
    for s_ in (-1, 1):
        n = 5; w = 1.66 / n
        for i in range(n): out.append(plank(3.62, w - .012, .06, rs, 6, .010, .004, axis='y').transformed(T(s_ * (.04 + (i + .5) * w), 1.40, -d + .03 + rs.uniform(-.006, .006))))
        for y in (.35, 1.65, 2.85):                                          # C-scroll strap hinges
            out.append(box(min(s_ * .2, s_ * 1.68), max(s_ * .2, s_ * 1.68), y - .035, y + .035, -d + .055, -d + .078, IRON, .006))
            for sg in (-1, 1):
                th = np.linspace(0, 2.4 * np.pi, 11); r = .16 * (1 - th / (3.1 * np.pi)); out.append(pipe(np.stack([s_ * (.55 + r * np.sin(th)), y + sg * (.17 - r * np.cos(th)), 0 * th - d + .07], -1), .014, 5))
                out.append(pipe(np.stack([s_ * (1.15 + r * np.sin(th)), y + sg * (.17 - r * np.cos(th)), 0 * th - d + .07], -1), .014, 5))
        out.append(pipe(np.stack([s_ * .16 + .055 * np.cos(np.linspace(0, TAU, 13)), 1.25 + .055 * np.sin(np.linspace(0, TAU, 13)), np.full(13, -d + .09)], -1), .010, 6))
    out.append(box(-.05, .05, C.FLOOR_Y, 3.2, -d - .02, -d + .09, WOOD, .012))
    return finish(out, .7, .004, 1.3, 38, 32, 5)

def make_west_wall():
    """West wall x -4.95..4.95 (portal hole, three lancets, round window)."""
    p = Arch(1.75, 3.4, 2.75); X = 5.0; t = 1.4; out = [wall_face(p, 1.05, C.FLOOR_Y, -X, X, C.FLOOR_Y, 7.75, 0, 16, 1), quad((-X, C.FLOOR_Y, -t), (X, C.FLOOR_Y, -t), (X, 9, -t), (-X, 9, -t), WALL, (0, 0, -1), (6, 6))]
    rects = []; out.append(string_course(7.62, 0, -X, X, .16, .20))
    for cx in (-2.3, 0, 2.3):
        a = Arch(.62, 11.9 + (.8 if cx == 0 else 0), 1.35, 0); tr = Tracery(a, 8.35, ((.12, .34), (.08, .22), (.05, .15))); tr.head(.62, a.sp - .15, 1.2, 0, 1, n=6, nc=15); tr.saddle(-.62, .62, 8.35, a.sp, .62)
        m, yin, zg = window_unit(a, 8.35, t, .30, tr); m = m.transformed(T(cx, 0, 0)); x0, x1 = {-2.3: (-X, -1.15), 0: (-1.15, 1.15), 2.3: (1.15, X)}[cx]
        b = Arch(.62, a.sp, 1.35, cx); out += [m, wall_face(b, .30, yin, x0, x1, 7.75, 14.95, 0, 10, 1), wall_face(b, .24, 8.1, x0, x1, 7.75, 14.95, -t, 10, -1)]; rects.append(glass_rect(b, 8.35, zg))
    # round window: wall as polar patch around the circle
    cy, rw, ro = 17.6, 2.15, 2.62; th = np.linspace(0, TAU, 57); c_, s_ = np.cos(th), np.sin(th)
    pr = [(2.72, 0), (2.72, .05)] + circ(2.67, .05, .05, 60, 200, 4) + [(2.60, 0)] + circ(2.54, -.07, .06, 70, 235, 6) + circ(2.42, -.09, .06, -10, -100, 4) + [(2.34, -.30), (2.22, -.5), (2.15, -.55), (2.15, -.9), (2.5, -t)]
    G = np.stack([np.stack([r * c_, cy + r * s_, 0 * c_ + z], -1) for r, z in pr], 1); out.append(surf(G, CARV, lambda c: np.stack([-c[:, 0], cy - c[:, 1], 0 * c[:, 0]], -1)))
    sq = np.maximum(np.abs(c_) / X, np.where(s_ > 0, np.abs(s_) / (EY - cy), np.abs(s_) / (cy - 14.95))); bx, by = c_ / sq, cy + s_ / sq
    for r, z, sd in ((ro, 0, 1), (2.48, -t, -1)):
        k = np.array([0, .12, .4, 1.0]); G = np.stack([np.stack([r * c_ + (bx - r * c_) * q, cy + r * s_ + (by - cy - r * s_) * q, 0 * c_ + z], -1) for q in k], 1); out.append(surf(G, WALL, (0, 0, sd)))
    for sx in (-1, 1):                                                        # corners cut by the polar mapping
        for yy in (14.95, EY):
            i = [j for j in range(56) if np.sign(bx[j] + 1e-9) == sx and ((abs(abs(bx[j]) - X) < 1e-6) != (abs(abs(bx[j + 1]) - X) < 1e-6)) and ((by[j] - cy) * (yy - cy) > 0)]
            for j in i:
                for z, sd in ((0, 1), (-t, -1)): out.append(orient(Mesh(np.array([(bx[j], by[j], z), (bx[j + 1], by[j + 1], z), (sx * X, yy, z)]), np.array([[0, 1, 2]]), None, None, WALL), (0, 0, sd)))
    tr = win_west(); out.append(tr.mesh(-.72)); rects.append(dict(o=np.array([-rw, cy - rw, -.72]), u=np.array([2 * rw, 0, 0.]), v=np.array([0, 2 * rw, 0.])))
    return finish(out, .7, .004, 1.3, 38, 32, 6), rects

def make_steps():
    """Seven worn risers from the flooded floor to the chancel platform (world coordinates, x -5.65..5.65)."""
    n = 7; z0, z1 = C.STEPS_Z; rise = (C.CHANCEL_Y - C.FLOOR_Y) / n; tr = (z0 - z1) / (n - 1); X = np.linspace(-CH_X - .05, CH_X + .05, 57); pr = []
    for i in range(n):
        z, y = z0 - tr * i, C.FLOOR_Y + rise * i
        pr += [(z, y - (.05 if i == 0 else 0)), (z, y + rise * .72), (z + .035, y + rise * .78), (z + .038, y + rise * .93), (z + .015, y + rise)]
    pr.append((z1 - .40, C.CHANCEL_Y)); pr = np.array(pr); G = np.stack([np.repeat(X[:, None], len(pr), 1), np.repeat(pr[None, :, 1], len(X), 0), np.repeat(pr[None, :, 0], len(X), 0)], -1)
    wear = np.exp(-(X / 1.5) ** 2) * .028; edge = np.array([0] + [0, 0, 1, .6, .4][1:] * 1 + []) if False else np.tile([0, .2, .8, 1, .8], n).tolist() + [0]
    G[..., 1] -= wear[:, None] * np.array(edge); q = vnoise(G.reshape(-1, 3), 3.1).reshape(G.shape); G += q * .012 * np.array(edge)[None, :, None]
    return finish(surf(G, CARV, (0, 1, 1)), .4, 0, 1, 40, 32, 0, chip=.03)

def slab_floor(L, W, sx, sz, y=0.0, seed=0, gap=.006, amp=.010, mat=FLOOR):
    """Slightly uneven flagstones, footprint x -W/2..W/2, z -L/2..L/2, top at y."""
    rs = np.random.RandomState(seed); nx, nz = int(round(W / sx)), int(round(L / sz)); X = np.linspace(-W / 2, W / 2, nx + 1); Z = np.linspace(-L / 2, L / 2, nz + 1); V, F = [], []; k = 0
    for j in range(nz):
        off = (sx / 2 if j % 2 else 0); xs = np.unique(np.clip(np.r_[-W / 2, X + off, W / 2], -W / 2, W / 2))
        for i in range(len(xs) - 1):
            x0, x1, z0, z1 = xs[i] + gap, xs[i + 1] - gap, Z[j] + gap, Z[j + 1] - gap
            if x1 - x0 < .05: continue
            b = .012; h = rs.uniform(-amp, amp, 4) * .5 + rs.uniform(-amp, amp)
            c = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]; ci = [(x0 + b, z0 + b), (x1 - b, z0 + b), (x1 - b, z1 - b), (x0 + b, z1 - b)]
            V += [(p[0], y + h[q], p[1]) for q, p in enumerate(ci)] + [(p[0], y + h[q] - .025, p[1]) for q, p in enumerate(c)]
            F += [(k, k + 2, k + 1), (k, k + 3, k + 2)] + [t for q in range(4) for t in ((k + q, k + (q + 1) % 4, k + 4 + (q + 1) % 4), (k + q, k + 4 + (q + 1) % 4, k + 4 + q))]; k += 8
    m = orient(Mesh(np.array(V), np.array(F), None, None, mat), (0, 1, 0)); base = quad((-W / 2, y - .03, -L / 2), (W / 2, y - .03, -L / 2), (W / 2, y - .03, L / 2), (-W / 2, y - .03, L / 2), mat, (0, 1, 0))
    return crease_normals(merge([m, base]), 30)

# ===================================================================================== altar and furniture
def cloth_front(w, h, rs, tatter=.35, nx=54, ny=26, uv0=0.0, amp=.028):
    """Hanging cloth in the XY plane, top edge at y=0, falling to about -h; ragged hem, folds, holes; two sided."""
    u = np.linspace(0, 1, nx + 1); v = np.linspace(0, 1, ny + 1); x = (u - .5) * w
    ph = rs.uniform(0, TAU, 5); fold = sum(a * np.sin(TAU * f * u * w + p) for a, f, p in ((1, 1.3, ph[0]), (.6, 2.6, ph[1]), (.35, 4.7, ph[2])))
    hem = 1 - tatter * np.clip(.35 + .5 * np.sin(5.1 * u * w + ph[3]) + .55 * np.interp(u, np.linspace(0, 1, 23), rs.uniform(-1, 1, 23)), 0, 1.25) * .8
    X = np.repeat(x[:, None], ny + 1, 1) + .02 * np.sin(6 * v)[None] * fold[:, None]; Y = -h * hem[:, None] * v[None]; Z = amp * fold[:, None] * (v[None] ** .7) + .02 * v[None]
    P = np.stack([X, Y, Z], -1); keep = np.ones(nx * ny * 2, bool); holes = [(rs.uniform(-w / 2, w / 2), -h * rs.uniform(.42, .92), rs.uniform(.03, .085)) for _ in range(8)]
    for hx, hy, r in holes:                                                   # snap the rim vertices onto the tear so its edge is smooth
        d = np.stack([P[1:-1, 1:-1, 0] - hx, (P[1:-1, 1:-1, 1] - hy) * .55], -1); q = np.linalg.norm(d, axis=-1); rr = r * (1 + .22 * np.sin(3 * np.arctan2(d[..., 1], d[..., 0]) + hx * 9)); g = np.where((q > rr * .5) & (q < rr), rr / np.maximum(q, 1e-6), 1.0); P[1:-1, 1:-1, 0] = hx + d[..., 0] * g; P[1:-1, 1:-1, 1] = hy + d[..., 1] * g / .55
    m = surf(P, CLOTH, (0, 0, 1), np.stack([X + uv0, Y], -1)); c = m.pos[m.idx].astype('f8')
    for hx, hy, r in holes:
        d = np.stack([c[..., 0] - hx, (c[..., 1] - hy) * .55], -1); q = np.linalg.norm(d, axis=-1); rr = r * (1 + .22 * np.sin(3 * np.arctan2(d[..., 1], d[..., 0]) + hx * 9)); keep &= ~(q < rr * 1.02).all(1)
    f = m.idx[keep]; b = Mesh(m.pos - m.nrm * .004, f[:, ::-1], -m.nrm, m.uv, m.mat); return merge([Mesh(m.pos, f, m.nrm, m.uv, m.mat), b])

def candle(h, r, rs, n=8):
    """Half melted candle with a slumped top, drips and wick; base at y=0."""
    m = lathe([(r * 1.25, 0), (r * 1.15, .008), (r, .02), (r * 1.02, h * .5), (r * .97, h - .012), (r * .80, h - .002), (r * .45, h - .014), (.001, h - .018)], n, WAX)
    a = np.arctan2(m.pos[:, 2], m.pos[:, 0]); hi = np.clip(m.pos[:, 1] / h, 0, 1); m.pos[:, 1] -= (hi ** 3 * r * .9 * (1 + np.cos(a - rs.uniform(0, TAU))) * .5).astype('f4')
    out = [m, pipe([(0, h - .03, 0), (.002, h - .004, 0), (.006, h + .010, .002)], .0018, 4, IRON)]
    for _ in range(2 if r < .02 else 4):
        t = rs.uniform(0, TAU); L = rs.uniform(.25, .75) * h; y = np.linspace(h - .012, h - L, 4); out.append(pipe(np.stack([np.cos(t) * r * 1.02 + 0 * y, y - .012, np.sin(t) * r * 1.02 + 0 * y], -1), [r * .10, r * .16, r * .19, r * .10], 4, WAX))
    return merge(out)

def candlestick(h, rs, mat=BRASS, n=12):
    """Baroque-gothic altar candlestick with candle, total stick height h."""
    r = [(.115, 0), (.115, .015), (.10, .03), (.075, .05), (.038, .09), (.026, .13), (.045, .155), (.052, .175), (.040, .195), (.020, .22), (.017, h * .45), (.034, h * .48), (.044, h * .51), (.032, h * .54), (.016, h * .57), (.015, h * .82), (.030, h * .86), (.022, h * .90), (.060, h * .955), (.082, h * .975), (.080, h), (.02, h - .006)]
    return merge([lathe(r, n, mat), candle(rs.uniform(.12, .36), .021, rs).transformed(T(0, h - .008, 0))])

def make_altar():
    """Origin at ALTAR_POS (chancel platform). Front faces +z (nave)."""
    rs = np.random.RandomState(21); W, D, H = 3.3, 1.15, 1.02; y0 = .32; out = []
    for i, (gx, gz) in enumerate(((1.15, .95), (.62, .48))): out.append(box(-W / 2 - gx, W / 2 + gx, .16 * i - .02, .16 * (i + 1), -D / 2 - .15, D / 2 + gz, CARV, .02))
    out += [box(-W / 2 + .10, W / 2 - .10, y0, y0 + H - .10, -D / 2 + .10, D / 2 - .10, CARV, .01), mould_x([(D / 2 - .1, y0), (D / 2, y0), (D / 2, y0 + .08), (D / 2 - .04, y0 + .13), (D / 2 - .10, y0 + .15)], -W / 2 + .02, W / 2 - .02)]
    p = [(D / 2 - .10, H - .22), (D / 2 - .06, H - .18), (D / 2, H - .12), (D / 2 + .05, H - .10), (D / 2 + .06, H - .02), (D / 2 + .045, H)]
    out += [box(-W / 2 - .06, W / 2 + .06, y0 + H - .12, y0 + H, -D / 2 - .05, D / 2 + .06, CARV, .022)]
    n = 7
    for i in range(n):                                                        # blind niches with quatrefoils on the front
        cx = (i - (n - 1) / 2) * .44; a = Arch(.17, y0 + .56, .22, cx); t = Tracery(a, y0 + .15, ((.05, .09), (.04, .08), (.02, .05))); t.bar(a.path(0, 6, y0 + .15, 1)[:, 0], 0); t.head(.17, y0 + .56, .22, cx, 1, nc=13); out.append(t.mesh(D / 2 - .09)); out.append(colonnette(cx + .22, D / 2 - .06, y0 + .13, y0 + .62, .022, 7))
    top = y0 + H
    c = cloth_front(W - .15, .78, rs, .55, 66, 22); out.append(c.transformed(T(.05, top + .012, D / 2 + .085)))
    G = np.stack(np.meshgrid(np.linspace(-W / 2 + .12, W / 2 - .02, 30), np.linspace(-D / 2 + .12, D / 2 + .085, 8), indexing='ij'), -1); q = np.stack([G[..., 0], top + .010 + .006 * np.sin(7 * G[..., 0]) * np.cos(5 * G[..., 1]), G[..., 1]], -1); out += [surf(q, CLOTH, (0, 1, 0), G), surf(q - [0, .004, 0], CLOTH, (0, -1, 0), G)]
    for sx in (-1, 1): out.append(cloth_front(D - .1, .55, rs, .7, 18, 14).transformed(T(sx * (W / 2 + .075), top + .008, .02) @ R('y', 90 * sx)))
    for i, x in enumerate((-1.42, -1.02, -.62, .66, 1.05, 1.40)):
        h = (.62, .74, .86, .86, .74, .62)[i]; M = T(x, top + .012, -.18 + rs.uniform(-.03, .03)) @ R('z', rs.normal(0, 1.6)) @ R('x', rs.normal(0, 1.2))
        if i == 4: M = T(x - .1, top + .11, .12) @ R('y', 28) @ R('z', 91)
        out.append(candlestick(h, rs).transformed(M))
    # open missal on a cushion
    for sx in (-1, 1): g = np.linspace(0, 1, 7); X = sx * (.01 + .21 * g); Y = top + .05 + .035 * np.sin(np.pi * np.sqrt(g)); sec = [(X[k], Y[k] - (top + .05)) for k in range(7)] + [(X[6], .0), (X[0], .0)]; out.append(extrude(sec, .30, .002, DEBRIS).transformed(T(0, top + .05, .17)))
    out.append(box(-.24, .24, top + .01, top + .055, .0, .34, WOOD, .01))
    return finish(out, .6, .0025, 2.3, 38, 40, 7)

def make_reredos():
    """Carved stone screen behind the altar (origin on the platform, z=0 its front plane): niches, statues, pinnacles."""
    out = []; rs = np.random.RandomState(9); W = [(-1.98, .56, 3.05), (-1.12, .52, 3.35), (0, .74, 4.05), (1.12, .52, 3.35), (1.98, .56, 3.05)]
    out.append(box(-2.45, 2.45, -.02, 1.45, -.45, 0, CARV, .015)); out.append(string_course(1.40, 0, -2.45, 2.45, .10, .12))
    for i, (cx, w, h) in enumerate(W):
        w2 = w / 2 * .92; a = Arch(w2 * .80, h - .95, .55, cx); out += [box(cx - w2, cx + w2, 1.45, h, -.45, -.30, CARV, .01)] + [box(*sorted((cx + sg * w2, cx + sg * (w2 - .02))), 1.45, h - .004, -.32, -.006, CARV, .003) for sg in (-1, 1)]
        pr = [(w2 * .22, 0), (w2 * .22, .03), (w2 * .10, .03), (w2 * .06, -.03), (0, -.07), (0, -.32)]
        out += [arch_sweep(a, pr, 8, 1.5, 1), wall_face(a, w2 * .2, 1.5, cx - w2, cx + w2, 1.5, h, 0, 8, 1, CARV)]
        t = Tracery(a, 1.5, ((.05, .08), (.04, .07), (.022, .05))); t.head(a.w, a.sp, a.h, cx, 1, nc=17); out.append(t.mesh(-.05))
        gh = .62 if i != 2 else .95; g = np.array([(cx - w2 * 1.05, h - .05), (cx + w2 * 1.05, h - .05), (cx, h + gh)])                            # crocketed gable
        out.append(extrude(g, .17, .01, CARV).transformed(T(0, 0, -.07)))
        for sg in (-1, 1):
            e0, e1 = np.array([cx + sg * w2 * 1.08, h - .05]), np.array([cx, h + gh + .04]); out.append(box(e0[0] - .05, e0[0] + .05, h - .13, h - .02, -.09, .06, CARV, .015)); out.append(tube(np.stack([np.r_[e0, -.03], np.r_[e1, -.03]]), (0, 0, 1), np.r_[(e1 - e0)[::-1] * [1, -1], 0] / np.linalg.norm(e1 - e0), [(-.06, -.02), (.06, -.02), (.075, .02), (.03, .05), (-.03, .05), (-.075, .02)]))
            dv = (e1 - e0); 
            for q in (.2, .42, .64, .84): p = e0 + dv * q; out.append(leaves([(p[0], p[1] - .03, -.03, 90 - sg * 90 + 0)], .11, .035, .09))
        out.append(lathe([(.02, 0), (.022, .10), (.05, .13), (.055, .17), (.02, .20), (.045, .26), (.03, .33), (.0, .40)], 8, CARV, (cx, h + gh - .02, -.08)))
        if i != 3: out.append(statue(rs, h - 2.0 if i != 2 else 1.75, headless=(i == 1)).transformed(T(cx, 1.50, -.17)))
    for x, y in ((-2.42, 4.55), (-1.55, 4.95), (-.62, 5.55), (.62, 5.55), (1.55, 4.55), (2.42, 4.55)):
        if x == 1.55: out.append(box(x - .09, x + .09, .0, 3.45, -.35, .10, CARV, .012)); continue                                                   # this pinnacle has fallen
        out += [box(x - .09, x + .09, .0, 2.5, -.35, .10, CARV, .012), pinnacle(.095, 2.45, y, 4).transformed(T(x, 0, -.12))]
    return finish(out, .6, .003, 2.0, 38, 40, 8, chip=.012)

def statue(rs, h=1.4, headless=False):
    """Eroded robed figure (saint) for niches, origin at its feet, facing +z."""
    k = h / 1.75; y = np.array([0, .05, .10, .5, .9, 1.05, 1.25, 1.40, 1.46, 1.50, 1.56, 1.63, 1.71, 1.76]) * k
    rx = np.array([.24, .25, .22, .19, .185, .17, .21, .19, .10, .062, .085, .098, .075, .005]) * k; rz = np.array([.20, .21, .18, .15, .15, .14, .14, .12, .08, .065, .095, .105, .085, .005]) * k
    if headless: y, rx, rz = np.r_[y[:10], y[9] + .01], np.r_[rx[:10], .005], np.r_[rz[:10], .005]
    th = np.arange(22) * TAU / 22; f = 1 + .085 * np.sin(9 * th[None] + 2 * np.sin(y / k * 2.2)[:, None]) * np.clip(1.3 - y / k, 0, 1)[:, None]
    P = np.stack([rx[:, None] * np.cos(th) * f, np.repeat(y[:, None], 22, 1), rz[:, None] * np.sin(th) * f], -1); m = [orient(grid_mesh(P, CARV, None, False, True), lambda c: c * [1, 0, 1])]
    for s_ in (-1, 1): m.append(pipe(np.array([(s_ * .19, 1.36, 0), (s_ * .235, 1.12, .03), (s_ * .15, .98, .13), (s_ * .02, 1.10, .17)]) * k, np.array([.06, .062, .05, .035]) * k, 7, CARV))
    return merge(m)

def make_cross():
    """Tall wooden rood cross with trefoil ends, origin at its foot, leaning is applied by the instance."""
    rs = np.random.RandomState(2); out = [plank(4.7, .15, .11, rs, 10, .015, .004, axis='y').transformed(T(0, 2.35, 0)), plank(2.1, .145, .10, rs, 8, .015, .004).transformed(T(0, 3.72, .002))]
    for (x, y, a) in ((-1.05, 3.72, 180), (1.05, 3.72, 0), (0, 4.70, 90)):
        for da, r in ((0, .075), (75, .06), (-75, .06)):
            q = np.radians(a + da); th = np.arange(12) * TAU / 12; c = np.array([x + .085 * np.cos(q), y + .085 * np.sin(q)]); m = extrude(np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], -1), .085, .012); out.append(m)
    th = np.arange(29) * TAU / 28; P = np.stack([.52 * np.cos(th), 3.72 + .52 * np.sin(th), 0 * th], -1); a, b = frames(P); out.append(tube(P[:23], np.stack([np.cos(th), np.sin(th), 0 * th], -1)[:23], (0, 0, 1), [(-.035, -.03), (.035, -.03), (.035, .03), (-.035, .03)], WOOD))
    return finish(out, .4, .003, 2.0, 35, 32, 3)

def make_candelabrum(seed=0):
    """Floor standing wrought-iron hearse: tripod, twisted stem, two rings with prickets."""
    rs = np.random.RandomState(40 + seed); H = 1.62; out = [pipe([(0, .30, 0), (0, H, 0)], .016, 7), lathe([(.016, .3), (.05, .34), (.055, .38), (.02, .42)], 8, IRON), lathe([(.016, 1.0), (.045, 1.03), (.045, 1.07), (.016, 1.1)], 8, IRON)]
    for k in range(3):
        a = k * TAU / 3 + .4; u = np.array([np.cos(a), 0, np.sin(a)]); s_ = np.linspace(0, 1, 9); out.append(pipe(u[None] * (.02 + .36 * s_ ** 1.5)[:, None] + np.c_[0 * s_, .36 * (1 - s_ ** 1.2) + .03 * np.sin(s_ * 9), 0 * s_], .013, 6)); out.append(lathe([(.0, 0), (.028, .012), (.02, .03), (0, .04)], 6, IRON, tuple(u * .385)))
    for (y, r, n) in ((H - .22, .36, 8), (H, .17, 4)):
        th = np.arange(21) * TAU / 20; out.append(tube(np.stack([r * np.cos(th), 0 * th + y, r * np.sin(th)], -1), np.stack([np.cos(th), 0 * th, np.sin(th)], -1), (0, 1, 0), [(-.004, -.022), (.004, -.022), (.004, .022), (-.004, .022)], IRON))
        for k in range(4): a = k * TAU / 4 + .3; out.append(pipe([(0, y - .10, 0), (np.cos(a) * r * .6, y - .05, np.sin(a) * r * .6), (np.cos(a) * r, y, np.sin(a) * r)], .007, 5))
        for k in range(n):
            a = k * TAU / n; q = (r * np.cos(a), y + .022, r * np.sin(a)); out.append(lathe([(.006, -.03), (.03, 0), (.036, .012), (.03, .012), (.005, .004)], 8, IRON, q))
            if rs.rand() < .72: out.append(candle(rs.uniform(.04, .19), .016, rs, 7).transformed(T(q[0], q[1] + .008, q[2]) @ R('x', rs.normal(0, 4)) @ R('z', rs.normal(0, 4))))
    return finish(out, .35, .002, 2.0, 40, 32, seed)

def make_candelabrum_tall():
    """Leaning seven-light wrought-iron candelabrum, 1.86 m, S-scrolled arms (shot 4 foreground)."""
    rs = np.random.RandomState(47); H = 1.62; out = [pipe([(0, .26, 0), (0, .8, 0), (0, H, 0)], [.021, .017, .014], 8)]
    for y in (.30, .74, 1.10): out.append(lathe([(.015, y - .05), (.036, y - .025), (.050, y), (.036, y + .025), (.015, y + .05)], 9, IRON))
    out.append(lathe([(.012, H - .03), (.026, H), (.050, H + .015), (.054, H + .03), (.046, H + .034), (.012, H + .026)], 10, IRON)); out.append(candle(.15, .021, rs).transformed(T(0, H + .024, 0) @ R('z', 5)))
    for k in range(3):
        a = k * TAU / 3 + .5; u = np.array([np.cos(a), 0, np.sin(a)]); q = np.linspace(0, 1, 13); P = u[None] * (.015 + .37 * q ** 1.4)[:, None] + np.c_[0 * q, .30 * (1 - q ** 1.3) + .045 * np.sin(q * 7), 0 * q]; out.append(pipe(P, .0145, 7)); out.append(lathe([(0, -.005), (.034, .012), (.024, .035), (0, .045)], 8, IRON, tuple(u * .388)))
    for tier, (yb, yt, r, off) in enumerate(((1.10, 1.36, .40, .0), (1.32, 1.52, .235, 1.05))):
        for k in range(3):
            a = k * TAU / 3 + off + .25; u = np.array([np.cos(a), 0, np.sin(a)]); q = np.linspace(0, 1, 13); rr = r * np.sin(q * np.pi / 2) ** .9; yy = yb - .10 * np.sin(q * np.pi) + (yt - yb) * q ** 2.6; out.append(pipe(u[None] * rr[:, None] + np.c_[0 * q, yy, 0 * q], np.interp(q, [0, 1], [.012, .008]), 6))
            th = np.linspace(0, 2.2 * np.pi, 13); c = .050 * (1 - th / (3.0 * np.pi)); out.append(pipe(u[None] * (r * .55 + c * np.sin(th))[:, None] + np.c_[0 * th, yb + .005 + c * np.cos(th), 0 * th], .006, 5))
            p = u * r + [0, yt, 0]; out.append(lathe([(.008, -.03), (.03, 0), (.047, .010), (.050, .022), (.042, .024), (.008, .014)], 9, IRON, tuple(p)))
            if not (tier == 0 and k == 1): out.append(candle((.17, .06, .11, .20, .09, .13)[tier * 3 + k], .0205, rs).transformed(T(p[0], p[1] + .014, p[2]) @ R('x', rs.normal(0, 5)) @ R('z', rs.normal(0, 5))))
    return finish(out, .35, .0025, 2.0, 40, 40, 5)

def make_chandelier(seed=0):
    """Iron corona, 1.9 m across, with chains to a hub 1.5 m above; origin at the hub (hang point)."""
    rs = np.random.RandomState(60 + seed); r = .95; y = -1.75; out = [lathe([(.0, .10), (.05, .07), (.035, .03), (.08, 0), (.05, -.06), (.02, -.12), (0, -.16)], 10, IRON)]
    th = np.arange(37) * TAU / 36; rad = np.stack([np.cos(th), 0 * th, np.sin(th)], -1)
    for dy, h in ((0, .085), ): out.append(tube(rad * r + [0, y, 0], rad, (0, 1, 0), [(-.007, -h), (.007, -h), (.012, -h + .012), (.007, -h + .02), (.007, h - .02), (.012, h - .012), (.007, h), (-.007, h)], IRON))
    for k in range(24):
        a = k * TAU / 24; u = np.array([np.cos(a), 0, np.sin(a)]); out.append(orient(Mesh(np.array([u * (r + .004) + [0, y + .08, 0], u * (r + .004) + np.cross([0, 1, 0], u) * .05 + [0, y + .08, 0], u * (r + .03) + np.cross([0, 1, 0], u) * .02 + [0, y + .22, 0], u * (r + .004) - np.cross([0, 1, 0], u) * .05 + [0, y + .08, 0]]), np.array([(0, 1, 2), (0, 2, 3), (2, 1, 3)]), None, None, IRON), lambda c, u=u: np.broadcast_to(u, c.shape)))
    for k in range(12):
        a = (k + .5) * TAU / 12; q = np.array([np.cos(a) * (r + .06), y + .02, np.sin(a) * (r + .06)]); out.append(lathe([(.006, -.05), (.035, 0), (.045, .015), (.036, .018), (.006, .006)], 8, IRON, q))
        if rs.rand() < .75: out.append(candle(rs.uniform(.05, .20), .019, rs, 7).transformed(T(*q)))
    for k in range(4): a = k * TAU / 4; u = np.array([np.cos(a), 0, np.sin(a)]); out += chain(u * r + [0, y + .08, 0], np.array([0, -.10, 0]), .075, 5)
    for k in range(2): a = k * TAU / 4 + .2; u = np.array([np.cos(a), 0, np.sin(a)]); out.append(pipe([-u * r + [0, y, 0], u * r + [0, y, 0]], .010, 5))
    return finish(out, .4, .002, 2.0, 40, 24, seed)

def chain(p0, p1, link=.09, n=5, r=None):
    """Interlocked oval links between two points."""
    p0, p1 = np.asarray(p0, 'f8'), np.asarray(p1, 'f8'); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; a, b = frames(np.stack([p0, p1])); a, b = a[0], b[0]; k = max(int(L / (link * .78)), 1); r = r or link * .11; out = []
    th = np.arange(7) * TAU / 6
    for i in range(k):
        c = p0 + d * (i + .5) * L / k; s_ = a if i % 2 else b; P = c + np.outer(np.cos(th) * link * .55, d) + np.outer(np.sin(th) * link * .27, s_); t = np.gradient(P, axis=0); q = np.cross(d, s_)
        rad = np.outer(np.cos(th), d) + np.outer(np.sin(th), s_); out.append(tube(P, rad, q, [(r * np.cos(x), r * np.sin(x)) for x in np.arange(3) * TAU / 3 + .78], IRON))
    return out

def rock(rs, size, mat=CARV, flat=.7):
    from scipy.spatial import ConvexHull
    P = rs.normal(size=(15, 3)); P /= np.linalg.norm(P, axis=1, keepdims=True); P *= rs.uniform(.75, 1.05, (15, 1)) * np.array(size) * .5; h = ConvexHull(P); f = h.simplices.copy(); n = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]]); fl = (n * P[f].mean(1)).sum(1) < 0; f[fl] = f[fl][:, ::-1]; return Mesh(P, f, None, None, mat)

def make_rubble(seed=0, r=.85, h=.62, n=34):
    """Heap of fallen masonry rising from the flooded floor (origin on the floor)."""
    rs = np.random.RandomState(70 + seed); out = []
    for i in range(n):
        q = rs.uniform(0, 1) ** .6; a = rs.uniform(0, TAU); s_ = rs.uniform(.10, .36) * (1.15 - .5 * q); y = h * (1 - q) ** .9 * rs.uniform(.55, 1.0); M = T(r * q * np.cos(a), y + s_ * .22, r * q * np.sin(a)) @ R(rs.normal(size=3), rs.uniform(0, 360))
        out.append((rock(rs, (s_, s_ * rs.uniform(.5, .8), s_ * rs.uniform(.6, .9))) if rs.rand() < .62 else bevel_box(s_ * 1.2, s_ * .62, s_ * .7, .014, WALL)).transformed(M))
    out.append(colonnette(0, 0, 0, .75, .06, 9, base=False).transformed(T(-.35, h * .55, .2) @ R('y', 50) @ R('z', 68)))
    pr = np.array([(.0, .10), (.06, .12), (.12, .09), (.14, .0), (.12, -.10), (0, -.12), (-.10, -.09), (-.10, .08)]); a = Arch(2.36, 0, 3.3); P = np.c_[a.path(0, 14)[4:10, 0], np.zeros(6)]; P -= P.mean(0); t, b = frames(P); out.append(tube(P, t, b, pr, CARV).transformed(T(.3, h * .62, -.1) @ R('x', 80) @ R('z', 20)))
    return finish(out, .5, .006, 4.0, 30, 32, seed)

def make_drum(L=1.25, seed=0):
    """Fallen drum of a clustered pier, axis along x, broken ends."""
    s = pier_section(); ys = np.linspace(-L / 2, L / 2, 6); sec = s.b
    br = lambda q, e: e * (L / 2 + .10 * vnoise(np.c_[q, 0 * q[:, :1]], 1.4, 3 + e)[:, 0] + .05 * vnoise(np.c_[q, 0 * q[:, :1]], 4.5, 8 + e)[:, 1])
    P = np.array([np.c_[np.full(len(sec), y), sec] for y in ys]); P[0, :, 0] = br(sec, -1); P[-1, :, 0] = br(sec, 1); out = [surf(P, CARV, lambda c: c * [0, 1, 1], None, True)]
    for e in (-1, 1): G = np.array([np.c_[br(sec * k, e), sec * k] for k in (1, .8, .6, .4, .2, .01)]); out.append(surf(G, WALL, (e, 0, 0), None, True))
    return finish(out, .5, .006, 2.0, 38, 32, 2, chip=.04)

def make_pulpit():
    """Hexagonal stone pulpit on a stem, with a tilted wooden tester; origin on the floor."""
    F = 0; hx = lambda rows, mat=CARV: lathe(rows, 6, mat)
    out = [hx([(.62, F), (.62, .34), (.55, .40), (.30, .52), (.26, .60), (.26, 1.15), (.30, 1.2), (.42, 1.38), (.70, 1.62), (.76, 1.66), (.76, 1.74), (.70, 1.78), (.70, 2.62), (.78, 2.68), (.80, 2.76), (.74, 2.80), (.60, 2.80), (.60, 1.85), (.0, 1.85)])]
    for k in range(6):
        an = 30 + 60 * k; t = Tracery(Arch(.15, 2.25, .22), 1.8, ((.05, .07), (.04, .06), (.022, .04))); 
        for sx in (-.165, .165): t.bar(Arch(.15, 2.25, .22, sx).path(0, 5, 1.84, 1)[:, 0], 1); t.head(.15, 2.25, .22, sx, 2, nc=11)
        q = t.mesh(0); out.append(q.transformed(R('y', an) @ T(0, 0, .70 * np.cos(np.pi / 6) + .005))); a = np.radians(60 * k); out.append(colonnette(.71 * np.cos(a), .71 * np.sin(a), 1.76, 2.66, .035, 7))
    return finish(out, .6, .004, 1.6, 38, 32, 4, chip=.012)

def make_float(kind, seed=0):
    """Debris floating in the plane y~0."""
    rs = np.random.RandomState(80 + seed)
    if kind == 'planks':
        out = [plank(1.25, .15, .026, rs, 5, .006, .004, ragged=(.05, .12)).transformed(T(0, .004, 0) @ R('x', 88)), plank(.7, .11, .022, rs, 4, .005, ragged=(.10, .02)).transformed(T(.35, .012, .28) @ R('y', 37) @ R('z', 2) @ R('x', 91)), plank(.42, .05, .03, rs, 3, .005, ragged=(.05, .05)).transformed(T(-.55, .002, -.26) @ R('y', -60) @ R('x', 84))]
    elif kind == 'book':
        out = [box(-.075, .075, -.022, -.004, -.105, .105, CLOTH, .004)]; g = np.linspace(0, 1, 7)
        for sx in (-1, 1):
            X = sx * (.002 + .118 * g); Y = .004 + .020 * np.sin(np.pi * np.sqrt(g)) + .004 * g; Z = np.linspace(-.09, .09, 6); G = np.stack([np.repeat(X[:, None], 6, 1), Y[:, None] + .004 * np.sin(20 * Z + 3 * g[:, None]), np.repeat(Z[None], 7, 0)], -1); out.append(surf(G, DEBRIS, (0, 1, 0), G[..., [0, 2]])); out.append(surf(G - [0, .012, 0], DEBRIS, (0, -1, 0), G[..., [0, 2]]))
    else:
        out = []
        for _ in range(11):
            q = rs.normal(0, .42, 2); r = rs.uniform(.02, .045); u = np.linspace(-1, 1, 5); w = np.sqrt(np.maximum(1 - u ** 2, .02)) * .45; G = np.stack([np.stack([u * r * 1.5, .004 + .006 * np.abs(v) + .004 * u ** 2, v * w * r], -1) for v in (-1, 0, 1)], 1); M = T(q[0], 0, q[1]) @ R('y', rs.uniform(0, 360)); m = surf(G, DEBRIS, (0, 1, 0), G[..., [0, 2]] + rs.uniform(0, 3, 2)); out += [m.transformed(M), orient(Mesh(m.pos - [0, .003, 0], m.idx[:, ::-1], None, m.uv, m.mat), (0, -1, 0)).transformed(M)]
        for _ in range(3): q = rs.normal(0, .35, 2); an = rs.uniform(0, TAU); L = rs.uniform(.12, .3); out.append(pipe([(q[0], .003, q[1]), (q[0] + L * .5 * np.cos(an), .007, q[1] + L * .5 * np.sin(an)), (q[0] + L * np.cos(an + .3), .003, q[1] + L * np.sin(an + .3))], .005, 5, DEBRIS))
    return finish(out, .15, 0, 1, 40, 24, seed)

# ===================================================================================== assembly
def build_environment(seed=C.SEED, verbose=False):
    t0 = time.time(); protos, inst, wins, obst = {}, {}, [], []; rs = np.random.RandomState(seed); F = C.FLOOR_Y
    def add(name, mesh=None):
        if mesh is not None: protos[name] = mesh; inst.setdefault(name, [])
        return lambda M: inst[name].append(np.asarray(M, 'f8'))
    def place(name, M, rects=(), layer=0):
        inst[name].append(np.asarray(M, 'f8'))
        for r in rects:
            A = M[:3, :3]; wins.append(dict(origin=(A @ r['o'] + M[:3, 3]).astype('f4'), u=(A @ r['u']).astype('f4'), v=(A @ r['v']).astype('f4'), layer=int(layer)))
    bays = [9.0 - C.BAY * i for i in range(11)]; pz = [12.0] + list(C.PILLAR_Z)

    # ---- nave piers and vault shafts
    add('pillar_a', make_pillar(0)); add('pillar_b', make_pillar(1, ((3, 1.55, 2.95),))); add('pillar_c', make_pillar(2, ((1, .92, 1.75), (6, 3.05, 4.3))))
    add('vault_shaft', make_vshaft())
    for i, z in enumerate(pz):
        for sx in (1, -1):
            k = ('pillar_a', 'pillar_b', 'pillar_a', 'pillar_c')[(i * 2 + (sx > 0) + i // 3) % 4]
            place(k, T(sx * C.PILLAR_X, 0, z) @ R('y', 90 * rs.randint(4))); place('vault_shaft', wallM('R' if sx > 0 else 'L', sx * (C.PILLAR_X - WZ), 0, z)); obst.append(('circle', sx * C.PILLAR_X, z, 1.02))
    # ---- arcade / triforium / clerestory
    add('arcade_a', make_arcade(0, .012)); add('arcade_b', make_arcade(1, .075)); add('triforium_a', make_triforium(0, 0)); add('triforium_b', make_triforium(.3, 3))
    ca, r_cl = make_clerestory(0, 0); cb, _ = make_clerestory(.22, 4); add('clerestory_a', ca); add('clerestory_b', cb)
    for i, z in enumerate(bays):
        for sx in (1, -1):
            M = wallM('R' if sx > 0 else 'L', sx * C.PILLAR_X, 0, z); q = i + (sx > 0)
            place('arcade_b' if q % 3 == 1 else 'arcade_a', M); place('triforium_b' if q % 4 == 2 else 'triforium_a', M); place('clerestory_b' if q % 5 == 3 else 'clerestory_a', M, [r_cl], 2)
    # ---- vaults
    H = C.VAULT_APEX_Y - C.VAULT_SPRING_Y; SPR = C.VAULT_SPRING_Y
    add('vault_nave', make_vault(5.0, 3.0, SPR, H)); add('rib_nave', make_trans_rib(5.0, SPR, H)); add('vault_chancel', make_vault(CH_X, CH_L, SPR, H, seed=1)); add('rib_chancel', make_trans_rib(CH_X, SPR, H))
    ah = C.AISLE_VAULT_Y - ARC_Y; add('vault_aisle', make_vault(2.5, 3.0, ARC_Y, ah, n=7, rich=False, ribs=(rib_profile(.10, .24), rib_profile(.07, .12), None), seed=2)); add('rib_aisle', make_trans_rib(2.5, ARC_Y, ah, rib_profile(.17, .30), n=10))
    for z in bays:
        place('vault_nave', T(0, 0, z)); [place('vault_aisle', T(sx * 8.525, 0, z)) for sx in (1, -1)]
    for z in pz:
        place('rib_nave', T(0, 0, z)); [place('rib_aisle', T(sx * 8.525, 0, z)) for sx in (1, -1)]
    for z in (-57.5, -64.5): place('vault_chancel', T(0, 0, z))
    for z in (-61.0, -67.9): place('rib_chancel', T(0, 0, z))
    # ---- aisle walls, responds, chapels, aisle ends
    aa, r_a = make_aisle_window(0, 0); ab, _ = make_aisle_window(.3, 3); add('aisle_wall_a', aa); add('aisle_wall_b', ab); add('chapel', make_chapel()); add('respond', make_respond())
    q = [(-2.9, -.3), (-2.9, -5.2), (2.9, -5.2), (2.9, -.3)]; sh = [quad((a[0], -.5, a[1]), (b[0], -.5, b[1]), (b[0], 10.3, b[1]), (a[0], 10.3, a[1]), WALL, (a[0] + b[0], 0, a[1] + b[1] + 2.75)) for a, b in zip(q[:-1], q[1:])]
    add('shell_chapel', merge(sh + [quad((-2.9, 10.3, -.3), (2.9, 10.3, -.3), (2.9, 10.3, -5.2), (-2.9, 10.3, -5.2), WALL, (0, 1, 0))]))          # outer light-blocking box of a chapel
    chapels = {(-1, 2), (-1, 5), (-1, 7), (1, 4), (1, 9)}
    for i, z in enumerate(bays):
        for sx in (1, -1):
            M = wallM('R' if sx > 0 else 'L', sx * C.AISLE_X, 0, z)
            if (sx, i) in chapels: place('chapel', M); place('shell_chapel', M)
            else: place('aisle_wall_b' if (i + (sx > 0)) % 4 == 1 else 'aisle_wall_a', M, [r_a], 3)
    for z in pz:
        for sx in (1, -1): place('respond', wallM('R' if sx > 0 else 'L', sx * C.AISLE_X, 0, z)); xa, xb = sorted((sx * 11.05, sx * 10.5)); obst.append(('box', xa, z - .55, xb, z + .55))
    ae, r_e = make_aisle_end(); add('aisle_end', ae)
    for sx in (1, -1): place('aisle_end', wallM('W', sx * 8.85, 0, 12.0), [r_e], 3); place('aisle_end', wallM('E', sx * 8.85, 0, -54.0), [r_e], 3)
    # ---- west end
    add('west_portal', make_portal()); ww, r_w = make_west_wall(); add('west_wall', ww); MW = wallM('W', 0, 0, C.WEST_Z); place('west_portal', MW); place('west_wall', MW, r_w[:3], 1); wins.pop(); wins.pop(); wins.pop(); inst['west_wall'].pop(); place('west_wall', MW, r_w[:3], 1)
    A = MW[:3, :3]; r = r_w[3]; wins.append(dict(origin=(A @ r['o'] + MW[:3, 3]).astype('f4'), u=(A @ r['u']).astype('f4'), v=(A @ r['v']).astype('f4'), layer=4))
    f5, _, _ = vault_f(5.0, H); f6, _, _ = vault_f(CH_X, H); q = s_param(5.0, H, 16); q = np.concatenate([-q[::-1], q[1:]]); yv = lambda f: SPR + f(q) * .95
    slab = [surf(np.stack([np.c_[q * 5.0, yv(f5), np.full(len(q), z)] for z in (12.0, 13.0, 14.02)], 1), WALL, (0, -1, 0)), box(4.95, 6.1, F, 24.9, 11.98, 14.05, WALL, .01), box(-6.1, -4.95, F, 24.9, 11.98, 14.05, WALL, .01)]
    add('west_slab', finish(slab, 0, .003)); place('west_slab', np.eye(4))
    # ---- chancel
    blk = [box(4.955, 6.0, ARC_Y, 24.9, -54.55, -53.99, WALL, .02), box(-6.0, -4.955, ARC_Y, 24.9, -54.55, -53.99, WALL, .02), surf(np.stack([np.c_[q * 5.0, yv(f5), 0 * q - 54.0], np.c_[q * CH_X, yv(f6), 0 * q - 54.0]], 1), WALL, (0, 0, -1))]
    add('chancel_arch', finish(blk, 0, .003)); place('chancel_arch', np.eye(4)); place('rib_nave', T(0, 0, -54.3) @ S(1.02, 1, 1.25))
    cb_, r_c = make_chancel_bay(); add('chancel_bay', cb_); add('chancel_shaft', make_vshaft(C.CHANCEL_Y, SPR, (4.55, 10.4)))
    for sx in (1, -1):
        for z in (-57.5, -64.5): place('chancel_bay', wallM('R' if sx > 0 else 'L', sx * CH_X, 0, z), [r_c], 5)
        for z in (-61.0, -67.75): place('chancel_shaft', wallM('R' if sx > 0 else 'L', sx * CH_X, 0, z))
    add('steps', make_steps()); place('steps', np.eye(4)); obst.append(('box', -CH_X, C.STEPS_Z[1], CH_X, C.STEPS_Z[0])); obst[-1] = ('box', -CH_X, C.STEPS_Z[1], CH_X, C.STEPS_Z[0] - 1.2)
    # ---- east wall and the great window
    ME = wallM('E', 0, 0, C.EAST_Z); add('east_wall', make_east_wall()); place('east_wall', ME); ew, r_g = make_east_window(); add('east_window', ew); place('east_window', ME, [r_g], 0)
    fw, r_f = make_flank_window(); add('east_lancet', fw); [place('east_lancet', T(sx * 4.32, 0, 0) @ ME, [r_f], 1) for sx in (1, -1)]
    # ---- floors and light-blocking shells
    add('floor_nave', slab_floor(6.0, 22.3, .93, .75, F, 1, .005, .008)); [place('floor_nave', T(0, 0, z) @ R('y', 180 * (i % 2))) for i, z in enumerate([15.0] + bays + [-57.0])]
    add('floor_chancel', slab_floor(9.24, 11.4, .60, .58, C.CHANCEL_Y - .004, 2, .004, .004)); place('floor_chancel', T(0, 0, -63.4))
    add('shell_roof_nave', box(-7.2, 7.2, 24.85, 25.15, -3.02, 3.02, WALL, .01)); [place('shell_roof_nave', T(0, 0, z)) for z in [15.0] + bays + [-57.0, -63.0, -68.0]]
    add('shell_roof_aisle', box(-3.25, 3.25, 10.36, 10.60, -3.02, 3.02, WALL, .01)); [place('shell_roof_aisle', T(sx * 9.15, 0, z)) for z in bays + [-52.6] for sx in (1, -1)]
    # ---- altar group
    top = C.CHANCEL_Y + .32 + 1.02
    add('altar', make_altar()); place('altar', T(*C.ALTAR_POS)); add('reredos', make_reredos()); place('reredos', T(0, C.CHANCEL_Y, -64.95))
    add('rood_cross', make_cross()); MC = T(.06, 7.9, -56.9) @ R('z', -11.5) @ R('y', 6) @ S(.80); hook = [(MC @ [sx * .78, 3.80, 0, 1])[:3] for sx in (-1, 1)]; place('rood_cross', MC); place('rood_cross', T(-.10, top + .01, -63.86) @ R('z', 9.0) @ R('y', -5) @ S(.27))
    # ---- pews
    for v in range(4): add('pew_%d' % v, make_pew(v))
    for v in range(3): add('pew_end_%d' % v, make_pew_end(v))
    add('pew_end_lo', make_pew_end(0, False)); rse = np.random.RandomState(seed + 5)
    ent = [np.array(C.ENTITY[k]['pos'])[[0, 2]] for k in (3, 4)]; n = int((C.PEW_Z[0] - C.PEW_Z[1]) / C.PEW_PITCH) + 1; pulpit = (3.98, -48.05)
    for sx in (1, -1):
        for i in range(n):
            z = C.PEW_Z[0] - i * C.PEW_PITCH; x0 = C.PEW_X[0] if sx > 0 else -C.PEW_X[1]
            dz = min(abs(e[1] - z) if (e[0] > 0) == (sx > 0) else 9 for e in ent)
            r = rs.rand(8)
            if dz < 1.36 or (sx < 0 and -39.6 < z < -36.7) or (sx > 0 and abs(z - pulpit[1]) < 1.35): continue
            if r[0] < .045: continue
            v = 0 if r[1] < .50 else (1 if r[1] < .72 else (2 if r[1] < .88 else 3))
            M = T(x0 + PEW_L / 2 + rs.normal(0, .018), F + rs.uniform(-.012, .004), z + rs.normal(0, .035)) @ R('y', rs.normal(0, 1.1)) @ R('x', rs.normal(0, .7)) @ R('z', rs.normal(0, .35))
            if r[2] < .05: M = T(x0 + PEW_L / 2 + sx * .06, F + .10, z + .12) @ R('y', rs.normal(0, 4)) @ R('x', 62 + 8 * r[3]) @ T(0, -.10, 0)     # toppled on its back
            elif r[2] < .11: M = M @ R('y', rs.choice([-1, 1]) * (4 + 3 * r[3]))
            zb = M[2, 3]; M = M @ T(-PEW_L / 2, 0, 0); place('pew_%d' % v, M)                                                 # zb: centre of the pew, for the water obstacles
            for e in (0, 1):                                                  # detailed bench end towards the central walkway, plain one towards the aisle
                near = (e == 0) == (sx > 0); k = 'pew_end_%d' % rse.choice([0, 0, 2, 2, 1]) if near else 'pew_end_lo'
                if v == 3 and not near: continue
                place(k, M @ T(.035 + e * (PEW_L - .07), 0, 0) @ R('y', 90 if e else -90) @ R('z', rse.normal(0, .7)))
            obst += [('box', x0, zb + .10, x0 + PEW_L, zb + .19), ('box', x0, zb - .22, x0 + .07, zb + .22), ('box', x0 + PEW_L - .07, zb - .22, x0 + PEW_L, zb + .22)]
    # ---- furniture, ironwork
    add('pulpit', make_pulpit()); place('pulpit', T(pulpit[0], F, pulpit[1]) @ R('y', 12)); obst.append(('circle', *pulpit, .60))
    for k in range(2): add('candelabrum_%d' % k, make_candelabrum(k))
    for i, (x, z, tilt) in enumerate(((5.35, -8.8, 0), (-5.45, -15.3, 3), (5.5, -26.7, -2), (-5.4, -45.2, 4), (2.95, -55.25, 0), (-3.05, -55.1, 5), (5.45, -38.8, 2))): place('candelabrum_%d' % (i % 2), T(x, F, z) @ R('z', tilt) @ R('y', 40 * i)); obst.append(('circle', x, z, .05))
    for (x, z, a) in ((2.55, -61.9, 1), (-2.6, -61.8, -2)): place('candelabrum_0', T(x, C.CHANCEL_Y, z) @ R('z', a) @ S(1.12))
    add('candelabrum_tall', make_candelabrum_tall()); place('candelabrum_tall', T(-1.95, F - .02, -38.4) @ R('z', 8.5) @ R('x', -4) @ R('y', 20)); obst.append(('circle', -1.95, -38.4, .06))   # veils the entity in shot 4
    place('candelabrum_1', T(-9.2, F + .33, -21.5) @ R('y', 35) @ R('z', 84))
    add('chandelier', make_chandelier()); add('chain_seg', finish(chain((0, 0, 0), (0, 2.0, 0), .14), 0, 0, 1, 60))
    for (x, y, z, a, b) in ((-2.2, 8.4, -27.0, 1.2, 0), (2.3, 7.9, -39.0, -1.0, .8), (2.1, 8.1, -1.5, 9.0, -5)):
        hub = y + 1.75; place('chandelier', T(x, hub, z) @ R('z', a) @ R('x', b) @ R('y', 30 * x)); [place('chain_seg', T(x, hub + .06 + 2.0 * k, z)) for k in range(int((23.4 - hub) / 2) + 1)]
    for k in range(int((23.6 - hook[0][1]) / 2) + 1): place('chain_seg', T(hook[0][0], hook[0][1] + 2.0 * k, hook[0][2]))           # the rood hangs from one chain,
    place('chain_seg', T(*hook[1]) @ R('z', 180) @ R('x', 3)); [place('chain_seg', T(-hook[0][0] + .1, 23.6 - 2.0 * k, -56.9) @ R('z', 180)) for k in range(3)]   # the other one snapped
    # ---- ruin
    for k in range(3): add('rubble_%d' % k, make_rubble(k, (.95, .8, 1.15)[k], (.66, .52, .74)[k], (38, 30, 44)[k]))
    for i, (x, z, k, s_) in enumerate(((7.1, -17.2, 0, 1.0), (-8.9, -24.4, 1, .9), (9.3, -34.2, 2, 1.0), (-9.8, -38.0, 1, .85), (-9.0, -50.6, 2, 1.0), (5.0, -46.2, 1, .75), (-4.9, -52.4, 0, .8), (9.6, -4.0, 0, .9), (-9.9, 1.2, 1, 1.0), (4.1, -57.9, 1, .55), (8.9, -51.0, 0, 1.0))): 
        place('rubble_%d' % k, T(x, F + (0 if z > -57 else .72), z) @ R('y', 77 * i) @ S(s_)); obst.append(('circle', x, z, .7 * s_))
    add('pier_drum', make_drum())
    for (x, y, z, a) in ((7.9, .10, -14.4, 63), (-8.8, .06, -46.6, -28), (9.4, .02, -36.3, 12)): place('pier_drum', T(x, y, z) @ R('y', a) @ R('x', 31 * a)); obst.append(('circle', x, z, .62))
    for k in ('planks', 'book', 'leaves'): add('float_' + k, make_float(k))
    place('float_book', T(-1.62, .004, -1.25) @ R('y', 28)); place('float_book', T(1.75, .003, -20.45) @ R('y', -50)); place('float_book', T(-2.3, .004, -39.1) @ R('y', 110)); place('float_leaves', T(2.15, 0, -.5)); place('float_leaves', T(-2.4, 0, -4.4)); place('float_planks', T(2.3, .0, -1.2) @ R('y', 64)); place('float_planks', T(-3.2, 0, -37.9) @ R('y', 24))
    for i in range(46):
        x = rs.uniform(2.2, 9.8) * rs.choice([-1, 1]); z = rs.uniform(-54.5, 10.5)
        if any(abs(x - e[0]) < 1.0 and abs(z - e[1]) < 1.0 for e in ent) or (1.2 < abs(x) < 4.6 and -50 < z < -2 and i % 3 == 0): continue
        place('float_' + ('leaves' if i % 3 else 'planks'), T(x, .001, z) @ R('y', rs.uniform(0, 360)) @ S(rs.uniform(.8, 1.15)))
    obst += [('box', -4.9, 13.9, 4.9, 15.0)]
    env = SimpleNamespace(protos=protos, instances={k: np.asarray(v, 'f4').reshape(-1, 4, 4) for k, v in inst.items()}, windows=wins, obstacles=[(o[0],) + tuple(float(q) for q in o[1:]) for o in obst])
    validate(env)
    if verbose: summary(env); print('built in %.1f s' % (time.time() - t0))
    return env

def validate(env):
    for k, m in env.protos.items():
        for a in ('pos', 'nrm', 'uv', 'mat', 'ao'): assert np.isfinite(getattr(m, a)).all(), 'non-finite %s in proto %s' % (a, k)
        assert m.idx.min() >= 0 and m.idx.max() < len(m.pos), k; assert abs(np.linalg.norm(m.nrm, axis=1) - 1).max() < .02, 'degenerate normals in ' + k
        assert np.isfinite(env.instances[k]).all() and len(env.instances[k]), k; assert (np.linalg.det(env.instances[k][:, :3, :3]) > 0).all(), 'mirrored instance of ' + k
    for w in env.windows: assert all(np.isfinite(w[a]).all() for a in ('origin', 'u', 'v'))
    for o in env.obstacles: assert (o[0] == 'circle' and len(o) == 4 and o[3] > 0) or (o[0] == 'box' and len(o) == 5 and o[1] < o[3] and o[2] < o[4]), o

def summary(env):
    tot = 0
    for k in sorted(env.protos): n = len(env.instances[k]); t = env.protos[k].tris; tot += n * t; print('%-18s %6d tris x %3d = %7d' % (k, t, n, n * t))
    print('TOTAL protos %d, instances %d, triangles %d (unique %d), windows %d, obstacles %d' % (len(env.protos), sum(len(v) for v in env.instances.values()), tot, sum(m.tris for m in env.protos.values()), len(env.windows), len(env.obstacles)))
    return tot

# ===================================================================================== cache
def _stamp():
    import hashlib; h = hashlib.md5()
    for f in ('environment.py', 'meshlib.py', 'config.py'): h.update(open(os.path.join(C.ROOT, f), 'rb').read())
    return h.hexdigest()

def _save(path, d):
    os.makedirs(C.CACHE, exist_ok=True); tmp = path + '.%d.tmp.npz' % os.getpid(); np.savez(tmp, **d); os.replace(tmp, path)

def load_environment(rebuild=False):
    p = os.path.join(C.CACHE, 'env_geometry.npz'); st = _stamp()
    if os.path.exists(p) and not rebuild:
        z = np.load(p)
        if str(z['stamp']) == st:
            names = json.loads(str(z['names'])); protos = {n: Mesh(*(z['%s|%s' % (n, a)] for a in ('pos', 'idx', 'nrm', 'uv', 'mat', 'ao'))) for n in names}
            W = z['win']; return SimpleNamespace(protos=protos, instances={n: z[n + '|inst'] for n in names}, windows=[dict(origin=w[:3], u=w[3:6], v=w[6:9], layer=int(w[9])) for w in W], obstacles=[tuple(o) for o in json.loads(str(z['obst']))])
    env = build_environment(); d = dict(stamp=st, names=json.dumps(list(env.protos)), obst=json.dumps(env.obstacles), win=np.array([np.r_[w['origin'], w['u'], w['v'], w['layer']] for w in env.windows], 'f4'))
    for n, m in env.protos.items():
        for a in ('pos', 'idx', 'nrm', 'uv', 'mat', 'ao'): d['%s|%s' % (n, a)] = getattr(m, a)
        d[n + '|inst'] = env.instances[n]
    _save(p, d); return env

if __name__ == '__main__':
    env = load_environment(rebuild='-r' in sys.argv); summary(env)
