"""Characters: hooded protagonist (skinned), hurricane lantern, and the tall figure.

Everything is sculpted here with signed distance functions (smooth unions, carved grooves, procedural folds)
and polygonised with a sparse marching-cubes wrapper. Results are cached in cache/characters_*.npz.
Local space of every character: +Y up, facing -Z, right hand = +X, y = 0 on the (flooded) floor.
"""
import os, sys, time
import numpy as np
from config import CACHE, MAT, SEED
from meshlib import Mesh, merge, bake_self_ao, vertex_normals, crease_normals, grid_mesh, bevel_box, T, R, S

VERSION = 2
V = lambda *a: np.array(a, 'f4')

# =================================================================================== SDF toolbox
def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25
def smax(a, b, k): return -smin(-a, -b, k)
def carve(d, tool, k): return smax(d, -tool, k)
def length(p): return np.sqrt(np.einsum('...i,...i->...', p, p))
def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def unit(v): v = np.asarray(v, 'f8'); return v / np.linalg.norm(v)

def ell(P, c, r, M=None):
    """ellipsoid, optional 3x3 frame M whose rows are the local axes"""
    p = P - np.asarray(c, 'f4')
    if M is not None: p = p @ np.asarray(M, 'f4').T
    r = np.asarray(r, 'f4'); k0 = length(p / r); k1 = length(p / (r * r))
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)
def cone(P, a, b, ra, rb):
    a = np.asarray(a, 'f4'); b = np.asarray(b, 'f4'); ba = b - a; pa = P - a
    h = np.clip(pa @ ba / float(ba @ ba), 0, 1)
    return length(pa - h[..., None] * ba) - (ra + (rb - ra) * h)
def chain(P, pts, rad, k=0.0):
    d = None
    for i in range(len(pts) - 1):
        e = cone(P, pts[i], pts[i + 1], rad[i], rad[i + 1]); d = e if d is None else (smin(d, e, k) if k > 0 else np.minimum(d, e))
    return d
def seg_param(P, a, b):
    a = np.asarray(a, 'f4'); b = np.asarray(b, 'f4'); ba = b - a; h = (P - a) @ ba / float(ba @ ba)
    hc = np.clip(h, 0, 1); return h, length(P - a - hc[..., None] * ba)
def rotm(axis, deg): return R(axis, deg)[:3, :3].astype('f4')

_LAT = None
def noise(P, f=1.0, seed=0):
    """smooth value noise, ~[-1,1]"""
    global _LAT
    if _LAT is None: _LAT = np.random.RandomState(SEED + 5).uniform(-1, 1, (32, 32, 32)).astype('f4')
    q = P * f + np.array([seed * 7.31, seed * 3.77, seed * 5.13], 'f4')
    i = np.floor(q).astype('i4'); w = q - i; w = w * w * (3 - 2 * w)
    x0, y0, z0 = (i & 31)[..., 0], (i & 31)[..., 1], (i & 31)[..., 2]; x1, y1, z1 = (x0 + 1) & 31, (y0 + 1) & 31, (z0 + 1) & 31
    wx, wy, wz = w[..., 0], w[..., 1], w[..., 2]; L = _LAT
    a = L[x0, y0, z0] * (1 - wx) + L[x1, y0, z0] * wx; b = L[x0, y1, z0] * (1 - wx) + L[x1, y1, z0] * wx
    c = L[x0, y0, z1] * (1 - wx) + L[x1, y0, z1] * wx; d = L[x0, y1, z1] * (1 - wx) + L[x1, y1, z1] * wx
    return (a * (1 - wy) + b * wy) * (1 - wz) + (c * (1 - wy) + d * wy) * wz
def fbm(P, f, oct=3, seed=0):
    s = 0; a = 1.0; n = 0
    for o in range(oct): s = s + a * noise(P, f * 2.03 ** o, seed + o); n += a; a *= 0.5
    return s / n
def ridge(P, f, seed=0): return 1 - np.abs(noise(P, f, seed)) * 2

def sdf_mesh(fn, lo, hi, res, mat=0, block=8, lip=1.5, chunk=400000, clean=0):
    """Sparse marching cubes: only blocks whose centre is near the surface are evaluated at full resolution."""
    from skimage.measure import marching_cubes
    lo = np.asarray(lo, 'f8'); hi = np.asarray(hi, 'f8'); nb = np.ceil((hi - lo) / (res * block)).astype(int); n = nb * block
    ev = lambda P: np.concatenate([fn(P[i:i + chunk].astype('f4')) for i in range(0, len(P), chunk)]).astype('f4')
    C = np.stack(np.meshgrid(*[lo[k] + (np.arange(nb[k]) + 0.5) * res * block for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
    dc = ev(C); act = np.nonzero(np.abs(dc) < lip * res * block * 0.87 + 0.012)[0]
    vol = np.repeat(np.repeat(np.repeat(np.where(dc > 0, 0.1, -0.1).astype('f4').reshape(nb), block, 0), block, 1), block, 2)
    bi = np.stack(np.unravel_index(act, nb), -1) * block; o = np.stack(np.meshgrid(*[np.arange(block)] * 3, indexing='ij'), -1).reshape(-1, 3)
    step = max(1, chunk // len(o))
    for i in range(0, len(bi), step):
        I = (bi[i:i + step, None] + o[None]).reshape(-1, 3)
        vol[I[:, 0], I[:, 1], I[:, 2]] = fn((lo + I * res).astype('f4'))
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(res,) * 3); v = v + lo
    if clean:                                                              # drop floating crumbs
        from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
        g = coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2)
        lab = connected_components(g, False)[1]; cnt = np.bincount(lab[f[:, 0]], minlength=lab.max() + 1); f = f[cnt[lab[f[:, 0]]] > clean]
        use = np.zeros(len(v), bool); use[f] = True; re = np.cumsum(use) - 1; v = v[use]; f = re[f]
    e = res * 0.7; g = np.stack([ev(v + d) - ev(v - d) for d in np.eye(3) * e], -1)
    nr = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if np.mean(np.einsum('ij,ij->i', c, nr[f[:, 0]])) < 0: f = f[:, ::-1]
    return Mesh(v, f.copy(), nr, None, mat)

def split_materials(m, tri_mat):
    """give every triangle one material; vertices on material borders are duplicated (ids must never interpolate)"""
    key = m.idx.astype('i8') * 64 + np.asarray(tri_mat, 'i8')[:, None]
    u, inv = np.unique(key.ravel(), return_inverse=True); src = u // 64
    return Mesh(m.pos[src], inv.reshape(-1, 3), m.nrm[src], m.uv[src], (u % 64).astype('f4'), m.ao[src],
                None if m.bones is None else m.bones[src], None if m.weights is None else m.weights[src])

def _cached(name, build):
    path = os.path.join(CACHE, f"characters_{name}_v{VERSION}.npz")
    if os.path.exists(path): return Mesh.load(path)
    t0 = time.time(); m = build(); m.save(path); print(f"[characters] {name}: {m.tris} tris in {time.time()-t0:.1f}s", flush=True); return m

# =================================================================================== PROTAGONIST skeleton
UP_ARM, FOREARM = 0.290, 0.258
THIGH, SHIN = 0.426, 0.416
def _dir(*v): return unit(v)
J = dict(pelvis=(0, .955, 0), spine1=(0, 1.06, 0), spine2=(0, 1.18, .005), spine3=(0, 1.30, .012), neck=(0, 1.455, .018), head=(0, 1.545, .004),
         clav_L=(-.03, 1.415, 0), clav_R=(.03, 1.415, 0), uparm_L=(-.185, 1.405, .01), uparm_R=(.185, 1.405, .01),
         thigh_L=(-.092, .930, 0), thigh_R=(.092, .930, 0))
J = {k: np.array(v, 'f8') for k, v in J.items()}
DIR_UPARM = dict(L=_dir(-.46, -.88, -.10), R=_dir(.50, -.785, -.366))
DIR_FORE = dict(L=_dir(-.24, -.89, -.38), R=_dir(.06, -.25, -.965))
PALM = dict(L=_dir(.93, -.05, -.36), R=_dir(.0, -.968, .25))          # palm normals (roughly), re-orthogonalised below
HAND = {}                                                             # wrist frames: columns = (thumb side, fingers, palm)
for s in 'LR':
    J['forearm_' + s] = J['uparm_' + s] + UP_ARM * DIR_UPARM[s]
    J['hand_' + s] = J['forearm_' + s] + FOREARM * DIR_FORE[s]
    y = DIR_FORE[s]; z = unit(PALM[s] - y * (PALM[s] @ y)); x = np.cross(y, z) * (1 if s == 'R' else -1)
    HAND[s] = np.stack([x, y, z], 1)                                  # one of the two frames is mirrored, on purpose
    sx = -1 if s == 'L' else 1
    J['shin_' + s] = J['thigh_' + s] + THIGH * unit((sx * .008, -1, -.012))
    J['foot_' + s] = J['shin_' + s] + SHIN * unit((sx * .004, -1, .05))
FOOT_Y = float(J['foot_L'][1]); BALL_OFF = 0.135; HEEL_OFF = 0.055      # ankle height, ball / heel distance from the ankle
# finger tables in hand space (x thumb side, y along fingers, z palm)
FING = dict(index=((.029, .088, 0), (.046, .027, .022), .0088), middle=((.0095, .092, -.002), (.050, .031, .024), .0090),
            ring=((-.0095, .088, -.001), (.046, .029, .023), .0086), little=((-.027, .079, .002), (.036, .021, .020), .0076))
CURL_BIND = (24., 30., 18.)                                            # flexion at MCP, PIP, DIP in the bind pose
THUMB = ((.018, .020, .008), (.040, .052, .016), (.047, .084, .022), (.047, .108, .027))
GRIP = np.array((.001, .088, .0285))                                   # where the lantern bail sits (hand space)
def finger_pts(name, curl=CURL_BIND):
    b, L, r = FING[name]; p = [np.array(b, 'f8')]; a = 0; side = b[0] * 1.2
    for l, c in zip(L, curl): a += np.radians(c); p.append(p[-1] + l * np.array([side * .25, np.cos(a), np.sin(a)]))
    return p, r
for s in 'LR':
    w = lambda q: J['hand_' + s] + HAND[s] @ np.asarray(q, 'f8')
    pi, _ = finger_pts('index'); pm, _ = finger_pts('ring')
    J['index1_' + s], J['index2_' + s] = w(pi[0]), w(pi[1]); J['fing1_' + s], J['fing2_' + s] = w(pm[0]), w(pm[1])
    J['thumb_' + s] = w(THUMB[1])
N_SKIRT = 8; SKIRT_PIVOT_Y = 0.95
for i in range(N_SKIRT):                                               # azimuth 0 = front (-Z), 90 = right (+X)
    a = np.radians(i * 360 / N_SKIRT); J[f'skirt{i}'] = np.array([.13 * np.sin(a), SKIRT_PIVOT_Y, -.10 * np.cos(a)])

PARENTS = dict(pelvis=None, spine1='pelvis', spine2='spine1', spine3='spine2', neck='spine3', head='neck')
for s in 'LR':
    PARENTS.update({'clav_' + s: 'spine3', 'uparm_' + s: 'clav_' + s, 'forearm_' + s: 'uparm_' + s, 'hand_' + s: 'forearm_' + s,
                    'index1_' + s: 'hand_' + s, 'index2_' + s: 'index1_' + s, 'fing1_' + s: 'hand_' + s, 'fing2_' + s: 'fing1_' + s, 'thumb_' + s: 'hand_' + s,
                    'thigh_' + s: 'pelvis', 'shin_' + s: 'thigh_' + s, 'foot_' + s: 'shin_' + s})
PARENTS.update({f'skirt{i}': 'pelvis' for i in range(N_SKIRT)})
BONES = list(PARENTS); BI = {b: i for i, b in enumerate(BONES)}; NB = len(BONES)
BIND = np.stack([J[b] for b in BONES])
MOUTH = np.array([0, 1.553, -.098])                                    # bind-space mouth
assert NB <= 48

# =================================================================================== protagonist: coat
_Y = np.array([.40, .52, .62, .74, .86, .95, 1.005, 1.045, 1.09, 1.16, 1.26, 1.34, 1.40, 1.45, 1.50, 1.55])
_A = np.array([.262, .252, .240, .222, .200, .180, .166, .162, .172, .184, .196, .196, .176, .118, .088, .080])
_B = np.array([.232, .224, .212, .196, .176, .156, .143, .139, .147, .156, .160, .150, .134, .110, .092, .085])
_CZ = np.array([.012, .012, .010, .008, .006, .004, .002, .002, .002, .002, .004, .010, .014, .016, .014, .012])
HEM_Y = 0.525
from scipy.interpolate import PchipInterpolator as _Pch
_YF = np.linspace(_Y[0], _Y[-1], 400)
def _smooth_prof(v):
    from scipy.ndimage import gaussian_filter1d
    w = gaussian_filter1d(_Pch(_Y, v)(_YF), 5, mode='nearest'); return lambda y: np.interp(y, _YF, w)
_PC = [_smooth_prof(v) for v in (_A, _B, _CZ)]
def _cusp(x, p=.75): return 2 * np.abs(np.cos(x * .5)) ** p - 1        # rounded ridges, sharp valleys

def _crush(l, ang, P, pitch, seed):
    """compression folds of thick wet cloth along a limb: diagonal, branching, merging, never complete rings"""
    n1 = noise(P, 8.5, seed); n2 = noise(P, 12.0, seed + 1); a = np.clip(.50 + 1.15 * noise(P, 9.5, seed + 2), 0, 1.25); s1 = np.sin(ang + .6 + seed); s2 = np.sin(ang + 2.7 + seed * 1.7)
    f1 = _cusp(l * 6.2832 / pitch + 2.5 * s1 + 4.8 * n1, .75); f2 = _cusp(l * 6.2832 / (pitch * .66) - 2.9 * s2 + 5.5 * n2, .85)
    return a * f1 + .62 * np.clip(1.05 - a, 0, 1) * f2
def _torso_param(P):
    y = P[..., 1]; yc = np.clip(y, _Y[0], _Y[-1]); a, b, cz = (f(yc).astype('f4') for f in _PC)
    x, z = P[..., 0], P[..., 2] - cz; th = np.arctan2(x, -z)             # 0 = front, + = right
    k = np.sqrt((x / a) ** 2 + (z / b) ** 2); return y, a, b, k, th
def _skirt_folds(P, th, y):
    """vertical drape: deep irregular pipes that start under the belt, merge and split on the way down"""
    w = th + .30 * np.sin(th * 2 + 1.1) + .16 * np.sin(th * 3 - .6) + .10 * noise(P * V(3, 1.1, 3), 1.0, 3) * 1.6
    g = np.clip((1.03 - y) / .50, 0, 1); amp = .0035 + .021 * g ** .8
    f = _cusp(w * 7 + .5 + .5 * np.sin(y * 7)) * .62 + _cusp(w * 11 + 2.1 - 1.2 * (y - .7)) * .34 * sstep(1.0, .75, y)
    f = f + _cusp(w * 23 + 1.0, .9) * .42 * np.exp(-((y - .985) / .045) ** 2)
    return amp * f
def _coat_body(P):
    y, a, b, k, th = _torso_param(P); r = np.minimum(a, b)
    f = _skirt_folds(P, th, y) * sstep(1.04, 1.0, y)
    # blouse of fabric hanging over the belt, gathered
    up = np.exp(-((y - 1.082) / .040) ** 2); f = f + up * (.010 + .0065 * _cusp(th * 15 + 2 * np.sin(th * 2) + 25 * (y - 1.08) * np.sin(th * 3)))
    # diagonal tension folds chest/back
    f = f + sstep(1.10, 1.2, y) * sstep(1.45, 1.36, y) * .0055 * _cusp((y * 46 + 7.0 * np.abs(np.sin(th * .5 + .2)) + 3 * noise(P, 7, 9)), .8)
    f = f + .0042 * fbm(P * V(1.5, .55, 1.5), 13, 3, 21) + .0016 * np.clip(ridge(P * V(1.3, .5, 1.3), 34, 4), 0, 1)
    return (k - 1) * r * .92 - f, y, th, k * r
def _sleeve(P, s):
    A, B, C = J['uparm_' + s], J['forearm_' + s], J['hand_' + s]; C = C + unit(C - B) * .012
    h1, d1 = seg_param(P, A, B); h2, d2 = seg_param(P, B, C)
    r1 = .073 - .013 * np.clip(h1, 0, 1); r2 = .061 - .008 * np.clip(h2, 0, 1) + .007 * sstep(.72, 1.0, h2)
    e1, e2 = d1 - r1, d2 - r2; d = smin(e1, e2, .045)
    l = np.where(e1 < e2, np.clip(h1, -.3, 1) * UP_ARM, UP_ARM + np.clip(h2, 0, 1.2) * FOREARM)     # arclength along the arm
    inner = unit((A + C) * .5 - B); q = P - B.astype('f4'); side = (q @ inner.astype('f4')) / .06         # +1 on the inside of the elbow
    ang = np.arctan2(q @ unit(np.cross(C - B, inner)).astype('f4'), side * .06)
    elbow = np.exp(-((l - UP_ARM) / .062) ** 2) * (.45 + .55 * np.clip(side, -.4, 1)); cuff = np.exp(-((l - UP_ARM - FOREARM * .80) / .055) ** 2)
    f = (.0105 * elbow + .0062 * cuff + .0020) * _crush(l, ang, P, .054, 31 + 7 * (s == 'R')) + .0045 * elbow * np.clip(-side, 0, 1)
    f = f + .0060 * _cusp(ang * 2 + l * 16 + 2 * noise(P, 6, 5), .9) * sstep(UP_ARM + .16, .06, l) + .0035 * fbm(P, 15, 3, 40)
    # turned-back cuff band
    f = f + .0045 * sstep(.815, .83, h2)
    d = (d - f) * .9
    cut = (h2 - 1.02) * FOREARM; d = smax(d, cut, .008)
    hol = np.maximum(d2 - (r2 - .012), -(h2 - .80) * FOREARM); return carve(d, hol, .006)
def _hemline(th): return 1.185 - .030 * np.cos(th) ** 2 + .012 * np.sin(th * 3 + 1) + .006 * np.sin(th * 7)
def _hood_parts(P):
    """outer hood solid and the cavity that is carved from it"""
    y = P[..., 1]
    o = ell(P, (0, 1.635, .012), (.122, .148, .148))
    o = smin(o, ell(P, (.006, 1.660, .105), (.062, .082, .085)), .10)                    # slack point at the back
    o = smin(o, ell(P, (0, 1.688, -.070), (.080, .090, .092)), .07)                      # peak over the brow
    o = smin(o, ell(P, (0, 1.560, -.030), (.102, .100, .122)), .05)                      # cheeks of the hood
    o = smin(o, chain(P, [(0, 1.735, -.010), (.004, 1.768, .045), (.010, 1.752, .108), (.014, 1.700, .150)], [.052, .034, .026, .024], .03), .075)      # soft point, soaked, slumped to the back
    # drape: folds that run from the peak down and back to the nape, tighter near the neck
    ax = np.arctan2(P[..., 2] - .02, np.abs(P[..., 0]) + .02)
    f = .0060 * _cusp(ax * 6.5 + (y - 1.6) * 16 + np.sign(P[..., 0]) * .8 + 2 * noise(P, 7, 60), .85) * sstep(1.76, 1.60, y)
    f = f + .0070 * _cusp((y - 1.5) * 150 + 2.4 * np.sin(np.arctan2(P[..., 0], P[..., 2]) * 1.5) + 3 * noise(P, 9, 61), .85) * np.exp(-((y - 1.535) / .04) ** 2) * sstep(-.05, .06, P[..., 2])
    f = f + .0035 * fbm(P, 14, 3, 63)
    o = (o - f) * .93
    c = ell(P, (0, 1.628, -.040), (.096, .128, .118))
    c = smin(c, ell(P, (0, 1.612, -.150), (.076, .112, .110)), .05)                      # mouth of the hood
    return o, c
def coat_sdf(P):
    d, y, th, _ = _coat_body(P); d = smax(d, y - 1.50, .03)
    trap = smin(cone(P, (0, 1.50, .02), (-.165, 1.425, .012), .072, .062), cone(P, (0, 1.50, .02), (.165, 1.425, .012), .072, .062), .04)
    d = smin(d, trap - .004, .06)
    d = smin(d, np.minimum(_sleeve(P, 'L'), _sleeve(P, 'R')), .035)
    # --- shoulder cape: a second heavy layer with its own hem and drape
    x, z = P[..., 0], P[..., 2]
    hA = np.minimum(cone(P, J['uparm_L'], J['forearm_L'], .079, .078), cone(P, J['uparm_R'], J['forearm_R'], .079, .078))
    ty, ta, tb, tk, tth = _torso_param(P); shell = smin((tk - 1) * np.minimum(ta, tb) - .012, trap - .014, .07); shell = smin(shell, hA, .10)
    flare = np.clip((1.36 - y) / .18, 0, 1); cf = (.003 + .013 * flare) * _cusp(th * 9 + 1.4 * np.sin(th * 2 + .7) + 3 * noise(P, 4, 70), .8) + .004 * flare
    shell = (shell - cf - .003 * fbm(P, 13, 3, 71)) * .9
    hl = _hemline(th) + .010 * noise(P, 8, 75); cape = smax(shell, hl - y, .010); cape = smax(cape, y - 1.505, .02)
    d = smin(d, cape, .006)
    # --- hood and cowl
    o, c = _hood_parts(P)
    cowl = np.sqrt((np.sqrt((x / 1.06) ** 2 + ((z + .008) / 1.02) ** 2) - .098) ** 2 + ((y - 1.492 + .16 * z + .008 * np.sin(th * 3)) / 1.15) ** 2) - (.030 + .006 * _cusp(th * 5 + y * 60, .8))
    d = smin(d, cowl * .9, .022); d = smin(d, o, .030)
    d = carve(d, np.maximum(c, -(y - 1.485)), .010)
    # --- skirt: hollow below the hips, hem, back vent, front overlap
    sk = (tk - 1) * np.minimum(ta, tb) * .92 - _skirt_folds(P, th, y); inner = sk + .015
    d = carve(d, np.maximum(inner, y - .90), .008)
    hem = HEM_Y + .010 * np.sin(th * 2 + .5) + .008 * noise(P, 9, 80) + .010 * np.cos(th * .5) ** 2
    d = smax(d, hem - y, .007)
    back = np.abs(np.arctan2(np.sin(th - np.pi + .06), np.cos(th - np.pi + .06))) * .2                      # metres from the back seam
    vent = np.maximum(back - (.004 + .055 * np.clip((.76 - y) / .24, 0, 1) ** 1.3), y - .76); d = carve(d, np.maximum(vent, -z), .006)
    # --- relief: belt, front placket, pocket flaps, seams
    front = np.where(z < 0, 1.0, 0.0); arc = th * .17
    belt = np.abs(y - 1.043 - .006 * np.sin(th + .6)) - .021
    bd = np.maximum((tk - 1) * np.minimum(ta, tb) - .0085 - .0015 * np.sin(th * 5), belt); d = smin(d, smax(bd, -(tk - .80), .01), .003)
    lap = sstep(.0035, -.0035, arc - .030 - .010 * np.sin(y * 6)) * sstep(-.09, -.02, arc) * front * sstep(1.40, 1.30, y); d = d - .0045 * lap
    for sx in (-1, 1):
        u = arc - sx * .115; v = y - .872 + .12 * sx * u; fl = np.maximum(np.abs(u) - .062, np.abs(v) - .026 - .004 * np.sin(u * 40)); d = d - .0055 * sstep(.003, -.003, fl) * front
    seam = np.exp(-((np.abs(arc) - .265 - .02 * np.sin(y * 9)) / .003) ** 2) * sstep(1.0, .97, y); d = d + .0020 * seam
    return d

# ----------------------------------------------------------------------------------- weights
def _norm4(W):
    """dense (N,NB) -> top-4 (bones, weights)"""
    o = np.argpartition(-W, 4, axis=1)[:, :4]; w = np.take_along_axis(W, o, 1); srt = np.argsort(-w, 1)
    o = np.take_along_axis(o, srt, 1); w = np.take_along_axis(w, srt, 1); w = w / (w.sum(1, keepdims=True) + 1e-9)
    return o.astype('i4'), w.astype('f4')
def _bands(x, centres):
    """partition of unity along x: smooth hat functions between consecutive centres (decreasing or increasing)"""
    c = np.asarray(centres, 'f8'); s = np.sign(c[-1] - c[0]); x = x * s; c = c * s; n = len(c); W = np.zeros((len(x), n))
    i = np.clip(np.searchsorted(c, x) - 1, 0, n - 2); t = np.clip((x - c[i]) / (c[i + 1] - c[i]), 0, 1); t = t * t * (3 - 2 * t)
    W[np.arange(len(x)), i] = 1 - t; W[np.arange(len(x)), i + 1] += t; return W
def coat_weights(P):
    P = P.astype('f8'); n = len(P); W = np.zeros((n, NB)); y = P[:, 1]
    cols = ['pelvis', 'spine1', 'spine2', 'spine3', 'neck', 'head']; B = _bands(y, [.99, 1.09, 1.22, 1.37, 1.50, 1.575])          # trunk column
    for c, b in zip(cols, B.T): W[:, BI[c]] = b
    g = 1 - sstep(.80, 1.0, y); th = np.arctan2(P[:, 0], -P[:, 2]) % (2 * np.pi); u = th / (2 * np.pi) * N_SKIRT; i = np.floor(u).astype(int); f = u - i; f = f * f * (3 - 2 * f)
    for c in cols: W[:, BI[c]] *= 1 - g
    ar = np.arange(n); W[ar, BI['skirt0'] + i % N_SKIRT] += g * (1 - f); W[ar, BI['skirt0'] + (i + 1) % N_SKIRT] += g * f
    ty, a, b, k, _ = _torso_param(P); dt = (k - 1) * np.minimum(a, b)
    for s in 'LR':                                                                                                       # arms
        A, E, H = J['uparm_' + s], J['forearm_' + s], J['hand_' + s]; h1, d1 = seg_param(P, A, E); h2, d2 = seg_param(P, E, H)
        da = np.minimum(d1 - .070, d2 - .055); sx = -1 if s == 'L' else 1; x = P[:, 0] * sx
        al = sstep(-.055, .060, dt - da) * sstep(.085, .185, x); near = d1 < d2; al = np.maximum(al, sstep(.24, .30, x)) * (y < 1.52) * (x > 0)
        al = al * np.where(y < 1.0, sstep(.03, .0, da), 1)
        l = np.where(near, np.clip(h1, -.4, 1) * UP_ARM, UP_ARM + np.clip(h2, 0, 1.3) * FOREARM)
        c = _bands(l, [-.035, .070, UP_ARM - .062, UP_ARM + .062, UP_ARM + FOREARM - .02, UP_ARM + FOREARM + .06])
        w = np.zeros((n, NB)); w[:, BI['clav_' + s]] = c[:, 0]; w[:, BI['uparm_' + s]] = c[:, 1] + c[:, 2]; w[:, BI['forearm_' + s]] = c[:, 3] + c[:, 4] + c[:, 5]
        cl = sstep(.03, .15, x) * sstep(1.26, 1.40, y) * (1 - al) * sstep(1.53, 1.47, y) * .7                     # clavicle carries the cape top
        W = W * (1 - al - cl)[:, None] + w * al[:, None]; W[:, BI['clav_' + s]] += cl
    return _norm4(np.maximum(W, 0))

# =================================================================================== protagonist: head, hands, legs
def human_head_sdf(P):
    Q = P - V(0, 1.630, 0); X = Q.copy(); X[..., 0] = np.abs(X[..., 0])                       # y = 0 at the eye line, chin -.108, crown +.112
    d = ell(X, (0, .030, .018), (.074, .084, .094)); d = smin(d, ell(X, (0, -.030, -.030), (.056, .074, .062)), .045)
    d = smin(d, cone(X, (.050, -.055, .010), (.014, -.097, -.066), .016, .014), .030); d = smin(d, ell(X, (0, -.094, -.072), (.019, .015, .014)), .018)
    d = smin(d, cone(X, (.012, .018, -.082), (.046, .014, -.064), .009, .009), .022); d = smin(d, ell(X, (.043, -.030, -.060), (.020, .014, .018)), .022)
    d = carve(d, ell(X, (.031, -.001, -.094), (.018, .012, .020)), .014); d = smin(d, ell(X, (.031, -.003, -.068), (.013, .0115, .012)), .004)
    d = smin(d, cone(X, (0, .006, -.086), (0, -.038, -.108), .0065, .0085), .012); d = smin(d, ell(X, (.0095, -.040, -.097), (.0075, .0062, .0095)), .006)
    d = carve(d, ell(X, (.0062, -.0475, -.099), (.0035, .003, .006)), .003)
    d = smin(d, ell(X, (0, -.0650, -.0905), (.022, .0050, .0085)), .007); d = smin(d, ell(X, (0, -.0755, -.0885), (.018, .0058, .0085)), .007)
    d = carve(d, cone(X, (0, -.0702, -.1010), (.0240, -.0712, -.0850), .0011, .0008), .003)
    d = carve(d, ell(X, (0, -.056, -.1000), (.0035, .008, .003)), .005); d = carve(d, ell(X, (.050, -.062, -.050), (.014, .024, .014)), .030)
    d = smin(d, cone(P, (0, 1.42, .02), (0, 1.56, .018), .058, .052), .03)
    return d - .0008 * fbm(P, 60, 2, 90)
def hand_sdf(P, s):
    q = (P - J['hand_' + s].astype('f4')) @ HAND[s].astype('f4'); d = None
    for nm in FING:
        p, r = finger_pts(nm); mc = cone(q, (p[0][0] * .55, .004, 0), p[0], .0135, .0112)
        f = chain(q, p, [r * 1.10, r, r * .90, r * .72]); f = smin(f, ell(q, p[1], (r * 1.08,) * 3), .004); f = smin(f, ell(q, p[2], (r * .99,) * 3), .004)
        g = smin(mc, f, .008); d = g if d is None else smin(d, g, .0035)
    pal = ell(q, (0, .048, .004), (.036, .050, .0135)); d = smin(d, pal, .012)
    th = chain(q, THUMB, [.0135, .0108, .0092, .0070]); th = smin(th, ell(q, (.024, .036, .012), (.013, .026, .012)), .012); d = smin(d, th, .010)
    d = smin(d, cone(q, (0, -.075, 0), (0, .012, 0), .026, .0225), .022)
    tend = np.zeros(q.shape[:-1], 'f4')
    for nm in FING: b = FING[nm][0]; tend = tend + np.exp(-((q[..., 0] - b[0] * (.55 + q[..., 1] * 5)) / .0022) ** 2) * sstep(.02, .05, q[..., 1]) * sstep(.09, .07, q[..., 1])
    return d - .0010 * tend * (q[..., 2] < 0) - .0004 * fbm(q, 130, 2, 95)
def hand_weights(P, s):
    q = (P - J['hand_' + s]) @ HAND[s]; n = len(P); W = np.zeros((n, NB)); dist = []; par = []
    for nm in FING:
        p, r = finger_pts(nm); h1, d1 = seg_param(q, p[0], p[1]); h2, d2 = seg_param(q, p[1], p[3]); dist.append(np.minimum(d1, d2)); par.append((h1, h2))
    ht, dt = seg_param(q, THUMB[1], THUMB[3]); _, dt2 = seg_param(q, THUMB[0], THUMB[1])
    D = np.stack(dist, 1); w = 1 / (D + .002) ** 6; w /= w.sum(1, keepdims=True); h = np.zeros(n)
    for k, nm in enumerate(FING):
        h1, h2 = par[k]; g = 'index' if nm == 'index' else 'fing'
        on = sstep(-.35, .30, h1); two = np.clip(sstep(.75, 1.0, h1) * .5 + .5 * sstep(-.02, .25, h2) * (h1 > .7), 0, 1)
        W[:, BI[f'{g}1_{s}']] += w[:, k] * on * (1 - two); W[:, BI[f'{g}2_{s}']] += w[:, k] * on * two; h += w[:, k] * (1 - on)
    W[:, BI['hand_' + s]] += h; tm = sstep(.0, .012, np.minimum(D.min(1), .05) - np.minimum(dt, dt2)) * sstep(-.35, .25, ht) * (dt < .03)
    W *= (1 - tm)[:, None]; W[:, BI['thumb_' + s]] += tm
    fa = sstep(.0, -.05, q[:, 1]); W *= (1 - fa)[:, None]; W[:, BI['forearm_' + s]] += fa
    return _norm4(W)
def leg_sdf(P, s):
    H, K, A = J['thigh_' + s], J['shin_' + s], J['foot_' + s]; y = P[..., 1]
    h1, d1 = seg_param(P, H, K); h2, d2 = seg_param(P, K, A)
    t = smin(d1 - (.082 - .020 * np.clip(h1, 0, 1)), d2 - (.064 - .006 * np.clip(h2, 0, 1)), .04)
    f = .0080 * _crush(y, np.arctan2(P[..., 0] - K[0], -P[..., 2]), P, .050, 100 + 9 * (s == 'R')) * (np.exp(-((y - .50) / .06) ** 2) + .9 * np.exp(-((y - .405) / .045) ** 2)) + .004 * fbm(P * V(1.4, .7, 1.4), 14, 3, 101)
    return smax((t - f) * .9, .36 - y, .004)
def boot_sdf(P, s):
    K, A = J['shin_' + s], J['foot_' + s]; q = P - A.astype('f4'); y = P[..., 1]; h2, d2 = seg_param(P, K, A)
    sh = d2 - (.066 - .013 * np.clip(h2, 0, 1) ** 1.3 + .003 * np.sin(np.clip(h2, 0, 1) * 3.1)); sh = smax(sh, y - .385, .008)
    ft = chain(q, [(0, -.035, .030), (0, -.040, -.06), (0, -.058, -.135), (0, -.064, -.175)], [.046, .042, .036, .030], .03); ft = smin(ft, ell(q, (0, -.040, .038), (.038, .045, .036)), .02)
    d = smin(sh, ft, .045); cr = .0034 * _crush(y, np.arctan2(q[..., 0], -q[..., 2]), P, .036, 110) * np.exp(-((y - .15) / .05) ** 2) + .0016 * fbm(P, 24, 3, 111)
    d = d - cr; d = np.maximum(d * .95, .014 - y)
    ax = np.abs(q[..., 0]) - np.interp(q[..., 2], [-.21, -.17, -.13, -.05, .03, .08], [.012, .036, .049, .040, .038, .020]).astype('f4')
    sole = np.maximum(np.maximum(ax, np.maximum(-.208 - q[..., 2], q[..., 2] - .078)), np.abs(y - .011) - .011 - .012 * (q[..., 2] > .02)); d = smin(d, sole, .003)
    band = np.exp(-((y - .365) / .008) ** 2) * .003; return d - band
def leg_weights(P, s):
    y = P[:, 1]; n = len(P); W = np.zeros((n, NB)); B = _bands(y, [J['shin_' + s][1] + .055, J['shin_' + s][1] - .055]); an = sstep(.17, .075, y)
    W[:, BI['thigh_' + s]] = B[:, 0]; W[:, BI['shin_' + s]] = B[:, 1] * (1 - an); W[:, BI['foot_' + s]] = an; return _norm4(W)

def _build_protagonist(lod=0):
    parts = []; t0 = time.time(); q = (1.0, 2.05)[lod]
    def add(m, bw): m.bones, m.weights = bw; parts.append(m); print('  part', m.tris, f'{time.time()-t0:.1f}s', flush=True)
    c = sdf_mesh(coat_sdf, (-.48, .47, -.42), (.48, 1.86, .34), .0064 * q, MAT['COAT'], clean=600); add(c, coat_weights(c.pos.astype('f8')))
    h = sdf_mesh(human_head_sdf, (-.085, 1.47, -.125), (.085, 1.735, .05), .0030 * q, MAT['SKIN_HUMAN'], clean=200)
    n = len(h.pos); W = np.zeros((n, NB)); b = _bands(h.pos[:, 1].astype('f8'), [1.46, 1.53]); W[:, BI['neck']] = b[:, 0]; W[:, BI['head']] = b[:, 1]; add(h, _norm4(W))
    for s in 'LR':
        c0 = J['hand_' + s] + HAND[s] @ np.array([0, .05, .02]); m = sdf_mesh(lambda P: hand_sdf(P, s), c0 - .15, c0 + .15, .0025 * q, MAT['SKIN_HUMAN'], clean=100); add(m, hand_weights(m.pos.astype('f8'), s))
        x = J['foot_' + s][0]; m = sdf_mesh(lambda P: leg_sdf(P, s), (x - .13, .35, -.13), (x + .13, .80, .14), .0075 * q, MAT['TROUSERS'], clean=100); add(m, leg_weights(m.pos.astype('f8'), s))
        m = sdf_mesh(lambda P: boot_sdf(P, s), (x - .10, -.012, -.24), (x + .10, .41, .14), .0062 * q, MAT['BOOT'], clean=100); add(m, leg_weights(m.pos.astype('f8'), s))
    m = merge(parts); bake_self_ao(m, 64, .35)
    # deep inside the hood no light may survive, the chin and mouth keep a little
    p = m.pos; inh = (m.mat == MAT['SKIN_HUMAN']) & (p[:, 1] > 1.46)
    deep = .30 + .70 * sstep(-.045, -.105, p[:, 2]); up = .12 + .88 * sstep(1.645, 1.585, p[:, 1]); m.ao = np.where(inh, m.ao * deep * up, m.ao).astype('f4')
    _, cv = _hood_parts(p); inside = (m.mat == MAT['COAT']) & (cv < .012) & (p[:, 1] > 1.47); m.ao = np.where(inside, m.ao * (.10 + .90 * sstep(-.085, -.150, p[:, 2])), m.ao).astype('f4')
    under = (m.mat != MAT['COAT']) & (p[:, 1] > .56) & (p[:, 1] < .95); m.ao[under] *= .25
    m.ao = np.clip(m.ao, .02, 1).astype('f4'); return m
def build_protagonist(lod=0): return _cached(f'protagonist{"_lod1" if lod else ""}', lambda: _build_protagonist(lod))

def skin(m, M):
    """CPU linear-blend skinning, for previews and checks"""
    A = np.einsum('nk,nkij->nij', m.weights, M[m.bones]); p = np.einsum('nij,nj->ni', A[:, :3, :3], m.pos) + A[:, :3, 3]
    n = np.einsum('nij,nj->ni', A[:, :3, :3], m.nrm); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    return Mesh(p, m.idx, n, m.uv, m.mat, m.ao)

# =================================================================================== LANTERN
FLAME_Y = -0.182; LANTERN_H = 0.305
def _outward(m, ref):
    """flip the winding if triangles face the reference points (one per vertex)"""
    c = m.pos[m.idx]; fn = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    if np.sum(np.einsum('ij,ij->i', fn, (c - ref[m.idx]).mean(1))) < 0: m = Mesh(m.pos, m.idx[:, ::-1], None, m.uv, m.mat)
    return m
def lathe(prof, n=40, mat=0, crease=35):
    """(r, y) profile -> closed surface of revolution"""
    p = np.asarray(prof, 'f8'); a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    G = np.stack([p[:, 0][:, None] * np.cos(a), np.repeat(p[:, 1][:, None], n, 1), p[:, 0][:, None] * np.sin(a)], -1)
    m = grid_mesh(G, mat, None, False, True); c = m.pos[m.idx]; ok = np.linalg.norm(np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), axis=1) > 1e-10
    vol = np.einsum('ij,ij->', c[:, 0], np.cross(c[:, 1], c[:, 2])); idx = m.idx[ok]; m = Mesh(m.pos, idx if vol > 0 else idx[:, ::-1], None, m.uv, m.mat)
    return crease_normals(m, crease) if crease else m
def tube(pts, r, n=8, mat=0, closed=False):
    P = np.asarray(pts, 'f8'); N = len(P); r = np.broadcast_to(np.asarray(r, 'f8'), (N,))
    t = np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    u = np.cross(t[0], (0.3, 1, .2)); u /= np.linalg.norm(u); a = np.linspace(0, 2 * np.pi, n, endpoint=False); G = np.zeros((N, n, 3))
    for i in range(N):
        u = u - t[i] * (u @ t[i]); u /= np.linalg.norm(u); v = np.cross(t[i], u); G[i] = P[i] + r[i] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    return _outward(grid_mesh(G, mat, None, closed, True), np.repeat(P[:, None], n, 1).reshape(-1, 3))
GLOBE = [(.0285, -.127), (.0320, -.131), (.0370, -.140), (.0415, -.152), (.0438, -.165), (.0442, -.178), (.0425, -.191), (.0385, -.203), (.0335, -.212), (.0300, -.217)]
def _build_lantern_body():
    M = MAT['LANTERN_METAL']; B = MAT['BRASS']; ms = []
    ms.append(lathe([(0, -.2195), (.030, -.2195), (.0365, -.2205), (.0385, -.2235), (.0370, -.2265), (.0355, -.2290), (.0385, -.2330), (.0470, -.2370), (.0525, -.2420), (.0545, -.2480),
        (.0545, -.2820), (.0565, -.2850), (.0575, -.2880), (.0565, -.2910), (.0545, -.2930), (.0545, -.2990), (.0600, -.3020), (.0600, -.3050), (.050, -.3050), (.048, -.301), (0, -.301)], 48, M, 30))
    ms.append(lathe([(0, -.1995), (.0040, -.1995), (.0042, -.2060), (.0110, -.2075), (.0150, -.2095), (.0165, -.2130), (.0165, -.2170), (.0200, -.2195), (0, -.2195)], 24, B, 30))      # burner
    ms.append(lathe([(0, -.1935), (.0032, -.1935), (.0034, -.2000), (0, -.2000)], 10, MAT['DARK'], 30))                                                                   # wick
    ms.append(lathe([(0, -.0640), (.0100, -.0645), (.0125, -.0665), (.0125, -.0690), (.0105, -.0705), (.0105, -.0745), (.0220, -.0790), (.0300, -.0850), (.0318, -.0880), (.0300, -.0900),
        (.0255, -.0905), (.0255, -.1015), (.0330, -.1035), (.0430, -.1090), (.0475, -.1150), (.0480, -.1180), (.0460, -.1195), (.0340, -.1210), (.0330, -.1275), (.0300, -.1290), (.0290, -.1230), (0, -.1230)], 48, M, 30))
    for i in range(12):                                                                                                  # vent slots of the chimney
        ms.append(bevel_box(.0060, .0075, .0022, .0008, MAT['DARK']).transformed(R('y', i * 30) @ T(0, -.0960, .0252)))
    g = np.array(GLOBE); ys = np.linspace(-.118, -.226, 15); rs = np.interp(-ys, -g[:, 1], g[:, 0]) + .0062
    rs[0], rs[-1] = .0440, .0380
    for i in range(4):
        a = np.pi / 4 + i * np.pi / 2; wob = .0008 * np.sin(np.arange(15) * 1.3 + i)
        ms.append(tube(np.stack([(rs + wob) * np.cos(a), ys, (rs + wob) * np.sin(a)], 1), .0017, 7, M))
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for y, r in ((-.160, .0502), (-.197, .0475)): ms.append(tube(np.stack([r * np.cos(a), np.full(48, y) + .0006 * np.sin(a * 3), r * np.sin(a)], 1), .0014, 6, M, True))
    for sx in (-1, 1):                                                                                                    # side tubes, ears, rivets
        ms.append(tube([(sx * .0540, -.2620, 0), (sx * .0660, -.2580, 0), (sx * .0705, -.2450, 0), (sx * .0710, -.2200, 0), (sx * .0710, -.1600, 0), (sx * .0700, -.1250, 0), (sx * .0640, -.1080, 0), (sx * .0520, -.1000, 0), (sx * .0290, -.0975, 0)], .0044, 10, M))
        ms.append(lathe([(0, -.004), (.0045, -.004), (.0052, 0), (.0045, .004), (0, .004)], 10, B, 30).transformed(T(sx * .0725, -.1300, 0) @ R('z', 90)))
    th = np.linspace(0, np.pi, 41); bx, by = .0735 * np.cos(th), -.1300 + .1300 * np.sin(th) ** .85                              # bail
    ms.append(tube(np.stack([bx, by, 0 * bx], 1), .0019, 8, M))
    gx = np.linspace(-.040, .040, 21); ms.append(tube(np.stack([gx, -.0030 * (gx / .04) ** 2, 0 * gx], 1), (.0066 + .0010 * np.cos(gx / .04 * 9)) * np.clip((1.0 - np.abs(gx / .0401) ** 12), 0, 1) ** .5, 12, MAT['WOOD']))
    ms.append(tube([(.030, -.2380, .030), (.0345, -.2330, .0345), (.0355, -.2310, .0355)], [.0085, .0085, .0], 12, B))      # filler cap
    m = merge(ms); return bake_self_ao(m, 48, .06)
def _build_lantern_glass():
    from scipy.interpolate import CubicSpline
    g = np.array(GLOBE); y = np.linspace(g[0, 1], g[-1, 1], 28); r = CubicSpline(-g[:, 1], g[:, 0])(-y)
    m = lathe(np.stack([r, y], 1), 48, MAT['LANTERN_GLASS'], 0); return _outward(m, m.pos * V(0, 1, 0))
def build_lantern():
    return dict(body=_cached('lantern_body', _build_lantern_body), glass=_cached('lantern_glass', _build_lantern_glass),
                flame_pos=np.array([0, FLAME_Y, 0]), handle_pivot=np.zeros(3))

# =================================================================================== THE TALL FIGURE
# neutral sculpt: dead straight, 2.84 m. Poses bend the neutral mesh along a dense spine chain (same being, same skin).
E_EYE = 2.660                                                          # height of the eye line
E_J = dict(hip=(.066, 1.430, .0), knee=(.077, .760, -.014), ankle=(.079, .100, .022), sho=(.148, 2.186, .014), elb=(.180, 1.560, .022), wri=(.171, .868, -.040))
_EY = np.array([1.34, 1.42, 1.48, 1.55, 1.62, 1.70, 1.78, 1.87, 1.96, 2.05, 2.12, 2.18, 2.23, 2.28, 2.34])
_EA = np.array([.070, .098, .108, .106, .086, .073, .080, .098, .113, .117, .109, .088, .056, .036, .033])
_EB = np.array([.052, .066, .072, .068, .056, .048, .055, .070, .083, .087, .083, .070, .052, .038, .033])
_EC = np.array([.004, .006, .008, .006, .002, .000, .000, .002, .006, .011, .016, .019, .017, .012, .008])
_EP = {}
def _prof(y, name):
    if name not in _EP:
        from scipy.interpolate import CubicSpline
        _EP[name] = CubicSpline(_EY, dict(a=_EA, b=_EB, c=_EC)[name], bc_type='natural')
    return _EP[name](np.clip(y, _EY[0], _EY[-1])).astype('f4')

E_FING = dict(index=((.024, .128, .000), (.108, .070, .047), .0078, (9, 16, 13)), middle=((.008, .134, -.002), (.120, .078, .050), .0080, (7, 13, 12)),
              ring=((-.009, .130, .000), (.112, .073, .048), .0076, (10, 18, 15)), little=((-.024, .118, .003), (.088, .055, .041), .0068, (13, 20, 14)))
E_THUMB = ((.016, .022, .006), (.036, .070, .016), (.046, .140, .026), (.046, .200, .034))
def _e_hand(q, s):
    """q: hand space (x thumb side, y towards the fingertips, z palm)"""
    d = None; r_ = np.random.RandomState(SEED + (3 if s > 0 else 8))
    for nm, (b, L, r, cu) in E_FING.items():
        p = [np.array(b, 'f8')]; a = 0; sp = b[0] * (1.3 if nm in ('index', 'little') else .5) + r_.uniform(-.004, .004)
        for l, c in zip(L, cu): a += np.radians(c + r_.uniform(-4, 5)); p.append(p[-1] + l * np.array([sp, np.cos(a), np.sin(a)]))
        mc = cone(q, (b[0] * .5, .008, 0), b, .0095, .0092)
        f = chain(q, p, [r * 1.05, r * .86, r * .74, r * .46]); f = smin(f, ell(q, p[0], (r * 1.18,) * 3), .006); f = smin(f, ell(q, p[1], (r * 1.22, r * 1.35, r * 1.18)), .006); f = smin(f, ell(q, p[2], (r * 1.06, r * 1.2, r * 1.02)), .005)
        g = smin(mc, f, .006); d = g if d is None else smin(d, g, .004)
    d = smin(d, ell(q, (0, .066, .003), (.027, .064, .0085)), .012); d = smin(d, smin(chain(q, E_THUMB, [.0105, .0092, .0074, .0040]), ell(q, E_THUMB[2], (.0090,) * 3), .005), .010)
    return d

def _e_warp(h):
    """subtle asymmetry of the whole head"""
    x, y, z = h[..., 0], h[..., 1], h[..., 2]; n1 = noise(h, 9, 200); n2 = noise(h, 10, 201)
    return np.stack([x + .0026 * np.sin((y + .05) * 14) + .0013 * n1, y - .022 * x + .0010 * n2, z + .025 * x * (z < 0)], -1).astype('f4')
MW = .0350                                                             # half width of the mouth line
def _e_mouth(x): return -.1180 + 1.9 * x * x + .0006 * np.sin(x * 80 + .6)
def entity_head_sdf(h):
    """a long, nearly human face: skin drawn over bone, everything soft except the line of the mouth"""
    q = _e_warp(h); X = q.copy(); X[..., 0] = np.abs(X[..., 0]); x, y, z = q[..., 0], q[..., 1], q[..., 2]; ax = X[..., 0]; front = sstep(-.020, -.045, z)
    d = ell(X, (0, .046, .020), (.0690, .0930, .0970)); d = smin(d, ell(X, (0, .032, -.026), (.0585, .0620, .0590)), .060)                         # cranium, frontal bone
    d = smin(d, ell(X, (0, -.052, -.026), (.0475, .0980, .0560)), .055)                                                    # long mid face
    d = smin(d, chain(X, [(.0560, -.0300, .0140), (.0500, -.0980, .0020), (.0310, -.1430, -.0380), (.0060, -.1555, -.0640)], [.0100, .0120, .0125, .0130], .020), .040)      # mandible
    d = smin(d, ell(X, (0, -.1130, -.0480), (.0330, .0440, .0370)), .040); d = smin(d, ell(X, (0, -.1520, -.0700), (.0150, .0120, .0130)), .030)                       # mouth barrel, chin
    d = smin(d, chain(X, [(.0260, -.0400, -.0660), (.0460, -.0330, -.0530), (.0590, -.0240, -.0220), (.0640, -.0170, .0100)], [.0080, .0100, .0075, .0055], .015), .030)      # cheek bone running into the arch
    d = smin(d, chain(X, [(.0070, .0120, -.0830), (.0270, .0190, -.0770), (.0480, .0080, -.0590)], [.0070, .0060, .0060], .015), .032)        # brow
    d = carve(d, ell(X, (.0800, .0200, -.0440), (.0190, .0380, .0360)), .045); d = carve(d, ell(X, (.0600, -.0850, -.0440), (.0200, .0400, .0320)), .050)              # temple, sunken cheek
    d = carve(d, ell(X, (.0290, -.0070, -.0940), (.0215, .0195, .0400)), .022)                                             # orbit: a wide soft pit
    d = smin(d, ell(X, (.0290, -.0110, -.0470), (.0165, .0135, .0140)), .012)                                              # something under the skin
    d = d + .0010 * np.exp(-((y + .0145 - 8 * (ax - .029) ** 2) / .0010) ** 2) * sstep(.0135, .0080, np.abs(ax - .029)) * front              # sealed lids
    d = smin(d, cone(X, (0, .0020, -.0810), (0, -.0700, -.0950), .0046, .0066), .020); d = smin(d, ell(X, (.0066, -.0715, -.0870), (.0052, .0064, .0085)), .012)            # narrow, flattened nose
    M = rotm('z', -16) @ rotm('x', 38); d = carve(d, ell(X, (.0042, -.0775, -.0960), (.0012, .0048, .0100), M), .0022)     # slits
    d = d + .0010 * np.exp(-(x / .0032) ** 2) * sstep(-.114, -.106, y) * sstep(-.080, -.088, y) * front                    # philtrum, too long
    ym = _e_mouth(x); w = sstep(MW, MW - .010, np.abs(x)) * front
    d = d - .0009 * w * np.exp(-((y - ym - .0050) / .0045) ** 2) - .0014 * w * np.exp(-((y - ym + .0060) / .0052) ** 2)    # hardly any lips
    d = d + (.0018 * np.exp(-((y - ym) / .0008) ** 2) + .0008 * np.exp(-((y - ym) / .0030) ** 2)) * w                      # the line
    d = d + .0007 * np.exp(-((ax - .0370 - .25 * (y + .112)) / .0030) ** 2) * sstep(-.136, -.120, y) * sstep(-.098, -.110, y) * front         # corners
    d = d + .0010 * np.exp(-((ax - .0145 - .42 * (-.070 - y)) / .0042) ** 2) * sstep(-.116, -.098, y) * sstep(-.064, -.076, y) * front       # nasolabial
    e = ell(X, (.0672, -.0180, .0240), (.0042, .0260, .0140), rotm('z', 7) @ rotm('y', -16)); e = carve(e, ell(X, (.0730, -.0160, .0200), (.0060, .0140, .0080)), .006); d = smin(d, e, .010)      # ears, shrunken flat
    v = np.exp(-(noise(h, 22, 210) / .05) ** 2) * sstep(.0, .035, y); d = d - .00030 * v * sstep(.02, .05, ax)             # temple veins
    return d - .00030 * fbm(h * V(1, .7, 1), 55, 3, 212) - .00010 * noise(h, 420, 215)
def _e_socket(h):
    X = _e_warp(h); X[..., 0] = np.abs(X[..., 0]); return ell(X, (.0300, -.0080, -.0880), (.0195, .0175, .0400))

def entity_shade(o, P0):
    """darkness the light never gets out of: orbits, slits, the line. P0 = neutral positions. returns the mask of DARK vertices"""
    h = P0 - V(0, E_EYE, 0); hd = h[:, 1] > -.20; so = np.where(hd, _e_socket(h), 1.0); q = _e_warp(h); deep = sstep(.006, -.012, so) * sstep(-.086, -.064, q[:, 2]); a = o.ao * (1 - .88 * deep)
    ml = hd * np.exp(-((q[:, 1] - _e_mouth(q[:, 0])) / .0012) ** 2) * (np.abs(q[:, 0]) < MW - .002) * (q[:, 2] < -.03); a = a * (1 - .55 * ml); o.ao = np.clip(a, .02, 1).astype('f4'); return deep > .97
def _entity_parts(P):
    x, y, z = P[..., 0], P[..., 1], P[..., 2]; ax = np.abs(x); X = P.copy(); X[..., 0] = ax; sgn = np.where(x > 0, 1.0, -1.0).astype('f4')
    # ---- trunk
    a, b, c = _prof(y, 'a'), _prof(y, 'b'), _prof(y, 'c'); zz = z - c; k = np.sqrt((ax / a) ** 2 + (zz / b) ** 2); d = (k - 1) * np.minimum(a, b); d = smax(d, y - 2.33, .02); d = smax(d, 1.40 - y, .05)
    th = np.arctan2(ax, -zz); d = d * .9
    ribs = np.cos((y + .115 * sstep(.15, 1.9, th) - .055 * sstep(1.9, 3.0, th)) * 2 * np.pi / .0445); rm = sstep(1.80, 1.89, y + .10 * sstep(.2, 1.2, th)) * sstep(2.17, 2.08, y) * sstep(.16, .42, th) * sstep(2.95, 2.55, th)
    d = d - .0036 * ribs * rm
    arch = y - (1.905 - .30 * ax - 3.2 * ax * ax); d = d + .013 * sstep(.012, -.020, arch) * sstep(1.66, 1.78, y) * sstep(1.45, .9, th)                                   # belly falls in under the costal arch
    d = d - .0050 * np.exp(-(arch / .010) ** 2) * sstep(.018, .040, ax) * sstep(1.5, 1.0, th)
    d = d + .0040 * np.exp(-(ax / .008) ** 2) * sstep(1.93, 1.98, y) * sstep(2.21, 2.15, y) * (zz < 0) + .0022 * np.exp(-(ax / .005) ** 2) * sstep(1.90, 1.80, y) * sstep(1.55, 1.62, y) * (zz < 0)   # sternum, linea alba
    d = smin(d, ell(X, (.052, 2.085, -.066), (.046, .050, .016)), .030)                                                        # thin pectorals
    d = smin(d, cone(X, (.016, 2.236, -.046), (.082, 2.232, -.044), .0070, .0068), .016); d = smin(d, cone(X, (.082, 2.232, -.044), (.146, 2.214, .004), .0068, .0076), .016)     # collar bones
    d = carve(d, ell(X, (.062, 2.262, -.036), (.034, .016, .020)), .018); d = carve(d, ell(X, (0, 2.238, -.066), (.0105, .0150, .0160)), .012)                            # supraclavicular hollows, notch
    sp = cone(X, (.050, 2.150, .088), (.142, 2.196, .044), .0065, .0075); sb = ell(X, (.078, 2.070, .086), (.036, .066, .0120), rotm('z', 12) @ rotm('y', -24)); d = smin(d, sb, .020); d = smin(d, sp, .016)   # shoulder blades
    vert = np.exp(-(ax / .010) ** 2) * (zz > 0) * sstep(1.50, 1.58, y) * sstep(2.36, 2.24, y); d = d + .0055 * np.exp(-((ax - .017) / .009) ** 2) * (zz > 0) * sstep(1.52, 1.6, y) * sstep(2.2, 2.1, y) - vert * (.0050 + .0042 * np.cos(y * 2 * np.pi / .043))      # spine
    d = smin(d, cone(X, (.074, 1.552, -.052), (.108, 1.578, .014), .0085, .0100), .022); d = smin(d, ell(X, (.050, 1.432, .046), (.050, .066, .046)), .035)                         # iliac crest, flat seat
    d = carve(d, ell(X, (.105, 1.60, -.055), (.028, .045, .020)), .03)
    d = smin(d, cone(X, (0, 2.400, .012), E_J['sho'], .0240, .0270), .050)                                                      # sloping trapezius
    trunk = d
    # ---- arms: slightly different left and right
    B = X.copy(); B[..., 1] = y + .012 * (sgn < 0) * sstep(2.1, 1.0, y); B[..., 2] = z + (.010 * sgn + .004) * sstep(2.1, 1.2, y)
    S_, E, W = (np.array(E_J[k], 'f4') for k in ('sho', 'elb', 'wri')); h1, d1 = seg_param(B, S_, E); h2, d2 = seg_param(B, E, W); u1, u2 = np.clip(h1, 0, 1), np.clip(h2, 0, 1)
    ra = .0290 - .0075 * u1 + .0040 * np.sin(np.pi * np.clip((u1 - .15) / .7, 0, 1)) ** 2; rb = .0215 + .0078 * np.exp(-((u2 - .20) / .17) ** 2) - .0075 * u2
    arm = smin(d1 - ra, d2 - rb, .010); arm = smin(arm, ell(B, S_ + V(.002, .006, .004), (.0310, .0400, .0340)), .030)          # deltoid stub
    arm = smin(arm, ell(B, E + V(0, .004, .0190), (.0125, .0200, .0110)), .012); arm = smin(arm, ell(B, E + V(-.0190, .006, .002), (.0085, .0130, .0095)), .010); arm = smin(arm, ell(B, E + V(.0170, .002, .000), (.0080, .0130, .0090)), .010)       # olecranon, epicondyles
    ta = np.arctan2(B[..., 0] - np.interp(y, [W[1], E[1]], [W[0], E[0]]), -(B[..., 2] - np.interp(y, [W[1], E[1]], [W[2], E[2]]))).astype('f4')
    arm = arm - .0016 * np.cos(ta * 4 + y * 5) * sstep(1.10, .93, y) * sstep(.84, .90, y) - .0013 * np.cos(ta * 3 + 1 + y * 3) * sstep(1.52, 1.40, y) * sstep(.95, 1.1, y)                       # tendons, muscle bellies
    arm = arm - .0010 * np.exp(-((noise(P * V(1, .35, 1), 17, 230)) / .06) ** 2) * sstep(1.9, 1.5, y)                              # raised veins
    arm = smin(arm, ell(B, W + V(.012, .006, .006), (.0085, .0110, .0085)), .008)                                                 # ulna head
    hf = np.stack([np.array((-.10, -.10, -.99)), np.array((.02, -.994, -.10)), np.array((-.99, -.01, .10))]).astype('f4'); hf /= np.linalg.norm(hf, axis=1, keepdims=True); hq = (B - W) @ hf.T
    m = y < 1.0; hand = np.full(y.shape, .1, 'f4')
    for s in (-1, 1):
        ms = m & (sgn == s)
        if ms.any(): hand[ms] = _e_hand(hq[ms], s)
    arm = smin(arm, hand, .012); d = smin(d, arm, .020)
    # ---- legs
    H, K, A = (np.array(E_J[k], 'f4') for k in ('hip', 'knee', 'ankle')); Lg = X.copy(); Lg[..., 2] = z + .006 * sgn * sstep(1.3, .8, y); h1, d1 = seg_param(Lg, H, K); h2, d2 = seg_param(Lg, K, A); u1, u2 = np.clip(h1, 0, 1), np.clip(h2, 0, 1)
    leg = smin(d1 - (.0560 - .0215 * u1 + .0050 * np.sin(np.pi * u1)), d2 - (.0315 + .0095 * np.exp(-((u2 - .24) / .17) ** 2) - .0110 * u2), .018)
    leg = smin(leg, ell(Lg, K + V(0, .012, -.0300), (.0190, .0260, .0130)), .014); leg = smin(leg, ell(Lg, K + V(.0230, 0, .002), (.0120, .0250, .0190)), .014); leg = smin(leg, ell(Lg, K + V(-.0240, -.002, .002), (.0130, .0260, .0200)), .014)     # patella, condyles
    leg = smin(leg, cone(Lg, K + V(-.002, -.050, -.0270), A + V(0, .06, -.0150), .0080, .0060), .014)                              # shin bone
    leg = leg - .0018 * np.cos(np.arctan2(Lg[..., 0] - H[0], -Lg[..., 2]) * 4 + 1 + y * 4) * sstep(.84, .95, y) * sstep(1.35, 1.2, y)
    ft = chain(Lg, [A + V(0, -.02, .02), A + V(0, -.050, -.06), A + V(.004, -.080, -.20)], [.030, .024, .013], .02); ft = smin(ft, ell(Lg, A + V(0, -.065, .040), (.022, .030, .026)), .02); leg = smin(leg, smax(ft, .004 - y, .006), .025)
    d = smin(d, leg, .030)
    # ---- neck: long, all cords
    nk = cone(P, (0, 2.20, .018), (0, 2.590, .020), .0370, .0345); nk = smin(nk, cone(P, (0, 2.250, -.018), (0, 2.520, -.016), .0175, .0170), .030); nk = smin(nk, ell(P, (0, 2.440, -.035), (.0085, .0180, .0075)), .016)      # column, windpipe, larynx
    for s in (-1, 1): nk = smin(nk, chain(P, [(s * .049, E_EYE - .068, .024), (s * .037, 2.43, -.006), (s * .024, 2.31, -.030), (s * .010, 2.232, -.040)], [.0080, .0085, .0075, .0055], .015), .020)      # sternomastoid cords under skin
    nk = smin(nk, cone(X, (.028, 2.24, .032), (.024, 2.570, .040), .0170, .0160), .030)
    nk = nk + .0007 * np.exp(-(np.sin(y * 62 + 30 * x) / .16) ** 2) * sstep(2.34, 2.38, y) * sstep(2.50, 2.47, y) * sstep(.0, -.02, z)              # throat creases
    d = smin(d, nk, .026)
    d = d - .0011 * fbm(P * V(1, .7, 1), 20, 3, 240) - .00035 * noise(P, 95, 243)
    return d, trunk, arm
def entity_sdf(P):
    d, _, _ = _entity_parts(P); m = P[..., 1] > 2.44
    if m.any(): d[m] = smin(d[m], entity_head_sdf(P[m] - V(0, E_EYE, 0)), .022)
    return d

E_CHAIN = [('s0', 1.50, 0), ('s1', 1.68, 0), ('s2', 1.88, 0), ('s3', 2.07, .01), ('n1', 2.25, .016), ('n2', 2.36, .016), ('n3', 2.46, .018), ('hd', 2.565, .020)]
E_POSE = dict(stand=dict(s0=(0, 0, 0), s1=(0, 0, 0), s2=(-1, 0, .4), s3=(-2.5, 0, .8), n1=(-7, 0, 3), n2=(-9, 0, 7), n3=(-7, 0, 11), hd=(-4, 3, 14.5)),
              loom=dict(s0=(-1, 0, 0), s1=(-4, 0, 0), s2=(-12, 0, .5), s3=(-23, 0, 1), n1=(-38, 0, 3), n2=(-49, 1, 6), n3=(-47, 2, 10), hd=(-29, 3, 15)))
def _entity_neutral(lod):
    q = (1, 2.3)[lod]; cut = 2.40
    body = sdf_mesh(lambda P: entity_sdf(P) + .0010 * sstep(cut - .012, cut, P[..., 1]), (-.30, -.004, -.26), (.30, cut + .004, .17), .0036 * q, MAT['ENTITY_SKIN'], clean=400)
    head = sdf_mesh(entity_sdf, (-.105, cut - .006, -.125), (.105, 2.85, .145), .00135 * (1, 2.6)[lod], MAT['ENTITY_SKIN'], clean=2000); print('  entity body/head tris', body.tris, head.tris, flush=True)
    return merge([body, head])
def _pose_entity(m, pose, lod):
    P = m.pos.astype('f8'); n = len(P); Y = [c[1] for c in E_CHAIN]; YB = [Y[0], Y[1] + .06, Y[2] + .06, Y[3] + .06, Y[4] + .03, Y[5] + .03, Y[6] + .03, Y[7]]; W = _bands(P[:, 1], YB)
    # the head keeps its shape: everything in front of the ears above the chin is rigid
    hz = sstep(.012, -.030, P[:, 2]) * sstep(2.47, 2.495, P[:, 1]); W *= (1 - hz)[:, None]; W[:, 7] += hz
    pos = [np.array([0, E_CHAIN[0][1], E_CHAIN[0][2]], 'f8')]; rot = []; ps = E_POSE[pose]
    for i, (nm, y, z) in enumerate(E_CHAIN):
        p, yw, r = ps[nm]; rot.append((R('y', yw) @ R('x', p) @ R('z', r))[:3, :3])
        if i: pos.append(pos[-1] + rot[i - 1] @ (np.array([0, y, z]) - np.array([0, E_CHAIN[i - 1][1], E_CHAIN[i - 1][2]])))
    A = np.stack([np.concatenate([Rm, (p - Rm @ np.array([0, c[1], c[2]]))[:, None]], 1) for Rm, p, c in zip(rot, pos, E_CHAIN)])
    # arms hang plumb from wherever the shoulders went
    _, trunk, arm = _entity_parts(m.pos); ax = np.abs(P[:, 0]); aw = np.maximum(sstep(-.030, .030, trunk - arm), sstep(2.0, 1.9, P[:, 1]) * (trunk > arm)) * sstep(.075, .125, ax) * (P[:, 1] < 2.30); W2 = np.concatenate([W * (1 - aw)[:, None], np.zeros((n, 2))], 1)
    for k, s in enumerate((-1, 1)):
        sh = np.array([s * E_J['sho'][0], E_J['sho'][1], E_J['sho'][2]]); w3 = _bands(np.array([sh[1] - .02]), YB)[0]; M = np.tensordot(w3, A[:8], 1); t = M[:, :3] @ sh + M[:, 3]
        Ra = (R('x', (.8, 1.6)[pose == 'loom']) @ R('z', s * (.4, .8)[pose == 'loom']))[:3, :3]; A = np.concatenate([A, np.concatenate([Ra, (t - Ra @ sh)[:, None]], 1)[None]]); W2[:, 8 + k] = aw * (np.sign(P[:, 0]) == s)
    W2 /= W2.sum(1, keepdims=True); B = np.einsum('nk,kij->nij', W2, A); p = np.einsum('nij,nj->ni', B[:, :, :3], P) + B[:, :, 3]; nr = np.einsum('nij,nj->ni', np.linalg.inv(B[:, :, :3]).transpose(0, 2, 1), m.nrm); nr /= np.linalg.norm(nr, axis=1, keepdims=True)
    o = Mesh(p, m.idx, nr, None, m.mat); bake_self_ao(o, 72 if lod == 0 else 32, .22)
    dark = entity_shade(o, m.pos); tm = np.where(dark[o.idx].all(1), MAT['DARK'], MAT['ENTITY_SKIN']); return split_materials(o, tm)
def build_entity(pose='stand', lod=0):
    tag = f'entity_{pose}' + ('_lod1' if lod else '')
    return _cached(tag, lambda: _pose_entity(_cached('entity_neutral' + ('_lod1' if lod else ''), lambda: _entity_neutral(lod)), pose, lod))
def entity_face(pose='loom'):
    """(centre of the face, unit forward) in entity space - handy for lighting and framing"""
    m = np.array([0, E_EYE - .04, -.085]); pos = np.array([0, E_CHAIN[0][1], E_CHAIN[0][2]], 'f8'); ps = E_POSE[pose]; last = None
    for i, (nm, y, z) in enumerate(E_CHAIN):
        if i: pos = pos + last @ (np.array([0, y, z]) - np.array([0, E_CHAIN[i - 1][1], E_CHAIN[i - 1][2]]))
        p, yw, r = ps[nm]; last = (R('y', yw) @ R('x', p) @ R('z', r))[:3, :3]
    return pos + last @ (m - np.array([0, E_CHAIN[-1][1], E_CHAIN[-1][2]])), last @ np.array([0, 0, -1.0])

if __name__ == '__main__':
    p = build_protagonist(); build_protagonist(1); l = build_lantern()
    for ps in ('stand', 'loom'): e = build_entity(ps); build_entity(ps, 1); print(ps, e.tris, 'face', *[v.round(3) for v in entity_face(ps)])
    print('protagonist', p.tris, 'lantern', l['body'].tris, l['glass'].tris, 'bones', NB)
