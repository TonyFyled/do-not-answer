"""Light rig + baked moonlight global illumination (Embree probes -> L1 spherical harmonics volume)."""
import os, numpy as np
import config as C

MOON_E = np.array([0.50, 0.74, 1.00]) * 40.0         # irradiance of moonlight before the glass
SKY_L = np.array([0.42, 0.66, 1.00]) * 2.1          # radiance of the night behind the glass
GLASS_GAIN = np.array([1.0, 1.0, 1.0])
LAMP_I = np.array([1.00, 0.43, 0.125]) * 2.6         # lantern radiant intensity (1900 K oil flame)
LAMP_Z = (0.016, 16.0)                               # lantern shadow near/far
BOUNCE = np.array([1.0, 0.72, 0.52]) * 0.50
GI_GAIN = 2.2
# extinction, mist strength, mist height, noise amount
FOG = {1: (.020, .9, 1.1, .75), 2: (.024, 1.0, 1.0, .75), 3: (.016, 1.4, 1.2, .8), 4: (.026, 1.1, 1.0, .75), 5: (.016, .8, .8, .7)}
EXPOSURE = {1: 2.5, 2: 1.6, 3: 1.6, 4: 1.35, 5: 1.25}
# per shot multipliers (moonlight, baked ambient, lantern, sky seen through glass)
RIG = {1: (1.0, 1.0, 1.0, 1.0), 2: (.9, .9, 1.0, .9), 3: (1.1, 1.0, .85, .9), 4: (.75, .7, 1.0, .75), 5: (.22, .22, .55, .30)}
AMBIENT_WAVES = {1: .55, 2: .7, 3: .6, 4: .8, 5: .6}      # gain of the background micro-ripples
# fraction of moonlight allowed to reach the entity (never fully lit) and its private dim key light
ENTITY = {3: dict(cut=.15, dir=(.45, .5, -.75), col=(.30, .37, .46)), 4: dict(cut=.05, dir=(.6, .35, .3), col=(.02, .03, .045)), 5: dict(cut=.0, dir=(-.5, .6, -.2), col=(.012, .018, .028))}

LAMP_FOG = {1: 1., 2: .5, 3: .55, 4: .7, 5: 1.}          # lantern halo in the mist (artistic gain)
KICK = {1: 0., 2: 1.5, 3: .35, 4: 1.1, 5: .2}              # cold back light on the walker only
KICK_COL = np.array([.50, .76, 1.0])
def ent_lamp(t):
    """How much lantern light may reach the figure: flagged off until the turn in shot 5."""
    if C.shot_of(t) != 5: return 1.0
    u = np.clip((t - 25.75) / .55, 0, 1); w = np.clip((t - 27.0) / .35, 0, 1); return (.035 + .965 * u * u * (3 - 2 * u)) * (1 + .8 * np.clip((t - 26.1) / .3, 0, 1) * (1 - w * w * (3 - 2 * w)))

def entity_key(t):
    s = C.shot_of(t); e = ENTITY.get(s) or ENTITY[3]; col = np.array(e['col'], float)
    if s == 3:    # the swinging lantern catches it for a moment
        col = col + np.array([.30, .20, .11]) * 0.9 * np.exp(-((t - 13.9) / .38) ** 2)
    return e['cut'], np.array(e['dir']) / np.linalg.norm(e['dir']), col

def ortho_view(d):
    f = -np.asarray(d, float); r = np.cross(f, (0, 1, 0)); r /= np.linalg.norm(r); u = np.cross(r, f); return np.stack([r, u, -f])
def fit_ortho(R, lo, hi, pad=.5):
    """World->clip orthographic matrix looking along the moon direction, enclosing the box lo..hi."""
    P = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ R.T
    a, b = P.min(0) - pad, P.max(0) + pad; M = np.eye(4)
    for k in range(2): M[k, :3] = R[k] * 2 / (b[k] - a[k]); M[k, 3] = -(a[k] + b[k]) / (b[k] - a[k])
    M[2, :3] = -R[2] * 2 / (b[2] - a[2]); M[2, 3] = (a[2] + b[2]) / (b[2] - a[2]); return M

def _srgb(c): return c * c * (.3 * c + .7)

def bake_gi(env, glass, path, n=(16, 13, 42), rays=160, bounces=3):
    """Returns dict(R,G,B: (nz,ny,nx,4) f4 SH coefficients, lo, hi)."""
    from embreex import rtcore_scene as rs
    from embreex.mesh_construction import TriangleMesh
    V, A = [], []
    alb_by_mat = np.full(32, .22); alb_by_mat[2] = .06; alb_by_mat[3] = .08; alb_by_mat[8] = .06; alb_by_mat[0] = .27
    for k, m in env.protos.items():
        for M in np.asarray(env.instances[k]):
            V.append((m.pos @ M[:3, :3].T + M[:3, 3])[m.idx].astype('f4')); A.append(alb_by_mat[m.mat[m.idx[:, 0]].astype(int)])
    # the flooded floor is black water
    V.append(np.array([[[-30, 0, 20], [30, 0, 20], [30, 0, -80]], [[-30, 0, 20], [30, 0, -80], [-30, 0, -80]]], 'f4')); A.append(np.array([.02, .02]))
    V = np.concatenate(V); A = np.concatenate(A); sc = rs.EmbreeScene(); TriangleMesh(sc, V)
    lo, hi = np.array([-15.2, 0.0, C.EAST_Z - 1.0]), np.array([15.2, 25.0, C.WEST_Z + 1.0]); n = np.array(n)
    g = [lo[k] + (np.arange(n[k]) + .5) / n[k] * (hi[k] - lo[k]) for k in range(3)]
    Z, Y, X = np.meshgrid(g[2], g[1], g[0], indexing='ij'); P = np.stack([X, Y, Z], -1).reshape(-1, 3); np_ = len(P)
    small = glass[:, ::1].astype('f4') / 255; L, H, W, _ = small.shape; h2, w2 = 64, 16
    small = (_srgb(small[..., :3]) * small[..., 3:]).reshape(L, h2, H // h2, w2, W // w2, 3).mean((2, 4))
    wins = [(np.array(w['origin'], float), np.array(w['u'], float), np.array(w['v'], float), int(w['layer'])) for w in env.windows]
    md = C.MOON_DIR
    def through_glass(o, d):
        """transmission along rays o + s d to the outside (first glass plane crossed)."""
        T = np.zeros((len(o), 3), 'f4'); best = np.full(len(o), 1e9)
        for a, u, v, l in wins:
            nn = np.cross(u, v); den = d @ nn; s = ((a - o) @ nn) / np.where(abs(den) < 1e-9, 1e-9, den); q = o + d * s[:, None] - a
            fu, fv = q @ u / (u @ u), q @ v / (v @ v); ok = (s > 0) & (s < best) & (fu > 0) & (fu < 1) & (fv > 0) & (fv < 1)
            T[ok] = small[l, (fv[ok] * h2).astype(int), (fu[ok] * w2).astype(int)]; best[ok] = s[ok]
        return T
    vol = np.zeros((np_, 4, 3), 'f4'); r = np.random.RandomState(5); d0 = r.normal(size=(rays, 3)); d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
    def sample(vol, p, nrm):
        t = (p - lo) / (hi - lo) * n - .5; i = np.clip(np.round(t).astype(int), 0, n - 1); c = vol[i[:, 2] * n[1] * n[0] + i[:, 1] * n[0] + i[:, 0]]
        b = np.concatenate([np.full((len(p), 1), .282095 * np.pi), .488603 * 2.0944 * nrm], 1); return np.maximum(np.einsum('ij,ijk->ik', b, c), 0)
    hits = None
    for bounce in range(bounces):
        new = np.zeros_like(vol); bad = np.zeros(np_)
        for k in range(0, rays):
            d = np.repeat(d0[k][None], np_, 0).astype('f4')
            if bounce == 0:
                res = sc.run(P.astype('f4'), d, output=1); pid, tf, ng = res['primID'], res['tfar'], res['Ng']
                if hits is None: hits = []
                hit = pid >= 0; nn = ng / (np.linalg.norm(ng, axis=1, keepdims=True) + 1e-9); back = hit & (np.einsum('ij,ij->i', nn, d) > 0); nn[back] *= -1
                sky = np.zeros((np_, 3), 'f4'); m = ~hit
                if m.any(): c = np.clip(d[m] @ md, 0, 1)[:, None]; sky[m] = through_glass(P[m], d[m].astype(float)) * SKY_L * (.55 + 1.4 * c ** 3 + 9 * c ** 24)
                hp = P + d * (tf[:, None]) * hit[:, None] + nn * .02; Ld = np.zeros((np_, 3), 'f4')
                cs = np.clip(nn @ md, 0, 1); c2 = hit & (cs > .02)
                if c2.any():
                    o = hp[c2]; occ = sc.run(o.astype('f4'), np.repeat(md[None], len(o), 0).astype('f4'), query='OCCLUDED'); T = through_glass(o, np.repeat(md[None], len(o), 0)); T[np.asarray(occ) >= 0] = 0
                    Ld[c2] = T * MOON_E * cs[c2, None]
                al = np.where(hit, A[np.maximum(pid, 0)], 0)[:, None]; hits.append((hit, hp.astype('f4'), nn.astype('f4'), (Ld * al / np.pi + sky).astype('f4'), al.astype('f4'), back))
            hit, hp, nn, Le, al, back = hits[k]; rad = Le if bounce == 0 else Le + al / np.pi * sample(vol, hp, nn) * hit[:, None]; bad += back
            b = np.array([.282095, *(.488603 * d0[k])]); new += b[None, :, None] * rad[:, None, :]
        vol = new * (4 * np.pi / rays); inv = bad / rays > .35
        G = vol.reshape(n[2], n[1], n[0], 12); W = (~inv).reshape(n[2], n[1], n[0]).astype('f4')
        from scipy.ndimage import uniform_filter
        for _ in range(4):                       # fill probes buried in stone from their valid neighbours
            num = uniform_filter(G * W[..., None], (3, 3, 3, 1), mode='nearest'); den = uniform_filter(W, 3, mode='nearest'); f = (W < .5) & (den > 1e-3); G[f] = num[f] / den[f][:, None]; W[f] = 1
        vol = G.reshape(-1, 4, 3)
    vol = vol.reshape(n[2], n[1], n[0], 4, 3)
    np.savez(path, R=vol[..., 0], G=vol[..., 1], B=vol[..., 2], lo=lo, hi=hi); return dict(np.load(path))
