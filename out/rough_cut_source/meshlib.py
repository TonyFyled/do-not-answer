"""Mesh container + procedural modelling helpers (numpy only, plus scikit-image marching cubes)."""
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Mesh:
    pos: np.ndarray                 # (N,3) f4
    idx: np.ndarray                 # (M,3) i4, CCW = front/outside
    nrm: np.ndarray = None          # (N,3) f4 unit
    uv: np.ndarray = None           # (N,2) f4, METRES. (0,0) everywhere = shader uses triplanar mapping
    mat: np.ndarray = None          # (N,) f4 material id (config.MAT)
    ao: np.ndarray = None           # (N,) f4 baked self-occlusion / cavity, 1 = open
    bones: np.ndarray = None        # (N,4) i4   (skinned meshes only)
    weights: np.ndarray = None      # (N,4) f4   (skinned meshes only)

    def __post_init__(self):
        self.pos = np.asarray(self.pos, 'f4').reshape(-1, 3)
        self.idx = np.asarray(self.idx, 'i4').reshape(-1, 3)
        n = len(self.pos)
        if self.nrm is None: self.nrm = vertex_normals(self.pos, self.idx)
        self.nrm = np.asarray(self.nrm, 'f4').reshape(-1, 3)
        if self.uv is None: self.uv = np.zeros((n, 2), 'f4')
        self.uv = np.asarray(self.uv, 'f4').reshape(-1, 2)
        if self.mat is None: self.mat = np.zeros(n, 'f4')
        if np.isscalar(self.mat): self.mat = np.full(n, self.mat, 'f4')
        self.mat = np.asarray(self.mat, 'f4')
        if self.ao is None: self.ao = np.ones(n, 'f4')
        self.ao = np.asarray(self.ao, 'f4')

    @property
    def tris(self): return len(self.idx)

    def transformed(self, M):
        M = np.asarray(M, 'f8')
        p = self.pos @ M[:3, :3].T + M[:3, 3]
        n = self.nrm @ np.linalg.inv(M[:3, :3])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        idx = self.idx[:, ::-1] if np.linalg.det(M[:3, :3]) < 0 else self.idx
        return Mesh(p, idx.copy(), n, self.uv.copy(), self.mat.copy(), self.ao.copy(), self.bones, self.weights)

    def save(self, path):
        d = {k: v for k, v in self.__dict__.items() if v is not None}
        np.savez(path, **d)

    @staticmethod
    def load(path):
        z = np.load(path); return Mesh(**{k: z[k] for k in z.files})

def vertex_normals(p, idx):
    a, b, c = p[idx[:, 0]], p[idx[:, 1]], p[idx[:, 2]]
    fn = np.cross(b - a, c - a)
    n = np.zeros((len(p), 3), 'f8')
    for k in range(3): 
        for d in range(3): n[:, d] += np.bincount(idx[:, k], fn[:, d], len(p))
    return (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20)).astype('f4')

def crease_normals(m, angle=40.0):
    """Split vertices so faces sharing an edge sharper than `angle` get separate normals. Returns new Mesh."""
    p, idx = m.pos, m.idx
    fn = np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]]).astype('f8')
    fu = fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-20)
    # weld by position
    key = np.round(p * 20000).astype('i8')
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    corner_v = inv[idx].ravel(); corner_f = np.repeat(np.arange(len(idx)), 3)
    order = np.argsort(corner_v, kind='stable'); cv, cf = corner_v[order], corner_f[order]
    start = np.searchsorted(cv, np.arange(cv.max() + 2))
    nn = np.zeros((len(cv), 3)); ca = np.cos(np.radians(angle))
    val = np.diff(start)
    for k in np.unique(val):
        if k == 0: continue
        vs = np.nonzero(val == k)[0]
        F = cf[start[vs][:, None] + np.arange(k)]             # (V,k)
        U = fu[F]; A = fn[F]
        d = np.einsum('vid,vjd->vij', U, U) >= ca
        s = np.einsum('vij,vjd->vid', d.astype('f8'), A)
        nn[start[vs][:, None] + np.arange(k)] = s
    cn = np.zeros_like(nn); cn[order] = nn
    cn /= np.linalg.norm(cn, axis=1, keepdims=True) + 1e-20
    vi = idx.ravel()
    full = np.concatenate([vi[:, None], np.round(cn * 500).astype('i8')], 1)
    _, first, inv2 = np.unique(full, axis=0, return_index=True, return_inverse=True)
    src = vi[first]
    return Mesh(p[src], inv2.reshape(-1, 3), cn[first], m.uv[src], m.mat[src], m.ao[src],
                None if m.bones is None else m.bones[src], None if m.weights is None else m.weights[src])

def merge(ms):
    ms = [m for m in ms if m is not None and len(m.idx)]
    off = np.cumsum([0] + [len(m.pos) for m in ms[:-1]])
    sk = all(m.bones is not None for m in ms)
    return Mesh(np.concatenate([m.pos for m in ms]), np.concatenate([m.idx + o for m, o in zip(ms, off)]),
                np.concatenate([m.nrm for m in ms]), np.concatenate([m.uv for m in ms]),
                np.concatenate([m.mat for m in ms]), np.concatenate([m.ao for m in ms]),
                np.concatenate([m.bones for m in ms]) if sk else None,
                np.concatenate([m.weights for m in ms]) if sk else None)

# ---------------------------------------------------------------- transforms (column-vector convention: M @ p)
def T(x, y=0, z=0):
    M = np.eye(4); M[:3, 3] = (x, y, z); return M
def S(x, y=None, z=None):
    y = x if y is None else y; z = x if z is None else z
    return np.diag([x, y, z, 1.0])
def R(axis, deg):
    a = np.asarray({'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[axis] if isinstance(axis, str) else axis, 'f8')
    a = a / np.linalg.norm(a); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    M = np.eye(4); M[:3, :3] = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K; return M

# ---------------------------------------------------------------- primitives
def grid_mesh(P, mat=0, uv=None, close_u=False, close_v=False):
    """P: (nu, nv, 3) grid of points -> quads. Winding: d/du x d/dv is the outward normal."""
    nu, nv = P.shape[:2]
    iu = np.arange(nu if close_u else nu - 1); iv = np.arange(nv if close_v else nv - 1)
    A, B = np.meshgrid(iu, iv, indexing='ij'); A2 = (A + 1) % nu; B2 = (B + 1) % nv
    i = lambda a, b: a * nv + b
    q = np.stack([i(A, B), i(A2, B), i(A2, B2), i(A, B2)], -1).reshape(-1, 4)
    return Mesh(P.reshape(-1, 3), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), None, None if uv is None else uv.reshape(-1, 2), mat)

def bevel_box(sx, sy, sz, bevel=0.01, mat=0):
    """Box centred at the origin with chamfered edges (24 verts, crease normals applied)."""
    h = np.array([sx, sy, sz]) / 2; b = min(bevel, h.min() * 0.49)
    P = []; 
    for a in range(3):
        for s in (-1, 1):
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3); p[a] = s * h[a]; p[(a + 1) % 3] = u * (h[(a + 1) % 3] - b); p[(a + 2) % 3] = v * (h[(a + 2) % 3] - b); P.append(p)
    P = np.array(P)
    from scipy.spatial import ConvexHull
    hull = ConvexHull(P); idx = hull.simplices.copy()
    c = np.cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]])
    fl = np.einsum('ij,ij->i', c, P[idx].mean(1)) < 0; idx[fl] = idx[fl][:, ::-1]
    return crease_normals(Mesh(P, idx, None, None, mat), 20)

def from_sdf(fn, lo, hi, res, mat=0, smooth_normals=True):
    """Marching cubes of a vectorised signed distance function fn(P:(...,3))->(...). res = cell size in metres."""
    from skimage.measure import marching_cubes
    lo, hi = np.asarray(lo, 'f8'), np.asarray(hi, 'f8'); n = np.maximum(((hi - lo) / res).astype(int) + 1, 3)
    ax = [lo[k] + np.arange(n[k]) * res for k in range(3)]
    vol = np.empty(tuple(n), 'f4')
    for i in range(0, n[0], 16):
        X, Y, Z = np.meshgrid(ax[0][i:i + 16], ax[1], ax[2], indexing='ij'); vol[i:i + 16] = fn(np.stack([X, Y, Z], -1))
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(res,) * 3)
    v = v + lo
    nrm = None
    if smooth_normals:
        e = res * 0.6; g = np.stack([fn(v + d) - fn(v - d) for d in np.eye(3) * e], -1)
        nrm = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)
        c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        if np.mean(np.einsum('ij,ij->i', c, nrm[f[:, 0]])) < 0: f = f[:, ::-1]
    return Mesh(v, f.copy(), nrm, None, mat)

def bake_self_ao(m, rays=96, maxdist=0.6, seed=0):
    """Vertex AO against itself with Embree. Multiplies into m.ao."""
    from embreex import rtcore_scene as rs
    from embreex.mesh_construction import TriangleMesh
    sc = rs.EmbreeScene(); TriangleMesh(sc, m.pos[m.idx].astype('f4'))
    r = np.random.RandomState(seed); n = len(m.pos); hit = np.zeros(n)
    for k in range(rays):
        d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); d = d + m.nrm; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        o = m.pos + m.nrm * 2e-3
        res = sc.run(o.astype('f4'), d.astype('f4'), query='DISTANCE')
        hit += np.clip(1 - res / maxdist, 0, 1) * (res < maxdist)
    m.ao = (m.ao * np.clip(1 - hit / rays, 0.02, 1)).astype('f4'); return m
