"""Crown splash of the falling lantern: a closed-form, deterministic water sheet + rim droplets (pure functions of film time)."""
import json, os, numpy as np
import config as C
NT, NV = 384, 26
_r = np.random.RandomState(C.SEED + 77); _th = np.linspace(0, 2 * np.pi, NT, endpoint=False)
def _fourier(ks, amp): return sum(a * np.cos(k * _th + _r.uniform(0, 6.283)) for k, a in zip(ks, amp))
_f_lo = _fourier([1, 2, 3, 5], [.16, .12, .08, .06]); _f_r = _fourier([2, 3, 4, 7], [.06, .05, .04, .03]); _rip = _fourier([9, 14, 23], [.010, .008, .005])
# fingers: the rim of a real crown gathers into a few unevenly spaced jets, each ending in a bead
NF = 21; _ft = (np.arange(NF) + _r.uniform(-.34, .34, NF)) * 2 * np.pi / NF; _fh = np.clip(_r.lognormal(-.25, .45, NF), .25, 1.7); _fw = _r.uniform(.016, .034, NF)
_ad = np.abs((_th[:, None] - _ft[None] + np.pi) % (2 * np.pi) - np.pi); _f_hi = (_fh * np.exp(-(_ad / _fw) ** 2)).max(1)
_g = 9.81; _N = 420
_dt = _r.uniform(0, 6.283, _N); _dv = np.stack([_r.gamma(2.4, .24, _N) + .15, .75 + _r.gamma(2.2, .36, _N)], 1); _dr = np.clip(_r.lognormal(-6.35, .50, _N), .0007, .0048); _t0 = np.abs(_r.normal(0, .035, _N)); _r0 = _r.uniform(.05, .13, _N)
def origin():
    try:
        for e in json.load(open(os.path.join(C.CACHE, 'events.json'))):
            if e['type'] == 'lantern_impact': return np.array([e['x'], 0., e['z']])
    except Exception: pass
    return np.array([-.35, 0., -53.35])
_o = None
def tau(t): return float(C.world_time(t) - C.world_time(C.T_IMPACT))
def crown(t):
    """(pos, nrm, idx) of the water sheet, or None when there is no crown at film time t."""
    global _o
    s = tau(t)
    if s <= .004 or t >= C.T_BLACK: return None
    if _o is None: _o = origin()
    v = np.linspace(0, 1, NV)[None]; H = max(1.42 * s - .5 * _g * s * s * .80, 0); R = .062 + .30 * np.sqrt(s) ; grow = np.clip(s / .10, 0, 1); lo, hi, fr, rip = (x[:, None] for x in (_f_lo, _f_hi, _f_r, _rip))
    y = -.02 + (H + .02) * v * (1 + .55 * lo) * (1 + grow * (hi * .60 * v ** 5 + .10 * lo * v)); rad = R * (1 + fr) * (1 + .10 * np.sin(np.pi * v) * -1 + grow * (.55 + .3 * lo) * v ** 2.2 + grow * .16 * hi * v ** 5) + rip * v * (1 - .4 * v)
    P = np.stack([rad * np.cos(_th)[:, None], np.broadcast_to(y, rad.shape), rad * np.sin(_th)[:, None]], -1) + _o
    du = np.roll(P, -1, 0) - np.roll(P, 1, 0); dv = np.gradient(P, axis=1); n = np.cross(dv, du); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return P.reshape(-1, 3).astype('f4'), n.reshape(-1, 3).astype('f4'), _IDX
_a = np.arange(NT); _i = lambda a, b: (a % NT) * NV + b
_IDX = np.concatenate([np.stack([_i(_a, b), _i(_a + 1, b), _i(_a + 1, b + 1), _i(_a, b), _i(_a + 1, b + 1), _i(_a, b + 1)], -1).reshape(-1, 3) for b in range(NV - 1)]).astype('i4')
def _beads(t, s):
    """One bead on (then just off) the tip of every finger, plus a smaller satellite behind it."""
    c = crown(t)
    if c is None or s < .02: return np.zeros((0, 8))
    P = c[0].reshape(NT, NV, 3); c0 = crown(t - .004); k = np.round(_ft / (2 * np.pi) * NT).astype(int) % NT; tip = P[k, -1]; vel = np.zeros_like(tip) if c0 is None else (tip - c0[0].reshape(NT, NV, 3)[k, -1]) / .004 * .25
    d = tip - P[k, -4]; d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; g = np.clip((s - .02) / .07, 0, 1); r = (.0035 + .0032 * _fh) * g; off = .004 + .05 * np.clip(s - .07, 0, 1) * _fh * 4
    return np.concatenate([np.column_stack([tip + d * off[:, None], r, vel, np.zeros(NF)]), np.column_stack([tip + d * (off * .45)[:, None], r * .5, vel, np.zeros(NF)])])
def droplets(t):
    """(P,8) [x,y,z,radius,vx,vy,vz,kind] ballistic droplets torn from the rim."""
    global _o
    s = tau(t)
    if s <= 0 or t >= C.T_BLACK: return np.zeros((0, 8), 'f4')
    if _o is None: _o = origin()
    a = s - _t0; ok = a > 0; vy = _dv[:, 1] - _g * a; y = _dv[:, 1] * a - .5 * _g * a * a; ok &= y > -.005; q = _r0 + _dv[:, 0] * a
    b = _beads(t, s)
    P = np.stack([_o[0] + q * np.cos(_dt), y, _o[2] + q * np.sin(_dt), _dr, _dv[:, 0] * np.cos(_dt), vy, _dv[:, 0] * np.sin(_dt), np.zeros(_N)], 1); return np.concatenate([P[ok], b]).astype('f4')
UV = np.stack([np.repeat(_th, NV), np.tile(np.linspace(0, 1, NV), NT)], 1).astype('f4') + 1e-4
