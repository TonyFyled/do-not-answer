"""Water: ambient micro waves, spectral ripple simulation per shot, ballistic splash droplets.

Linear surface-wave theory in a pool of depth h. State = surface elevation eta and surface potential phi:
    eta_t = K phi,  phi_t = -G eta - p/rho,   K = k tanh(k h),  G = g + (sigma/rho) k^2,  w^2 = K G   (exact dispersion)
Each step is advanced exactly in Fourier space (no numerical dispersion, unconditionally stable); obstacles, the absorbing
border and all sources act in physical space between the propagator steps.

Frames: axis 0 = z increasing, axis 1 = x increasing. meta x0, z0 = world position of the CENTRE of sample [0, 0].
`python3 water.py [shots...]` re-simulates (everything deterministic).
"""
import json, os, sys, time
import numpy as np
import scipy.fft as sfft
import config as C

G0, SIG_RHO, DEPTH = 9.81, 7.28e-5, -C.FLOOR_Y
WORKERS = 2
N = 1024
FRAMES = 361
PREROLL = 2.0
# centre x, centre z, cell
GRIDS = {1: (0.2, -4.0, 0.013), 2: (0.0, -14.6, 0.0145), 3: (0.2, -24.6, 0.0135), 4: (0.0, -35.4, 0.017), 5: (0.0, -53.6, 0.0125)}
IMPACT_FALLBACK = (-0.35, -53.35)

def _disp(k):
    return np.sqrt((G0 * k + SIG_RHO * k ** 3) * np.tanh(np.minimum(k * DEPTH, 20.0)))

# ================================================================ ambient micro waves
AMB_N, AMB_SIZE, AMB_SLOPE = 512, 3.2, 0.015
_amb = None

def _ambient_setup():
    global _amb
    r = np.random.RandomState(C.SEED + 501)
    kx1 = 2 * np.pi * np.fft.fftfreq(AMB_N, AMB_SIZE / AMB_N)
    KX, KZ = np.meshgrid(kx1, kx1, indexing='xy')
    k = np.hypot(KX, KZ); k[0, 0] = 1e-3
    lam = 2 * np.pi / k
    # slope spectrum: broad log-normal hump at ~24 cm, limited to the 7-65 cm band
    s = np.exp(-0.5 * (np.log(lam / 0.24) / 0.55) ** 2)
    s *= 1 / (1 + (0.075 / lam) ** 8) / (1 + (lam / 0.75) ** 8)
    th = np.arctan2(KZ, KX)
    d = 0.35 + 0.65 * (0.5 + 0.5 * np.cos(th - 1.1)) ** 2 + 0.35 * (0.5 + 0.5 * np.cos(th + 2.4)) ** 6   # draught + reflections off the walls
    amp = s * d / k / np.sqrt(k)          # -> elevation amplitude per mode, 1/sqrt(k): polar density
    amp[0, 0] = 0
    h0 = amp * (r.normal(size=k.shape) + 1j * r.normal(size=k.shape))
    h0m = np.conj(np.roll(h0[::-1, ::-1], (1, 1), (0, 1)))
    var = np.sum((np.abs(h0) ** 2 + np.abs(h0m) ** 2) * k * k)
    f = AMB_SLOPE / np.sqrt(var) * AMB_N * AMB_N
    m = AMB_N // 2 + 1
    a, b, w = h0[:, :m] * f, h0m[:, :m] * f, _disp(k[:, :m])
    # only the band that carries energy is evolved per call (fast)
    e = np.abs(a) + np.abs(b); rows, cols = np.nonzero(e > e.max() * 2e-5)
    _amb = (a[rows, cols].astype('c8'), b[rows, cols].astype('c8'), w[rows, cols].astype('f8'), rows, cols, m)

def ambient_tile(t):
    """(height f4 (512,512) metres, tile size metres) at film time t. Periodic in x and z."""
    if _amb is None: _ambient_setup()
    a, b, w, rows, cols, m = _amb
    p = w * (float(C.world_time(t)) + 40.0)
    c, s = np.cos(p).astype('f4'), np.sin(p).astype('f4')
    H = np.zeros((AMB_N, m), 'c8')
    H[rows, cols] = (a + b) * c - 1j * (a - b) * s
    return sfft.irfft2(H, s=(AMB_N, AMB_N), workers=1).astype('f4'), AMB_SIZE

# ================================================================ protagonist legs / events
_tab = {}
def _path(shot, t):
    """root (x, z) at film time t, extrapolated linearly outside the keys (tabulated monotone cubic)."""
    if shot not in _tab:
        from scipy.interpolate import PchipInterpolator
        k = np.array(C.PROTAGONIST[shot]['path'], 'f8'); T = np.arange(-5.0, 36.0, 1 / 480.); cols = []
        for c in (1, 2):
            v0 = (k[1, c] - k[0, c]) / (k[1, 0] - k[0, 0])
            cols.append(np.where(T < k[0, 0], k[0, c] + v0 * (T - k[0, 0]), PchipInterpolator(k[:, 0], k[:, c])(np.clip(T, k[0, 0], k[-1, 0]))))
        _tab[shot] = (T, cols)
    T, cols = _tab[shot]
    return np.array([np.interp(t, T, c) for c in cols])

STEP = 0.62
def _gait(shot, t):
    """Placeholder wading gait -> (2, 3): x, z, y_foot of both shins at the water line. Walks along the path."""
    p = _path(shot, t); s = _path(shot, C.SHOTS[shot][0])[1] - p[1]      # distance walked (towards -z)
    out = np.zeros((2, 3)); L = 2 * STEP
    for f in (0, 1):
        q = (s + 0.31 + f * STEP) / L; n = np.floor(q); u = q - n          # u = 0 when the foot plants
        plant = n * L - f * STEP; st = 0.62
        w = np.clip((u - st) / (1 - st), 0, 1); w = w * w * (3 - 2 * w)
        foot = plant + w * L
        shin = foot + 0.22 * (s - foot)
        out[f] = (p[0] + (0.11 if f else -0.11), _path(shot, C.SHOTS[shot][0])[1] - shin, C.FLOOR_Y + 0.17 * np.sin(np.pi * w))
    return out

_legfn = 0
def _legs_source():
    global _legfn
    if _legfn == 0:
        try:
            import animation
            animation.legs(7.0); _legfn = animation.legs
        except Exception as e:
            print('water: placeholder gait (%s)' % type(e).__name__); _legfn = None
    return _legfn

def leg_state(shot, t):
    """(2,3) x, z, y_foot for any t incl. the pre-roll before the shot, continuous at the cut."""
    fn = _legs_source(); a, b = C.SHOTS[shot]
    if fn is None: return _gait(shot, t)
    get = lambda tt: np.array([[l['x'], l['z'], l['y_foot']] for l in fn(tt)], 'f8')
    if t >= a: return get(min(t, b - 1e-4))
    d = get(a + 1e-6) - _gait(shot, a); w = np.clip((t - a + 0.45) / 0.45, 0, 1); w = w * w * (3 - 2 * w)
    g = _gait(shot, t) + d * w
    return g

_ev = (None, None)
def events():
    """cache/events.json, or placeholder footfalls derived from the internal gait."""
    global _ev
    p = os.path.join(C.CACHE, 'events.json')
    key = os.path.getmtime(p) if os.path.exists(p) else 0.0
    if _ev[0] == key: return _ev[1]
    ev = None
    if key:
        try:
            ev = json.load(open(p)); ev = ev['events'] if isinstance(ev, dict) else ev
        except Exception: ev = None
    if ev is None:
        ev = []
        for s in (2, 3, 4, 5):
            a, b = C.SHOTS[s]; ts = np.arange(a, min(b, C.T_BLACK), 1 / 120.); prev = None
            for t in ts:
                up = _gait(s, t)
                for f in (0, 1):
                    if prev is not None:
                        u0, u1 = prev[f, 2] > C.FLOOR_Y + 1e-4, up[f, 2] > C.FLOOR_Y + 1e-4
                        if u0 != u1: ev.append(dict(t=float(t), type='footlift' if u1 else 'footstep', x=float(up[f, 0]), z=float(up[f, 1]), strength=0.9 if s == 4 else 0.55, foot=f))
                prev = up
        ev.append(dict(t=C.T_IMPACT, type='lantern_impact', x=IMPACT_FALLBACK[0], z=IMPACT_FALLBACK[1], strength=1.0))
        ev.sort(key=lambda e: e['t'])
    _ev = (key, ev); return ev

def impact_pos():
    for e in events():
        if e['type'] == 'lantern_impact' and e.get('x') is not None: return float(e['x']), float(e['z'])
    return IMPACT_FALLBACK

_obst = None
def _checked(obst):
    """normalise to the contract ('box', x0, z0, x1, z1) and reject anything that would dam the open walkway"""
    out, swapped = [], 0
    for o in obst:
        if o[0] == 'box':
            a, b, c, d = o[1:]
            if sorted((round(abs(a), 2), round(abs(b), 2))) == [10.5, 11.05]: a, b, c, d = a, c, b, d; swapped += 1     # aisle responds arrive as (x0, x1, z0, z1)
            (a, c), (b, d) = sorted((a, c)), sorted((b, d))
            if a < 1.0 and c > -1.0 and b < 12.0 and d > -55.5: print('water: WARNING ignoring obstacle across the walkway', o); continue
            o = ('box', a, b, c, d)
        out.append(o)
    if swapped: print('water: %d obstacle boxes were in (x0, x1, z0, z1) order, reinterpreted' % swapped)
    return out

def obstacles():
    global _obst
    if _obst is None: _obst = _read_obstacles()
    return _obst

def _read_obstacles():
    try:
        import environment
        o = _checked(environment.load_environment().obstacles)
        if len(o): return o
    except Exception as e: print('water: obstacles from config (%s)' % type(e).__name__)
    o = [('circle', sx * C.PILLAR_X, z, 1.0) for z in C.PILLAR_Z for sx in (-1, 1)]
    for z in np.arange(C.PEW_Z[0], C.PEW_Z[1], -C.PEW_PITCH):
        for sx in (-1, 1):
            a, b = sorted((sx * C.PEW_X[0], sx * C.PEW_X[1])); o.append(('box', a, z - 0.05, b, z + 0.05))
    o.append(('box', -12, C.EAST_Z, 12, C.STEPS_Z[0] - 0.9))
    return o

# ================================================================ simulation
try:
    import numba
    @numba.njit(cache=True, fastmath=True)
    def _advance(E, P, c, a, b):
        for i in range(E.shape[0]):
            for j in range(E.shape[1]):
                e, p = E[i, j], P[i, j]
                E[i, j] = c[i, j] * e + a[i, j] * p
                P[i, j] = c[i, j] * p - b[i, j] * e
    @numba.njit(cache=True)
    def _half_bits(x, bits, o):
        """float32 -> float16 bit patterns, round to nearest. numpy's cast is ~30x slower on the subnormals (< 0.06 mm) that fill still water."""
        for i in range(x.size):
            v = x.flat[i]; a = abs(v); s = 0x8000 if v < 0 else 0
            if a < 6.103515625e-05: h = int(a * 16777216.0 + 0.5)
            else: h = ((bits.flat[i] & 0x7fffffff) + 0x1000 >> 13) - 0x1c000
            o.flat[i] = s | min(h, 0x7bff)
    def to_half(x):
        x = np.ascontiguousarray(x, 'f4'); o = np.empty(x.shape, 'u2'); _half_bits(x, x.view('i4'), o); return o.view('f2')
except ImportError:
    def _advance(E, P, c, a, b):
        e = E.copy(); E *= c; E += a * P; P *= c; P -= b * e
    def to_half(x): return x.astype('f2')

class Pool:
    def __init__(s, shot):
        cx, cz, s.cell = GRIDS[shot]
        s.x0, s.z0 = cx - s.cell * (N - 1) / 2, cz - s.cell * (N - 1) / 2
        s.eta, s.phi = np.zeros((N, N), 'f4'), np.zeros((N, N), 'f4')
        kx = 2 * np.pi * np.fft.rfftfreq(N, s.cell); kz = 2 * np.pi * np.fft.fftfreq(N, s.cell)
        s.k = np.hypot(kz[:, None], kx[None, :]); s.props = {}
        s.xs, s.zs = s.x0 + np.arange(N) * s.cell, s.z0 + np.arange(N) * s.cell
        s.mask_rate = s._mask()

    def _mask(s):
        """damping RATE field (1/s): obstacles + absorbing frame."""
        from scipy.ndimage import gaussian_filter
        X, Z = np.meshgrid(s.xs, s.zs); solid = np.zeros((N, N), 'f4')
        for o in obstacles():
            if o[0] == 'circle': solid = np.maximum(solid, np.clip((o[3] - np.hypot(X - o[1], Z - o[2])) / s.cell + 0.5, 0, 1))
            else:
                x0, x1 = sorted((o[1], o[3])); z0, z1 = sorted((o[2], o[4]))
                solid = np.maximum(solid, np.clip(np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Z - z0, z1 - Z)) / s.cell + 0.5, 0, 1))
        s.solid = gaussian_filter(solid, 0.8)
        d = np.minimum(np.minimum(np.arange(N), np.arange(N)[::-1])[None, :], np.minimum(np.arange(N), np.arange(N)[::-1])[:, None]) * s.cell
        edge = np.clip(1 - d / 1.5, 0, 1)
        return (s.solid * 90 + 14 * edge ** 2.5 + 400 * (d < 1.5 * s.cell)).astype('f4')

    def _prop(s, dt):
        key = round(dt * 1e6)
        if key not in s.props:
            k = np.maximum(s.k, 1e-4); K = k * np.tanh(np.minimum(k * DEPTH, 20)); G = G0 + SIG_RHO * k * k; w = np.sqrt(K * G)
            damp = np.exp(-(0.24 + 2 * 1.6e-5 * k * k) * dt)          # bulk + (surface-film enhanced) viscous dissipation
            damp *= np.exp(-(k * s.cell / 2.75) ** 10 * 0.5)          # tame the last few modes below Nyquist
            pr = [(damp * np.cos(w * dt)), damp * K / w * np.sin(w * dt), damp * G / w * np.sin(w * dt)]
            pr[0][0, 0] = 0; pr[1][0, 0] = 0; pr[2][0, 0] = 0          # no mean level change
            s.props[key] = [q.astype('f4') for q in pr] + [np.exp(-s.mask_rate * dt).astype('f4')]
        return s.props[key]

    def step(s, dt):
        c, a, b, m = s._prop(dt)
        E, P = sfft.rfft2(s.eta, workers=WORKERS), sfft.rfft2(s.phi, workers=WORKERS)
        _advance(E, P, c, a, b)
        s.eta = sfft.irfft2(E, s=(N, N), workers=WORKERS, overwrite_x=True); s.eta *= m
        s.phi = sfft.irfft2(P, s=(N, N), workers=WORKERS, overwrite_x=True); s.phi *= m

    def _win(s, x, z, rad):
        i0, i1 = int((z - rad - s.z0) / s.cell), int((z + rad - s.z0) / s.cell) + 2
        j0, j1 = int((x - rad - s.x0) / s.cell), int((x + rad - s.x0) / s.cell) + 2
        i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(i1, N), min(j1, N)
        if i1 <= i0 or j1 <= j0: return None
        return slice(i0, i1), slice(j0, j1), s.xs[None, j0:j1] - x, s.zs[i0:i1, None] - z

    def hat(s, field, x, z, sig, amp):
        """volume-neutral 'mexican hat' stamp (a dimple with its displaced rim)."""
        sig = max(sig, 1.0 * s.cell); w = s._win(x, z, 5 * sig)
        if w is None: return
        q = (w[2] ** 2 + w[3] ** 2) / (2 * sig * sig); field[w[0], w[1]] += (amp * (1 - q) * np.exp(-q)).astype('f4')

    def gauss(s, field, x, z, sig, amp):
        sig = max(sig, 1.0 * s.cell); w = s._win(x, z, 5 * sig)
        if w is None: return
        field[w[0], w[1]] += (amp * np.exp(-(w[2] ** 2 + w[3] ** 2) / (2 * sig * sig))).astype('f4')

    def dipole(s, x, z, dx, dz, sig, amp):
        """water pushed from the lee to the front of a body displaced by (dx, dz)."""
        w = s._win(x, z, 5 * sig)
        if w is None: return
        X, Z = w[2], w[3]
        s.eta[w[0], w[1]] += (amp * (dx * X + dz * Z) / (sig * sig) * np.exp(-(X * X + Z * Z) / (2 * sig * sig))).astype('f4')

def _all_drips(shot):
    """config drips inside the shot + inaudible earlier ones, so the shot opens on rings that are already travelling."""
    a, b = C.SHOTS[shot]; cx, cz, cell = GRIDS[shot]
    d = [e for e in C.drips() if a <= e['t'] < b]
    r = np.random.RandomState(C.SEED + 900 + shot)
    lo = [e for e in C.drips()]
    f = {1: (0.2, -3.5, 2.6, 3.0, 4), 2: (0, -14.5, 3, 4, 2), 3: (0.6, -23, 3, 3, 2), 4: (-1, -36, 3, 4, 2), 5: (0, -53.5, 2, 2, 2)}[shot]
    for i in range(f[4]):
        d.append(dict(t=a - PREROLL + 0.1 + (PREROLL - 0.25) * (i + r.uniform(0, 1)) / f[4], x=f[0] + r.uniform(-1, 1) * f[2], z=f[1] + r.uniform(-1, 1) * f[3], size=r.uniform(0.35, 0.9)))
    return d

def simulate(shot, verbose=True, sink=None):
    T0 = time.time(); a, b = C.SHOTS[shot]; p = Pool(shot); r = np.random.RandomState(C.SEED * 100 + shot)
    n_pre = int(PREROLL * C.FPS); walker = shot in C.PROTAGONIST
    path = os.path.join(C.CACHE, 'water_shot%d' % shot)
    out = np.lib.format.open_memmap(path + '_tmp.npy', 'w+', 'f2', (FRAMES, N, N)) if sink is None else sink
    # impulses: list of (film time, function)
    imp = []
    for d in _all_drips(shot):
        for dt, g in ((0.0, 1.0), (0.15, -0.35), (0.27, 0.22)):          # impact, collapse of the jet, secondary drop
            imp.append((d['t'] + dt, 'drip', d['x'], d['z'], g * (0.55 + 0.45 * d['size'])))
    pre_ev = []
    if walker:                                                         # foot events during the pre-roll come from the gait
        prev = None
        for t in np.arange(a - PREROLL, a, 1 / 60.):
            g = leg_state(shot, t)
            if prev is not None:
                for f in (0, 1):
                    u0, u1 = prev[f, 2] > C.FLOOR_Y + 0.01, g[f, 2] > C.FLOOR_Y + 0.01
                    if u0 != u1: pre_ev.append(dict(t=t, type='footlift' if u1 else 'footstep', x=g[f, 0], z=g[f, 1], strength=0.8 if shot == 4 else 0.5))
            prev = g
    for e in pre_ev + [e for e in events() if a <= e['t'] < b]:
        if e['type'] in ('footstep', 'footlift'): imp.append((e['t'], e['type'], e['x'], e['z'], float(e.get('strength', 0.6))))
        elif e['type'] == 'lantern_impact': imp.append((e['t'], 'lantern', *impact_pos(), 1.0))
    imp.sort(key=lambda q: q[0]); ii = 0
    legs = leg_state(shot, a - PREROLL) if walker else None
    ts = a + (np.arange(-n_pre, FRAMES)) / C.FPS; ws = C.world_time(ts)
    if a == 0: ws = np.where(ts < 0, ts, ws)
    out_i = 0; peak = 0
    for n in range(len(ts)):
        if n:
            dt = float(ws[n] - ws[n - 1]); t1 = ts[n]
            while ii < len(imp) and imp[ii][0] <= t1 + 1e-9:
                _, kind, x, z, g = imp[ii]; ii += 1
                if kind == 'drip':
                    p.hat(p.eta, x, z, 0.0165, -0.019 * g); p.hat(p.phi, x, z, 0.018, -0.0026 * g)
                elif kind == 'footstep':
                    p.hat(p.phi, x, z, 0.075, -0.0055 * g); p.hat(p.eta, x, z, 0.05, 0.004 * g)
                elif kind == 'footlift':
                    p.hat(p.phi, x, z, 0.065, 0.0060 * g); p.hat(p.eta, x, z, 0.04, 0.003 * g)
                elif kind == 'lantern':
                    p.gauss(p.phi, x, z, 0.075, -0.115); p.hat(p.eta, x, z, 0.055, -0.035)
                    for _ in range(26):                                # broken, uneven rim
                        th = r.uniform(0, 2 * np.pi); rr = r.normal(0.13, 0.03)
                        p.hat(p.phi, x + rr * np.cos(th), z + rr * np.sin(th), r.uniform(0.02, 0.035), r.normal(0, 0.004))
            if walker:
                new = leg_state(shot, t1)
                for f in (0, 1):
                    d = new[f, :2] - legs[f, :2]; sp = np.hypot(*d) / max(dt, 1e-4)
                    wet = np.clip(-new[f, 2] / 0.12, 0.15, 1)          # foot close to / above the surface: less body in the water
                    if sp > 0.03 and sp < 8:
                        gain = 0.0140 * wet * np.clip(sp / 0.9, 0.25, 1.5) * min(1.0, 1.3 / sp) ** 0.65      # pile-up saturates for fast swings
                        for q in (1 / 6, 0.5, 5 / 6):
                            m = legs[f, :2] + d * q; p.dipole(m[0], m[1], d[0] / 3, d[1] / 3, 0.047, gain)
                        m = legs[f, :2] + d * 0.5; p.gauss(p.phi, m[0], m[1], 0.12, -0.066 * wet * min(sp, 1.5) ** 2 * dt)   # dynamic pressure of leg + coat hem: long waves
                        if sp > 0.25:                                  # turbulence shed into the wake (volume-neutral, small)
                            u = d / (np.hypot(*d) + 1e-9)
                            for _ in range(2):
                                back = r.uniform(0.02, 0.16); side = r.normal(0, 0.055)
                                p.hat(p.phi, new[f, 0] - u[0] * back - u[1] * side, new[f, 1] - u[1] * back + u[0] * side,
                                      r.uniform(0.019, 0.034), r.normal(0, 0.00035) * min(sp, 2.0))
                legs = new
            p.step(dt)
        if n >= n_pre:
            out[out_i] = to_half(p.eta); out_i += 1; peak = max(peak, float(np.abs(p.eta).max()))
    if sink is None:
        del out; os.replace(path + '_tmp.npy', path + '.npy')
        np.savez(path + '.npz', x0=p.x0, z0=p.z0, cell=p.cell, frames=FRAMES, h=N, w=N, t0=a, fps=C.FPS, peak=peak, sig=_signature())
    _loaded.pop(shot, None)
    if verbose: print('water shot %d: %.1f s, peak |h| %.1f mm' % (shot, time.time() - T0, peak * 1000), flush=True)
    return p

def _signature():
    """fingerprint of what the simulation depends on outside this file (foot events + gait source)"""
    import zlib
    p = os.path.join(C.CACHE, 'events.json'); b = open(p, 'rb').read() if os.path.exists(p) else b''
    p = os.path.join(C.ROOT, 'animation.py'); b += open(p, 'rb').read() if os.path.exists(p) else b''
    return zlib.crc32(b)

_loaded = {}
def load(shot):
    """(memmap float16 (361,H,W) metres, dict(x0, z0, cell, t0, fps, ...))"""
    if shot not in _loaded:
        p = os.path.join(C.CACHE, 'water_shot%d' % shot)
        if not os.path.exists(p + '.npz'): simulate(shot)
        z = np.load(p + '.npz')
        if 'sig' in z.files and int(z['sig']) != _signature() and shot in C.PROTAGONIST: print('water: WARNING shot %d was simulated with an older gait/events - rerun `python3 water.py %d`' % (shot, shot))
        _loaded[shot] = (np.load(p + '.npy', mmap_mode='r'), {k: float(z[k]) for k in z.files})
    return _loaded[shot]

def height_at(shot, t, x, z, ambient=False):
    """Bilinear (space) / linear (time) water height in metres at world x, z (arrays ok). 0 outside the grid."""
    h, m = load(shot); x, z = np.broadcast_arrays(np.asarray(x, 'f8'), np.asarray(z, 'f8'))
    f = np.clip((t - m['t0']) * m['fps'], 0, h.shape[0] - 1); k = min(int(f), h.shape[0] - 2); f -= k
    u, v = (x - m['x0']) / m['cell'], (z - m['z0']) / m['cell']
    ok = (u >= 0) & (v >= 0) & (u < h.shape[2] - 1) & (v < h.shape[1] - 1)
    j = np.clip(u.astype(int), 0, h.shape[2] - 2); i = np.clip(v.astype(int), 0, h.shape[1] - 2); fu, fv = np.clip(u - j, 0, 1), np.clip(v - i, 0, 1)
    def at(k):
        F = h[k]; g = lambda a, b: F[a, b].astype('f8')
        return (g(i, j) * (1 - fu) + g(i, j + 1) * fu) * (1 - fv) + (g(i + 1, j) * (1 - fu) + g(i + 1, j + 1) * fu) * fv
    r = np.where(ok, at(k) * (1 - f) + at(k + 1) * f, 0.0)
    if ambient:
        A, s = ambient_tile(t); c = s / A.shape[0]; q, w = x / c, z / c; jj, ii = np.floor(q).astype(int), np.floor(w).astype(int); fu, fv = q - jj, w - ii; n = A.shape[0]
        r = r + (A[ii % n, jj % n] * (1 - fu) + A[ii % n, (jj + 1) % n] * fu) * (1 - fv) + (A[(ii + 1) % n, jj % n] * (1 - fu) + A[(ii + 1) % n, (jj + 1) % n] * fu) * fv
    return r

# ================================================================ splash droplets
_sp = (None, None)
def _splash_setup():
    r = np.random.RandomState(C.SEED + 77); rows = []        # t0(world), tf, x,y,z, vx,vy,vz, radius, kind, life
    def add(t0, x, y, z, vx, vy, vz, rad, kind=0): rows.append((t0, x, y, z, vx, vy, vz, rad, kind))
    for e in events():
        t0 = float(C.world_time(e['t'])); s = float(e.get('strength', 0.6)); shot = C.shot_of(e['t'])
        if e['type'] in ('footstep', 'footlift'):
            k = s * (1.25 if shot == 4 else 0.85); lift = e['type'] == 'footlift'
            v = leg_state(shot, min(e['t'] + 0.03, C.SHOTS[shot][1] - 0.02))[:, :2] - leg_state(shot, e['t'] - 0.03)[:, :2]
            f = int(np.argmin(np.hypot(*(leg_state(shot, e['t'])[:, :2] - (e['x'], e['z'])).T))); drag = v[f] / 0.06 * 0.35
            for i in range(int(6 + 14 * np.clip(k, 0, 1) * r.uniform(0.6, 1))):
                th = r.uniform(0, 2 * np.pi); up = r.uniform(0.35, 1.0) ** 0.7 * (1.05 + 1.0 * k) * (1.0 if lift else 0.85); out = r.uniform(0.15, 0.75) * (0.5 + 0.6 * k)
                rr = r.uniform(0.05, 0.10); rad = np.clip(r.lognormal(np.log(0.0024), 0.38), 0.0014, 0.005)
                add(t0 + r.uniform(0, 0.09), e['x'] + rr * np.cos(th), 0.004, e['z'] + rr * np.sin(th), out * np.cos(th) + drag[0], up, out * np.sin(th) + drag[1], rad)
        elif e['type'] == 'lantern_impact':
            x, z = impact_pos(); nf = 22
            for j in range(nf):                                          # crown: sheet blobs -> fingers -> beads
                th = 2 * np.pi * (j + r.uniform(-0.3, 0.3)) / nf; el = np.radians(r.normal(64, 6)); sp = r.uniform(1.7, 2.7) * (1 + 0.18 * np.cos(th - 0.6))
                for q in range(9):                                       # ligament: same direction, graded speed -> stretches with time
                    f = 0.42 + 0.075 * q; w = th + r.normal(0, 0.018); v = sp * f * (1 + r.normal(0, 0.012))
                    rad = (0.0085 - 0.0007 * q) * r.uniform(0.8, 1.2) if q < 8 else r.uniform(0.0045, 0.0075)   # bead at the tip
                    add(t0 + 0.004 * (8 - q) * 0.5, x + 0.085 * np.cos(w), 0.0, z + 0.085 * np.sin(w), v * np.cos(el) * np.cos(w), v * np.sin(el), v * np.cos(el) * np.sin(w), rad, 1 if q < 6 else 0)
            for i in range(70):                                          # sheet between the fingers
                th = r.uniform(0, 2 * np.pi); el = np.radians(r.normal(62, 5)); v = r.uniform(0.55, 1.35)
                add(t0 + r.uniform(0, 0.02), x + 0.08 * np.cos(th), 0.0, z + 0.08 * np.sin(th), v * np.cos(el) * np.cos(th), v * np.sin(el), v * np.cos(el) * np.sin(th), r.uniform(0.006, 0.011), 1)
            for i in range(230):                                         # free spray
                th = r.uniform(0, 2 * np.pi); el = np.radians(np.clip(r.normal(60, 13), 20, 88)); v = 0.8 + 3.1 * r.beta(1.5, 2.6)
                rad = np.clip(r.lognormal(np.log(0.0021), 0.45), 0.0009, 0.006)
                add(t0 + r.uniform(0, 0.035), x + r.uniform(0.03, 0.1) * np.cos(th), 0.0, z + r.uniform(0.03, 0.1) * np.sin(th), v * np.cos(el) * np.cos(th), v * np.sin(el), v * np.cos(el) * np.sin(th), rad)
            for i in range(26):                                          # rebound jet from the collapsing cavity
                v = r.uniform(0.6, 2.3); th = r.uniform(0, 2 * np.pi)
                add(t0 + 0.17 + r.uniform(0, 0.03), x + r.normal(0, 0.008), -0.01, z + r.normal(0, 0.008), 0.08 * v * np.cos(th), v, 0.08 * v * np.sin(th), r.uniform(0.004, 0.009), 1 if v < 1.4 else 0)
    a = np.array(rows, 'f8').reshape(-1, 9)
    kd = 0.30 * 0.0024 / np.maximum(a[:, 7], 5e-4)                         # linearised air drag rate (1/s), stronger for small drops
    vy = a[:, 5]; g = G0
    tl = (vy + np.sqrt(vy * vy + 2 * g * np.maximum(a[:, 2], 0))) / g * 1.0 + 0.004     # landing time (drag-free; y test below is exact)
    return dict(a=a, kd=kd, t0=a[:, 0], t1=a[:, 0] + tl + 0.05)

def splash_particles(t):
    """(P,8) f4: x,y,z, radius, vx,vy,vz (world units / world second), kind (0 droplet, 1 crown sheet blob) at film time t."""
    global _sp
    p = os.path.join(C.CACHE, 'events.json'); key = os.path.getmtime(p) if os.path.exists(p) else 0.0
    if _sp[0] != key: _sp = (key, _splash_setup())
    S = _sp[1]; w = float(C.world_time(t)); m = (S['t0'] <= w) & (w < S['t1'])
    a, k = S['a'][m], S['kd'][m]; tau = w - a[:, 0]
    e = np.exp(-k * tau); q = (1 - e) / k                                  # closed form with linear drag
    vx, vz = a[:, 4] * e, a[:, 6] * e; vy = (a[:, 5] + G0 / k) * e - G0 / k
    x, z = a[:, 1] + a[:, 4] * q, a[:, 3] + a[:, 6] * q; y = a[:, 2] + (a[:, 5] + G0 / k) * q - G0 / k * tau
    ok = y > -a[:, 7]
    grow = np.minimum(1, 0.35 + tau / 0.03)
    return np.stack([x, y, z, a[:, 7] * grow, vx, vy, vz, a[:, 8]], 1)[ok].astype('f4')

# ================================================================ inspection image
def view(shot, t, eye, target, path=None, size=(960, 540), vfov=30.0, ambient=True, gain=1.0):
    """Perspective test render: water as a Fresnel mirror of a dark nave with bright windows and a lantern-like glow."""
    import cv2
    W, H = size; eye = np.asarray(eye, 'f8'); f = np.asarray(target, 'f8') - eye; f /= np.linalg.norm(f)
    rt = np.cross(f, (0, 1, 0)); rt /= np.linalg.norm(rt); up = np.cross(rt, f); th = np.tan(np.radians(vfov) / 2)
    u, v = np.meshgrid((np.arange(W) + 0.5) / W * 2 - 1, 1 - (np.arange(H) + 0.5) / H * 2)
    D = f + u[..., None] * th * W / H * rt + v[..., None] * th * up; D /= np.linalg.norm(D, axis=-1, keepdims=True)
    s = np.where(D[..., 1] < -1e-3, -eye[1] / np.minimum(D[..., 1], -1e-3), 0); X, Z = eye[0] + D[..., 0] * s, eye[2] + D[..., 2] * s
    h, m = load(shot); F = np.asarray(h[int(round((t - m['t0']) * m['fps']))], 'f4')
    def grad(F, cell, x0, z0, wrap):
        gz, gx = [np.gradient(np.pad(F, 1, 'wrap') if wrap else np.pad(F, 1), cell)[q][1:-1, 1:-1].astype('f4') for q in (0, 1)]
        q = ((X - x0) / cell, (Z - z0) / cell); q = [(a % F.shape[0]) if wrap else a for a in q]
        r = [cv2.remap(g, q[0].astype('f4'), q[1].astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP if wrap else cv2.BORDER_CONSTANT) for g in (gx, gz)]
        return r
    gx, gz = grad(F, m['cell'], m['x0'], m['z0'], False)
    if ambient:
        A, sz = ambient_tile(t); ax, az = grad(A, sz / A.shape[0], 0, 0, True); gx, gz = gx + ax, gz + az
    n = np.stack([-gx * gain, np.ones_like(gx), -gz * gain], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    c = np.clip(-(D * n).sum(-1), 0.02, 1); R = D + 2 * c[..., None] * n; R[..., 1] = np.abs(R[..., 1])
    def env(o, d):
        sx = np.where(d[..., 0] > 0, 11 - o[0], -11 - o[0]) / np.where(np.abs(d[..., 0]) < 1e-4, 1e-4, d[..., 0]); y = d[..., 1] * sx + o[1]; z = o[2] + d[..., 2] * sx
        w = np.exp(-(((z / 6) % 1 - 0.5) / 0.13) ** 4) * (y > 3) * (y < 9) + 0.25 * np.exp(-(((z / 6) % 1 - 0.5) / 0.10) ** 4) * (y > 12) * (y < 20)
        sz = (-68 - o[2]) / np.minimum(d[..., 2], -1e-4); xe, ye = o[0] + d[..., 0] * sz, o[1] + d[..., 1] * sz
        e = (np.abs(xe) < 3.2) * (ye > 4) * (ye < 16) * (np.abs((xe / 1.6) % 1 - 0.5) < 0.42) * (d[..., 2] < 0) * (sz < sx)
        col = 0.012 + 0.02 * np.clip(d[..., 1:2], 0, 1) + (w * (sx < 60) * np.exp(-np.abs(sx) / 40))[..., None] * np.array([0.5, 0.62, 0.8]) + e[..., None] * np.array([0.6, 0.75, 0.95])
        return col
    fr = 0.02 + 0.98 * (1 - c) ** 5; img = env((X, 0, Z), R) * fr[..., None] + np.array([0.004, 0.006, 0.006])
    sky = D[..., 1] >= -1e-3; img[sky] = env(eye, D)[sky]
    img = np.clip(1.055 * np.clip(img * 2.2, 0, 1) ** (1 / 2.4) - 0.055, 0, 1) * 255
    if path: cv2.imwrite(path, img[..., ::-1].astype('u1'))
    return img.astype('u1')

if __name__ == '__main__':
    shots = [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 5]; T = time.time()
    for s in shots: simulate(s)
    print('water total %.1f s' % (time.time() - T))
