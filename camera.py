"""Cinematography: camera paths, lenses, focus. Pure functions of film time."""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
import config as C

SENSOR_W = 36.0
# keys: (film time, value). Positions/targets are splined with smooth (C2) curves; lens/focus with pchip.
SHOT = {
    1: dict(eye=[(0, .62, .17, 3.4), (3, .48, .20, .9), (6, .30, .27, -1.9)],
            tgt=[(0, .25, 5.6, -60), (3, .15, 6.0, -60), (6, .05, 6.6, -60)],
            focal=[(0, 32), (6, 34)], focus=[(0, 5.0), (3, 9.0), (6, 22.0)], N=2.8, hand=0.25, roll=0.0),
    2: dict(eye=[(6, .98, .46, -9.05), (7.4, 1.00, .56, -9.75), (9.0, 1.03, .92, -10.75), (10.5, 1.00, 1.10, -11.95), (12, .92, 1.14, -13.25)],
            tgt=[(6, .22, -.04, -12.4), (7.4, .24, .10, -13.3), (9.0, .28, .66, -15.0), (10.5, .10, .84, -16.8), (12, -.05, .88, -18.4)],
            focal=[(6, 40), (12, 36)], focus=[(6, 3.35), (12, 3.6)], N=2.4, hand=0.6, roll=0.0),
    3: dict(eye=[(12, 1.05, 1.30, -27.4), (14, .95, 1.30, -28.3), (15.2, .35, 1.33, -28.75), (16.2, -.42, 1.37, -28.75), (18, -.66, 1.40, -28.3)],
            tgt=[(12, .55, .42, -20.0), (14, .80, .42, -20.0), (15.2, .75, .46, -20.0), (16.2, .45, .54, -20.0), (18, .50, .58, -18.0)],
            focal=[(12, 36), (18, 40)], focus=[(12, 3.0), (14, 3.0), (15.2, 2.9), (16.4, 3.2), (17.4, 11.0), (18, 12.0)], N=2.8, hand=0.6, roll=0.0,
            dip=[(12, 0.), (14.6, 0.), (15.75, -.15), (18, -.15)]),          # sinks during the turn so the hood covers the far figure when it leaves
    4: dict(eye=[(18, 1.08, 1.30, -27.5), (20, 1.02, 1.32, -30.1), (21.2, .30, 1.34, -31.75), (22.6, -.62, 1.36, -33.55), (24, -.92, 1.36, -35.35)],
            tgt=[(18, .15, 1.02, -34.0), (20, .02, 1.02, -36.5), (21.2, -.65, 1.06, -38.0), (22.6, -1.15, 1.10, -39.6), (24, -1.35, 1.14, -41.0)],
            focal=[(18, 35), (24, 35)], focus=[(18, 3.6), (21.0, 3.6), (22.4, 5.2), (23.2, 6.0), (24, 5.6)], N=2.4, hand=1.0, roll=0.0),
    5: dict(eye=[(24, -1.75, 1.16, -55.75), (25.2, -1.66, 1.20, -55.62), (26.2, -1.48, 1.22, -55.2), (27.0, -1.50, 1.18, -54.78), (27.45, -1.53, 1.15, -54.66), (27.9, -1.54, 1.12, -54.62), (28.35, -1.54, 1.11, -54.60)],
            tgt=[(24, -.10, 1.02, -53.9), (25.2, -.12, 1.16, -53.7), (26.15, -.06, 1.80, -53.0), (26.95, .00, 1.93, -52.95), (27.35, -.18, 1.12, -53.3), (27.9, -.28, .16, -53.45), (28.35, -.29, .07, -53.48)],
            focal=[(24, 42), (25.3, 46), (26.45, 80), (26.95, 80), (27.35, 56), (27.9, 44), (30, 43)], focus=[(24, 2.45), (25.3, 2.4), (26.1, 2.72), (26.95, 2.50), (27.35, 1.75), (27.9, 1.95), (30, 1.97)], N=2.8, hand=0.5, roll=0.0),
}

def _spl(keys, t):
    k = np.array(keys, float); 
    if len(k) == 2: 
        u = np.clip((t - k[0, 0]) / (k[1, 0] - k[0, 0]), -0.05, 1.05); return k[0, 1:] + (k[1, 1:] - k[0, 1:]) * u
    return PchipInterpolator(k[:, 0], k[:, 1:], extrapolate=True)(t) if k.shape[1] == 2 else CubicSpline(k[:, 0], k[:, 1:], bc_type='natural')(t)

def _hand(t, seed):
    """Slow band-limited operator drift: sum of incommensurate sines, 0.1-0.9 Hz."""
    r = np.random.RandomState(seed); f = np.array([.13, .23, .37, .61, .97]); a = np.array([1, .8, .5, .25, .1])
    ph = r.uniform(0, 6.28, (6, 5)); return (np.sin(2 * np.pi * f * t + ph) * a).sum(1) / a.sum()

def camera(t):
    s = C.shot_of(t); K = SHOT[s]
    eye, tgt = _spl(K['eye'], t), _spl(K['tgt'], t); h = _hand(t, 100 + s) * K['hand']
    eye = eye + h[:3] * np.array([.020, .014, .014])
    if 'dip' in K and t > K['dip'][1][0]: q = float(_spl(K['dip'], t)[0]); eye[1] += q; tgt[1] += q
    if s == 1: eye[1] = max(eye[1], .14)
    f = tgt - eye; f /= np.linalg.norm(f)
    yaw, pitch, roll = np.radians(h[3] * .45), np.radians(h[4] * .35), np.radians(h[5] * .35 + K['roll'])
    r = np.cross(f, (0, 1, 0)); r /= np.linalg.norm(r); u = np.cross(r, f)
    f = f + r * yaw + u * pitch; f /= np.linalg.norm(f); r = np.cross(f, (0, 1, 0)); r /= np.linalg.norm(r); u = np.cross(r, f)
    r, u = r * np.cos(roll) + u * np.sin(roll), u * np.cos(roll) - r * np.sin(roll)
    focal = float(_spl(K['focal'], t)[0]); return dict(shot=s, eye=eye, R=np.stack([r, u, -f], 1), focal=focal, focus=float(_spl(K['focus'], t)[0]),
                aperture=focal / 1000 / K['N'] * 0.5, tanx=SENSOR_W / 2 / focal)
