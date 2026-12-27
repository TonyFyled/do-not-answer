"""Animation: footstep planner, IK, secondary motion, lantern pendulum and the event list.

Every shot is baked once at 240 Hz (deterministic) into cache/characters_anim_shot{n}.npz and then only interpolated,
so all public functions are cheap pure functions of the film time t.
Feet: footprints are planned along config.PROTAGONIST and stay locked; the body is solved on top of them.
"""
import os, json, hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
import config as cfg
from config import FLOOR_Y, T_RELEASE, T_IMPACT, T_BLACK, SHOTS, world_time
import characters as C
from characters import J, BI, NB, BIND, HAND, GRIP, UP_ARM, FOREARM, THIGH, SHIN, FOOT_Y, BALL_OFF, HEEL_OFF, N_SKIRT, FLAME_Y

HZ = 240; G = 9.81
GAIT = {2: dict(L=.55, on=.52, off=.68, w=.088, lift=.115, heel=30, lean=5.0),
        3: dict(L=.50, on=.52, off=.68, w=.088, lift=.105, heel=28, lean=4.0),
        4: dict(L=.75, on=.47, off=.63, w=.082, lift=.150, heel=36, lean=11.0),
        5: dict(L=.58, on=.50, off=.66, w=.086, lift=.120, heel=30, lean=7.0)}

# =================================================================================== small vector helpers (time first)
def nrm(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def Rx(a): a = np.radians(np.asarray(a, 'f8')); c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a); return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)
def Ry(a): a = np.radians(np.asarray(a, 'f8')); c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a); return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)
def Rz(a): a = np.radians(np.asarray(a, 'f8')); c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a); return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)
def Raxis(ax, a):
    """rotation about axis (…,3) by a degrees (…)"""
    ax = nrm(np.asarray(ax, 'f8')); a = np.radians(np.asarray(a, 'f8')); ax = np.broadcast_to(ax, a.shape + (3,)); K = np.zeros(a.shape + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -ax[..., 2], ax[..., 1], ax[..., 2], -ax[..., 0], -ax[..., 1], ax[..., 0]
    return np.eye(3) + np.sin(a)[..., None, None] * K + (1 - np.cos(a))[..., None, None] * (K @ K)
def mv(M, v): return np.einsum('...ij,...j->...i', M, np.asarray(v, 'f8'))
def smooth01(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def minjerk(x): x = np.clip(x, 0, 1); return x ** 3 * (10 - 15 * x + 6 * x * x)
def keys(tt, ks):
    """monotone cubic through (t, value...) keys, clamped outside"""
    k = np.array([[a if np.isscalar(a) else a for a in q] for q in ks], 'f8'); f = PchipInterpolator(k[:, 0], k[:, 1:]); v = f(np.clip(tt, k[0, 0], k[-1, 0])); return v[:, 0] if v.shape[1] == 1 else v
def gauss(x, sec): return gaussian_filter1d(x, sec * HZ, axis=0, mode='nearest')
def wander(t, seed, f=1.0):
    """slow deterministic drift in [-1,1]"""
    r = np.random.RandomState(cfg.SEED * 100 + seed); p = r.uniform(0, 6.28, 4); return (np.sin(6.283 * f * .37 * t + p[0]) + .6 * np.sin(6.283 * f * .83 * t + p[1]) + .4 * np.sin(6.283 * f * 1.61 * t + p[2]) + .25 * np.sin(6.283 * f * 2.9 * t + p[3])) / 2.25

# =================================================================================== breaths (film time) - also drive the chest
BREATHS = {2: [(6.35, 7.35), (9.05, 10.15)], 3: [(12.35, 13.35), (14.35, 14.95), (15.32, 17.12), (17.36, 17.72)],
           4: [(18.10, 18.55), (18.98, 19.42), (19.84, 20.26), (20.66, 21.06), (21.44, 21.84), (22.20, 22.58), (22.92, 23.30), (23.62, 23.96)],
           5: [(24.22, 24.62), (24.98, 25.36), (26.28, 29.9)]}           # (inhale start, exhale start); shot 3 and 5: held
def _breath_curve(tt, shot):
    ks = []
    B = BREATHS[shot]
    for i, (a, b) in enumerate(B):
        nx = B[i + 1][0] if i + 1 < len(B) else b + 1.6
        ks += [(a, 0.0), (min(b, a + .9 if shot != 4 else b), 1.0)]
        if b - a > 1.0: ks += [(b, .93)]
        ks += [(min(b + (.35 if shot == 4 else 1.0), nx - .02), .05)]
    ks = [(ks[0][0] - 1, 0.0)] + ks; k2 = [ks[0]]
    for k in ks[1:]:
        if k[0] > k2[-1][0] + .01: k2.append(k)
    return gauss(keys(tt, k2), .03)

# =================================================================================== footstep planner
def _root(shot, tt):
    p = cfg.PROTAGONIST[shot]; k = np.array(p['path']); f = PchipInterpolator(k[:, 0], k[:, 1:]); q = np.clip(tt, k[0, 0], k[-1, 0]); xz = f(q)
    h = np.array(p['heading'], 'f8'); return xz, keys(tt, [tuple(r) for r in h])
def _right(y): y = np.radians(y); return np.stack([np.cos(y), 0 * y, -np.sin(y)], -1)
def _fwd(y): y = np.radians(y); return np.stack([-np.sin(y), 0 * y, -np.cos(y)], -1)
def _plan(shot):
    """footprints: list of dict(foot 'L'|'R', on, off, p (x,z of the ankle), yaw), sorted; swing = gap between two prints of a foot"""
    g = GAIT[shot]; a, b = SHOTS[shot]; tt = np.arange(a - 1.0, b + 1.0, 1 / 480); xz, hd = _root(shot, tt); L = g['L']
    ds = np.r_[0, np.linalg.norm(np.diff(xz, axis=0), axis=1)]; s = np.cumsum(ds); v0 = max(ds[1] * 480, .4); v1 = max(ds[-1] * 480, 0)
    stop = {3: 15.3, 5: 25.0}.get(shot); r = np.random.RandomState(cfg.SEED + shot); se = np.interp(stop, tt, s) if stop else None
    def tof(q):
        if q < s[0]: return tt[0] + (q - s[0]) / v0
        lim = (se - .035) if stop else s[-1]
        if q > lim: return float(np.interp(lim, s, tt)) if stop else tt[-1] + (q - s[-1]) / max(v1, .4)
        return float(np.interp(q, s, tt))
    def xy(q):
        q0 = np.clip(q, s[0], s[-1]); p = np.array([np.interp(q0, s, xz[:, 0]), np.interp(q0, s, xz[:, 1])]); return p + np.array([0, -1.0]) * (q - q0)
    prints = []; first = 'L' if shot in (2, 5) else 'R'
    if stop: sk = [se + .055]; sk.append(sk[-1] - .40); 
    else: sk = [s[-1] + L]
    while sk[-1] > s[0] - 2 * L: sk.append(sk[-1] - L)
    sk = sk[::-1]; n = len(sk)
    for k, q in enumerate(sk):
        foot = 'LR'[(k + (first == 'R')) % 2]; j = r.uniform(-1, 1, 3); last = stop and k >= n - 1
        q = q + (0 if last else .022 * j[0]); on = tof(q - g['on'] * L); off = tof(q + g['off'] * L) if not last else 1e9
        side = -1 if foot == 'L' else 1; p = xy(q) + np.array([side * (g['w'] + .008 * j[1]), 0]); prints.append(dict(foot=foot, on=on, off=off, p=p, yaw=-side * (6 + 2.5 * j[2])))
    if stop:
        c = xy(se); o = prints[-1]; pv = prints[-2]; other = 'L' if o['foot'] == 'R' else 'R'; pv['off'] = min(pv['off'], stop - .22); sd = -1 if other == 'L' else 1
        prints.append(dict(foot=other, on=pv['off'] + .50, off=1e9, p=c + np.array([sd * .098, .035]), yaw=-sd * 8, small=1))
        turn = {3: [('L', 15.74, 16.06, 64), ('R', 16.08, 16.42, 112), ('L', 16.44, 16.80, 172), ('R', 16.84, 17.16, 168)],
                5: [('L', 25.36, 25.62, 60), ('R', 25.63, 25.89, 110), ('L', 25.90, 26.18, 164), ('R', 26.19, 26.45, 158)]}[shot]
        for foot, lift, on, yaw in turn:
            q = [p for p in prints if p['foot'] == foot][-1]; q['off'] = lift; sd = -1 if foot == 'L' else 1; by = yaw + sd * 6; rr = _right(float(by)); ff = _fwd(float(by))
            pos = c + sd * .100 * rr[[0, 2]] + (.045 if foot == 'R' else -.03) * ff[[0, 2]]; prints.append(dict(foot=foot, on=on, off=1e9, p=pos, yaw=yaw, small=1))
    prints.sort(key=lambda p: p['on']); return prints

def _feet(shot, tt, prints):
    """ankle position, yaw, pitch and load of both feet over time"""
    g = GAIT[shot]; n = len(tt); out = {}; ball = np.array([0, -FOOT_Y, -BALL_OFF]); heel = np.array([0, -FOOT_Y, HEEL_OFF])
    for foot in 'LR':
        ps = [p for p in prints if p['foot'] == foot]; A = np.zeros((n, 3)); yaw = np.zeros(n); pit = np.zeros(n); load = np.zeros(n)
        def stance(p, t, nxt):
            """pose while planted: heel strike roll-down, flat, heel-off around the ball. returns ankle, pitch"""
            sm = p.get('small'); dur = min(p['off'], 1e8) - p['on']; pa = np.zeros_like(t); base = np.array([p['p'][0], FLOOR_Y + FOOT_Y, p['p'][1]])
            roll = min(.13, dur * .25); tl = (t - p['on']) / roll; toe = (3 if sm else 9) * (1 - smooth01(tl)); R0 = Ry(np.full_like(t, p['yaw']))
            a1 = base + mv(R0, heel - mv(Rx(toe), heel))
            if p['off'] < 1e8:
                hn = nxt.get('small') if nxt else False; h = (g['heel'] if not hn else 16); w = min(.30 * dur, .26); u = (t - (p['off'] - w)) / w; ho = -h * np.clip(u, 0, 1) ** 1.8
            else: ho = pa
            a2 = mv(R0, ball - mv(Rx(ho), ball)); return a1 + a2, toe + ho
        for i, p in enumerate(ps):
            nx = ps[i + 1] if i + 1 < len(ps) else None; m = (tt >= p['on']) & (tt < p['off'])
            if i == 0: m |= tt < p['on']
            if m.any(): A[m], pit[m] = stance(p, np.maximum(tt[m], p['on']), nx); yaw[m] = p['yaw']
            ramp = .16 if shot != 4 else .11; load[m] = np.minimum(smooth01((tt[m] - p['on']) / ramp + .1), smooth01((p['off'] - tt[m]) / ramp + .05))
            if nx is not None:
                m = (tt >= p['off']) & (tt < nx['on'])
                if m.any():
                    u = (tt[m] - p['off']) / (nx['on'] - p['off']); a0, p0 = stance(p, np.array([p['off'] - 1e-4]), nx); a1, p1 = stance(nx, np.array([nx['on']]), None)
                    sm = nx.get('small'); e = .72 * minjerk(u) + .28 * smooth01(u); lift = (g['lift'] if not sm else .055)
                    # wading: the knee pulls the boot up first, then pushes it forward through the water
                    q = a0 + (a1 - a0) * e[:, None]; up = np.sin(np.pi * np.clip(u, 0, 1) ** .80) ** 1.35; q[:, 1] += lift * up
                    if sm: mid = (p['p'] + nx['p']) / 2; 
                    A[m] = q; yaw[m] = p['yaw'] + (nx['yaw'] - p['yaw']) * smooth01(u)
                    pit[m] = p0 + (p1 - p0) * smooth01(u * 1.15) - (0 if sm else 9) * np.sin(np.pi * np.clip(u * 1.7, 0, 1))
        out[foot] = dict(A=A, yaw=yaw, pitch=pit, load=load)
    return out

# =================================================================================== limb frames
def _frame(d, n):
    """orthonormal frame with columns (n', d, n'xd) from a direction and a bend-plane normal"""
    d = nrm(np.asarray(d, 'f8')); n = np.asarray(n, 'f8'); n = nrm(n - d * np.sum(n * d, -1, keepdims=True)); return np.stack([n, d, np.cross(n, d)], -1)
def _ik(a, c, l1, l2, pole, soft=0.0):
    v = c - a; d = np.linalg.norm(v, axis=-1, keepdims=True); u = v / (d + 1e-12); D = np.clip(d, abs(l1 - l2) + 1e-4, (l1 + l2) * .9998)
    if soft: k = l1 + l2; r = d / k; D = np.where(r > 1 - 2 * soft, k * (1 - 2 * soft + 1.6 * soft * np.tanh((r - 1 + 2 * soft) / (1.6 * soft))), D)      # eases into extension, never locks
    x = (l1 * l1 - l2 * l2 + D * D) / (2 * D); h = np.sqrt(np.maximum(l1 * l1 - x * x, 1e-10)); n = nrm(pole - u * np.sum(pole * u, -1, keepdims=True))
    return a + u * x + n * h, a + u * D, np.maximum(d - (l1 + l2), 0)[..., 0]

# =================================================================================== performance keys per shot
#   head: world yaw / pitch(+up) / roll,  lamp: pivot offset right / height above floor / forward in the chest-yaw frame, hand pitch
def _acting(shot, tt, hd):
    z = np.zeros_like(tt)
    if shot == 2:
        head = keys(tt, [(5, 0, -4, 0), (6.2, 3, -4, 0), (7.1, 13, -1, 2), (8.0, 9, 4, 1), (9.0, -6, 1, -1), (9.8, -15, -3, -2), (10.7, -9, 3, -1), (11.6, 4, 7, 1), (12.6, 8, 5, 1)])
        lamp = keys(tt, [(5, .420, 1.125, .30), (7.4, .435, 1.140, .31), (9.6, .405, 1.120, .32), (11.2, .425, 1.145, .31), (13, .42, 1.14, .31)]); hp = keys(tt, [(5, -4), (13, -2)]); hw = z - 24
        left = keys(tt, [(5, -.33, .93, .10), (9, -.35, .96, .14), (13, -.34, .95, .12)]); clav = keys(tt, [(5, .010, .008), (13, .012, .01)]); lean = z + GAIT[2]['lean']; chest = head[:, 0] * .22
    elif shot == 3:
        head = keys(tt, [(11, 0, 2, 0), (12.3, 5, 3, 1), (13.0, 12, 0, 2), (13.7, 2, 2, 0), (14.3, -12, 1, -2), (14.85, -8, 3, -1), (15.12, -6, 1, -4), (15.30, -5, 0, -5), (15.62, 44, 0, -3), (15.95, 88, 1, -1), (16.35, 142, 1, 1), (16.72, 176, 0, 1), (17.05, 184, -1, 0), (17.5, 181, 1, -1), (18.2, 172, 0, -1)])
        lamp = keys(tt, [(11, .420, 1.125, .30), (15.4, .415, 1.125, .30), (15.9, .40, 1.15, .30), (16.6, .37, 1.19, .36), (17.0, .36, 1.215, .38), (18.2, .36, 1.205, .38)]); hp = keys(tt, [(11, -4), (15.5, -4), (17.0, 4), (18, 3)]); hw = keys(tt, [(11, -24), (15.5, -24), (17, -12), (18.2, -12)])
        left = keys(tt, [(11, -.33, .93, .10), (15.2, -.33, .93, .10), (15.9, -.37, 1.00, .16), (16.7, -.33, 1.03, .22), (18, -.31, 1.02, .22)]); clav = keys(tt, [(11, .010, .008), (15.3, .02, .01), (17, .032, .012), (18.2, .034, .012)])
        lean = keys(tt, [(11, 4), (14.5, 4), (15.3, 1.0), (16.2, 3), (17.1, 3.5), (18, 4.5)]); lead = np.interp(tt + .17, tt, hd); chest = (lead - hd) + .16 * np.clip(head[:, 0] - lead, -70, 70)
    elif shot == 4:
        # the glances after 20.5 only go right / right-behind: the figure on the left has to be missed
        head = keys(tt, [(17, 0, -6, 0), (18.3, 4, -5, 1), (18.85, 13, -5, 2), (19.3, 3, -9, 0), (19.85, -20, -4, -3), (20.3, -27, -2, -3), (20.7, -9, -8, -1), (21.05, -6, -8, 0), (21.5, -42, -2, -4), (21.85, -64, 0, -5), (22.2, -60, -1, -4), (22.55, -15, -7, -1), (22.85, -8, -9, 0), (23.2, -34, -3, -3), (23.5, -38, -2, -3), (23.8, -12, -6, -1), (24.1, -8, -6, 0), (25, -4, -4, 0)])
        lamp = keys(tt, [(17, .41, 1.10, .32), (18.9, .42, 1.115, .31), (20.2, .40, 1.10, .34), (21.8, .45, 1.135, .28), (23, .41, 1.11, .33), (25, .41, 1.11, .33)]); hp = keys(tt, [(17, -2), (25, -2)]); hw = z - 22
        left = keys(tt, [(17, -.34, 1.00, .15), (20, -.36, 1.05, .18), (22, -.33, 1.10, .22), (25, -.34, 1.06, .2)]); clav = z[:, None] + np.array([[.030, .014]]); lean = z + GAIT[4]['lean']; chest = head[:, 0] * .22
    else:
        head = keys(tt, [(23, 0, -2, 0), (24.3, 4, 3, 1), (24.75, -3, 5, 0), (25.05, -2, 2, -3), (25.22, 0, 0, -4), (25.48, 46, 0, -3), (25.74, 96, 4, 0), (26.0, 144, 10, 2), (26.22, 168, 18, 3), (26.45, 174, 30, 4), (26.62, 175, 34, 5), (26.75, 175, 34.5, 5)])
        # lifted between them and the thing, then the arm gives way a little; release height gives exactly 0.484 s of free fall
        lamp = keys(tt, [(23, .42, 1.12, .30), (25.1, .41, 1.13, .30), (25.5, .39, 1.20, .30), (25.85, .33, 1.46, .36), (26.15, .285, 1.79, .355), (26.35, .275, LAMP_TOP, .360), (26.50, .275, LAMP_TOP - .006, .360), (26.68, .275, LAMP_REL + .003, .360), (26.78, .275, LAMP_REL, .360)])
        hp = keys(tt, [(23, -4), (25.4, 0), (26.1, 24), (26.35, 30), (26.7, 24)]); hw = keys(tt, [(23, -24), (25.4, -20), (26.2, 4), (26.7, 4)])
        left = keys(tt, [(23, -.33, .96, .12), (25.2, -.34, .98, .12), (25.8, -.36, 1.05, .20), (26.25, -.30, 1.14, .27), (26.5, -.265, 1.17, .28), (26.72, -.262, 1.172, .278)])
        clav = keys(tt, [(23, .014, .01), (25.2, .022, .01), (26.1, .050, .02), (26.45, .062, .028), (26.72, .060, .028)]); lean = keys(tt, [(23, 7), (24.6, 4), (25.1, 1.5), (25.7, 3), (26.2, 0), (26.5, -4.5), (26.72, -5)])
        lead = np.interp(tt + .15, tt, hd); chest = (lead - hd) + .14 * np.clip(head[:, 0] - lead, -70, 70) + keys(tt, [(25.8, 0), (26.4, 13), (26.72, 13)])
    return dict(head=head, lamp=lamp, hw=hw, hp=hp, left=left, clav=clav, lean=lean, chest=chest)

FALL_W = float(world_time(T_IMPACT) - world_time(T_RELEASE))            # 0.484 s of world time
TUMBLE = np.array([26.0, 9.0])                                         # deg/s (world) pitch / roll of the falling lantern
def _low_point():
    """lowest point of the tumbled lantern relative to its centre of mass path"""
    a = TUMBLE * FALL_W; b = np.radians(np.arange(0, 360, 10)); rim = np.stack([.060 * np.cos(b), np.full(36, -.305), .060 * np.sin(b)], 1); com = np.array([0, COM_Y, 0]); return com[1] + ((Rx(a[0]) @ Rz(a[1]) @ (rim - com).T)[1]).min()
COM_Y = -.215
LAMP_REL = .5 * G * FALL_W ** 2 - _low_point() - FLOOR_Y                # pivot height above the FLOOR at release
LAMP_TOP = LAMP_REL + .055

# =================================================================================== bake one shot
def _bake(shot):
    a, b = SHOTS[shot]; tt = np.arange(a - .8, b + .30, 1 / HZ); n = len(tt); g = GAIT[shot]
    tc = tt.copy()
    if shot == 5: m = tt > 26.56; tc[m] = 26.56 + .12 * np.tanh((tt[m] - 26.56) / .12)          # everything alive stops dead
    prints = _plan(shot); feet = _feet(shot, tt, prints); xz, hd = _root(shot, tt); act = _acting(shot, tt, hd); br = _breath_curve(tc, shot)
    root = np.stack([xz[:, 0], np.full(n, FLOOR_Y), xz[:, 1]], 1); RH = Ry(hd); fw = _fwd(hd); rt = _right(hd)
    lL, lR = feet['L']['load'], feet['R']['load']; sm = lL + lR + 1e-3; lL, lR = gauss(lL / sm, .045), gauss(lR / sm, .045)
    fL = np.sum((feet['L']['A'] - root) * fw, -1); fR = np.sum((feet['R']['A'] - root) * fw, -1); sL = np.sum((feet['L']['A'] - root) * rt, -1); sR = np.sum((feet['R']['A'] - root) * rt, -1)
    turning = np.clip(np.abs(np.gradient(hd, tt)) / 60, 0, 1); turning = gauss(turning, .08); stride = gauss(np.clip(fL - fR, -.9, .9), .02) * (1 - turning)
    speed = gauss(np.linalg.norm(np.gradient(xz, tt, axis=0), axis=1), .05); walk = np.clip(speed / .5, 0, 1)
    # --- pelvis
    lat = gauss(np.clip(lL * sL + lR * sR, -.12, .12), .05) * .42; along = gauss(lL * fL + lR * fR, .06) * .05
    pel = root + rt * lat[:, None] + fw * (along + .006 * wander(tc, 1))[:, None]
    p_yaw = -10.5 * stride; p_roll = -3.2 * gauss(lL - lR, .03) * (.35 + .65 * walk); lean = act['lean']; p_pit = -.30 * lean + (0 if shot != 5 else 0)
    RP = RH @ Ry(p_yaw) @ Rx(p_pit) @ Rz(p_roll)
    hipoff = {s: mv(RP, J['thigh_' + s] - J['pelvis']) for s in 'LR'}; lim = np.full(n, .955 - .014 + FLOOR_Y)
    for s in 'LR':
        h = pel + hipoff[s]; dh = np.linalg.norm((feet[s]['A'] - h)[:, [0, 2]], axis=1); mx = (THIGH + SHIN) * .988
        lim = np.minimum(lim, feet[s]['A'][:, 1] + np.sqrt(np.maximum(mx * mx - dh * dh, .3)) - hipoff[s][:, 1])
    y = gauss(minimum_filter1d(lim, int(.075 * HZ) | 1), .035); pel[:, 1] = y - .012 * walk - .020 * (shot == 4) - .016 * turning + .002 * br
    # --- trunk
    chest_yaw = act['chest'] + 6.5 * stride + 1.2 * wander(tc, 2); c_pit = -lean + 1.6 * br + .8 * wander(tc, 3); c_roll = -.55 * p_roll + 1.0 * wander(tc, 4)
    R3 = {}
    for k, w in (('spine1', .30), ('spine2', .66), ('spine3', 1.0)): R3[k] = RH @ Ry(p_yaw + (chest_yaw - p_yaw) * w) @ Rx(p_pit + (c_pit - p_pit) * w) @ Rz(p_roll + (c_roll - p_roll) * w)
    hy = act['head'][:, 0] + 1.5 * wander(tc, 5); hp = act['head'][:, 1] + 1.0 * wander(tc, 6) - 1.0 * br; hr = act['head'][:, 2] + .8 * wander(tc, 7)
    cw = hd + chest_yaw; hy = cw + np.clip(hy - cw, -72, 72); Rh = Ry(hy) @ Rx(hp) @ Rz(hr); Rn = Ry(cw + (hy - cw) * .45) @ Rx(c_pit + (hp - c_pit) * .45) @ Rz(c_roll + (hr - c_roll) * .5)
    pos = {'pelvis': pel}; rot = {'pelvis': RP}
    def child(name, parent, Rw): pos[name] = pos[parent] + mv(rot[parent], J[name] - J[parent]); rot[name] = Rw
    child('spine1', 'pelvis', R3['spine1']); child('spine2', 'spine1', R3['spine2']); child('spine3', 'spine2', R3['spine3']); child('neck', 'spine3', Rn); child('head', 'neck', Rh)
    # --- clavicles (lift, forward in metres at the shoulder)
    for s, sx in (('L', -1), ('R', 1)):
        up = act['clav'][:, 0] * (1 if s == 'R' else .75) + .007 * br; fo = act['clav'][:, 1]; child('clav_' + s, 'spine3', rot['spine3'] @ Rz(sx * np.degrees(up / .155)) @ Ry(sx * np.degrees(fo / .155)))
        pos['uparm_' + s] = pos['clav_' + s] + mv(rot['clav_' + s], J['uparm_' + s] - J['clav_' + s])
    # --- right arm: the lantern hand. Carried in a stabilised frame (the arm absorbs most of the bob)
    aw = gauss(cw, .05); RA = Ry(aw); steady = root + rt * gauss(lat, .10)[:, None] * .8; bob = pel[:, 1] - gauss(pel[:, 1], .5)
    of = act['lamp'].copy(); live = np.where(tt < 26.4, 1, np.exp(-((tt - 26.4) / .12) ** 2)) if shot == 5 else np.ones(n)
    off = np.stack([of[:, 0] + .006 * wander(tc, 8) * live, of[:, 1] + (.55 * bob + .006 * wander(tc, 9) + .003 * br) * live, -(of[:, 2] + .012 * stride * live + .006 * wander(tc, 10) * live)], 1)
    if shot in (4, 5): tr = (1 if shot == 4 else keys(tt, [(24, .2), (25.4, .6), (26.3, 1.4), (26.55, .8), (26.68, 0), (27, 0)])) * np.ones(n); off += (.0016 * tr)[:, None] * np.stack([wander(tt, 11, 6), wander(tt, 12, 6), wander(tt, 13, 6)], 1)
    grip = steady + mv(RA, off)
    hyaw = aw + act['hw']; Rhand = Ry(hyaw) @ Rx(act['hp']) @ Rz(np.full(n, -6.0)); HF = Rhand @ np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], 'f8').T   # columns: thumb side, fingers, palm in the yaw frame
    hb = HAND['R']; Rhw = HF @ hb.T; wrist = grip - mv(HF, GRIP)
    # --- left hand
    lo = act['left'].copy(); sw = -stride; lo[:, 2] += (.17 if shot == 4 else .10) * sw + .01 * wander(tc, 14); lo[:, 1] += .35 * bob + .03 * np.abs(sw) * (shot == 4) + .008 * wander(tc, 15); lo[:, 0] += .012 * wander(tc, 16)
    lw = root + rt * lat[:, None] + mv(Ry(cw), np.stack([lo[:, 0], lo[:, 1], -lo[:, 2]], 1)); over = {}
    for s, tgt, pole in (('R', wrist, (.26, -1.0, .62)), ('L', lw, (-.42, -.55, .85))):
        sh = pos['uparm_' + s]; e, w, ov = _ik(sh, tgt, UP_ARM, FOREARM, mv(rot['spine3'], np.array(pole)), .045); over[s] = ov.max(); U, F = nrm(e - sh), nrm(w - e); nb = np.cross(C.DIR_UPARM[s], C.DIR_FORE[s]); nw = np.cross(U, F)
        rot['uparm_' + s] = _frame(U, nw) @ _frame(C.DIR_UPARM[s], nb).T; pos['forearm_' + s] = e; rot['forearm_' + s] = _frame(F, nw) @ _frame(C.DIR_FORE[s], nb).T; pos['hand_' + s] = w
    rot['hand_R'] = Rhw; fx = C.unit(np.cross(HAND['L'][:, 1], HAND['L'][:, 2])); rot['hand_L'] = rot['forearm_L'] @ Raxis(fx, 10 + 5 * wander(tc, 17) - (keys(tt, [(25.2, 0), (26.2, 34), (26.7, 36)]) if shot == 5 else 0))
    # --- fingers
    if shot == 5:
        wt = world_time(tt) - world_time(T_RELEASE); op = smooth01((wt + .020) / .085); hold = 1 - op
        relax = keys(tt, [(25.0, 1), (26.2, .1), (26.6, .0)])
    else: hold = np.ones(n); op = np.zeros(n); relax = np.ones(n) * (.55 if shot == 4 else .8)
    F1 = {'R': 45 * hold - 12 * op, 'L': 4 + 14 * relax - 18 * (1 - relax) + 4 * wander(tc, 18)}; F2 = {'R': 62 * hold - 14 * op, 'L': 22 * relax + 6 * (1 - relax) + 4 * wander(tc, 19)}
    for s in 'LR':
        ax = C.unit(np.cross(HAND[s][:, 1], HAND[s][:, 2]))
        for k, (gname, extra) in enumerate((('index', -5), ('fing', 3))):
            splay = Raxis(HAND[s][:, 2] * (1 if s == 'R' else -1), (6 if gname == 'index' else -2) * (op if s == 'R' else (1 - relax)))
            child(f'{gname}1_{s}', 'hand_' + s, rot['hand_' + s] @ splay @ Raxis(ax, F1[s] + extra)); child(f'{gname}2_{s}', f'{gname}1_{s}', rot[f'{gname}1_{s}'] @ Raxis(ax, F2[s]))
        close = hold if s == 'R' else .25 * relax; tx = HAND[s][:, 1] * (-1 if s == 'R' else 1); child('thumb_' + s, 'hand_' + s, rot['hand_' + s] @ Raxis(tx, 62 * close - 10 * (1 - close)) @ Raxis(ax, 12 * close))
    # --- legs
    slip = 0
    for s in 'LR':
        f = feet[s]; hip = pel + hipoff[s]; Ry_f = Ry(f['yaw']); tw = np.where(np.abs(f['yaw'] - hd - p_yaw) < 180, f['yaw'], hd); pole = nrm(_fwd(hd + p_yaw) + .9 * _fwd(tw)); k, an, ov = _ik(hip, f['A'], THIGH, SHIN, pole); slip = max(slip, ov.max())
        pb = np.array([0, 0, -1.0]); nb = np.cross(J['shin_' + s] - J['thigh_' + s], pb); U, F = nrm(k - hip), nrm(an - k)
        pos['thigh_' + s] = hip; rot['thigh_' + s] = _frame(U, np.cross(U, pole)) @ _frame(J['shin_' + s] - J['thigh_' + s], nb).T; pos['shin_' + s] = k
        nb2 = np.cross(J['foot_' + s] - J['shin_' + s], pb); rot['shin_' + s] = _frame(F, np.cross(F, pole)) @ _frame(J['foot_' + s] - J['shin_' + s], nb2).T; pos['foot_' + s] = an; rot['foot_' + s] = Ry_f @ Rx(f['pitch'])
    # --- coat skirt: damped panels pushed by the legs, twist lag on turns
    az = np.arange(N_SKIRT) * 2 * np.pi / N_SKIRT; O = np.stack([np.sin(az), 0 * az, -np.cos(az)], 1); IP = np.swapaxes(RP, 1, 2); need = np.full((n, N_SKIRT), -.13)
    for s in 'LR':
        for (p0, p1, fr, rad) in (('thigh_', 'shin_', .45, .080), ('thigh_', 'shin_', .72, .074), ('thigh_', 'shin_', 1.0, .072), ('shin_', 'foot_', .16, .072), ('shin_', 'foot_', .32, .070)):
            q = mv(IP, pos[p0 + s] + (pos[p1 + s] - pos[p0 + s]) * fr - pel) + J['pelvis']; lev = np.maximum(C.SKIRT_PIVOT_Y - q[:, 1], .12); live2 = smooth01((q[:, 1] - .44) / .08)
            ra = np.interp(q[:, 1], C._Y, C._A); rb = np.interp(q[:, 1], C._Y, C._B); rho = np.hypot(q[:, 0], q[:, 2]); psi = np.arctan2(q[:, 0], -q[:, 2])
            for j in range(N_SKIRT):
                rin = 1 / np.sqrt((np.sin(az[j]) / ra) ** 2 + (np.cos(az[j]) / rb) ** 2) - .040; cs = np.cos(psi - az[j]); ext = rho * cs + rad * np.clip(cs + .5, 0, 1); need[:, j] = np.maximum(need[:, j], np.arctan2(np.where(cs > .1, ext - rin, -.2), lev) * live2 + (1 - live2) * -.13)
    need = np.maximum(need, .55 * np.maximum(np.roll(need, 1, 1), np.roll(need, -1, 1)) - .01); need = gauss(need, .012)
    acc = gauss(np.gradient(np.gradient(pel, tt, axis=0), tt, axis=0), .02); aloc = np.clip(mv(IP, acc), -6, 6); yw = np.unwrap(np.radians(hd + p_yaw)); ya = np.gradient(np.gradient(gauss(yw, .02), tt), tt)
    th = np.zeros((n, N_SKIRT)); w = np.zeros(N_SKIRT); x = np.maximum(need[0], 0.0); tws = np.zeros(n); ps = 0.0; pw = 0.0; h = 1 / HZ
    for i in range(n):
        if shot == 5 and tt[i] > 26.70: th[i:] = th[i - 1]; tws[i:] = tws[i - 1]; break
        lap = np.roll(x, 1) + np.roll(x, -1) - 2 * x; f = -34 * (x - .015) - 6.5 * w + 22 * lap - (O @ aloc[i]) / .55; w = w + f * h; x = x + w * h; lo_ = need[i]; hit = x < lo_; w = np.where(hit, np.maximum(w, (lo_ - x) / .02), w); x = np.maximum(x, lo_)
        pf = -30 * ps - 5.0 * pw - .75 * ya[i]; pw += pf * h; ps = np.clip(ps + pw * h, -.42, .42); th[i] = x; tws[i] = ps
    th = gauss(th, .010); tws_d = np.degrees(gauss(tws, .015)); RT = Ry(tws_d)
    for j in range(N_SKIRT):
        axj = np.cross((0, -1, 0), O[j]); pos[f'skirt{j}'] = pel + mv(RP @ RT, J[f'skirt{j}'] - J['pelvis']); rot[f'skirt{j}'] = RP @ RT @ Raxis(axj, np.degrees(th[:, j]))
    # --- skinning matrices
    M = np.zeros((n, NB, 4, 4), 'f8'); M[:, :, 3, 3] = 1
    for bname, i in BI.items(): M[:, i, :3, :3] = rot[bname]; M[:, i, :3, 3] = pos[bname] - mv(rot[bname], BIND[i])
    # --- lantern: spherical pendulum on the measured grip path
    piv = pos['hand_R'] + mv(HF, GRIP); LM, swing = _pendulum(tt, piv, hyaw, shot)
    leg = _leg_water(tt, pos)
    info = dict(slip=slip, over=max(over.values()), overR=over['R'], overL=over['L'])
    return dict(tt=tt, M=M.astype('f4'), LM=LM, swing=swing, legs=leg, piv=piv, info=json.dumps({k: float(v) for k, v in info.items()}),
                feetA=np.stack([feet['L']['A'], feet['R']['A']], 1), feetP=np.stack([feet['L']['pitch'], feet['R']['pitch']], 1), feetY=np.stack([feet['L']['yaw'], feet['R']['yaw']], 1), skirt=th, twist=tws_d)

def _leg_water(tt, pos):
    out = np.zeros((len(tt), 2, 5))                                     # x, z, vx, vz, foot y
    for i, s in enumerate('LR'):
        H, K, A = pos['thigh_' + s], pos['shin_' + s], pos['foot_' + s]; u = K[:, 1] > 0; a = np.where(u[:, None], K, H); c = np.where(u[:, None], A, K); f = np.clip(a[:, 1] / np.maximum(a[:, 1] - c[:, 1], 1e-4), 0, 1); p = a + (c - a) * f[:, None]
        out[:, i, 0], out[:, i, 1] = p[:, 0], p[:, 2]; v = gauss(np.gradient(p, tt, axis=0), .008); out[:, i, 2], out[:, i, 3] = v[:, 0], v[:, 2]; out[:, i, 4] = A[:, 1] - FOOT_Y
    return out

def _tilt(d):
    """rotation taking (0,-1,0) to the unit direction d with no twist"""
    a = np.array([0, -1.0, 0]); v = np.cross(a, d); c = np.sum(a * d, -1); K = np.zeros(d.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -v[..., 2], v[..., 1], v[..., 2], -v[..., 0], -v[..., 1], v[..., 0]
    return np.eye(3) + K + (K @ K) / (1 + c)[..., None, None]
def _pendulum(tt, piv, yaw, shot):
    sub = 4; h = 1 / (HZ * sub); L = .185; n = len(tt); f = PchipInterpolator(tt, gauss(piv, .012)); ts = np.arange(n * sub) * h + tt[0]; P = f(np.minimum(ts, tt[-1])); d = np.array([0, -1.0, 0]); w = np.zeros(3); D = np.zeros((n, 3)); acc = np.gradient(np.gradient(P, h, axis=0), h, axis=0)
    zeta = np.full(n, 1.5)                                               # viscous damping 1/s (grip friction)
    if shot == 5: zeta = np.interp(tt, [25, 26.45, 26.65, 26.8], [2.0, 3.0, 10, 40])
    for i in range(n * sub):
        g = np.array([0, -G, 0]) - acc[i]; al = np.cross(d, g) / L - zeta[i // sub] * w; w = w + al * h; w -= d * (w @ d); d = d + np.cross(w, d) * h; d /= np.linalg.norm(d)
        if i % sub == 0: D[i // sub] = d
    LM = np.tile(np.eye(4), (n, 1, 1)); LM[:, :3, :3] = _tilt(D) @ Ry(yaw); LM[:, :3, 3] = piv; return LM, D

# =================================================================================== cache + public API
_B = {}
def _key():
    h = hashlib.md5(); 
    for f in ('animation.py', 'config.py'): h.update(open(os.path.join(cfg.ROOT, f), 'rb').read())
    h.update(BIND.tobytes()); return h.hexdigest()[:12]
def _data(shot):
    if shot not in _B:
        path = os.path.join(cfg.CACHE, f'characters_anim_shot{shot}.npz'); k = _key(); d = None
        if os.path.exists(path):
            try:
                z = np.load(path); d = {q: z[q] for q in z.files} if str(z['key']) == k else None
            except Exception: d = None
        if d is None:
            d = _bake(shot); d['key'] = k; tmp = path + f'.{os.getpid()}.npz'; np.savez(tmp, **d); os.replace(tmp, path)
        _B[shot] = d
    return _B[shot]
def _at(d, name, t):
    x = (t - d['tt'][0]) * HZ; i = int(np.clip(np.floor(x), 0, len(d['tt']) - 2)); f = float(np.clip(x - i, 0, 1)); a = d[name]; return a[i] * (1 - f) + a[i + 1] * f

def protagonist(t):
    s = cfg.shot_of(t); return None if s == 1 else _at(_data(s), 'M', t).astype('f4')
def _bone(t, name):
    M = protagonist(t); return None if M is None else M[BI[name]]
def mouth(t):
    M = _bone(t, 'head')
    if M is None: return None
    return M[:3, :3] @ C.MOUTH + M[:3, 3], -M[:3, 2].copy()
def legs(t):
    s = cfg.shot_of(t)
    if s == 1: return []
    q = _at(_data(s), 'legs', t); return [dict(foot='LR'[i], x=float(v[0]), z=float(v[1]), r=.066, vx=float(v[2]), vz=float(v[3]), y_foot=float(v[4])) for i, v in enumerate(q)]
def entity(t):
    for e in cfg.ENTITY.values():
        a, b = e['window']
        if a <= t < b or (b == cfg.DURATION and t == b):
            M = np.eye(4); M[:3, :3] = Ry(e['yaw']); M[:3, 3] = e['pos']; return dict(pose=e['pose'], M=M.astype('f4'))
    return None

def _release_state():
    d = _data(5); M = _at(d, 'LM', T_RELEASE); M = np.array(M); u, _, v = np.linalg.svd(M[:3, :3]); M[:3, :3] = u @ v; return M
def _fall(t):
    """lantern after it left the hand: ballistic in world time, then plunge, bob, list and sink"""
    M0 = _release_state(); w = float(world_time(t) - world_time(T_RELEASE)); wi = FALL_W; com = np.array([0, COM_Y, 0]); q = min(w, wi); c0 = M0[:3, :3] @ com + M0[:3, 3]; drift = np.array([-.045, 0, .075])
    c = c0 + drift * q + np.array([0, -.5 * G * q * q, 0]); an = TUMBLE * q; y0 = c[1]
    if w > wi:
        u = w - wi; v = G * wi; c = c + drift * .3 * (1 - np.exp(-u / .08)) / .3 * .08
        # hydrodynamic drag stops it within ~20 cm, buoyancy of the empty globe brings it back, then it lists and takes on water
        y = y0 - v * .046 * (1 - np.exp(-u / .046)); yb = -.075 - .045 * u - .02 * np.exp(-u / .5) * np.cos(6.5 * u); k = smooth01(np.asarray((u - .05) / .42)); c[1] = y * (1 - k) + yb * k
        an = an + np.array([1.0, .45]) * 52 * (1 - np.exp(-u / .38)) + np.array([6, -4]) * np.sin(7 * u) * np.exp(-u / .6) * (1 - np.exp(-u / .1))
    M = np.eye(4); yw = np.degrees(np.arctan2(M0[0, 2], M0[2, 2])); M[:3, :3] = M0[:3, :3] @ Rx(an[0]) @ Rz(an[1]); M[:3, 3] = c - M[:3, :3] @ com; return M
def _flick(t):
    s = sum(a * np.sin(6.2832 * f * t + p) for a, f, p in ((.040, 1.7, .3), (.035, 3.1, 1.9), (.030, 5.3, .7), (.022, 8.9, 4.1), (.014, 13.7, 2.2))); return s * (1 + .5 * np.sin(6.2832 * .43 * t + 1))
#   (time, depth, half width): nervous gutters; dips when the figure is there
_GUTTER = [(8.62, .16, .07), (13.10, .20, .16), (14.95, .28, .10), (15.40, .34, .14), (15.86, .48, .07), (16.05, .30, .10), (17.35, .18, .10), (18.72, .22, .08), (19.42, .30, .09), (20.30, .22, .07), (20.52, .42, .11), (20.80, .26, .07), (21.7, .20, .08), (22.38, .30, .09),
           (23.12, .34, .08), (23.72, .40, .09), (24.02, .22, .12), (24.60, .26, .08), (25.12, .42, .10), (25.62, .30, .08), (26.02, .38, .07), (26.24, .52, .09), (26.60, .18, .06)]
def flame_intensity(t):
    """~1 with multi-frequency flicker, gutters, choke after the impact; exactly 0 from T_BLACK on"""
    t = float(t)
    if t >= T_BLACK: return 0.0
    v = 1 + _flick(t) * (1.0 if t < 18 else 1.5)
    for c, d, w in _GUTTER: v *= 1 - d * np.exp(-((t - c) / w) ** 2)
    if t > T_RELEASE: v *= 1 + .10 * np.sin(6.2832 * 6.1 * (t - T_RELEASE)) - .22 * smooth01(np.asarray((t - T_RELEASE) / .8))            # air rushes past the globe
    if t > T_IMPACT:
        u = t - T_IMPACT; env = np.interp(u, [0, .03, .07, .12, .17, .24, .30, .37, .42, .47], [1.25, .30, .85, .15, .60, .10, .34, .05, .02, 0]); v *= env * (1 + .35 * np.sin(6.2832 * 23 * u) * np.sin(6.2832 * 9.1 * u + 1))
    return float(max(v, 0.0))
def lantern(t):
    s = cfg.shot_of(t)
    if s == 1: return None
    if s == 5 and t > T_RELEASE: M = _fall(t)
    else:
        M = np.array(_at(_data(s), 'LM', t), 'f8'); u, _, v = np.linalg.svd(M[:3, :3]); M[:3, :3] = u @ v
    return dict(M=M.astype('f4'), flame=(M @ np.array([0, FLAME_Y, 0, 1]))[:3].astype('f4'), intensity=flame_intensity(t), visible=bool(t < T_BLACK))

# =================================================================================== events
def events():
    ev = []; add = lambda t, type, x, z, st, **k: ev.append(dict(t=round(float(t), 4), type=type, x=round(float(x), 4), z=round(float(z), 4), strength=round(float(np.clip(st, 0, 1)), 3), **k))
    for s in (2, 3, 4, 5):
        a, b = SHOTS[s]; d = _data(s); base = {2: .42, 3: .40, 4: .85, 5: .60}[s]; r = np.random.RandomState(cfg.SEED * 3 + s); M = lambda t: _at(d, 'M', t)
        def at(t): q = M(t)[BI['pelvis']]; p = q[:3, :3] @ J['pelvis'] + q[:3, 3]; return p[0], p[2]
        for p in _plan(s):
            sm = .62 if p.get('small') else 1
            if a <= p['on'] < b: add(p['on'], 'footstep', *p['p'], base * sm * r.uniform(.85, 1.15), foot=p['foot'])
            if a <= p['off'] < b: add(p['off'], 'footlift', *p['p'], base * sm * r.uniform(.6, .85), foot=p['foot'])
            if a <= p['on'] < b and r.rand() < .8: add(p['on'] - .12, 'cloth', *at(p['on']), base * .55 * r.uniform(.6, 1))
        for i, (x, y) in enumerate(BREATHS[s]):
            st = {2: .35, 3: .45, 4: .75, 5: .6}[s]; m = lambda t: (lambda q: (q[:3, :3] @ C.MOUTH + q[:3, 3])[[0, 2]])(M(min(t, b))[BI['head']])
            gasp = (s == 5 and i == 2) or (s == 3 and i == 2); add(x, 'gasp' if gasp else 'breath_in', *m(x), (.95 if s == 5 else .55) if gasp else st * .8)
            if y < min(b, T_BLACK): add(y, 'breath_out', *m(y), st if s != 3 or i != 2 else .8)
        D = d['swing']; tt = d['tt']; ang = np.degrees(np.arccos(np.clip(-D[:, 1], -1, 1))); la = _at_all(d, 'LM')[:, :3, 3]; lastt = -9
        for i in range(2, len(tt) - 2):
            if a <= tt[i] < min(b, T_RELEASE) and ang[i] > ang[i - 1] and ang[i] >= ang[i + 1] and ang[i] > 2.2 and tt[i] - lastt > .22: add(tt[i], 'lantern_swing', la[i, 0], la[i, 2], ang[i] / 22); lastt = tt[i]
    x3 = cfg.PROTAGONIST[3]['path'][-1][1:]; x5 = cfg.PROTAGONIST[5]['path'][-1][1:]
    add(15.30, 'stop', *x3, .5); add(15.74, 'turn', *x3, .6); add(15.95, 'cloth', *x3, .8); add(16.6, 'cloth', *x3, .7)
    add(25.02, 'stop', *x5, .6); add(25.34, 'turn', *x5, .9); add(25.6, 'cloth', *x5, .95); add(26.1, 'cloth', *x5, .8)
    R = lantern(T_RELEASE); I = lantern(T_IMPACT)['M'] @ np.array([0, -.30, 0, 1]); add(T_RELEASE, 'lantern_release', R['M'][0, 3], R['M'][2, 3], .7); add(T_IMPACT, 'lantern_impact', I[0], I[2], 1.0)
    for s, t, st in ((3, 13.4, .35), (4, 20.5, .65), (5, 26.24, 1.0)): e = cfg.ENTITY[s]['pos']; add(t, 'entity_reveal', e[0], e[2], st)
    return sorted(ev, key=lambda e: e['t'])
def _at_all(d, n): return d[n]
def write_events(path=os.path.join(cfg.CACHE, 'events.json')):
    e = events(); tmp = path + '.tmp'; json.dump(e, open(tmp, 'w'), indent=1); os.replace(tmp, path); return e

def check(verbose=True):
    """numerical sanity: planted foot drift, IK overreach, knee angles"""
    rep = {}
    for s in (2, 3, 4, 5):
        d = _data(s); tt = d['tt']; a, b = SHOTS[s]; M = d['M'].astype('f8'); worst = 0
        for p in _plan(s):
            on, off = max(p['on'] + .14, a), min(p['off'], b)
            if off - on < .1: continue
            m = (tt >= on) & (tt < off); F = M[m][:, BI['foot_' + p['foot']]]; bl = J['foot_' + p['foot']] + np.array([0, -FOOT_Y, -BALL_OFF]); w = mv(F[:, :3, :3], bl) + F[:, :3, 3]; worst = max(worst, np.linalg.norm(w - w[0], axis=1).max())
        kn = []
        for f in 'LR':
            i, j = BI['thigh_' + f], BI['shin_' + f]; u = mv(M[:, i, :3, :3], J['shin_' + f] - J['thigh_' + f]); v = mv(M[:, j, :3, :3], J['foot_' + f] - J['shin_' + f]); kn.append(np.degrees(np.arccos(np.clip(np.sum(nrm(u) * nrm(v), -1), -1, 1))))
        kn = np.array(kn)[:, (tt >= a) & (tt < b)]; rep[s] = dict(ball_drift_mm=round(worst * 1000, 2), knee_deg=(round(kn.min(), 1), round(kn.max(), 1)), **json.loads(str(d['info'])))
    if verbose:
        for s, r in rep.items(): print(s, r)
    return rep

if __name__ == '__main__':
    import time; t0 = time.time()
    for s in (2, 3, 4, 5): _data(s)
    print('bake', round(time.time() - t0, 1), 's'); check(); e = write_events(); print(len(e), 'events'); t0 = time.time()
    for t in np.linspace(6, 29.9, 100): protagonist(t); lantern(t); mouth(t); legs(t); entity(t)
    print('ms per t', (time.time() - t0) * 10)
