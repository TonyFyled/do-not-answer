"""DO NOT ANSWER - procedural soundtrack (Agent D).

Everything is synthesised here with numpy / scipy / numba: no samples, no TTS, no downloads.

    python3 audio.py            -> out/soundtrack.wav (48 kHz, 24 bit, stereo, exactly 30.000 s) + out/stems/*.wav
    python3 audio.py --report   -> also writes log/audio_*.png (spectrogram / level overview)

Structure: every layer function returns (dry stereo (N,2), reverb send mono (N,)). Each stem = dry + send convolved with
a synthesised cathedral impulse response, then its own automation. The whisper is added after the master bus, because it
must be the only thing left alive after T_BLACK.
"""
import json
import os
import sys
import time
import wave

import numpy as np
from numba import njit
from scipy import fft as sfft
from scipy import signal
from scipy.interpolate import PchipInterpolator, CubicSpline

import config

SR = 48000
N = int(round(config.DURATION * SR))
T = np.arange(N) / SR
STEMS = os.path.join(config.OUT, "stems")
T_BLACK, T_WHISPER = config.T_BLACK, config.T_WHISPER
T_RELEASE, T_IMPACT = config.T_RELEASE, config.T_IMPACT
ROOT_HZ = 36.71                         # D1: every drone partial hangs off this

REVEAL_SHOT4 = 21.3                     # the figure is noticed in shot 4 (focus pull): drone swell + iron resonance land here

# Fallback when camera.py is missing. Where the listener sits per shot: x, z, and +1 if the lens looks towards -Z (world +x = screen right),
# -1 if it looks towards +Z (world +x = screen left). Only used for panning and distance.
LISTENER = {1: (0.0, 2.0, 1), 2: (0.0, -8.5, 1), 3: (0.0, -28.8, -1), 4: (0.6, -31.0, 1), 5: (0.0, -56.0, -1)}

# final balance, dB applied to each stem
MIX = dict(ambience=4.0, drone=-3.0, held=4.0, drips=1.0, wading=8.0, cloth=8.0, lantern=8.0, breath=8.0, metal=4.0, impact=7.5)


# ====================================================================================================== helpers
def rng(k):
    return np.random.default_rng(config.SEED * 1000 + k)


def db(x):
    return 10.0 ** (np.asarray(x, dtype=float) / 20.0)


def auto(keys, t=None):
    """Smooth automation curve in dB -> linear gain. keys = [(film t, dB), ...]"""
    k = np.array(keys, dtype=float)
    return db(PchipInterpolator(k[:, 0], k[:, 1], extrapolate=False)(np.clip(T if t is None else t, k[0, 0], k[-1, 0])))


def curve(keys, t=None):
    k = np.array(keys, dtype=float)
    return PchipInterpolator(k[:, 0], k[:, 1])(np.clip(T if t is None else t, k[0, 0], k[-1, 0]))


def lfo(r, rate, n=N, sr=SR):
    """Band-limited random curve, roughly unit variance, ~rate control points per second."""
    m = int(np.ceil(n / sr * rate)) + 5
    pts = r.standard_normal(m)
    return CubicSpline(np.arange(m), pts)(np.arange(n) / sr * rate + 1.0)


def bp(x, lo, hi, order=2):
    return signal.sosfilt(signal.butter(order, [lo, hi], "bandpass", fs=SR, output="sos"), x, axis=0)


def lp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, "lowpass", fs=SR, output="sos"), x, axis=0)


def hp(x, fc, order=2):
    return signal.sosfilt(signal.butter(order, fc, "highpass", fs=SR, output="sos"), x, axis=0)


def unit(x):
    return x / (np.sqrt(np.mean(np.square(x))) + 1e-12)


def pan_gains(p):
    """constant power pan, p in -1..1"""
    a = (np.clip(p, -1, 1) + 1) * np.pi / 4
    return np.cos(a) * np.sqrt(2) * 0.7071, np.sin(a) * np.sqrt(2) * 0.7071


def _view(t):
    """Eye position, right and forward vectors and half-width tangent of the film camera, or None if it is unavailable."""
    try:
        import camera
        c = camera.camera(float(t))
        return np.asarray(c["eye"], float), np.asarray(c["R"], float)[:, 0], -np.asarray(c["R"], float)[:, 2], float(c["tanx"])
    except Exception:
        return None


def locate(t, x, z):
    """Screen pan (-1..1) and distance (m) of a world point heard at film time t. Follows the real camera when there is
    one, so a sound sits where the picture shows it; otherwise the LISTENER table."""
    v = _view(min(max(t, 0.0), T_BLACK - 0.01))
    if v is not None:
        eye, right, fwd, tanx = v
        d = np.array([x, 0.4, z]) - eye
        side, depth = d @ right, d @ fwd
        p = 0.72 * side / (max(depth, 0.05) * tanx) if depth > 0 else np.sign(side)
        return float(0.9 * np.tanh(p / 0.9)), float(np.linalg.norm(d))
    lx, lz, sgn = LISTENER[config.shot_of(t)]
    d = float(np.hypot(np.hypot(x - lx, z - lz), 1.0))
    p = float(np.clip(sgn * (x - lx) / max(1.6, 0.55 * abs(z - lz)), -0.85, 0.85))
    return p, d


def add(buf, t0, sig, g=1.0):
    """Mix a mono snippet into a mono buffer at time t0 (seconds)."""
    i = int(round(t0 * SR))
    a, b = max(0, i), min(len(buf), i + len(sig))
    if b > a:
        buf[a:b] += g * sig[a - i:b - i]


def add_st(dry, send, t0, sig, p, g_dry, g_wet):
    gl, gr = pan_gains(p)
    itd = p * 0.00028                                    # small head-shadow delay
    add(dry[:, 0], t0 + max(0.0, itd), sig, g_dry * gl)
    add(dry[:, 1], t0 + max(0.0, -itd), sig, g_dry * gr)
    if g_wet:
        add(send, t0, sig, g_wet)


@njit(cache=True)
def svf(x, fc, q, mode):
    """Time-varying TPT state variable filter. mode 0 low, 1 band (unity peak), 2 high."""
    n = len(x)
    y = np.empty(n)
    s1 = 0.0
    s2 = 0.0
    for i in range(n):
        g = np.tan(np.pi * min(fc[i], 0.45 * 48000) / 48000)
        k = 1.0 / q[i]
        a1 = 1.0 / (1.0 + g * (g + k))
        v3 = x[i] - s2
        v1 = a1 * (s1 + g * v3)
        v2 = s2 + g * v1
        s1 = 2 * v1 - s1
        s2 = 2 * v2 - s2
        y[i] = v2 if mode == 0 else (k * v1 if mode == 1 else x[i] - k * v1 - v2)
    return y


def vsvf(x, fc, q, mode):
    n = len(x)
    return svf(x, np.broadcast_to(np.asarray(fc, float), n).copy(), np.broadcast_to(np.asarray(q, float), n).copy(), mode)


@njit(cache=True)
def _bubbles(out, send, t0, f0, d, sg, amp, gl, gr, gw):
    n = out.shape[0]
    for k in range(len(t0)):
        i0 = int(t0[k] * 48000)
        m = min(int(6.5 / d[k] * 48000), 48000)
        w = 2 * np.pi * f0[k]
        ph0 = 0.7 * (k % 9)
        for j in range(m):
            i = i0 + j
            if i < 0 or i >= n:
                continue
            t = j / 48000
            a = min(1.0, t * 2200.0)
            s = amp[k] * a * np.exp(-d[k] * t) * np.sin(ph0 * 0 + w * (t + 0.5 * sg[k] * t * t))
            out[i, 0] += s * gl[k]
            out[i, 1] += s * gr[k]
            send[i] += s * gw[k]


def bubbles(dry, send, t0, r_mm, amp, p, g_dry, g_wet, xi=0.10, ring=1.0, speed=1.0):
    """Van den Doel style liquid sound: every bubble is a damped, rising sine at its Minnaert frequency."""
    r = np.asarray(r_mm, float) * 1e-3
    n = len(r)
    if n == 0:
        return
    f = 3.0 / r * speed
    d = (0.13 / r + 0.0072 * r ** -1.5) / ring * speed
    xi = np.broadcast_to(np.asarray(xi, float), n)
    p = np.broadcast_to(np.asarray(p, float), n)
    gl, gr = pan_gains(p)
    _bubbles(dry, send, np.asarray(t0, float), f, d, xi * d, np.broadcast_to(np.asarray(amp, float), n).copy(),
             gl * g_dry, gr * g_dry, np.full(n, float(g_wet)))


@njit(cache=True)
def _table_osc(phase, tab):
    m = len(tab) - 1
    y = np.empty(len(phase))
    for i in range(len(phase)):
        u = phase[i] - np.floor(phase[i])
        u *= m
        k = int(u)
        y[i] = tab[k] + (u - k) * (tab[k + 1] - tab[k])
    return y


# ====================================================================================================== cathedral
_IR = None


def cathedral_ir(seconds=7.0):
    """Stereo impulse response of a 22 x 24 x 82 m flooded stone nave: image-source early reflections (each smeared by
    carved stone) + band-wise exponentially decaying diffuse field, ~7.5 s at 125 Hz falling to < 1 s at 10 kHz."""
    global _IR
    if _IR is not None:
        return _IR
    r = rng(1)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    bands = [(22, 90, 7.6), (90, 180, 7.2), (180, 355, 6.4), (355, 710, 5.4), (710, 1400, 4.3), (1400, 2800, 3.1),
             (2800, 5600, 1.9), (5600, 11000, 0.95), (11000, 20000, 0.45)]
    gain = [0.55, 0.7, 0.9, 1.0, 1.0, 0.9, 0.65, 0.35, 0.15]
    late = np.zeros((n, 2))
    common = r.standard_normal(n)
    nl, nr = r.standard_normal(n), r.standard_normal(n)
    build = 1 - np.exp(-np.maximum(t - 0.02, 0) / 0.055)           # diffuse field takes time to fill 40 000 m3
    for (lo, hi, rt), g in zip(bands, gain):
        coh = 0.85 if hi <= 180 else (0.45 if hi <= 400 else 0.0)  # bass is mono-ish, highs fully decorrelated
        e = g * build * (0.8 * 10 ** (-3 * t / rt) + 0.35 * 10 ** (-3 * t / (0.3 * rt)))
        sos = signal.butter(3, [lo, hi], "bandpass", fs=SR, output="sos")
        c = signal.sosfilt(sos, common)
        for ch, nn in enumerate((nl, nr)):
            x = np.sqrt(coh) * c + np.sqrt(1 - coh) * signal.sosfilt(sos, nn)
            late[:, ch] += x * e / np.sqrt(hi - lo) * 60
    early = np.zeros((n, 2))
    W, H, z0, z1 = 11.0, 24.0, config.WEST_Z, config.EAST_Z        # room, listener mid nave
    src = np.array([0.8, 0.3, -22.0])
    ears = (np.array([-0.1, 1.5, -15.0]), np.array([0.1, 1.5, -15.0]))
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-1, 2):
                order = abs(ix) + abs(iy) + abs(iz)
                if order == 0 or order > 4:
                    continue
                sx = ix * 2 * W + (src[0] if ix % 2 == 0 else -src[0])
                sy = iy * H + (src[1] if iy % 2 == 0 else H - src[1])
                L = z0 - z1
                sz = z1 + iz * L + ((src[2] - z1) if iz % 2 == 0 else L - (src[2] - z1))
                jit = r.normal(0, 0.35, 3)
                m = int(0.0012 * SR * (1 + 2.2 * order))
                burst = r.standard_normal(m) * np.hanning(m)
                burst = lp(burst, max(900, 7000 / (1 + 0.8 * order)), 1)
                burst /= np.sqrt(np.sum(burst ** 2))
                for ch in range(2):
                    dist = np.linalg.norm(np.array([sx, sy, sz]) + jit - ears[ch])
                    k = int(dist / 343.0 * SR)
                    if k + m < n:
                        shadow = 1.0 + 0.45 * np.sign(sx) * (1 if ch else -1) * min(1.0, abs(sx) / 12)
                        early[k:k + m, ch] += burst * 0.86 ** order * 7.0 / dist * shadow
    late /= np.sqrt(np.sum(late ** 2) / 2)
    early /= np.sqrt(np.sum(early ** 2) / 2)
    ir = 0.92 * late + 0.55 * early
    P = np.mean(np.abs(sfft.rfft(ir, axis=0)) ** 2, axis=1)                 # unity power gain at speech frequencies, not
    fr = sfft.rfftfreq(n, 1 / SR)                                          # broadband: the lows ring longest and would swamp
    ir /= np.sqrt(np.mean(P[(fr > 400) & (fr < 1200)]))
    fade = np.ones(n)
    k = int(0.5 * SR)
    fade[-k:] = np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    _IR = ir * fade[:, None]
    return _IR


_IRF = {}


def reverb(send):
    """send: mono (N,) -> stereo wet (N,2)"""
    ir = cathedral_ir()
    nf = sfft.next_fast_len(N + len(ir), real=True)
    if nf not in _IRF:
        _IRF[nf] = sfft.rfft(ir, nf, axis=0, workers=2)
    S = sfft.rfft(send, nf, workers=2)
    return sfft.irfft(S[:, None] * _IRF[nf], nf, axis=0, workers=2)[:N]


def modes(freqs, t60, amps, n, r=None, attack=0.0005):
    t = np.arange(n) / SR
    y = np.zeros(n)
    for i, (f, d, a) in enumerate(zip(freqs, t60, amps)):
        ph = 0 if r is None else r.uniform(0, 2 * np.pi)
        y += a * np.sin(2 * np.pi * f * t + ph) * 10 ** (-3 * t / d)
    return y * np.minimum(1, t / attack)


# ====================================================================================================== events
def _placeholder_events():
    """Plausible event list derived from the blocking in config (used until Agent C's cache/events.json exists)."""
    ev = []
    foot = 0
    for s, stride, st in ((2, 0.58, 0.62), (3, 0.56, 0.6), (4, 0.70, 0.95), (5, 0.55, 0.7)):
        k = np.array(config.PROTAGONIST[s]["path"])
        a, b = config.SHOTS[s]
        f = PchipInterpolator(k[:, 0], k[:, 2])
        fx = PchipInterpolator(k[:, 0], k[:, 1])
        t = np.arange(k[0, 0], min(k[-1, 0], b), 1 / 240)
        z = f(t)
        dist = np.abs(z - z[0])
        steps = np.interp(np.arange(0.3, dist[-1], stride), dist, t)
        prev = None
        for q in steps:
            if a <= q < b:
                foot ^= 1
                x = float(fx(q)) + (0.12 if foot else -0.12)
                ev.append(dict(t=float(q), type="footstep", x=x, z=float(f(q)), strength=st, foot=foot))
                per = (q - prev) if prev else 0.7
                lift = q - min(0.62 * per, 0.55)
                if lift > a:
                    ev.append(dict(t=float(lift), type="footlift", x=x, z=float(f(lift)), strength=st, foot=foot))
                ev.append(dict(t=float(q - 0.05), type="cloth", x=x, z=float(f(q)), strength=st * 0.7))
                ev.append(dict(t=float(q + 0.1), type="lantern_swing", x=x + 0.3, z=float(f(q)), strength=st * 0.8))
            prev = q
    for a, b, p, st in ((6.3, 11.9, 2.6, 0.4), (12.2, 15.0, 2.3, 0.5), (18.1, 23.9, 1.25, 0.85), (24.1, 25.0, 1.1, 0.8)):
        for t in np.arange(a, b, p):
            ev.append(dict(t=float(t), type="breath_in", x=0.0, z=0.0, strength=st))
            ev.append(dict(t=float(t + 0.45 * p), type="breath_out", x=0.0, z=0.0, strength=st))
    ev += [dict(t=15.3, type="stop", x=0, z=-25.9, strength=0.6), dict(t=15.6, type="turn", x=0, z=-25.9, strength=0.5),
           dict(t=17.1, type="breath_in", x=0, z=-25.9, strength=0.35), dict(t=25.0, type="stop", x=0, z=-53.9, strength=0.7),
           dict(t=25.3, type="turn", x=0, z=-53.9, strength=0.7), dict(t=26.55, type="gasp", x=0, z=-53.9, strength=0.9),
           dict(t=12.5, type="entity_reveal", x=2.45, z=-5.4, strength=0.4),
           dict(t=21.3, type="entity_reveal", x=-3.25, z=-40.6, strength=0.75),
           dict(t=26.2, type="entity_reveal", x=0.1, z=-52.55, strength=1.0),
           dict(t=T_RELEASE, type="lantern_release", x=0.3, z=-53.9, strength=1.0),
           dict(t=T_IMPACT, type="lantern_impact", x=0.3, z=-53.9, strength=1.0)]
    return sorted(ev, key=lambda e: e["t"])


def load_events():
    p = os.path.join(config.CACHE, "events.json")
    if os.path.exists(p):
        try:
            ev = json.load(open(p))
            if isinstance(ev, dict):
                ev = ev.get("events", [])
            if ev:
                for e in ev:
                    e.setdefault("strength", 0.7)
                    e["x"] = float(e.get("x") or 0.0)
                    e["z"] = float(e.get("z") or 0.0)
                return sorted(ev, key=lambda e: e["t"]), "cache/events.json"
        except Exception as err:                                   # half-written file: fall back rather than die
            print("audio: could not read events.json:", err)
    return _placeholder_events(), "placeholder"


def of(ev, *types):
    return [e for e in ev if e["type"] in types]


# ====================================================================================================== layers
def layer_ambience():
    """Room tone, wind in broken windows, low lapping water, far structural groans."""
    r = rng(10)
    dry = np.zeros((N, 2))
    send = np.zeros(N)
    # room tone: huge volume of slow air. Correlated lows, decorrelated mids.
    base = lp(r.standard_normal(N), 90, 1)
    for ch in range(2):
        x = unit(lp(r.standard_normal(N), 260, 2) + 1.2 * base)
        dry[:, ch] += x * db(-47) * (1 + 0.25 * lfo(r, 0.3))
    # wind: three slowly wandering resonances, gusting
    gust = np.clip(0.62 + 0.22 * lfo(r, 0.35), 0.22, 1.3)
    for k, (fc, q, g) in enumerate(((210, 2.0, -40), (420, 3.5, -45), (760, 9.0, -53))):
        f = fc * 2 ** (0.38 * lfo(r, 0.45))
        w = unit(vsvf(r.standard_normal(N), f, q, 1)) * gust ** (1 + 0.5 * k)
        p = np.clip(0.5 * lfo(r, 0.12), -0.8, 0.8)
        gl, gr = pan_gains(p)
        dry[:, 0] += w * gl * db(g)
        dry[:, 1] += w * gr * db(g)
        send += w * db(g - 2)
    # lapping: irregular slow swashes against stone, plus soft low gulps under the pews
    tt = 0.4
    while tt < T_BLACK:
        n = int(r.uniform(0.7, 1.5) * SR)
        e = np.sin(np.linspace(0, np.pi, n)) ** r.uniform(1.4, 3.0)
        s = vsvf(r.standard_normal(n), 240 + 420 * e, 1.1, 1) * e * (0.7 + 0.3 * lfo(r, 14, n))
        add_st(dry, send, tt, s, r.uniform(-0.9, 0.9), db(r.uniform(-34, -27)), db(-36))
        m = r.poisson(3)
        bubbles(dry, send, tt + r.uniform(0.1, 0.8, m) * n / SR, r.uniform(5, 14, m), db(r.uniform(-48, -37, m)),
                r.uniform(-0.9, 0.9, m), 1.0, 0.8, xi=0.12)
        tt += r.uniform(0.45, 1.25)
    # structure settling: stick-slip groans of timber and iron, very far away
    for t0, dur, f0, p, g in ((2.35, 1.5, 15, -0.5, -24), (8.15, 1.1, 21, 0.6, -27), (13.6, 1.4, 12, 0.35, -27), (19.3, 1.6, 17, -0.6, -24),
                              (23.1, 1.0, 26, 0.5, -26)):
        s = groan(r, dur, f0)
        add_st(dry, send, t0, s, p, db(g - 14), db(g + 4))
    return dry, send


def groan(r, dur, f0):
    """Stick-slip: irregular pulse train whose rate bends, exciting wooden/iron body modes."""
    n = int(dur * SR)
    u = np.linspace(0, 1, n)
    rate = f0 * (0.8 + 0.9 * np.sin(np.pi * u) ** 1.5) * (1 + 0.10 * lfo(r, 9, n))
    ph = np.cumsum(rate) / SR
    trig = np.flatnonzero(np.diff(np.floor(ph)) > 0)
    x = np.zeros(n)
    for i in trig:
        x[i] = r.uniform(0.4, 1.0)
    x = x * np.sin(np.pi * u) ** 0.8 + 0.006 * r.standard_normal(n) * np.sin(np.pi * u)
    y = np.zeros(n)
    for f, q, a in ((93, 14, 1.0), (147, 18, 0.9), (221, 20, 0.7), (338, 24, 0.5), (512, 25, 0.28), (811, 25, 0.12)):
        b, a_ = signal.iirpeak(f * r.uniform(0.94, 1.06), q, fs=SR)
        y += a * signal.lfilter(b, a_, x) * q
    return y / (np.max(np.abs(y)) + 1e-9)


# drone automation: intensity in dB, tension 0..1 (how much dissonance / beating / breath is mixed in). r = reveal time in shot 4
def drone_level(r):
    return [(0, -60), (0.8, -34), (3, -27), (6, -23), (9, -18.5), (12, -15), (12.6, -11.5), (14.6, -9.5), (15.3, -11), (15.9, -20), (16.5, -33),
            (17.4, -34), (17.97, -30), (18.1, -18), (r - 1.2, -14.5), (r, -9), (r + 0.9, -9.5), (24, -10.5), (25, -9.5), (25.7, -7.5),
            (26.2, -4.0), (26.6, -0.5), (26.9, 1.5), (27.0, -4), (27.16, -30), (27.6, -36), (30, -36)]


def tension(r):
    return [(0, 0.0), (6, 0.05), (12, 0.18), (13.0, 0.36), (15.2, 0.44), (16.2, 0.12), (17.9, 0.15), (18.2, 0.34), (r - 0.9, 0.52), (r, 0.74),
            (24, 0.66), (25.2, 0.76), (26.3, 1.0), (30, 1.0)]


def layer_drone():
    r = rng(20)
    rv = REVEAL_SHOT4
    I = auto(drone_level(rv))
    X = curve(tension(rv))
    tab_n = 4096
    u = np.arange(tab_n + 1) / tab_n
    def table(nh, p, seed):
        q = np.random.default_rng(seed)
        y = sum(np.sin(2 * np.pi * h * u + q.uniform(0, 6.28)) / h ** p for h in range(1, nh + 1))
        return y / np.sqrt(np.mean(y ** 2))
    dark, mid, bright = table(4, 1.5, 1), table(9, 1.15, 2), table(22, 0.95, 3)
    dry = np.zeros((N, 2))
    # a slow sag of pitch each time the figure is near: the floor tilts
    sag = curve([(0, 0), (12.3, 0), (14.5, -0.35), (16, -0.5), (17.9, 0), (18.1, 0), (rv, -0.3), (24, -0.8), (24.2, -0.8), (26.8, -1.7), (30, -1.7)])
    # (ratio, gain dB, table, tension at which it enters, tension at which it is full, beat Hz, width)
    voices = [
        (1.0, -4.0, dark, -1, 0, 0.23, 0.0), (1.0, -6.0, dark, -1, 0, -0.31, 0.0),
        (2.0, -6.0, mid, -1, 0, 0.17, 0.25), (2.0, -7.5, mid, -1, 0, -0.44, 0.25),
        (2.997, -15.0, dark, -1, 0.1, 0.3, 0.5),
        (2.119, -8.5, mid, 0.15, 0.6, 0.6, 0.4),              # minor second against the octave
        (2.828, -9.0, mid, 0.30, 0.75, -0.7, 0.5),            # tritone
        (4.0, -13.0, mid, 0.05, 0.5, 0.8, 0.7), (4.238, -12.5, mid, 0.45, 0.9, -1.1, 0.7),
        (5.657, -14.0, bright, 0.5, 1.0, 1.7, 0.8), (6.05, -14.5, bright, 0.55, 1.0, -2.3, 0.8),
        (8.476, -18.0, mid, 0.62, 1.0, 2.9, 0.9), (8.0, -18.0, mid, 0.62, 1.0, -3.7, 0.9),
        (11.99, -22.0, dark, 0.7, 1.0, 4.1, 0.9), (12.70, -22.0, dark, 0.7, 1.0, -5.3, 0.9),
    ]
    for k, (ratio, g, tab, a, b, beat, width) in enumerate(voices):
        drift = 0.05 * lfo(r, 0.23) + sag * (1.0 if ratio < 3 else 0.75) + (0.35 * np.clip(X - 0.6, 0, 1) * lfo(r, 1.1) if ratio > 4 else 0)
        f = ROOT_HZ * ratio * 2 ** (drift / 12) + beat * (0.5 + X)
        ph = np.cumsum(f) / SR + r.uniform()
        amt = np.clip((X - a) / (b - a), 0, 1) ** 1.3
        swell = np.clip(1 + 0.33 * lfo(r, 0.5) + 0.22 * X * lfo(r, 3.2), 0.1, 2.2)
        y = _table_osc(ph, tab) * db(g) * amt * swell
        p = width * (1 if k % 2 else -1) * 0.8
        gl, gr = pan_gains(p)
        dry[:, 0] += y * gl
        dry[:, 1] += y * gr
    # brightness follows tension: a lowpass that opens as it gets closer
    fc = 160 + 260 * X + 900 * X ** 3
    for ch in range(2):
        dry[:, ch] = 0.75 * vsvf(dry[:, ch], fc, 0.6, 0) + 0.25 * vsvf(dry[:, ch], 2.4 * fc, 0.6, 0)
    # bowed iron: friction noise through very narrow inharmonic modes
    fr = r.standard_normal(N) * np.clip(0.4 + 0.6 * lfo(r, 2.5), 0, 2)
    bow = np.zeros((N, 2))
    for i, f in enumerate((131, 183, 247.5, 262, 391, 414, 553, 683, 927, 1284)):
        b_, a_ = signal.iirpeak(f, 60 + 8 * i, fs=SR)
        y = unit(signal.lfilter(b_, a_, fr)) * np.clip(1 + 0.6 * lfo(r, 0.8), 0, 2.5) * (0.85 ** i)
        gl, gr = pan_gains(0.8 * np.sin(2.4 * i))
        bow[:, 0] += y * gl
        bow[:, 1] += y * gr
    dry += bow * (db(-19) * np.clip((X - 0.12) / 0.88, 0, 1) ** 1.2)[:, None]
    # the breath: broadband air with a slow inhaling rhythm that tightens with tension
    rate = 0.24 + 0.18 * X
    br = 0.5 - 0.5 * np.cos(2 * np.pi * np.cumsum(rate) / SR)
    br = br ** 1.6
    for ch in range(2):
        nz = r.standard_normal(N)
        y = vsvf(nz, 260 + 330 * br * (0.6 + X), 2.6, 1) + 0.5 * vsvf(nz, 900 + 500 * br, 4.0, 1)
        dry[:, ch] += y * br * db(-9.5) * np.clip((X - 0.08) / 0.7, 0, 1) ** 1.2
    dry *= I[:, None]
    # sub pressure: swells under each reveal and at the face; harmonics generated by gentle saturation for small speakers
    P = auto([(0, -60), (12.0, -60), (13.4, -22), (15.2, -22), (15.8, -60), (18, -34), (rv - 0.7, -24), (rv + 0.1, -14), (rv + 1.1, -20), (24, -20), (25.3, -16),
              (26.4, -5), (26.86, -4), (27.02, -14), (27.12, -60), (30, -60)])
    fsub = 31.0 + 5.0 * X - 6 * np.clip((T - 26.2) / 0.8, 0, 1)
    ph = 2 * np.pi * np.cumsum(fsub) / SR
    sub = np.sin(ph) * (1 + 0.35 * np.sin(2 * np.pi * np.cumsum(3.1 + 2.2 * X) / SR))
    sub = sub + 0.30 * hp(np.tanh(2.6 * sub), 60, 2) + 0.22 * np.sin(3 * ph + 0.6) * (0.6 + 0.4 * lfo(r, 2.0))
    dry += (sub * P * 0.5)[:, None]
    dry = np.tanh(dry * 0.8) / 0.8                                          # gentle glue
    return dry, hp(dry.mean(1), 60, 1) * 0.42


def layer_held():
    """The held tone everything thins to. Bowed-glass cluster, no attack, slightly alive, slightly wrong."""
    r = rng(25)
    H = auto([(0, -70), (25.2, -70), (26.2, -44), (26.9, -31), (27.05, -26.5), (27.8, -24.5), (27.9, -29), (28.35, -31), (30, -70)])
    held = np.zeros((N, 2))
    for i, (f, a) in enumerate(((1244.5, 1.0), (1247.1, 0.8), (1318.5, 0.75), (1321.9, 0.6), (1864.7, 0.42), (1759.0, 0.34), (2489.0, 0.22), (2637.0, 0.2),
                                (3729.3, 0.09), (622.3, 0.5), (659.0, 0.45))):
        fm = f * 2 ** ((0.035 * lfo(r, 0.9) + 0.25 * np.clip(T - 27, 0, 1.4)) / 12)
        am = np.clip(1 + 0.25 * lfo(r, 5), 0, 2)
        y = a * am * np.sin(2 * np.pi * np.cumsum(fm) / SR + r.uniform(0, 6.28))
        nb, na = signal.iirpeak(f, 90, fs=SR)
        y += 0.35 * a * unit(signal.lfilter(nb, na, r.standard_normal(N)))
        gl, gr = pan_gains(0.75 * np.sin(1.9 * i))
        held[:, 0] += y * gl
        held[:, 1] += y * gr
    dry = held * (H * np.clip((T - 25.2) / 0.3, 0, 1))[:, None] * 0.6
    return dry, dry.mean(1) * 0.42


def drip(r, size):
    """One drop falling 15-20 m: impact tick, cavity plonk, then one to three entrained bubbles that chirp upwards."""
    n = int(0.45 * SR)
    y = np.zeros(n)
    k = int(0.0016 * SR)
    y[:k] += hp(r.standard_normal(k + 200), 1800)[200:] * np.hanning(k) * 0.35 * (0.5 + size)
    t = np.arange(n) / SR
    def chirp(t0, r_mm, amp, xi, ring):
        f = 3000.0 / r_mm
        rr = r_mm * 1e-3
        d = (0.13 / rr + 0.0072 * rr ** -1.5) / ring
        tt = np.maximum(t - t0, 0)
        # rise is bounded so long rings do not whistle off the top
        fi = f * (tt + xi * (tt - (1 - np.exp(-d * 0.6 * tt)) / (d * 0.6)))
        return amp * np.sin(2 * np.pi * fi) * np.exp(-d * tt) * np.minimum(1, tt / 0.0006) * (t >= t0)
    main = 1.5 * 2 ** (1.25 * size + r.uniform(-0.15, 0.75))                    # mm: about 700 Hz (fat) to 1.7 kHz (thin)
    d0 = r.uniform(0.016, 0.034)
    y += chirp(0.002, main * 2.3, 0.16 * size, 0.05, 0.45)                     # cavity
    y += chirp(d0, main, 0.85, r.uniform(0.25, 0.5), 2.0)
    for _ in range(r.integers(1, 4)):
        y += chirp(d0 + r.uniform(0.018, 0.11), main * r.uniform(0.3, 0.75), r.uniform(0.12, 0.4), r.uniform(0.2, 0.6), 1.6)
    return y


def layer_drips():
    r = rng(30)
    dry = np.zeros((N, 2))
    send = np.zeros(N)
    lvl = {1: 0, 2: -5, 3: -3, 4: -8, 5: -8}
    for d in config.drips():
        p, dist = locate(d["t"], d["x"], d["z"])
        g = db(lvl[config.shot_of(d["t"])] - 17 + 8 * (d["size"] - 0.7))
        y = drip(r, d["size"])
        y = lp(y, 15000 / (1 + 0.05 * dist), 1)
        add_st(dry, send, d["t"], y, p, g * 1.5 * (3.2 / dist) ** 0.8, g * 1.3)
        # discrete returns off the far wall and the vault: "long stone echoes"
        for dt, a, w in ((0.139, 0.16, 0.6), (0.31, 0.12, -0.7), (0.47, 0.07, 0.4)):
            add_st(dry, send, d["t"] + dt * r.uniform(0.93, 1.07), lp(y, 2600 / (1 + 2 * dt), 1), w * np.sign(p + 1e-6), g * a, g * a * 0.8)
    # unseen drops far off in the dark: almost only reverberation
    t = 0.7
    while t < 24.5:
        quiet = 15.0 < t < 18.0
        if not quiet:
            y = lp(drip(r, r.uniform(0.2, 1.0)), 3200, 1)
            g = db(r.uniform(-34, -26) - (0 if t < 6 else 5))
            add_st(dry, send, t, y, r.uniform(-0.9, 0.9), g * 0.12, g * 1.5)
        t += r.exponential(0.75 if t < 6 else 1.5) + 0.12
    return dry, send


def layer_wading(ev):
    """Knee-deep steps. Three overlapping phases per step: drag (leg swinging through water), plunge, trickle."""
    r = rng(40)
    dry = np.zeros((N, 2))
    send = np.zeros(N)
    steps = of(ev, "footstep")
    lifts = of(ev, "footlift")
    stops = [e["t"] for e in of(ev, "stop")]
    for e in steps:
        tp, s = e["t"], float(np.clip(e["strength"], 0.15, 1.2))
        if tp > T_BLACK:
            continue
        p, dist = locate(min(tp, 29.9), e["x"], e["z"])
        near = (4.2 / max(dist, 3.0)) ** 0.7
        halted = any(q < tp and config.shot_of(q) == config.shot_of(tp) for q in stops)      # only shuffling while turning
        shot0 = config.SHOTS[config.shot_of(tp)][0]
        L = [q for q in lifts if tp - 1.3 < q["t"] < tp - 0.08 and q.get("foot", 0) == e.get("foot", 0)]
        tl = max(L[-1]["t"], shot0) if L else max(tp - 0.42, shot0)
        G = db(-13.5) * (0.12 + 0.95 * s ** 1.15) * near * r.uniform(0.85, 1.15) * (0.30 if halted else 1.0)
        W = 0.24 / near ** 0.6
        # --- suction as the boot leaves the silt
        m = r.poisson(5 + 5 * s)
        bubbles(dry, send, tl + r.gamma(2.0, 0.03, m), r.uniform(6, 17, m), G * r.uniform(0.08, 0.3, m), p + r.normal(0, .1, m), 1, W, xi=0.15)
        # --- drag: turbulent swash, brightness and loudness follow the leg speed
        n = int((tp - tl + 0.10) * SR)
        u = np.linspace(0, 1, n)
        speed = np.sin(np.pi * np.clip(u, 0, 1) ** 1.35) ** 1.3
        turb = np.clip(0.85 + 0.55 * lfo(r, 11, n) + 0.45 * lfo(r, 42, n), 0.03, 3)
        nz = r.standard_normal(n)
        sw = vsvf(nz, 190 + (420 + 500 * s) * speed, 0.9, 1) + 0.42 * vsvf(nz, 700 + 1500 * s * speed, 0.8, 1) * speed
        add_st(dry, send, tl, sw * speed * turb, p, G * 0.40, G * 0.40 * W)
        m = r.poisson((tp - tl) * 90 * s)
        q = r.beta(3, 2, m)
        bubbles(dry, send, tl + q * (tp - tl), r.lognormal(np.log(3.6), 0.5, m).clip(1.2, 14), G * 0.42 * r.uniform(0.15, 1, m) ** 3,
                p + r.normal(0, .18, m), 1, W)
        # --- plunge: body of water displaced, boot on stone through water, bubble cloud
        n = int(0.42 * SR)
        t = np.arange(n) / SR
        f = 48 + 44 * np.exp(-t / 0.035)
        th = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.075) * np.minimum(1, t / 0.004)
        th += 0.5 * np.sin(2 * np.pi * np.cumsum(2.3 * f) / SR) * np.exp(-t / 0.045) * np.minimum(1, t / 0.003)
        add_st(dry, send, tp, th, p, G * 0.75, G * 0.10)
        env = np.minimum(1, t / 0.014) * np.exp(-t / (0.045 + 0.04 * s))
        env += 0.45 * np.exp(-((t - 0.16) / 0.07) ** 2)                      # water closing behind the shin
        nz = r.standard_normal(n)
        sp = vsvf(nz, 380 + 1900 * s * np.exp(-t / 0.07), 0.75, 1) + 0.30 * hp(nz, 2600, 1) * np.exp(-t / 0.05)
        add_st(dry, send, tp - 0.03, sp * env * np.clip(1 + 0.55 * lfo(r, 48, n), 0, 3), p, G * 0.95, G * 0.9 * W)
        m = r.poisson((75 + 130 * s) * (0.4 if halted else 1))
        q = r.gamma(2.2, 0.040, m)
        rad = r.lognormal(np.log(4.6), 0.62, m).clip(1.3, 24)
        bubbles(dry, send, tp - 0.03 + q, rad, G * 0.115 * rad ** 0.75 * r.uniform(0.1, 1, m) ** 2.5, p + r.normal(0, .2, m), 1, W, xi=r.uniform(0.02, 0.18, m))
        m = r.poisson(2.2)                                                    # one or two big hollow gulps
        bubbles(dry, send, tp + r.uniform(0.03, 0.2, m), r.uniform(11, 24, m), G * r.uniform(0.45, 0.95, m), p, 1, W, xi=0.25)
        # --- trickle: thrown droplets landing, water running off cloth
        m = r.poisson((26 + 42 * s) * (0.5 if halted else 1))
        q = 0.10 + r.exponential(0.24, m)
        bubbles(dry, send, tp + q, r.lognormal(np.log(1.7), 0.42, m).clip(0.75, 5), G * 0.34 * r.uniform(0.1, 1, m) ** 3,
                p + r.normal(0, .35, m), 1, W * 0.9, xi=0.15)
    # turning on the spot: slow displaced water
    for e in of(ev, "turn"):
        p, dist = locate(e["t"], e["x"], e["z"])
        dur = 1.0
        n = int(dur * SR)
        u = np.linspace(0, 1, n)
        en = np.sin(np.pi * u) ** 1.6 * np.clip(1 + 0.5 * lfo(r, 12, n), 0, 2)
        g = db(-27 if e["t"] < 20 else -24)
        add_st(dry, send, e["t"] + 0.05, vsvf(r.standard_normal(n), 260 + 420 * en, 1.0, 1) * en, p, g, g * 0.5)
        m = 26
        bubbles(dry, send, e["t"] + r.uniform(0.1, 1.2, m), r.lognormal(np.log(3.2), 0.5, m).clip(1.2, 12), g * 0.5 * r.uniform(0.1, 1, m) ** 2,
                p + r.normal(0, .3, m), 1, 0.6)
    return hp(dry, 45, 1), hp(send, 140, 1)


def layer_cloth(ev):
    """Heavy waterlogged wool: soft low rustle, tiny frictional crackle, no crisp highs."""
    r = rng(50)
    dry = np.zeros((N, 2))
    send = np.zeros(N)
    src = [(e, 1.0) for e in of(ev, "cloth")] + [(e, 0.55) for e in of(ev, "footstep")] + [(e, 1.5) for e in of(ev, "turn")]
    for e, k in src:
        if e["t"] > 27.0:
            continue
        s = float(np.clip(e["strength"], 0.1, 1.2)) * k
        p, dist = locate(e["t"], e["x"], e["z"])
        dur = r.uniform(0.22, 0.42) * (2.2 if e["type"] == "turn" else 1)
        n = int(dur * SR)
        u = np.linspace(0, 1, n)
        en = np.sin(np.pi * u ** 0.8) ** 1.5
        nz = r.standard_normal(n)
        grain = np.clip(lfo(r, 55, n), 0, 3) ** 1.6                          # fibres catching and releasing
        y = vsvf(nz, 520 + 900 * en * r.uniform(0.6, 1.1), 0.8, 1) * grain + 0.35 * vsvf(nz, 2300, 0.9, 1) * grain ** 1.5
        g = db(-32) * (0.4 + s) * (4 / max(dist, 3)) ** 0.5
        add_st(dry, send, e["t"] - 0.12, y * en, p, g, g * 0.25)
    return dry, send


LANTERN_MODES = np.array([612.0, 1043, 1571, 2210, 2987, 3866, 5120, 6840])


def creak(r, dur, f_lo=38, f_hi=120, speed=1.0):
    """Wire bail turning in its eyelet: stick-slip pulses through small iron modes."""
    n = int(dur * SR)
    u = np.linspace(0, 1, n)
    arch = np.sin(np.pi * u) ** 0.9
    rate = (f_lo + (f_hi - f_lo) * arch) * (1 + 0.16 * lfo(r, 25, n))
    ph = np.cumsum(rate) / SR
    trig = np.flatnonzero(np.diff(np.floor(ph)) > 0)
    x = np.zeros(n)
    x[trig] = r.uniform(0.3, 1.0, len(trig)) * arch[trig]
    y = np.zeros(n)
    for f, q, a in zip(LANTERN_MODES[:6] * speed * 0.92, (18, 26, 30, 34, 36, 38), (0.7, 1.0, 0.9, 0.7, 0.4, 0.25)):
        b_, a_ = signal.iirpeak(f, q, fs=SR)
        y += a * signal.lfilter(b_, a_, x) * q * 0.6
    return y / (np.max(np.abs(y)) + 1e-9)


def layer_lantern(ev):
    r = rng(60)
    dry = np.zeros((N, 2))
    send = np.zeros(N)
    for e in of(ev, "lantern_swing"):
        if e["t"] > T_RELEASE - 0.05:
            continue
        s = float(np.clip(e["strength"], 0.1, 1.2))
        p, dist = locate(e["t"], e["x"], e["z"])
        near = (4.0 / max(dist, 3)) ** 0.6
        if any(q["t"] < e["t"] and config.shot_of(q["t"]) == config.shot_of(e["t"]) for q in of(ev, "stop")):
            s *= 0.5                                                          # the hand has gone still: one or two tired creaks
        if r.uniform() < 0.45 + 0.4 * s:
            y = creak(r, r.uniform(0.16, 0.34), 30, 70 + 80 * s)
            g = db(-31) * (0.4 + 0.8 * s) * near * r.uniform(0.6, 1.1)
            add_st(dry, send, e["t"] - 0.12, y, p, g, g * 0.6)
        # rattle: pane against frame, cap against chimney
        for _ in range(r.poisson(0.6 + 5.5 * max(0, s - 0.35))):
            n = int(0.16 * SR)
            y = modes(LANTERN_MODES[2:] * r.uniform(0.96, 1.05), r.uniform(0.02, 0.10, 6), r.uniform(0.2, 1, 6), n, r)
            g = db(-36) * (0.3 + s) * near * r.uniform(0.2, 1)
            add_st(dry, send, e["t"] + r.normal(0.02, 0.07), y, p, g, g * 0.55)
    # flame: soft flutter and rare wick ticks, only close shots
    fl = auto([(0, -90), (5.9, -90), (6.2, -50), (11.9, -50), (12.2, -52), (15.5, -47), (17.9, -47), (18.1, -54), (23.9, -54), (24.2, -47), (27.0, -44),
               (27.1, -47), (27.85, -50), (27.9, -90), (30, -90)])
    y = unit(lp(r.standard_normal(N), 420, 1)) * np.clip(0.8 + 0.7 * lfo(r, 7), 0, 3)
    m = 90
    tk = np.sort(r.uniform(6.2, 27.8, m))
    for t0 in tk:
        k = int(r.uniform(0.0006, 0.003) * SR)
        add(y, t0, hp(r.standard_normal(k + 64), 900)[64:] * np.hanning(k), r.uniform(1, 9))
    dry += (y * fl)[:, None] * 0.9
    # slow motion: the bail slips through the fingers, the lantern falls. All pitched down and dulled.
    y = creak(r, 0.62, 9, 26, speed=0.42)
    add_st(dry, send, T_RELEASE - 0.04, lp(y, 1500, 2), 0.12, db(-21), db(-24))
    n = int((T_IMPACT - T_RELEASE) * SR)
    u = np.linspace(0, 1, n)
    en = u ** 2.2 * np.minimum(1, (1 - u) / 0.03) * (0.72 + 0.28 * np.sin(2 * np.pi * (2.0 * u + 3.2 * u * u)))
    for ch in range(2):
        w = vsvf(r.standard_normal(n), 130 + 520 * u ** 1.6, 1.6, 1) * en
        add(dry[:, ch], T_RELEASE, w, db(-13))
    for t0, g in ((T_RELEASE + 0.30, -36), (T_RELEASE + 0.57, -33)):
        k = int(0.4 * SR)
        add_st(dry, send, t0, lp(modes(LANTERN_MODES * 0.5, np.linspace(0.35, 0.1, 8), np.linspace(1, 0.2, 8), k, r), 2200), 0.1, db(g), db(g))
    return dry, send


def breath(r, dur, kind, s):
    """Formant filtered turbulence. kind: 'in', 'out', 'gasp'."""
    n = int(dur * SR)
    u = np.linspace(0, 1, n)
    nz = r.standard_normal(n)
    if kind == "in":
        en = np.minimum(1, u / 0.55) ** 1.4 * np.minimum(1, (1 - u) / 0.16)
        F, B, A = (560, 1420, 2620, 3900, 6100), (260, 220, 330, 500, 1400), (0.35, 1.0, 0.8, 0.5, 0.35)
        shift = 1 + 0.14 * u
    elif kind == "gasp":
        en = np.minimum(1, u / 0.20) ** 1.2 * (1 - 0.25 * u) * np.minimum(1, (1 - u) / 0.05)
        F, B, A = (640, 1560, 2750, 4100, 6500), (240, 200, 300, 500, 1500), (0.5, 1.0, 0.9, 0.6, 0.45)
        shift = 1 + 0.22 * np.sqrt(u)
    else:
        en = np.minimum(1, u / 0.12) * (1 - u) ** 1.25
        F, B, A = (480, 1180, 2380, 3500, 5200), (240, 220, 330, 500, 1500), (0.8, 1.0, 0.55, 0.3, 0.14)
        shift = 1 - 0.10 * u
    trem = 1 + (0.10 + 0.22 * s) * np.sin(2 * np.pi * np.cumsum(7.5 + 1.2 * lfo(r, 3, n)) / SR) + 0.12 * lfo(r, 24, n)
    y = np.zeros(n)
    for f, b, a in zip(F, B, A):
        y += a * vsvf(nz, f * shift * r.uniform(0.97, 1.03), f / b, 1) * np.sqrt(400 / b)
    y = unit(y) * en * np.clip(trem, 0.1, 2)
    return hp(y, 180, 1)


def layer_breath(ev):
    r = rng(70)
    dry = np.zeros((N, 2))
    send = np.zeros(N)
    for e in of(ev, "breath_in", "breath_out", "gasp"):
        if e["t"] >= 27.7:
            continue
        s = float(np.clip(e["strength"], 0.1, 1.0))
        shot = config.shot_of(e["t"])
        p = 0.0 if e["x"] == 0 and e["z"] == 0 else locate(e["t"], e["x"], e["z"])[0] * 0.5
        near = 1.0 if e["x"] == 0 and e["z"] == 0 else (3.0 / max(locate(e["t"], e["x"], e["z"])[1], 2.0)) ** 0.7
        g = near * db({2: -33, 3: -30.5, 4: -31, 5: -30}[shot] if shot > 1 else -90) * (0.55 + 0.65 * s)
        if e["type"] == "breath_in":
            y = breath(r, 0.75 - 0.35 * s, "in", s)
        elif e["type"] == "breath_out":
            y = breath(r, 1.05 - 0.45 * s, "out", s)
        else:
            y = breath(r, 0.24, "gasp", 0.8)
            # the throat closing on it: two tiny glottal catches
            k = np.zeros(int(0.05 * SR))
            k[10] = 1.0
            k[10 + int(0.011 * SR)] = 0.55
            click = sum(signal.lfilter(*signal.iirpeak(f, q, fs=SR), k) * q for f, q in ((520, 6), (1450, 9), (2700, 10)))
            y = np.concatenate([y, np.zeros(len(k))])
            y[-len(k) - 200:-200] += click * 3.0
            g = near * db(-22 + 26 * (s - 0.95))
        add_st(dry, send, e["t"], y, p, g, g * 0.16)
    return dry, send


def layer_metal():
    """Something enormous brushes hanging iron, far away: inharmonic, slow to speak, slow to die."""
    r = rng(80)
    dry = np.zeros((N, 2))
    send = np.zeros(N)
    t0 = REVEAL_SHOT4
    n = int(min(6.9, T_BLACK + 0.2 - t0) * SR)
    t = np.arange(n) / SR
    f0 = 103.0                                                           # tritone area of the drone root
    ratios = (0.5, 1.0, 1.183, 1.506, 2.0, 2.514, 2.662, 3.011, 4.166, 5.433, 6.79, 8.21)
    amps = (0.8, 1.0, 0.8, 0.55, 0.7, 0.42, 0.38, 0.33, 0.2, 0.13, 0.08, 0.05)
    y = np.zeros((n, 2))
    for i, (q, a) in enumerate(zip(ratios, amps)):
        t60 = 9.0 / (1 + 0.55 * i)
        speak = 1 - np.exp(-t / (0.32 / (1 + 0.25 * i)))                 # brushed, not struck
        for c, det in enumerate((-1, 1)):
            f = f0 * q * (1 + det * r.uniform(0.0008, 0.0035))
            y[:, c] += a * np.sin(2 * np.pi * f * t + r.uniform(0, 6.28)) * 10 ** (-3 * t / t60) * speak
            y[:, 1 - c] += 0.5 * a * np.sin(2 * np.pi * f * t + r.uniform(0, 6.28)) * 10 ** (-3 * t / t60) * speak
    # scrape that excites it
    m = int(0.9 * SR)
    u = np.linspace(0, 1, m)
    sc = np.zeros(m)
    nz = r.standard_normal(m) * np.clip(lfo(r, 45, m), 0, 3) ** 2
    for q in (4.166, 5.433, 6.79, 8.21, 11.3, 14.9):
        b_, a_ = signal.iirpeak(f0 * q, 35, fs=SR)
        sc += signal.lfilter(b_, a_, nz) * 5
    sc *= np.sin(np.pi * u ** 0.7) ** 2
    g = db(-19)
    for c in range(2):
        add(dry[:, c], t0 - 0.10, lp(y[:, c], 2200, 1), g * 0.40 * (1.15 if c == 0 else 0.8))
    add(send, t0 - 0.10, lp(y.mean(1), 2200, 1), g * 0.62)
    add_st(dry, send, t0 - 0.45, lp(sc, 2600, 1), -0.55, g * 0.12, g * 0.5)
    # a single faint answer, from the other side, before the final turn
    k = int(2.4 * SR)
    add(send, 24.55, lp(y[:k, 0], 900, 1) * np.linspace(1, 0, k), db(-31))
    # and the faintest memory of it when the figure is first seen
    add(send, 12.5, lp(y[:int(3 * SR), 1], 700, 1) * np.linspace(1, 0, int(3 * SR)), db(-33))
    return dry, send


def layer_impact():
    """T_IMPACT: the lantern goes into the water, heard in slow motion and through shock. Everything dies at T_BLACK."""
    r = rng(90)
    dry = np.zeros((N, 2))
    send = np.zeros(N)
    t0 = T_IMPACT
    n = int(0.6 * SR)
    t = np.arange(n) / SR
    f = 34 + 62 * np.exp(-t / 0.05)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.17) * np.minimum(1, t / 0.005)
    boom += 0.45 * np.sin(2 * np.pi * np.cumsum(2.02 * f) / SR + 0.4) * np.exp(-t / 0.12) * np.minimum(1, t / 0.004)
    boom += 0.22 * np.sin(2 * np.pi * np.cumsum(3.1 * f) / SR) * np.exp(-t / 0.08) * np.minimum(1, t / 0.004)
    add_st(dry, send, t0, np.tanh(1.5 * boom), 0.05, db(-9.5), db(-15))
    # slowed plunge: noise sheet opening then closing
    for ch in range(2):
        nz = r.standard_normal(n)
        en = np.minimum(1, t / 0.018) * (0.75 * np.exp(-t / 0.10) + 0.5 * np.exp(-((t - 0.20) / 0.10) ** 2))
        y = vsvf(nz, 230 + 1300 * np.exp(-t / 0.10), 0.7, 1) + 0.12 * hp(nz, 2500, 1) * np.exp(-t / 0.08)
        add(dry[:, ch], t0, y * en * np.clip(1 + 0.45 * lfo(r, 26, n), 0, 3), db(-9.5))
    # cavity collapse: big slow bubbles, then the cloud at 0.6 speed
    bubbles(dry, send, t0 + np.array([0.07, 0.15, 0.24, 0.33]), (24, 17, 29, 13), (0.20, 0.15, 0.17, 0.08), (0.0, 0.25, -0.2, 0.1), 1, 0.4, xi=0.30, ring=1.3, speed=0.7)
    m = 330
    q = r.gamma(2.2, 0.075, m)
    rad = r.lognormal(np.log(5.0), 0.6, m).clip(1.6, 22)
    bubbles(dry, send, t0 + q, rad, 0.0075 * rad ** 0.75 * r.uniform(0.15, 1, m) ** 1.4, r.normal(0, .35, m), 1, 0.4, xi=r.uniform(0.05, 0.25, m), speed=0.62)
    # lantern body: glass and tin, swallowed
    y = lp(modes(LANTERN_MODES * 0.55, np.linspace(0.30, 0.07, 8), np.linspace(1, 0.35, 8), n, r), 2600, 1)
    add_st(dry, send, t0 + 0.004, y, 0.08, db(-27), db(-27))
    # hiss of the flame dying
    en = np.minimum(1, np.maximum(t - 0.03, 0) / 0.02) * np.exp(-np.maximum(t - 0.05, 0) / 0.13)
    spit = np.clip(0.55 + 0.75 * lfo(r, 70, n), 0, 3) ** 1.5
    for ch in range(2):
        h = vsvf(r.standard_normal(n), 5600 - 3000 * np.clip(t / 0.4, 0, 1), 0.8, 1) * en * spit
        add(dry[:, ch], t0, h, db(-18.5))
    return dry, send


# ====================================================================================================== the whisper
# "you answered" : /j u . ae n s er d/. Times in seconds from T_WHISPER. Whispered formants (F1 raised most, then F2).
# Each row: time, F1, F2, F3, F4, aspiration level dB, B1
WHISPER_SEED = 112
WHISPER = dict(
    track=[
        # t      F1    F2    F3    F4   level   B1  air      (level = A-weighted output level re the stressed vowel;
        (0.000, 330, 2420, 3150, 3800, -40, 190, -12),    #  air = share of fine tooth/lip turbulence above 3.5 kHz)
        (0.040, 335, 2400, 3120, 3800, -13, 190, -11),    # /j/
        (0.085, 350, 2200, 2880, 3750, -8, 190, -14),
        (0.130, 380, 1780, 2560, 3650, -6, 180, -19),
        (0.175, 415, 1420, 2420, 3550, -5, 180, -23),     # /u/, fronted as in unstressed "you"
        (0.215, 430, 1340, 2420, 3550, -7, 190, -24),
        (0.243, 560, 1520, 2480, 3600, -17, 230, -22),    # glottis tightens: a new word begins
        (0.266, 700, 1860, 2600, 3700, -5, 230, -19),
        (0.300, 810, 1890, 2640, 3750, 0.3, 210, -18),    # /ae/, stressed, never quite still
        (0.340, 870, 1840, 2620, 3750, 0, 210, -18),
        (0.385, 860, 1770, 2600, 3750, -1.2, 215, -18),
        (0.430, 750, 1730, 2640, 3750, -4, 230, -19),
        (0.462, 580, 1720, 2680, 3800, -13, 380, -15),    # /n/: quiet nostril air, broad low resonance (a narrow one hums)
        (0.512, 540, 1700, 2720, 3800, -16, 420, -13),
        (0.545, 450, 1720, 2720, 3800, -26, 260, -18),    # /s/ (mostly the fricative branch below)
        (0.650, 430, 1620, 2400, 3500, -28, 200, -20),
        (0.685, 505, 1460, 1920, 3350, -8, 190, -22),     # /er/: F3 dives onto F2
        (0.730, 540, 1420, 1790, 3300, -4, 180, -24),
        (0.780, 525, 1450, 1850, 3300, -6, 180, -24),
        (0.812, 430, 1640, 2300, 3500, -14, 210, -22),
        (0.830, 340, 1780, 2620, 3700, -48, 210, -20),    # /d/ closure
        (0.866, 340, 1800, 2700, 3750, -48, 210, -16),
        (0.876, 400, 1780, 2700, 3750, -12.5, 230, -13),  # soft release
        (0.905, 460, 1680, 2640, 3700, -19, 270, -16),
        (0.945, 490, 1600, 2600, 3700, -60, 270, -18),
    ],
    nasal=[(0.0, 0), (0.31, 0), (0.42, 0.40), (0.462, 1.0), (0.520, 1.0), (0.545, 0.0), (1.0, 0)],      # velum opening 0..1
    fric=[(0.0, -80), (0.495, -60), (0.530, -13), (0.570, -3.5), (0.625, -2.5), (0.650, -8), (0.685, -36), (0.74, -80), (1.0, -80)],
    fric_shift=[(0.0, 0.92), (0.52, 0.92), (0.60, 1.0), (0.68, 0.90), (1.0, 0.90)],
    burst_t=0.866, burst_db=-7,
    tilt=4000.0, low=330.0, bw=0.95,
    end=0.945,
)


@njit(cache=True)
def _cascade(x, F, B, nas):
    """Formant resonators in series (each an analog-matched 2-pole low-pass, unity at DC) + nasal pole/zero pair."""
    n, m = F.shape
    y = x.copy()
    fs = 48000.0
    for k in range(m):
        s1 = 0.0
        s2 = 0.0
        for i in range(n):
            g = np.tan(np.pi * F[i, k] / fs)
            q = B[i, k] / F[i, k]
            a1 = 1.0 / (1.0 + g * (g + q))
            v3 = y[i] - s2
            v1 = a1 * (s1 + g * v3)
            v2 = s2 + g * v1
            s1 = 2 * v1 - s1
            s2 = 2 * v2 - s2
            y[i] = v2
    s1 = 0.0
    s2 = 0.0
    fp = 330.0
    bp_ = 330.0
    g = np.tan(np.pi * fp / fs)
    q = bp_ / fp
    a1 = 1.0 / (1.0 + g * (g + q))
    for i in range(n):
        fz = fp + (1080.0 - fp) * nas[i] ** 1.5         # the zero leaves the pole as the velum opens
        bz = bp_ + 220.0 * nas[i]
        v3 = y[i] - s2
        v1 = a1 * (s1 + g * v3)
        v2 = s2 + g * v1
        s1 = 2 * v1 - s1
        s2 = 2 * v2 - s2
        h = y[i] - q * v1 - v2
        r = fz / fp
        y[i] = (h + bz / fp * v1 + r * r * v2) / (r ** 1.2)
    return y


def _aweight(f):
    f2 = np.maximum(f, 1.0) ** 2
    return 1.2589 * 12194.0 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))


def _tract_level(F, B, nas, tilt, low):
    """Expected A-weighted output level of the formant cascade for each control frame (analytic, so the loudness contour
    in WHISPER is what actually comes out, whatever the formants do)."""
    f = np.linspace(60, 9000, 360)
    s = 1j * f[None, :]
    H = np.ones((F.shape[0], len(f)), complex)
    for k in range(F.shape[1]):
        F0, B0 = F[:, k:k + 1], B[:, k:k + 1]
        H *= F0 ** 2 / (s ** 2 + B0 * s + F0 ** 2)
    fp, bw = 330.0, 330.0
    fz = (fp + (1080.0 - fp) * nas ** 1.5)[:, None]
    r = fz / fp
    H *= (s ** 2 + (bw + 220 * nas[:, None]) * s + fz ** 2) / (s ** 2 + bw * s + fp ** 2) / r ** 1.2
    S = 1 / np.sqrt(1 + (f / tilt) ** 2) * f / np.sqrt(f ** 2 + low ** 2)
    return np.sqrt(np.mean(np.abs(H * S * _aweight(f)) ** 2, axis=1))


def whisper_voice(spec=None, voiced=False, seed=100, stretch=1.0, scale=1.0, jitter=1.0):
    """Dry mono whisper at 48 kHz. voiced=True renders the same articulation with a glottal pulse train instead of
    turbulence: used only to verify the articulation with speech recognisers, never in the film."""
    sp = dict(WHISPER)
    if spec:
        sp.update(spec)
    r = rng(seed)
    n = int((sp["end"] * stretch + 0.02) * SR)
    t = np.arange(n) / SR / stretch
    k = np.array(sp["track"], float)
    c = [PchipInterpolator(k[:, 0], k[:, i])(np.clip(t, 0, k[-1, 0])) for i in range(1, 8)]
    wob = lambda a, rate: 1 + jitter * a * lfo(r, rate, n)                 # living tract: small slow formant wander
    F = np.stack([c[0] * wob(.014, 9), c[1] * wob(.010, 8), c[2] * wob(.009, 8), c[3] * wob(.009, 7),
                  4600 * wob(.01, 6), 5700 * wob(.01, 6), 6900 * wob(.01, 6), 8200 * wob(.01, 6)], 1)
    F *= scale
    one = np.ones(n)
    nas = np.clip(PchipInterpolator(*np.array(sp["nasal"], float).T)(t), 0, 1)
    B = np.stack([c[5] * (1 + 0.4 * nas), 125 + 70 * nas, 175 + 70 * nas, 240 * one, 320 * one, 450 * one, 650 * one, 900 * one], 1)
    B *= sp.get("bw", 1.0)
    tilt, low = sp.get("tilt", 2600.0), sp.get("low", 170.0)
    if voiced:
        f0 = 118 - 22 * t
        ph = np.cumsum(f0) / SR
        src = np.zeros(n)
        src[np.flatnonzero(np.diff(np.floor(ph)) > 0)] = 1.0
        src = unit(np.diff(lp(signal.lfilter([1], [1, -0.985], src), 1600, 1), prepend=0)) + 0.02 * r.standard_normal(n)
    else:
        src = unit(hp(lp(r.standard_normal(n), tilt, 1), low, 1))
        # turbulence is not stationary: fast shallow flicker plus slower lung/tongue unevenness
        src *= np.clip(1 + jitter * (0.13 * lfo(r, 70, n) + 0.10 * lfo(r, 18, n)), 0.2, 2)
    step = 240
    lev = np.interp(np.arange(n), np.arange(0, n, step), _tract_level(F[::step], B[::step], nas[::step], tilt, low))
    A = db(c[4]) / lev
    y = _cascade(src * A, F, B, nas)
    # air: weak broadband turbulence at teeth and lips riding on the vowels, gives the "in your ear" sheen up to 10 kHz
    nz = r.standard_normal(n) * np.clip(1 + jitter * 0.2 * lfo(r, 45, n), 0, 2)
    air = sum(g * vsvf(nz, f * scale * c[3] / 3700, q, 1) for f, q, g in ((3750, 7, 1.0), (4700, 7, .85), (5900, 6, .7), (7300, 5, .55), (9100, 4, .38)))
    ref = np.sqrt(np.mean(y[(t > 0.30) & (t < 0.39)] ** 2)) + 1e-9          # level of the stressed vowel
    y += unit(air) * db(c[4] + c[6]) * ref * 1.6
    # /s/ : jet on the teeth, front cavity only
    fr = np.array(sp["fric"], float)
    af = db(PchipInterpolator(fr[:, 0], fr[:, 1])(np.clip(t, 0, fr[-1, 0])))
    sh = PchipInterpolator(*np.array(sp["fric_shift"], float).T)(t)
    nz = r.standard_normal(n) * np.clip(1 + jitter * 0.13 * lfo(r, 60, n), 0, 2)
    s = 1.0 * vsvf(nz, 5200 * sh, 6.0, 1) + 0.9 * vsvf(nz, 6900 * sh, 5.5, 1) + 0.42 * vsvf(nz, 9000 * sh, 4.0, 1) + 0.10 * vsvf(nz, 2700 * one, 6.0, 1)
    s = lp(hp(s, 3000, 1), 10500, 2)
    y += unit(s) * af * ref
    # /d/ release: soft tongue-tip burst
    m = int(0.018 * SR)
    b = r.standard_normal(m) * np.exp(-np.arange(m) / (0.0050 * SR)) * np.minimum(1, np.arange(m) / 40)
    b = bp(np.concatenate([b, np.zeros(400)]), 2400, 5600, 1)
    add(y, sp["burst_t"] * stretch, b / np.max(np.abs(b)), ref * 3.0 * db(sp["burst_db"]))
    k = int(0.02 * SR)
    y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    y[:240] *= np.linspace(0, 1, 240)
    return y


def layer_whisper():
    """Close-mic placement: at the left ear, proximity warmth, almost no room."""
    y = whisper_voice(seed=WHISPER_SEED)
    y /= np.max(np.abs(y))
    # underneath, hardly separable: the same words from a much larger throat, a few milliseconds late
    big = whisper_voice(seed=WHISPER_SEED + 50, scale=0.84)
    big = lp(big / np.max(np.abs(big)), 3000, 1)
    k = int(0.009 * SR)
    y[k:] += db(-16) * big[:len(y) - k]
    y = y + 0.35 * lp(y, 260, 1)                                             # proximity effect
    y = np.tanh(1.7 * y / np.max(np.abs(y)))                                 # rounds off the noise crests: denser, closer
    n = len(y) + int(0.16 * SR)
    m = np.zeros(n)
    m[:len(y)] = y
    out = np.zeros((n, 2))
    out[:, 0] = m
    itd = int(0.00038 * SR)
    far = 0.55 * lp(m, 3800, 1) + 0.12 * m
    out[itd:, 1] = far[:-itd] * 0.72
    # a breath of space: a few reflections off a shoulder and a wall, then nothing
    r = rng(101)
    for ch in range(2):
        for d, a in ((0.0031, 0.05), (0.0067, 0.035), (0.0118, 0.028), (0.019, 0.02)):
            k = int(d * SR * (1.0 + 0.13 * ch))
            out[k:, ch] += lp(m, 4200, 1)[:-k] * a
        ir = r.standard_normal(int(0.14 * SR)) * 10 ** (-3 * np.arange(int(0.14 * SR)) / SR / 0.16)
        ir = lp(ir / np.sqrt(np.sum(ir ** 2)), 3500, 1)
        out[:, ch] += 0.035 * signal.fftconvolve(m, ir)[:n]
    fade = int(0.03 * SR)
    out[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None] ** 2
    out *= db(-10.0) / np.max(np.abs(out))
    full = np.zeros((N, 2))
    i = int(round(T_WHISPER * SR))
    e = min(int(29.97 * SR), i + n)                                          # truly silent again before the last frame
    out = out[:e - i]
    out[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade))[:, None] ** 2
    full[i:e] = out
    return full


# ====================================================================================================== metering
def k_weight(x):
    """ITU-R BS.1770-4 K-weighting at 48 kHz."""
    y = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585], x, axis=0)
    return signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], y, axis=0)


def lufs(x, a=0.0, b=None):
    z = k_weight(x)[int(a * SR):None if b is None else int(b * SR)]
    w, h = int(0.4 * SR), int(0.1 * SR)
    if len(z) < w:
        return -99.0
    e = np.array([np.mean(z[i:i + w] ** 2, axis=0).sum() for i in range(0, len(z) - w + 1, h)]) + 1e-15
    L = -0.691 + 10 * np.log10(e)
    g = e[L > -70]
    if len(g) == 0:
        return -99.0
    rel = -0.691 + 10 * np.log10(g.mean()) - 10
    g = e[(L > -70) & (L > rel)]
    return float(-0.691 + 10 * np.log10(g.mean()))


def true_peak(x):
    return float(max(np.max(np.abs(signal.resample_poly(x[:, c], 4, 1))) for c in range(x.shape[1])))


def todb(v):
    return float(20 * np.log10(max(float(v), 1e-10)))


@njit(cache=True)
def _limit_env(need, rel):
    n = len(need)
    y = np.empty(n)
    g = 1.0
    for i in range(n):
        g = need[i] if need[i] < g else g + (1.0 - g) * rel
        g = min(g, need[i])
        y[i] = g
    return y


def limiter(x, ceiling_db=-1.6, look=0.004, release=0.18):
    c = db(ceiling_db)
    pk = np.max(np.abs(x), axis=1)
    need = np.minimum(1.0, c / np.maximum(pk, 1e-9))
    k = int(look * SR)
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    need = minimum_filter1d(need, 2 * k + 1)
    g = _limit_env(need, 1.0 / (release * SR))
    return x * uniform_filter1d(g, k)[:, None]


def write_wav24(path, x):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    q = np.clip(np.round(x * 8388607.0), -8388608, 8388607).astype("<i4")
    b = q.reshape(-1, 1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(3)
        f.setframerate(SR)
        f.writeframes(b)


def read_wav24(path):
    with wave.open(path, "rb") as f:
        assert f.getsampwidth() == 3
        n, c = f.getnframes(), f.getnchannels()
        b = np.frombuffer(f.readframes(n), np.uint8).reshape(-1, 3)
    q = np.zeros((len(b), 4), np.uint8)
    q[:, 1:] = b
    return (q.view("<i4")[:, 0] / 2147483648.0).reshape(n, c), n


# ====================================================================================================== mix
TARGET_LUFS = -20.0


def scene_automation(name):
    """Post-reverb fader moves: the hush of the turn (shot 3) and the freeze after the lantern slips (shot 5)."""
    if name in ("impact", "held", "lantern"):
        return np.ones(N)
    if name == "drone":                                    # when it is gone it is gone: its reverberation is pulled out too
        return auto([(0, 0), (15.35, 0), (16.1, -13), (17.8, -15), (18.0, 0), (26.88, 0), (27.0, -8), (27.16, -27), (27.8, -31), (30, -31)])
    k = [(0, 0), (26.6, 0), (26.95, -3), (27.12, -17), (27.8, -19), (28.0, -14), (30, -14)]
    if name in ("ambience", "metal", "drips"):
        k = [(0, 0), (15.2, 0), (16.0, -7 if name != "drips" else 0), (17.6, -7 if name != "drips" else 0), (18.0, 0)] + k[1:]
    if name == "wading":
        k = [(0, 0), (15.4, 0), (16.2, -5), (17.8, -5), (18.0, 0)] + k[1:]
    return auto(k)


def render(path=os.path.join(config.OUT, "soundtrack.wav"), stems=True, report=False, verbose=True):
    t_start = time.time()
    ev, src = load_events()
    cathedral_ir()
    jobs = [("ambience", layer_ambience), ("drone", layer_drone), ("held", layer_held), ("drips", layer_drips), ("wading", lambda: layer_wading(ev)),
            ("cloth", lambda: layer_cloth(ev)), ("lantern", lambda: layer_lantern(ev)), ("breath", lambda: layer_breath(ev)),
            ("metal", layer_metal), ("impact", layer_impact)]
    gate = np.ones(N)                                                       # everything dies at T_BLACK, 7 ms fade
    i0, k = int(round(T_BLACK * SR)), int(0.007 * SR)
    gate[i0:i0 + k] = np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    gate[i0 + k:] = 0.0
    head = np.minimum(1.0, T / 0.05)
    out = {}
    for name, fn in jobs:
        t1 = time.time()
        d, s = fn()
        x = (d + reverb(s)) * (scene_automation(name) * gate * head * db(MIX[name]))[:, None]
        out[name] = hp(x, 22, 2) * gate[:, None]
        if verbose:
            print(f"  {name:9s} {time.time() - t1:5.1f}s  peak {todb(np.max(np.abs(x))):6.1f} dB", flush=True)
    bus = sum(out.values())
    wh = layer_whisper()
    g = db(TARGET_LUFS - lufs(bus + 0.0))
    for _ in range(3):                                                      # limiter and loudness interact slightly
        pre = limiter(bus * g) * gate[:, None]
        g *= db(TARGET_LUFS - lufs(pre + wh))
    mix = limiter(bus * g) * gate[:, None] + wh
    assert mix.shape == (N, 2) and np.isfinite(mix).all()
    write_wav24(path, mix)
    if stems:
        for name, x in out.items():
            write_wav24(os.path.join(STEMS, name + ".wav"), np.clip(x * g, -1, 1))
        write_wav24(os.path.join(STEMS, "whisper.wav"), wh)
    res = verify(path)
    res["events"] = src
    res["gain_db"] = todb(g)
    if verbose:
        for a, b in res.items():
            print(f"  {a}: {b}")
        print(f"audio.render: {path}  ({time.time() - t_start:.1f}s, events: {src})", flush=True)
    if report:
        plot_overview(mix, out, g, wh)
    return path


def verify(path):
    x, n = read_wav24(path)
    i0, i1 = int(round((T_BLACK + 0.010) * SR)), int(round(T_WHISPER * SR))
    r = dict(samples=n, exact=bool(n == 1440000), channels=x.shape[1], finite=bool(np.isfinite(x).all()),
             true_peak_db=round(todb(true_peak(x)), 2), lufs=round(lufs(x), 2),
             silence_after_black=bool(np.all(x[i0:i1] == 0.0)), whisper_peak_db=round(todb(np.max(np.abs(x[i1:]))), 2),
             tail_silent=bool(np.all(x[-int(0.02 * SR):] == 0)))
    r["per_shot"] = {s: dict(lufs=round(lufs(x, a, min(b, T_BLACK)), 1), peak=round(todb(np.max(np.abs(x[int(a * SR):int(min(b, T_BLACK) * SR)]))), 1))
                     for s, (a, b) in config.SHOTS.items()}
    r["windows"] = {f"{a}-{b}": round(lufs(x, a, b), 1) for a, b in ((12.5, 15.2), (16.0, 17.0), (17.0, 18.0), (20, 21), (21.3, 22.8), (25.2, 26.2),
                                                                    (26.2, 26.9), (27.15, 27.85), (27.88, 28.35), (28.95, 29.9))}
    return r


def plot_overview(mix, out, g, wh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(16, 12), gridspec_kw=dict(height_ratios=[1, 2.4, 1.8]))
    m = mix.mean(1)
    ax[0].plot(T[::60], mix[::60, 0], lw=.4)
    ax[0].plot(T[::60], mix[::60, 1], lw=.4)
    ax[0].set_ylim(-1, 1)
    f, tt, S = signal.stft(m, SR, nperseg=4096, noverlap=3072)
    ax[1].pcolormesh(tt, f, 20 * np.log10(np.abs(S) + 1e-7), vmin=-105, vmax=-25, cmap="magma", shading="auto")
    ax[1].set_yscale("symlog", linthresh=200)
    ax[1].set_ylim(20, 16000)
    w = int(0.1 * SR)
    for name, x in list(out.items()) + [("whisper", wh / g)]:
        e = np.sqrt(np.mean((x[:N // w * w] * g).reshape(-1, w, 2) ** 2, axis=(1, 2)))
        ax[2].plot((np.arange(len(e)) + .5) * 0.1, 20 * np.log10(e + 1e-6), label=name, lw=1)
    ax[2].set_ylim(-80, -5)
    ax[2].legend(ncol=5, fontsize=8)
    for a in ax:
        a.set_xlim(0, 30)
        for s in (6, 12, 18, 24, T_RELEASE, T_IMPACT, T_BLACK, T_WHISPER):
            a.axvline(s, color="c", lw=.5)
        a.set_xticks(range(0, 31))
    fig.tight_layout()
    fig.savefig(os.path.join(config.ROOT, "log", "audio_overview.png"), dpi=75)
    plt.close(fig)


if __name__ == "__main__":
    render(report="--report" in sys.argv)
