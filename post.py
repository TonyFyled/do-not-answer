"""Film finishing: exposure, halation/bloom, lens character, filmic tone curve, grain, vignette."""
import numpy as np, cv2
import config as C, lighting as L

GAIN = 1.0
VIG = .42; CA = .00055; GRAIN = .0135; BLOOM = (.050, .030, .018); HALATION = .045
def _blur(a, s): return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REPLICATE)

def bloom(h):
    H, W = h.shape[:2]; k = W / 1920.; q = cv2.resize(np.minimum(h, 40.), (W // 4, H // 4), interpolation=cv2.INTER_AREA); out = np.zeros_like(q)
    for w, s in zip(BLOOM, (3., 11., 38.)): out += w * _blur(q, s * k)
    lum = q @ np.array([.3, .6, .1], 'f4'); hot = np.maximum(lum - 1.2, 0); hal = _blur(hot, 7. * k)[..., None] * np.array([1., .28, .06], 'f4') * HALATION + _blur(hot, 26. * k)[..., None] * np.array([1., .33, .10], 'f4') * HALATION * .5
    return h * (1 - sum(BLOOM)) + cv2.resize(out + hal, (W, H), interpolation=cv2.INTER_LINEAR)

def tonemap(x):
    """Filmic curve (Hable-style shoulder with a soft toe) applied with slight channel crosstalk, like print stock."""
    m = np.array([[.90, .07, .03], [.05, .90, .05], [.03, .09, .88]], 'f4'); x = np.maximum(x @ m.T, 0)
    A, B, Cc, D, E_, F = .22, .30, .10, .20, .010, .30; f = lambda v: (v * (A * v + Cc * B) + D * E_) / (v * (A * v + B) + D * F) - E_ / F
    return np.clip(f(x * 2.) / f(11.2), 0, 1)

_cache = {}
def lens(H, W):
    if (H, W) in _cache: return _cache[(H, W)]
    y, x = np.mgrid[0:H, 0:W].astype('f4'); u, v = (x - W / 2 + .5) / (W / 2), (y - H / 2 + .5) / (W / 2); r2 = u * u + v * v; vig = 1 / (1 + VIG * r2 * 1.6) ** 2; maps = []
    for s in (1 + CA, 1 - CA): f = 1 + (s - 1) * (.3 + r2); maps.append(((u * f) * W / 2 + W / 2 - .5, (v * f) * W / 2 + H / 2 - .5))
    _cache[(H, W)] = (vig[..., None], maps); return _cache[(H, W)]

def grain(H, W, i):
    r = np.random.Generator(np.random.PCG64(4000 + i)); k = max(W / 1920., .5); g = r.standard_normal((H, W, 3), dtype='f4'); g = .75 * g.mean(2, keepdims=True) * 1.7 + .25 * g; g = _blur(g, .62 * k); return g / g.std()

def grade(x):
    """Pull the blues toward steel/teal and mute saturation in the shadows; keep the flame warm."""
    l = (x @ np.array([.25, .65, .10], 'f4'))[..., None]; cold = np.clip((x[..., 2:] - x[..., :1]) / (x[..., 2:] + 1e-5), 0, 1); s = 1 - .34 * cold
    y = l + (x - l) * s; return y * (1 + cold * np.array([-.06, .07, -.12], 'f4'))

def finish(hdr, i):
    """HDR linear -> uint8 RGB for film frame i."""
    H, W = hdr.shape[:2]; t = i / C.FPS
    if t >= C.T_BLACK: return np.zeros((H, W, 3), 'u1')
    x = np.nan_to_num(hdr.astype('f4'), nan=0, posinf=40, neginf=0) * L.EXPOSURE[C.shot_of(t)] * GAIN; x = grade(bloom(x)); vig, maps = lens(H, W)
    x = np.stack([cv2.remap(x[..., 0], *maps[0], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), x[..., 1], cv2.remap(x[..., 2], *maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)], -1) * vig
    y = tonemap(x); y = np.where(y < .0031308, y * 12.92, 1.055 * np.power(np.maximum(y, 1e-7), 1 / 2.4) - .055); l = y.mean(2, keepdims=True)
    y = y + grain(H, W, i) * GRAIN * (.45 + 1.1 * np.sqrt(np.clip(l, 0, 1))) * np.clip(1.15 - l, 0, 1); y = .012 * np.array([.6, .8, 1.15], 'f4') * (1 - l) + y * (1 - .006); fade = .12 + .88 * np.clip((t + 1 / 60) / .7, 0, 1) ** 1.5; return (np.clip(y * fade, 0, 1) * 255 + .5).astype('u1')
