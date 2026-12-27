"""DO NOT ANSWER - central configuration (single source of truth).

World: metres, right handed, +Y up. The nave runs along Z: entrance at +Z, altar at -Z.
Water surface is the plane y = 0. Flooded floor is y = FLOOR_Y.
"t" everywhere is FILM TIME in seconds, 0..30. world_time(t) handles the slow-motion fall.
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "cache")
OUT = os.path.join(ROOT, "out")
STILLS = os.path.join(ROOT, "stills")
SEED = 7

# ---------------------------------------------------------------- film
DURATION = 30.0
FPS = 60
N_FRAMES = 1800
SHOTS = {1: (0.0, 6.0), 2: (6.0, 12.0), 3: (12.0, 18.0), 4: (18.0, 24.0), 5: (24.0, 30.0)}
T_BLACK = 28.35          # picture is pure black, all sound cut, from here on
T_WHISPER = 28.95        # onset of "you answered"
ROUGH = dict(size=(960, 540), samples=2)
FINAL = dict(size=(1920, 1080), samples=0)          # 0 = adaptive, see samples_for
def samples_for(i):
    """Sub-samples (shutter + lens + pixel) for film frame i of the final render: spent where the picture moves."""
    t = i / FPS
    return 12 if 27.0 <= t <= 27.86 else 10 if 15.65 <= t <= 16.65 else 6 if t >= SHOTS[5][0] else 4

def shot_of(t):
    for k, (a, b) in SHOTS.items():
        if a <= t < b:
            return k
    return 5

# ---------------------------------------------------------------- cathedral layout
WATER_Y = 0.0
FLOOR_Y = -0.42
BAY = 6.0                              # bay length along z
PILLAR_X = 5.5                         # nave arcade pillar centres at x = +-5.5
PILLAR_Z = [6.0 - BAY * i for i in range(11)]   # +6, 0, -6 ... -54
PILLAR_R = 0.80                        # overall half-width of the clustered shaft (base may reach 1.05)
AISLE_X = 11.0                         # inner face of outer aisle walls at x = +-11
AISLE_VAULT_Y = 9.5                    # apex of aisle vaults
VAULT_SPRING_Y = 15.0
VAULT_APEX_Y = 24.0
WEST_Z = 14.0                          # inner face of the west (entrance) wall
EAST_Z = -68.0                         # inner face of the east (altar) wall
STEPS_Z = (-56.0, -58.4)               # chancel steps rise from flooded floor (first riser at -56.0)
CHANCEL_Y = 0.63                       # chancel platform height above water
ALTAR_POS = (0.0, CHANCEL_Y, -63.5)
AISLE_CENTRE_HALF = 1.25               # clear central walkway |x| < 1.25
PEW_X = (1.35, 4.45)                   # pew blocks occupy 1.35 < |x| < 4.45
PEW_Z = (-2.5, -50.0)                  # from entrance side to altar side
PEW_PITCH = 1.15

# ---------------------------------------------------------------- lighting
MOON_DIR = np.array([0.46, 0.50, -0.73]); MOON_DIR = MOON_DIR / np.linalg.norm(MOON_DIR)  # towards the moon

# ---------------------------------------------------------------- material ids
MAT = dict(
    STONE_WALL=0, STONE_CARVED=1, WOOD=2, IRON=3, BRASS=4, WAX=5, CLOTH_ROTTEN=6, FLOOR=7, DEBRIS=8,
    COAT=10, TROUSERS=11, BOOT=12, SKIN_HUMAN=13, ENTITY_SKIN=14, LANTERN_METAL=15,
    LANTERN_GLASS=16, FLAME=17, DARK=18, SPLASH=19,
)

# ---------------------------------------------------------------- slow motion (shot 5)
T_RELEASE = 27.00        # lantern leaves the hand
T_IMPACT = 27.88         # lantern strikes the water (film time)
def world_time(t):
    """film time -> world (physics) time. 1:1 except the fall/splash, which runs slower."""
    t = np.asarray(t, dtype=float)
    keys_f = np.array([0.0, 26.85, 27.00, 27.88, 28.35, 30.0])
    slow = 0.55
    keys_w = np.array([0.0, 26.85, 26.85 + 0.15 * 0.8, 0, 0, 0])
    keys_w[3] = keys_w[2] + 0.88 * slow
    keys_w[4] = keys_w[3] + 0.47 * 0.7
    keys_w[5] = keys_w[4] + 1.65
    return np.interp(t, keys_f, keys_w)

# ---------------------------------------------------------------- blocking
# Protagonist root keys per shot: (film t, x, z). Smooth (monotone cubic) interpolation.
# heading: (t, yaw degrees) yaw 0 = facing -Z (altar), +90 = facing -X, 180 = facing +Z (entrance).
PROTAGONIST = {
    2: dict(path=[(5.0, 0.05, -11.2), (6.0, 0.05, -12.0), (9.0, 0.0, -14.35), (12.0, -0.05, -16.7), (13.0, 0.0, -17.5)],
            heading=[(6.0, 0), (12.0, 0)], mood="cautious"),
    3: dict(path=[(11.0, 0.0, -23.3), (12.0, 0.0, -24.0), (14.0, 0.0, -25.35), (15.0, 0.0, -25.85), (15.3, 0.0, -25.9), (18.0, 0.0, -25.9)],
            heading=[(12.0, 0), (15.5, 0), (16.9, 172), (18.0, 176)], mood="stops_and_turns"),
    4: dict(path=[(17.0, 0.0, -29.8), (18.0, 0.0, -31.0), (21.0, 0.05, -34.9), (24.0, 0.05, -39.2), (25.0, 0.0, -40.7)],
            heading=[(18.0, 0), (24.0, 0)], mood="hurried"),
    5: dict(path=[(23.0, 0.0, -52.2), (24.0, 0.0, -53.2), (24.7, 0.0, -53.8), (25.0, 0.0, -53.9), (30.0, 0.0, -53.9)],
            heading=[(24.0, 0), (25.2, 0), (26.35, 165), (30.0, 170)], mood="freeze_and_drop"),
}
# Entity placement: feet on the flooded floor. yaw as above (direction it faces). pose = mesh variant.
# windows = film-time intervals during which it exists. Switches happen on cuts or while fully hidden.
ENTITY = {
    3: dict(pos=(2.45, FLOOR_Y, -5.4), yaw=2.0, pose="stand", window=(12.0, 15.95)),
    4: dict(pos=(-3.25, FLOOR_Y, -40.6), yaw=-150.0, pose="stand", window=(18.0, 24.0)),
    5: dict(pos=(0.10, FLOOR_Y, -52.55), yaw=2.0, pose="loom", window=(24.0, 30.0)),
}

# ---------------------------------------------------------------- water drips from the vault (shared by water + audio)
def drips():
    """Deterministic list of dicts(t, x, z, size) - droplets that hit the water inside each shot's view."""
    r = np.random.RandomState(SEED + 11)
    out = []
    focus = {1: (0.2, -3.5, 2.6, 3.0), 2: (0.0, -14.5, 3.0, 4.0), 3: (0.6, -23.0, 3.0, 3.0),
             4: (-1.0, -36.0, 3.0, 4.0), 5: (0.0, -53.5, 2.0, 2.0)}
    n = {1: 9, 2: 4, 3: 5, 4: 3, 5: 2}
    for s, (cx, cz, wx, wz) in focus.items():
        a, b = SHOTS[s]
        b = min(b, T_BLACK - 0.8)
        ts = np.sort(r.uniform(a + 0.15, b - 0.1, n[s]))
        for t in ts:
            out.append(dict(t=float(t), x=float(cx + r.uniform(-wx, wx)), z=float(cz + r.uniform(-wz, wz)),
                            size=float(r.uniform(0.35, 1.0))))
    return out
