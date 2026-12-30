"""Source: https://huggingface.co/datasets/Xense/shoe_insole_retrieval_and_packing0515 (dataset) | 21–60 s | Licence: Apache-2.0

two arms, flexible sheet + loose shoe: put the flexible insole back into the shoe so it lies flat, toe end in front.

Recording: Xense/shoe_insole_retrieval_and_packing0515 (Apache-2.0), episode 3, 21 to 60 s;
two Flexiv Rizon 4 arms. Size 225 (2.5) printed on insole -> 232 x 80 x 5 mm (other sizes
measured from fisheye head & wrist views against it, adapted from the measured shoe).

Handling challenges (28 Dec 11:40, points 1, 3, 6):
1. Flexible 224 mm insole starts flat on the table turned ~155 deg away and must be lifted,
   turned around in the air, tilted ~50 deg toe-down, bent past the short collar mouth, and
   fed forward under the opaque vamp, then the heel tucked down behind the rear collar.
3. Loose 330 g rubber-soled shoe starts lying on its side and slides/turns away at every push:
   the right hand must upright it and hold it steady while the left hand feeds the insole in.
6. Front ~60% of the insole is concealed inside the opaque toe box: a folded or short toe
   looks seated from outside while the rule checks every node inside the shoe frame.

STAND-IN: shoe upper is rigid (in reality canvas+fleece collar yields 5-15 mm; mouth cut cleanly
to the inner wall width); insole is a 56-node 5 mm thick flexible laminate sheet (engine/soft.py,
bend=0.05 N*m, elastic spring-back, weight 2.25 kg/m2, ~35 g); shoe mass 0.33 kg guessed.
THE PATH IS OURS (two Franka arms).
"""
import numpy as np
from scipy.spatial import cKDTree

from engine.materials import SHEETS, loose

INSOLE_MM = [
    (0, 0), (14, 3), (24, 14), (27.5, 32), (28.5, 55), (31, 90), (35, 120), (38, 146),
    (37, 170), (31.5, 192), (20, 212), (6, 226), (-11, 232), (-27, 226), (-38, 211),
    (-43, 190), (-42, 168), (-36, 146), (-27, 120), (-24, 92), (-26, 55), (-26.5, 32),
    (-23, 14), (-13, 3),
]
BED = 0.024
THICK = 0.0050

# Flexible 5 mm cloth-on-EVA-foam insole laminate (adapted from fold_mouse_pad.py)
SHEETS.setdefault(
    'ambulance_insole',
    dict(
        SHEETS['paper'],
        weight=2.25,
        along=4e4,
        across=4e4,
        both=8e3,
        shear=1.2e4,
        bend=(0.05, 0.05),
        poisson=0.3,
        bends=0.004,
        half=THICK / 2,
        core=0.0006,
        firm=2.7e5,
        side=1e8,
        mu=0.55,
        crease=0.0,
    ),
)


def _smooth(pts_mm, n=8):
    P = np.asarray(pts_mm, float)
    m = len(P)
    out = []
    for i in range(m):
        a, b, c, d = P[(i - 1) % m], P[i], P[(i + 1) % m], P[(i + 2) % m]
        for k in range(n):
            t = k / n
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def _insole_net(ny=14, nx=4, shrink_mm=1.2):
    P = _smooth(INSOLE_MM, 8)
    a, b = int(P[:, 1].argmin()), int(P[:, 1].argmax())
    P = np.roll(P, -a, 0)
    b = (b - a) % len(P)
    out_s, inn_s = P[:b + 1], np.concatenate([P[b:], P[:1]])[::-1]
    ys = np.linspace(4.0, 228.0, ny)
    us = np.linspace(-1.0, 1.0, nx)
    pts = []
    for y in ys:
        xl = float(np.interp(y, inn_s[:, 1], inn_s[:, 0])) + shrink_mm
        xr = float(np.interp(y, out_s[:, 1], out_s[:, 0])) - shrink_mm
        if xr - xl < 12.0:
            c = 0.5 * (xl + xr)
            xl, xr = c - 6.0, c + 6.0
        for u in us:
            pts.append([(0.5 * (xl + xr) + 0.5 * (xr - xl) * u) / 1000.0, y / 1000.0])
    p = np.array(pts, float)
    idx = np.arange(ny * nx).reshape(ny, nx)
    t1 = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], -1).reshape(-1, 3)
    t2 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 3)
    tri = np.concatenate([t1, t2], axis=0)
    center = np.array([0.0, 0.116])
    return p - center, tri, center


def _insole_faces():
    """Xense left wrist 21 s, right wrist 7 s. The edge samples the border of the cloth UV."""
    from PIL import Image, ImageDraw
    from models import ROOT

    ink = (27, 32, 40)
    cloth = (245, 240, 218)
    foam = (10, 142, 211)
    # Four pixels per mm. +Y is towards the toe, and increases down the texture.
    top = Image.new('RGB', (1000, 1000), foam)
    outline = np.concatenate((FLAT[::4], FLAT[::-4]))
    p = [tuple(v) for v in 500 + 4000 * outline]
    ImageDraw.Draw(top).polygon(p, fill=cloth, outline=foam, width=3)
    with Image.open(ROOT / 'insole_print.png') as stamp:
        mask = stamp.resize((318, 80)).transpose(Image.Transpose.TRANSVERSE)
    top.paste(ink, (461, 108, 541, 426), mask)
    rng = np.random.default_rng(225)
    grain = rng.normal(0, 6, (1000, 1000)).astype(np.int16)
    grain[::2] -= 6
    grain[:, ::3] += 5
    top = np.clip(np.asarray(top) + grain[..., None], 0, 255).astype(np.uint8)
    pores = rng.normal(0, 8, (512, 512)).astype(np.int16)
    pores[pores < -16] -= 28
    bot = np.clip(foam + pores[..., None], 0, 255).astype(np.uint8)
    return top, bot


FLAT, TRI, CENTER = _insole_net()
TOP_TEX, BOT_TEX = _insole_faces()
REST_AREA = float(0.5 * np.abs(np.cross(FLAT[TRI[:, 1]] - FLAT[TRI[:, 0]], FLAT[TRI[:, 2]] - FLAT[TRI[:, 0]])).sum())

# Exact settled start pose of shoe lying on its outer side (from Step 1 settle test)
SHOE_AT = [0.115, 0.055, 0.0382]
SHOE_QUAT = [-0.4926, 0.5582, 0.4861, 0.4576]

# Insole lies flat on left side of table, turned 155 deg (toe facing front-left, not lined up)
# Note: engine/soft.py takes sheet yaw in RADIANS!
INSOLE_AT = (-0.175, -0.055, THICK / 2 + 0.0004)
INSOLE_YAW = 155.0  # degrees

scene = dict(
    task='insole_in_shoe',
    exposure=0.55,
    hands=2,
    head=[0.0, -0.5, 0.6],
    title=(
        'Stand the black canvas shoe upright and put the loose white-and-blue insole back inside it, '
        'toe end in front and white cloth side up, pushed all the way in so it lies flat on the sole '
        'from heel to toe. Leave both hands clear of the shoe and insole.'
    ),
    objects=[
        dict(name='shoe', model='canvas_shoe', at=SHOE_AT, quat=SHOE_QUAT, **loose('rubber', 0.33)),
        dict(name='table', model='shoe_lab', at=[0, 0, 0]),
    ],
    sheets=[
        dict(
            name='insole',
            stuff='ambulance_insole',
            net=(FLAT, TRI),
            at=INSOLE_AT,
            yaw=float(np.radians(INSOLE_YAW)),
            faces=(TOP_TEX, BOT_TEX, 0.25),
            rough=0.75,
        ),
    ],
    views=[
        dict(eye=(0.00, -0.56, 0.44), target=(0.00, 0.02, 0.05), fov=48),
        dict(eye=(0.44, -0.26, 0.36), target=(0.00, 0.02, 0.05), fov=48),
    ],
)


def _hands_clear_shoe(r, dist=0.010):
    shoe_pts = r.points('shoe')
    hand_pts = np.vstack([
        r.points(p + s)
        for s in ('', '2')
        for p in ('hand', 'jaw_left', 'jaw_right')
    ])
    return float(cKDTree(shoe_pts).query(hand_pts, distance_upper_bound=dist + 0.01)[0].min())


def success(r):
    c = r.sheet('insole')
    q = r.local(c.p, 'shoe')
    a, b, d = q[TRI[:, 0]], q[TRI[:, 1]], q[TRI[:, 2]]
    flat_up = float(0.5 * np.cross(b - a, d - a)[:, 2].sum() / REST_AREA)

    heel_nodes = q[FLAT[:, 1] < -0.075]
    toe_nodes = q[FLAT[:, 1] > 0.075]

    z_max_mm = float((q[:, 2].max() - (BED + THICK / 2)) * 1e3)
    z_min_mm = float((q[:, 2].min() - (BED + THICK / 2)) * 1e3)
    toe_y_mm = float(toe_nodes[:, 1].max() * 1e3)
    heel_y_mm = float(heel_nodes[:, 1].min() * 1e3)

    # All nodes within 4.5 mm above sole bed (catches heel standing up >=5 mm & folded toe!)
    flat_on_bed = bool(z_max_mm < 4.5 and z_min_mm > -4.0 and flat_up > 0.90)
    toe_in_front = bool(toe_y_mm > 214.0 and float(toe_nodes[:, 1].min() * 1e3) > 175.0)
    heel_inside = bool(-5.0 < heel_y_mm < 22.0 and float(heel_nodes[:, 1].max() * 1e3) < 55.0)
    shoe_upright = bool(r.tilt('shoe') < 8.0 and r.frame('shoe')[1][2] > -0.005)
    still = bool(c.still() < 0.006 and r.speed('shoe') < 0.03)
    shoe_clr = _hands_clear_shoe(r, 0.010)
    released = bool(c.let_go() and shoe_clr > 0.010)

    return dict(
        flat_on_bed=flat_on_bed,
        toe_in_front=toe_in_front,
        heel_inside=heel_inside,
        shoe_upright=shoe_upright,
        still=still,
        released=released,
        flat_up=round(flat_up, 4),
        z_max_mm=round(z_max_mm, 2),
        z_min_mm=round(z_min_mm, 2),
        toe_y_mm=round(toe_y_mm, 1),
        heel_y_mm=round(heel_y_mm, 1),
        shoe_clr_mm=round(shoe_clr * 1e3, 1),
    )
