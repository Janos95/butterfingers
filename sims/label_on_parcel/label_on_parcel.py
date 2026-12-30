"""Source: https://huggingface.co/datasets/agibot-world/AgiBotWorld2026 (dataset) | 10.0–34.5 s | Licence: CC BY-NC-SA 4.0

Peel the bottom white address label off the yellow backing sheet and stick it flat and straight on top of the loose orange parcel.

Recording: AgiBot World 2026 (agibot-world/AgiBotWorld2026, CC BY-NC-SA 4.0, NON-COMMERCIAL SHARE-ALIKE),
ReinforcementLearning/Industry/task_6687/episode_000128 (top_head, 10.0 to 34.5 s).
World: z = 0 is the brown wood logistics desk; the loose orange bubble-mailer parcel sits at (-210, -25) mm,
and the clamped yellow release-paper backing stand sits on the right at x in [55, 200] mm, top at z = 100.0 mm.

Measured from 6687_top_head_000128.mp4 (640 x 400):
- Address label: 100 x 54 mm (standard thermal shipping label, 3 labels stacked on yellow sheet; 2 unused upper labels on sheet, bottom active label peeled).
- Orange bubble-mailer parcel: 220 x 196 x 47 mm (flat top plateau ~196 x 172 mm at z = 47 mm, ~350 g, loose on wood desk).
- Yellow release backing: 145 x 230 mm sheet on right of parcel.

HANDLING (28 Dec 11:40 points 1, 3, 4):
- (1) Thin 0.1 mm paper label must be gripped cleanly at its overhanging edge, peeled back row-by-row off the 8 J/m2 silicone release backing, carried in mid-air without creasing or tearing from the jaws, and laid down smoothly face-up.
- (3) The orange parcel (350 g) is loose on the wood desk and shifts/rotates if bumped or dragged sideways while laying/pressing the label.
- (4) Sticky underside (again=40 J/m2, press=0.5 Pa) is exposed in mid-air: touching the desk, parcel edge, or landing crooked/folded sticks immediately and cannot be slid straight.

STAND-INS: in the real video two arms lift the loose yellow backing sheet in mid-air, peel, hand off, and smooth with both hands; for one Franka arm, the yellow backing is clamped flat on a 100 mm raised stand with the bottom label's right 28 mm overhanging into open air (non-sticky grip tab so the label does not glue itself permanently to the Franka's lower finger pad); the orange parcel is rigid with rounded edges rather than a soft air-filled mailer bag; label material uses coated thermal BOPP/paper shipping-label stock (100 g/m2, crease=400 matching ~2.6% yield strain at 0.065 mm half-thickness so peeling stays elastic while folding flat creases permanently) and glue peel/stick energies (8 / 40 J/m2, press=0.5 Pa) are estimated.
"""
import numpy as np
from PIL import Image, ImageDraw

from engine.materials import SHEETS, loose
from engine.soft import grid

# Private material for coated thermal shipping label stock (yield curvature ~400 m^-1: elastic over peel bend, kinks if folded flat)
SHEETS.setdefault(
    'parcel_thermal_label',
    dict(SHEETS['paper'], weight=.100, bend=(3.2e-4, 2.4e-4), crease=400.),
)

Z_BACK = .1000                                           # top of yellow release backing on 100 mm clamped stand
H_PARCEL = .0470                                         # top flat plateau of orange parcel
L_SIZE = (.100, .054)                                    # 100 x 54 mm thermal address label
L_STEP = .0054                                           # 19 x 11 = 209 nodes (same net as check_glue.label)
TAB_FREE = .028                                          # 28 mm overhanging pull-end past backing edge (x = 0.200)
X_EDGE = .200
Y_LBL = -.055
PARCEL_AT = (-.210, -.025, .0001)


def _label_faces():
    """Procedural shipping-label top face (white + black barcode/address bars) and two-tone underside
    showing the warm yellow-tan adhesive zone (left 72 mm) vs plain bright white unglued pull-tab (right 28 mm)."""
    w = max(L_SIZE)
    top = Image.new('RGB', (400, 400), (242, 240, 234))
    d = ImageDraw.Draw(top)
    # Active label area inside 400x400 square centered at (200, 200): x in [0, 400], y in [92, 308]
    y0, y1 = int(200 - 200 * L_SIZE[1] / w), int(200 + 200 * L_SIZE[1] / w)
    tx = int(400 * (1.0 - TAB_FREE / L_SIZE[0]))
    # Subtle pale-white band on the top face over the unglued right 28 mm pull-tab + clear dashed boundary
    d.rectangle([tx, y0 + 8, 392, y1 - 8], fill=(232, 238, 244))
    d.rectangle([8, y0 + 8, 392, y1 - 8], outline=(35, 35, 38), width=4)
    # Barcode stripes on left half
    for x in range(28, 175, 11):
        bw = 5 if (x // 11) % 3 == 0 else 3
        d.rectangle([x, y0 + 30, x + bw, y1 - 40], fill=(22, 22, 24))
    # Address lines on middle section (inside glued zone)
    for ly in (y0 + 38, y0 + 68, y0 + 98, y0 + 132):
        d.rectangle([196, ly, min(tx - 16, 276 if ly != y0 + 132 else 252), ly + 12], fill=(45, 45, 50))
    # Clear dashed tear/tab boundary on top face marking the 28 mm dry pull-tab
    for dy in range(y0 + 14, y1 - 14, 14):
        d.line([(tx, dy), (tx, min(dy + 8, y1 - 14))], fill=(90, 105, 125), width=3)
    # Underside (same UV mapping as top: x in [0, tx] = glued adhesive zone, x in [tx, 400] = dry white pull-tab)
    bot = Image.new('RGB', (400, 400), (212, 192, 138))  # warm tan-yellow sticky adhesive zone
    db = ImageDraw.Draw(bot)
    db.rectangle([tx, 0, 400, 400], fill=(248, 248, 250))  # plain bright white unglued dry pull-tab
    for sx in range(tx + 14, 396, 18):
        db.line([(sx, y0 + 16), (sx, y1 - 16)], fill=(210, 214, 220), width=3)
    db.line([(tx, 0), (tx, 400)], fill=(90, 82, 65), width=5)
    return np.asarray(top), np.asarray(bot), w


_FLAT, _ = grid(L_SIZE, L_STEP)
_GLUE_NODES = np.flatnonzero(_FLAT[:, 0] < L_SIZE[0] / 2 - (TAB_FREE + .001))
_HALF = SHEETS['parcel_thermal_label']['half']

scene = dict(
    title=(
        'Peel the bottom white shipping label off the yellow backing sheet by its unglued right pull-tab '
        '(dashed line on top, white underside), carry it clear of the desk, and stick its adhesive section flat, '
        'face-up, and straight along the top of the loose orange parcel, then let go.'
    ),
    task='label_on_parcel', exposure=.68, floor=-.745,
    objects=[
        dict(name='parcel', model='orange_shipping_parcel', at=list(PARCEL_AT), **loose('plastic', .35)),
        dict(name='desk', model='parcel_desk', at=[0., 0., 0.]),
        dict(name='room', model=('piggy_room', dict(ground=-.745)), at=[0., 0., 0.]),
    ],
    sheets=[dict(
        name='label', stuff='parcel_thermal_label', size=L_SIZE, grid=L_STEP,
        at=(X_EDGE + TAB_FREE - L_SIZE[0] / 2, Y_LBL, Z_BACK + _HALF * 1.02),
        glue=dict(side=-1, hold=8., nodes=_GLUE_NODES, again=40., press=.5),
        faces=_label_faces(),
    )],
    views=[
        dict(eye=(-.02, -.58, .48), target=(-.02, -.02, .06), fov=48),
        dict(eye=(.38, -.42, .38), target=(-.03, -.02, .06), fov=48),
    ],
)


def success(r):
    """Fair geometric rule (translation- and rotation-invariant in parcel local frame):
    - Label lies flat on the top plateau of the loose orange parcel (within parcel bounds, no lifted/curled corners).
    - Face-up (printed side up, adhesive side down on parcel), uncreased (spread > 0.92, full length & width).
    - Straight along the parcel's long axis (within 8 deg, either 0 or 180 deg).
    - Parcel stands upright and still on the desk; label is still and released from the jaws (>= 1 cm).
    """
    c = r.sheet('label')
    R, t = r.frame('parcel')
    q = (c.p - t) @ R                                    # label nodes in parcel local frame
    flat = c.flat
    dz = q[:, 2] - H_PARCEL
    dz_glue = dz[_GLUE_NODES]                            # only glued nodes checked in on_top; dry 28 mm tab may sit flat or lift slightly
    on_top = bool((np.abs(dz_glue) < .0025).mean() > .94 and dz_glue.max() < .007 and dz_glue.min() > -.0025)
    inside = bool(np.all(np.abs(q[:, 0]) < .100) and np.all(np.abs(q[:, 1]) < .086))
    a, b, d = q[c.tri].transpose(1, 0, 2)
    n_up = float((np.cross(b - a, d - a)[:, 2] > 0).mean())
    left_end = q[flat[:, 0] <= flat[:, 0].min() + 1e-4].mean(0)
    right_end = q[flat[:, 0] >= flat[:, 0].max() - 1e-4].mean(0)
    front_end = q[flat[:, 1] <= flat[:, 1].min() + 1e-4].mean(0)
    back_end = q[flat[:, 1] >= flat[:, 1].max() - 1e-4].mean(0)
    u = right_end - left_end
    v = back_end - front_end
    ulen, vlen = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    spread = float(c.spread())
    flat_ok = bool(ulen > .094 and vlen > .049 and n_up > .97 and spread > .92)
    ang = float(np.degrees(np.arcsin(min(1.0, abs(u[1]) / max(ulen, 1e-6)))))
    straight = bool(ang < 8.0)
    parcel_ok = bool(r.tilt('parcel') < 5.0 and abs(t[2]) < .004 and r.speed('parcel') < .02)
    still = bool(c.still() < .004)
    released = bool(c.let_go() and r.released('parcel', clearance=.010))
    return dict(
        on_top=on_top, inside=inside, flat=flat_ok, straight=straight,
        parcel=parcel_ok, still=still, released=released,
        max_z_mm=round(1e3 * float(dz_glue.max()), 2),
        tab_z_mm=round(1e3 * float(dz.max()), 2),
        ang_deg=round(ang, 1),
        spread=round(spread, 3),
    )
