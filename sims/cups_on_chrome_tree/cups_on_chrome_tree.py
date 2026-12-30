"""Source: https://hd-epic.github.io/ (dataset) | 2495.6–2501.5 s | Licence: CC BY-NC 4.0

Hang three cups on the chrome cup tree, beside the one that hangs there.

Recording: HD-EPIC P06-20240510-104642, 2495.6-2501.5 s (Perrett and others, CC BY-NC 4.0: NON-COMMERCIAL). A person hangs a dark blue cup, a white one and a smaller white one, one after the other: the blue one on
the upper arm to the right, the white one opposite, the small one on the lowest arm in front on the right. A yellow cup hangs in front.

Sizes from four small pictures (the video could not be had tonight), about 5 to 10 %, scale from the cups (95 mm high): tree 36 cm high, foot 15 cm, three rods straight through the post, 15 cm from tip to tip, 6 mm
thick, a 10 mm bead on each tip; handles open 25 mm wide and 45 to 50 long. So the bead has 7 mm to spare on either side, less when the handle is not square to the rod, and a hung cup leaves its neighbours 1 to 3 cm.
Guesses: weights, friction, heights of the two lower rods, distance to the wall (22 cm), cupboards 50 cm over the worktop.
In the video the person has the cups in the hands already; here they stand on the free worktop in front. What matters is hidden: the cup covers its own handle and the arm from the wrist camera.

THE PATH IS OURS: the small white cup goes first, upright onto the lowest arm; the other two are turned until the handle is on top.
"""
import numpy as np

from engine.materials import loose

PEGS = tuple((z, a+180*k) for z, a in ((.315, 0.), (.230, -105.), (.147, -35.)) for k in (0, 1))      # as in models/cup_tree_and_dripper.py
REACH = .076
CUPS = dict(blue=dict(kind='blue', r=.0385, base=.0320, height=.1040), white=dict(kind='big', r=.0440, base=.0370, height=.0960), small=dict(kind='white', r=.0370, base=.0340, height=.0880),
            yellow=dict(kind='yellow', r=.0395, base=.0365, height=.0930))
MASS = dict(blue=.30, white=.32, small=.24, yellow=.29)
START = dict(blue=(.215, -.235, 75.), white=(-.055, -.225, 115.), small=(.085, -.285, 195.))      # x, y, where the handle points


def hole(c):
    """The opening of a cup's handle in the cup's frame: from x0 to x1, z0 to z1. The strap lies in the plane y = 0."""
    k = CUPS[c]
    at = lambda z: k['base']+(k['r']-k['base'])*(z/k['height'])**.8
    return at(k['height']*.52), at(k['height']*.62)+.0350-.0085, k['height']*.21, k['height']*.83


def quat(z, x):
    """xyzw of a thing whose own z and x axes point there."""
    from engine.compile import mat_quat
    z, x = np.asarray(z, float), np.asarray(x, float)
    z = z/np.linalg.norm(z); x = x-z*(x @ z); x = x/np.linalg.norm(x)
    return mat_quat(np.column_stack([x, np.cross(z, x), z])).tolist()


A = np.radians(PEGS[2][1])
OUT, SIDE = np.array([np.cos(A), np.sin(A), 0]), np.array([-np.sin(A), np.cos(A), 0])      # along the yellow cup's arm, and level across it
LEAN = np.radians(12.)                                   # its mouth is up a little and to the right, as in the video
_z, _x = SIDE*np.cos(LEAN)+np.array([0, 0, np.sin(LEAN)]), np.array([0, 0, np.cos(LEAN)])-SIDE*np.sin(LEAN)
_e = hole('yellow')
HANG = OUT*.056+np.array([0, 0, PEGS[2][0]])-_x*(_e[1]-.0042)-_z*.0560

scene = dict(
    title='Hang the dark blue cup and the two white cups by their handles on the metal cup tree, each on an arm of its own, beside the yellow cup that hangs there', task='cups_on_chrome_tree', exposure=.9, start_over='path first',
    objects=[
        *(dict(name=f'{c}_cup', model=('hanging_cup', CUPS[c]), at=[x, y, .0002], yaw=a, **loose('glaze', MASS[c])) for c, (x, y, a) in START.items()),
        dict(name='yellow_cup', model=('hanging_cup', CUPS['yellow']), at=HANG.tolist(), quat=quat(_z, _x), **loose('glaze', MASS['yellow'])),
        dict(name='tree', model='chrome_cup_tree', at=[0, 0, .0002], **loose('metal', .85)),
        dict(name='kettle', model='casserole_kettle', at=[-.235, -.130, .0001], yaw=215.),
        dict(name='toaster', model='casserole_toaster', at=[-.385, -.070, .0001], yaw=90.),
        dict(name='blender', model='blender_foot', at=[.300, .030, .0001], yaw=-12.),
        dict(name='kitchen', model='black_worktop', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.62, -.85, .62), target=(.0, -.05, .17), fov=42), dict(eye=(.55, -.62, .50), target=(.0, -.05, .18), fov=42)],
)


def arm_of(r, c):
    """Number of the arm that goes through the cup's handle, or None: where its axis crosses the plane of the strap it lies inside the opening."""
    (R, t), (Q, o), (x0, x1, z0, z1) = r.frame('tree'), r.frame(f'{c}_cup'), hole(c)
    for i, (z, a) in enumerate(PEGS):
        d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a)), 0])
        p, q = (Q.T @ (R @ (np.array([0, 0, z])+k*d)+t-o) for k in (.010, REACH))
        if p[1]*q[1] < 0:
            m = p+(q-p)*p[1]/(p[1]-q[1])
            if x0 < m[0] < x1 and z0 < m[2] < z1:
                return i
    return None


def success(r):
    on = {c: arm_of(r, c) for c in CUPS}
    low = {c: r.points(f'{c}_cup')[:, 2].min() for c in CUPS}
    three = [on[c] for c in START]
    out = {f'{c}_hangs': on[c] is not None and low[c] > .015 for c in CUPS}
    return dict(**out, own_arms=None not in three and len({*three, on['yellow']}) == 4, tree_stands=r.tilt('tree') < 12 and abs(r.frame('tree')[1][2]) < .02, calm=max(r.speed(f'{c}_cup') for c in CUPS) < .25,
                released=r.released(*(f'{c}_cup' for c in START), hands=('hand',), clearance=.010), put_there=max(r.falls(f'{c}_cup') for c in START) < 1.4,
                **{f'{c}_mm': 1e3*v for c, v in low.items()})
