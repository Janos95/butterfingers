"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0392/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=2980.520,2990.920 | 2980.520–2990.920 s | Licence: CC BY 4.0

Move the white spray bottle lying on the dark desk across to the other side.
Recording: hifi4_move_tabletop_items_to_the_other_side_of_the_table__0392_195, right hand.

The operator stands still before a dark grey desk against a brick wall. The white trigger spray bottle lies flat on
its side on the operator's right side of the desk, pointing toward
the brick wall with its trigger to the operator's right. The right gripper lowers from above (1.5-2.0 s), closes
across the 65.8 mm body (2.2-2.5 s, recorded gap 65.7 mm), lifts it ~10 cm and carries it ~42 cm across the desk
(2.7-5.5 s), sets it down lying on its side (5.7-6.0 s), opens and retracts cleanly (6.3-10.4 s).

Measured from hand trajectory (grip at (+0.262, +0.256, +0.034), set-down at (-0.141, +0.137, +0.031) with
TABLE_Z = 0.715; jaw axis yaw ~+22 deg, table yaw ~+16.5 deg) and wrist/head frames (w25-w175, h30, h180,
--tip 322,331). Guesses: bottle mass (0.38 kg), flat-oval thickness (52 mm), room beyond desk and brick wall.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

# Table long axis along (+0.403, +0.119) -> yaw = +16.5 deg
YAW = 16.5
MID = (.04, .36)                                          # table center
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))

# Bottle lies flat on its side: +x (gripped width & trigger) along jaw axis (+22 deg), +z (base->nozzle) toward brick wall (+112 deg), +y down (-z_world)
BYAW = np.radians(22.0)
u_jaw = np.array([np.cos(BYAW), np.sin(BYAW), 0.])
u_len = np.array([-np.sin(BYAW), np.cos(BYAW), 0.])
Q_LIE = mat_quat(np.column_stack([u_jaw, [0., 0., -1.], u_len])).tolist()
RX, RY = .0329, .0260
GRIP_AT = .085                                            # grip 8.5 cm from base along bottle length (21.5 cm)
START = np.array([.262, .256]) - GRIP_AT * u_len[:2]


def at(x, y, z=0.):
    """A place in the table's frame: x right along table, y toward brick wall, z above table."""
    return [MID[0]+c*x-s*y, MID[1]+s*x+c*y, z]


scene = dict(
    title='Move the white spray bottle at least 25 cm along the desk and set it down past the middle on the opposite half.',
    task='hifi4_move_tabletop_items_to_the_other_side_of_the_table__0392_195',
    exposure=.85,
    objects=[
        dict(name='bottle', model=('white_spray_bottle', dict(rx=RX, ry=RY, length=.215)),
             at=[float(START[0]), float(START[1]), RY+.0003], quat=Q_LIE, **loose('plastic', .38)),
        dict(name='table', model=('hutch_dark_table', dict(size=(1.05, .68), height=.74)),
             at=[MID[0], MID[1], 0], yaw=YAW),
        dict(name='rack', model='steel_rack', at=at(-1.35, -.95, 0), yaw=YAW+90),
        dict(name='chair', model='office_chair', at=at(.95, -.20, -.74), yaw=YAW-120),
        dict(name='room', model=('hutch_loft', dict(floor='planks', back='brick', left='white', right='white',
                                                  x0=-2.4, x1=2.4, y0=-2.2, y1=.58)), at=[MID[0], MID[1], -.74], yaw=YAW),
    ],
    views=[
        dict(eye=at(.05, -.82, .56), target=at(0, -.05, .06), fov=54),
        dict(eye=at(-.65, -.58, .48), target=at(0, -.05, .06), fov=52),
    ],
)


def success(r):
    p = r.points('bottle')
    q = r.points('bottle', 'table')
    tr = r.track('bottle')
    dx = float(np.linalg.norm(tr[-1, :2]-tr[0, :2]))
    return dict(
        left_side=float(q[:, 0].mean()) < -.08,           # starts at +0.24, ends at -0.18 in table x
        on_table=-.003 < p[:, 2].min() < .004 and abs(q[:, 0].mean()) < .48 and abs(q[:, 1].mean()) < .30,
        moved=dx > .25,                                   # real move ~42 cm; half fails
        put_down=r.falls('bottle') < 1., still=r.speed('bottle') < .02,
        released=r.distance('hand', 'bottle') > .05,
        dist_m=dx,
    )

# white_spray_bottle: white spray bottle, office, table
