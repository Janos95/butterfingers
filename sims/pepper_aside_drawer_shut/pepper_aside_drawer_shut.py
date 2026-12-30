"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-07-14/Fri_Jul_14_16%3A27%3A09_2023/recordings/MP4/20521388.mp4 | 0–3.07 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the yellow toy pepper away from the wooden toy box, then push the box's red drawer shut. Recording: DROID RAIL+80edfcb1+2023-07-14-16h-27m-09s (13.1 s, a person teleoperates a Franka, CC-BY 4.0).

4.3 s: the jaws close round the pepper near its stalk (44 mm); it is lifted 9 cm, carried 21 cm towards the arm and let go on the desk at 7.5 s; 10.5 to 12 s: the open hand comes from in front and its two finger tips push
the drawer's red face in by 9 cm, until it is shut.
Measured in both room cameras (outlines on the arm within 1 to 4 px): the box by the four corners of its lid (1 to 2 mm), drawer by its face and knob (90 mm open), lid and pot as circles (1.5 to 2.5 px), the desk's
height from these four and its edges; the pepper's shape and place in the wrist picture of frame 50 (within 2 mm) and in the room cameras; box, drawer, pot and lid are the models of toy_box_shut and pepper_into_pot, filmed in the same hours.
Guesses: the drawer's weight and friction (wood on wood), the pepper's weight (30 g). The box is fixed to the desk; in the video it does not move either (under 1 px)."""
from math import cos, radians, sin

import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

DESK = -.1135
BOX = (.6696, .2729)


def lying(yaw, rise, roll):
    """x y z w of a thing whose own z axis points along yaw, raised by rise; turned by roll about that axis (degrees)."""
    a, b, c = map(radians, (yaw, rise, roll))
    z = np.array([cos(b)*cos(a), cos(b)*sin(a), sin(b)])
    y = np.array([-sin(a), cos(a), 0])
    x = np.cross(y, z)
    return mat_quat(np.stack([x*cos(c)+y*sin(c), y*cos(c)-x*sin(c), z], 1)).tolist()


scene = dict(
    title='Move the yellow pepper well away from the wooden box and push the red drawer of the box shut', task='pepper_aside_drawer_shut', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.044, full=True, points=.005))),
    objects=[
        dict(name='desk', model='walnut_desk', at=[.385, -.2550, DESK], yaw=2.),
        dict(name='box', model='rail_toy_box', at=[*BOX, DESK+.0002], yaw=39.7, joints={'drawer': dict(slide(.20, 'wood'), q0=.090)}),
        dict(name='pepper', model='yellow_pepper', at=[.6195, .0730, DESK+.0178], quat=lying(-35.5, 5.5, 45), **loose('plastic', .03)),
        dict(name='pot', model='small_pot', at=[.5307, -.1439, DESK+.0002], yaw=-33, **loose('metal', .09)),
        dict(name='lid', model='small_lid', at=[.6135, -.0053, DESK+.0015], **loose('metal', .045)),
        dict(name='stand', model='rail_stand_low', at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    real={'box/drawer': .090},
    views=views('pepper_aside_drawer_shut'),
)


def success(r):
    q, q0 = 1000*r.angle('box/drawer'), 1000*r.angle('box/drawer', 0)
    p, p0 = r.points('pepper'), r.points('pepper', i=0)
    far = lambda x: np.linalg.norm(((x.min(0)+x.max(0))/2)[:2]-BOX)
    return dict(pepper_away=far(p) > far(p0)+.08, pepper_on_table=DESK-.004 < p[:, 2].min() < DESK+.004, put_down=r.falls('pepper') < 1., released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                drawer_shut=q < 10, was_open=q0 > 70, still=r.speed('pepper') < .03 and r.speed('box/drawer') < .01,
                others_stand=all(r.tilt(n) < 30 and abs(r.frame(n)[1][2]-r.frame(n, 0)[1][2]) < .06 for n in ('pot', 'lid')), open_mm=q)
