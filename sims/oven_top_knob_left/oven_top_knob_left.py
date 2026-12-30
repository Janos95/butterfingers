"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-06-15/Thu_Jun_15_13%3A50%3A30_2023/recordings/MP4/23897859.mp4 | 0–3.32 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn the top one of the two knobs of a toaster oven to the left. Recording: DROID ILIAD+j807b3f8+2023-06-15-13h-50m-30s (14.3 s; a person teleoperates a Franka, CC-BY 4.0).

The hand shuts on the knob's steel bar (9.5 to 11.2 s, jaws 12 mm apart, their backs 7 mm behind the pads), turns 50 degrees to the left, opens and goes away; the first wrist picture does not show the knobs.
Measured in the recording's two outside pictures: oven, knobs, plate with bread and corn, pot, lid, salt cellar; the table leans by 2 degrees there, here it is level.
Guesses: plate, bread, cup, bookend and spatula stand fixed; the back of the room; how stiff the knobs turn (.04 Nm). Left out: a jug at the edge of the table."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose

TOP, YAW = .018, -20.8
LEAN = -24.                                              # both steel bars lean to the right at the start
OBJECTS = [
    dict(name='room', model=('wooden_office', dict(table=(.285, .98, -.60, .70), back=1.0)), at=[0, 0, TOP], yaw=-25.),
    dict(name='oven', model='hood_oven', at=[.7107, -.2184, TOP+.0002], yaw=YAW, joints={n: dict(hinge(.04, .036, 'stiff'), angle=LEAN) for n in ('dial_top', 'dial_low')}),
    dict(name='plate', model='office_red_plate', at=[.5034, -.3335, TOP+.0002]),
    dict(name='bread', model=('toast_slice', dict(lx=.100, ly=.122, h=.024)), at=[.5250, -.3335, TOP+.0040]),
    dict(name='corn', model=('toy_corn', dict(length=.134, r=.0215)), at=[.4500, -.3335, TOP+.0040], yaw=90, **loose('plastic', .09)),
    dict(name='salt', model=('salt_shaker', dict(foot=.040, top=.034, body=.049, height=.068, cap=.0165)), at=[.3917, -.4400, TOP+.0002], yaw=30, **loose('glaze', .10)),
    dict(name='pot', model='small_steel_pot', at=[.5164, .1278, TOP+.0002], yaw=60, **loose('metal', .21)),
    dict(name='lid', model='steel_lid', at=[.3241, -.3303, TOP+.0002], yaw=20, **loose('metal', .07)),
    dict(name='cup', model='flat_tumbler', at=[.6368, .2486, TOP+.0002]),
    dict(name='bookend', model='office_bookend', at=[.7630, .1370, TOP+.0002], yaw=100.),
    dict(name='spatula', model='wooden_spatula', at=[.1850, -.3080, TOP+.0002], yaw=45.5),
    dict(name='stand', model='robot_stand', at=[0, 0, 0]),
]
scene = dict(
    title='Turn the top knob of the toaster oven counterclockwise by 30 to 100 degrees', task='oven_top_knob_left', exposure=0., start_over='path start', real={'oven/dial_top': 50.},
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0115, full=True, points=.005))), objects=OBJECTS, views=views('oven_top_knob_left'),
)


def rule(r, this, other, way=1):
    """way: 1 to the left, -1 to the right."""
    q, o = (np.degrees(r.states[:, r.index(f'oven/{n}'), 13]) for n in (this, other))
    turned = way*(q[-1]-q[0])
    return dict(turned=30 < turned < 100, still=abs(q[-30:]-q[-1]).max() < 1.5, other_knob_stays=abs(o-o[0]).max() < 8,
                let_go=np.linalg.norm(r.points(f'oven/{this}')-r.frame('hand')[1], axis=1).min() > .03, turned_deg=turned)


def success(r):
    return rule(r, 'dial_top', 'dial_low')
