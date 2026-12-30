"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-18/Thu_May_18_14%3A35%3A18_2023/recordings/MP4/23404442.mp4 | 0–4.667 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the pale-mint lid from the open drawer, place it on the counter, and close the drawer. Recording: DROID IRIS+7dfa2da3+2023-05-18-14h-35m-18s (a person teleoperates a Franka, CC-BY 4.0).

The top drawer of the white kitchen unit starts open ~30 cm with a round knobbed pale-mint lid resting on its wooden floor. The arm descends into the drawer,
pinches the lid's central knob at 7.1-7.5 s (22.4 mm gap), lifts it onto the white counter next to the teal bowl and mini black bin (7.6-10.0 s), releases
(10.0-10.8 s), then closes its jaws (13.8-14.6 s) and pushes the white drawer front straight shut from 14.8 to 18.0 s (~30 cm). Both room cameras fit to <1 px;
counter height, props, lid pick/place, and drawer push triangulated and matched to Franka encoders. Guesses: lid mass 65 g plastic, drawer 2.5 kg runner slide.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose, slide

UNIT, YAW = (.610, -.312, -.032), -64.0
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    return [UNIT[0] + c * x - s * y, UNIT[1] + s * x + c * y, UNIT[2] + z]


def to_local(p):
    d = np.asarray(p) - np.asarray(UNIT)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])


HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0449, full=True, points=.005)))

scene = dict(
    title='Take the pale lid from the open drawer, put it on the counter, and close the drawer',
    task='lid_out_close_drawer',
    exposure=.0,
    arm=HAND,
    real={'unit/drawer': .30},
    objects=[
        dict(name='unit', model=('valve_white_unit', dict(drawer_open=.30, cup_on_right=False)), at=list(UNIT), yaw=YAW,
             joints={'drawer': slide(mass=2.5, kind='runner', q0=.30)}),
        dict(name='lid', model='mint_lid', at=at(.043, -.092, -.1836), yaw=YAW, **loose('plastic', .065)),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('lid_out_close_drawer'),
)


def success(r):
    q = r.angle('unit/drawer')
    lp = to_local(r.track('lid')[-1])
    pts = r.points('lid')
    dpts = r.points('unit/drawer')
    h = r.frame('hand')[1]
    return dict(
        lid_on_counter=(-.82 < lp[0] < .23) and (-.01 < lp[1] < .62) and (-.01 < lp[2] < .09),
        drawer_shut=q < .03,
        put_down=r.falls('lid') < 1.,
        still=r.speed('lid') < .03 and abs(q - r.angle('unit/drawer', -min(30, len(r.states)))) < .003,
        hand_clear=np.linalg.norm(pts - h, axis=1).min() > .05 and np.linalg.norm(dpts - h, axis=1).min() > .04,
        drawer_closed_mm=1e3 * float(r.angle('unit/drawer', 0) - q),
    )
# mint_lid, pale lid, k,
