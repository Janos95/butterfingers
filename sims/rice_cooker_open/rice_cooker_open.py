"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-01/Sat_Jul__1_01%3A45%3A19_2023/recordings/MP4/23404442.mp4 | 0–2.783 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press the button of a rice cooker so that its lid springs open. Recording: DROID IRIS+85a5958f+2023-07-01-01h-45m-19s (a person teleoperates a Franka, CC-BY 4.0).

The kitchen and the arm's place of toaster_lever, the same night. The hand shuts its jaws at 3 s, comes down on the black oval button at the front of the cooker's lid (first touch 5.8 s) and pushes it 4 to 5 mm in; at 7.4 s the lid
is free, follows the rising finger and stands upright at 9.2 s.
Measured: the cooker's outline, screen, badge and button in both room cameras (1 to 2 pixels), its lid shut at the start and open at the end, 90 degrees; the button's middle also in the wrist camera, 5 mm beside the recorded fingertip.
Guessed: the lid's weight (500 g), the spring (it opens in 1.5 s here, in 1.0 s in the video), the catch (3 N; the button lets it go after 2 mm), the inside of the pot, which the video shows only for a moment.
Not as in reality: the button belongs to the body, not to the lid, so it stays behind on a black post when the lid is up; it goes 3 mm in. The green lamp is not drawn.
The rule asks for the button pressed, the lid open by more than 75 degrees and still.
The Franka hand goes 4.5 mm deeper than the recorded one, see `back`. With the hand 5 mm off only 24 of 32 replays pass: the button is 58 mm wide and 30 deep and lies on a slope."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import catch, hinge

TOP, X, Y = .1580, .633, -1.034                          # the counter's height; the kitchen's origin (its axes are the world's)


def at(x, y, z=0.):
    """A place in the kitchen's axes."""
    return [round(X+x, 4), round(Y+y, 4), round(TOP+z, 4)]


scene = dict(
    title='Press the black oval button on the rice cooker so that its lid opens', task='rice_cooker_open', exposure=.6, real={'cooker/lid': 90},
    back=-.0045,                                         # the Robotiq's fingertips are rounded and slant deeper at this tilt: the Franka's lowest point lay 2.7 mm higher and did not reach the button
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0, full=True, points=.005))),
    objects=[
        dict(name='cooker', model='grill_rice_cooker', at=[.6744, .3457, TOP+.0003], yaw=39.6, joints={
            'lid': {**hinge(.50, .24), **catch(3., .24, key='cooker/button', keyed=.002), 'damping': .15, 'stiffness': .42, 'rest': 2.2},
            'button': dict(mass=.02, friction=.3, damping=4., mu=.25, stiffness=700., rest=0.)}),
        dict(name='toaster', model='casserole_toaster', at=[.5349, .5409, TOP+.0003], yaw=51.1),
        dict(name='kitchen', model=('white_kitchen', dict(day=.25, island=False)), at=at(0, 0)),
        dict(name='stove', model='steel_stove', at=at(0, 0)),
        dict(name='purifier', model='purifier', at=[.09, .80, TOP+.0003], yaw=90),
        dict(name='cork', model='cork_trivet', at=[.70, -.50, TOP+.0003]),
        dict(name='pans', model='pan_rack', at=at(.35, .78, .0003)),
        dict(name='pan', model=('casserole_pan', dict(turn=60.)), at=at(.25, .200, .0473), yaw=-150),
        dict(name='casserole', model='casserole', at=at(.33, -.06, .0473), yaw=90),
        dict(name='stand', model=('casserole_stand', dict(ground=round(TOP-.915, 4))), at=[0, 0, 0]),
    ],
    views=views('rice_cooker_open'),
)


def success(r):
    q = r.angle('cooker/lid')
    return dict(pressed=r.states[:, r.index('cooker/button'), 13].max() > .0018, lid_open=q > 75, still=abs(q-r.angle('cooker/lid', -min(30, len(r.states)))) < 1., open_deg=q)
