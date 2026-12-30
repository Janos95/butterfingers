"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-18/Wed_Oct_18_13%3A21%3A51_2023/recordings/MP4/28451778.mp4 | 0–2.267 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press the orange power button on the air conditioner. Recording: DROID TRI+52ca9b6a+2023-10-18-13h-21m-51s (a person teleoperates a Franka, CC-BY 4.0).

The living room of remote_to_side_table, a minute earlier. The jaws come from above the side table, shut on the way (4.4 s), press the orange key at the end of the control panel with their tips from 6 s to 7.3 s and leave.

Measured: the panel's keys, display and edges from both room pictures (their rays meet within 1 mm); the row of keys also from three wrist pictures. The pictures put the keys about 1 cm lower than the pressing finger reached:
the machine stands where the finger puts it, 12 mm higher than in the pictures (the keys there are drawn that much too high).
Guesses: the way of a key (3 mm) and its spring (1.2 to 2.1 N), friction.
Not as in the video: only the four keys at the power key's end and the one at the other end go in; the display does not change when the key is pressed; no writing beside the keys; the machine cannot be moved; the easy chair stands as it did a minute later.
"""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import MU, loose

SOFA, TOP = -32., -.244                                     # the sofa's turn in the arm's frame; the side table's top
CORNER, EDGE = (.4000, -.0440), 60.9                        # the table's corner beside the seat, the direction of its edge along the sofa
KEYS = 'power', 'clean', 'fan', 'mode', 'timer'            # the ones that go in; the three beside the display's other end are fixed


scene = dict(
    title='Press the orange power button on the air conditioner', task='ac_power_button', exposure=.3, arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))),
    objects=[
        dict(name='air_conditioner', model='ac_panel', at=[.6385, .2535, .0120], yaw=1.5, joints={k: dict(mass=.004, friction=.02, damping=.4, mu=.25) for k in KEYS}),
        dict(name='blue_remote', model='blue_remote', at=[.4370, .1900, TOP+.0002], yaw=59.1, **loose('plastic', .12)),
        dict(name='grey_remote', model='dark_grey_remote', at=[.3780, .2455, TOP+.0002], yaw=59.1, **loose('plastic', .15)),
        dict(name='sofa', model='brown_sofa', at=[0, 0, 0], yaw=SOFA, friction=MU['cloth']),
        dict(name='side_table', model='dark_side_table', at=[*CORNER, TOP], yaw=EDGE),
        dict(name='hose', model='ac_hose', at=[0, 0, 0], yaw=SOFA),
        dict(name='room', model='round_living_room', at=[0, 0, 0], yaw=SOFA),
        dict(name='stand', model='locking_bench', at=[0, 0, 0]),
    ],
    views=views('ac_power_button'), work=[[.686, .608, .03], [.693, .353, .03]],         # both sims wait at the same place, over the panel
)


def pressed(r, key):
    """This key went in by two thirds of its way, no other by more than 1.3 mm at any time, and it is out again."""
    way = {k: -1e3*np.array([r.angle(f'air_conditioner/{k}', i) for i in range(len(r.states))]) for k in KEYS}
    other = max(way[k].max() for k in KEYS if k != key)
    return dict(pressed=way[key].max() > 2., no_other=other < 1.3, let_go=way[key][-1] < 1., deepest_mm=way[key].max(), other_mm=other)


def success(r):
    return pressed(r, 'power')
