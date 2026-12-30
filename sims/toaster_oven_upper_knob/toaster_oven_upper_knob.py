"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-01/Thu_Feb__1_14%3A23%3A27_2024/recordings/MP4/28451778.mp4 | 0–3.067 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn the upper of the two knobs of a black mini oven to the right. Recording: DROID TRI+52ca9b6a+2024-02-01-14h-23m-27s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The hand comes from above, closes on the rim of the upper knob (43 mm, 5.9 s), swings over to the right by 46 degrees until 9.2 s, the knob with it, opens and goes back.
Measured: the knob's axis from the hand's own turning (it runs through the grip to 1.2 mm, leans by 11 degrees; the two clicked knob faces say 7; built with 9.5), the oven's upper corners, both knob faces and the
toaster's corner clicked in both room cameras (rays 2 to 6 mm apart; both cameras DOUBTFUL .54 and .62, their outlines lie on the arm), the table's height (.027 above the arm's foot, good to 1 cm).
How far the knob sticks out (19 mm) from the wrist picture. The Franka's hand leans 12 degrees more to the front than the recorded one (`lean`), else its broader palm touches the end of the door handle. Guesses: how hard the knob turns, its end stops, the print, everything the pictures do not show.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge
from tools.run import SIMS

T = .027                                                 # the table against the arm's foot


def table_with_oven(name, title):
    """The white table with the mini oven, the same for all tasks at its knobs."""
    knob = hinge(mass=.02, width=.043, kind='stiff', friction=.15, damping=.004, mu=.5)         # so that the recorded hand turns it as far as in the video, not further as it lets go
    return dict(
        title=title, task=name, exposure=-.1, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.043, full=True, points=.005))),
        objects=[
            dict(name='oven', model=('black_mini_oven', dict(mark_width=.008)), at=[.4375, .114, T], yaw=-1.3, joints={'knob_upper': knob, 'knob_lower': knob}),
            dict(name='toaster', model='steel_toaster', at=[.582, -.155, T], yaw=-75.3),
            dict(name='kettle', model=('counter_glass_kettle', dict(fixed=True)), at=[.830, .035, T], yaw=-50.),
            dict(name='towels', model='counter_paper_towels', at=[.834, -.300, T]),
            dict(name='pan', model='counter_steel_pan', at=[.427, .562, T]),
            dict(name='room', model='counter_white_room', at=[0, 0, T]),
            dict(name='stand', model=('robot_stand', dict(ground=round(T-.7195, 4))), at=[0, 0, 0]),
        ],
        views=views('toaster_oven_upper_knob'),
        work=np.load(SIMS/'toaster_oven_upper_knob/toaster_oven_upper_knob.npz')['work'].round(3).tolist(),          # the arm waits at the same place for both knobs, seen by the same camera
    )


scene = dict(table_with_oven('toaster_oven_upper_knob', 'Turn the upper knob of the black mini oven to the right by 33 to 125 degrees'), real={'oven/knob_upper': 46.}, lean=((.4413, .1445, .1681), (.981, -.020, -.191), 12.))


def turned(r, which, way=1):
    """This knob is turned by 33 degrees or more (video: 46), way 1: to the right, -1: to the left; the other one is not."""
    a, b = (f'oven/knob_{k}' for k in ((which, 'lower') if which == 'upper' else (which, 'upper')))
    q, other = r.angle(a), r.angle(b)
    return dict(turned=33 < way*q < 125, still=abs(q-r.angle(a, -30)) < 1.5, other_stays=abs(other) < 5, hand_off=r.distance('hand', a) > .06, turned_deg=round(q, 1), other_deg=round(other, 1))


def success(r):
    return turned(r, 'upper')
