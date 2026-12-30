"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-18/Wed_Oct_18_18%3A24%3A10_2023/recordings/MP4/29513368.mp4 | 0–2.867 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn the upper dial clockwise. DROID TRI+52ca9b6a+2023-10-18-18h-24m-10s
shows the upper dial from the side. Wrist camera 16522755 shows the grip.
The replay adapts the lower-dial trajectory from the same kitchen at
18h-27m-50s, raising the grip by the 76.5 mm dial spacing. Closing the jaws
straightens the initial 17 degree tilt before the roughly 40 degree turn.
Scene and measurements as in toaster_oven_low_dial.
"""
from models.scenes.robot_views import TRI, arm, views
from engine.materials import hinge, loose

AT, YAW = [0.6184, -0.1357, .1370], -11.3                   # the counter under the dials; the kitchen against the arm's base
START = dict(top=-.30, low=0.)                             # how the dials stand at first, radians, to the right
DIALS = 'top', 'low'


def on(x, y, z=0.):
    """A place in the oven's frame, in the arm's."""
    from math import cos, radians, sin
    a = radians(YAW)
    return [AT[0]+cos(a)*x-sin(a)*y, AT[1]+sin(a)*x+cos(a)*y, AT[2]+z]


scene = dict(
    title='Turn the top dial of the toaster oven clockwise', task='toaster_oven_top_dial', exposure=.9, arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.0110, full=True))), real={'oven/top': 57.},
    objects=[
        dict(name='oven', model='white_toaster_oven', at=on(0, 0, .0003), yaw=YAW, joints={n: dict(hinge(.03, .021, 'stiff'), q0=START[n]) for n in DIALS}),
        dict(name='things', model='oven_things', at=on(0, 0), yaw=YAW),
        dict(name='rolling_pin', model='rolling_pin', at=on(-.225, .130, .0304), yaw=YAW+3., **loose('wood', .45)),
        dict(name='kitchen', model='oven_kitchen', at=on(0, 0, -.0003), yaw=YAW),
        dict(name='stand', model='oven_stand', at=[0, 0, 0]),
    ],
    views=views('toaster_oven_top_dial'),
    work=[[.60, -.13, .205], [.60, -.13, .285]],        # all sims of this oven wait at the same place, before its dials
)


def turned(r, name):
    """This dial stands 25 to 80 degrees to the right of upright and rests, the hand has let go of it, the other one stands as before."""
    import numpy as np
    other, = [n for n in DIALS if n != name]
    q = r.angle(f'oven/{name}')
    return dict(turned=25 < q < 80, other_still=abs(r.angle(f'oven/{other}')-np.degrees(START[other])) < 5, released=np.linalg.norm(r.points(f'oven/{name}')-r.frame('hand')[1], axis=1).min() > .03,
                still=abs(q-r.angle(f'oven/{name}', -min(30, len(r.states)))) < 1, turned_deg=q)


def success(r):
    return turned(r, 'top')
