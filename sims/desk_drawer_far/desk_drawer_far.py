"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-18/Wed_Oct_18_16%3A32%3A57_2023/recordings/MP4/28451778.mp4 | 0–5.217 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the top drawer away from the chair in the block of four small drawers of the desk. Same scene and same start as desk_drawer_near; only the text tells which drawer.

Not recorded: the grip, the pull and the letting go are those of DROID TRI+52ca9b6a+2023-10-18-16h-32m-57s (CC-BY 4.0); from 6 to 22 s the path was moved 183 mm to the drawer beside it. In the video this drawer stays shut.
Scene, rule and measurements: desk_drawer_near.
"""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import slide

FRONT, HIGH = -.2245, -.099                               # the plane of the drawers' fronts, the top of the desk
DRAWERS = 'near_top', 'far_top', 'near_low', 'far_low'


scene = dict(
    title='Open the top drawer away from the chair in the block of four small drawers of the desk', task='desk_drawer_far', exposure=.3, arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.0290, full=True))),
    objects=[
        dict(name='desk', model='study_worktop', at=[0, FRONT, HIGH], joints={n: slide(1.1, 'wood') for n in DRAWERS}),
        dict(name='things', model='study_desk_things', at=[0, 0, 0]),
        dict(name='room', model='round_study', at=[0, 0, 0]),
        dict(name='stand', model='desk_stand', at=[0, 0, 0]),
    ],
    views=views('desk_drawer_far'), back=-.005,          # only the tips of the pads hold the knob: 5 mm deeper the Franka is steady
    work=[[.36, -.04, -.20], [.53, -.04, -.20]],        # all sims of this desk wait at the same place, before its drawers
)


def opened(r, name):
    """This drawer stands open by 12 cm or more and rests, the hand has let go of it, the other three stay shut."""
    q = {n: r.angle(f'desk/{n}') for n in DRAWERS}
    return dict(open=q[name] > .12, others_shut=max(abs(v) for n, v in q.items() if n != name) < .01, released=np.linalg.norm(r.points(f'desk/{name}')-r.frame('hand')[1], axis=1).min() > .03,
                still=abs(q[name]-r.angle(f'desk/{name}', -min(30, len(r.states)))) < .002, out_mm=1e3*q[name])


def success(r):
    return opened(r, 'far_top')
