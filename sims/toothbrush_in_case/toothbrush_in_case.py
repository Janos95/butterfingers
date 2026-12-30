"""Source: https://huggingface.co/datasets/villekuosmanen/pack_electric_toothbrush (dataset) | 0–120.5 s | Licence: Apache-2.0

Pack an electric toothbrush: its brush head into the slot of the travel case, the handle beside it, then shut the case.

Recording: villekuosmanen/pack_electric_toothbrush on Hugging Face (Apache-2.0), episode 0, a recorded robot with two arms. It needs 40 s and three goes for the head alone. Here one hand does it all.

Sizes: round brush heads are 71 mm long and 13 mm wide, handles of this make 28 mm thick (data sheets); the case in proportion to them in the wrist pictures (+-5 %): 215 x 61 x 47 mm shut, walls 1.2 mm. Guesses: the play of the
head in its slot (1 mm round the brush, .6 mm in the first rib, whose far side the blue ring must not pass), the height of the ribs (12 mm, taller by 5 than the head's axis) and of the wall round the slot (7 mm), weights, friction. The crease
is a weak spring, slack at 109 degrees, with .04 N of friction at the edge: the half falls open when let go early and shut when let go late, and two tabs then hold with 3 N: guesses. The path is ours.
STAND-IN: the tabs catch without a click of their own; bristles are stiff.
"""
import numpy as np

from engine.materials import catch, hinge, loose
from engine.compile import mat_quat, quat_mat

CASE, YAW = (-.030, -.100), 0.                           # the near end of the crease
HEAD, TURN = (.118, -.010), -10.                         # the head's open end and where it points
FOOT, POINT = (.270, .105), 62.                          # the handle's foot and where it points
START = (.120, -.040, .200)

scene = dict(
    title='Fit the brush head in the outer slot of the ribbed half of the clear case, bristles up and open end toward the handle. Lay the handle with its shaft toward the slots and close the case fully.', task='toothbrush_in_case', exposure=.9,
    objects=[
        dict(name='case', model='toothbrush_case', at=[*CASE, .0003], yaw=YAW, **loose('plastic', .030), joints={'lid': {**hinge(.028, .060, 'fold', mu=.25), **catch(3., .060), 'stiffness': .002, 'rest': 1.9}}),
        dict(name='head', model='brush_head', at=[*HEAD, .0067], yaw=TURN, **loose('plastic', .006)),
        dict(name='brush', model='travel_toothbrush', at=[*FOOT, .0142], yaw=POINT, **loose('plastic', .130)),
        dict(name='beans', model='canister', at=[.02, .42, 0]),
        dict(name='bottle', model='remote_water_bottle', at=[.24, .43, 0]),
        dict(name='tissues', model='tissue_box', at=[-.30, .42, 0], yaw=8.),
        dict(name='table', model='pine_table', at=[0, -.24, 0]),
        dict(name='room', model='toothbrush_white_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.45, -.55, .55), target=(.05, .02, .02), fov=45), dict(eye=(-.40, -.50, .50), target=(.05, .02, .02), fov=45)],
)


def success(r):
    h, b = r.local(r.track('head')[-1][:3], 'case'), r.local(r.track('brush')[-1][:3], 'case')
    C, H, B = r.frame('case')[0], r.frame('head')[0], r.frame('brush')[0]
    across, along = C[:, 0] @ H[:, 1], C[:, 1] @ H[:, 1]
    lid = r.angle('case/lid')
    away = min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ('case', 'case/lid'))
    # In its slot: the axis 7 to 8 mm over the case's foot, the open end 137 mm along, the ring before the first rib (141 mm).
    return dict(head_in_slot=abs(h[0]-.0445) < .003 and .128 < h[1] < .1395 and abs(h[2]-.0075) < .0015 and along > .995 and abs(C[:, 2] @ H[:, 1]) < .03, bristles_up=C[:, 2] @ H[:, 2] > .85,
                handle_in=.005 < b[0] < .050 and 0 < b[1] < .030 and .012 < b[2] < .018 and C[:, 1] @ B[:, 1] > .99, shut=lid < 2.5, still=r.speed('case') < .02, let_go=away > .02,
                lid_deg=lid, head_x_mm=1e3*(h[0]-.0445), head_y_mm=1e3*(h[1]-.137), head_z_mm=1e3*(h[2]-.007), handle_z_mm=1e3*b[2])
