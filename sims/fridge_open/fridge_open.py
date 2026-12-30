"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-11-24/Fri_Nov_24_22%3A12%3A20_2023/recordings/MP4/27432424.mp4 | about 5.817–10.383 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open a fridge that shuts by itself. Recording: DROID IPRL+89b42cd2+2023-11-24-22h-12m-20s, from 24.75 s on (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws close on the handle bar of the lower door (25.7 s), draw, and slip off its front at 26.7 s. The door swings on by itself and glides back to 25 degrees (30.4 s), but swings
further out than in the video (44 degrees, some 36 there); the hand goes round its edge and pushes it on from inside: 55 degrees at 39 s (53 to 55 there), 79 at the end (76 there). The hand holds it there: let go, the door shuts by itself.
Cut off: two tries before that (12.8 and 20.6 s), after which the door had fallen shut again.
Measured: the fridge's place, the door's size (767 mm) and its hinge from 31 clicks in both room cameras in one fit (3.5 px in the middle, at worst 7.4), under the condition that the open door clears the cabinet: the hinge lies
25 mm from the door's side and 47 mm behind its front. Without that condition it came out at 48 and 47 mm (3.0 px, 6.6), and the door's rear edge went 20 mm into the cabinet.
The pull that shuts the door and the friction in its hinge are measured on the free swing between 26.7 and 30.4 s: 14 angles, met within .2 degrees by a closing pull of .1 (angle + 100 deg) /s2 and a friction of 4.2 deg/s2
(angles by the fit without the condition, up to 1.5 degrees larger). `stiffness`, `rest`, `friction` and `damping` are these times the door's inertia.
The Franka's path is ours: when it repeats the recorded one, the door shuts before the hand is behind it. So it holds the handle bar to the end, the fingers 50 degrees down, and turns along with the door, to 69 degrees.
Guesses: the door's weight with what stands in it (19 kg; it scales the forces, not the movement), the rounded front edges of the handle bar (the finger hooks on sharp ones), what is in the fridge. Only the door moves.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import NEW

scene = dict(
    title='Open the lower door of the fridge at least 60 degrees', task='fridge_open', exposure=.6, start_over='path', real={'corner/door': 77}, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.033, full=True, points=.005))),
    objects=[
        dict(name='corner', model='shoebox_fridge', at=[1.0684, .2601, .2559], yaw=-50.15, joints={'door': dict(mass=19., friction=.235, damping=.0225, mu=NEW['plastic'], stiffness=.325, rest=-1.745)}),
        dict(name='stand', model=('robot_stand', dict(ground=-.870)), at=[0, 0, 0]),
    ],
    views=views('fridge_open'),
)


def success(r):
    q = r.angle('corner/door')
    return dict(open=q > 60, still=abs(q-r.angle('corner/door', -30)) < 1.5, open_deg=q)
