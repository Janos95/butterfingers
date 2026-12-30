"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-24/Tue_Oct_24_15%3A04%3A33_2023/recordings/MP4/28451778.mp4 | 0–2.85 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open a wall cupboard by its round knob. Recording: DROID TRI+52ca9b6a+2023-10-24-15h-04m-33s, its first 11.4 s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws close on the chrome knob of the right door of the pair above the counter (3 to 6 s) and draw the door open to 53 degrees (to 10 s); they let go and the hand draws back.
Cut off: afterwards a loose cable of the hand pulls the door on and the hand pushes it from inside to about 82 degrees. That cable is not modelled, so the rest of the recording cannot be repeated.
Measured: the door's hinge from the circle that the hand runs while it holds the knob (off by .2 mm on average), its edges from 20 clicks in both room cameras (2 px on average, 6 at most): 53 to 56 degrees open
when the hand lets go, 53 here. Counter tiles, range and cupboards from clicks in the same cameras; the kitchen is that of rolltop_kitchen, other end. The door stays where it is left, in the video too.
Guesses: the door's weight (4.0 kg, from its size) and with it the friction in its hinges, the things in the cupboard, all that the cameras do not see. The blue bag is a firm heap. Everything but the door is fixed.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

scene = dict(
    title='Open the right cupboard door above the counter at least 35 degrees', task='knob_cupboard_open', exposure=0., start_over='path', real={'kitchen/door': 53},
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.032, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='white_tile_kitchen', at=[.3315, -.0451, -.033], yaw=1.5, joints={'door': hinge(4.0, .37)}),
        dict(name='stand', model=('robot_stand', dict(ground=-.893)), at=[0, 0, 0]),
    ],
    views=views('knob_cupboard_open'),
)


def success(r):
    q = r.angle('kitchen/door')
    return dict(open=q > 35, still=abs(q-r.angle('kitchen/door', -30)) < 1., hand_clear=np.linalg.norm(r.points('kitchen/door')-r.frame('hand')[1], axis=1).min() > .05, open_deg=q)
