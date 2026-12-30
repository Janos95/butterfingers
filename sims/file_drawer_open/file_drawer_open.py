"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/GuptaLab/success/2023-05-28/Sun_May_28_17%3A05%3A43_2023/recordings/MP4/22246076.mp4 | 0–2.667 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the bottom drawer of the beige filing cabinet. Recording: DROID GuptaLab+553d1bd5+2023-05-28-17h-05m-43s
(a person teleoperates a Franka, CC-BY 4.0; its instruction: "Open the bottom drawer"), the cleaner sibling of the listed 17h-01m-41s, where the shut fingers fold around the pull.

The arm takes the recorded joint angles. The open hand comes to the pull (4.5 s), one jaw goes behind it, the other round its end; shut by 5.9 s, the drawer comes out from 6.4 s and runs 38 cm (39.6 cm in the
video), the jaws open at 8.8 s and the hand leaves upwards.
Cabinet, drawers, labels and pulls: corners clicked in both room cameras (1 to 3 mm). The right camera shows the arm 8 pixels off where the hand works (it fits elsewhere), so the cabinet stands 12 mm nearer to the arm and
6 mm higher than the two cameras say: how far the drawn arm lies off the real one there, in three recordings; the wrist camera says the same within 4 mm. Within that error it stands 2.8, .9 and -2 mm (x, y, z) from the middle, where the jaws cut less than 1 mm
into the pull: the person's hand runs 13 mm aside of the drawer's line, which soft fingers allow and these do not. In the two other recordings of the same drawer that run beside this one the drawer opens too (34 and 33 cm),
there with 1.3 and 1.2 mm of overlap; the Franka's own demonstration stays at .8.
Guesses: the drawer's weight (7 kg with what lies in it) and its runners, what lies in it (fixed, seen from above only), the room behind the camera. The hand is kept 5 to 10 mm off its path while it holds the pull,
up to 20 mm when it leaves: the real fingers give way, these do not."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import slide

CORNER, YAW = [.8228, -.2253, .1338], -33.70                  # lower left corner of the beige cabinet's front; the counter's top is there
CAMERA = [.02661, -.07238, .13816, -.00241, .98282, .18356, .01931], 365.5, 0.            # this laboratory's wrist camera, as recorded

scene = dict(
    title='Open the bottom drawer of the beige filing cabinet at least 25 cm', task='file_drawer_open', exposure=.7,
    arm=dict(arm(wrist=CAMERA), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='cabinet', model='file_cabinet', at=CORNER, yaw=YAW, joints={'drawer': slide(7., 'runner')}),
        dict(name='white', model=('white_cabinet', dict(drawer=None)), at=[.866, .2525, .1358], yaw=2.3),
        dict(name='office', model='file_office', at=[0, 0, .006]),
        dict(name='stand', model=('robot_stand', dict(ground=-.764)), at=[0, 0, 0]),
    ],
    views=views('file_drawer_open'), real={'cabinet/drawer': .396},
)


def success(r):
    q = r.angle('cabinet/drawer')
    return dict(open=q > .25, still=abs(q-r.angle('cabinet/drawer', -30)) < .005, open_mm=1e3*q)
