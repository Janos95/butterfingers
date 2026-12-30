"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-11/Tue_Jul_11_12%3A12%3A28_2023/recordings/MP4/23404442.mp4 | 0–6.98 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open a kitchen drawer by its bar.
Recording: DROID IRIS+226b9f35+2023-07-11-12h-12m-28s (29.8 s; a person teleoperates a Franka, CC-BY 4.0; its text: "Open the top drawer of the kitchen unit").
The drawer stands 67 mm open at the start.
The hand comes from above, 39 degrees off the vertical, closes once beside the bar without holding it (10.5 s), closes again round it (14 s), lets go for a
moment (17 s) and pulls the drawer out by 217 mm (14.5 to 25.5 s) while it turns 10 degrees round the bar; then the jaws open and the hand leaves (26 to 28.5 s).
Measured: the front as one stiff box that slides, in both room cameras in the first and the last frame, together with the cameras and the hand on the bar (0 to 3 px, one corner 5); the camera at the
refrigerator had to be fitted anew (15 px off at the hand before, 1 to 2 now, stored in this sim's file only).
The shut drawer below shows the plane of the fronts.
The bar is 12 mm thick, from the wrist's
picture.
It lies 16 degrees slanted between the pads, so the jaws stay 18 mm apart in the recording.
In the video the drawer ends 284 mm open.
Guesses: the drawer's weight (2.5 kg with what is in it) and its runners (ball bearings), what is hidden behind it.
Paper, bags and box in the drawer are one piece with it; bottle, cooker and
toaster on the stone cannot move; the head-set, a cable and the backpack are not there."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import slide

YAW = 193.488
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
AT = [.69935-.067*c, -.16456-.067*s, -.0043]             # the plane of the fronts; the drawer stands 67 mm open at the start

scene = dict(
    title='Pull the slightly open kitchen drawer wide open', task='kitchen_drawer_open', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0180, full=True))),
    objects=[
        dict(name='kitchen', model='copper_sink_corner', at=AT, yaw=YAW, joints={'drawer': dict(slide(2.5, 'bearing'), q0=.067)}),
        dict(name='stand', model='black_low_stand', at=[0, 0, 0]),
    ],
    views=views('kitchen_drawer_open'),
)


def success(r):
    q = r.angle('kitchen/drawer')
    return dict(open=q > .24, released=np.linalg.norm(r.points('kitchen/drawer')-r.frame('hand')[1], axis=1).min() > .03,
                still=abs(q-r.angle('kitchen/drawer', -min(30, len(r.states)))) < .002, out_mm=1e3*q)
