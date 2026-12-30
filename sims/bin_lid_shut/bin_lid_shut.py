"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-02/Thu_Nov__2_16%3A19%3A10_2023/recordings/MP4/20252535.mp4 | 0–3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Close the green lid of a kitchen compost bin. Recording: DROID TRI+52ca9b6a+2023-11-02-16h-19m-10s (12.6 s).
0.0  the lid stands open, a little past upright; the hand comes from the arm's side, its fingers wide apart
7.6  the hand comes down over the lid's upper edge, one finger behind it, one before it
9.2  pulls the edge forward with the finger behind it; the lid passes the balance and falls shut by itself (9.9 to 10.3 s in the video, 10.1 to 10.6 s here)
11.  the hand goes on forward and stays above the shut lid
Nothing is gripped: the jaws stay open all the time.
Measured: the lid's outline and its hinge line from both room cameras through the plane of the open lid, in this recording and in 16h-27m-15s, where the bin is turned round (2 to 6 mm between the two);
it stands 88 degrees open here and 94 there, 91 is built. Trolley edge, bottles, bag, bowl and towel by clicks in both cameras. The bin stands 6 mm nearer to the camera at y = -.55 than its picture says, as the real hand lies beside the recorded one by that much while it touches the lid.
Guessed: the lid's weight. With .20 kg the furniture hinge of materials.py holds it at 73 degrees, which it does not in the video; with .26 kg it falls when the real one does. The bin is fixed to the table (the real one does not move here), the bag is solid."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

TOP, YAW, EDGE = .072, 7.1, .2505

scene = dict(
    title='Close the green lid of the white compost bin', task='bin_lid_shut', exposure=.6, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.085, full=True))),
    objects=[
        dict(name='bin', model=('compost_bin', dict(open=91., stop=91., hinge=.258)), at=[.523, .134, TOP+.0002], yaw=185.5, joints={'lid': hinge(.26, .21)}),
        dict(name='room', model='trolley_room', at=[EDGE, 0, TOP], yaw=YAW),
        dict(name='beans', model=('snack_bag', dict(size=(.115, .070, .215))), at=[.835, -.372, TOP+.0002], yaw=-88),
        dict(name='big_bottle', model=('pet_bottle', dict(r=.045, height=.30)), at=[.800, -.485, TOP+.0002]),
        dict(name='bottle', model='pet_bottle', at=[.352, .215, TOP+.0002]),
        dict(name='bottle_2', model='pet_bottle', at=[.395, .285, TOP+.0002]),
        dict(name='stand', model=('robot_stand', dict(ground=-.8279)), at=[0, 0, 0]),
    ],
    real={'bin/lid': 91},
    views=views('bin_lid_shut'),
)


def success(r):
    q = np.array([r.angle('bin/lid', i) for i in range(max(0, len(r.states)-25), len(r.states))])
    away = np.linalg.norm(r.points('bin/lid')-r.frame('hand')[1], axis=1).min()
    return dict(shut=abs(q[-1]) < 4, still=np.ptp(q) < .5, hand_away=away > .06, lid_deg=q[-1], hand_mm=1e3*away)
