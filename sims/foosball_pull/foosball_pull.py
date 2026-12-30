"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-19/Fri_May_19_10%3A33%3A51_2023/recordings/MP4/23404442.mp4 | 0–2.05 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the outermost rod of a football table far out by its handle. Recording: DROID IRIS+7dfa2da3+2023-05-19-10h-33m-51s
(a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. From above it closes on the wooden handle at 5.9 s (jaws 36 mm), pulls it 16 cm towards itself along the rod's line until 7.6 s,
lets go at 8.0 s and leaves upwards.
Same table, place and height as foosball_twist, five minutes later: only the rods stand otherwise, as clicked in both room cameras (a few px).
The hand's way is straight and along the rod to 1.5 mm. In the replay the rod comes out 166 mm, in the video 157 (its collar in the second room camera, +-10).
Guesses: the rod slides only, though the real one also turns; its mass (1.3 kg) and friction (wood: 3 N). Stops where the players meet the side board."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import slide

TOP, YAW = -.023, 57.9
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.036, full=True)))
scene = dict(
    real={'table/rod': .157},                              # its collar in the second room camera, before and after
    title='Pull the outermost rod of the football table far out', task='foosball_pull', exposure=0., arm=HAND,
    objects=[
        dict(name='table', model=('foosball', dict(moves=1, joint='slide', near=.190, turn=-60, turns={2: -190}, limits=(-.03, .19))), at=[.3331, -.0712, TOP], yaw=YAW, joints={'rod': slide(1.3, 'wood')}),
        dict(name='stand', model=('foosball_stand', dict(ground=round(TOP-.88, 4))), at=[0, 0, 0]),
        dict(name='room', model='games_room', at=[.3331, -.0712, TOP], yaw=YAW),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('foosball_pull'),
)


def success(r):
    q = r.angle('table/rod')
    return dict(out=q > .13, still=abs(q-r.angle('table/rod', -min(30, len(r.states)))) < .004,
                let_go=np.linalg.norm(r.points('table/rod')-r.frame('hand')[1], axis=1).min() > .03, pulled_mm=1e3*(q-r.angle('table/rod', 0)))
