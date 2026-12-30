"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-24/Tue_Oct_24_13%3A22%3A46_2023/recordings/MP4/28451778.mp4 | 0–2.483 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Shut the running kitchen tap: push its upright lever forward and down. Recording: DROID TRI+52ca9b6a+2023-10-24-13h-22m-46s (a person teleoperates a Franka, CC-BY 4.0).

The corner of the white tiled kitchen (rolltop_kitchen's house) with a double sink under a window with a flowered curtain. The jaws shut on nothing at 2.8 s; the closed fist goes behind the lever's end and pushes it forward and down (7.3 to 8.2 s).
Cameras: both room cameras fitted to the arm's outline (FINE .61 and .76). Measured: rays of the lever's end from both meet within 1.3 mm at the start and .4 mm at the end; with the axis in the middle of the tap this
gives an axis 145 mm above the tiles, a lever of 135 mm and a way from 19.9 to 42.3 degrees from upright. Its end stop is one degree behind (43.3), as in tap_lever_down. The outline of tap, spout and lever comes from one ray each.
The two cameras differ by 1 to 2 cm along the counter's front edge; the sink lies between them. The lever leans 40 degrees away from the spout, as in the picture.
Fixed: all that stands around. No water runs. The room behind the cameras is made up. Guessed: how stiff the lever is (materials.hinge 'stiff', .15 kg, .13 m). Tuned: nothing.
`ready --physics` DOUBTFUL: start 23 of 32 with the hand off by 5 mm; friction x1.5: 1 of 8 (the finger then sticks to the lever's round end and stops short). At 3 mm 32 of 32 with both hands."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

O, YAW = np.array([.545, -.190, .037]), 34.5             # where the front edges of both counters meet, in the arm's frame
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
put = lambda x, y, z: [float(v) for v in O+[C*x-S*y, S*x+C*y, z]]      # a point of the kitchen's frame

scene = dict(
    title='Shut the kitchen tap: push its lever forward and down', task='kitchen_lever_shut', exposure=0., arm=arm(),
    objects=[
        dict(name='tap', model='steel_lever_tap', at=put(.540, .361, .0122), yaw=YAW+205., joints={'lever': hinge(.15, .13, 'stiff')}),
        dict(name='kitchen', model='white_sink_room', at=put(0, 0, 0), yaw=YAW),
        dict(name='things', model='round_sink_things', at=put(0, 0, 0), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.893)), at=[0, 0, 0]),
    ],
    views=views('kitchen_lever_shut'),
)


def success(r):
    q = r.angle('tap/lever')
    return dict(shut=q > 36, still=abs(q-r.angle('tap/lever', -min(30, len(r.states)))) < 1, turned_deg=q-r.angle('tap/lever', 0), lever_deg=q)
