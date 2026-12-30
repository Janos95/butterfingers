"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-09-22/Fri_Sep_22_19%3A22%3A46_2023/recordings/MP4/27432424.mp4 | 0–4.167 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Shut the kitchen tap: push its upright lever down towards the sink from behind. Recording: DROID IPRL+w026bb9b+2023-09-22-19h-22m-46s (a person teleoperates a Franka, CC-BY 4.0).

A steel tap with one lever stands behind a sink, its lever nearly upright and the water on. The closed fingers go behind the lever and push it to the front until it is shut.
Measured: the lever turns from 18.9 to 38.5 degrees from upright; its axis lies 140 mm above the counter (rays of its tip from both room cameras meet within 2 mm at the start and 6 mm at the end).
Counter, sink and tap from both room cameras of this recording (outlines within 3 px); the robot stood at another place than in the other recordings of this kitchen.
The lever's stop is shut, set one degree behind the measured end (39.5), so that the fingers do not press the lever against it by more than the real hand did.
Kept fixed: soap pumps, the bowl with the brush, cups, rack. No water runs. Guessed: how stiff the lever is (materials.hinge 'stiff', .15 kg, .12 m), what stands in the sink.
Tuned: nothing."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

O, YAW = np.array([.3582, 1.3120, -.0146]), 2.02              # the counter's front corner at the stove, in the arm's frame
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
put = lambda x, y, z: [float(v) for v in O+[C*x-S*y, S*x+C*y, z]]      # a point of the kitchen frame

scene = dict(
    title='Shut the tap: push its lever down', task='tap_lever_down', exposure=0., arm=arm(),
    objects=[
        dict(name='tap', model='white_lever_tap', at=put(.5515, -1.2835, .0003), yaw=YAW-6.5, joints={'lever': hinge(.15, .12, 'stiff')}),
        dict(name='kitchen', model='tap_kitchen', at=put(0, 0, 0), yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('tap_lever_down'),
)


def success(r):
    q = r.angle('tap/lever')
    return dict(shut=q > 33, still=abs(q-r.angle('tap/lever', -min(30, len(r.states)))) < 1, turned_deg=q-r.angle('tap/lever', 0), lever_deg=q)
