"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0375/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=11502.520,11509.320 | 11502.520–11509.320 s | Licence: CC BY 4.0

Put the pen into the pen holder. Recording: hifi_put_the_pen_into_the_pen_holder.

The desk, the holder, the pen and the room were measured in the head and wrist videos, with both cameras fitted to the recorded hand
path (about 1 pixel). That leaves some 5 mm of doubt between hand and objects; within it the pen lies where the grasp works best.
The pen's clip rests on the desk. The jaws turn it a little, close on the lip of its cap (1.3 s), carry it cap first over the holder and
open at 4.6 s; its barrel drops on the far rim and it slides in.
"""
import numpy as np

from engine.compile import mat_quat

LIP, YAW, ROLL = (.1455, .1645), 91., 28.                # the cap's lip, where the barrel points, and how far the clip hangs down
c, s, a = np.cos(np.radians(YAW)), np.sin(np.radians(YAW)), np.radians(ROLL)
along, right = np.array([c, s, 0]), np.array([s, -c, 0])
clip = np.cos(a)*right-np.sin(a)*np.array([0, 0, 1])

scene = dict(
    title='Put the pen into the pen holder', task='hifi_put_the_pen_into_the_pen_holder', exposure=1.6,
    objects=[
        dict(name='pen', model=('marker_pen', dict(cap=.0132, barrel=.0112)), at=[*LIP, .0066], quat=mat_quat(np.column_stack([clip, np.cross(along, clip), along])).tolist(), mass=.011, friction=.5),
        dict(name='holder', model='pen_holder', at=[-.0040, .1705, 0], yaw=-1, mass=.16, friction=.5),
        dict(name='desk', model='desk', at=[0, 0, 0]),
        dict(name='grommet', model='cable_grommet', at=[.288, .174, 0]),
        dict(name='rack', model='steel_rack', at=[.49, .63, 0]),
        dict(name='bottle_a', model='water_bottle', at=[.79, .46, .24], yaw=20),
        dict(name='bottle_b', model='bottle', at=[1.12, .40, .24], yaw=150),
        dict(name='cup', model='hex_cup', at=[.56, .25, -.03], yaw=10),
        dict(name='railing', model='railing', at=[-1.60, -1.25, -.74], yaw=90),
        dict(name='room', model='brick_office', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.42, -.24, .42), target=(.06, .20, .04), fov=52), dict(eye=(-.26, -.10, .34), target=(.05, .19, .05), fov=52)],
)


def success(r):
    p = r.points('pen', 'holder')
    low = p[p[:, 2] < .100]                              # all of the pen below the rim must be between the walls
    return dict(holder_stays=np.linalg.norm(r.track('holder')[-1]-r.track('holder')[0]) < .10,
                in_holder=len(low) > 0 and np.abs(low[:, :2]).max() < .036 and low[:, 2].min() < .012, holder_upright=r.tilt('holder') < 30,
                holder_moved_mm=1e3*np.linalg.norm(r.track('holder')[-1]-r.track('holder')[0]), still=r.speed('pen') < .02 and r.speed('holder') < .02,
                released=np.linalg.norm(r.points('pen')-r.frame('hand')[1], axis=1).min() > .03)
