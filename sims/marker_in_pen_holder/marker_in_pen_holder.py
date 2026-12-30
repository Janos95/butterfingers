"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0326/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15832.160,15846.600 | 15832.160–15846.600 s | Licence: CC BY 4.0

Put the two-ended marker into the pen holder. Test only: held-out recording. Recording: hifi_put_the_pen_into_the_pen_holder__ho_scene.

The marker lies on a round table, its clip on the table top. The jaws close around its middle at 7.5 s, turn it upright, big cap down, and open at 10.5 s with
the cap at the holder's rim. Places come from clicks in the wrist video, right to about 5 mm; the holder stands and the
marker lies up to 9 mm from the measured places, where the recording works best. The marker is 9.1 mm thick, as the recorded gap of 9.9 mm asks for.
"""
import numpy as np

from engine.compile import mat_quat

YAW, ROLL, HOLDER = np.radians(186.6), np.radians(121.5), (.168, .744)
c, s, cr, sr = np.cos(YAW), np.sin(YAW), np.cos(ROLL), np.sin(ROLL)
lie = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])

scene = dict(
    title='Put the pen into the pen holder', task='hifi_put_the_pen_into_the_pen_holder__ho_scene', exposure=1.2,
    objects=[
        dict(name='pen', model=('twin_marker', dict(barrel=.0091)), at=[.3367, .4830, .0050], quat=mat_quat(lie).tolist(), mass=.013, friction=.5),
        dict(name='holder', model='pen_holder', at=[*HOLDER, .0002], yaw=5, mass=.16, friction=.5),
        dict(name='table', model=('cream_table', dict(r=.48)), at=[.204, .70, 0], yaw=20),
        dict(name='chair', model='office_chair', at=[.98, .92, -.74], yaw=120),
        dict(name='chair_2', model='office_chair', at=[-.25, 2.05, -.74], yaw=200),
        dict(name='rack', model='steel_rack', at=[.55, 2.30, 0], yaw=0),
        dict(name='room', model='work_hall', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.52, -.02, .46), target=(.24, .62, .02), fov=52), dict(eye=(-.32, .36, .36), target=(.20, .68, .05), fov=52)],
)


def success(r):
    p = r.points('pen', 'holder')
    low = p[p[:, 2] < .108]                              # all of the pen below the rim must be between the walls
    return dict(holder_stays=np.linalg.norm(r.track('holder')[-1]-r.track('holder')[0]) < .10, holder_upright=r.tilt('holder') < 30,
                in_holder=len(low) > 0 and np.abs(low[:, :2]).max() < .036 and low[:, 2].min() < .012, still=r.speed('pen') < .02 and r.speed('holder') < .02,
                released=np.linalg.norm(r.points('pen')-r.frame('hand')[1], axis=1).min() > .03)
