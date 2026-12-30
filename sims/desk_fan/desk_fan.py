"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0328/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9138.200,9151.240 | 9138.200–9151.240 s | Licence: CC BY 4.0

Pick up the desk fan and put it down. Recording: hifi3_pick_up_and_put_down_the_small_desk_fan.

The jaws close round the fan's neck at 4.7 s and hold it at a gap of 45.2 mm. Its foot and the grille's middle, seen from six sides, give the
place (to about 5 mm) and the table's height; it stands 6 mm further back than that, where the grasp holds most often. Differs from the
recording: there the head turns away on its joint as the hand comes in. This fan is one stiff piece, so the robot's right jaw catches it
at 4.3 s and turns the whole fan by some 40 degrees before the grip closes, the other way round.
After the set-down the same foot comes out 41 mm lower: the recorded height drifts. The path stays as it is, the table stands where it was
at the grasp, and at the end the jaws slide down the neck.
"""
import numpy as np

scene = dict(
    title='Pick up the desk fan and put it down', task='hifi3_pick_up_and_put_down_the_small_desk_fan', exposure=1.35,
    objects=[
        dict(name='fan', model='desk_fan', at=[.041, .106, 0], yaw=3, mass=.19, friction=.5),
        dict(name='table', model='round_table', at=[.005, .110, 0]),
        dict(name='far_table', model=('table', dict(x0=-.6, x1=.6, y0=-.3, y1=.3)), at=[-1.0, 1.70, 0], yaw=5),
        dict(name='chair', model='chair', at=[-1.25, .95, -.74], yaw=-60),
        dict(name='room', model='bright_office', at=[0, 0, 0], yaw=0),
    ],
    views=[dict(eye=(.50, -.22, .34), target=(.03, .11, .09), fov=52), dict(eye=(-.42, -.20, .30), target=(.04, .11, .10), fov=52)],
)


def success(r):
    z = r.track('fan')[:, 2]
    return dict(was_lifted=(z-z[0]).max() > .05, on_the_table=abs(r.points('fan')[:, 2].min()) < .003, upright=r.tilt('fan') < 5, still=r.speed('fan') < .02, released=np.linalg.norm(r.points('fan')-r.frame('hand')[1], axis=1).min() > .05)
