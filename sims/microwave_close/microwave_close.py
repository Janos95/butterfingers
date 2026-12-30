"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0289/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=14479.640,14489.440 | 14479.640–14489.440 s | Licence: CC BY 4.0

Close the microwave door. Recording: hifi2_close_the_microwave_door. Test only: held-out recording.

The small microwave of cup_microwave, 10 % lower. Points clicked in the wrist video before, during and after the push (corners, knobs, latch slots,
the tape on the table) give its place and the table. The door stands 36 degrees open: its free edge is 324 mm from the hinge, as wide as the door.
The open jaws come in around the free edge; the left one pushes the door's face, slides 40 mm towards the hinge on the way and presses it shut.
The latch is missing: friction in the hinge has to hold the closed door."""
import numpy as np

scene = dict(
    title='Close the microwave door', task='hifi2_close_the_microwave_door', exposure=.6,
    objects=[
        dict(name='microwave', model='low_microwave', at=[-.1415, .332, 0], yaw=-26, joints={'door': dict(mass=1.1, damping=.10, friction=.10, mu=.35)}),
        dict(name='table', model=('taped_table', dict(x0=0, x1=.64, y0=0, y1=.64)), at=[-.503, .456, 0], yaw=-34),
        dict(name='chair', model='office_chair', at=[-1.15, 1.05, -.74], yaw=60),
        dict(name='cabinet', model=('cabinet', dict(size=(.9, .45, .85), rgb=(.55, .03, .04))), at=[-.80, 2.08, -.74], yaw=-14),
        dict(name='hall', model=('storage_hall', dict(x0=-1.9, x1=3.2, y1=2.6, floor='concrete', back='windows', left='brick')), at=[0, 0, 0], yaw=-14),
    ],
    views=[dict(eye=(.42, -.42, .52), target=(-.08, .22, .10), fov=58), dict(eye=(-.42, -.30, .48), target=(-.10, .20, .10), fov=60)],
)


def success(r):
    q = r.angle('microwave/door')
    return dict(hand_clear=np.linalg.norm(r.points('microwave/door')-r.frame('hand')[1], axis=1).min() > .05,
                closed=abs(q) < 3, still=abs(q-r.angle('microwave/door', -50)) < .5, released=r.distance('hand', 'microwave/door') > .10, door_deg=q)
