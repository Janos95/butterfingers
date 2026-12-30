"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0094/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17438.800,17448.200 | 17438.800–17448.200 s | Licence: CC BY 4.0

Open the toaster oven. Recording: hifi_open_the_oven_door__ho_scene. Test only: held-out recording.

The wrist camera, fitted to the hand's path, sees knobs, lamp and cavity from three sides: they give the oven's size, its place and the height of the
table. The open door in the same pictures gives the hinge line, 22 mm above the table. The jaws close on the right leg of the handle, carry the door
down until the handle rests on the table, and let go. The black flask stands on the left as in the video."""
import numpy as np

scene = dict(
    title='Open the oven door at least 72 degrees', task='hifi_open_the_oven_door__ho_scene', exposure=2.1,
    objects=[
        dict(name='oven', model=('bench_oven', dict(limit=1.43)), at=[-.0165, .437, 0], yaw=-1.5, joints={'door': dict(mass=.75, damping=.12, friction=.12, mu=.4)}),
        dict(name='table', model=('stone_table', dict(half=(.62, .36), power=2.8)), at=[-.02, .47, 0], yaw=-3),
        dict(name='flask', model='black_flask', at=[-.40, .45, 0], yaw=200),
        dict(name='chair', model='chair', at=[-.45, 1.28, -.74], yaw=170),
        dict(name='desk', model=('table', dict(x0=-.6, x1=.6, y0=-.3, y1=.3, white=True)), at=[.12, 1.95, 0], yaw=8),
        dict(name='hall', model=('hall', dict(wall=3.4, x0=-1.2, x1=2.1)), at=[0, 0, -.74], yaw=-3),
    ],
    views=[dict(eye=(.52, -.32, .52), target=(-.02, .36, .10), fov=56), dict(eye=(.46, .12, .30), target=(-.0, .38, .12), fov=62)],
)


def success(r):
    q = r.angle('oven/door')
    return dict(hand_clear=np.linalg.norm(r.points('oven/door')-r.frame('hand')[1], axis=1).min() > .05,
                open=q > 72, still=abs(q-r.angle('oven/door', -50)) < .5, released=r.distance('hand', 'oven/door') > .15, door_deg=q)
