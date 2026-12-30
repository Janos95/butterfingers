"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0074/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5229.200,5247.160 | 5229.200–5247.160 s | Licence: CC BY 4.0

Close the oven door. Recording: hifi2_close_the_oven_door. Test only: held-out recording.

It is the oven of toaster_oven_open: measured by itself in this wrist video it comes out within 1 %. Its place and the desk's height come from the same
clicked points; there the pads keep 208 to 222 mm from the hinge line while they lift the door, which is where the handle's left leg is. The door
starts 95 degrees open, lying over the desk's front edge. The jaws close loosely on the leg from below, lift it and press the door shut. The real
door is held shut by its springs; here friction in the hinge and its own weight, which leans on the frame, have to do."""
import numpy as np

scene = dict(
    title='Close the oven door', task='hifi2_close_the_oven_door', exposure=.9,
    objects=[
        dict(name='oven', model=('bench_oven', dict(racks=(.145,), limit=1.66)), at=[.0269, .281, 0], yaw=-6.8, joints={'door': dict(mass=.75, damping=.12, friction=.12, mu=.4, angle=95.)}),
        dict(name='desk', model=('white_desk', dict(size=(1.2, .60), height=.74)), at=[.02, .440, 0], yaw=-6.8),
        dict(name='vase', model=('rose_vase', dict(petals=(.93, .82, .45), accent=(.93, .60, .22))), at=[-.36, .57, 0]),
        dict(name='chair', model='office_chair', at=[.98, .38, -.74], yaw=200),
        dict(name='room', model='blinds_office', at=[0, .86, -.74], yaw=-6.8),
    ],
    views=[dict(eye=(-.55, -.32, .50), target=(.02, .24, .10), fov=56), dict(eye=(-.42, .0, .26), target=(-.02, .24, .10), fov=62)],
)


def success(r):
    q = r.angle('oven/door')
    return dict(hand_clear=np.linalg.norm(r.points('oven/door')-r.frame('hand')[1], axis=1).min() > .05,
                closed=q < 5, still=abs(q-r.angle('oven/door', -50)) < .5, released=r.distance('hand', 'oven/door') > .10, door_deg=q)
