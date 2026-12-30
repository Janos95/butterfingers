"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0065/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=2255.600,2270.320 | 2255.600–2270.320 s | Licence: CC BY 4.0

Shut the flip lid of a pack of wet wipes. Recording: hifi_close_the_wet_wipe_lid.

The lid lies open, level with its hinge. The jaws reach past the back of the pack, pinch its free corner (8.2 s), swing it over (to 9.4 s), let go and press it down with the
closed tips (10 to 11 s). The hinge follows from the circle the pads draw, the size of the lid and the pack from the glove camera.
The soft pack is a fixed, hard body here, so the tips cannot sink into it as they did."""
import numpy as np

YAW = -4.6

scene = dict(
    title='Close the wet wipe lid', task='hifi_close_the_wet_wipe_lid', exposure=-.1,
    objects=[
        dict(name='wipes', model=('wet_wipes', dict(high=.0245, long=.055, edge=.0018)), at=[.034, .2944, 0], yaw=YAW, joints={'lid': dict(mass=.008, damping=.0004, friction=.004, mu=.5, angle=180.)}),
        dict(name='book', model=('old_book', dict(size=(.15, .21, .03), cover=(.30, .03, .05))), at=[-.27, .36, 0], yaw=28),
        dict(name='table', model=('white_desk', dict(size=(1.10, .85))), at=[-.40, .31, 0], yaw=30),
        dict(name='chair', model='office_chair', at=[.42, .98, -.745], yaw=200),
        dict(name='fan', model='stand_fan', at=[1.55, 1.55, -.745], yaw=-30),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.6, y0=-2.4, y1=2.0, floor='planks', back='windows', left='white')), at=[0, 0, -.745], yaw=25),
    ],
    views=[dict(eye=(.40, -.06, .34), target=(.04, .27, .02), fov=46), dict(eye=(-.24, .02, .30), target=(.04, .27, .02), fov=46)],
)


def success(r):
    q = r.angle('wipes/lid')
    return dict(hand_clear=np.linalg.norm(r.points('wipes/lid')-r.frame('hand')[1], axis=1).min() > .05,
                started_open=r.angle('wipes/lid', 0) > 150, shut=q < 0, still=abs(q-r.angle('wipes/lid', -50)) < .5, released=r.distance('hand', 'wipes/lid') > .05, lid_deg=q)
