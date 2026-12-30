"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0171/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=11800.520,11813.600 | 11800.520–11813.600 s | Licence: CC BY 4.0

Take the glasses out of their case. Recording: hifi_take_the_glasses_out_of_the_case.

The glasses lie folded, lenses down, in the left half of the open case. The jaws go down round the two wire arms, close on them at 6.5 s
and hold them at a gap of 1.1 mm. The middle of the glasses, the case's far ends and the pack of wipes come from points in the wrist
video; five looks at the paper cup give the desk's height to about 2 mm. How high the arms lie over the case's floor is a guess.
"""
import numpy as np

from engine.success import in_jaws

YAW = 41.                                                  # the case's long side runs along the fingers
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def spot(x, y, z=0.):
    """x across the case from the pinched wire, y along it."""
    return [.0655+c*x-s*y, .2915+s*x+c*y, z]


scene = dict(
    title='Take the glasses out of the case and hold them up', task='hifi_take_the_glasses_out_of_the_case', exposure=.6,
    objects=[
        dict(name='glasses', model='wire_glasses', at=spot(0, -.004, .0032), yaw=YAW, mass=.022, friction=.5),
        dict(name='case', model='open_case', at=spot(-.010, -.008), yaw=YAW, mass=.10, friction=.6),
        dict(name='wipes', model='wipes_pack', at=[-.014, .442, 0], yaw=21),
        dict(name='desk', model='screen_desk', at=[.204, .244, 0], yaw=22),
        dict(name='cup', model=('paper_cup', dict(r=.041, foot=.031, height=.150)), at=[-.312, .330, 0], yaw=40),
        dict(name='bottle', model=('water_bottle', dict(r=.045, height=.27, rgb=(.44, .60, .68), label=(.30, .45, .52))), at=[.245, .560, 0]),
        dict(name='screen', model=('block', dict(size=(.62, .03, .50), rgb=(.05, .06, .065))), at=[-.12, .86, .0002], yaw=22),
        dict(name='keyboard', model='keyboard', at=[.464, .376, 0], yaw=-55),
        dict(name='chair', model='chair', at=[-.75, 1.75, -.74], yaw=200),
        dict(name='room', model=('work_hall', dict(floor='concrete', back='white')), at=[0, 0, 0], yaw=22),
    ],
    views=[dict(eye=(.46, -.12, .34), target=(.05, .28, .05), fov=52), dict(eye=(-.32, -.02, .30), target=(.06, .28, .06), fov=52)],
)


def success(r):
    p = r.points('glasses')
    return dict(firm=np.ptp([r.local(r.frame('glasses', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                lifted=p[:, 2].min() > r.points('case')[:, 2].max(), held=r.distance('hand', 'glasses') < .08 or in_jaws(r, 'glasses'), still_in_hand=r.speed('glasses') < .10, case_stays=r.tilt('case') < 30 and np.linalg.norm(r.track('case')[-1]-r.track('case')[0]) < .06)
