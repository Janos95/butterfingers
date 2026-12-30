"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0329/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=6869.280,6877.920 | 6869.280–6877.920 s | Licence: CC BY 4.0

Put the cup into the microwave. Recording: hifi3_put_the_cup_into_the_microwave.

This one keeps its first recording, converted with the old hand frame and the old jaw gaps. The corrected conversion gives
a mug 95 mm wide, held around its body, and jaws that open to 110 mm: more than the 95 mm of the YAM gripper. So the mug
here is narrower than the real one, and the hand path is up to 16 mm off along the hand's y.
"""
import numpy as np

from engine.success import settled

scene = dict(
    title='Put the cup into the microwave', task='hifi3_put_the_cup_into_the_microwave', exposure=1.75,
    objects=[
        dict(name='mug', model='mug', at=[.24367842, .1747747, 0], yaw=-32, mass=.30, friction=.6),
        dict(name='microwave', model='microwave', at=[-.02995535, .08514838, 0], yaw=36.48355),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='chair_a', model='chair', at=[1.02, .52, -.74], yaw=-62),
        dict(name='chair_b', model='chair', at=[.42, 1.25, -.74], yaw=12),
        dict(name='chair_c', model='chair', at=[-1.05, .95, -.74], yaw=58),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.72, -.30, .55), target=(.10, .10, .10), fov=73), dict(eye=(.16, -.62, .42), target=(-.02, .16, .13), fov=63)],
)


def success(r):
    p = r.points('mug', 'microwave')                     # cavity: 310 x 275 mm, turntable 54.6 mm above the desk
    return dict(inside=(abs(p[:, 0]) < .159).all() and (p[:, 1] > 0).all() and (p[:, 1] < .279).all(),
                on_turntable=abs(p[:, 2].min()-.0546) < .006, upright=settled(r, 'mug'), put_down=r.falls('mug') < 1., still=r.speed('mug') < .02,
                released=np.linalg.norm(r.points('mug')-r.frame('hand')[1], axis=1).min() > .05)
