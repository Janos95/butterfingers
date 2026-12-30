"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0094/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=8390.960,8412.680 | 8390.960–8412.680 s | Licence: CC BY 4.0

Stack the three big plates. Recording: hifi3_stack_the_big_plates_up.

The plates are 245 mm wide: that is what makes the gaps between them agree between the hand's path and the head camera.
Each plate's centre lies its radius away from the pinch along the jaws, 5.7 s for the pink and 14.4 s for the blue one;
carrying it along with the hand shows where it is set down, and so where the lowest plate stands.
"""
import numpy as np

from engine.success import stacked

PINK, BLUE = (.93, .70, .66), (.50, .64, .90)
far, low, pink = [.140, .5310, 0], [.236, .2480, 0], [-.0288, .3300, 0]

scene = dict(
    title='Stack the big plates', task='hifi3_stack_the_big_plates_up', exposure=1.6,
    objects=[
        dict(name='low', model=('dinner_plate', dict(t=.003, rgb=BLUE)), at=low, mass=.22, friction=.45),
        dict(name='pink', model=('dinner_plate', dict(t=.003, rgb=PINK)), at=pink, mass=.22, friction=.45),
        dict(name='far', model=('dinner_plate', dict(t=.003, rgb=BLUE)), at=far, mass=.22, friction=.45),
        dict(name='table', model='laid_table', at=[.08, .37, 0], yaw=-7),
        dict(name='vase', model=('vase', dict(rgb=(.72, .86, .70), petals=(.86, .90, .97))), at=[-.27, .66, 0], mass=.45),
        dict(name='railing', model='railing', at=[.2, 1.05, -.74], yaw=-7),
        dict(name='chair', model='chair', at=[-1.0, .75, -.74], yaw=60),
        dict(name='desk', model='table', at=[-1.6, 1.9, 0], yaw=8),
        dict(name='room', model=('room', dict(floor='planks')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.62, -.42, .55), target=(.08, .36, 0), fov=62), dict(eye=(-.52, -.22, .34), target=(.08, .36, .02), fov=60)],
)


def success(r):
    names, nested, step = stacked(r, ('low', 'pink', 'far'), .03, (.002, .040))              # in any order; the first is the lowest
    return dict(nested=nested, hands_clear=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in names) > .05,
                others_stay=np.linalg.norm(r.track('vase')[-1]-r.track('vase')[0]) < .06 and abs(r.tilt('vase')-r.tilt('vase', 0)) < 30,
                on_table=abs(r.points(names[0])[:, 2].min()) < .003, flat=max(map(r.tilt, names)) < 10, still=max(map(r.speed, names)) < .02, step_mm=1e3*min(step))
