"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0204/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17567.200,17581.840 | 17567.200–17581.840 s | Licence: CC BY 4.0

Lift the empty paper food tray off the round table. Recording: hifi3_pick_up_the_disposable_food_container_from_the_table, TABLE_Z .892.

The jaws close on the short near wall of the tray, one inside, one outside. Its place, turn and the table come from the outline of its rim
in four wrist images (1-3 px); it is the same kind of tray as in stack_trays. Guess: its wall is 3 mm thick."""
import numpy as np

from engine.success import between

scene = dict(
    title='Pick up the food tray from the table', task='hifi3_pick_up_the_disposable_food_container_from_the_table', exposure=1.2,
    objects=[
        dict(name='tray', model='kraft_tray', at=[.1055, .2810, 0], yaw=78.5, mass=.03, friction=.5),
        dict(name='table', model=('yellow_round_table', dict(r=.337)), at=[.188, .300, 0]),
        dict(name='vase', model='rose_vase', at=[.228, .438, 0], mass=.45),
        dict(name='chair', model='wire_chair', at=[-.10, 1.05, -.74], yaw=10),
        dict(name='armchair', model='chair', at=[.75, 1.15, -.74], yaw=-25),
        dict(name='room', model=('loft', dict(x0=-3.2, x1=2.4, y0=-1.9, y1=3.6, floor='grey', back='brick', left='white', right='windows')), at=[0, 0, -.74], yaw=5),
    ],
    views=[dict(eye=(.60, -.28, .42), target=(.12, .24, .05), fov=58), dict(eye=(-.40, -.20, .36), target=(.12, .26, .05), fov=58)],
)


def success(r):
    move = r.track('vase')[-1]-r.track('vase')[0]
    return dict(firm=np.ptp([r.local(r.frame('tray', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005, held=between(r, 'tray', r.states[-1]),
                lifted=r.points('tray')[:, 2].min()-r.points('tray', i=0)[:, 2].min() > .03, upright=r.tilt('tray') < 45, vase_stays=(move @ move)**.5 < .06 and r.tilt('vase') < 30)
