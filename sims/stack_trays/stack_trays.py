"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0110/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=757.480,770.000 | 757.480–770.000 s | Licence: CC BY 4.0

Stack three paper food trays. Recording: hifi_stack_the_disposable_food_containers_on_top_of_each_other, TABLE_Z .730.

Size, places and turns of the trays come from their outlines in the wrist video (camtrack.py, 1-2 px). The jaws close on the long wall
of the near tray at 4.8 s and turn it on the table, as in the video, and on the right one at 8.0 s; both are let go some 20 mm above their
seat. Guesses: wall 3 mm (soft pads held it at 4 mm; one of 1.9 mm slips), and the step around the floor on which stacked trays stand.
"""
import numpy as np

from engine.success import stacked

scene = dict(
    title='Stack the food trays', task='hifi_stack_the_disposable_food_containers_on_top_of_each_other', exposure=2.1,
    objects=[
        dict(name='near', model='kraft_tray', at=[.0713, .0533, 0], yaw=39, mass=.03, friction=.5),
        dict(name='far', model='kraft_tray', at=[.1327, .2800, 0], yaw=105, mass=.03, friction=.5),
        dict(name='right', model='kraft_tray', at=[.3454, .1870, 0], yaw=149, mass=.03, friction=.5),
        dict(name='table', model=('white_desk', dict(size=(.95, .95))), at=[.165, .360, 0], yaw=-6),
        dict(name='mug', model='mug', at=[-.085, .455, 0], yaw=-60),
        dict(name='cards', model='card_stand', at=[.175, .500, 0], yaw=-3),
        dict(name='vase', model='coral_vase', at=[.400, .470, 0]),
        dict(name='glass', model='ribbed_glass_wall', at=[-.02, .93, 0], yaw=-6),
        dict(name='chair', model='office_chair', at=[.98, .42, -.74], yaw=-85),
        dict(name='left_chair', model='office_chair', at=[-.78, .55, -.74], yaw=60),
        dict(name='round_table', model='flower_table', at=[-1.02, -.10, 0]),
        dict(name='railing', model='railing', at=[1.75, .25, -.74], yaw=78),
        dict(name='room', model='white_hall', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.62, -.38, .42), target=(.17, .20, 0), fov=60), dict(eye=(-.35, -.20, .38), target=(.18, .20, .0), fov=60)],
)


def success(r):
    names, nested, step = stacked(r, ('far', 'near', 'right'), .008, (.010, .020))           # in any order; the first is the lowest
    return dict(nested=nested, upright=max(map(r.tilt, names)) < 12, on_table=abs(r.points(names[0])[:, 2].min()) < .002, still=max(map(r.speed, names)) < .02,
                released=np.linalg.norm(np.concatenate([r.points(n) for n in names])-r.frame('hand')[1], axis=1).min() > .05, step_mm=1e3*min(step))
