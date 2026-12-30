"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0300/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5207.600,5217.240 | 5207.600–5217.240 s | Licence: CC BY 4.0

Lift the white electric kettle off its base. Recording: hifi4_pick_up_the_electric_kettle_from_the_base__0300_347, right hand.

The hand comes in level from the person's side, one jaw goes through the ear of the handle (3.5 s), the jaws close on the bar at 5.4 s, the kettle rises off the plug at 5.8 s and is drawn back to the person, 19 cm
higher, and held there. Kettle fitted to its outline in six wrist frames (axis 3 mm, top 2 mm), the bar's place is that of the closed jaws. The lower end of the handle and the foot are hidden: a guess, as are
the weight (500 g, no water in it), the table's shape and the room behind. The kettle's lid is one piece with it.
The Franka's path is ours, not the recorded one: along that the bar slips out of its smaller pads.
"""
import numpy as np

from engine.materials import loose

AT = (.1105, .2660)

scene = dict(
    title='Lift the white electric kettle off its base and hold it upright, at least 5 cm above the base', task='hifi4_pick_up_the_electric_kettle_from_the_base__0300_347', exposure=.7,
    objects=[
        dict(name='kettle', model='makeup_kettle', at=[*AT, .0182], yaw=217, **loose('plastic', .50)),
        dict(name='base', model='flat_kettle_base', at=[*AT, 0], yaw=25),
        dict(name='box', model='open_box', at=[.2350, .4150, .0001], yaw=-8, **loose('paper', .080)),
        dict(name='flowers', model='blossoms', at=[.3700, .2700, .0001], **loose('glaze', .350)),
        dict(name='table', model='wooden_wood_table', at=[.080, .395, 0]),
        dict(name='bench', model=('white_desk', dict(size=(1.2, .55))), at=[-1.15, .95, 0], yaw=70),
        dict(name='room', model=('storage_hall', dict(x0=-2.6, x1=2.6, y0=-2.6, y1=2.4, floor='concrete', right='windows')), at=[.1, .3, 0]),
    ],
    views=[dict(eye=(.55, -.35, .45), target=(.10, .25, .10), fov=52), dict(eye=(-.55, -.20, .42), target=(.10, .25, .10), fov=52)],
)


def success(r):
    p = r.points('kettle')
    return dict(lifted=p[:, 2].min()-r.points('kettle', i=0)[:, 2].min() > .05, upright=r.tilt('kettle') < 30, firm=np.ptp([r.local(r.frame('kettle', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                held=r.distance('hand', 'kettle') < .25, others_stay=np.linalg.norm(r.track('box')[-1]-r.track('box')[0]) < .06 and np.linalg.norm(r.track('flowers')[-1]-r.track('flowers')[0]) < .06)
