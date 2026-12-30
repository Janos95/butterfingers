"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-22/Mon_Jan_22_15%3A26%3A13_2024/recordings/MP4/28451778.mp4 | 0–5.583 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the blue building block on the back of the toy crocodile. Recording: DROID TRI+52ca9b6a+2024-01-22-15h-26m-13s (a person teleoperates a Franka, CC-BY 4.0).

A wooden island in a white kitchen. The hand takes the block between a toy truck and a green block (10.4 s), carries it 35 cm, brings it over the flat studded plate in the crocodile's back and lets go at 20.2 s.
Measured in both cameras: island, block (2 x 2 studs, 31.8 mm) to 2 mm, crocodile to 5 mm; the plate's height, 49 mm, from the hand: it lets go 49 mm higher than it took the block.
Guessed: weights (block 12 g, crocodile 100 g); the block lies on the small studs, it does not snap onto them. Truck, green block, plates and fork are fast.
`ready --physics`: DOUBTFUL, 24 of 32 with the block off by 5 mm and 4 deg (the block stands between two things and must land on a plate only a little bigger than itself); friction x0.7 and x1.5 pass 8 of 8."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import loose

NAME = 'duplo_on_crocodile'

scene = dict(title='Put the blue brick on the green toy crocodile’s back with the studs up', task=NAME, exposure=2.3, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0318, full=True))), views=views(NAME), objects=[
    dict(name='block', model='croc_block', at=[.4275, -.3812, .0147], yaw=1., **loose('plastic', .012)),
    dict(name='crocodile', model='croc_toy', at=[.5275, .0010, .0147], yaw=-96.5, **loose('plastic', .10)),
    dict(name='island', model='croc_island', at=[0, 0, 0]),
    dict(name='room', model='croc_room', at=[0, 0, 0]),
    dict(name='stand', model=('robot_stand', dict(x0=-.42, ground=-.905)), at=[0, 0, 0], quat=mat_quat(base(NAME)[0]).tolist()),
])


def success(r):
    p = r.points('block', of='crocodile')
    x, y = p[:, :2].min(0)/2+p[:, :2].max(0)/2
    return dict(on_plate=.0560 < x < .0940 and abs(y) < .016, lies=.0470 < p[:, 2].min() < .0600 and r.tilt('block') < 20, upright=r.tilt('crocodile') < 6, put_down=r.falls('block') < 1., still=r.speed('block') < .02,
                hand_clear=np.linalg.norm(r.points('block')-r.frame('hand')[1], axis=1).min() > .03)
