"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0375/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17396.800,17405.840 | 17396.800–17405.840 s | Licence: CC BY 4.0

Pick up the table card. Recording: hifi3_pick_up_and_put_down_the_table_card.

The jaws close on the leaning wooden plate from 1.8 s on, 37 degrees askew, turn it flat between them and carry it off; the recording ends with the card in the
air, so it is never put down. The jaws never close empty, so the usual .006 rad counts as closed; that makes the gap 1.8 mm wider. Three of the plate's
corners in five pictures give its place, turn and lean to 3 px; its size, 116 x 135 mm, and the table's height hang together, 1 cm on the one for 1 cm on the other.
"""
import numpy as np

scene = dict(
    title='Pick up the table card', task='hifi3_pick_up_and_put_down_the_table_card', exposure=1.3,
    objects=[
        dict(name='card', model='table_card', at=[.053, .3475, 0], mass=.055, friction=.5),
        dict(name='table', model=('round_table', dict(r=.60)), at=[-.02, .45, 0]),
        dict(name='rack', model='steel_rack', at=[-1.870, 2.118, 0], yaw=12),
        dict(name='chair', model='chair', at=[-1.05, 1.45, -.74], yaw=-150),
        dict(name='far_chair', model='side_chair', at=[.62, 1.95, -.74], yaw=-90),
        dict(name='room', model=('work_hall', dict(floor='dark_boards', back='brick', y1=2.4)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.78, -.42, .52), target=(.08, .20, .19), fov=56), dict(eye=(-.62, -.34, .48), target=(.08, .20, .19), fov=56)],
)


def success(r):
    p = r.points('card')
    return dict(near_the_pads=np.linalg.norm(r.points('card')-r.frame('hand')[1], axis=1).min() < .05,
                firm=np.ptp([r.local(r.frame('card', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                lifted=p[:, 2].min() > .03, held=r.distance('hand', 'card') < .15, still_in_hand=r.speed('card') < .10)
