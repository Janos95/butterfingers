"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0388/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=16729.240,16738.960 | 16729.240–16738.960 s | Licence: CC BY 4.0

Put the yellow mug on the orange box. Recording: hifi4_arrange_the_new_cups__0388_1319, right hand.

The jaws close on the mug's ear (1.1 s), lift it (2.0 s), carry it to the left over the box, set it on the box's right half (4.8 s), let go (5.5 s) and leave.
Measured in the wrist video (3-8 mm): the mug's rim (radius 52 mm, 20 rim points in four frames), the box (195 x 142 x 77 mm), the places of the bottle and of the second mug; the ear's width from
the jaws (13.3 to 14 mm). The hand sets the mug down 75 mm higher than it took it, which is the box's height. The table's outline is from the head video (3 cm).
Guesses: back of the table and room, the shape of the mug's foot, the weights. The clear glasses of the video are built in plain pale colours.
The Franka's path is our own: it holds the mug by its wall, one finger inside, not by the ear. `tools.retarget` would overwrite it (its path passed 17 of 32).
The mug was moved by 4 mm (.1685, .0614 before; `pose fit`), within the error of the clicks: before that the ear lay at the very tips of the pads.
Steady at 3 mm: 32 of 32 with both hands. Text actions: 10 of 10 usual, 10 of 10 wide. `ready --physics`: DOUBTFUL, start 24/32 with the mug off by 5 mm and
4 degrees; hold: the Franka's jaws 5 mm apart, the recorded hand's 15 (rim, ear).
"""
import numpy as np

from engine.materials import loose
from engine.success import settled

YAW = 8.                                                 # the box
BOX, H = (-.031, .047), .077
GREEN = (.71, .72, .70)

scene = dict(
    title='Put the yellow mug on the orange box', task='hifi4_arrange_the_new_cups__0388_1319', exposure=.6,
    objects=[
        dict(name='mug', model='wide_mug', at=[.1715, .0580, .0002], yaw=-25.8, **loose('glaze', .24)),
        dict(name='box', model='orange_box', at=[*BOX, .0002], yaw=YAW, **loose('leather', .90)),
        dict(name='grey_mug', model=('wide_mug', dict(r=.0425, foot=.0330, height=.082, inside=(.78, .79, .77))), at=[.165, .285, .0002], yaw=-15., **loose('glaze', .22)),
        dict(name='bottle', model='blue_label_bottle', at=[.030, .262, .0002], yaw=60, **loose('plastic', .42)),
        dict(name='pink_cup', model=('toy_tumbler', dict(r=.040, foot=.031, height=.088, rgb=(.90, .62, .58))), at=[-.245, .035, .0002], **loose('plastic', .06)),
        dict(name='table', model=('bowed_table', dict(half=(.345, .265), bow=.018, power=12.)), at=[-.015, .095, 0], yaw=2),
        dict(name='chair', model='office_chair', at=[-.80, .15, -.74], yaw=100),
        dict(name='side', model=('white_bench', dict(size=(1.1, .5))), at=[-.6, 1.7, 0]),
        dict(name='room', model=('storage_hall', dict(x0=-2.3, x1=.95, y0=-2.2, y1=2.2, floor='walnut')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.62, -.42, .50), target=(.02, .08, .04), fov=48), dict(eye=(-.50, -.45, .50), target=(.04, .08, .04), fov=48)],
)


def success(r):
    p, b = r.points('mug'), r.points('mug', 'box')
    foot = b[b[:, 2] < b[:, 2].min()+.004]
    mid = (foot[:, :2].max(0)+foot[:, :2].min(0))/2
    return dict(on_box=-.003 < b[:, 2].min()-H < .004 and abs(mid[0]) < .0975 and abs(mid[1]) < .071, upright=settled(r, 'mug'), still=r.speed('mug') < .02,
                put_down=r.falls('mug') < 1.3, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                box_stays=np.linalg.norm((r.track('box')[-1]-r.track('box')[0])[:2]) < .06, box_flat=r.tilt('box') < 2)
