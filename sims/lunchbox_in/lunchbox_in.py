"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0072/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18654.840,18665.280 | 18654.840–18665.280 s | Licence: CC BY 4.0

Put the disposable lunch box into the refrigerator. Recording: hifi3_put_the_disposable_lunch_boxes_in_the_refrigerator. The floor is at z = -0.74.

The hand holds the empty box at one end from the start, one finger on its rim, one under its floor (the jaws are 50 mm open, which gives its
height), slides it onto a glass shelf and opens by 20 mm from 6 s on, the lower finger just in front of the shelf. Refrigerator and shelf
were fitted to clicks in the wrist video along the recorded hand path, to about 10 mm; the box was measured against the hand in the head camera.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.success import settled
from tools.run import SIMS

YAW, FLOOR, SHELF = -12.6, -.74, .666                    # SHELF: upper side of the shelf above the floor
WIDE, LONG, TALL, GRIP = .125, .165, .050, .0195         # GRIP: how far the pads' middle is in from the rim
start = np.load(SIMS/'lunchbox_in/lunchbox_in.npz')['initial_hand']
R0, turn = quat_mat(start[3:7]), np.radians(10)          # the box points 10 degrees further right than the fingers
c, s = np.cos(turn), np.sin(turn)
box = np.array([[0, 0, -1.], [c, s, 0], [s, -c, 0]])     # its axes in the hand: across, along, up
middle = start[:3]+R0 @ (box[:, 1]*(LONG/2-GRIP)-box[:, 2]*TALL/2)


def at(x, y, z=FLOOR):                                   # a place given in the refrigerator's frame
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [.1045+c*x-s*y, .2605+s*x+c*y, z]


scene = dict(
    title='Put the lunch box into the refrigerator, on the shelf right below the one with the bottles', task='hifi3_put_the_disposable_lunch_boxes_in_the_refrigerator', exposure=.8, holding=TALL+.0014,
    objects=[
        dict(name='box', model=('food_tray', dict(size=(WIDE, LONG, TALL), rgb=(.80, .69, .47))), at=middle.tolist(), quat=mat_quat(R0 @ box).tolist(), mass=.028, friction=.6),
        dict(name='fridge', model=('display_fridge', dict(angle=125., shelves=(.985, .808, SHELF, .35))), at=at(0, 0), yaw=YAW),
        dict(name='cola', model=('small_cola', dict(height=.150, r=.027)), at=at(.090, .200, FLOOR+.8083)),
        dict(name='juice', model=('small_cola', dict(height=.150, r=.027)), at=at(-.060, .150, FLOOR+.8083)),
        dict(name='bench', model=('bow_table', dict(width=1.1, depth=.40, bow=(.004, .004), finish='oak', ground=-.42)), at=at(-1.05, -.45, FLOOR+.42), yaw=YAW+80),
        dict(name='room', model=('storage_hall', dict(x0=-1.5, x1=2.4, y0=-2.7, y1=.42, h=2.25, floor='concrete')), at=at(0, 0, 0), yaw=YAW),
    ],
    views=[dict(eye=(-.42, -.50, .52), target=(.05, .32, -.04), fov=56), dict(eye=(-.14, -.20, .28), target=(.05, .34, -.06), fov=54)],
)


def success(r):
    p = r.points('box', 'fridge')
    return dict(inside=np.abs(p[:, 0]).max() < .187 and p[:, 1].min() > -.03 and p[:, 1].max() < .325, on_shelf=abs(p[:, 2].min()-SHELF) < .004, upright=settled(r, 'box'),
                still=r.speed('box') < .02, released=r.distance('hand', 'box') > .12)
