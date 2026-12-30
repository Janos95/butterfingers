"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-07-20/Thu_Jul_20_11%3A43%3A25_2023/recordings/MP4/23897859.mp4 | 0–4.07 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A screwdriver is taken from the window sill and laid on the night table. DROID ILIAD+5e938e3b+2023-07-20-11h-43m-25s, 17.8 s (CC-BY 4.0).

The jaws close on the red handle at 8.1 s (30 mm), carry it from the sill over the pushed-in board and let go at 16.4 s; it falls a little and lies between the plate and the table's front.
The night table's top, front and corner were clicked in both room cameras of three recordings of that day and fitted together (each edge to 3 mm); the cameras are the mean of the fits
of thirteen recordings (they are bolted to the arm's cart), then everything was moved by what `camera overlays --lag` says at the grip (2 to 5 mm). The plate is wider and its rim higher (139 mm
radius, 20.5 mm) than the one of the older sims of this table: fitted to its rim in both cameras.
The pads carry mesh points every 5 mm: the handle is smooth, the jaws sank 4 mm into it unnoticed (gap 26.4 mm, measured 30.4).
The screwdriver was measured from both room cameras and the jaws. Guessed: its weight, the shape under its handle. Missing: a sock that lies on the plate, keys beside the screwdriver.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

TOP, YAW, CORNER = -.061, -135.5, (.5345, .2595)           # the night table's edge, its front's direction, its front corner
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """A place seen from the night table: x out of its front, y along it, z above its edge."""
    return [CORNER[0]+c*x-s*y, CORNER[1]+s*x+c*y, TOP+z]


scene = dict(
    title='Take the red screwdriver from the window sill and lay it on top of the night table', task='screwdriver_to_nightstand', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.030, full=True, points=.005))),
    objects=[
        dict(name='table', model='corner_table', at=at(0, 0), yaw=YAW, joints={'board': slide(1.6, 'bearing')}),
        dict(name='room', model=('corner', dict(up=.021)), at=at(0, 0, -.0035), yaw=YAW),
        dict(name='screwdriver', model='short_screwdriver', at=[.5695, -.468, TOP+.0455+.0171], yaw=-14, **loose('plastic', .095)),
        dict(name='plate', model='flat_dish', at=at(-.2063, .1631, -.0067), **loose('glaze', .75)),
        dict(name='mug', model='strap_mug', at=at(-.076, .306, -.0067), yaw=YAW+90, **loose('glaze', .32)),
        dict(name='lemon', model=('lemon', dict(width=.069, length=.082)), at=[.419, -.602, TOP+.0458], yaw=80, **loose('food', .115)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('screwdriver_to_nightstand'),
)


def success(r):
    p = r.points('screwdriver', of='table')
    m = p.mean(0)
    return dict(on_table=p[:, 2].min() > -.012 and p[:, 2].max() < .045 and -.56 < m[0] < 0 and 0 < m[1] < .379, released=np.linalg.norm(r.points('screwdriver')-r.frame('hand')[1], axis=1).min() > .02,
                put_down=r.falls('screwdriver') < 1.3, still=r.speed('screwdriver') < .03, others_stay=r.tilt('mug') < 30 and r.tilt('plate') < 30, middle_x=m[0], middle_y=m[1])
