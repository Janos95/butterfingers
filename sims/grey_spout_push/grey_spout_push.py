"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-08-07/Mon_Aug__7_16%3A17%3A56_2023/recordings/MP4/20521388.mp4 | 0–1.783 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID RAIL+d027f2ae+2023-08-07-16h-17m-56s, CC BY 4.0.
Open jaws approach from above the stove and push the spout towards the toys.
Base ring and ledge in both views. Cone mouth (.606,-.117) to (.635,-.029)
at 97 mm radius, about 54 degrees. Limits estimated from post and planter.
The four plush toys are approximate and fixed. Key rings in the sink omitted.
New outside view separates the toys from the initial spout. At its goal the
cone partly covers its own post (58% visible, waiting hand 52% at worst).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

YAW = 4.4
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    return [.704+c*x-s*y, -.104+s*x+c*y, -.200+z]


scene = dict(
    task='grey_spout_push', title='Push the grey tap spout towards the wooden counter with the toy animals',
    exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.085, full=True, points=.005))),
    real={'kitchen/spout': 54.},
    objects=[
        dict(name='kitchen', model=('toy_kitchen', dict(turn=94., ground=-.642,
             planters=(-.019, -.010, -.005), fine=True, slim=True)), at=at(0, 0), yaw=YAW,
             joints={'spout': hinge(.06, .097, 'stiff', limits=np.radians([-15, 110]).tolist())}),
        dict(name='toys', model='charms', at=at(0, 0, -.0044), yaw=YAW),
        dict(name='orange', model=('ball', dict(r=.027)), at=at(-.067, .215, -.0044)),
        dict(name='stand', model='rail_stand', at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ], views=views('grey_spout_push'))


def success(r):
    q = r.angle('kitchen/spout')
    return dict(towards_toys=-15.5 <= q < 50,
                still=abs(q-r.angle('kitchen/spout', -min(35, len(r.states)))) < 1,
                turned_deg=r.angle('kitchen/spout', 0)-q)
