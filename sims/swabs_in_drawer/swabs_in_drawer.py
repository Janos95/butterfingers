"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0203/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=1253.600,1263.160 | 1253.600–1263.160 s | Licence: CC BY 4.0

Put the things on the coffee table into its drawer. Recording: hifi3_put_the_miscellaneous_items_on_the_coffee_table_into_the_drawer_under_the_coffee_table.

A tub of cotton swabs is taken from the table by its upper end at 4.3 s, held over the open drawer below and let go at 5.7 s; it drops a centimetre.
Table and drawer were fitted to clicked points of the wrist video (5 px off), the tub's height to the size of its top in seven frames.
"""
import numpy as np

from engine.success import settled

YAW, FACE, H, OUT = -9.7, (.1776, .2488), .420, .192       # the closed front of the table's right drawer, at its middle; the table's height; how far the drawer is out
FLOOR = .300-H                                             # the drawer's floor


def at(x, y, z=0.):
    """A place given in the table's own frame, its height above the floor."""
    a = np.radians(YAW)
    return [float(FACE[0]+x*np.cos(a)-y*np.sin(a)), float(FACE[1]+x*np.sin(a)+y*np.cos(a)), z-H]


scene = dict(
    title='Put the cotton swabs into the drawer of the coffee table', task='hifi3_put_the_miscellaneous_items_on_the_coffee_table_into_the_drawer_under_the_coffee_table', exposure=1.1,
    objects=[
        dict(name='swabs', model='swab_jar', at=[.1310, .3895, .0002], yaw=40, mass=.060, friction=.5),
        dict(name='table', model='oval_coffee_table', at=at(0, 0), yaw=YAW, joints={'drawer': dict(mass=1.6, damping=8, friction=4, mu=.5, q0=OUT), 'left_drawer': dict(mass=1.6, damping=8, friction=4, mu=.5)}),
        dict(name='brush', model='teal_comb', at=[.105, .285, FLOOR+.0003], yaw=25, mass=.05, friction=.5),
        dict(name='cola', model='half_litre_cola', at=[.262, .613, .0003], mass=.52),
        dict(name='tulips', model='tulips', at=[.150, .690, .0003], yaw=28),
        dict(name='chair', model='wicker_chair', at=[-.92, .72, -H+.0030], yaw=35),
        dict(name='room', model=('blind_room', dict(x0=-3.2, x1=1.5, y0=-2.8, y1=.0, window=(-.75, 1.3))), at=at(0, 1.15), yaw=YAW-5),
    ],
    views=[dict(eye=(-.42, -.45, .62), target=(.06, .27, -.06), fov=54), dict(eye=(.10, -.32, .42), target=(.09, .24, -.08), fov=50)],
)


def success(r):
    # The drawer's body frame is that of the table: the whole tub stands on the drawer's floor.
    p, q = r.points('swabs', 'table/drawer'), r.angle('table/drawer')
    return dict(others_stay=all(np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) < .06 and abs(r.tilt(n)-r.tilt(n, 0)) < 30 for n in ('cola', 'brush')),
                in_drawer=p[:, 0].min() > -.226 and p[:, 0].max() < .188 and p[:, 1].min() > .020 and p[:, 1].max() < .428 and abs(p[:, 2].min()-.300) < .004,
                upright=settled(r, 'swabs'), drawer_open=q > OUT-.02, put_down=r.falls('swabs') < 1., still=r.speed('swabs') < .02,
                cola_stands=r.frame('cola')[0][2, 2] > .87, released=np.linalg.norm(r.points('swabs')-r.frame('hand')[1], axis=1).min() > .06)
