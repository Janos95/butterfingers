"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-02/Tue_Jan__2_15%3A44%3A49_2024/recordings/MP4/20252535.mp4 | 0–2.47 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the measuring jug, which lies on its side on the black table, upright. Recording: DROID TRI+52ca9b6a+2024-01-02-15h-44m-49s (10.4 s, a person teleoperates a Franka, CC-BY 4.0).

What happens: one finger goes 5 cm into the lying jug, the jaws close on its wall near the spout (6.1 s, 3 mm), the hand lifts it, turns it up by 52 degrees, sets it down on its foot
(the last degrees the table does) and lets go at 9.7 s. The recording ends as the hand comes away, so the sim lifts the hand by 10 cm more.

Measured in both room cameras: the table (its corner within 4 mm, .50 m wide), rim, foot and handle tip of the lying jug, tin, glass, cork mat, box, remote control, cloth. The jug is the library's litre jug
(rim 128 mm, foot 103 mm, 119 mm high; the standing jug in the last frames reads 130, 102 and 114). It rests on its wall and on the tip of its handle.
Guessed: the weights (jug 110 g, tin 250 g, glass 120 g), the room behind the table. Clear plastic and glass are drawn milky.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TABLE = -.008
FOOT, TOP = (.4460, -.1915), (.5385, -.1150)              # middles of the lying jug's foot and rim, from above


def lying(foot, top, down, a=.0515, b=.0652, h=.119):
    """Place and turn of a jug that lies on its wall: its middle line from foot to rim, its handle (+y) `down` degrees below level."""
    u = np.r_[np.subtract(top, foot), 0]/np.linalg.norm(np.subtract(top, foot))
    t = np.arcsin((b-a)/h)
    z = np.cos(t)*u+np.sin(t)*np.array([0, 0, 1.])
    side, up = np.array([-u[1], u[0], 0]), np.cross(z, [-u[1], u[0], 0])
    y = np.cos(np.radians(down))*side-np.sin(np.radians(down))*up
    x = np.cross(y, z)
    w = np.sqrt(max(0, 1+x[0]+y[1]+z[2]))/2
    if w > .1:
        q = [(y[2]-z[1])/(4*w), (z[0]-x[2])/(4*w), (x[1]-y[0])/(4*w), w]
    else:
        raise ValueError('turn it the other way')
    mid = np.r_[np.add(foot, top)/2, TABLE+(a+b)/2/np.cos(t)]-z*h/2
    return dict(at=[float(k) for k in mid], quat=[float(k) for k in q])


JUG = lying(FOOT, TOP, 19.)
JUG['at'][2] += .0012

scene = dict(
    title='Stand the lying measuring jug upright on the black table', task='jug_stand_up', exposure=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.003, full=True, points=.005))),
    objects=[
        dict(name='jug', model='jug', **JUG, **loose('plastic', .11)),
        dict(name='tin', model='round_can', at=[.3680, -.1300, TABLE+.0002], yaw=-115, **loose('paper', .25)),
        dict(name='glass', model='round_tumbler', at=[.4700, .0350, TABLE+.0002], **loose('glass', .12)),
        dict(name='cork', model='cork_mat', at=[.4550, -.3020, TABLE+.0002]),
        dict(name='lid', model='dark_flat_lid', at=[.7110, -.1650, TABLE+.0002]),
        dict(name='box', model='chess_food_box', at=[.6740, -.3450, TABLE+.0002], yaw=75),
        dict(name='remote', model='black_remote', at=[.5900, -.3950, TABLE+.0002], yaw=8),
        dict(name='placemat', model='placemat', at=[.5400, .2320, TABLE+.0002], yaw=77),
        dict(name='black_mug', model='microwave_black_mug', at=[.6600, .1900, TABLE+.0030], yaw=200),
        dict(name='towel', model=('check_towel', dict(outline=((-.085, -.055), (.080, -.060), (.090, .040), (.0, .065), (-.090, .050)), mid=(0, 0), h=.050, edge=9.)), at=[.4550, .2450, TABLE+.0030], yaw=-14),
        dict(name='table', model='narrow_black_table', at=[.5350, .0460, TABLE]),
        dict(name='stand', model=('robot_stand', dict(ground=-.76)), at=[0, 0, 0]),
        dict(name='room', model='microwave_table_room', at=[0, 0, 0]),
    ],
    then=dict(seconds=1.5, move=(0, 0, .10)),
    views=views('jug_stand_up'),
)


def success(r):
    p = r.points('jug')                                  # its foot may stand on the edge of the cork mat, which is 8 mm thick: 5 degrees
    return dict(upright=r.tilt('jug') < 10, on_table=-.004 < p[:, 2].min()-TABLE < .010, put_down=r.falls('jug') < 1.3, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                still=r.speed('jug') < .03, tin_stands=r.tilt('tin') < 30, glass_stands=r.tilt('glass') < 30,
                tilt=r.tilt('jug'), falls=r.falls('jug'), tin_mm=1e3*np.linalg.norm(r.track('tin')[-1]-r.track('tin')[0]), glass_mm=1e3*np.linalg.norm(r.track('glass')[-1]-r.track('glass')[0]))
