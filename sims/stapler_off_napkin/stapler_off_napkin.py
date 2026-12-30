"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-01/Wed_Nov__1_11%3A02%3A55_2023/recordings/MP4/28451778.mp4 | 0–3.03 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the grey stapler off the white napkin and put it on the bare table. Recording: DROID TRI+52ca9b6a+2023-11-01-11h-02m-55s (13 s, a person teleoperates a Franka, CC-BY 4.0).

What happens: a stapler stands on a flat napkin on a crowded wooden table. The jaws close on the sides of its arm at 7.9 s (32 mm), carry it 23 cm towards the robot and let go at 11.2 s; it stands on bare wood.

Measured: the table's height and corner, the stapler (base corners, height, widths) and most things on the table from points seen in both room cameras and in the wrist camera (within about 1 cm for the things that
are not touched), the held width from the closed gripper.
Guessed: weight of the stapler (.24 kg), its underside, the table's far corner, the room behind the table, the inside of the two paper bags. The clear bottle is drawn pale. Left out: a thin white string on the table.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.0615                                                 # the table
NAPKIN = np.array([(.385, -.460), (.455, -.595), (.565, -.525), (.556, -.462), (.500, -.428), (.440, -.424)])      # its outline, as in round_table_things

scene = dict(
    title='Take the grey stapler off the white napkin and put it on the bare table', task='stapler_off_napkin',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0320, full=True, points=.005))),
    objects=[
        dict(name='stapler', model='grey_stapler', at=[.4213, -.5140, TOP+.0014], yaw=19.5, **loose('plastic', .24)),
        dict(name='piano', model='thumb_piano', at=[.305, -.465, TOP+.0002], yaw=40, **loose('wood', .06)),
        dict(name='remote', model='dark_remote', at=[.642, -.172, TOP+.0002], yaw=14.4, **loose('plastic', .10)),
        dict(name='bottle', model='clear_water_bottle', at=[.619, -.243, TOP+.0002], yaw=20, **loose('plastic', .30)),
        dict(name='things', model='round_table_things', at=[0, 0, TOP]),
        dict(name='table', model='pale_long_table', at=[.617, .092, TOP], yaw=-142.3),
        dict(name='room', model='window_table_room', at=[.617, .092, TOP], yaw=-142.3),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.732)), at=[0, 0, 0]),
    ],
    views=views('stapler_off_napkin'),
)


def over(points, outline):
    """Is any of the points inside the convex outline?"""
    a, b = outline, np.roll(outline, -1, 0)
    side = (b-a)[:, None, 0]*(points[None, :, 1]-a[:, None, 1])-(b-a)[:, None, 1]*(points[None, :, 0]-a[:, None, 0])
    return bool((side > 0).all(0).any())


def success(r):
    R, t = r.frame('stapler')
    x, y = np.meshgrid(np.linspace(0, .140, 15), np.linspace(-.0175, .0175, 5))
    foot = np.stack([x.ravel(), y.ravel(), 0*x.ravel()], 1)@R.T+t                       # points all over its base
    low, high, way = 1e3*(foot[:, 2].min()-TOP), 1e3*(foot[:, 2].max()-TOP), np.linalg.norm(foot[:, :2].mean(0)-[.4873, -.4906])
    hand = np.linalg.norm(r.points('stapler')-r.frame('hand')[1], axis=1).min()
    return dict(off_the_napkin=not over(foot[:, :2], NAPKIN), on_the_table=-2 < low and high < 3.5 and settled(r, 'stapler'), moved=way > .06, put_down=r.falls('stapler') < 1.3,
                still=r.speed('stapler') < .03, released=hand > .03, low_mm=low, high_mm=high, way_mm=1e3*way, falls=r.falls('stapler'), hand_mm=1e3*hand)
