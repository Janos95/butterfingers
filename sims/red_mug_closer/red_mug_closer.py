"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-07/Thu_Dec__7_19%3A26%3A02_2023/recordings/MP4/23804457.mp4 | 0–4.417 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the red mug near the front edge of the counter. Recording: DROID WEIRD+f61abce9+2023-12-07-19h-26m-02s (a person teleoperates a Franka, CC-BY 4.0).

Dark counter over a dishwasher. One jaw goes into the mug, the other stays outside (shut at 8.5 s, 8 mm); the hand lifts it 4 cm, brings it 14 cm towards the arm and sets it down (open at 11.8 s). Then the arm looks around.
Measured: the mug's rim before and after as a circle in both room cameras (0.5 and 1.5 px off), so its height too; feet of cup, tape and kettle; the counter's corner and edges, sink and cupboards from single points in both cameras (1 to 3 cm).
Guesses: masses (mug 160 g, pen cup 120 g). The glass carafe behind the kettle and the black box beside it are left out, the dishes in the rack are others. The red measuring cup lies flat, in the film its handle may hang lower.
Rule: the point of the mug nearest to the front edge is less than 8.5 cm from it (18 cm at the start, 4 in the recording) and not over it; it stands, let go; cup, tape and pens stay.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW, CORNER = .0860, -1.5, (.328, .447)              # of the counter: its top, its turn, its front left corner
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
MUG = (.5593, .0609)
at = lambda x, y, z=0.: [CORNER[0]+c*x-s*y, CORNER[1]+s*x+c*y, TOP+.0002+z]       # x from the front edge to the wall, y from its left end

scene = dict(
    title='Put the red mug less than 8 cm from the long edge of the counter that faces the robot arm',
    task='red_mug_closer', exposure=1.2, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.006, full=True, points=.005))),
    objects=[
        dict(name='mug', model=('folding_red_mug', dict(r=.0458, body=.0420, height=.0853, foot=.0390, rgb=(.60, .035, .022))), at=[*MUG, TOP+.0002], yaw=210, **loose('glaze', .16)),
        dict(name='cup', model=('measuring_cup', dict(r=.0285, h=.0330, low=.0240, long=.066, cores=0)), at=[.514, .404, TOP+.0002], yaw=-60, **loose('plastic', .032)),
        dict(name='tape', model='yellow_tape', at=[.806, .340, TOP+.0002], **loose('plastic', .03)),
        dict(name='pens', model='pen_cup', at=[.555, -.215, TOP+.0002], **loose('plastic', .12)),
        dict(name='kettle', model=('wicker_kettle', dict(r_bot=.062, r_top=.048, height=.215)), at=[.800, .125, TOP+.0002], yaw=-60),
        dict(name='tumbler', model=('purple_cup', dict(r=.0360, foot=.0290, height=.120)), at=[.870, .395, TOP+.0002]),
        dict(name='rack', model=('wicker_dish_rack', dict(lx=.200, ly=.370, h=.10)), at=[.795, -.215, TOP+.0002], yaw=-14),
        dict(name='kitchen', model='dark_kitchen', at=[*CORNER, TOP], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.90)), at=[0, 0, 0]),
    ],
    views=views('red_mug_closer'),
)


def success(r):
    p = r.points('mug')
    front = lambda q: float(((q[:, 0]-CORNER[0])*c+(q[:, 1]-CORNER[1])*s).min())  # how far its nearest point is from the front edge
    return dict(near_edge=.005 < front(p) < .085, on_counter=abs(p[:, 2].min()-TOP) < .004 and settled(r, 'mug'), put_down=r.falls('mug') < 1., still=r.speed('mug') < .03,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                others_stay=all(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) < .06 and r.tilt(n) < 30 for n in ('cup', 'tape', 'pens')),
                front_mm=1e3*front(p))
