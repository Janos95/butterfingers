"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-11-11/Sat_Nov_11_16%3A41%3A43_2023/recordings/MP4/22008760.mp4 | 5.38–10.25 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

AUTOLab+9aed6d7a+2023-11-11-16h-41m-43s, "Put the three small black pieces into the open drawer, then shut the drawer", from 21.5 s on: a long workbench with a wooden top on dark steel
drawers. Two pieces lie in the open drawer already. The hand takes the third, a small bracket with two ears (25.4 s of the recording), lets it go over the drawer (30.5 s), comes round to the front
of the drawer and pushes it shut in two goes (34.5 s, 41 s).
The first two pieces are left out because our jaws cannot hold the second as in the recording: it is 70 mm long and taken across that, but the hand reads 47 mm, so the Robotiq's finger tips
bend in under it. Ours stay parallel. Tried in full with both pieces 76 mm long: they slip out of the jaws askew, lie on each other in the drawer and stop it 14 cm before it is shut.
Measured in both room cameras (droid over: the outline sits on the arm at three times): fronts, handles, how far the drawer stands open, its walls, the height of what lies in it, the bracket's
place. The bracket's shape comes from its picture in the wrist camera before the grip.
Guessed: depth of the drawer behind its front, the weights, the runners' friction (table of materials), the backs of the things on the bench.
The prints and papers in the drawer, the first two pieces too, are one piece with it: simple blocks in the right places and heights."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

TOP, YAW, FROM, OPEN = .178, 3.5, (.5777, -.2615), .263    # the bench's upper side, the direction of its fronts, its front edge over the drawer's right seam; how far the drawer stands open
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """A place on the bench: x into it, y to the left, z above its top (m)."""
    return [round(float(v), 4) for v in (FROM[0]+C*x-S*y, FROM[1]+S*x+C*y, TOP+z)]


scene = dict(
    title='Put the small black piece from the workbench into the open drawer without dropping it, then push the drawer shut', task='bracket_in_drawer', exposure=.35,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.031, full=True, points=.005))),
    objects=[
        dict(name='bench', model='plates_bench', at=at(0, 0), yaw=YAW, joints={'drawer': slide(5., 'runner', q0=OPEN)}),
        dict(name='things', model='bench_things', at=at(0, 0), yaw=YAW),
        dict(name='bracket', model='bracket', at=at(.186, .235, .0003), yaw=YAW, **loose('plastic', .012)),
        dict(name='room', model='workbench_room', at=[.16, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('bracket_in_drawer'), real={'bench/drawer': OPEN},
)


def success(r):
    q, b = r.angle('bench/drawer'), r.points('bracket', of='bench/drawer')
    return dict(
        in_drawer=bool(.02 < b[:, 0].min() and b[:, 0].max() < .51 and .030 < b[:, 1].min() and b[:, 1].max() < .548 and b[:, 2].max() < -.165),
        put_down=r.falls('bracket') < 1.3, released=np.linalg.norm(r.points('bracket')-r.frame('hand')[1], axis=1).min() > .04,
        shut=q < .02, still=r.speed('bracket', last=.3) < .05 and r.speed('bench/drawer', last=.3) < .03, open_cm=100*q)
