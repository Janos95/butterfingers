"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-11-05/Sun_Nov__5_10%3A56%3A33_2023/recordings/MP4/22008760.mp4 | 0–3.35 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the green block into the hole of the roll of tape. Recording: DROID AUTOLab+cf2a60c6+2023-11-05-10h-56m-33s (14.1 s, a person teleoperates a Franka, CC-BY 4.0).

What happens: a finger nudges the block by about 2 cm (4 to 6.5 s), the jaws take it from above (7.3 s, 26 mm), carry it over the roll (10.5 s) and let go inside its hole (12.7 s);
on the way the hand pushes the bowl aside, by about 3 cm in the video and 34 mm here, and the open jaws and the block push the roll about 1.5 cm. The recording ends with the hand still over the roll, its open jaws pressing against the hole's wall,
so in the sim they then close from 48 to 36 mm and the hand goes up by 9 cm.

Table, room, camera stand and arm are those of bowl_left_block_in, recorded eight minutes later at the same table. Measured from the rims in both room cameras: tape (middle within 4 mm,
rim .0635, height 49 mm), bowl (rim), block (corners, 26 x 29 x 33 mm; the jaws read 26 across its 29; it stands on another side than in that sim). Guessed: the weights (block 16 g, bowl 160 g, tape 250 g) and what the pictures do not show.
"""
from pathlib import Path

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TABLE = .1030
LENS = [.0315, -.0690, .1248, -.00175, -.98517, -.17138, .00779], 356.5, 0.       # AUTOLab's wrist camera, fitted on five recordings


BLOCK, BOWL, TAPE = (.4662, -.1825), (.5930, -.1600), (.5900, .0385)

scene = dict(
    title='Put the green block into the hole of the roll of tape', task='block_in_tape', exposure=.45,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.026, full=True, points=.005))),
    work=np.load(Path(__file__).with_name('block_in_tape.npz'))['work'].tolist(),          # the ways to tape and bowl
    objects=[
        dict(name='block', model=('wooden_block', dict(size=(.0260, .0288, .0330), rgb=(.0, .30, .19), rough=.45)), at=[*BLOCK, TABLE], yaw=13.7, **loose('wood', .016)),
        dict(name='tape', model=('duct_tape', dict(r=.0635, core=.0405, height=.0490)), at=[*TAPE, TABLE], **loose('paper', .25)),
        dict(name='bowl', model=('black_bowl', dict(wall=.0048)), at=[*BOWL, TABLE], **loose('plastic', .16)),
        dict(name='tripod', model='tripod', at=[.2850, 0, TABLE], yaw=-5.9),
        dict(name='bench', model=('ring_sorting_bench', dict(ground=-.70-TABLE)), at=[.212, -.590, TABLE]),
        dict(name='stand', model='ring_sorting_stand', at=[0, 0, 0]),
        dict(name='room', model=('ring_sorting_room', dict(fringe=((.42, -.98), (-1.5, -.98)), black=(((1.15, -.92), (.46, -.98)),), stool=(1.35, .35))), at=[0, 0, 0]),
    ],
    then=dict(seconds=1.8, move=(0, 0, .09), gap=.036),
    aside=((7.75, 0, 0, 0), (8.4, -.04, 0, .055), (9.3, -.04, 0, .055), (10.4, 0, 0, .025), (16, 0, 0, .025)),   # the Franka's hand carries the block over the bowl's rim, where the recorded one pushes the bowl, and lets go 25 mm higher
    views=views('block_in_tape'),
)


def success(r):
    c, t = r.points('block', of='tape'), r.points('tape')
    return dict(in_hole=np.hypot(*c[:, :2].T).max() < .043 and -.003 < c[:, 2].min() < .012, put_down=r.falls('block') < 1.2, still=max(r.speed('block'), r.speed('tape')) < .02,
                tape_lies=r.tilt('tape') < 4 and abs(t[:, 2].min()-TABLE) < .004, tape_stays=np.linalg.norm((r.track('tape')[-1]-r.track('tape')[0])[:2]) < .06,
                released=np.linalg.norm(r.points('block')-r.frame('hand')[1], axis=1).min() > .03, bowl_stays=r.tilt('bowl') < 30 and np.linalg.norm(r.track('bowl')[-1]-r.track('bowl')[0]) < .09,
                block_falls=r.falls('block'), reach_mm=1e3*np.hypot(*c[:, :2].T).max(), low_mm=1e3*c[:, 2].min(), tape_mm=1e3*np.linalg.norm((r.track('tape')[-1]-r.track('tape')[0])[:2]),
                bowl_mm=1e3*np.linalg.norm(r.track('bowl')[-1]-r.track('bowl')[0]))
