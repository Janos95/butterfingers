"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-14/Fri_Jul_14_17%3A01%3A38_2023/recordings/MP4/25455306.mp4 | 0–5.7 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Two toy fries are poured out of a cream bowl onto a grey plate where three lie already; then the empty bowl is let go on the free table behind the cups. A pour in passing: the hand never stops over the plate.

Rebuilt from DROID PennPAL+acda9df3+2023-07-14-17h-01m-38s (CC-BY 4.0), the lab table with toy kitchen things: 8.5 s the jaws shut on the rim, the lifted bowl pushes the two cups 3 cm aside (ours do the same), 14 to 15 s it
brushes a fry on the plate, 16 to 17 s the fries fall while the hand tips and swings back, 20.3 s the bowl drops about 6 cm onto the table and stands. In the video both fries land on the plate, in another corner of it.
Cameras: the two room cameras fitted together to the rims of bowl, plate and cups and to the marks of tape in four still frames, under 1.5 px; the wrist's lens is that of clip_on_peg. The table rises by .029 along x
and falls by .006 along y. The places are corrected by what the cameras are off at the grip (11 mm). The bowl in the hand agrees with the wrist picture to 2 mm across and 2 degrees (10 mm in depth, which one picture shows badly).
Path: recorded, with `ahead=.065`: the jaws' reading comes .065 s later than the joints'. Measured: a finger's tip in the wrist picture fits the measured width best .10 to .125 s before it was read (3 % off, 12 % without a shift),
and what stands still in the room fits the joints .04 to .05 s before. It matters here because the hand lifts while the jaws still close.
The recorded arm is stretched out from 17.1 s on (joint 4 up to -.43); ours stops at -.56. With the recorded arm the hand is then up to 17 mm off its path, and if it starts 3 mm off it can jerk and throw the empty bowl:
10 to 16 of 32. The Franka stands nearer and has no such trouble: 32 of 32 at 3 mm, 28 of 32 at 1 mm.
Two of the three fries on the plate are one piece with it (at most six loose things; nothing touches them in the video). Left out: the backpack and the shelf behind. Guessed: weights, what the walls hide.
`ready --physics`, measured again on 24 December on another card: FAIL because of the recorded hand (14 of 32 at 3 mm, see above; the Franka 31), start 21 of 32, before 26 of 32, with the bowl and its fries 5 mm and 4 degrees off; with friction x1.5 0 of 8: the fries then stay in the bowl, which is over the plate for only a second.
The cups are only nudged in passing (`passing`): about 3 cm in the video, 2.8 to 3.7 cm here in 64 tries, 5 cm allowed. Farther, tipped over or pushed away and back, the try fails.
The bowl has to be tipped in the hand (`poured_by_hand`) and may drop by 10 cm at most (6 in the video): in an attack a closed fist struck it, it flew, both fries landed on the plate and it came down upright."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0322, -.0747, .1401, .00025, .98802, .15428, .00207], 370.1, 0.         # the wrist camera of the same arm, fitted to a chessboard (clip_on_peg)
TOP = -.1221                                             # the table
BOWL, PLATE, CUP = (.8304, -.1762), (.6860, -.0560), (.7254, -.2158)
FRIES = 'fry_a', 'fry_b'

scene = dict(
    title='Pour the fries from the cream bowl onto the grey plate', task='fries_onto_plate', exposure=1.,
    passing=dict(cups=.05),
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0030, full=True, points=.005))),
    objects=[
        dict(name='bowl', model='small_cream_bowl', at=[*BOWL, TOP+.0002], **loose('plastic', .025)),
        dict(name='plate', model=('fry_plate', dict(fries=[(.020, -.063, 70), (.0187, .060, 155)])), at=[*PLATE, TOP+.0002], **loose('plastic', .110)),
        dict(name='fry_a', model='toy_fry', at=[BOWL[0]-.0103, BOWL[1]-.0074, TOP+.0131], quat=[.085, .088, .9213, .3691], **loose('plastic', .007)),
        dict(name='fry_b', model='toy_fry', at=[BOWL[0]+.0025, BOWL[1]+.0045, TOP+.0098], quat=[-.0031, -.0702, .9254, .3725], **loose('plastic', .007)),
        dict(name='fry_c', model='toy_fry', at=[PLATE[0]-.052, PLATE[1]+.0240, TOP+.0040], yaw=-60, **loose('plastic', .007)),
        dict(name='cups', model='cup_in_cup', at=[*CUP, TOP+.0002], **loose('plastic', .045)),
        dict(name='green_cup', model=('small_toy_cup', dict(r=.0360, foot=.0245, height=.0880, rgb=(.02, .42, .11))), at=[.855, -.005, TOP+.0002]),
        dict(name='pot', model='toy_pot', at=[.718, .158, TOP+.0002], yaw=-167),
        dict(name='tray', model='breakfast_black_tray', at=[.509, .032, TOP+.0002], yaw=73),
        dict(name='pan', model=('toy_pan', dict(r=.0560)), at=[.914, -.268, TOP+.0002], yaw=-53),
        dict(name='pan_lid', model='toy_lid', at=[.914, -.268, TOP+.0214], yaw=-30),
        dict(name='kettle', model='teal_kettle', at=[1.066, .004, TOP+.0002], yaw=-30),
        dict(name='burger', model=('toy_burger', dict(r=.060, height=.075)), at=[.416, -.386, TOP+.0034]),
        dict(name='basket', model='red_basket', at=[.596, .377, TOP+.0002], yaw=229),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[.916, .262, TOP+.0002], yaw=59.3),
        dict(name='things', model='fry_table_things', at=[0, 0, TOP]),
        dict(name='table', model=('breakfast_table', dict(depth=.925, y0=-.811, y1=1.15)), at=[.368, .068, TOP], yaw=-18.4),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('fries_onto_plate'),
)


def success(r):
    c, top = r.frame('plate')[1], r.frame('plate')[1][2]
    P = {n: r.points(n) for n in FRIES}
    on = {n: np.hypot(*(p.mean(0)-c)[:2]) < .105 and p[:, 2].min() < top+.030 for n, p in P.items()}
    b = r.frame('bowl')[1]
    return dict({f'{n}_on_plate': bool(v) for n, v in on.items()}, calm=max(r.speed(n) for n in (*P, 'bowl')) < .05, bowl_down=abs(b[2]-TOP) < .002 and r.tilt('bowl') < 5 and np.hypot(*(b-c)[:2]) > .13,
                poured_by_hand=r.poured_by_hand('bowl') > .8, not_thrown=r.falls('bowl') < 1.4, released=r.released('bowl'),
                plate_x=1e3*c[0], plate_y=1e3*c[1], bowl_x=1e3*b[0], bowl_y=1e3*b[1])
