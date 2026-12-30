"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2024-01-04/Thu_Jan__4_02%3A11%3A29_2024/recordings/MP4/23804457.mp4 | 0–8.433 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the orange bowl across the table until it touches the white cup. Recording: DROID WEIRD+e604eeed+2024-01-04-02h-11m-29s (a person teleoperates a Franka, CC-BY 4.0).

Keeping its jaws open (85 mm), the robot lowers its front finger into the right inner wall of the orange plastic bowl
(filled with dry seeds) around 21-23 s, pushes the bowl ~21 cm to the left across the light-wood workshop table from 23 s
to 29.5 s until its outer rim contacts/touches the white paper cup, and then lifts away through 35.5 s.

Measured (24 Dec, again): both room cameras fitted together (0.8 px at 22 things clicked in both pictures, 0.25 degrees and 2-5 mm from the two fits apart). The room's upright edges say the arm stands level to 1 degree
(slope .015, .014); the first version was built with .118, -.007, 6 degrees off, so there everything slid downhill. Table top 20 mm above the arm's foot. Orange bowl starts at (.290, -.139), r .059, 55 mm high, and ends at (.335, .098);
the paper cup starts at (.359, .145), r .0405, 97 mm high, and is pushed 4 cm on to (.370, .183). The jar, the green bowl and the blue bowl with cup 3 in it are pushed a few cm as well, so they are loose. The table's edge and the things
around it (cups 2 and 4, coffee carton, toy bricks, pumpkin, speakers, pens) stand where the pictures show them.
Physics: loose('plastic', .16) for the bowl with a thin layer of beans, one solid piece as in bowl_back_kettle_left (the same bowl): the finger digs through the real, loose beans, a solid heap would stop it; loose('paper', .010) for the cup (it was .05; a paper cup weighs about 10 g).
Guesses: weight of the bowl with its beans (160 g); the kitchen behind the table stands about 40 cm too near.
NOT IN USE: on the level table the recorded hand misses. In the video the finger pushes the bowl from outside with its tip 0 to 3 mm below the rim; here it passes over the rim, falls into the bowl and leaves it 11 mm short
of the cup. Three moments (hand against things in both pictures) say the things should stand 1 to 2 mm lower still, and a new fit gives a rim of 50 to 52 mm, not a higher one: a few mm decide, and the pictures do not give
them. The first version passed only because its table fell by 6 degrees.
Not there: loose beans, the bags and the bottle at the far right end, papers under the jar.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import loose

LEAN = base('bowl_to_cup')[0]
TOP = .0200
TABLE_YAW = -7.2


def at(x, y, z=0.):
    return [x, y, TOP + z]


scene = dict(
    title='Push the orange bowl until it touches the white cup',
    task='bowl_to_cup',
    exposure=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='table', model=('workshop_table', dict(length=2.60, width=.63, right=.515)), at=[.2215, .00, TOP], yaw=TABLE_YAW),
        dict(name='things', model='bowl_to_cup_things', at=[0, 0, TOP]),
        dict(name='blue_bowl', model='blue_bowl_with_cup', at=at(.5255, .0055, .0003), **loose('plastic', .065)),
        dict(name='orange_bowl', model=('bean_bowl', dict(r=.0585, h=.0550)),
             at=at(.2895, -.1385, .0003), **loose('plastic', .16)),
        dict(name='white_cup', model=('workshop_paper_cup', dict(r=.0405, foot=.0280, height=.0970)),
             at=at(.3585, .1450, .0003), **loose('paper', .010)),
        dict(name='seed_jar', model=('toaster_bowl', dict(r=.0406, foot=.038, height=.065, rgb=(.84, .82, .78))),
             at=at(.3830, -.1810, .0003), **loose('glaze', .18)),
        dict(name='purple_bowl', model=('toaster_bowl', dict(r=.061, foot=.044, height=.060, rgb=(.28, .58, .22), rim_rgb=(.56, .24, .44))),
             at=at(.4640, -.0950, .0003), **loose('plastic', .14)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0], quat=mat_quat(LEAN).tolist()),
    ],
    views=views('bowl_to_cup'),
)


def success(r):
    pb = r.frame('orange_bowl')[1]
    pb0 = r.frame('orange_bowl', 0)[1]
    pc = r.frame('white_cup')[1]
    gap = float(np.linalg.norm(pb[:2] - pc[:2])) - (.062 + .038)
    moved = float(np.linalg.norm(pb[:2] - pb0[:2]))
    return dict(
        touching_cup=gap < .008,
        moved=moved > .12,
        upright=r.tilt('orange_bowl') < 15. and r.tilt('white_cup') < 15.,
        still=r.speed('orange_bowl') < .02 and r.speed('white_cup') < .02,
        hand_clear=float(np.linalg.norm(r.points('orange_bowl') - r.frame('hand')[1], axis=1).min()) > .06,
        others_stand=all(r.tilt(n) < 15 for n in ('seed_jar', 'purple_bowl')),
        gap_mm=1e3 * gap,
        moved_cm=100 * moved,
    )
# things: bean_bowl, orange bowl, k
# things: workshop_paper_cup, white paper cup, k
