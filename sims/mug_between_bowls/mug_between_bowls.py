"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-17/Wed_Jan_17_16%3A02%3A53_2024/recordings/MP4/20252535.mp4 | 0–2.85 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the cream mug into the gap between the yellow bowl, the blue bowl and the paper cup. Recording: DROID TRI+52ca9b6a+2024-01-17-16h-02m-53s (12.1 s; a person teleoperates a Franka, CC-BY 4.0).

0.0  round walnut table full of things: a yellow bowl with beads and a ladle, a blue bowl, a box, cups, napkins; the mug stands in front
3.2  the jaws close over the mug's rim, one finger inside; they draw it 1 cm to the left while closing
4.2  lifts it, carries it in an arc around the yellow bowl to its far side
8.5  lets it down against the yellow bowl, which it pushes 7 cm aside, stands it between the bowls and the paper cup
10.3 opens, goes up and back
Measured: rims of mug and bowls as circles and the box by its corners in both room cameras (0 to 6 px), before and after; places of dishes, cups, flask, cubes and napkins by clicks. The mug ends 1 to 2 cm from its place in the video,
the yellow bowl within 1 cm ((.597, .042), in the video (.601, .038)); after the release the mug turns about 30 degrees further than the real one. The table's height .117 as in block_off_block, the same table 12 minutes later.
Other than in the video: the ladle is one piece with the yellow bowl and passes just over the paper dish on the box; the real one rests on that dish and pushes it 2 cm.
Guessed: weights (mug 150 g, thin plastic or bamboo; yellow bowl with beads and ladle 250 g), the mug's wall (the jaws read 4.5 mm), the room behind the cameras."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP = .1170


def on(x, y, up=.0002):
    return [x, y, TOP+up]


scene = dict(
    title='Put the cream mug down in the gap between the yellow bowl, the blue bowl and the paper cup', task='mug_between_bowls', exposure=-.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0040, full=True, points=.005))),
    objects=[
        dict(name='mug', model=('lounge_mug', dict(r=.0412, height=.1015, wall=.0040)), at=on(.4845, -.0850), yaw=45, **loose('plastic', .15)),
        dict(name='yellow_bowl', model=('lounge_bowl', dict(ladle=((.003, -.020), (.027, -.280)), tip=.045, sit=.66)), at=on(.6380, .0915), **loose('plastic', .25)),
        dict(name='blue_bowl', model=('lounge_bowl', dict(rgb=(.05, .50, .66), beads=False, r=.0900, spoon=((-.055, .024, .014), (.064, -.030, .052)))), at=on(.7715, -.0405)),
        dict(name='box', model=('lounge_box', dict(label=True, scoop=.0095)), at=on(.664, -.166), yaw=-25),
        dict(name='dish_on_box', model='paper_dish', at=[.6605, -.179, .1748], quat=[-.1305, 0, 0, .99144]),
        dict(name='flask', model='spice_flask', at=on(.531, -.212), yaw=-6),
        dict(name='cube', model=('letter_cube', dict(top='key')), at=on(.6005, -.0765), yaw=-14, **loose('wood', .018)),
        dict(name='cube_2', model=('letter_cube', dict(top='kite')), at=on(.765, -.334), yaw=14),
        dict(name='dish', model='paper_dish', at=on(.835, .154), yaw=20),
        dict(name='paper_cup', model=('lounge_paper_cup', dict(r=(.0285, .0425), height=.105)), at=on(.754, .263, .0040)),
        dict(name='cutlery', model=('picnic_cutlery', dict(kinds=('spoon',), places=((.574, .2715, 6.5),))), at=on(0, 0, .0034)),
        dict(name='napkins', model=('paper_napkin', dict(outline=((.597, .305), (.646, .193), (.761, .248), (.705, .350)))), at=on(0, 0)),
        dict(name='napkins_2', model=('paper_napkin', dict(outline=((.940, -.217), (1.082, -.195), (1.100, -.060), (.966, -.080)))), at=on(0, 0)),
        dict(name='lounge', model='lounge_corner', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=-.6730)), at=[0, 0, 0]),
    ],
    views=views('mug_between_bowls'),
)


def success(r):
    m, y = r.points('mug'), r.track('yellow_bowl')
    p, q, blue, cup = r.track('mug')[-1][:2], y[-1][:2], np.array([.7715, -.0405]), np.array([.754, .263])
    a, b = np.linalg.solve(np.stack([q-blue, cup-blue], 1), p-blue)          # where the mug stands in the triangle of the three
    return dict(on_table=-.003 < m[:, 2].min()-TOP < .004, upright=settled(r, 'mug'), between_the_three=bool(a > 0 and b > 0 and a+b < 1), put_down=r.falls('mug') < 1., still=r.speed('mug') < .02,
                hand_off=np.linalg.norm(m-r.frame('hand')[1], axis=1).min() > .04, bowl_upright=r.tilt('yellow_bowl') < 30, bowl_moved_mm=1e3*np.linalg.norm(y[-1]-y[0]), mug_moved_mm=1e3*np.linalg.norm(r.track('mug')[-1]-r.track('mug')[0]))
