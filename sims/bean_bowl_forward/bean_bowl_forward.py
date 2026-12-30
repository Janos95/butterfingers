"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-22/Tue_Aug_22_16%3A22%3A54_2023/recordings/MP4/20252535.mp4 | 0–2.117 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull a paper bowl of coffee beans forward on a kitchen counter, held by its rim. Recording: DROID TRI+938130c4+2023-08-22-16h-22m-54s (a person teleoperates a Franka, CC-BY 4.0).

The kitchenette of cupboard_open_shut on another day. Two white bowls of coffee beans, one with a soup spoon in it. The jaws close on the rim of that one, on its right side (4.1 to 4.9 s), draw it 23 cm towards
the front edge of the counter (5.7 to 7.3 s; 22 cm here) and let go; it never leaves the counter by more than a few mm.
Measured, both room cameras fitted to the arm (droid fix, both FINE): the rims by circles (2 px), box, tumbler, counter and upstand by their corners and lines (5 px), the spoon; laptop, bag, bottle, roll and towel in one
picture only. The bowl ends at (370, 100), in the video at (356, 103).
Guessed: the weights (bowl with beans and spoon .105 kg, the other .060, the box .20) and what the friction table says of paper on a counter.
Not as in the video: beans, spoon and bowl are one stiff piece. There the spoon first points at the arm and the finger that goes in turns it by 82 degrees in the loose beans; here it lies from the start as it does
after that. The paper wall gives way there and the jaws close to 1 mm, here they stop at 9 to 12 mm on the slanting stiff wall.
ready --physics: DOUBTFUL, friction x1.5: 0/8. With more friction the opening finger catches the bowl and shoves it 83 mm to the side, 3 mm more than the rule allows.
Missing or simpler: two lost beans, the cake server's blade, some small flat things.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = .0195

scene = dict(
    title='Pull the white bowl with the spoon 15 to 30 cm to the right, closer to the edge of the counter', task='bean_bowl_forward', arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='bowl', model=('white_soup_bowl', dict(spoon=True)), at=[.5878, .1397, TOP+.0002], **loose('paper', .105)),
        dict(name='bowl_2', model=('white_soup_bowl', dict(seed=9)), at=[.6039, .3355, TOP+.0002], **loose('paper', .060)),
        dict(name='tray', model=('birch_box', dict(size=.129, height=.0525, toys='cup')), at=[.4876, -.0668, TOP+.0002], yaw=180-13.7, **loose('wood', .20)),
        dict(name='things', model='kitchenette_counter', at=[0, 0, TOP]),
        dict(name='kitchen', model=('kitchenette', dict(things=False)), at=[.1512, .258, TOP], yaw=6.26),
        dict(name='stand', model=('robot_stand', dict(ground=-.8855)), at=[0, 0, 0]),
    ],
    views=views('bean_bowl_forward'), exposure=1.2,
)


def success(r):
    """Forward by 15 to 30 cm (22 here, 23 in the video) with no more than 8 cm to the side, flat on the counter; the other bowl and the box stay."""
    p = r.frame('bowl')[1]
    way = r.frame('bowl', 0)[1]-p                        # x: towards the front edge
    other = max(np.linalg.norm(r.frame(b)[1]-r.frame(b, 0)[1]) for b in ('bowl_2', 'tray'))
    return dict(forward=.15 < way[0] < .30, straight=abs(way[1]) < .08, stands=r.tilt('bowl') < 4 and abs(p[2]-TOP) < .004, still=r.speed('bowl', last=.5) < .02, others_stay=other < .06,
                hand_clear=np.linalg.norm(r.points('bowl')-r.frame('hand')[1], axis=1).min() > .04, forward_mm=1e3*way[0], side_mm=1e3*way[1])
