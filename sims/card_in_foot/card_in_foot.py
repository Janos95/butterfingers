"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0287/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=12823.320,12849.960 | 12823.320–12849.960 s | Licence: CC BY 4.0

Put the printed acrylic card back into the slot of its wooden foot. Recording: hifi4_insert_and_remove_the_table_card__0287_850, from 14.5 s on (before, the card is pulled out).

The hand holds the card by one side from the start, brings it over the foot, feels for the grooves of the two posts and lets it down (19 to 21 s); it lets go at 21.4 s.

Measured, by one fit of the wrist camera to the hand path in this recording and three of its siblings (0252_903, 0268_366, 0268_799), 3 pixels: foot 91 x 41 mm, 55 mm high, bar 9.5 mm, posts 7.5 mm (+-2);
card 84 x 124 mm (+-2). The slot leans back by 13 degrees (12 to 17 from the hand's angle in three siblings, 8 to 9.5 here).
THE PLAY OF THE SLOT, which decides: the card is 4.5 mm thick by the jaws' gap (4.4 here, soft pads) and by its edge in the wrist picture; the dark gap beside the loose card in the slot is .47 to .80 of a black pixel
wide at .65 to .9 pixels a mm, so .55 to 1.2 mm; .9 is taken, .45 on each side. Along the slot .8 mm on either side, a guess. How deep the slot is in the bar (5 mm) and in the posts (4.8 mm), weights and friction are guesses.
The card is two panes with a printed sheet between them that fills them, so it is not clear but pale, and one solid. Its thin plastic tag (under .2 mm) is left out. The print is drawn, not copied.

THE PATH IS OURS from 2.3 s on, not the recorded one: that is only 2 to 3 mm exact, and the person feels for the slot with soft pads. With it the card stays on top of the posts.
The jaws are set to 2 mm while they hold: the recorded gap (4.4, once 4.7) only touches the card, and it slides out.
The hand holds the card 14 mm nearer to its side edge than the recorded one, because the Franka has no room for more between pads and palm.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

LEAN, SINK = np.radians(13), .005                        # the slot leans back; how deep the card stands in the bar
hand = np.load(SIMS/'card_in_foot/card_in_foot.npz')['initial_hand']
IN_HAND = np.array([[0, -.97437, -.22495], [.44399, -.20156, .87307], [-.89603, -.09988, .43261]])      # the foot's axes in the hand, with the card in the slot
SLOT = np.array([0, -.0729, -.0531])                     # the slot's middle in the hand then
CARD = np.array([[1, 0, 0], [0, np.cos(LEAN), -np.sin(LEAN)], [0, np.sin(LEAN), np.cos(LEAN)]])         # the card's axes in the foot
R = quat_mat(hand[3:7])
card = R @ IN_HAND @ CARD
YAW, turn = 13., np.radians(13.)
at = lambda x, y, z=0.: [float(.142+x*np.cos(turn)-y*np.sin(turn)), float(.272+x*np.sin(turn)+y*np.cos(turn)), z]      # places in the table's frame

scene = dict(
    title='Stand the printed acrylic card in the small wooden foot on the table with its bottom edge seated across the slot. Move the gripper clear of the card.', task='hifi4_insert_and_remove_the_table_card__0287_850', exposure=.7, holding=.0045, clearance=.45, begins=14.5,
    objects=[
        dict(name='card', model='clear_card', at=(hand[:3]+R @ SLOT-card[:, 2]*SINK).tolist(), quat=mat_quat(card).tolist(), mass=.052, friction=.25),
        dict(name='foot', model='card_foot', at=[-.0071, .2056, 0], yaw=119.5, mass=.036, friction=.5),
        dict(name='table', model='runner_table', at=at(0, 0), yaw=YAW),
        dict(name='white_chair', model=('white_folding_chair', dict(ground=-.74)), at=at(-.02, .62), yaw=YAW),
        dict(name='blue_chair_l', model=('shell_chair', dict(rgb=(.13, .20, .42))), at=at(-.72, .22, -.74), yaw=YAW+75),
        dict(name='blue_chair_r', model=('shell_chair', dict(rgb=(.10, .16, .36))), at=at(.66, .42, -.74), yaw=YAW-60),
        dict(name='office_chair', model='office_chair', at=at(-.62, .95, -.74), yaw=YAW+20),
        dict(name='far_table', model=('table', dict(x0=-.45, x1=.45, y0=-.3, y1=.3)), at=at(.25, 1.75), yaw=YAW),
        dict(name='room', model=('work_hall', dict(floor='concrete', back='white')), at=[0, 0, 0], yaw=YAW),
    ],
    views=[dict(eye=(.42, -.28, .48), target=(.02, .2, .06), fov=50), dict(eye=(-.45, -.10, .40), target=(.0, .2, .06), fov=46)],
)


def success(r):
    p = r.points('card', 'foot')                         # the slot: in the bar from 4.5 to 9.5 mm above the table, over the foot's x axis. Either side of the card may look to the front
    low = p[(p[:, 2] < .0090) & (np.abs(p[:, 1]) < .0055)]
    return dict(in_slot=len(low) > 0 and low[:, 0].min() < -.030 and low[:, 0].max() > .030, foot_stands=r.tilt('foot') < 10 and abs(r.frame('foot')[1][2]) < .01,
                still=r.speed('card') < .03, released=np.linalg.norm(r.points('card')-r.frame('hand')[1], axis=1).min() > .05)
