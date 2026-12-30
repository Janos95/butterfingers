"""Source: https://rh20t.github.io/ (dataset) | 0.1–19.8 s | Licence: CC BY-SA 4.0

Put the light yellow 1 into its hole in the number board. A Flexiv arm with a Dahuan AG-95 gripper did it.

Recording: RH20T (Fang and others), task_0111_user_0010_scene_0001_cfg_0001, rated 9 of 9; scenes 1 to 5 of RH20T are CC BY-SA 4.0. World: the base of the recorded robot,
x forward, z from the table.

The 1 lies flat in front of the board, a blue 1 of another set beside it. The jaws take it by its stem, bring it over the empty hole beside the 2 and let it go there; with the jaws open around it, it is pressed home.

Measured in the first wrist picture, which looks straight down (focal length and place on the hand published): 1: stem 11.7, length 48, width 25 mm; hole 1.0 mm larger all round (+-.3), so that the piece may be up to 2.5
degrees askew; to the 2 beside it 3.5 mm; board, digits, shapes, blue 1, all places. From the side pictures: thickness 15 (+-1.5), board 9, pieces stand 8.5 above it, pegs. Table height from the finger tips at the grip
(+-3 mm, so all sizes +-1 %).
Stand-ins: the other pieces are one with the board (really loose in their holes). Weights and friction are guesses, the room is plain.
THE PATH IS OURS.
"""
import numpy as np

from engine.materials import loose

BOARD, HOLE, FLOOR = (.5696, -.0658), (.0173, .0312), .0025     # the board's corner beside the 1; the hole's middle on the board and its floor (models/number_puzzle_and_bottles.py)

scene = dict(
    title='Put the light yellow number 1 into its hole in the number board, all the way down so that it stands as high as the other numbers', task='fit_number_one', exposure=.3, clearance=1.,
    objects=[
        dict(name='one', model='number_one', at=[.6117, -.0020, .0001], yaw=92.4, **loose('wood', .0085)),
        dict(name='blue_one', model='blue_digit', at=[.5672, -.0858, .0001], yaw=90., **loose('wood', .0110)),
        dict(name='board', model='number_board', at=[*BOARD, .0001], yaw=90., **loose('wood', .55)),
        dict(name='table', model='number_table', at=[0, 0, 0]),
        dict(name='room', model='piggy_room', at=[0, 0, -.0161]),
    ],
    views=[dict(eye=(1.15, -.30, .50), target=(.54, .02, .0), fov=45), dict(eye=(.62, -.36, .30), target=(.545, -.03, .0), fov=40)],
)


def success(r):
    p = r.points('one', 'board')
    x, y = (p[:, :2].min(0)+p[:, :2].max(0))/2-HOLE
    return dict(in_its_hole=float(np.hypot(x, y)) < .003, all_the_way_down=abs(p[:, 2].min()-FLOOR) < .0012, flat=abs(p[:, 2].max()-FLOOR-.015) < .0015, board_flat=r.tilt('board') < 1., still=r.speed('one') < .03,
                released=np.linalg.norm(r.points('one', 'hand'), axis=1).min() > .02, high_mm=1e3*(p[:, 2].min()-FLOOR), off_mm=1e3*float(np.hypot(x, y)))
