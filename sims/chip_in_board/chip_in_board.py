"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-30/Mon_Oct_30_15%3A55%3A51_2023/recordings/MP4/28451778.mp4 | 0–3.7 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the top yellow chip from the little stack and drop it into the end column of the four-in-a-row board. DROID, TRI+52ca9b6a+2023-10-30-15h-55m-51s (CC BY 4.0), 3.7 s.

The robot of the recording takes the chip from above, turns the hand level, holds the chip over the slot at the end near the paper cup and lets go; it falls on the two red ones in that column.
Measured: 14 holes in the wrist picture at the end give 34.9 mm from column to column (1.3 pixels rms; scale: chips of 31.8 mm lie one on the other, and the recorded jaws are about 30 mm apart on a chip), holes 27 mm, plate 250 x 200 mm. The two room
pictures, placed by the plate's corners, agree within 10 mm on where chips, feet and paper lie, and put the lowest row 88 mm over the table. Board 13 mm thick (+-4). Assumed: chip 6.8 mm thick, slot 8.4 (so 1.6 mm to spare) and 33 mm
wide, weights, friction. The slot's top is seen by neither camera in the film. STAND-INS: the three chips in the board are one with it (they cannot come out), the cup is another one; bag, scissors and lamp are left out. Our own path.
"""
import numpy as np

from engine.materials import loose

PITCH4, ROW, BOTTOM, CHIP, WALL4, GAP4, UPTO = .0349, .0318, .088, (.0159, .0068), .0022, .0084, .180      # as in models/clips_and_printer.py
YELLOW, RED, BLACK = (.86, .80, .05), (.84, .10, .07), (.05, .05, .055)
MID = WALL4+GAP4/2                                       # the middle of the slot
STACK = (-.065, -.163)
HAND = (-.10, -.24, .22)                                 # the hand at the start
chip = loose('plastic', .0045)


def lying(name, rgb, x, y, k=0):
    return dict(name=name, model=('game_token', dict(rgb=rgb)), at=[x, y, CHIP[1]*(k+.5)+.0001*(k+1)], yaw=17*k, **chip)


scene = dict(
    title='Take the top yellow chip from the little stack and drop it into the end column of the blue board, the one that has two red chips in it already', task='chip_in_board', exposure=.8,
    objects=[
        lying('chip', YELLOW, *STACK, 1), lying('under', YELLOW, *STACK), lying('red_a', RED, -.072, -.246), lying('red_b', RED, .025, -.160), lying('black_a', BLACK, -.030, -.262), lying('black_b', BLACK, -.203, -.216),
        dict(name='board', model=('four_in_a_row_board', dict(chips=[(0, 0, RED), (0, 1, RED), (1, 0, YELLOW)])), at=[0, 0, .0001], **loose('plastic', .345)),
        dict(name='cup', model='paper_cup', at=[.195, -.151, .0002]),
        dict(name='strip', model='white_strip', at=[0, -.328, .0001], yaw=2),
        dict(name='carton', model='white_carton', at=[-.55, -.08, .0002], yaw=20),
        dict(name='table', model='light_table', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.0, y0=-2.4, y1=1.3, floor='grey', back='white', left='white')), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(.45, -.62, .55), target=(-.08, -.08, .10), fov=45), dict(eye=(-.62, -.45, .45), target=(-.08, -.05, .12), fov=45)],
)


def success(r):
    R, o = r.frame('board')
    C, c = r.frame('chip')
    p = R.T @ (c-o)
    return dict(in_the_end_column=abs(p[0]) < .0016 and abs(p[1]-MID) < .0030 and abs(p[2]-BOTTOM-2*ROW) < .0030, on_edge=abs((R.T @ C[:, 2])[1]) > .95, board_stands=r.tilt('board') < 2, still=max(r.speed('chip'), r.speed('board')) < .02,
                released=np.linalg.norm(r.points('chip', 'hand'), axis=1).min() > .03, high_mm=1e3*(p[2]-BOTTOM-2*ROW), side_mm=1e3*p[0])
