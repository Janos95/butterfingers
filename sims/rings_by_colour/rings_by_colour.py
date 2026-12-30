"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-11-16/Thu_Nov_16_13%3A09%3A00_2023/recordings/MP4/22008760.mp4 | 0–5.317 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Sort three thick discs into two cups by their colour. Recording: DROID AUTOLab+9aed6d7a+2023-11-16-13h-09m-00s (a person teleoperates a Franka, CC-BY 4.0).

Three steps: the hand starts 38 cm away, takes the blue disc (4.5 s) and lets it go above the white cup (6.7 s), takes the farther yellow one (10.3 s) and the nearer one (17 s) and lets both go above the
second cup (13 and 19.5 s). They fall about 12 cm, as in the video.
Measured: the board from its marks in the wrist pictures (5 x 5 bits, 20 mm squares, read by the program), which gives the discs to 1 mm against the closed jaws and both cups' feet and rims; table, tape,
number board and the room's walls from both room cameras. The discs are 38.6 mm wide (jaws) and 14 mm high.
Guesses: all weights (discs 12 g, paper cup 14 g, plastic cup 40 g). The second cup is of clear plastic in reality; here it is drawn solid and called grey, so that what lies in it is seen only from above.
Weak: from outside nobody sees the discs once they are in the cups.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

Z, TOP = -.0430, -.0330                                  # the table's top, the patterned board's top
YAW = 84.97                                              # of the board
WHITE, CLEAR = [.6850, .0635], [.3935, .0800]
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0386, full=True, points=.005)))

scene = dict(
    title='Put the small blue disc into the white cup and the two small yellow discs into the grey cup', task='rings_by_colour', exposure=.62, arm=HAND,
    objects=[
        dict(name='blue_ring', model=('wooden_disc', dict(colour='blue')), at=[.4884, -.0777, TOP+.0002], yaw=10, **loose('wood', .012)),
        dict(name='far_ring', model='wooden_disc', at=[.5390, .0830, TOP+.0002], yaw=70, **loose('wood', .012)),
        dict(name='near_ring', model='wooden_disc', at=[.4905, .0887, TOP+.0002], yaw=40, **loose('wood', .012)),
        dict(name='white_cup', model='pencil_white_cup', at=[*WHITE, Z+.0002], **loose('paper', .014)),
        dict(name='clear_cup', model='clear_cup', at=[*CLEAR, Z+.0002], **loose('plastic', .040)),
        dict(name='board', model='printed_charuco_board', at=[.5304, .0293, TOP], yaw=YAW),
        dict(name='pegs', model='narrow_peg_board', at=[.612, .3090, Z+.0002], yaw=-9.6),
        dict(name='tape', model=('black_tape', {}), at=[.6920, .2320, Z+.0002], yaw=60),
        dict(name='room', model='pencil_meeting_table', at=[0, 0, 0], yaw=10.1),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('rings_by_colour'),
)


def success(r):
    def inside(n, cup, wide):                            # its middle below the cup's rim and between its walls
        p = r.points(n, cup).mean(0)
        return np.hypot(*p[:2]) < wide and 0 < p[2] < .095
    rings = 'blue_ring', 'far_ring', 'near_ring'
    hand = min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in rings)
    # let go above the cups, as in the video: they fall about 12 cm
    return dict(blue_in_white=inside('blue_ring', 'white_cup', .036), far_in_clear=inside('far_ring', 'clear_cup', .038), near_in_clear=inside('near_ring', 'clear_cup', .038), not_thrown=max(r.falls(n) for n in rings) < 1.6,
                cups_stand=max(r.tilt('white_cup'), r.tilt('clear_cup')) < 30, still=max(r.speed(n) for n in rings) < .05, let_go=hand > .02)
