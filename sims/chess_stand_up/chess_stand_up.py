"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-13/Wed_Dec_13_22%3A38%3A36_2023/recordings/MP4/23804457.mp4 | 4.75–9.38 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the light chess queen, which lies on the table in front of the board, upright on the chess board.
Recording: DROID WEIRD+f61abce9+2023-12-13-22h-38m-36s (39.5 s, a person teleoperates a Franka, CC-BY 4.0).
What happens in the recording: the hand takes the fallen queen off the board (11.5 s), lays it on the table (15.9 s), takes it again by its crown (24.5 s, 31 mm), turns it upright by 89 degrees, stands it on the board
(36.3 s) and goes up.
The sim begins at 19.0 s, above the queen on the table: only the standing up.
All times in the .npz are counted from there.
Measured in both room cameras (they agree with the arm within 1 pixel at the grip): the table (z .0965), the board's corners (.386 m, 20 mm high), the pieces that stand on it, the queen lying (foot, ball, head; one
camera, on the table's height) and standing (113 mm high).
Guessed: the weights (wood, 45 g the queen), the pieces' outlines beyond foot, ball and crown (their carved holes are painted), the room.
Left out: the small robot figure, red cup and plate, and small pieces far from the hand.
Loose are the queen and the three standing pieces next to its goal; the others are fixed."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TABLE, BOARD = .0965, (.5795, .0095)
TOP = TABLE+.0205


def lying(foot, head, z, r=(.019, .0158), at=(.003, .088)):
    """Place and turn of a piece that lies on its foot's rim and its crown (radii r at heights `at`): its axis from foot to head, seen from above."""
    u = np.subtract(head, foot)
    yaw, t = np.arctan2(u[1], u[0]), np.arcsin((r[0]-r[1])/np.hypot(at[1]-at[0], r[0]-r[1]))
    tilt = np.pi/2+t                                       # the head is lower than the foot's middle
    q = [-np.sin(yaw/2)*np.sin(tilt/2), np.cos(yaw/2)*np.sin(tilt/2), np.sin(yaw/2)*np.cos(tilt/2), np.cos(yaw/2)*np.cos(tilt/2)]
    return dict(at=[float(foot[0]), float(foot[1]), float(z+r[0]*np.cos(t)+at[0]*np.sin(t)+.0008)], quat=[float(k) for k in q])


def piece(name, kind, dark, x, y, kg=None):
    return dict(name=name, model=('wooden_chess', dict(kind=kind, dark=dark)), at=[x, y, TOP+.0002], **(loose('wood', kg) if kg else {}))


scene = dict(
    title='Stand the light chess queen that lies behind the chess board upright on the board', task='chess_stand_up', exposure=.6,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.029, full=True, points=.005))),
    objects=[
        dict(name='queen', model='wooden_chess', **lying((.3385, -.2240), (.3190, -.1125), TABLE, (.0176, .0146)), **loose('wood', .045)),
        piece('king_dark', 'king', True, .6550, .1070, .045),
        piece('bishop_dark', 'bishop', True, .4650, -.1160), piece('rook_dark', 'rook', True, .4205, -.0430), piece('rook_left', 'rook', True, .4345, .1500),
        piece('small_dark', 'small', True, .4465, .0480, .025), piece('small_right', 'small', True, .6185, -.1350),
        piece('small_a', 'small', False, .6910, -.0050, .025), piece('small_b', 'small', False, .6750, -.0640), piece('small_c', 'small', False, .6780, -.1040),
        piece('bishop_light', 'bishop', False, .7050, -.1400),
        dict(name='fallen_a', model=('wooden_chess', dict(kind='king', dark=True)), **lying((.5380, .0080), (.4850, -.0650), TOP, (.019, .0146), (.003, .084))),
        dict(name='fallen_b', model=('wooden_chess', dict(kind='bishop', dark=True)), **lying((.5480, .0640), (.4900, .0130), TOP, (.018, .0154), (.003, .045))),
        dict(name='fallen_c', model=('wooden_chess', dict(kind='king', dark=False)), **lying((.5060, -.2080), (.5400, -.2950), TABLE, (.019, .0146), (.003, .084))),
        dict(name='fallen_d', model=('wooden_chess', dict(kind='rook', dark=False)), **lying((.5760, -.2150), (.5950, -.2830), TABLE, (.017, .0144), (.003, .038))),
        dict(name='aside_a', model=('wooden_chess', dict(kind='bishop', dark=True)), at=[.4620, -.3100, TABLE+.0002]),
        dict(name='aside_b', model=('wooden_chess', dict(kind='small', dark=True)), at=[.3920, -.3180, TABLE+.0002]),
        dict(name='glue', model='glue_stick', at=[.7600, -.2600, TABLE+.0156]),
        dict(name='board', model='grey_chess_board', at=[*BOARD, TABLE]),
        dict(name='table', model=('sorter_cups_table', dict(x0=.22, x1=.84, y0=-.41, y1=1.0)), at=[0, 0, TABLE]),
        dict(name='stand', model=('robot_stand', dict(ground=TABLE-.78)), at=[0, 0, 0]),
    ],
    views=views('chess_stand_up'),
)
STANDING = 'king_dark', 'small_dark', 'small_a'                  # the three next to where the queen goes are loose, the others fixed


def success(r):
    p, c = r.points('queen'), r.frame('queen')[1]
    return dict(upright=r.tilt('queen') < 5, on_board=-.004 < p[:, 2].min()-TOP < .004 and np.abs(c[:2]-np.array(BOARD)).max() < .172, put_down=r.falls('queen') < 1.3,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, still=r.speed('queen') < .03,
                tilt=r.tilt('queen'), falls=r.falls('queen'), fallen=float(sum(r.tilt(n) > 10 for n in STANDING)), mm_from_video=1e3*np.linalg.norm(c[:2]-np.array([.597, .040])))
