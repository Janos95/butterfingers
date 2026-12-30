"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_train (dataset) | 51–54.7 s | Licence: Apache-2.0

Repeated pawn placement drill based on one pickup and release in the full game setup.

ABC-130k, lerobot/abc_130k_v3_train, episode 47683, 51–54.7 s, Apache-2.0.

In the full 0–118 s recording two arms set up all sixteen white pieces, sometimes passing pieces between hands.
At 51–54.7 s one arm stands a pawn by itself. The simulation uses that motion for all eight pawns.
They start in a single layer near the middle of the board, in an arrangement made for the simulation.
A white rook and knight already stand in the corner. The other white pieces are omitted and the
black pieces are fixed to the board.

Wrist camera views give an estimated square width of 31 mm, pawn height of 24.5 mm and base diameter
of 17 mm. The gripper hides the base during placement, so its exact angle at release is uncertain.
The model assumes 2.8 g plastic pawns without magnets. Friction, the 18 mm board thickness and the
shapes of the rook and knight are estimates.

The Franka grips each pawn around the waist, turns it upright in the air and lets it settle on its
base. For the fourth pickup it narrows the gap between the fingers and turns the wrist to separate
the crowded pawns. Where two heads overlap, it lifts the higher pawn first.

The scripted path passed from reset. Four more replays from reset passed with every hand target
shifted by ±0.02 mm along x or y, one axis and direction per replay.
"""
import numpy as np

SQ, TOP = .031, .018
BOARD, YAW = (.02, .30), 8.


def spot(i, j):
    """Middle of a square in the world: i = 0..7 from White's edge, j = 0..7 across (0 next to the rook)."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW)); x, y = (i-3.5)*SQ, (3.5-j)*SQ
    return np.array([BOARD[0]+c*x-s*y, BOARD[1]+s*x+c*y])


LIE = [  # where they came to rest: at, quat
    ([0.02897, 0.32816, 0.02685], [-0.39158, 0.67978, 0.30766, 0.53843]),
    ([0.04687, 0.3077, 0.02678], [0.03953, 0.78291, -0.26623, 0.56091]),
    ([0.02557, 0.28499, 0.02685], [0.60176, -0.50331, -0.47716, -0.39609]),
    ([0.06178, 0.26377, 0.02683], [0.78432, -0.00838, -0.6068, -0.12875]),
    ([0.03026, 0.25756, 0.02685], [0.44943, 0.643, -0.35226, 0.51037]),
    ([0.07541, 0.32853, 0.02685], [0.77246, 0.13687, -0.60997, 0.1118]),
    ([0.02869, 0.30988, 0.02678], [-0.23517, 0.74779, 0.10737, 0.61153]),
    ([0.04767, 0.29371, 0.02641], [0.58047, 0.35162, -0.5092, 0.52928]),
]
man = dict(mass=.0028, friction=.35, roll=.0002)
scene = dict(
    title='Repeat the pawn placement eight times. Stand one white pawn on each square of the second row, in front of the white rook and knight.', task='white_pawns_up', exposure=.5, clearance=1.2,
    objects=[
        *[dict(name=f'pawn_{k}', model=('chess_piece', dict(kind='pawn')), at=at, quat=q, **man) for k, (at, q) in enumerate(LIE)],
        *[dict(name=k, model=('chess_piece', dict(kind=k)), at=[*spot(0, j).tolist(), TOP+.0002], yaw=YAW, **{**man, 'mass': .004}) for j, k in enumerate(('rook', 'knight'))],
        dict(name='board', model='starting_chess_board', at=[*BOARD, 0.], yaw=YAW),
        dict(name='table', model='chess_mat', at=[0, .30, 0]),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.2, y0=-2.4, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.76]),
    ],
    views=[dict(eye=(.10, -.32, .48), target=(.0, .27, .02), fov=42), dict(eye=(.36, .10, .26), target=(-.02, .29, .02), fov=42)],
)


PAWNS, MEN = [f'pawn_{k}' for k in range(8)], ('rook', 'knight')


def success(r):
    at, c, s = {n: r.frame(n)[1] for n in (*PAWNS, *MEN)}, np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    up = {n: r.tilt(n) < 4 and abs(at[n][2]-TOP) < .003 for n in at}
    square = lambda n: (np.array([[c, s], [-s, c]]) @ (at[n][:2]-BOARD))/SQ*[1, -1]+3.5             # in squares: from White's edge, and across
    home = [any(up[n] and np.abs(square(n)-[1, j]).max() < .36 for n in PAWNS) for j in range(8)]      # the middle of its foot at most 11 mm from the square's middle: the foot, 17 across, is out by 4 mm at most
    return dict(all_home=all(home), pieces_stand=all(up[n] and np.abs(square(n)-[0, j]).max() < .36 for j, n in enumerate(MEN)), still=max(r.speed(n) for n in at) < .03,
                released=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in PAWNS) > .03, home=float(sum(home)), upright=float(sum(up[n] for n in PAWNS)))
