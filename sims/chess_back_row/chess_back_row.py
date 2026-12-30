"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_train (dataset) | 62–126 s | Licence: Apache-2.0

Stand the last five dark chess pieces on their squares.

Recording: ABC-130k, lerobot/abc_130k_v3_train, episode 7331, 62-126 s (two YAM arms in turn, Apache-2.0). A small folding chess set; the row of pawns is up, the other pieces lie about on the table. One hand after the other takes a lying
piece, turns it upright and stands it between those that stand already.

Smallest gap: 32 mm from piece to piece; the opened finger needs 28 of them beside a piece held by its neck. What is only seen after letting go: a foot set down tilted or too high falls over, and takes the neighbour along.
STAND-INS: the film has sixteen loose pieces, the engine takes ten: the three dark ones at the left end, the three pawns before them, and all light ones are fixed, and so is the board. All five start on the table (in the film the queen
lies on the board at 62 s). Sizes: squares of 32 mm assumed (a usual set of 30 cm), the pieces measured against them in the wrist film, +-10 %; the outlines by eye.
"""
import numpy as np

from engine.materials import loose

SQUARE, TOP = .032, .022
FOOT = dict(king=(.0110, .066), queen=(.0105, .060), bishop=(.0095, .050), knight=(.0100, .045), rook=(.0095, .038), pawn=(.0085, .033))
KG = dict(king=.0095, queen=.0080, bishop=.0050, knight=.0060, rook=.0052, pawn=.0032)                   # beech or walnut, .7 kg/l
HEAD = dict(king=(.0070, .056), queen=(.0070, .0535), bishop=(.0062, .0310), rook=(.0068, .0365), knight=(.0042, .040))       # on which ring it lies besides the foot: radius, height
ROW = ('rook', 'knight', 'bishop', 'king', 'queen', 'bishop', 'knight', 'rook')          # from the left, as Black sits
PLACE = {f'{k}': ((i-3.5)*SQUARE, -3.5*SQUARE) for i, k in enumerate(ROW) if i > 2}
LIE = dict(king=(-.160, -.300, 140.), queen=(-.055, -.320, 135.), bishop=(.030, -.285, 160.), knight=(.120, -.315, 152.), rook=(.205, -.290, 145.))      # foot's middle, direction from foot to head
PAWNS = {f'pawn_{i}': ((i-3.5)*SQUARE, -2.5*SQUARE) for i in range(3, 8)}
PLACE.update(PAWNS); KIND = {n: n.split('_')[0] for n in PLACE}


def lying(kind, x, y, azimuth):
    """At rest on the rim of its foot and on its widest ring above: place of the foot's middle, rotation (columns: the piece's axes; z runs to the head)."""
    r0, (r1, h) = FOOT[kind][0], HEAD[kind]
    dip = np.arcsin((r0-r1)/np.hypot(r0-r1, h-.002)); a = np.radians(azimuth); u = np.array([np.cos(a), np.sin(a), 0]); z = np.cos(dip)*u-[0, 0, np.sin(dip)]
    x_ = np.array([np.sin(a), -np.cos(a), 0]); return np.array([x, y, 0])+[0, 0, r0*np.cos(dip)+.002*np.sin(dip)+.0004], np.column_stack([np.cross(np.cross(z, x_), z), np.cross(z, np.cross(np.cross(z, x_), z)), z])


def quat(R):
    from engine.compile import mat_quat
    return [float(v) for v in mat_quat(R)]


def piece(n):
    k = KIND[n]
    if n in LIE:
        p, R = lying(k, *LIE[n])
        return dict(name=n, model=('dark_chess_piece', dict(kind=k)), at=p.tolist(), quat=quat(R), **loose('wood', KG[k]))
    return dict(name=n, model=('dark_chess_piece', dict(kind=k)), at=[*PLACE[n], TOP+.0001], **loose('wood', KG[k]))


FIXED = [('rook', 0, 0), ('knight', 1, 0), ('bishop', 2, 0), ('pawn', 0, 1), ('pawn', 1, 1), ('pawn', 2, 1)]
scene = dict(
    title='Set up the five dark chess pieces that lie on the table: in the front row of the board, to the right of the three dark pieces that stand there, come from left to right the king, the queen, the bishop, the knight and the rook, each upright in the middle of its own square, and all dark pawns must still stand on theirs',
    task='chess_back_row', exposure=.6, start_over='path first', floor=-.75,
    objects=[piece(n) for n in PLACE]+[dict(name=f'standing_{i}_{j}', model=('dark_chess_piece', dict(kind=k)), at=[(i-3.5)*SQUARE, (j-3.5)*SQUARE, TOP]) for k, i, j in FIXED]+[
        dict(name='board', model='back_row_board', at=[0, 0, 0]), dict(name='table', model='pale_booth', at=[0, 0, 0])],
    views=[dict(eye=(-.42, -.62, .42), target=(.02, -.14, .02), fov=40), dict(eye=(.0, -.42, .62), target=(.0, -.12, .0), fov=40)],
)


def success(r):
    out, worst, lean = {}, 0., 0.
    for n, (x, y) in PLACE.items():
        R, p = r.frame(n); off = np.abs(p[:2]-[x, y]).max(); worst, lean = max(worst, off), max(lean, r.tilt(n))
        out[n] = bool(r.tilt(n) < 3 and off < .010 and abs(p[2]-TOP) < .002)
    return dict(new_ones=all(out[n] for n in LIE), pawns=all(out[n] for n in PAWNS), released=r.released(*PLACE, hands=('hand',), clearance=.010),
                calm=max(r.speed(n) for n in PLACE) < .03, up=float(sum(out.values())), worst_mm=1e3*worst, lean=lean)
