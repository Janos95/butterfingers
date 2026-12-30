"""Source: https://videos.globenet.org/videos/watch/48b47a48-77f8-4a6d-91f7-6755f63d2b69 | 41–133 s | Licence: CC BY

chain. Close a small single-board computer in its case: a yellow and a black end plate onto its sockets, the board with both into the lower half, the lid on.

Recording: film on videos.globenet.org, 41 to 133 s (CC BY). The person holds the board in one hand, pushes the yellow plate over the network and USB sockets and the black one over the sockets at the other end, lets all three down into the lower
half (three tries, because a plate stands beside its groove or leans), then shuts the lid.
World: on the table, x along the case to its yellow end. Sizes: board 84 x 60 (OLinuXino LIME2, maker's data), sockets by their standards (RJ45 16 x 13.3, USB 6.8 x 13.1 upright, HDMI 15 x 6), all else from the film with the board as the measure, +-10 %.
The sockets reach 2.3 mm over the board's edges, through the plates of 2 mm: a plate can only be put on along the board, not let down from above when the board lies in the case. It hangs on its sockets with .45 mm of play all round (usual for such cases, not measured).
Beside its groove a plate stands 2.4 mm too high, with the board; the lid then does not shut.
STAND-INS: the board lies on a foam block and the plates stand in slots, instead of in the other hand and flat on the cloth; the lid has no catches, it lies on the lower half and is held by a tongue; the sockets' place along the edges is from the film, +-1 mm.
The gripper presses with at most 8 N a jaw, not 40: squeezed harder, a plate of 3 g creeps in the jaws, which is a fault of the engine and not of the hand.
THE PATH IS OURS.
"""
import numpy as np
from engine.materials import loose

PCB, PLATE_LOW, PLATE_X, SEAM = .0055, .0018, .0431, .0105     # in the closed case: underside of the board and of the plates, their middle along x, where the halves meet

BASE = np.array([.0, -.035, 0.])                         # the lower half on the table
BLOCK = np.array([-.010, .085, 0.]); HIGH = .022-PCB                 # the board lies this much higher than in the case
RACK, APART = np.array([.165, .075, 0.]), .060; UP = .0031-PLATE_LOW
LID = np.array([-.165, .000, -SEAM+.0019])
X = PLATE_X

scene = dict(title='Close the small computer in its case. Push the yellow plate onto the network and USB sockets at one end of the red board, and the black plate onto the sockets at the other end, each until it touches the edge of the board. Set the board with both plates into the black lower half, so that both plates stand in the grooves at its two ends all the way down. Put the lid on, so that it lies on the lower half without a gap all round. Then let go',
    task='small_computer_cased', exposure=1.3, physics=dict(fixed_steps=1, substeps=20, searches=10, iterations=12, max_pinch=8), objects=[
    dict(name='board', model='lime_board', at=(BLOCK+[0, 0, HIGH+.0001]).tolist(), **loose('metal', .055)),
    dict(name='yellow_plate', model=('lime_plate', dict(side='front')), at=(RACK+[APART/2-X, 0, UP+.0001]).tolist(), **loose('plastic', .003)),
    dict(name='black_plate', model=('lime_plate', dict(side='rear')), at=(RACK+[-APART/2+X, 0, UP+.0001]).tolist(), **loose('plastic', .003)),
    dict(name='lid', model='lime_lid', at=(LID+[0, 0, .0001]).tolist(), **loose('plastic', .026)),
    dict(name='base', model='lime_base', at=(BASE+[0, 0, .0001]).tolist(), **loose('plastic', .030)),
    dict(name='block', model='lime_block', at=BLOCK.tolist()),
    dict(name='rack', model=('lime_rack', dict(apart=APART)), at=RACK.tolist()),
    dict(name='table', model='table', at=[0, -.05, 0]),
    dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(.10, -.48, .42), target=(.0, .02, .01), fov=42), dict(eye=(.16, -.22, .14), target=(0, -.02, .01), fov=40)])

PARTS = ('board', 'yellow_plate', 'black_plate', 'lid')


def success(r):
    B, b = r.frame('base'); out = {}
    middle = dict(yellow_plate=np.array([X, 0, .013]), black_plate=np.array([-X, 0, .013]))      # a plate may lean a little in its groove: its own middle counts
    for n, xy, z in (('board', .0010, .0006), ('yellow_plate', .0010, .0007), ('black_plate', .0010, .0007), ('lid', .0008, .0005)):
        R, p = r.frame(n); m = middle.get(n, np.zeros(3)); q = B.T@(R@m+p-b)-m; a = np.degrees(np.arccos(np.clip((np.trace(B.T@R)-1)/2, -1, 1)))
        out[n+'_in'] = bool(np.hypot(q[0], q[1]) < xy and abs(q[2]) < z and a < (1.0 if n in ('board', 'lid') else 6.)); out[n+'_mm'] = 1e3*float(q[2]); out[n+'_deg'] = float(a)
    return dict(**out, upright=bool(B[2, 2] > .999), released=bool(min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in PARTS) > .01), still=bool(max(r.speed(n) for n in (*PARTS, 'base')) < .01))
