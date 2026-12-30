"""Source: https://huggingface.co/datasets/neocambrian-ai/Neocambrian-UMI-1000 (dataset) | 19–25 s | Licence: CC BY-NC 4.0

Hang the key ring with the green tag on a free hook of the wooden key board.

Recording: Neocambrian-UMI-1000, episode 7655, left gripper, 19 to 25 s (CC BY-NC 4.0, NON-COMMERCIAL). The gripper brings the ring, held level before its finger tips, to the board on the wall, puts it over the hook beside the
first bunch and lets go.

Measured by one fit of the recorded gripper path and seven points in six wrist pictures (.5 pixels): hooks 29.4 mm apart (+-1.5), board 236 x 100 mm; from their size beside the hooks: held ring 28.5 mm, first ring 32, hooks 9 to 10 mm
high, key 30, tag from 35 mm below its ring. Guessed: the hooks' shape (a round bow open at the top: they are 9 pixels high), their wire 2 mm, ring 2.6 x 2 mm, board 5 mm thick, how far it stands over the desk, weights, friction.
So the ring has to be lifted 7 mm over a hook's tip and must stand within 2.2 mm of its middle, seen from the wall, to fall in.
STAND-IN: the chains of the two tags are stiff. In the film the soft jaws pinch the ring's lowest end and the key's head; here the stiff ones hold the ring by its two sides.

THE PATH IS OURS: to the fifth hook.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose
from tools.run import path

HIGH, LEFT, FACE = .42, -.10, -.0072                     # the hooks above the desk, the first hook's x, the board's front before the wall
P = .0294
R, SEC = .01425, .0020                                   # held ring: outside radius, its section measured outwards
UP = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])       # the hand: fingers to the wall, its camera above
BEFORE, BELOW = .0062, .0070                             # the ring's place in the hand: so far before the hand's origin, so far above it

START = np.array([.16, FACE-.26, HIGH-.12])               # the held ring at the start


def bunch(name, ring, at, tag, r=R, dark=False):
    """A key ring with its key and its tag, hanging still; at: the ring's middle."""
    at = np.asarray(at, float)
    low = at-[0, 0, r-SEC]
    return [dict(name=name+'_ring', model=(ring, dict(r=r, dark=dark)), at=at.tolist(), **loose('metal', .0045)), dict(name=name+'_key', model='small_key', at=(low+[-.0022, 0, -.0033]).tolist(), **loose('metal', .0050)),
            dict(name=name+'_tag', model=tag, at=(low+[.0022, 0, -.0034]).tolist(), **loose('plastic', .0080))]


scene = dict(
    title='Hang the key ring with the green tag on a free hook of the wooden key board and let go of it',
    task='key_ring_on_board', exposure=.3, holding=2*R, clearance=2.2,
    objects=[
        *bunch('green', 'metal_key_ring', START, 'green_tag'),
        *bunch('brown', 'metal_key_ring', (LEFT, FACE-.0055, HIGH-.0031-(.016-SEC)), 'brown_tag', .016, True),
        dict(name='board', model='key_hanger_board', at=[LEFT, FACE, HIGH]),
        dict(name='room', model='key_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.45, -.55, .62), target=(.02, 0, .38), fov=45), dict(eye=(-.02, -.22, .47), target=(.02, 0, .40), fov=40)],
)


def demo():
    n = 4                                                # the fifth hook
    hook = np.array([LEFT+n*P, FACE, HIGH])
    ring = lambda d, z: hook+[0, -d, z]                  # the ring's middle: d before the board, z above the shank
    rest, over = -.0030-(R-SEC), -.0030-(R-SEC)+.0085
    hold, free = 2*R-.0015, 2*R+.0080
    k = [(0, START, hold), (.6, START, hold), (3., ring(.040, over), hold), (4., ring(.018, over), hold), (6., ring(.0042, over), hold), (6.6, ring(.0042, over), hold), (8., ring(.0050, rest-.0004), hold), (8.6, ring(.0050, rest-.0004), hold),
         (9.6, ring(.0050, rest-.0004), free), (10.2, ring(.0050, rest-.0004), free), (12., ring(.070, rest-.0004), free), (13., ring(.150, rest-.004), free), (14., ring(.150, rest-.004), free)]
    return path([(t, np.asarray(p, float)+[0, -BEFORE, -BELOW], UP, g) for t, p, g in k], .10)


def success(r):
    c = r.track('green_ring')[-1][:3]-[LEFT, FACE, HIGH]
    n = int(np.clip(np.round(c[0]/P), 0, 7))
    # in the ring's own frame: the lowest point of the hook's bow (4 mm below the shank, 5.5 before the board) lies inside the ring
    low = r.local(np.array([LEFT+n*P, FACE-.0055, HIGH-.0040]), 'green_ring')
    b = r.track('brown_ring')[-1][:3]-[LEFT, FACE, HIGH]
    return dict(on_a_free_hook=n > 0 and np.hypot(low[0], low[2]) < R-SEC/2 and abs(low[1]) < .006, hangs=-.020 < c[2] < -.008, first_bunch_stays=abs(b[0]) < .012 and -.024 < b[2] < -.010,
                still=r.speed('green_ring') < .05, released=np.linalg.norm(r.points('green_ring', 'hand'), axis=1).min() > .03, hook=n+1, x_mm=1e3*(c[0]-n*P), before_mm=-1e3*c[1], high_mm=1e3*c[2])
