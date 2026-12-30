"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 373–396.5 s | Licence: CC BY 4.0

Put the seven coloured pencils that lie on the floor into the seven free grooves of the pencil tin.

Recording: HomER v2 (toloka/homer-v2, CC BY 4.0), id 311, 373 to 396.5 s, a camera on the head, one hand does everything. The film ends with a pencil in each of the 24 grooves.

Measured with the floor tiles (taken as 30 cm; then the longest pencils come out 160 to 165 mm and the tin 276 x 186 mm), places on the floor to about 1 cm: 24 grooves, 8.8 mm apart,
pencils 7.2 mm thick. So 1.6 mm between two that lie side by side: no finger gets between them, a pencil has to be let go above its neighbours and must drop into its own groove; The ridges lead it there: let go up to 4 mm aside or 4 degrees off, the last one still falls into its groove (measured).
Guesses: depth of the grooves (4 mm, their ridges about level with the middle of a pencil), heights of the tins (16.5 mm each), weight and friction. The person also moves the white, the grey-blue and the black pencil from groove to groove;
here the grey-blue one lies in the 13th groove and the black one in the 16th from the start.
Stand-ins: of the seventeen pencils in the tin fourteen are fixed (thirteen have no free groove beside them, the light orange one has: the engine holds no more loose things); the white, grey-blue and
black one are loose; both tins are fixed. All pencils are round; the red and the yellow one of the film have six soft edges. A pink pencil at the far left edge of the picture, which nobody touches, is left out.
THE PATH IS OURS.
The solver gets 12 rounds instead of 4: with 4 the jaws, told to shut fully, sank up to 6 mm into a pencil of 3 g and it slipped out of them, 1 of 16 slightly shifted paths passed; with 12 all 16 do, as quickly.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose
from tools.run import SIMS

PITCH, UP, SEAT = .0088, .0168, .0168+.0050+.00447        # as in models/pencil_tin.py; the tin stands on another one; middle of a pencil that lies in a groove
R = .0036
groove = lambda i: (i-11.5)*PITCH
# groove, tip along y, length, colour
IN = [(0, .0485, .158, (.05, .05, .07)), (1, .0537, .163, (.05, .05, .06)), (2, .0457, .151, (.20, .06, .06)), (3, .0365, .140, (.10, .05, .05)), (4, .0485, .128, (.36, .14, .07)), (5, .0425, .149, (.58, .20, .07)),
      (6, .0305, .099, (.38, .05, .06)), (7, .0533, .143, (.60, .44, .18)), (8, .0685, .160, (.66, .67, .69)), (9, .0545, .146, (.16, .17, .20)), (10, .0700, .158, (.80, .80, .81)), (12, .0665, .134, (.24, .31, .36)),
      (15, .0585, .144, (.05, .06, .08)), (20, .0305, .083, (.75, .36, .12)), (21, .0125, .061, (.86, .10, .26)), (22, .0197, .097, (.85, .38, .42)), (23, .0425, .126, (.80, .06, .22))]
LOOSE = {10: 'white', 12: 'grey_blue', 15: 'black'}
# On the floor: middle, direction of the tip (degrees), length, colour, hexagonal (none: see above)
FLOOR = dict(pink=((-.1527, -.1188), -39.3, .058, (.88, .12, .36), False), purple=((-.2440, -.1580), 14.0, .083, (.32, .08, .42), False), yellow=((-.2205, -.1680), 185.3, .087, (.90, .74, .04), False),
             red=((-.1135, -.1745), 196.5, .084, (.80, .07, .08), False), orange=((-.0340, -.1510), 3.3, .139, (.90, .34, .05), False), maroon=((-.0130, -.1720), 274.0, .150, (.36, .05, .18), False),
             lilac=((.1080, -.2510), 217.0, .095, (.46, .30, .68), False))


def lying(xy, deg, length, z=R+.00005, down=0.):
    c, s, a = np.cos(np.radians(deg-90)), np.sin(np.radians(deg-90)), np.radians(down)
    m = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
    return dict(at=[*xy, z], quat=mat_quat(m).tolist())


def pencil(name, length, rgb, hexagonal=False, moves=True, **place):
    return dict(name=name, model=('drawing_pencil', dict(length=length, rgb=rgb, hexagonal=hexagonal)), **place, **(loose('wood', round(.036*length, 4)) if moves else {}))


things = [pencil(k, l, c, h, **(lying(p, a, l) if k != 'maroon' else lying(p, a, l, .01355, 7.55))) for k, (p, a, l, c, h) in FLOOR.items()]
things += [pencil(LOOSE.get(i, f'fixed_{i}'), l, c, moves=i in LOOSE, at=[groove(i), max(tip-l/2, l/2-.0912), SEAT]) for i, tip, l, c in IN]
file = SIMS/'pencils_in_tin/pencils_in_tin.npz'
scene = dict(
    title='Put all seven coloured pencils that lie on the floor into the free grooves of the open pencil tin, one in each groove', task='homer2_311_373', exposure=.6, physics=dict(iterations=12),
    objects=things+[
        dict(name='tin', model=('open_pencil_tin', dict(lower=False)), at=[0, 0, UP]),
        dict(name='tin_below', model=('open_pencil_tin', dict(lower=True)), at=[-.018, -.024, .0001]),
        dict(name='floor_things', model='floor_things', at=[0, 0, .0001]),
        dict(name='tiles', model='white_tiles', at=[-.255, -.025, 0], yaw=-41.4),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.6, y0=-2.6, y1=2.3, floor='white', back='white', left='white')), at=[0, 0, -.0203]),
    ],
    views=[dict(eye=(-.11, -.42, .52), target=(-.04, -.05, .0), fov=50), dict(eye=(.45, -.45, .40), target=(.0, -.05, .0), fov=45)],
)


def success(r):
    own = {**{k: v[2] for k, v in FLOOR.items()}, **{LOOSE[i]: l for i, _, l, _ in IN if i in LOOSE}}
    free = {i for i in range(24)}-{i for i, *_ in IN if i not in LOOSE}
    where = {}
    for k, l in own.items():
        m, p = r.frame(k)
        ends = np.array([p+m[:, 1]*s*(l/2-.004) for s in (-1, 1)])
        i = int(round(ends[:, 0].mean()/PITCH+11.5))
        ok = i in free and i not in where.values() and np.abs(ends[:, 0]-groove(i)).max() < .0022 and ends[:, 2].max() < SEAT+.0012 and np.abs(ends[:, 1]).max() < .092
        if ok:
            where[k] = i
    hand = r.points('hand')
    return dict(each_in_a_groove_of_its_own=len(where) == len(own), let_go=min(np.linalg.norm(hand-r.frame(k)[1], axis=1).min() for k in own) > .03, still=max(r.speed(k) for k in own) < .03,
                from_the_floor=sum(k in where for k in FLOOR), of_the_neighbours=sum(k in where for k in LOOSE.values()))
