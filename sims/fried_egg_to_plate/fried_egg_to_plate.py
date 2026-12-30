"""Source: https://huggingface.co/datasets/CaryxAI/everyday-activities-ego-raw (dataset) | 148–159.5 s | Licence: CC BY 4.0

Take the fried egg out of the wok with the spatula and lay it on the plate. CaryX Everyday Ego sample (CC BY 4.0), clip EA1-0026, 148 to 159.5 s; phone on the head, one view only.

The spatula is in the hand from the start. The person pushes the blade under the egg against the wall of the wok, lets it drip, carries it to the clear plate and slips it off (a finger of the other hand helps; here
the blade has to be tipped or drawn away instead).

Sizes to about 7 %, by the raw egg beside the plate (45 mm): fried egg 110 x 93 mm, wok 330 mm across, blade 95 x 75 mm, strap 15 mm wide, handle 120 mm, plate 200 mm. Guesses: how deep the wok is (95 mm), the angle
between blade and strap (42 degrees), all weights.

THE EGG is a sheet of engine/soft.py, 3.5 mm thick, 47 g, bent and stretched like boiled white of egg (35 kPa: gels of egg white have 20 to 60). STAND-IN: its yolk weighs 17 g but is no thicker than the white, the egg cannot
tear, does not stick, and the oil is only a low friction (egg on wok .11, on the blade .22).
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import SHEETS

E, NU, THICK = 35e3, .45, .0035
D = E*THICK**3/12/(1-NU**2)
SHEETS['fried egg'] = dict(weight=1040*THICK, along=E*THICK/(1-NU**2), across=E*THICK/(1-NU**2), both=NU*E*THICK/(1-NU**2), shear=E*THICK/2/(1+NU), lock=0., bend=(D, D), poisson=NU, slow=0., bends=.002, stuck=0.,
                           rub=(0., 0., 0.), grow=0., fold=0., half=THICK/2, core=.00135, firm=1500., side=1e8, mu=.20, crease=0.)
WOK, R, UP = np.array([.50, .15]), .1908, .100           # as in models/fried_egg.py
PLATE = np.array([.50, -.200])
LIES, BOARD = np.array([.004, .018]), .008               # the egg's middle beside the wok's; the board's thickness
STEP = .0065


def egg():
    """Net of the egg: a triangular lattice cut along a ragged outline. Nodes (n x 2), triangles, which triangles are yolk, which nodes."""
    a = lambda t: .0505+.0045*np.cos(2*(t-.35))+.0022*np.sin(3*t+.6)+.0013*np.cos(7*t+1.)+.0008*np.sin(11*t)
    n = 12
    i, j = np.meshgrid(np.arange(-n, n+1), np.arange(-n, n+1), indexing='ij')
    p = np.stack([STEP*(i+j/2), STEP*j*np.sqrt(3)/2], -1).reshape(-1, 2)
    ok = np.hypot(*p.T) < a(np.arctan2(p[:, 1], p[:, 0]))
    k = np.arange(len(p)).reshape(i.shape)
    tri = np.concatenate([np.stack([k[:-1, :-1], k[1:, :-1], k[:-1, 1:]], -1).reshape(-1, 3), np.stack([k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 3)])
    tri = tri[ok[tri].all(1)]
    used = np.unique(tri)
    new = np.full(len(p), -1)
    new[used] = np.arange(len(used))
    p, tri = p[used], new[tri]
    yolk = lambda q: np.hypot(q[:, 0]-.008, q[:, 1]+.006) < .0185
    return p, tri, yolk(p[tri].mean(1)), yolk(p)


FLAT, TRI, YELLOW, HEAVY = egg()


def on_wok(q, lift):
    """Places on the wok's inside, `lift` above it, for flat ones seen from its middle."""
    d = np.hypot(*q.T)+1e-12
    a, r = d/R, R-lift
    return np.column_stack([WOK+q*(r*np.sin(a)/d)[:, None], UP+R-r*np.cos(a)])


GRIP = np.array([.075+.160*np.cos(np.radians(42)), 0, .0022+.160*np.sin(np.radians(42))])         # where the hand holds the spatula, in its own frame
TURN = np.array([[0, 1., 0], [-1., 0, 0], [0, 0, 1.]])    # the blade points to +y, level
NOSE = np.array([WOK[0], WOK[1]-.01, UP+.115])            # middle of its front edge at the start

scene = dict(
    title='Lay the fried egg from the wok flat on the clear glass plate, yolk up, with the spatula, and end with the spatula clear of the egg',
    task='fried_egg_to_plate', exposure=1.0, holding=.0221,
    objects=[
        dict(name='spatula', model='steel_spatula', at=NOSE.tolist(), quat=mat_quat(TURN).tolist(), mass=.115, friction=.25, roll=.0005),
        dict(name='wok', model='wok', at=[*WOK, .0001], yaw=-90., mass=1.3, friction=.06, roll=.0005),
        dict(name='stove', model='flat_stove', at=[*WOK, 0], yaw=180.),
        dict(name='plate', model='clear_plate', at=[*PLATE, BOARD+.0001], mass=.33, friction=.3, roll=.0005),
        dict(name='board', model='grey_board', at=[*PLATE, 0], yaw=0.),
        dict(name='counter', model='fried_counter', at=[0, 0, 0]),
        dict(name='room', model=('piggy_room', dict(ground=-.9)), at=[0, 0, 0]),
    ],
    sheets=[dict(name='egg', stuff='fried egg', net=(FLAT, TRI), at=(0, 0, 0), start=on_wok(FLAT+LIES, THICK/2+.0002), loads=HEAVY*.017/HEAVY.sum(), rough=.35,
                 colour=np.where(YELLOW[:, None], (.93, .72, .28), (.93, .93, .88)))],
    views=[dict(eye=(1.15, -.05, .75), target=(.50, .0, .10), fov=45), dict(eye=(.95, -.35, .50), target=(.50, .05, .12), fov=45)],
)
REST = STEP**2*3**.5/4*len(TRI)         # the flat egg's area


def success(r):
    x = r.sheet('egg').p
    q = r.local(x, 'plate')
    up = .5*np.cross(x[TRI[:, 1]]-x[TRI[:, 0]], x[TRI[:, 2]]-x[TRI[:, 0]])[:, 2].sum()/REST       # 1: flat with the yolk up; a fold takes away twice what is folded over; -1: upside down
    far = np.linalg.norm(r.points('spatula')[None]-x[:, None], axis=2).min()
    # (28 Dec) pressed hard by the spatula the plate can be driven into the board or thrown out below the worktop: such a run never counts, not even when all lies well again at the end
    sound = r.track('plate')[:, 2].min() > BOARD-.003 and r.track('wok')[:, 2].min() > -.003 and r.track('spatula')[:, 2].min() > 0 and r.points('spatula')[:, 2].min() > -.002 and x[:, 2].min() > BOARD
    return dict(nothing_sunk_in=bool(sound), on_plate=bool((np.hypot(q[:, 0], q[:, 1]) < .103).all() and (q[:, 2] > 0).all() and (q[:, 2] < .035).all()), flat_yolk_up=up > .80, spatula_away=far > .03,
                still=max(r.speed('spatula', .2), r.speed('plate')) < .25 and r.speed('plate') < .03, plate_stands=r.tilt('plate') < 5, wok_stands=r.tilt('wok') < 25, flat=up,
                farthest_mm=1e3*np.hypot(q[:, 0], q[:, 1]).max(), spatula_mm=1e3*far)
