"""Source: https://hd-epic.github.io/ (dataset) | 2577–2589 s | Licence: CC BY-NC 4.0

Bake a pizza on a round table oven: slide it off the peel onto the stone, lay the peel down, shut the lid, turn the timer on. Recording: HD-EPIC P03-20240217-192543, 2577 to 2589 s of the mp4 (Perrett and others 2025, CC BY-NC 4.0: non-commercial).

In the video, with the narrator's times: 2577 s the peel with the pizza is picked up, 2580.5 to 2583.8 s it is tilted over the stone, shaken and drawn back in short jerks while the pizza stays, 2584.5 s the empty peel is laid on the worktop,
2586 s the lid is shut by its grip, 2588.9 s the knob on the right of the hinge is turned clockwise. The pizza lies 9 mm beside the stone's middle.

Measured with the published camera poses (they fit the pictures if taken 2 frames later; rim clicks within 5 pixels of 1408): stone 310 mm (as this oven's data sheet says), its top 123 mm over the counter; pizza 260 mm; so 25 mm of
stone are free all round; peel 302 mm wide, handle's root 75 mm; which way the peel comes (20 degrees off the oven's handle), counter's edges, corner, pots.
Guessed: peel 330 mm long without its handle and 8 mm thick, handle 32 mm wide, dough 6 mm thick, lid .75 kg, all other weights and friction (peel .30, dough .50, stone 1.0), how far the timer turns.

Different from the film: the peel lies on the stone at the start, as at 2581 s: held by the end of its handle with .9 kg on it, it would turn in jaws of 40 N, so carrying it there is left out. The peel is laid down left of the oven, not beside the hob.
STAND-INS: the dough is a springy sheet of 25 kPa (engine/soft.py), a real one keeps a fold; its rim is heavier but no thicker, sauce is colour only; 5 pieces lie on it instead of about 25; the lid's floating hinge is a plain one; the other knob (heat) does not turn.
Around the oven the worktop lies 90 mm over the arm's foot.

Four steps that build on each other. Tilted too little or drawn slowly the pizza rides along with the peel and falls to the floor; tilted too much it slides over the stone's edge against the open lid: both are for good. The lid shuts over
a pizza that hangs over the stone's rim and hides it.
"""
import numpy as np

from engine.materials import SHEETS, hinge, loose

BASE, LIFT, HIGH, R = np.array([.40, -.38]), .09, .123, .155         # the arm in the oven's frame, and how far the worktop lies above its foot; top of the stone over the worktop; its radius
YAW = 180-np.degrees(np.arctan2(BASE[1], BASE[0]))
PEEL, ALONG = np.array([.085, .020]), 20.                # middle of the blade, where its handle points
THICK, DOUGH = .008, .0060                               # peel; dough
E, NU = 25e3, .45
D = E*DOUGH**3/12/(1-NU**2)
SHEETS['raw dough'] = dict(weight=920*DOUGH, along=E*DOUGH/(1-NU**2), across=E*DOUGH/(1-NU**2), both=NU*E*DOUGH/(1-NU**2), shear=E*DOUGH/2/(1+NU), lock=0., bend=(D, D), poisson=NU, slow=0., bends=.01, stuck=0.,
                           rub=(0., 0., 0.), grow=0., fold=0., half=DOUGH/2, core=DOUGH/2-.0005, firm=1500., side=1e8, mu=.50, crease=0.)
STEP, ROUND = .0163, .130


def disc():
    """Net of the pizza: rings of points, triangles between them; per triangle its colour, per node 1 on the rim."""
    k = round(ROUND/STEP)
    rings = [np.zeros((1, 2)), *(ROUND*i/k*np.column_stack([np.cos(t), np.sin(t)]) for i in range(1, k+1) for t in [np.arange(6*i)*np.pi/(3*i)])]
    first, tri = np.cumsum([0, *map(len, rings)]), []
    for i in range(1, k+1):
        n, o, u, v = 6*i, max(1, 6*i-6), 0, 0            # points on this ring and the one inside, and how far each has come
        while u < n or (i > 1 and v < o):
            a, b = first[i]+u % n, first[i-1]+v % o
            if i == 1 or v == o or (u < n and (u+1)/n <= (v+1)/o):
                tri.append((b, a, first[i]+(u+1) % n)); u += 1
            else:
                tri.append((b, a, first[i-1]+(v+1) % o)); v += 1
    p, tri = np.concatenate(rings), np.array(tri)
    m = p[tri].mean(1)
    t = np.arctan2(m[:, 1], m[:, 0])
    red = np.hypot(*m.T) < .092+.004*np.sin(5*t)+.003*np.sin(3*t+1)
    return p, tri, np.where(red[:, None], (.901, .13, .08), (.90, .80, .60)), (np.hypot(*p.T) > ROUND-1.5*STEP).astype(float)


FLAT, TRI, COLOUR, EDGE = disc()
PIECES = [('egg', .045, .030, 200), ('egg', .025, -.055, 330), ('egg', -.050, .018, 100), ('cube', .000, .000, 10), ('cheese', -.040, -.050, 60)]
# the film has about 25; more would be too many pairs of bodies for the engine (144)


def world(x, y, z=0.):
    a, p = np.radians(YAW), np.array([x, y])-BASE
    return [float(np.cos(a)*p[0]-np.sin(a)*p[1]), float(np.sin(a)*p[0]+np.cos(a)*p[1]), float(z+LIFT)]


def on_peel(x, y, z=0.):
    a = np.radians(ALONG)
    return world(PEEL[0]+np.cos(a)*x-np.sin(a)*y, PEEL[1]+np.sin(a)*x+np.cos(a)*y, HIGH+THICK+.0004+z)


WEIGHT = dict(egg=.012, cube=.004, leaf=.004, cheese=.005)
scene = dict(
    title='Bake the pizza: it lies whole on the round baking stone with everything that is on it, the lid of the red oven is shut, the empty wooden peel lies flat on the worktop, and the timer, the knob behind the lid on the right as seen from the front of the oven, is turned clockwise by a quarter turn or more', task='pizza_from_peel', exposure=.8,
    objects=[
        dict(name='peel', model='pizza_peel', at=world(*PEEL, HIGH+.0002), yaw=YAW+ALONG, **{**loose('wood', .45), 'friction': .30}),
        *(dict(name=f'{k}_{i}', model=('pizza_topping', dict(kind=k)), at=on_peel(-.012+x, y, DOUGH+.0005), yaw=float(a), **{**loose('food', WEIGHT[k]), 'friction': .6}) for i, (k, x, y, a) in enumerate(PIECES)),
        dict(name='oven', model='pizza_oven', at=world(0, 0, .0001), yaw=YAW, friction=1.,
             joints={'lid': hinge(.75, .34, 'plain', angle=104., mu=.4), 'timer': dict(mass=.02, friction=.03, damping=.002, mu=.6)}),
        dict(name='things', model='pizza_things', at=world(0, 0, .0001), yaw=YAW),
        dict(name='kitchen', model='pizza_kitchen', at=world(0, 0), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(x0=-.13, half=.13, ground=-.90+LIFT)), at=[0, 0, 0], yaw=YAW),
        dict(name='room', model='pipette_room', at=[0, 0, LIFT-.15]),
    ],
    sheets=[dict(name='pizza', stuff='raw dough', net=(FLAT, TRI), at=(0, 0, 0), start=np.array([on_peel(-.012+x, y, DOUGH/2+.0004) for x, y in FLAT]), loads=EDGE*.060/EDGE.sum(), rough=.7, colour=COLOUR)],
    views=[dict(eye=(.16, .66, .78), target=(.50, .06, .19), fov=54)],
)


def success(r):
    """The pizza flat on the stone, no rim over its edge; every piece still on it; lid down; peel flat on the worktop; timer turned."""
    c = np.array(world(0, 0))[:2]
    p, peel = r.sheet('pizza').p-[0, 0, LIFT], r.points('peel')
    out = np.linalg.norm(p[:, :2]-c, axis=1).max()
    m = p.mean(0)
    q = p[TRI]
    flat = .5*np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])[:, 2].sum()/(np.pi*ROUND**2)                # a fold takes away twice what is folded over
    pieces = [r.frame(f'{k}_{i}')[1] for i, (k, *_) in enumerate(PIECES)]
    lost = sum(np.linalg.norm(q[:2]-m[:2]) > .115 or not .004 < q[2]-LIFT-HIGH < .035 for q in pieces)
    turned, lid = -r.angle('oven/timer'), r.angle('oven/lid')          # degrees
    return dict(on_the_stone=out < R+.003 and HIGH-.002 < p[:, 2].min() and p[:, 2].max() < HIGH+.016, unfolded=flat > .93, nothing_lost=lost == 0, lid_shut=lid < 2,
                peel_on_the_worktop=r.tilt('peel') < 3 and abs(peel[:, 2].min()-LIFT) < .004 and r.speed('peel') < .01, timer_turned=turned > 75, still=1e3*np.linalg.norm(r.nodes[-1]-r.nodes[-51], axis=1).max() < 1,
                released=np.linalg.norm(peel-r.frame('hand')[1], axis=1).min() > .02, over_mm=1e3*(out-R), lost=int(lost), off_mm=1e3*np.linalg.norm(m[:2]-c), flat=flat, lid_deg=lid, timer_deg=turned)
