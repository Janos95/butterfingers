"""Source: https://hd-epic.github.io/ (dataset) | 1563.6–1567.2 s | Licence: CC BY-NC 4.0

Turn a pancake over in a frying pan with a slotted spatula.
Recording: HD-EPIC (CC BY-NC 4.0, non-commercial), clip P06-20240510-090328, 1563.6 to 1567.2 s: spatula under the pancake, lifted, turned over with a turn of the hand.

STAND-INS:
- How stiff the pancake is was fitted by eye: E 400 kPa lets it droop about 2 cm where 75 mm hang free, as in the video. It does not stick and does not tear; its filling is painted on.
- The pan is fixed; in the video the other hand holds it.
- The spatula's handle ends 35 mm behind the jaws, 2 mm in front of the palm; a real one is about 5 cm longer. The jaws hold it where the hand does in the video. (Gripped 49 mm further back it turns 20 degrees in the jaws under the pancake.)
The pancake is a soft sheet: 331 nodes, 7 mm thick with an edge of 2.5 mm, 160 g, with another picture on each side (golden; onions and tomato).
Sizes from the video against the kitchen roll (230 to 240 mm high, so the pan's rim is 126 to 145 mm in radius; 130 taken): flat floor 100 mm, pancake 87.5 mm in radius, blade 100 x 82 mm with five slots.
Guesses: thickness and weight of the pancake, spatula 95 g, friction of food on the oiled pan .2, height of the wall 45 mm, bend of the spatula 30 degrees.
The spatula starts in the jaws: picking it up is not part of the task. The kitchen layout, the pattern on the splashback and the lighting are estimated from the head camera.

The path is ours, no faster than a player may move (.3 m/s, 160 degrees/s): under it until the blade's front edge is 57 mm past its middle, up 11.7 cm with the blade's front held 3 degrees high (the spatula sags 2 to 7 degrees in
the jaws under the load), 7 cm aside, a turn of 137 degrees about the handle while going the other way and up. The pancake slides off over the blade's side, stands on its lower edge, and falls onto its other side.
A flip is a throw: it turns over nearly every time, but lands up to 9 cm off the middle and then leans on the wall or over the rim. So the slanted long side of the blade comes in from the wall afterwards, first from outside over the rim,
then three times inside it, from directions 0, 30 and 50 degrees apart, and shoves it back until it lies flat; one that lies flat is hardly touched.
Checked on 28 Dec, 19:58: path passes, also with 10 s of rest at its stops. Whole path shifted by up to .02 mm: 13 of 16 pass, with six rests of 10 s 15 of 16 (without the sweeps 7 of 16 and fewer).
Everything 5 mm off: 1 of 4; 25 mm off 0 of 9; nothing 0 of 1; random moves over the pan 0 of 32.
Spatula pushed down on pan and stove with 20 and 60 N: at most 155 N between the jaws. No lost contact, overlap .3 mm.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import MU, SHEETS, loose

REST, BASE = .035, .005                                  # top of the burner's iron over the glass, thickness of the pan's floor
FLOOR = REST+.0003+BASE                                  # height of the pan's floor
RIM, FOOT, HIGH = .130, .100, .050                       # of the pan: rim, inner floor, height
R, T, EDGE = .0875, .0070, .0025                         # pancake: radius, thickness, that of its edge
E, NU = 400e3, .40                                       # Pa: in the video it reaches about 75 mm beyond the blade and droops there by no more than some 2 cm (160e3: folds down over the tip)
D = E*T**3/12/(1-NU**2)
SHEETS['pancake'] = dict(weight=950*T, along=E*T/(1-NU**2), across=E*T/(1-NU**2), both=NU*E*T/(1-NU**2), shear=E*T/2/(1+NU), lock=0., bend=(D, D), poisson=NU, slow=0., bends=.004, stuck=0.,
                         rub=(0., 0., 0.), grow=0., fold=0., half=T/2, core=.0027, firm=2000., side=1e8, mu=MU['food'], crease=0.)
SHEETS['pancake hem'] = dict(SHEETS['pancake'], half=EDGE/2, core=.0009)


def outline(a):
    return R*(1+.030*np.sin(2*a+.8)+.018*np.sin(5*a+2.)+.010*np.sin(11*a))


def cake(rings=10):
    """Net of the pancake: rings of 6, 12, 18 .. nodes, the last one along its uneven outline. Nodes (n x 2), triangles counter-clockwise."""
    p, tri, first = [(0., 0.)], [], lambda k: 1+3*k*(k-1)
    for k in range(1, rings+1):
        a = 2*np.pi*np.arange(6*k)/(6*k)
        p += list(zip(outline(a)*k/rings*np.cos(a), outline(a)*k/rings*np.sin(a)))
        out, inner = lambda j: first(k)+j % (6*k), lambda j: first(k-1)+j % (6*k-6) if k > 1 else 0
        for side in range(6):
            for j in range(k):
                o, i = side*k+j, side*(k-1)+j
                tri.append((inner(i), out(o), out(o+1)))
                if j < k-1:
                    tri.append((inner(i), out(o+1), inner(i+1)))
    return np.array(p), np.array(tri)


def face(filled):
    """Batter, toasted bubbles and diced topping drawn in the sheet's own millimetre coordinates."""
    from PIL import Image
    size = 512
    rng = np.random.default_rng(19 if filled else 61)
    y, x = (np.indices((size, size), dtype='f4')-size/2)*(184/size)
    radius = np.hypot(x, y)*R/outline(np.arctan2(y, x))

    def grain(n):
        a = rng.standard_normal((n, n), dtype='f4')
        return np.asarray(Image.fromarray(a).resize((size, size), Image.BICUBIC))

    def blend(a, b, weight):
        return a+(b-a)*np.clip(weight, 0, 1)[..., None]

    fine = grain(296)*.45+grain(123)*.65+grain(60)
    crumb = grain(23)+.45*grain(10)+.65*fine
    crust = (radius-78+2.3*crumb)/9
    toast = .37+.16*crumb+.43*crust.clip(0, 1)
    colour = blend(np.array([250, 191, 96]), np.array([189, 96, 21]), toast)
    colour = blend(colour, [116, 48, 13], 2.4*(toast-.69)+.18*fine)
    # Raised, pale rims around the little holes where steam escaped.
    warp = .48*fine
    for _ in range(560 if filled else 1150):
        cx, cy = rng.integers(16, size-16, 2)
        if radius[cy, cx] > 89:
            continue
        k = np.s_[cy-14:cy+15, cx-14:cx+15]
        r = .20+1.55*rng.random()**3
        d = np.hypot(x[k]-x[cy, cx], (y[k]-y[cy, cx])*rng.uniform(.7, 1.3))+.45*warp[k]-r
        edge = np.exp(-((d-.33)/.37)**2)
        colour[k] = blend(colour[k], [255, 239, 184], .34*edge)
        colour[k] = blend(colour[k], [106, 45, 12], (.22-d)*rng.uniform(.16, .85))

    if filled:
        # Small groups of tomato, red onion and herbs embedded in the browned side.
        centres = [(r*np.cos(a), r*np.sin(a)) for r, a in zip(63*np.sqrt(rng.random(30)), 6.28*rng.random(30))]
        for i in range(126):
            cx, cy = centres[i % len(centres)]
            cx, cy = np.clip(rng.normal([cx, cy], 9), -69, 69)
            if np.hypot(cx, cy) > 73:
                continue
            u, v = np.rint((np.array([cx, cy])/184+.5)*size).astype(int)
            k = np.s_[v-60:v+61, u-60:u+61]
            a = rng.uniform(0, 6.28)
            dx, dy = x[k]-cx, y[k]-cy
            p, q = dx*np.cos(a)-dy*np.sin(a), dx*np.sin(a)+dy*np.cos(a)
            veg = rng.choice(3, p=[.40, .44, .16])
            width = rng.uniform(4, 12) if veg != 2 else rng.uniform(2, 5)
            height = width*rng.uniform(.36, .96)
            d = ((abs(p/width)**3+abs(q/height)**3)**(1/3)-1)*height+warp[k]
            rgb = np.array([[225, 64, 17], [121, 45, 49], [67, 81, 26]])[veg]
            flesh = blend(rgb, [252, 168, 84], .45+.25*fine[k]-.25*np.cos(1.4*d))
            char = .24*crumb[k]+rng.uniform(-.31, .63)
            flesh = blend(flesh, [63, 23, 12], char)
            colour[k] = blend(colour[k], [129, 55, 11], .42-.23*d)
            colour[k] = blend(colour[k], flesh, .65-1.1*d)
    colour += (6*fine+5*grain(size))[..., None]
    return colour.clip(0, 255).astype(np.uint8)


NET = cake()
GOLDEN, FILLED = face(False), face(True)


def towards(azimuth, down, roll=0.):
    """The hand with its fingers `down` degrees below level, pointing to `azimuth`, its camera above the handle; roll: about the fingers, degrees."""
    a, d, q = np.radians([azimuth, down, roll])
    f = np.array([np.cos(a)*np.cos(d), np.sin(a)*np.cos(d), -np.sin(d)])
    x = np.array([np.sin(a), -np.cos(a), 0.])            # level
    y = np.cross(-f, x)
    return np.stack([x*np.cos(q)+y*np.sin(q), -x*np.sin(q)+y*np.cos(q), -f], 1)


PAN = .08                                                # with the pancake's .5 that is .2: food on oiled non-stick
LIES = -.010, .006
START = np.array([.235, -.125, .230]), towards(155, 32)
scene = dict(
    title='Turn the pancake in the frying pan over with the spatula, so that it lies flat in the pan again with its other side up, and take the spatula out from under it. Keep the spatula in the gripper', task='hdepic_P06-20240510-090328_1563', exposure=.55, holding=.020,
    objects=[
        dict(name='spatula', model='salad_turner', at=START[0].tolist(), quat=mat_quat(START[1]).tolist(), **loose('metal', .095)),
        dict(name='pan', model='salad_pan', at=[0, 0, REST+.0003], friction=PAN),
        dict(name='plate', model='salad_plate', at=[-.275, .0, 0]),
        dict(name='roll', model='salad_paper_roll', at=[-.345, .200, 0]),
        dict(name='kitchen', model='salad_gas_hob', at=[0, 0, 0]),
    ],
    sheets=[dict(name='pancake', stuff='pancake', net=NET, at=(*LIES, FLOOR+T/2+.0001), yaw=np.radians(20), faces=(GOLDEN, FILLED, .184), rough=.51)],
    views=[dict(eye=(.25, -.45, .50), target=(.02, .0, .05), fov=50), dict(eye=(-.35, -.40, .45), target=(.02, .0, .05), fov=50)],
)


def demo():
    from tools.run import SIMS
    return np.load(SIMS/'pancake_flip/pancake_flip.npz')['source_goals']


def success(r):
    c = r.sheet('pancake')
    x, tri = c.p, c.tri
    up = .5*np.cross(x[tri[:, 1]]-x[tri[:, 0]], x[tri[:, 2]]-x[tri[:, 0]])[:, 2].sum()/c.area          # 1: flat as it lay; -1: flat, other side up; a fold takes away twice what is folded over
    blade, mid = r.points('spatula'), x.mean(0)
    under = np.any((np.linalg.norm(blade[:, None, :2]-x[None, ::3, :2], axis=2).min(1) < .012) & (blade[:, 2] < x[:, 2].max()))
    hand, tool = r.states[:, r.e.hands[0], :3], r.states[:, r.index('spatula'), :3]
    return dict(other_side_up=up < 0, flat=abs(up) > .95 and np.ptp(x[:, 2]) < .012, in_pan=np.hypot(x[:, 0], x[:, 1]).max() < RIM and x[:, 2].min() < FLOOR+.006,
                spatula_out_from_under=not under, spatula_in_gripper=np.linalg.norm(hand-tool, axis=1).max() < .05, still=c.still() < .005, up=up, high_mm=1e3*np.ptp(x[:, 2]))
