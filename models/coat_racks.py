"""Racks and what hangs on them, for the hard tasks (hanger on a tree rack, umbrella on a coat rack)."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from engine.shells import CAP, cap_edge


def _pale_wood(path):
    """Pale, slightly yellow wood with fine grain along the picture's width."""
    n = 1024
    fine, broad = T._noise(n, n, (260, 3), 71), T._noise(n, n, (24, 2), 72)
    spots = np.clip((T._noise(n, n, (60, 22), 73)-.62)*3, 0, 1)
    t = np.clip(.55*fine+.45*broad, 0, 1)
    rgb = T._mix([.70, .61, .40], [.86, .79, .58], t)
    return T._save(path, rgb*(1-.22*spots[..., None]))


# height at the pole's axis, azimuth, rise (degrees), length from the axis; measured in the wrist video (the upper four, within 5 mm) and the head video (the lower four, 2 to 3 cm)
BRANCHES = ((1.617, -116, 32, .112), (1.476, 151, 38, .150), (1.379, 53, 29.5, .096), (1.265, -29, 27.7, .101),
            (1.075, 106, 28, .099), (.959, 20, 30, .095), (.809, -68, 28, .111), (.689, 200, 28, .111))


@K.model
def branch_rack(branches=BRANCHES, height=1.723, branch=.009, legs=(-140, -32, 97), spread=.245):
    """Coat rack of reddish wood like a small tree: a pole on three thin legs, straight round sticks as branches. Origin on the floor under the pole."""
    wood, pale = K.material('rack_wood', (.42, .17, .085), .38), K.material('rack_end', (.62, .36, .20), .5)
    r = lambda z: float(np.interp(z, (.03, .9, 1.27, height), (.0185, .0175, .0165, .0130)))
    zs = [.030+(height-.035)*k/40 for k in range(41)]
    pole = K.revolve('pole', [(0, .026), (.0145, .026)]+[(r(z), z) for z in zs]+[(r(height)*.75, height-.001), (0, height)], wood, 32)
    for i, (z, a, up, length) in enumerate(branches):
        a, up = radians(a), radians(up)
        d = np.array([cos(a)*cos(up), sin(a)*cos(up), sin(up)])
        n = max(2, round((length-.012)/.005))               # a ring every 5 mm where something can hang
        one = K.sweep(f'branch_{i}', [tuple(np.array([0, 0, z])+d*u) for u in [0, *np.linspace(.012, length-.001, n+1)]],
                      K.circle(branch, 20), wood, (-sin(a), cos(a), 0))
        end = K.sweep(f'end_{i}', [tuple(np.array([0, 0, z])+d*u) for u in (length-.0012, length)], K.circle(branch-.0009, 20), pale, (-sin(a), cos(a), 0))
        K.join(pole, K.join(one, end))
    for i, a in enumerate(legs):
        c, s = cos(radians(a)), sin(radians(a))
        path = [(c*x, s*x, z) for x, z in ((0, .056), (.06, .046), (spread-.05, .017), (spread, .0105))]
        K.join(pole, K.sweep(f'leg_{i}', path, K.rounded_rect((-.0105, -.0105), (.0105, .0105), .003, 2), wood, (-s, c, 0)))
    return [pole]


# the hanger's outline, seen from the front, from its middle to its end (mm; y = 0 is the lower corner in the middle), from wrist frame 72
UPPER = ((0, 40), (5, 39.6), (10, 38.7), (17, 36), (25, 31.5), (31, 26.5), (38, 20.5), (43, 14), (49, 5.5), (56, -3),
         (64.5, -11.5), (76, -20), (94, -30.5), (121, -44), (160, -63), (189, -78.5), (230, -98))
LOWER = ((0, 0), (11, -6.5), (20, -11.5), (31, -17), (43.5, -23.3), (57.5, -30.8), (77, -41), (105, -55), (147, -76), (204, -106), (216, -112))
HOOK = ((0, 34), (0, 41), (0, 52), (.5, 58), (3, 65), (9, 72.5), (15, 80), (18, 89), (16.5, 101), (9, 113), (-1, 120), (-12, 122), (-24, 118.5), (-34, 112))     # the wire's middle; its shape in the plane of the hanger


@K.model
def wide_hanger(thick=.012, forward=.014, bar=.0048, wire=.0018):
    """Wide wooden coat hanger, 46 cm, with a trouser bar and a steel hook that turns in the wood. x along it, y up when it hangs, z to its front.
    Origin: the lower corner in the middle, halfway through the wood. The ends bend 14 mm to the front."""
    f = K.TEX/'hanger_wood.jpg'
    if not f.exists():
        _pale_wood(f)
    wood, steel = K.material('hanger_wood', rough=.42, image=f), K.material('hanger_wire', (.70, .71, .72), .22, .9)
    up, low = np.array(UPPER)/1e3, np.array(LOWER)/1e3
    loops = []
    s = np.linspace(0, 1, 47)                               # a section every 5 mm
    for u in [*-s[:0:-1], *s]:
        a, side = abs(u), 1 if u >= 0 else -1
        x0 = a*low[-1, 0]
        x1 = x0+(up[-1, 0]-low[-1, 0])*max(0, (a-.70)/.30)**1.5                               # the end is cut across the limb
        y0, y1 = np.interp(x0, *low.T), np.interp(x1, *up.T)
        h, z = np.hypot(x1-x0, y1-y0), forward*(x0/low[-1, 0])**2
        n = 5                                               # points up the front, so the jaws find the faces too
        ring = [(-thick/2+.003, 0), (0, 0), (thick/2-.003, 0), (thick/2-.0009, .0009), (thick/2, .003),
                *[(thick/2, .003+(h-.007)*k/n) for k in range(1, n)], (thick/2, h-.004), (thick/2-.0012, h-.0012),
                (thick/2-.004, h), (0, h+.0002), (-thick/2+.004, h), (-thick/2+.0012, h-.0012), (-thick/2, h-.004),
                *[(-thick/2, h-.004-(h-.007)*k/n) for k in range(1, n)], (-thick/2, .003), (-thick/2+.0009, .0009)]
        loops.append([(side*(x0+(x1-x0)*v/h), y0+(y1-y0)*v/h, z+w) for w, v in ring])
    body = K.loft('wood', loops, wood)
    K.box_uv(body, .5)
    e = low[-1, 0]-.004
    rod = K.sweep('bar', [(x, -.1045, forward*.95) for x in np.linspace(-e, e, 9)], K.circle(bar, 14), wood, (0, 0, 1))
    K.box_uv(rod, .5)
    pin = .041
    path = [(p.x/1e3, p.y/1e3-pin, 0) for p in K.smooth([(x, y, 0) for x, y in HOOK], 3)]
    hook = K.sweep('hook', path, K.circle(wire, 10), steel, (0, 0, 1))
    ball = K.move(K.revolve('tip',
                            [(0, -.0025), *[(.0025*cos(radians(a)), .0025*sin(radians(a))) for a in (-60, -30, 0, 30, 60)], (0, .0025)],
                            steel, 12), path[-1])
    K.join(hook, ball)
    return [K.join(body, rod), hook], {'hook': K.hinged(hook, (0., pin, 0.), (-pi, pi), 0., axis=(0., 1., 0.))}


def _holed(path):
    """White steel with a row of slots, one repeat 50 mm."""
    n = 256
    y, x = (np.mgrid[0:n, 0:n]+.5)/n
    dark = ((np.abs(y-.5) < .10) & (np.abs(x-.30) < .07)) | ((np.abs(y-.5) < .10) & (np.abs(x-.70) < .07))
    return T._save(path, np.where(dark[..., None], [.20, .21, .22], [.86, .88, .88]))


@K.model
def slotted_shelf(length=1.60, depth=.50, height=1.86, decks=(.16, .72, 1.375), top=1.80):
    """White steel shelving for a store room: slotted posts, deep boards. Origin on the floor at the outer edge of its left front post; it reaches to +x and +y."""
    f = K.TEX/'slotted_steel.png'
    if not f.exists():
        _holed(f)
    slotted, white = K.material('slotted_steel', rough=.42, image=f), K.material('rack_steel', (.87, .88, .88), .38)
    board = K.material('rack_board', (.84, .87, .87), .45)
    parts = []
    for i, x in enumerate((0, length-.045)):
        for j, y in enumerate((0, depth-.045)):
            post = K.box(f'post_{i}{j}', (x, y, 0), (x+.045, y+.045, height), slotted, .002, 1)
            parts.append(K.box_uv(post, .05))
    for k, z in enumerate((*decks, top)):
        if k < len(decks):
            parts.append(K.box(f'board_{k}', (.0455, .0305, z-.012), (length-.0455, depth-.0305, z), board, .001, 1))
        for j, y in enumerate((0, depth-.030)):
            parts.append(K.box(f'beam_{k}{j}', (.0455, y, z-.055), (length-.0455, y+.030, z+.002), white, .003, 2))
    return parts


@K.model
def plank_step(size=(1.15, .62, .22), boards=4):
    """A low platform of brown boards, as it lies on a shop floor. Origin on the floor in its middle."""
    wood = K.material('planks', rough=.45, image=T.planks(K.TEX/'planks.jpg'))
    x, y, h = size
    w = y/boards
    parts = [K.box_uv(K.box('frame', (-x/2+.03, -y/2+.02, 0), (x/2-.03, y/2-.02, h-.0285), wood, .002, 1), 1.1)]
    return parts+[K.box_uv(K.box(f'plank_{i}', (-x/2, -y/2+i*w+.002, h-.028), (x/2, -y/2+(i+1)*w-.002, h), wood, .003, 2), 1.1+.1*i) for i in range(boards)]


@K.model
def coat_stand(first=(-145, -25, 95), second=(155, 35, -85), height=1.775, tube=.0065, ball=.0122, bare=2):
    """Black coat stand of bent steel tube: a middle pole on a round foot, and round it six bent pieces, each with an arm at its upper end, a hook at its lower end and a ball on both.
    The three `first` ones sit high (arm ends at 1.725 m, hooks at 1.345), the three `second` ones low (1.49, .955). The arm of second[bare] has lost its ball. Origin on the floor under the pole."""
    black, plate = K.material('stand_black', (.028, .030, .034), .28), K.material('stand_foot', (.05, .052, .055), .5)
    steel = K.material('stand_steel', (.74, .75, .76), .22, .9)
    prof = [(0, .020), (.0135, .020), *[(.0135, .020+(height-.050)*k/60) for k in range(1, 61)], (.0142, height-.029),
            (.0142, height-.020), (.0105, height-.008), (.0055, height-.001), (0, height)]
    pole = K.revolve('pole', prof, black, 28)
    foot = K.revolve('foot', [(0, 0), (.166, 0), (.170, .003), (.170, .010), (.166, .014), (.068, .0215), (0, .0215)], plate, 72)
    ring = K.revolve('ring', [(.0125, .0212), (.066, .0212), (.066, .0235), (.030, .0290), (.020, .0420), (.0125, .0420)], steel, 48)
    whole = K.join(K.join(pole, foot), ring)
    high = [(.180, 1.725), (.145, 1.713), (.090, 1.688), (.047, 1.643), (.026, 1.580), (.0205, 1.520), (.0205, 1.460),
            (.0205, 1.400), (.028, 1.357), (.052, 1.325), (.090, 1.314), (.125, 1.324), (.160, 1.345)]
    low = [(.235, 1.490), (.190, 1.483), (.130, 1.466), (.076, 1.424), (.036, 1.352), (.0215, 1.280), (.0205, 1.200),
           (.0205, 1.100), (.0205, 1.010), (.028, .967), (.052, .935), (.090, .924), (.125, .934), (.155, .955)]
    for name, shape, ways in (('high', high, first), ('low', low, second)):
        for i, a in enumerate(ways):
            c, s = cos(radians(a)), sin(radians(a))
            fine = K.smooth([(x, z, 0) for x, z in shape], 12)
            path, last = [], None
            for q in fine:                                  # a ring about every 5 mm where something can hang, wider apart along the pole
                if last is None or (q-last).length > (.0048 if q.x > .024 else .030):
                    path.append(q)
                    last = q
            path[-1] = fine[-1]
            one = K.sweep(f'{name}_{i}', [(c*q.x, s*q.x, q.y) for q in path], K.circle(tube, 16), black, (-s, c, 0))
            for end in ((path[0],) if not (name == 'low' and i == bare) else ())+(path[-1],):
                b = K.revolve('ball', [(0, -ball), *[(ball*cos(radians(k)), ball*sin(radians(k))) for k in range(-75, 90, 15)], (0, ball)], black, 24)
                K.join(one, K.move(b, (c*end.x, s*end.x, end.y)))
            K.join(whole, one)
    return [whole]


@K.model
def dark_umbrella(cloth=.250, mouth=.055):
    """Short black umbrella, closed but not wrapped, upright: grip with finger hollows and a pale round button on top, loose folds of cloth below. Origin where the hand takes it, 60 mm under the button.
    The cloth is stiff here; the real one gives way in the hand. The strap is not part of it (see the note in the sim)."""
    grip, button, fabric = K.material('umbrella_dark', (.10, .105, .115), .55), K.material('umbrella_button', (.72, .73, .74), .4), K.material('umbrella_black', (.035, .037, .045), .75)
    r = lambda z: .0210-.0045*max(0, (.022-z)/.022)+(0 if z < .052 else -.0060*((z-.052)/.010)**2)
    loops = []
    for z in np.linspace(.0005, .062, 26):
        dent = .0028*max(0, cos(2*pi*(z-.020)/.019)) if .010 < z < .050 else 0
        loops.append([((r(z)-dent*max(0, cos(a))**2)*cos(a), r(z)*sin(a), z) for a in (2*pi*k/48 for k in range(48))])
    handle = K.loft('grip', loops, grip)
    K.join(handle, K.move(K.extrude('button', K.circle(.0115, 32), 0, .0022, button, .0006, 2), (0, 0, .0615)))
    rows = [(-.0005, .0150, .05), (-.010, .0235, .10), (-.035, .0265, .13), (-.070, .0300, .18), (-.120, .0390, .22), (-.175, .0480, .24), (-.215, mouth, .22), (-cloth, mouth*.80, .20)]
    loops = []
    for z in np.linspace(rows[0][0], rows[-1][0], 45):
        w, f = (np.interp(-z, [-q[0] for q in rows], [q[k] for q in rows]) for k in (1, 2))
        loops.append([((w*(1+f*cos(8*a+z*22)+.35*f*cos(3*a+1+z*12)))*cos(a), (w*(1+f*cos(8*a+z*22)+.35*f*cos(3*a+1+z*12)))*sin(a), z) for a in (2*pi*n/96 for n in range(96))])
    return [handle, K.loft('cloth', loops[::-1], fabric)]


@K.model
def cap_brim(reach=.068, thick=.0028):
    """The stiff brim of a grey baseball cap, bent down at its sides; the crown is cloth (cap_crown in engine/shells.py), sewn to its inner edge. Origin: middle of the crown, height of its lower edge; x to the front."""
    grey, loops = K.material('cap_grey', (.27, .26, .26), .95), []
    for u in np.linspace(-1, 1, 25):
        t = u*CAP['side']
        inner = np.array([CAP['long']/2*cos(t)+.0008, CAP['wide']/2*sin(t)*1.005])
        tip = inner+np.array([reach*(1-abs(u)**2.6)+.003, 0])
        row = [inner, (inner*2+tip)/3, (inner+2*tip)/3, tip]
        loops.append([(*p, cap_edge(p[1])) for p in row]+[(*p, cap_edge(p[1])+thick) for p in row[::-1]])
    return [K.loft('brim', loops, grey)]
