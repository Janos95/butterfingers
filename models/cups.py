"""Cups, small spoons, stirrers and toothbrushes, and the places they were recorded in. Tabletops are at z = 0, the floor at GROUND."""
from math import cos, degrees, pi, radians, sin, tan

import numpy as np

from models import kit as K, textures as T
from models.room import GROUND, ceiling, lamps


def _walnut(path):
    """Brown lacquered boards with long dark streaks, grain along v."""
    n = 2048
    r = np.random.default_rng(4)
    y, x = np.mgrid[0:n, 0:n]
    col = x*7//n
    grain, streak = T._noise(n, n, (5, 260), 4), T._noise(n, n, (3, 46), 4)
    t = np.clip(.45*r.random(7)[col]+.9*(streak-.3)+.35*(grain-.5), 0, 1)
    rgb = T._mix([.62, .40, .20], [.36, .185, .07], t)*(.88+.24*grain)[..., None]
    line = np.minimum(x % (n/7), n/7-x % (n/7))
    return T._save(path, rgb*(.62+.38*np.clip(line/3, 0, 1))[..., None])


def _tiles(path, k=2):
    """Pale polished floor tiles, k by k in one image."""
    n = 1024
    y, x = np.mgrid[0:n, 0:n]
    r = np.random.default_rng(12).random((k, k))
    tone = r[y*k//n, x*k//n]
    rgb = T._mix([.70, .70, .67], [.77, .77, .74], np.clip(.5*tone+.5*T._noise(n, n, (9, 9), 4), 0, 1))
    h = n/k
    e = np.minimum(np.minimum(x % h, h-1-x % h), np.minimum(y % h, h-1-y % h))
    return T._save(path, T._mix([.47, .47, .45], rgb, np.clip((e-1.5)/2, 0, 1)))


@K.model
def clover_spoon(length=.128, stem=.0021, ball=.0041):
    """Steel coffee spoon along z; its brown glazed end, three little balls round a middle, reaches z = 0 and its bowl z = -length.
    It is thinnest along x; the bowl opens to +x."""
    steel, glaze = K.material('spoon_steel', (.80, .80, .79), .16, 1.), K.material('brown_glaze', (.23, .105, .055), .12)
    top = -.0125                                         # where the wire enters the middle of the clover
    keys = [(-top, .0011, stem, 0, 0), (.030, .0011, stem, 0, 0), (.060, .0010, stem*.95, 0, 0),
            (length-.034, .0011, stem*.95, 0, .0003), (length-.029, .0026, .0018, .0004, .0010),
            (length-.025, .0062, .0013, .0022, .0020), (length-.018, .0100, .0012, .0040, .0030),
            (length-.011, .0102, .0012, .0042, .0031), (length-.005, .0076, .0012, .0028, .0026),
            (length-.0015, .0040, .0011, .0010, .0018), (length, .0009, .0009, 0, .0014)]
    m, loops = 10, []
    for z, w, t, d, x in K.smooth(keys, 4):
        w, t = max(w, .0004), max(t, .0007)
        u = [-1+2*k/m for k in range(m+1)]
        shape = [(1-a*a)**.5 if w < .003 else 1-.75*a**4 for a in u]
        low = [(x-d*(1-a*a)-t/2*max(s, .12), w*a) for a, s in zip(u, shape)]
        high = [(x-d*(1-a*a)+t/2*max(s, .12), w*a) for a, s in zip(u, shape)]
        loops.append([(p, q, -z) for p, q in low+high[::-1]])
    spoon = K.loft('spoon', loops, steel)

    def pear(name, tip, r0, r1, reach):
        """A ball on a neck, from the middle outwards."""
        prof = K.smooth([(0, -.0030), (r0*.8, -.0022), (r0, 0), (r0*.86, reach*.42), (r1*.93, reach-r1*1.25),
                         (r1, reach-r1*.75), (r1*.72, reach-r1*.25), (0, reach)], 4)
        return K.move(K.revolve(name, [(max(a, 0) if 0 < i < len(prof)-1 else 0, b) for i, (a, b) in enumerate(prof)], glaze, 28),
                      (0, 0, -.0118), (tip, 0, 0))
    knob = pear('clover', 0, .0037, ball, .0118)
    for a in (118, -118):
        K.join(knob, pear('lobe', a, .0036, ball*1.04, .0098))
    return [K.join(spoon, knob)]


@K.model
def plain_cup(r=.0375, height=.073, wall=.0030, rgb=(.93, .93, .90), foot=.93):
    """Straight white cup with a small strap handle towards +x."""
    glaze = K.material('plain_glaze', rgb, .14)
    f = r*foot
    out = [(0, .0020), (f*.80, .0020), (f*.84, .0002), (f*.92, 0), (f*.985, .0030), (f+.0004, .0080), (r-.0004, height*.55),
           (r, height-.0030), (r-.0006, height-.0007), (r-wall/2, height)]
    inner = [(r-wall+.0004, height-.0007), (r-wall, height-.0030), (r-wall-.0002, height*.55), (f-wall, .0130),
             (f-wall-.0035, .0072), (f*.70, .0056), (0, .0055)]
    body = K.revolve('cup', K.smooth(out, 2)[:-1]+K.smooth(inner, 2), glaze, 80)
    ear = K.smooth([(r*.96, height*.82), (r+.010, height*.85), (r+.0200, height*.72), (r+.0205, height*.50), (r+.012, height*.31), (r*.955, height*.24)], 6)
    return [K.join(body, K.sweep('ear', [(x, 0, z) for x, z in ear], K.rounded_rect((-.0050, -.0024), (.0050, .0024), .0020, 3), glaze, (0, 1, 0)))]


@K.model
def mini_fridge(w=.375, d=.385, h=.495):
    """Small black refrigerator, its door on the -x side; the origin is under the middle of the side that faces -y."""
    black, gloss = K.material('fridge_black', (.032, .034, .038), .34), K.material('fridge_side', (.026, .028, .031), .16)
    dark = K.material('rubber', (.05, .05, .052), .8)
    x0, x1 = -w/2, w/2
    body = K.box('fridge_body', (x0+.052, 0, .012), (x1, d, h), black, .005, 3)
    K.paint(body, gloss, lambda c, n: n.y < -.9)
    door = K.box('fridge_door', (x0, -.004, .016), (x0+.0475, d+.004, h+.002), black, .010, 4)
    K.cut(door, K.box('grip', (x0-.01, d-.030, h*.42), (x0+.018, d+.02, h*.80), black, .004, 2))
    parts = [body, door, K.box('seal', (x0+.0478, .004, .022), (x0+.0517, d-.004, h-.004), dark)]
    parts += [K.box('hinge', (x0+.012, .002, h+.0022), (x0+.085, .026, h+.0065), black, .0015, 2),
              K.box('note', (x0+.055, d-.066, h+.0001), (x0+.103, d-.014, h+.0007), K.material('yellow_note', (.93, .86, .16), .8))]
    for i, (x, y) in enumerate(((x0+.075, .03), (x1-.03, .03), (x0+.075, d-.03), (x1-.03, d-.03))):
        parts.append(K.move(K.revolve(f'foot_{i}', [(0, 0), (.013, 0), (.014, .002), (.014, .0119), (0, .0119)], dark, 24), (x, y, 0)))
    return parts


@K.model
def walnut_table(x0=-.225, x1=.325, y0=.062, y1=.955, t=.018):
    """Narrow brown wooden table on black hairpin legs."""
    top, edge, iron = K.material('walnut', rough=.27, image=_walnut(K.TEX/'walnut.jpg')), K.material('walnut_edge', (.30, .17, .08), .5), K.material('hairpin', (.03, .03, .033), .4, .3)
    slab = K.box('table_top', (x0, y0, -t), (x1, y1, 0), edge, .0016, 2)
    K.fit_uv(K.paint(slab, top, lambda c, n: n.z > .9), (x0, y0), (x1, y0+.95))
    parts = [slab]
    for i, (x, y, sx, sy) in enumerate(((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1))):
        px, py = x+sx*.085, y+sy*.085
        fx, fy, z = px-sx*.045, py-sy*.045, GROUND+.0085
        for j, (a, b, c, d) in enumerate(((px+sx*.045, py-sy*.02, fx+sx*.007, fy-sy*.003), (px-sx*.02, py+sy*.045, fx-sx*.003, fy+sy*.007))):
            parts.append(K.sweep(f'hairpin_{i}{j}', [(a, b, -t-.0045), ((a+c)/2, (b+d)/2, (-t-.0045+z)/2), (c, d, z)], K.circle(.0050, 14), iron))
        parts += [K.box(f'hairpin_foot_{i}', (fx-.015, fy-.015, GROUND+.0002), (fx+.015, fy+.015, GROUND+.0084), iron, .003, 2),
                  K.box(f'plate_{i}', (px-.06, py-.06, -t-.0042), (px+.06, py+.06, -t-.0002), iron, .0008, 1)]
    return parts


@K.model
def bright_office(x0=-2.7, x1=2.9, y0=-2.6, y1=2.05, h=2.25):
    """White office with a pale tiled floor, a black skirting, a tall grey cabinet and a screen on a stand against the back wall."""
    wall = K.material('office_white', (.86, .865, .87), .8)
    floor = K.material('pale_tiles', rough=.18, image=_tiles(K.TEX/'pale_tiles.jpg'))
    black, grey = K.material('skirting_black', (.045, .047, .05), .45), K.material('cabinet_grey', (.66, .67, .69), .35, .3)
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, GROUND-.1), (x1+.2, y1+.2, GROUND), floor), 1.6),
             K.box('wall_back', (x0, y1, GROUND), (x1, y1+.2, h), wall), K.box('wall_left', (x0-.2, y0, GROUND), (x0, y1+.2, h), wall),
             K.box('wall_right', (x1, y0, GROUND), (x1+.2, y1+.2, h), wall), K.box('wall_front', (x0, y0-.2, GROUND), (x1, y0, h), wall),
             K.box('skirting_back', (x0+.0125, y1-.012, GROUND+.0002), (x1-.0125, y1-.0002, GROUND+.10), black, .002, 1),
             K.box('skirting_left', (x0+.0002, y0, GROUND+.0002), (x0+.012, y1-.0125, GROUND+.10), black, .002, 1),
             K.box('cabinet', (.40, y1-.52, GROUND+.02), (.98, y1-.0130, 1.02), grey, .006, 3),
             K.box('cabinet_foot', (.42, y1-.50, GROUND+.0002), (.96, y1-.02, GROUND+.0198), black),
             K.box('cabinet_handle', (.44, y1-.545, .05), (.46, y1-.5203, .55), grey, .004, 2)]
    return parts+[ceiling(x0, x1, y0, y1, h)]+lamps(((-1.0, .35), (1.1, .60), (.1, -1.2)), h)


@K.model
def screen_stand():
    """Black television on a wheeled stand, on z = 0, facing -y."""
    black, glass = K.material('stand_black', (.035, .036, .04), .45), K.material('screen_dark', (.02, .022, .026), .08)
    parts = [K.box('screen', (-.46, -.02, .92), (.46, .02, 1.46), black, .005, 2), K.box('panel', (-.445, -.0225, .935), (.445, -.0201, 1.445), glass),
             K.box('post', (-.045, .0205, .09), (.045, .070, 1.30), black, .006, 2), K.box('tray', (-.20, -.16, .60), (.20, .0200, .62), black, .004, 2)]
    for i, s in enumerate((-1, 1)):
        parts.append(K.move(K.box(f'beam_{i}', (-.022, -.33, .055), (.022, .33, .0898), black, .005, 2), (s*.17, 0, 0), (0, 0, s*22)))
        for j, y in enumerate((-.29, .29)):
            a = radians(s*22)
            parts.append(K.move(K.revolve(f'castor_{i}{j}', [(0, -.012), (.024, -.012), (.027, -.009), (.027, .009), (.024, .012), (0, .012)], black, 20),
                                (s*.17-y*sin(a), y*cos(a), .0275), (90, 0, 90)))
    parts.append(K.box('spine', (-.22, .012, .062), (.22, .052, .0895), black, .004, 2))
    return parts


@K.model
def floor_tape(length=.62, width=.048):
    """Black and yellow warning tape on the floor, along x."""
    n = 512
    im = np.zeros((64, n, 3), float)
    y, x = np.mgrid[0:64, 0:n]
    im[:] = np.where((((x+y) % 128) < 64)[..., None], [.90, .74, .10], [.05, .05, .055])
    T._save(K.TEX/'hazard.png', im)
    t = K.box('tape', (-length/2, -width/2, .0002), (length/2, width/2, .0012), K.material('hazard', rough=.5, image=K.TEX/'hazard.png'))
    return [K.fit_uv(t, (0, -width/2), (.40, width/2))]


@K.model
def paddle_spoon(length=.125, rgb=(.80, .62, .26), thick=.0024):
    """Small golden spoon along z, its round stem widens to a flat paddle; the handle ends at z = 0, the bowl at z = -length.
    It is thinnest along x; the bowl opens to +x."""
    gold = K.material('small_gold', rgb, .20, 1.)
    #        z      half width thickness depth  shift along x
    keys = [(0, .0012, thick*.8, 0, 0), (.0012, .0028, thick, 0, 0), (.005, .0040, thick, 0, 0), (.013, .0043, thick, 0, 0),
            (.024, .0034, thick, 0, 0), (.032, .0020, .0031, 0, 0), (.040, .0017, .0032, 0, 0),
            (length-.045, .0016, .0029, 0, 0),
            (length-.0295, .0017, .0023, 0, .0004), (length-.0265, .0042, .0016, .0006, .0012),
            (length-.0225, .0085, .0013, .0026, .0022), (length-.0150, .0112, .0012, .0044, .0032),
            (length-.0075, .0100, .0012, .0036, .0030), (length-.0025, .0058, .0011, .0014, .0020), (length, .0010, .0009, 0, .0012)]
    m, loops = 10, []
    for z, w, t, d, x in K.smooth(keys, 4):
        w, t = max(w, .0004), max(t, .0007)
        u = [-1+2*k/m for k in range(m+1)]
        low = [(x-d*(1-a*a)-t/2*(1-.6*a**4), w*a) for a in u]
        high = [(x-d*(1-a*a)+t/2*(1-.6*a**4), w*a) for a in u]
        loops.append([(p, q, -z) for p, q in low+high[::-1]])
    return [K.loft('spoon', loops, gold)]


@K.model
def small_glass(r=.0325, height=.078, foot=.024, wall=.0022, rgb=(.70, .64, .50)):
    """Little drinking glass with a heavy bottom. Clear glass shows what stands behind it, so it takes the colour of its table."""
    glass = K.material('small_glass', rgb, .05)
    lean = (r-foot)/height
    side = lambda z: foot+lean*z
    out = [(0, .0014), (foot-.0060, .0014), (foot-.0040, 0), (foot-.0014, .0002), (side(.003), .0030), (side(.020), .020),
           (side(.045), .045), (r-.0001, height-.002), (r-.0004, height-.0005), (r-wall/2, height)]
    inner = [(r-wall+.0004, height-.0005), (side(height-.002)-wall, height-.002), (side(.045)-wall, .045),
             (side(.020)-wall-.0002, .020), (side(.012)-wall-.0014, .0118), (foot-.0080, .0088), (0, .0084)]
    return [K.revolve('glass', K.smooth(out, 2)[:-1]+K.smooth(inner, 2), glass, 80)]


def _worn(path):
    """Worn grey concrete floor with a green tinge."""
    n = 1024
    t = .65*T._noise(n, n, (4, 4), 5)+.35*T._noise(n, n, (90, 90), 3)
    return T._save(path, T._mix([.43, .45, .425], [.60, .61, .585], t))


def _treads(path):
    """Dark red-brown stained wood, grain along u."""
    n = 512
    return T._save(path, T._mix([.13, .070, .050], [.30, .165, .115], .6*T._noise(n, n, (60, 4), 4)+.4*T._noise(n, n, (200, 9), 3)))


def _linen(path):
    """Plain white cloth with a faint weave."""
    n = 512
    y, x = np.mgrid[0:n, 0:n]
    weave = .5+.25*np.sin(x*pi/2)+.25*np.sin(y*pi/2)
    return T._save(path, T._mix([.74, .73, .77], [.80, .795, .83], .5*weave+.5*T._noise(n, n, (6, 6), 5)))


@K.model
def cloth_table(size=(.62, .58), drop=.20):
    """Small table under a white cloth that hangs over its edge and points down at the corners; the origin is its middle, on top."""
    (a, b), linen = (size[0]/2, size[1]/2), K.material('linen', rough=.92, image=_linen(K.TEX/'linen.jpg'))
    base = K.subdivide(K.rounded_rect((-a, -b), (a, b), .030, 6), .016)
    n, run, along, normal = len(base), 0., [], []
    for i, p in enumerate(base):
        q, s = base[i-1], base[(i+1) % n]
        l = ((s[0]-q[0])**2+(s[1]-q[1])**2)**.5
        normal.append(((s[1]-q[1])/l, -(s[0]-q[0])/l))
        along.append(run)
        run += ((s[0]-p[0])**2+(s[1]-p[1])**2)**.5
    corner = [max(0., 1-(((abs(p[0])-a)**2+(abs(p[1])-b)**2)**.5)/.13)**1.5 for p in base]
    loops = []

    def ring(z, out, inset=0.):
        d = max(0., -z-.004)/drop
        loops.append([(p[0]+q[0]*w, p[1]+q[1]*w, z*(1+.42*c) if z < -.004 else z)
                      for p, q, s, c in zip(base, normal, along,
                                            corner) for w in (out-inset+d*(.012+.040*c+.0085*sin(2*pi*13*s/run)+.004*sin(2*pi*5*s/run+1)),
                                            )])
    steps = [-.0050-(drop-.0050)*k/8 for k in range(9)]
    ring(-.0018, -.0010)
    for z in steps:
        ring(z, .0040, .0016)
    for z in steps[::-1]:
        ring(z, .0040)
    ring(-.0012, .0030)
    ring(0, .0002)
    white, steel = K.material('table_white', (.82, .82, .81), .5), K.material('leg_steel', (.33, .34, .35), .4, .6)
    parts = [K.box_uv(K.loft('cloth', loops, linen), .12), K.box('board', (-a+.004, -b+.004, -.026), (a-.004, b-.004, -.0019), white, .002, 2)]
    return parts+[K.box(f'leg_{i}{j}', (i*(a-.05)-.015, j*(b-.05)-.015, GROUND), (i*(a-.05)+.015, j*(b-.05)+.015, -.0261),
                        steel, .003, 2) for i in (-1, 1) for j in (-1, 1)]


@K.model
def enamel_mug(r=.039, foot=.031, height=.054, wall=.0020, band=.0085, outside=None, bead=0.):
    """Low white enamel mug, wider at the top, with a dark rim, a dark band round the foot or a coloured outside, and a white strap handle
    towards +x."""
    white, dark = K.material('enamel', (.90, .90, .87), .16), K.material('enamel_dark', (.035, .055, .075), .22)
    side = lambda z: foot+(r-foot)*z/height
    out = [(0, .0014), (foot-.0050, .0014), (foot-.0030, 0), (foot-.0008, .0006), (side(.003), .0030), (side(band), band),
           (side(.026), .026), (r-.0004, height-.0030), (r+.0006, height-.0016), (r+.0004, height-.0004),
           (r-wall/2, height)]
    inner = [(r-wall, height-.0006), (r-wall-.0002, height-.0030), (side(.026)-wall, .026), (side(.010)-wall, .010),
             (side(.005)-wall-.0020, .0050), (foot-.0090, .0036), (0, .0034)]
    if bead:                                             # the sheet is rolled outwards into a round rim of this radius
        c = r-wall+bead
        roll = [(c+bead*cos(q), height-bead+bead*sin(q)) for q in np.radians(np.arange(-105, 181, 19))]
        out = K.smooth(out[:7]+[(side(height-.0075), height-.0075), (side(height-2*bead-.0010), height-2*bead-.0010)], 3)+roll
        inner = K.smooth([(r-wall-.0001, height-2*bead-.0010)]+inner[2:], 3)
    else:                                                # the rim as it is: a curve through the long wall and these short steps folds over, and nothing touches a rim that is inside out
        out, inner = K.smooth(out[:7], 3)+out[7:], inner[:2]+K.smooth(inner[2:], 3)
    body = K.revolve('mug', out+inner, white, 88)
    ear = K.smooth([(side(.044)-.0006, .0440), (r+.010, .0455), (r+.0215, .0385), (r+.0225, .0270), (r+.012, .0150), (side(.0125)-.0004, .0125)], 6)
    K.join(body, K.sweep('ear', [(x, 0, z) for x, z in ear], K.rounded_rect((-.0055, -.0015), (.0055, .0015), .0013, 3), white, (0, 1, 0)))
    if outside:                                          # coloured outer side, white handle
        K.paint(body, K.material('enamel_colour', outside, .2), lambda c,
                n: abs(np.hypot(c.x, c.y)-side(c.z)) < .0012 and c.z > .0006 and n.x*c.x+n.y*c.y > 0)
        band = 0
    return [K.paint(body, dark, lambda c, n: c.z > height-.0018 or (c.z < band and np.hypot(c.x, c.y) > foot-.006))]


@K.model
def shell_chair(rgb=(.030, .050, .150)):
    """Moulded plastic chair on black steel legs, origin on the floor, facing -y."""
    blue, black = K.material('shell_blue', rgb, .42), K.material('chair_tube', (.05, .05, .055), .4, .5)
    path = K.smooth([(-.225, .425), (-.205, .447), (-.08, .438), (.09, .428), (.165, .452), (.198, .53), (.228, .68), (.248, .80), (.254, .835)], 6)
    loops, m, t = [], 16, .006
    for i, p in enumerate(path):
        s = i/(len(path)-1)
        q, o = path[max(i-1, 0)], path[min(i+1, len(path)-1)]
        dy, dz = o[0]-q[0], o[1]-q[1]
        l = (dy*dy+dz*dz)**.5
        ny, nz = -dz/l, dy/l                             # out of the sitting side
        half = .215-.030*max(0, abs(s-.52)*2-.72)/.28*(1.6 if s > .5 else 1)
        cup = .030*sin(pi*min(1, s*1.15))+.006
        row = lambda off: [(half*u, p[0]+ny*(cup*u*u*abs(u)+off), p[1]+nz*(cup*u*u*abs(u)+off)) for u in (-1+2*k/m for k in range(m+1))]
        loops.append(row(-t/2)+row(t/2)[::-1])
    parts = [K.loft('shell', loops, blue)]
    for s in (-1, 1):
        parts.append(K.sweep(f'leg_{s}', K.smooth([(s*.235, -.235, .0045), (s*.200, -.185, .385), (s*.180, -.13, .4155),
                (s*.180, .03, .4095), (s*.200, .10, .385), (s*.235, .25, .0045)], 6), K.circle(.0085, 12), black))
    parts.append(K.box('cross', (-.172, -.05, .395), (.172, -.03, .409), black, .003, 2))
    return parts


@K.model
def angle_rack(length=1.25, depth=.42, height=1.75, shelves=(.12, .60, 1.05, 1.50)):
    """White slotted-angle shelf with things on it; origin on the floor in the middle of its front, the shelf reaches to +y."""
    white, card = K.material('rack_white', (.86, .87, .87), .45), K.material('cardboard', (.52, .38, .24), .85)
    dark, green = K.material('kit_dark', (.045, .05, .055), .5), K.material('kit_green', (.04, .17, .09), .4)
    pink = K.material('kit_pink', (.72, .42, .46), .7)
    parts = []
    for i in (-1, 1):
        for y, s in ((0, 1), (depth, -1)):
            x = i*length/2
            post = K.extrude(f'post_{i}_{s}',
                             [(x, y), (x-i*.038, y), (x-i*.038, y+s*.002), (x-i*.002, y+s*.002), (x-i*.002, y+s*.038), (x, y+s*.038)],
                             0, height, white)
            parts.append(post)
    for k, z in enumerate(shelves):
        parts.append(K.box(f'shelf_{k}', (-length/2+.0025, .0025, z-.03), (length/2-.0025, depth-.0025, z), white, .002, 2))
    r = np.random.default_rng(7)
    for k, z in enumerate(shelves[:-1]):
        x = -length/2+.06
        for i in range(5):
            w, d, h = .11+.09*r.random(), .16+.12*r.random(), .10+.20*r.random()
            if x+w > length/2-.05:
                break
            parts.append(K.box(f'thing_{k}_{i}', (x, .06, z+.0003), (x+w, .06+d, z+h), (card, dark, white, green, pink)[int(r.integers(5))], .012, 3))
            x += w+.02+.05*r.random()
    return parts


@K.model
def cubby_shelf(cols=2, rows=4, size=(.36, .32, .30)):
    """Grey-brown open shelf of square compartments; origin on the floor in the middle of its back, it opens to -y."""
    wood = K.material('cubby_wood', (.27, .245, .22), .6)
    (w, d, h), t = size, .018
    W, H = cols*w+(cols+1)*t, rows*h+(rows+1)*t
    ob = K.box('shelf', (-W/2, -d, 0), (W/2, 0, H), wood)
    for i in range(cols):
        for k in range(rows):
            x, z = -W/2+t+i*(w+t), t+k*(h+t)
            K.cut(ob, K.box('hole', (x, -d-.1, z), (x+w, -.012, z+h), wood))
    paper = K.material('folder_white', (.84, .84, .83), .6)
    return [ob]+[K.box(f'folder_{i}', (-W/2+t+.02+.10*i, -d+.04, t+h+t+.0003), (-W/2+t+.105+.10*i, -.03, t+h+t+.23), paper, .002, 2) for i in range(3)]


@K.model
def stair_hall(x0=-3.3, x1=2.5, y0=-2.8, y1=5.3, h=2.7, stair=(-.65, 1.05), rise=3.55, pier=(-1.55, 2.55)):
    """White workshop hall with a worn concrete floor, a green painted strip along the far side, a pier, a brown staircase that goes up
    behind the far wall, white columns and black skirting."""
    wall, black = K.material('hall_wall', (.86, .875, .865), .85), K.material('skirting', (.045, .05, .05), .5)
    floor = K.material('worn_floor', rough=.33, image=_worn(K.TEX/'worn_floor.jpg'))
    paint, tread = K.material('green_floor', (.185, .275, .245), .25), K.material('stair_wood', rough=.45, image=_treads(K.TEX/'stair_wood.jpg'))
    G, a, b = GROUND, *stair
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, G-.1), (x1+.2, 1.95, G), floor), 1.9),
             K.box('floor_green', (x0-.2, 1.9502, G-.1), (x1+.2, y1+.2, G), paint),
             K.box('wall_left', (x0-.2, y0, G+.0001), (x0, y1+.2, h), wall), K.box('wall_right', (x1, y0, G+.0001), (x1+.2, y1+.2, h), wall),
             K.box('wall_front', (x0+.0001, y0-.2, G+.0001), (x1-.0001, y0, h), wall),
             K.box('wall_back', (x0+.0001, y1, G+.0001), (x1-.0001, y1+.2, h), wall),
             K.box('wall_stair', (b+.06, rise+.35, G+.0001), (x1-.0001, y1-.0001, h-.0001), wall),
             K.box('skirt_right', (x1-.012, y0+.02, G+.0001), (x1-.0001, rise+.34, G+.09), black),
             K.box('skirt_stair', (b+.062, rise+.338, G+.0001), (x1-.0125, rise+.3499, G+.09), black),
             K.box('pier', (pier[0]-.16, pier[1]-.16, G+.0001), (pier[0]+.16, pier[1]+.16, h-.0001), wall, .008, 2)]
    n, going, up = 10, .165, .17
    outline = [(rise, G+.0001)]
    for k in range(n):
        outline += [(rise+k*going, G+(k+1)*up), (rise+(k+1)*going, G+(k+1)*up)]
    steps = K.extrude('stairs', outline+[(rise+n*going, G+.0001)], a, b, tread, axes='yzx')
    parts.append(K.box_uv(steps, .8))
    for k in range(n):                                   # nosings catch the light
        parts.append(K.box(f'nose_{k}', (a+.005, rise+k*going-.014, G+(k+1)*up-.024), (b-.005, rise+k*going-.0002, G+(k+1)*up+.001), tread, .004, 2))
    for x in (b+.03,):
        parts.append(K.box('newel', (x-.028, rise-.10, G+.0001), (x+.028, rise-.03, G+1.05), tread, .006, 2))
        parts.append(K.sweep('rail', [(x, rise-.03, G+.98), (x, rise+n*going, G+.98+n*up)], K.rounded_rect((-.022, -.03), (.022, .03), .008, 3), tread))
        for j, z in enumerate((.36, .66)):
            parts.append(K.sweep(f'slat_{j}', [(x, rise-.03, G+z), (x, rise+n*going, G+z+n*up)], K.rounded_rect((-.012, -.02), (.012, .02), .004, 3), tread))
    column = [(0, 0), (.105, 0), (.105, .03), (.085, .04), (.085, .83), (.10, .845), (.10, .87), (0, .87)]
    for i, y in enumerate((2.35, 2.72, 3.10)):
        parts.append(K.move(K.revolve(f'column_{i}', column, wall, 40), (x1-.15, y, G+.0001)))
    return parts+[ceiling(x0, x1, y0, y1, h)]+lamps([(-1.7, -.6), (.8, -.6), (-1.7, 1.4), (.8, 1.4), (1.6, 3.2), (-2.4, 3.6)], h)


@K.model
def wire_table(r=.21, height=.46):
    """Small round white table on thin golden wire legs, standing on z = 0."""
    white, gold = K.material('table_white', (.82, .82, .81), .35), K.material('wire_gold', (.72, .55, .25), .28, 1.)
    parts = [K.extrude('top', K.circle(r, 96), height-.014, height, white, .003, 2)]
    ring = lambda q, z, s: K.revolve(s, [(q+.0035*cos(2*pi*k/12), z+.0035*sin(2*pi*k/12)) for k in range(12)], gold, 72)
    parts += [ring(r*.80, height-.0177, 'ring_top'), ring(r*.86, .0036, 'ring_foot')]
    for k in range(8):
        a, w = 2*pi*k/8, 2*pi/16
        foot, head = (r*.86*cos(a), r*.86*sin(a), .0036), (r*.80*cos(a+w), r*.80*sin(a+w), height-.0177)
        K.join(parts[2], K.sweep('wire', [foot, head], K.circle(.0030, 10), gold, (-sin(a), cos(a), 0)))
    K.join(parts[2], parts.pop(1))
    return parts


def _veined(path):
    """White stone print with short dark diagonal cracks."""
    n = 2048
    base = T._mix([.80, .795, .785], [.86, .855, .845], T._noise(n, n, (5, 5), 5))
    r = np.random.default_rng(21)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    for k in range(46):
        cx, cy, a, l, w = r.random()*n, r.random()*n, radians(52+14*r.random()), n*(.05+.11*r.random()), 2.5+4.5*r.random()
        u, v = (x-cx)*cos(a)-(y-cy)*sin(a), (x-cx)*sin(a)+(y-cy)*cos(a)
        near = (abs(u) < l) & (abs(v) < 60)
        wob = 9*np.sin(u[near]/31+k)+4*np.sin(u[near]/9+2*k)
        s = np.clip(1.6-abs(v[near]-wob)/w, 0, 1)*np.clip(1.3*(1-(u[near]/l)**2), 0, 1)*(.45+.55*np.sin(u[near]/47+3*k)**2)
        base[near] = base[near]*(1-.80*s[:, None])+np.array([.20, .17, .13])*.80*s[:, None]
    return T._save(path, base)


@K.model
def veined_table(size=(.67, .66), r=.045):
    """Square white table with a stone print and rounded corners on a white steel frame; the origin is its middle, on top."""
    a, b = size[0]/2, size[1]/2
    stone, edge = K.material('veined', rough=.30, image=_veined(K.TEX/'veined.jpg')), K.material('veined_edge', (.82, .815, .80), .4)
    top = K.extrude('top', K.rounded_rect((-a, -b), (a, b), r, 10), -.018, 0, edge, .002, 2)
    K.paint(top, stone, lambda c, n: n.z > .9)
    steel = K.material('frame_dark', (.07, .075, .08), .45, .3)
    parts = [K.box_uv(top, .75)]
    parts += [K.box(f'leg_{i}{j}', (i*(a-.06)-.016, j*(b-.06)-.016, GROUND), (i*(a-.06)+.016, j*(b-.06)+.016, -.0181),
                    steel, .003, 2) for i in (-1, 1) for j in (-1, 1)]
    return parts


@K.model
def star_stick(length=.232, rod=.0029, star=.0215, tube=.0021, rgb=(.62, .74, .10)):
    """Plastic drink stirrer along z: a little ball at z = -length, an open five-pointed star whose tip reaches z = 0. Its flat side faces x."""
    lime = K.material('lime_plastic', rgb, .22)
    c, inner = -star, star*.47                           # middle of the star, and its inner corners
    ring = []
    for k in range(10):
        q, a = (star-tube, inner)[k % 2], pi/2+pi*k/5
        ring.append((q*cos(a), c+q*sin(a)))
    def offset(d):
        out = []
        for k in range(10):
            p, q, s = np.array(ring[k-1]), np.array(ring[k]), np.array(ring[(k+1) % 10])
            u, v = (q-p)/np.linalg.norm(q-p), (s-q)/np.linalg.norm(s-q)
            n1, n2 = np.array([u[1], -u[0]]), np.array([v[1], -v[0]])
            m = (n1+n2)/(1+n1@n2)
            out.append(tuple(q+m*d))
        return out
    body = K.extrude('stick', offset(tube), -tube, tube, lime, tube*.45, 2, axes='yzx')
    K.cut(body, K.extrude('hole', offset(-tube), -.01, .01, lime, axes='yzx'))
    low = c-inner-tube*.15
    prof = K.smooth([(0, -length), (.0024, -length+.0006), (.0040, -length+.0036), (.0032, -length+.0070), (rod, -length+.0095)],
                    4)+[(rod, -length+.0095+k*(length+low-.0196)/24) for k in range(1, 25)]+[(rod*.52, low), (0, low+.0003)]
    return [K.join(body, K.revolve('rod', prof, lime, 28))]


@K.model
def glazed_hall(x0=-3.6, x1=2.3, y0=-2.8, y1=5.4, h=2.75, split=None, balcony='left'):
    """White hall with a dark green polished floor. The right wall is black-framed glass, a gallery with a black railing runs along
    the left wall or the back. In front of y = split the floor is worn concrete."""
    wall, black = K.material('hall_wall', (.86, .875, .865), .85), K.material('frame_black', (.040, .048, .05), .38)
    floor, sky = K.material('green_polished', rough=.16, image=_green(K.TEX/'green_polished.jpg')), K.material('window_day', (.72, .80, .78), .2, emit=.75)
    G = GROUND
    green = K.box_uv(K.box('floor', (x0-.2, y0-.2 if split is None else split, G-.1), (x1+.4, y1+.2, G), floor), 2.6)
    parts = [green, K.box('wall_left', (x0-.2, y0, G+.0001), (x0, y1+.2, h), wall),
             K.box('wall_front', (x0+.0001, y0-.2, G+.0001), (x1+.3999, y0, h), wall),
             K.box('wall_back', (x0+.0001, y1, G+.0001), (x1+.3999, y1+.2, h), wall),
             K.box('day', (x1+.10, y0+.001, G+.0001), (x1+.14, y1-.001, h-.0001), sky)]
    n = 6
    w = (y1-y0-.002)/n
    frame = K.box('glazing', (x1, y0+.001, G+.0001), (x1+.06, y1-.001, h-.0001), black)
    for k in range(n):
        for lo, hi in ((.08, .62), (.68, 2.22), (2.30, h-G-.10)):
            K.cut(frame, K.box('pane', (x1-.1, y0+.001+k*w+.04, G+lo), (x1+.2, y0+.001+(k+1)*w-.04, G+hi), black))
    parts.append(frame)
    if split is not None:
        parts.append(K.box_uv(K.box('floor_worn', (x0-.2, y0-.2, G-.1), (x1+.4, split-.0002, G),
                                    K.material('worn_floor', rough=.33, image=_worn(K.TEX/'worn_floor.jpg'))), 1.9))
    if balcony == 'back':
        e = y1-1.15
        parts.append(K.box('gallery', (x0+.0001, e, 1.42), (x1-.0001, y1-.0001, 1.64), wall))
        parts += [K.box(f'rail_{k}', (x0+.01, e+.03, z-.012), (x1-.01, e+.05, z+.012), black) for k, z in enumerate((1.78, 1.93, 2.08, 2.23, 2.42))]
        parts += [K.box(f'post_{k}', (x0+.2+k*(x1-x0-.4)/6, e+.005, 1.6401), (x0+.23+k*(x1-x0-.4)/6, e+.029, 2.46), black) for k in range(7)]
        parts += [K.box(f'pillar_{k}', (x-.12, e+.0002, G+.0001), (x+.12, e+.24, 1.4199), wall, .006, 2) for k, x in enumerate((-2.2, .1))]
    if balcony == 'left':
        e = x0+1.15
        parts.append(K.box('gallery', (x0+.0001, y0+.0001, 1.42), (e, y1-.0001, 1.64), wall))
        parts += [K.box(f'rail_{k}', (e-.05, y0+.01, z-.012), (e-.03, y1-.01, z+.012), black) for k, z in enumerate((1.78, 1.93, 2.08, 2.23, 2.42))]
        parts += [K.box(f'post_{k}', (e-.029, y0+.2+k*(y1-y0-.4)/7, 1.6401), (e-.005, y0+.23+k*(y1-y0-.4)/7, 2.46), black) for k in range(8)]
        parts += [K.box(f'pillar_{k}', (e-.24, y-.12, G+.0001), (e-.0002, y+.12, 1.4199), wall, .006, 2) for k, y in enumerate((-1.2, 1.6, 4.2))]
    disc = K.material('disc_lamp', (1., .985, .95), .5, emit=18.)
    for i, (x, y) in enumerate(((-1.4, -.8), (.9, -.8), (-1.4, 1.2), (.9, 1.2), (-1.4, 3.2), (.9, 3.2))):
        parts.append(K.move(K.revolve(f'lamp_{i}', [(0, h-.075), (.18, h-.075), (.185, h-.07), (.185, h-.01), (0, h-.01)], disc, 40), (x, y, 0)))
    return parts+[ceiling(x0, x1+.4, y0, y1, h)]


def _green(path):
    """Dark blue-green epoxy floor."""
    n = 1024
    return T._save(path, T._mix([.115, .175, .170], [.185, .255, .245], .7*T._noise(n, n, (4, 4), 5)+.3*T._noise(n, n, (120, 120), 2)))


@K.model
def white_bench(size=(1.40, .60)):
    """White worktable with black legs; the origin is its middle, on top."""
    a, b = size[0]/2, size[1]/2
    white, black = K.material('table_white', (.82, .82, .81), .35), K.material('frame_black', (.040, .048, .05), .38)
    return [K.box('top', (-a, -b, -.025), (a, b, 0), white, .003, 2)]+[K.box(f'leg_{i}{j}',
                  (i*(a-.04)-.018, j*(b-.04)-.018, GROUND), (i*(a-.04)+.018, j*(b-.04)+.018, -.0251), black, .003,
                  2) for i in (-1, 1) for j in (-1, 1)]


@K.model
def soft_table(half=(.265, .47), power=3.4):
    """White table with a softly rounded outline on four round legs; the origin is its middle, on top."""
    white = K.material('soft_white', (.84, .84, .85), .32)
    a, b = half
    parts = [K.extrude('top', K.oval(0, 0, a, b, b, power, 128), -.022, 0, white, .003, 3)]
    for i in (-1, 1):
        for j in (-1, 1):
            x, y = i*(a-.075), j*(b-.10)
            parts.append(K.sweep(f'leg_{i}{j}', [(x+i*.03, y+j*.03, GROUND+.0011), (x, y, -.0221)], K.circle(.017, 20), white))
    return parts


@K.model
def food_tray(size=(.125, .165, .045), rgb=(.80, .60, .47)):
    """Open plastic food container with rounded corners and a flat rim."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    plastic = K.material('tray_plastic', rgb, .3)
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), max(.030-d*.7, .006), 8)]
    loops = [ring(.0130, 0), ring(.0115, .0008), ring(.0058, h-.0025), ring(0, h-.0020), ring(0, h), ring(.0066, h),
             ring(.0074, h-.0014), ring(.0130, .0032), ring(.0150, .0018)]
    return [K.loft('tray', loops, plastic)]


def _wipes_label(path):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (1024, 600), (232, 238, 236))
    d = ImageDraw.Draw(im)
    f = lambda s: ImageFont.load_default(s)
    d.rounded_rectangle((250, 90, 860, 500), 50, fill=(244, 248, 247), outline=(196, 214, 208), width=5)
    d.text((300, 120), 'SOFT WIPES', font=f(86), fill=(40, 150, 122))
    d.text((300, 215), 'WITH ALOE   80 SHEETS', font=f(38), fill=(90, 120, 112))
    d.ellipse((330, 300, 470, 440), outline=(205, 60, 84), width=12)
    d.text((364, 330), '80', font=f(64), fill=(205, 60, 84))
    d.polygon([(0, 430), (190, 330), (230, 600), (0, 600)], fill=(96, 190, 160))
    d.polygon([(560, 600), (700, 470), (900, 600)], fill=(110, 200, 170))
    im.save(path)
    return path


@K.model
def wipes_pack(size=(.185, .105, .046)):
    """Soft pack of wet wipes with a lid and crimped ends, lying on z = 0."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    film, lid = K.material('wipes_film', rough=.28, image=_wipes_label(K.TEX/'wipes.png')), K.material('wipes_lid', (.90, .93, .92), .3)
    loops = []
    for k in range(21):
        u = -1+2*k/20
        t = max(1-abs(u)**5, 0)
        hh, w = .0016+(h-.0016)*t**.55, b*(.93+.07*t)
        z0 = (h*.42-.0008)*(1-t**.4)
        loops.append([(a*u, y*w/b, z0+z*hh/h) for y, z in K.rounded_rect((-b, 0), (b, h), h*.42, 7)])
    pack = K.fit_uv(K.loft('pack', loops, film), (-a, -b), (a, b))
    flap = K.extrude('lid', K.rounded_rect((-.042, -.028), (.042, .028), .014, 8), h+.0002, h+.0072, lid, .003, 3)
    return [pack, K.move(flap, (.012, 0, 0))]


@K.model
def toothbrush(length=.182, rgb=(.86, .60, .585), grip=.0042, tufts=(.93, .93, .91), waist=0.):
    """Toothbrush along z, its head up to z = 0, the butt at z = -length. The bristles point to -x; the handle is 2 grip thick along x
    where fingers hold it, below a round thumb rest 90 mm from the top."""
    pink, white = K.material('brush_body', rgb, .30), K.material('brush_tufts', tufts, .75)
    s = length/.182
    keys = [(0, .0008, .0016), (.0015, .0019, .0040), (.0060, .0023, .0058), (.0220, .0023, .0058), (.0290, .0024, .0036),
            (.0380, .0026, .0027), (.0600, .0028, .0029),
            (.0760, .0040, .0044), (.0875*s, .0056, .0062), (.0955*s, grip, .0052), (.1080*s, grip, .0054),
            (.1240*s, grip, .0056), (.1500*s, grip+.0006, .0058), (.1710*s, grip+.0002, .0050),
            (.1790*s, grip*.72, .0036), (.1820*s, .0009, .0010)]
    loops = [[(x, y, -z) for x, y in K.oval(0, 0, max(t, .0008), max(w, .001), max(w, .001), 2.5 if z < .033 else 4.5, 28)] for z, t, w in K.smooth(keys, 4)]
    n, z0, pitch = 8, -.0275, .00325
    outline = [(-.0005, z0)]
    for k in range(n):
        a = z0+k*pitch
        outline += [(-.0125, a+.0002), (-.0125, a+.0026), (-.0060, a+.0028), (-.0060, a+pitch)]
    outline = [(-.0005, z0)]+outline[1:-2]+[(-.0005, z0+n*pitch-.0004)]
    comb = K.extrude('tufts', outline, -.0049, .0049, white, axes='xzy')
    return [K.join(K.loft('brush', loops, pink), comb)]


@K.model
def tumbler_cup(r=.0365, foot=.0300, height=.115, wall=.0022, rgb=(.045, .16, .16), rough=.12):
    """Plain tapered plastic tumbler."""
    m = K.material('tumbler', rgb, rough)
    side = lambda z: foot+(r-foot)*z/height
    out = [(0, .0014), (foot-.0050, .0014), (foot-.0032, 0), (foot-.0010, .0005), (side(.0030), .0030), (side(.030), .030),
           (side(.075), .075), (r-.0001, height-.0020), (r-.0004, height-.0005), (r-wall/2, height)]
    inner = [(r-wall+.0004, height-.0005), (r-wall, height-.0020), (side(.075)-wall, .075), (side(.030)-wall, .030),
             (side(.008)-wall, .008), (foot-.0070, .0040), (0, .0038)]
    return [K.revolve('tumbler', K.smooth(out, 2)[:-1]+K.smooth(inner, 2), m, 80)]


@K.model
def oval_basin(half=(.25, .29), height=.78, depth=.135):
    """Free-standing white wash basin: an oval bowl on a tapered foot, standing on z = 0."""
    from models.bathroom import chrome
    glaze = K.material('basin_white', (.95, .955, .95), .08)
    a, b = half
    ring = lambda s, z, p=2.3: [(x, y, z) for x, y in K.oval(0, 0, a*s, b*s, b*s, p, 96)]
    outer = [(.46, 0), (.47, .012), (.42, .10), (.40, .34), (.46, height-.24), (.66, height-.17), (.88, height-.075),
             (.985, height-.020), (1., height-.006), (.994, height)]
    inner = [(.955, height), (.940, height-.008), (.86, height-.060), (.68, height-.110), (.40, height-depth+.006), (.12, height-depth)]
    body = K.loft('basin', [ring(s, z) for s, z in outer+inner], glaze)
    return [body, K.move(K.revolve('drain', [(0, 0), (.021, 0), (.022, .0015), (.018, .003), (.006, .0022), (0, .0022)], chrome(), 32),
                         (0, 0, height-depth+.0002))]


@K.model
def deck_basin(size=(.72, .45), tap=(-.01, .145), handle=(0, .082, .176, .0135, .0055), high=0.):
    """White washbasin with a wide ledge at the back and a black tap, on a black drawer unit; the ledge is at z = 0, the origin in the middle.
    handle: how far it is turned from the front towards -x (degrees), its reach from the tap's axis, the height of its end, half its width and half its thickness. high: a longer tap body."""
    from models.bathroom import chrome
    glaze, black = K.material('basin_white', (.95, .955, .95), .08), K.material('tap_black', (.028, .03, .033), .28)
    dark, frame = K.material('unit_dark', (.075, .08, .10), .4), K.material('frame_black', (.040, .048, .05), .38)
    a, b = size[0]/2, size[1]/2
    front = [(a*(1-2*k/24), -b-.030*(1-(1-2*k/24)**2)) for k in range(1, 24)]      # bowed towards the user
    top = K.extrude('basin', [(-a, b), (-a, -b)]+front[::-1]+[(a, -b), (a, b)], -.042, 0, glaze, .008, 4)
    lower = K.extrude('shell', K.rounded_rect((-a+.045, -b+.02), (a-.045, b-.125), .06, 8), -.135, -.030, glaze, .012, 4)
    K.join(top, lower)
    ring = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((-a+.055+d, -b+.030+d), (a-.055-d, b-.140-d), .055, 8)]
    K.cut(top, K.loft('bowl',
                      [ring(.052, -.122), ring(.040, -.120), ring(.028, -.112), ring(.016, -.080), ring(.004, -.012), ring(0, -.003), ring(-.004, .001)],
                      glaze))
    parts = [top, K.move(K.revolve('drain', [(0, 0), (.021, 0), (.022, .0015), (.018, .003), (.006, .0022), (0, .0022)], chrome(), 32),
                         (tap[0], -.035, -.1218))]
    x, y = tap
    parts.append(K.move(K.revolve('tap_body',
                                  [(0, .0002), (.0250, .0002), (.0250, .006), (.0200, .012), (.0185, .10), (.0190, .150+high), (0, .150+high)],
                                  black, 40), (x, y, 0)))
    parts.append(K.sweep('tap_spout',
                         K.smooth([(x, y-.0195, .122), (x, y-.055, .112), (x, y-.105, .088), (x, y-.120, .078)], 5),
                         K.rounded_rect((-.0125, -.009), (.0125, .009), .005, 4), black))
    turn, reach, top_z, w, t = handle
    c, s = cos(radians(turn)), sin(radians(turn))
    parts.append(K.sweep('tap_handle',
                         [(x-s*d, y-c*d, z) for d, z in ((-.012, .1625+high), (.030, .166+high), (reach, top_z))],
                         K.rounded_rect((-w, -t), (w, t), min(.004, .9*t), 4), black))
    parts.append(K.move(K.revolve('tap_cap', [(0, .1502+high), (.0165, .1502+high), (.0165, .158+high), (.012, .1625+high), (0, .1625+high)], black, 32),
                        (x, y, 0)))
    parts.append(K.box('unit', (-a+.06, -b+.035, -.34), (a-.06, b-.02, -.1352), dark, .003, 2))
    for i in (-1, 1):
        for j in (-1, 1):
            cx, cy = i*(a-.085), j*(b-.055)
            parts.append(K.box(f'leg_{i}{j}', (cx-.014, cy-.014, GROUND), (cx+.014, cy+.014, -.3402), frame, .002, 2))
    parts += [K.box(f'rung_{j}', (-a+.10, j*(b-.055)-.010, -.62), (a-.10, j*(b-.055)+.010, -.60), frame) for j in (-1, 1)]
    return parts


@K.model
def soft_brush(length=.190, neck=.0028, head=1.):
    """Toothbrush along z, head up to z = 0, butt at z = -length: white with lilac grips, a big oval head and pink bristles that point to -x.
    The neck is 2 neck wide along y. head: a longer and wider head, up to the neck."""
    white, lilac = K.material('brush_white', (.88, .87, .89), .3), K.material('brush_lilac', (.60, .47, .68), .5)
    pink = K.material('brush_pink', (.88, .36, .62), .7)
    keys = [(0, .0008, .0020), (.0015, .0024, .0045), (.0060, .0030, .0068), (.0140, .0031, .0075), (.0240, .0031, .0068),
            (.0320, .0030, .0046), (.0390, .0030, neck), (.0570, .0031, neck),
            (.0610, .0034, neck+.0004), (.0720, .0036, .0034), (.0900, .0044, .0046), (.1200, .0052, .0058),
            (.1550, .0050, .0060), (.1750, .0044, .0054), (.1860, .0030, .0038), (.1900, .0009, .0012)]
    keys = [(z*head, t, w if w == neck else w*head) if z < .04 else (z, t, w) for z, t, w in keys]
    s = length/.190
    body = K.loft('brush', [[(x, y, -z*s) for x, y in K.oval(0, 0, t, w, w, 3.5, 32)] for z, t, w in K.smooth(keys, 4)], white)
    n, z0, pitch = 8, -.0285*head, .0033*head
    outline = [(-.0010, z0)]
    for k in range(n):
        q = z0+k*pitch
        top = -.0140+.0016*abs(2*k/(n-1)-1)
        outline += [(top, q+.0002), (top, q+pitch-.0007), (-.0070, q+pitch-.0005), (-.0070, q+pitch)]
    comb = K.extrude('tufts', outline[:-2]+[(-.0010, z0+n*pitch-.0004)], -.0050*head, .0050*head, pink, axes='xzy')
    K.join(body, comb)
    return [K.paint(body, lilac, lambda c, m: (m.x > .75 and -.0290*head < c.z < -.0045*head and abs(c.y) < .0046*head) or c.z < -.0640*s)]


@K.model
def trigger_sprayer(rgb=(.10, .62, .70), lever=(.86, .22, .24), height=.165):
    """Small plastic spray bottle with a trigger; the nozzle points to -x."""
    body, red = K.material('sprayer_body', rgb, .25), K.material('sprayer_lever', lever, .35)
    z = height-.055
    parts = [K.revolve('bottle', [(0, .0014), (.0200, .0014), (.0225, 0), (.0250, .0015), (.0262, .006), (.0262, z*.45),
                                  (.0225, z*.70), (.0135, z*.93), (.0120, z), (0, z)], body, 56),
             K.revolve('collar', [(0, z+.0002), (.0135, z+.0002), (.0135, z+.014), (.0115, z+.016), (0, z+.016)], red, 40)]
    shell = [(.0095, z+.0162), (.0115, z+.030), (.0185, z+.043), (.0150, z+.0530), (-.0300, z+.0545), (-.0330, z+.0525),
             (-.0330, z+.0400), (-.0170, z+.0370), (-.0095, z+.0162)]
    parts.append(K.extrude('head', shell, -.0082, .0082, body, .0025, 3, axes='xzy'))
    parts.append(K.sweep('trigger',
                         K.smooth([(-.0215, 0, z+.0365), (-.0260, 0, z+.022), (-.0225, 0, z+.006), (-.0275, 0, z-.006)], 5),
                         K.rounded_rect((-.0050, -.0020), (.0050, .0020), .0015, 3), red, (0, 1, 0)))
    return parts


@K.model
def sink_cabinet(size=(.46, .52), height=.70):
    """Red-brown wooden cabinet with a white wash basin on it and a black tap; origin on the floor, it opens to -x."""
    a, b = size[0]/2, size[1]/2
    wood = K.material('red_wood', rough=.35, image=_mahogany(K.TEX/'mahogany.jpg'))
    glaze, black = K.material('basin_white', (.95, .955, .95), .08), K.material('tap_black', (.028, .03, .033), .28)
    parts = [K.box_uv(K.box('case', (-a+.015, -b+.012, .06), (a-.012, b-.012, height-.0501), wood, .003, 2), .6),
             K.box('plinth', (-a+.05, -b+.04, 0), (a-.03, b-.04, .0599), black)]
    parts += [K.box_uv(K.box(f'door_{j}', (-a-.004, (j-1)*(b-.014)+.002, .075), (-a+.0148, j*(b-.014)-.002, height-.065), wood, .003, 2), .6) for j in (0, 1)]
    top = K.extrude('top', K.rounded_rect((-a-.015, -b), (a, b), .020, 6), height-.05, height, glaze, .007, 3)
    K.cut(top, K.extrude('bowl', K.rounded_rect((-a+.04, -b+.05), (a-.12, b-.05), .05, 8), height-.036, height+.02, glaze))
    parts += [top, K.move(K.revolve('tap', [(0, .0002), (.021, .0002), (.021, .005), (.017, .010), (.017, .135), (0, .135)], black, 32), (a-.06, 0, height)),
              K.box('spout', (a-.17, -.011, height+.108), (a-.0772, .011, height+.126), black, .004, 2)]
    return parts


def _mahogany(path):
    n = 1024
    t = .6*T._noise(n, n, (60, 4), 4)+.4*T._noise(n, n, (8, 3), 4)
    return T._save(path, T._mix([.20, .055, .035], [.42, .14, .085], t))


@K.model
def tall_locker(size=(.62, .60, 1.10)):
    """Big black appliance with a grooved front towards -y and a white panel; origin on the floor."""
    x, y, z = size[0]/2, size[1]/2, size[2]
    body, gloss = K.material('locker_black', (.05, .055, .06), .4), K.material('fridge_side', (.026, .028, .031), .16)
    white = K.material('sprayer_white', (.88, .88, .87), .35)
    case = K.box('case', (-x, -y, .03), (x, y, z), body, .025, 4)
    parts = [case, K.box('foot', (-x+.04, -y+.04, 0), (x-.04, y-.04, .0299), gloss)]
    parts += [K.box(f'panel_{i}', (-x+.04, -y-.012, lo), (x-.04, -y-.0002, hi), gloss, .004,
                    2) for i, (lo, hi) in enumerate(((.08, .40), (.42, .74), (.76, z-.05)))]
    parts.append(K.box('lid', (-x+.05, -y+.05, z+.0002), (x-.05, y-.05, z+.018), white, .006, 3))
    return parts


@K.model
def blue_pump():
    """Round white lotion bottle with a small blue label on its -y side and a blue pump."""
    white, blue = K.material('lotion_white', (.88, .89, .90), .25), K.material('lotion_blue', (.05, .10, .52), .3)
    out = [(0, .0015), (.026, .0015), (.0285, 0), (.031, .002), (.031, .046), (.031, .068), (.031, .100), (.026, .116),
           (.0125, .124), (.0125, .130), (0, .130)]
    parts = [K.paint(K.revolve('bottle', out, white, 56), blue, lambda c, n: .046 < c.z < .068 and c.y < -.024),
             K.revolve('ring', [(0, .1302), (.0145, .1302), (.0145, .1440), (.0050, .1455), (.0050, .165), (0, .165)], blue, 32),
             K.move(K.extrude('top', K.rounded_rect((-.0085, -.042), (.0085, .0100), .0055, 5), 0, .0105, blue, .0025, 3), (0, 0, .1652))]
    return parts


@K.model
def office_chair():
    """Black swivel chair with a high mesh back and a head rest, origin on the floor, facing -y."""
    frame, net = K.material('chair_frame', (.045, .048, .052), .42), K.material('chair_net', (.075, .080, .085), .85)
    parts = [K.extrude('seat', K.rounded_rect((-.25, -.26), (.25, .23), .10, 8), .435, .500, net, .022, 4),
             K.box('tray', (-.12, -.12, .3902), (.12, .16, .4348), frame, .01, 2),
             K.revolve('post', [(0, .1402), (.030, .1402), (.030, .27), (.018, .2705), (.018, .3900), (0, .3900)], frame, 28),
             K.revolve('hub', [(0, .062), (.052, .062), (.050, .115), (.034, .1400), (0, .1400)], frame, 36)]
    for k in range(5):
        a = 2*pi*k/5+.3
        c, s = cos(a), sin(a)
        K.join(parts[3], K.sweep(f'arm_{k}', [(.03*c, .03*s, .098), (.20*c, .20*s, .084), (.315*c, .315*s, .070)],
                                 K.rounded_rect((-.018, -.012), (.018, .012), .005, 3), frame, (-s, c, 0)))
        parts.append(K.move(K.extrude(f'wheel_{k}', K.circle(.0275, 24), -.020, .020, frame, .005, 2, axes='xzy'),
                            (.300*c, .300*s, .0275), (0, 0, degrees(a))))
    row = [(.258, .53, .19), (.285, .62, .225), (.292, .76, .235), (.300, .90, .230), (.325, 1.02, .200), (.335, 1.06, .185)]
    loops = []
    for y, z, w in K.smooth(row, 5):
        u = [-1+k/8 for k in range(17)]
        loops.append([(w*a, y-.055*a*a-.012, z) for a in u]+[(w*a, y-.055*a*a+.012, z) for a in u[::-1]])
    parts.append(K.loft('back', loops, net))
    parts.append(K.sweep('spine',
                         K.smooth([(0, .1602, .412), (0, .29, .43), (0, .335, .55), (0, .345, .80), (0, .372, 1.02), (0, .385, 1.12)], 5),
                         K.rounded_rect((-.022, -.011), (.022, .011), .006, 3), frame))
    parts.append(K.move(K.extrude('head_rest', K.rounded_rect((-.145, -.055), (.145, .055), .04, 6), -.022, .022, net, .012, 3, axes='xzy'),
                        (0, .342, 1.17), (-8, 0, 0)))
    for i in (-1, 1):
        parts.append(K.sweep(f'rest_{i}',
                             K.smooth([(i*.2505, .02, .47), (i*.30, .02, .50), (i*.305, .01, .66), (i*.30, .0, .672)], 5),
                             K.rounded_rect((-.022, -.010), (.022, .010), .005, 3), frame, (0, 1, 0)))
        parts.append(K.box(f'pad_{i}', (i*.30-.036, -.14, .6825), (i*.30+.036, .11, .705), net, .009, 3))
    return parts


@K.model
def wire_chair(r=.30):
    """Golden wire lounge chair: a round dish of wires on two wire loops, origin on the floor, facing -y."""
    gold = K.material('chair_gold', (.66, .55, .20), .32, 1.)
    dish = lambda x, y: .40+.55*(x*x+y*y)+.42*max(0, y)**1.5+.10*y
    ring = [(r*cos(2*pi*k/64), r*sin(2*pi*k/64)) for k in range(65)]
    tube = K.circle(.0055, 10)
    parts = []
    def arc(name, pts, sec=tube):
        parts.append(K.sweep(name, pts, sec, gold, (0, 0, 1)))
    arc('rim_a', [(x, y, dish(x, y)) for x, y in ring[:33]])
    arc('rim_b', [(x, y, dish(x, y)) for x, y in ring[32:]])
    for k in range(-5, 6):
        q = k*r/6
        h = (r*r-q*q)**.5
        arc(f'along_{k}', [(q, h*(-1+j/8), dish(q, h*(-1+j/8))) for j in range(17)], K.circle(.0026, 8))
        arc(f'across_{k}', [(h*(-1+j/8), q, dish(h*(-1+j/8), q)+.0052) for j in range(17)], K.circle(.0026, 8))
    for i in (-1, 1):
        y0, y1 = -.20, .20
        loop = K.smooth([(i*.17, y0, dish(.17, y0)-.006), (i*.23, y0-.04, .02), (i*.235, y0, .0056), (i*.235, y1, .0056),
                         (i*.23, y1+.06, .02), (i*.17, y1, dish(.17, y1)-.006)], 6)
        parts.append(K.sweep(f'loop_{i}', [(x, y, max(z, .0056)) for x, y, z in loop], tube, gold))
    return parts


def _bloom(name, r, petals, tilt, at, petal, eye, core=.32):
    """One flower: a notched disc of petals with a round eye, facing up, then tilted (degrees about x and z) and moved."""
    n = petals*6
    ring = lambda s, z: [(s*r*(.70+.30*abs(cos(petals*pi*k/n))**.6)*cos(2*pi*k/n),
                          s*r*(.70+.30*abs(cos(petals*pi*k/n))**.6)*sin(2*pi*k/n), z) for k in range(n)]
    disc = K.loft(name, [ring(.30, -.0016), ring(.62, -.0006), ring(1., .0016+r*.12), ring(.98, .0030+r*.12), ring(.62, .0012), ring(.30, .0004)], petal)
    dome = K.revolve(name+'_eye', [(0, .0006), (r*core, .0006), (r*core*.92, .0030), (r*core*.5, .0050), (0, .0054)], eye, 18)
    return [K.move(o, at, tilt) for o in (disc, dome)]


@K.model
def flower_pot(r=.045, height=.075, blooms=11, bloom=.017, spread=.060, petal=(.45, .68, .86), eye=(.88, .84, .42),
               petals=9, pot=(.86, .84, .72), square=2.6):
    """Artificial flowers with leaves in a small ceramic pot."""
    g = np.random.default_rng(12)
    glaze, soil = K.material('flower_pot', pot, .35), K.material('soil', (.13, .09, .06), .95)
    green = [K.material(f'flower_leaf_{i}', c, .55) for i, c in enumerate(((.17, .40, .13), (.27, .52, .18), (.12, .31, .11)))]
    col, mid = K.material('petal', petal, .55), K.material('petal_eye', eye, .7)
    ring = lambda q, z: [(x, y, z) for x, y in K.oval(0, 0, q, q, q, square, 48)]
    parts = [K.loft('pot', [ring(r*.70, 0), ring(r*.80, .004), ring(r*.97, height*.45), ring(r, height*.80),
                            ring(r*.93, height), ring(r*.86, height-.002), ring(r*.88, height-.010),
                            ring(r*.2, height-.011)], glaze),
             K.loft('soil', [ring(r*.2, height-.0108), ring(r*.84, height-.0098), ring(r*.80, height-.006), ring(r*.2, height-.003)], soil)]
    top = []
    for k in range(blooms):
        q, a = spread*((k+.4)/blooms)**.5, 2.4*k+.5
        z = height+spread*(1.25-.75*(q/spread)**2)+.010*g.random()
        top.append((q*cos(a), q*sin(a), z))
        lean = 62*q/spread
        parts += _bloom(f'bloom_{k}', bloom*(.9+.2*g.random()), petals, (0, lean, degrees(a)), top[-1], col, mid)
        foot = (.35*r*cos(a), .35*r*sin(a), height-.004)
        parts.append(K.sweep(f'stem_{k}', K.smooth([foot,
                ((foot[0]+top[-1][0])/2, (foot[1]+top[-1][1])/2, (foot[2]+z)/2+.004),
                (top[-1][0]*.985, top[-1][1]*.985, z-.0024)], 4), K.circle(.0011, 6), green[2]))
    for k in range(3*blooms):
        a, up, out = 2.4*k+g.random(), .30+.60*g.random(), spread*(.75+.45*g.random())
        l = [(r*.15+out*t, height-.006+up*spread*1.3*(1.6*t-.85*t*t)) for t in (0, .35, .6, .85, 1.)]
        w = (.0012, .0030, .0105, .0085, .0012)
        s = [[(p*cos(a)-sin(a)*u*v, p*sin(a)+cos(a)*u*v, z+q*.0008) for u, q in ((-1, 0), (0, 1), (1, 0), (0, -1))] for (p, z), v in zip(l, w)]
        parts.append(K.loft(f'leaf_{k}', s, green[k % 3]))
    return parts


@K.model
def bent_straw(leg=.139, arm=.066, angle=44, r=.0038, turn=.007, rgb=(.66, .58, .82)):
    """Plastic drinking straw with a bend. The bend is at the origin, the leg hangs down along -z, the arm goes up and bends by `angle` degrees
    from +z towards +x. A solid rod with a deep hole in both ends, because walls under a millimetre do not work."""
    skin, a, hole, deep, t = K.material('straw_plastic', rgb, .3), radians(angle), r-.0011, .012, turn*tan(radians(angle)/2)
    way = [((0, 0, z), 0.) for z in np.linspace(-leg, -t, 16)[:-1]]                                  # places and slopes of the middle line
    way += [((turn-turn*cos(u), 0, -t+turn*sin(u)), u) for u in np.linspace(0, a, 9)]
    way += [((s*sin(a), 0, s*cos(a)), a) for s in np.linspace(t, arm, 8)[1:]]
    ring = lambda p, u, w, up=0.: [(p[0]+w*cos(k)*cos(u)+up*sin(u), w*sin(k),
                                    p[2]-w*cos(k)*sin(u)+up*cos(u)) for k in np.linspace(0, 2*pi, 20, endpoint=False)]
    (lo, _), (hi, _) = way[0], way[-1]
    rows = [ring(lo, 0, hole, deep), ring(lo, 0, hole, .0003), ring(lo, 0, hole+.0003), ring(lo, 0, r-.0003), ring(lo, 0, r, .0003)]
    rows += [ring(p, u, r) for p, u in way[1:-1]]
    rows += [ring(hi, a, r, -.0003), ring(hi, a, r-.0003), ring(hi, a, hole+.0003), ring(hi, a, hole, -.0003), ring(hi, a, hole, -deep)]
    return [K.loft('straw', rows, skin)]


@K.model
def two_tone_beaker(r=.0365, foot=.029, height=.086, wall=.0026, outside=(.90, .91, .91), inside=(.03, .22, .24)):
    """Glazed beaker without a handle, one colour outside and another inside; a rounded rim."""
    out, inn = K.material('beaker_out', outside, .18), K.material('beaker_in', inside, .15)
    side = lambda z, d: foot-d+(r-foot)*(z/height)**.8
    rows = [(0, .0014), (foot-.006, .0014), (foot-.0050, 0), (foot-.0022, 0),
            (foot-.0006, .0010)]+[(side(z, 0), z) for z in np.linspace(.004, height-.0020, 14)]
    rows += [(r-.0004, height-.0007), (r-wall/2, height),
             (r-wall+.0004, height-.0007)]+[(side(z, wall), z) for z in np.linspace(height-.0020, .010, 14)]+[(foot-wall-.0035, .0062),
             (0, .0055)]
    cup = K.revolve('beaker', rows, out, 72)
    return [K.paint(cup, inn, lambda c, n: c.z > .004 and n.x*c.x+n.y*c.y < 0 or c.z > .005 and c.xy.length < foot-.004)]


def _soft_checks(path, size, pitch, red=(178, 122, 134), white=(217, 220, 224)):
    """Woven check of rounded squares, some darker than others."""
    from PIL import Image
    k = 1600/size[0]
    w, h = 1600, round(size[1]*k)
    y, x = np.mgrid[0:h, 0:w]/(pitch*k)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = np.abs(x-i-.5)*2, np.abs(y-j-.5)*2
    tone = np.random.default_rng(3).random((64, 64))[j % 64, i % 64]
    inside = np.clip((1.02-(u**7+v**7)**(1/7))*pitch*k/4, 0, 1)*((i+j) % 2 == 0)
    weave = 1+.025*np.sin(x*pitch*k*1.6)*np.sin(y*pitch*k*1.6)
    a = np.array(white)*(1-inside[..., None])+np.array(red)*(.96+.08*tone[..., None])*inside[..., None]
    Image.fromarray(np.uint8(np.clip(a*weave[..., None], 0, 255))).save(path, quality=93)
    return path


@K.model
def rose_check_table(half=.28, drop=.13, pitch=.077):
    """Small square table under a white cloth with rounded pink checks; the origin is its middle, on top."""
    from models.room import laid_table
    parts = laid_table(-half, half, -half, half, drop)
    parts[0].data.materials[0] = K.material('rose_checks', rough=.9, image=_soft_checks(K.TEX/'rose_checks.jpg', (2*(half+drop), 2*(half+drop)), pitch))
    return parts


@K.model
def lobby_dustpan(width=.210, depth=.188, wall=.060, pole=.430, lean=.030, turn=138, grip=.0234, reach=.050, rgb=(.40, .70, .73)):
    """Dustpan with a standing pole and a grip across its top. The origin is on the floor under the middle of the front edge, the pan reaches
    back along +y. `lean` is how far the pole's top is off to +x, `turn` the direction the grip points in (degrees from +x), `reach` how far
    it goes beyond the pole."""
    teal, steel = K.material('dustpan', rgb, .35), K.material('dustpan_pole', (.52, .54, .56), .35, .7)
    w, t, r = width/2, .0030, .030
    outline = lambda d: [(-w+d, -d*40), (w-d, -d*40)]+[(w-r+(r-d)*cos(a), depth-r+(r-d)*sin(a)) for a in np.linspace(0,
                          pi/2, 9)]+[(-w+r+(r-d)*cos(a), depth-r+(r-d)*sin(a)) for a in np.linspace(pi/2, pi, 9)]
    pan = K.extrude('pan', outline(0), 0, wall, teal)
    K.cut(pan, K.extrude('hollow', outline(t), t, wall+.1, teal))
    K.cut(pan, K.extrude('slope',
                         [(-.02, .012), (depth*.45, .030), (depth*.80, wall-.001), (depth*.80, wall+.1), (-.02, wall+.1)],
                         -w-.01, w+.01, teal, axes='yzx'))
    K.cut(pan, K.extrude('lip', [(-.01, .0012), (.030, t+.0001), (.030, .02), (-.01, .02)], -w+t, w-t, teal, axes='yzx'))
    y, parts = depth-.018, [pan]
    parts.append(K.box('foot', (-.015, y-.0145, t-.0005), (.015, y+.0145, .050), teal, .003, 2))
    n = 20
    ring = lambda x, z, q: [(x+q*cos(a), y+q*sin(a), z) for a in np.linspace(0, 2*pi, n, endpoint=False)]
    low = .030
    parts.append(K.loft('pole', [ring(lean*(z-low)/(pole-low), z, .0068) for z in np.linspace(low, pole, 9)], steel))
    # The grip, built along x with the pole under x = 0, then turned.
    held = [K.box('socket', (-.015, -grip/2, pole-.062), (.017, grip/2, pole+.030), teal, .003, 3)]
    body = [(-.017, .0095, .012), (-.012, .0102, .0125), (.010, .0114, .0135), (.035, .0117, .0145), (.060, .0112, .0135),
            (.075, .0100, .0115), (.082, .0080, .0085), (.084, .0055, .0055)]
    held.append(K.loft('grip', [[(x if x < 0 else x*reach/.084, a*cos(k), pole+.031+x*.06+b*sin(k)) for k in np.linspace(0,
                                  2*pi, 28, endpoint=False)] for x, a, b in body], teal))
    arc = np.linspace(radians(150), radians(390), 15)
    held.append(K.extrude('hook',
                          [(.0110*cos(a), .0110*sin(a)) for a in arc]+[(.0082*cos(a), .0082*sin(a)) for a in arc[::-1]],
                          -.031, -.0165, teal, axes='yzx'))
    K.move(held[-1], (0, 0, pole+.030))
    parts += [K.move(p, (lean*(pole-.02-low)/(pole-low), y, 0), (0, 0, turn)) for p in held]
    parts.append(K.box('label', (-.018, .078, t), (.018, .122, t+.0006), K.material('dustpan_label', (.90, .92, .92), .5)))
    return parts


@K.model
def lying_clip(width=.068, upper=.068, span=.165, length=.057, open=40, neck=.060, end=.044, t=.0016):
    """Large steel bulldog clip lying on its side. Its mouth is along x at y = 0, two bars `span` long; the two handles reach back to -y, the lower
    one flat on z = 0, the upper one `open` degrees above it. They are `width` and `upper` wide at the shoulders,
    where the upper one's edges are rolled down."""
    steel, dark = K.material('clip_steel', (.66, .68, .70), .22, .9), K.material('clip_spring', (.10, .10, .105), .4, .7)
    e, L = end/2, length
    parts = []
    for i, (z, turn, wide) in enumerate(((0, 0, width), (.0088, -open, upper))):
        n, w = min(neck, wide-.004)/2, wide/2-.0035*i
        half = [(n, .0005), (n, -.013), (w-.002, -.018), (w, -.021), (w, -.029), (w-.0015, -.034), (w-.004, -.038), (e+.004, -.044), (e+.001, -L+.004), (e-.004, -L)]
        outline = [(-x, y) for x, y in half]+[(x, y) for x, y in half[::-1]]
        plate = K.extrude(f'handle_{i}', outline, 0, t, steel, .0004, 1)
        if i:                                            # its edges are rolled down at the shoulders
            lip = [(w-.0012, t-.0001), (w-.0002, t-.0001), (w+.0035, -.0035), (w+.0035, -.0060), (w+.0020, -.0060), (w-.0012, -.0010)]
            for q in (lip, [(-x, y) for x, y in lip[::-1]]):
                K.join(plate, K.extrude('lip', q, -.0300, -.0205, steel, axes='xzy'))
        K.cut(plate, K.move(K.extrude('hole', K.circle(.0042, 20), -.01, .01, steel), (0, -L+.014, 0)))
        parts.append(K.move(plate, (0, -.0036, z), (turn, 0, 0)))
        bar = K.box(f'bar_{i}', (-span/2, -.0040, 0), (span/2, .0040, .0060), steel, .0018, 3)
        parts.append(K.move(bar, (0, .0004, .0002+.0063*i)))
    parts.append(K.move(K.revolve('spring', [(0, 0), (.0042, 0)]+[(.0042-.0005*(k % 2), .046*k/30) for k in range(1, 30)]+[(.0042, .046), (0, .046)], dark, 20), (-.023, -.0175, .0066), (0, 90, 0)))
    return parts


@K.model
def wall_broom(length=.800, lean=19.4, r=.0098, width=.240, bristle=.046, rgb=(.88, .88, .86), hair=(.10, .10, .11), grip=.17):
    """Broom whose brush stands flat on z = 0 along x while its pole leans to +y by `lean` degrees. The origin is on the floor under the point
    where the pole's middle line meets it; `length` is measured along that line."""
    white, dark, grey = K.material('broom_white', rgb, .35), K.material('broom_hair', hair, .85), K.material('broom_cap', (.45, .46, .47), .5)
    w, a = width/2, radians(lean)
    back = bristle*tan(a)                                # the brush sits where the pole enters it
    block = K.extrude('block', K.rounded_rect((-w, back-.021), (w, back+.025), .018, 6), bristle, bristle+.024, white, .005, 3)
    hairs = K.loft('hair', [[(x*s, back+.002+(y-back-.002)*q, z) for x, y in K.rounded_rect((-w+.006, back-.017),
                              (w-.006, back+.021), .012, 5)] for z, s, q in ((0, 1.03, 1.12), (.002, 1.035,
                              1.15), (bristle+.0005, 1., 1.))], dark)
    top = length-grip
    rows = [(0, .054), (.0165, .054), (.0165, .070), (.0140, .100), (r, .1005)]+[(r, z) for z in np.linspace(.13, top-.0002, 14)]
    rows += [(r+.0014, top), (r+.0014, length-.030), (r+.0008, length-.028)]
    pole = K.revolve('pole', rows+[(r+.0008, length-.026), (0, length-.026)], white, 28)
    cap = K.revolve('cap', [(0, length-.0258), (r+.0016, length-.0258), (r+.0016, length-.008), (r-.002, length), (0, length)], grey, 28)
    hook = K.box('hook', (.004, -.0050, length-.013), (.030, .0050, length-.004), grey, .003, 2)
    label = [(r+.0014, top+.020), (r+.0017, top+.0203), (r+.0017, top+.0497), (r+.0014, top+.050)]
    ring = K.revolve('label', label+[(r-.001, top+.050), (r-.001, top+.020)], K.material('broom_label', (.80, .45, .42), .5), 28)
    return [block, hairs]+[K.move(p, rot=(-lean, 0, 0)) for p in (pole, cap, hook, ring)]


@K.model
def round_flask(r=.04515, base=.0395, neck=.0120, collar=.050, height=.0755, cap=.0145, rgb=(.76, .62, .66)):
    """Round bottle with a wooden stopper that widens upwards. The origin is the middle of the ball, the flat foot `base` below it."""
    glass, wood = K.material('flask_pink', rgb, .08), K.material('flask_wood', (.48, .35, .24), .55)
    foot, join = (r*r-base*base)**.5, (r*r-(neck+.004)**2)**.5
    rows = [(0, -base+.0012), (foot-.007, -base+.0012), (foot-.005, -base), (foot-.0008, -base)]
    for t in np.linspace(np.arcsin(-(base-.0006)/r), np.arcsin(join/r), 28):
        rows.append((r*cos(t), r*sin(t)))
    rows += [(neck+.0014, join+.0014), (neck, join+.0050), (neck, collar-.0002), (0, collar-.0002)]
    lid = [(0, collar), (neck+.0012, collar), (neck+.0020, collar+.0008), (cap, height-.0015), (cap-.0010, height), (.0070, height), (.0062, height-.0008), (.0058, height-.007), (0, height-.007)]
    return [K.revolve('flask', rows, glass, 48), K.revolve('stopper', lid, wood, 36)]


@K.model
def wide_rococo(scale=(1.5, 1.3, 1.0645)):
    """The rococo dresser of the furniture file, wider and deeper, with its drawers shut and fixed. Origin as there."""
    from models.furniture import rococo_dresser
    parts, _ = rococo_dresser()
    for p in parts:
        p.data.transform(K.Matrix.Diagonal((*scale, 1)))
    return parts


@K.model
def squeezed_clip(width=.068, span=.165, length=.057, thick=.0037, neck=.060, end=.044):
    """The clip of lying_clip while a hand squeezes its handles together, which opens its mouth. The handles lie in the plane z = 0 and reach from the
    mouth at y = 0 to -y; the two bars along x stand 5 mm apart."""
    steel, dark = K.material('clip_steel', (.66, .68, .70), .22, .9), K.material('clip_spring', (.10, .10, .105), .4, .7)
    n, w, e, L, h = neck/2, width/2, end/2, length, thick/2
    half = [(n, .0005), (n, -.013), (w-.002, -.019), (w, -.022), (w, -.037), (w-.002, -.040), (e+.004, -.044), (e+.001, -L+.004), (e-.004, -L)]
    outline = [(-x, y) for x, y in half]+[(x, y) for x, y in half[::-1]]
    parts = []
    for i, s in enumerate((-1, 1)):
        plate = K.extrude(f'handle_{i}', outline, min(0, s*h), max(0, s*h), steel, .0004, 1)
        K.cut(plate, K.move(K.extrude('hole', K.circle(.0042, 20), -.01, .01, steel), (0, -L+.014, 0)))
        parts += [plate, K.box(f'bar_{i}', (-span/2, -.0036, min(s*.0025, s*.0085)), (span/2, .0044, max(s*.0025, s*.0085)), steel, .0018, 3)]
        parts.append(K.box(f'web_{i}', (-neck/2+.002, -.0050, min(s*.0008, s*.0050)), (neck/2-.002, .0010, max(s*.0008, s*.0050)), steel, .0005, 1))
    parts.append(K.move(K.revolve('spring', [(0, 0), (.0042, 0)]+[(.0042-.0005*(k % 2), .046*k/30) for k in range(1, 30)]+[(.0042, .046), (0, .046)], dark, 20), (-.023, -.0125, 0), (0, 90, 0)))
    return parts


@K.model
def label_bottle(r=.0325, height=.215, cap=(.80, .10, .08), band=(.72, .09, .08)):
    """Clear drinking bottle, half full, with a red cap and a red and white label."""
    clear, water, red = K.material('bottle_clear', (.80, .84, .86), .12), K.material('bottle_label', band, .4), K.material('bottle_cap', cap, .4)
    white = K.material('bottle_white', (.92, .92, .91), .45)
    body = [(0, .0020), (r-.010, .0020), (r-.007, 0), (r-.002, .003), (r, .010), (r, height*.62), (r*.86, height*.72),
            (r*.55, height*.84), (.0135, height*.90), (.0135, height-.018), (0, height-.018)]
    ring = lambda name, a, b, m: K.revolve(name, [(r-.001, a), (r+.0004, a), (r+.0004, b), (r-.001, b)], m, 48)
    lid = K.revolve('cap', [(0, height-.0178), (.0150, height-.0178), (.0150, height-.001), (.0140, height), (0, height)], red, 32)
    return [K.revolve('bottle', body, clear, 48), ring('label_red', .030, .072, water), ring('label_white', .0725, .105, white), lid]


@K.model
def drawer_carton(size=(.27, .19, .085)):
    """Small white keepsake box with a drawer and a round pull at its front (-y)."""
    x, y, h = size[0]/2, size[1]/2, size[2]
    white, grey = K.material('keepsake', (.92, .92, .90), .5), K.material('keepsake_drawer', (.74, .75, .75), .5)
    pull = K.material('keepsake_pull', (.80, .80, .78), .3, .8)
    return [K.box('box', (-x, -y, 0), (x, y, h), white, .002, 2), K.box('drawer', (-x+.006, -y-.002, .006), (x-.006, -y-.0002, h-.012), grey, .0008, 1),
            K.move(K.revolve('pull', [(0, 0), (.003, 0), (.003, .006), (.007, .009), (.006, .014), (0, .015)], pull, 24), (0, -y-.0021, h*.45), (90, 0, 0))]
