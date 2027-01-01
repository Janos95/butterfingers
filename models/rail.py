"""Things of DROID's RAIL lab, episodes 80edfcb1: a small steel pot with its lid, a wooden box with a red drawer, a walnut desk, a toy kitchen. Heights of rooms are those of the recordings: z = 0 is where the arm stands."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import Heap, _weave


def _walnut(path):
    n = 1536
    long, fine = T._noise(n, n, (150, 4), 31), T._noise(n, n, (420, 9), 32)
    return T._save(path, T._mix([.200, .130, .085], [.355, .252, .175], np.clip(.55*long+.45*fine, 0, 1)))


def _pale_wood(path):
    n = 1024
    long, fine = T._noise(n, n, (60, 3), 33), T._noise(n, n, (260, 7), 34)
    return T._save(path, T._mix([.80, .68, .46], [.88, .78, .57], np.clip(.6*long+.4*fine, 0, 1)))


def _floor(path):
    n = 1024
    return T._save(path, T._mix([.60, .61, .60], [.72, .73, .72], np.clip(.6*T._noise(n, n, (12, 12), 35)+.4*T._noise(n, n, (160, 160), 36), 0, 1)))


def steel(rough=.16):
    return K.material('pot_steel', (.74, .74, .735), rough, .92)


@K.model
def small_pot(r=.0495, height=.0280, wall=.0012, n=96):
    """Small steel pan, 99 mm wide and 28 mm high, with a wire handle at both ends of its x axis (145 mm over all). Stands on z = 0. n: points round it, as in small_lid."""
    mat, b = steel(), r-.0025
    line = [(0, .0012), (b-.006, .0012), (b-.0045, 0), (b-.002, .0004), (b-.0004, .0022), (b, .0050)]
    line += [(b, z) for z in np.linspace(.009, height-.0062, 3)]+[(b+.0008, height-.0040), (r-.0004, height-.0018),
            (r, height-.0009), (r-.0004, height-.0002), (r-.0011, height), (r-.0018, height-.0006)]
    line += [(b+.0008-wall-.0002, height-.0044),
             (b-wall, height-.0066)]+[(b-wall, z) for z in np.linspace(height-.010, .008, 3)]+[(b-wall-.0008, .0048),
             (b-wall-.0030, .0028), (b-wall-.006, .0024), (.030, .0024), (0, .0024)]
    pot = K.revolve('pot', line, mat, n)
    for s in (-1, 1):
        way = [(s*(b-.0004), -.0135, .0185), (s*(r+.007), -.0140, .0185), (s*(r+.0125), -.0125, .0188),
               (s*(r+.0165), -.0060, .0192), (s*(r+.0218), -.0040, .0195), (s*(r+.0218), .0040, .0195),
               (s*(r+.0165), .0060, .0192),
               (s*(r+.0125), .0125, .0188), (s*(r+.007), .0140, .0185), (s*(b-.0004), .0135, .0185)]
        K.join(pot, K.sweep(f'handle_{s}', K.smooth(way, 3), K.circle(.00135, 10), mat, (0, 0, 1)))
    pot.name = 'pot'
    return [pot]


@K.model
def small_lid(r=.0489, knob=.0087, tall=.0138, n=96):
    """Lid of small_pot, a pressed steel sheet 98 mm wide: a rolled edge that all but touches the table, a groove that sits inside the pot, a flat middle with a steel knob, 17 mm
    wide and nearly straight, its cap 15 mm above the table (edge and cap triangulated in two recordings). z = 0 is the lowest edge of the groove.
    The knob is right as it is, though most recordings hold it at a greater jaw width: in three wrist pictures it is 16 to 17.3 mm wide (scaled by the lid's edge, corrected for its height),
    and the same knob reads 17.5 to 20.7 mm in fourteen recordings (0.8 mm when shut on nothing). Do not widen it to match one of them.
    n: points round it; 48 where the solver runs out of contacts."""
    mat, s = steel(.10), .0405                               # radius of the groove
    top = [(0, .0016), (.0100, .0016), (.0172, .0016), (.0186, .0014), (.024, .0012), (.031, .0012), (.0375, .0012),
           (s-.0014, .0012), (s-.0002, .0014), (s+.0014, .0030), (.0440, .0038), (.0458, .0041), (r-.0014, .0038),
           (r-.0003, .0028), (r, .0018)]
    under = [(r-.0003, .0010), (r-.0010, .0007), (r-.0017, .0010), (r-.0024, .0022), (.0444, .0028), (s+.0024, .0018),
             (s+.0010, .0004), (s, 0), (s-.0020, .0001), (.0370, .0002), (.031, .0002), (.024, .0002), (.0184, .0004),
             (.0165, .0004), (0, .0004)]
    lid = K.revolve('lid', top+under, mat, n)
    z, k = .0016, knob
    line = [(0, z-.0004), (k*.99, z-.0004), (k, z+.0004), (k*.985, z+.0022), (k*.95, z+.0045), (k*.95, z+.0065),
            (k*.98, z+.0085), (k, z+.0100), (k, z+.0114), (k*.94, z+tall-.0012), (k*.72, z+tall-.0004),
            (k*.35, z+tall-.0001), (0, z+tall)]
    return [K.join(lid, K.revolve('knob', line, mat, 40))]



@K.model
def green_cloths(outline, mid, h=.040, seed=3, pads=(), folds=5, blue=False):
    """A green or blue microfibre cloth thrown on a table, as a stiff lump; pads: black sewn tabs as (x, y, z, length, yaw)."""
    green = K.material('blue_cloth', rough=.95, image=_weave(K.TEX/'blue_cloth.jpg', [.42, .78, .84], [.28, .64, .72], 8)) if blue else K.material('green_cloth', rough=.95, image=_weave(K.TEX/'green_cloth.jpg', [.36, .78, .30], [.25, .62, .21], 7))
    parts = [Heap(outline, mid, h, seed, folds).mesh('cloth', green)]
    for i, (x, y, z, l, yaw) in enumerate(pads):
        parts.append(K.move(K.box(f'tab_{i}', (-l/2, -.007, 0), (l/2, .007, .005), K.material('tab_black', (.03, .03, .032), .7), .002, 2), (x, y, z), (0, 0, yaw)))
    return parts


@K.model
def walnut_desk(size=(.400, .605), ground=-.729, shelf=(.405, .655, .1365)):
    """Student desk with a walnut top on black legs, z = 0 is its top and the origin its corner towards the arm's right; behind it a second, higher board.
    shelf: where that board begins and ends along x, and the height of its top."""
    top, black = K.material('walnut', rough=.42, image=_walnut(K.TEX/'walnut.jpg')), K.material('desk_black', (.025, .025, .028), .45)
    a, b = size
    t = .016

    def board(name, x0, x1, z):
        ob = K.extrude(name, K.rounded_rect((x0, 0), (x1, b), .025, 8), z-t, z, top, .0015, 2)
        K.box_uv(ob, .62)
        for d in ob.data.uv_layers['UVMap'].data:
            d.uv = d.uv[1], d.uv[0]
        return ob
    parts = [board('top', 0, a, 0), board('shelf', shelf[0], shelf[1], shelf[2])]
    for i, y in enumerate((-.0262, b+.0002)):
        parts += [K.move(K.box(f'post_{i}', (-.014, 0, 0), (.014, .026, shelf[2]-ground+.02), black, .002, 1), (a+.018, y, ground)),
                  K.box(f'foot_{i}', (.03, y, ground), (shelf[1]-.02, y+.026, ground+.024), black, .002, 1),
                  K.box(f'arm_{i}', (.06, y, -t-.030), (a+.0038, y+.026, -t-.0002), black, .002, 1)]
    parts.append(K.box('brace', (a-.06, .0004, -t-.026), (a-.04, b-.0004, -t-.004), black, .001, 1))
    return parts


@K.model
def rail_stand(edge=.352, y0=-.335, y1=.42, top=-.0305, ground=-.842, clamps=(-.108, .150)):
    """The arm's black table with a perforated plate, on which the arm is bolted at z = 0, and two long black clamps with orange handles."""
    lack, plate = K.material('stand_black', (.030, .032, .036), .38), K.material('breadboard', (.016, .016, .018), .45)
    hole = K.material('hole', (.004, .004, .004), .9)
    orange, black = K.material('clamp_orange', (.80, .13, .02), .45), K.material('clamp_black', (.02, .02, .022), .5)
    parts = [K.extrude('table', K.rounded_rect((-.45, y0), (edge, y1), .055, 8), top-.030, top, lack, .003, 2),
             K.box('plate', (-.30, -.17, top+.0001), (.262, .24, -.0006), plate, .002, 2)]
    for i in range(8):
        for j in range(14):
            x, y = .135+.016*i, -.150+.028*j
            if (i+j) % 2:
                parts.append(K.move(K.revolve(f'hole_{i}_{j}', [(0, 0), (.0032, 0), (.0032, .0004), (0, .0004)], hole, 10), (x, y, -.0005)))
    for i, y in enumerate(clamps):
        parts += [K.box(f'clamp_{i}', (.262, y-.012, .0004), (edge+.022, y+.012, .022), black, .004, 2),
                  K.box(f'grip_{i}', (.200, y-.011, .0002), (.2615, y+.011, .020), orange, .005, 2)]
    parts += [K.box(f'leg_{i}', (x, y, ground), (x+.05, y+.05, top-.0302), lack, .003,
                    1) for i, (x, y) in enumerate(((-.40, y0+.08), (.20, y0+.08), (-.40, y1-.13), (.20, y1-.13)))]
    return parts


@K.model
def rail_lab(ground=-.842, h=1.95):
    """The room: pale floor, a window front far ahead, a concrete pillar, a white table full of lab things before it, dark shelves at the left, grey swivel chairs. Measured only roughly."""
    floor = K.material('lab_floor', rough=.35, image=_floor(K.TEX/'lab_floor.jpg'))
    white, dark = K.material('lab_wall', (.70, .71, .72), .8), K.material('lab_dark', (.045, .045, .052), .7)
    sky = K.material('window_bright', (.80, .92, 1.), .3, emit=2.0)
    pillar, frame = K.material('pillar', (.42, .40, .37), .85), K.material('window_frame', (.16, .17, .19), .5)
    lamp = K.material('panel_light', (1., .98, .95), .5, emit=8.)
    top, grey = K.material('laminate_white', (.86, .875, .90), .32), K.material('chair_grey', (.42, .43, .45), .8)
    seat = K.material('chair_seat', (.34, .345, .355), .85)
    x0, x1, y0, y1 = -2.4, 5.2, -4.6, 4.2
    parts = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor, 1.6, 0),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white),
             K.box('wall_back', (x0-.1, y0-.1, ground), (x0, y1+.1, h), white),
             K.box('wall_right', (x0, y0-.1, ground), (x1+.1, y0, h), dark),
             K.box('wall_left', (x0, y1, ground), (x1+.1, y1+.1, h), dark),
             K.box('wall_far', (x1, y0, ground), (x1+.1, y1, h), dark)]
    for i in range(6):
        y = y0+.35+1.35*i
        parts.append(K.box(f'window_{i}', (x1-.02, y, .02), (x1-.0002, y+1.20, 1.75), sky))
        parts.append(K.box(f'sill_{i}', (x1-.05, y+1.2002, ground), (x1-.0002, y+1.3498, h-.0002), frame))
    parts.append(K.box('pillar', (3.0, -3.55, ground), (3.6, -2.85, h-.0002), pillar, .01, 1))
    for i, (a, b, c, d) in enumerate(((2.05, -1.55, 2.85, .85), (3.5, -2.6, 4.3, 2.6))):          # white tables with things on them
        parts.append(K.box(f'bench_{i}', (a, b, -.135), (c, d, -.105), top, .003, 1))
        parts += [K.box(f'bench_{i}_leg_{k}', (x, y, ground), (x+.06, y+.06, -.1352), grey, .003,
                        1) for k, (x, y) in enumerate(((a+.05, b+.1), (c-.11, b+.1), (a+.05, d-.16), (c-.11, d-.16)))]
        r = np.random.default_rng(i+2)
        for k in range(9):
            y, x, s, w = b+.18+(d-b-.4)*k/9, a+.15+r.random()*(c-a-.35), .04+.10*r.random(), .04+.05*r.random()
            colour = ((.75, .12, .05), (.85, .85, .86), (.05, .05, .06), (.80, .45, .05), (.10, .20, .38), (.06, .06, .07),
                      (.72, .70, .20), (.03, .03, .035), (.8, .8, .82))[k]
            parts.append(K.box(f'thing_{i}_{k}', (x, y, -.1048), (x+w, y+w*1.4, -.1048+s), K.material(f'thing_{k}', colour, .5), .004, 1))
    for i, y in enumerate((-1.5, -.2, 1.1)):                       # screens on the far table
        parts += [K.box(f'screen_{i}', (3.95, y, .02), (3.99, y+.62, .40), dark, .004, 1),
                  K.box(f'screen_foot_{i}', (3.90, y+.24, -.1048), (4.04, y+.38, .0198), dark, .003, 1)]
    for i, (a, b, c, d) in enumerate(((1.75, 2.1, 2.25, 3.6), (.3, 2.6, 1.3, 3.1), (1.6, -3.2, 2.5, -2.7))):    # racks with boards
        parts += [K.box(f'rack_{i}_{k}', (a, b, z), (c, d, z+.03), dark, .002, 1) for k, z in enumerate((ground+.12, ground+.55, ground+.98, ground+1.45))]
        parts += [K.box(f'rack_{i}_post_{k}', (x-.02, y-.02, ground), (x+.02, y+.02, ground+1.7),
                        dark) for k, (x, y) in enumerate(((a-.021, b-.021), (c+.021, b-.021), (a-.021, d+.021), (c+.021, d+.021)))]
        r = np.random.default_rng(i+8)
        for k in range(12):
            z = (ground+.15, ground+.58, ground+1.01)[k % 3]+.0002
            u, s = (k//3+.5)/4, .16+.16*r.random()
            x, y = (a+.05+(c-a-.35)*u, b+.10) if c-a > d-b else (a+.08, b+.05+(d-b-.4)*u)
            parts.append(K.box(f'carton_{i}_{k}', (x, y, z), (x+.24, y+.26,
                    z+s), K.material(('carton_brown', 'crate_grey', 'crate_blue', 'crate_red')[(k*5+i) % 4],
                    ((.42, .29, .17), (.30, .31, .33), (.08, .13, .25), (.45, .06, .04))[(k*5+i) % 4], .7), .004, 1))
    for i, (x, y, yaw) in enumerate(((1.42, -.42, 160), (.95, 1.35, -120), (3.05, -1.9, 30))):                 # grey swivel chairs
        c = [K.extrude(f'seat_{i}', K.rounded_rect((-.24, -.23), (.24, .23), .09, 6), .40, .47, seat, .02, 3),
             K.extrude(f'back_{i}', K.rounded_rect((-.23, .50), (.23, 1.0), .07, 6), .215, .245, grey, .008, 2, axes='xzy'),
             K.revolve(f'post_{i}', [(0, .07), (.028, .07), (.028, .3998), (0, .3998)], top, 20),
             K.box(f'spine_{i}', (-.03, .10, .36), (.03, .2148, .3998), grey, .004, 1),
             K.box(f'spine_up_{i}', (-.03, .2452, .36), (.03, .262, .80), grey, .003, 1)]
        for k in range(5):
            q = 2*pi*k/5
            c.append(K.sweep(f'star_{i}_{k}', [(.029*cos(q), .029*sin(q), .10), (.30*cos(q), .30*sin(q), .07)],
                             K.rounded_rect((-.016, -.012), (.016, .012), .004, 2), top, (-sin(q), cos(q), 0)))
            c.append(K.move(K.extrude(f'caster_{i}_{k}', K.circle(.027, 18), -.018, .018, grey, .004, 1, axes='xzy'), (.30*cos(q), .30*sin(q), .0275)))
        parts += [K.move(p, (x, y, ground+.0004), (0, 0, yaw)) for p in c]
    parts += [K.box(f'light_{i}', (x-.3, y-.6, h-.02), (x+.3, y+.6, h-.001), lamp, .004,
                    1) for i, (x, y) in enumerate(((.6, -1.1), (.6, 1.1), (-1.4, 0), (2.6, -1.2), (2.6, 1.4)))]
    return K.cut_up(parts)


def _blocks(path):
    """Butcher block of a toy kitchen: staves along x, 27 mm wide, in all tones between honey and brown. The picture is .6 m wide."""
    n, g, im = 1536, np.random.default_rng(5), []
    grain = T._noise(n, n, (190, 5), 41)
    a = np.zeros((n, n, 3))
    for r in range(22):
        y0, y1, x = r*n//22, (r+1)*n//22, -int(g.integers(0, 300))
        while x < n:
            w = int(g.integers(260, 520))
            tone = np.array([.90, .60, .30])*(1-.27*g.random()**1.6)*np.array([1, 1-.06*g.random(), 1-.15*g.random()])
            a[y0:y1, max(x, 0):x+w] = tone
            a[y0:y1, max(x+w-2, 0):max(x+w, 0)] *= .82
            x += w
        a[y0:y0+2] *= .86
    return T._save(path, np.clip(a*(.90+.18*grain[..., None]), 0, 1))


def _whitewash(path):
    """Whitewashed boards along x, 97 mm high, grey streaks and dark knots. The picture is .5 m wide."""
    n, g = 1536, np.random.default_rng(6)
    long, fine = T._noise(n, n, (90, 4), 42), T._noise(n, n, (330, 9), 43)
    a = T._mix([.60, .62, .64], [.90, .92, .94], np.clip(.62*long+.45*fine, 0, 1))
    y, x = np.mgrid[:n, :n]
    for k in range(5):
        a[k*n//5:k*n//5+5] = (.16, .16, .17)
        for _ in range(2):
            cx, cy, r = g.uniform(0, n), (k+g.uniform(.25, .75))*n/5, g.uniform(9, 20)
            d = np.exp(-(((x-cx)/(r*2.6))**2+((y-cy)/r)**2))
            a -= .25*d[..., None]
        for _ in range(3):
            cx, cy, l = g.uniform(0, n), (k+g.uniform(.15, .85))*n/5, g.uniform(60, 190)
            a -= .30*np.exp(-(((x-cx)/l)**2+((y-cy)/2.2)**2))[..., None]
    return T._save(path, np.clip(a, 0, 1))


def _tiles(path):
    n = 1024
    a = np.full((n, n, 3), (.115, .105, .120))*(.85+.3*T._noise(n, n, (10, 10), 44)[..., None])
    for r in range(4):
        a[r*n//4:r*n//4+9] = (.55, .54, .55)
        for c in range(2):
            x = int((c+.5*(r % 2))*n/2)
            a[r*n//4:(r+1)*n//4, x:x+9] = (.55, .54, .55)
    return T._save(path, np.clip(a, 0, 1))


def _planter(name, v0, v1, reds, teal, off=(0., 0., 0.)):
    """Teal flower box that hangs behind the sink, brown inside, with red radishes: (v, how far back, radius)."""
    soil, red = K.material('planter_soil', (.33, .20, .11), .9), K.material('radish_red', (.78, .05, .07), .4)
    leaf = K.material('radish_green', (.12, .36, .10), .7)
    m, w = .5*(v0+v1), .5*(v1-v0)
    ring = lambda u0, u1, h, z: [(x, m+y, z) for x, y in K.rounded_rect((u0, -h), (u1, h), .010, 5)]
    box = K.loft(name, [ring(.070, .150, w-.020, .0450), ring(.066, .154, w-.018, .0475), ring(.052, .168, w-.0075, .1520),
                        ring(.046, .174, w, .1530), ring(.046, .174, w, .1625), ring(.0485, .1715, w-.0025, .1640),
                        ring(.056, .164, w-.010, .1640), ring(.058, .162, w-.012, .1400)], teal)
    K.paint(box, soil, lambda c, n: c.z > .1395 and n.z > .9 and .060 < c.x < .160 and c.z < .1415)
    out = [box]
    for i, (v, u, r) in enumerate(reds):
        out.append(K.move(K.revolve(f'{name}_radish_{i}', [(0, -.25*r)]+[(r*cos(q), r*sin(q)) for q in np.linspace(-.2527, 1.3, 12)]+[(0, r)], red, 32),
                          (u, v, .1402+.25*r)))
        for k in range(6):
            a, h = 2*pi*k/6+i, .072+.012*(k % 3)
            z0, d = .1402+1.18*r, .010+.012*(k % 2)
            path = [(u+.003*cos(a), v+.003*sin(a), z0), (u+.45*d*cos(a), v+.45*d*sin(a), z0+.45*h), (u+d*cos(a), v+d*sin(a), z0+h)]
            out.append(K.sweep(f'{name}_leaf_{i}_{k}', K.smooth(path, 4), [(.0045*c, .0009*s) for c, s in K.circle(1., 10)], leaf, (-sin(a), cos(a), 0)))
    for ob in out[1:]:
        K.move(ob, off)
    for v in box.data.vertices if any(off) else ():          # its underside stays where it is: on the tiles
        v.co.x, v.co.y, v.co.z = v.co.x+off[0], v.co.y+off[1], v.co.z+off[2]*min(1., max(0., (v.co.z-.0475)/.09))
    return out


@K.model
def toy_kitchen(ground=-.6595, turn=0., planters=(0., 0., 0.), fine=False, slim=False):
    """Play kitchen: wooden counter, white sink with a brown cardboard floor, a ribbed ledge with a grey plastic tap, a grey hob, two teal flower boxes behind, a whitewashed wall at the left.
    The origin is the tap's foot on the ledge, x points away from the arm, y to the left. The tap's pipe with its cone swivels (joint `spout`, counter-clockwise from above); at 0 it points to +y.
    planters: how far the two flower boxes stand from where they stood in the first recordings. fine: the cone gets a ring of points every 4 mm, for jaws that hold it.
    slim: the two posts beside the wall as measured in 13h-24m-58s: 10.6 mm wide instead of 22, the left one 10 mm further out, their fronts 7 mm nearer the arm."""
    wood, white = K.material('toy_blocks', rough=.45, image=_blocks(K.TEX/'toy_blocks.jpg')), K.material('toy_white', (.88, .88, .87), .4)
    card = K.material('toy_card', (.56, .42, .24), .85)
    grey, plate = K.material('tap_grey', (.60, .61, .62), .42), K.material('hob_grey', (.56, .56, .58), .4)
    black = K.material('hob_black', (.025, .025, .027), .5)
    post = K.material('toy_post', (.070, .078, .090), .5)
    wash = K.material('whitewash', rough=.7, image=_whitewash(K.TEX/'whitewash.jpg'))
    tile = K.material('dark_tile', rough=.3, image=_tiles(K.TEX/'dark_tile.jpg'))
    body, teal = K.material('toy_body', (.42, .43, .45), .6), K.material('planter_teal', (.19, .39, .43), .5)

    def board(name, y0, y1, r):
        ob = K.extrude(name, K.rounded_rect((-.2075, y0), (.095, y1), r, 8), -.0245, -.0045, wood, .0015, 2)
        K.box_uv(ob, .6)
        for d in ob.data.uv_layers['UVMap'].data:
            d.uv = d.uv[1], d.uv[0]
        return ob
    parts = [board('counter_left', .1680, .5520, .020), board('counter_right', -.5520, -.1640, .020)]
    # Sink: apron, side walls, floor, ledge with ribs.
    sink = K.box('sink', (-.2120, -.1635, -.160), (-.0490, .1675, -.0135), white, .002, 2)
    K.cut(sink, K.box('hollow', (-.2010, -.1525, -.0835), (-.0600, .1565, .05), white))
    parts += [sink, K.box('sink_floor', (-.2006, -.1521, -.0833), (-.0604, .1561, -.0815), card)]
    ledge = K.box('ledge', (-.0600, -.1635, -.0130), (.0555, .1675, -.0002), white, .0015, 2)
    parts.append(K.box('ledge_foot', (-.0488, -.1635, -.160), (.0555, .1675, -.0132), white))
    for y in [.050+.0165*i for i in range(7)]+[-.050-.0165*i for i in range(7)]:
        parts.append(K.box('rib', (-.045, y-.0035, -.0001), (.046, y+.0035, .0016), white, .0007, 1))
    parts.append(ledge)
    # Tap: foot, body, handle; the pipe turns on the collar.
    tap = K.revolve('tap', [(0, 0), (.0252, 0), (.0254, .0040), (.0238, .0062), (.0212, .0075), (.0202, .0200),
                            (.0186, .0600), (.0181, .0705), (.0172, .0726), (0, .0726)], grey, 48)
    K.join(tap, K.move(K.revolve('ball', [(0, -.0165)]+[(.0165*cos(q), .0165*sin(q)) for q in np.linspace(-1.35, 1.35, 16)]+[(0, .0165)], grey, 32),
                       (0, -.0341, .0493)))
    K.join(tap, K.sweep('lever',
                        K.smooth([(0, -.040, .046), (0, -.0490, .054), (0, -.0520, .068), (0, -.0490, .084), (0, -.0475, .096), (0, -.0510, .1055)], 4),
                        [(.0062*c, .0040*s) for c, s in K.circle(1., 16)], grey, (1, 0, 0)))
    parts.append(tap)
    way = K.smooth([(0, 0, .0732), (0, 0, .110), (0, 0, .150), (0, .0046, .1804), (0, .0210, .1984), (0, .0392, .2040),
                    (0, .0584, .1989), (0, .0732, .1841), (0, .0815, .1690)], 5)  # fitted to its outline in both room cameras, 1 px
    R = lambda i: float(np.interp(i/(len(way)-1), (0, .45, 1), (.0126, .0104, .0091)))
    P, loops = [np.array(p[:]) for p in way], []
    for i, p in enumerate(P):
        d = P[min(i+1, len(P)-1)]-P[max(i-1, 0)]
        d /= np.linalg.norm(d)
        n = np.array([0, d[2], -d[1]])
        loops.append([tuple(p+R(i)*(cos(2*pi*k/32)*np.array([1., 0, 0])+sin(2*pi*k/32)*n)) for k in range(32)])
    pipe = K.loft('spout', loops, grey)
    line = [(0, -.0020), (.0089, -.0020), (.0092, -.0008), (.0092, .0004), (.0090, .0010), (.0094, .0022), (.0117, .0150),
            (.0145, .0300), (.0168, .0405), (.0176, .0455), (.0172, .0484), (.0162, .0484), (.0154, .0420), (0, .0420)]
    if fine:
        line = line[:5]+[(float(np.interp(z, [p[1] for p in line[5:9]], [p[0] for p in line[5:9]])),
                          float(z)) for z in np.linspace(.0022, .0405, 10)]+line[9:]
    cone = K.revolve('cone', line, grey, 40)
    K.join(pipe, K.move(cone, (0, .0815, .1690), (180+18.7, 0, 0)))
    parts.append(pipe)
    # Hob.
    hob = K.extrude('hob', K.rounded_rect((-.1970, -.4760), (.0260, -.1870), .014, 6), -.0044, .0125, plate, .003, 2)
    parts.append(hob)
    for i, (a, b) in enumerate(((-.3300, -.1935), (-.4695, -.3305))):
        m, c = .5*(a+b), -.0530
        frame = K.extrude(f'grate_{i}', K.rounded_rect((-.1240, a), (.0180, b), .004, 3), .0126, .0215, black, .001, 1)
        K.cut(frame, K.extrude('in', K.rounded_rect((-.1160, a+.0075), (.0100, b-.0075), .003, 3), 0, .1, black))
        ring = K.extrude('ring', K.circle(.0500, 40), .0150, .0205, black)
        K.cut(ring, K.extrude('in', K.circle(.0445, 40), 0, .1, black))
        K.join(frame, K.move(ring, (c, m, 0)))
        for k in range(6):
            q = 2*pi*(k+.5)/6
            reach = min(.0665/abs(cos(q)), abs(b-a)/2/abs(sin(q)))-.002
            blade = K.extrude('prong',
                              [(.0230, .0205), (.0230, .0265), (.0560, .0265), (reach, .0190), (reach, .0140), (.0400, .0155)],
                              -.0042, .0042, black, axes='xzy')
            K.join(frame, K.move(blade, (c, m, 0), (0, 0, 360*(k+.5)/6)))
        parts.append(frame)
        parts.append(K.move(K.revolve(f'burner_{i}',
                                      [(0, .0126), (.0370, .0126), (.0360, .0136), (.0190, .0140), (.0180, .0165), (0, .0170)],
                                      K.material('burner_pale', (.74, .75, .76), .3), 40), (c, m, 0)))
    for i, v in enumerate((-.2560, -.3400, -.4220)):
        dial = K.revolve(f'knob_{i}', [(0, .0127), (.0190, .0127), (.0186, .0140), (.0150, .0144), (.0142, .0200), (.0115, .0226), (0, .0230)], black, 36)
        K.join(dial, K.box('bar', (-.0125, -.0040, .0205), (.0125, .0040, .0310), black, .002, 2))
        parts.append(K.move(dial, (-.1620, v, 0), (0, 0, 35-20*i)))
    # What stands behind, and the wall at the left.
    for i, (y0, y1, z) in enumerate(((-.1634, .1675, -.160), (-.5528, -.1636, -.0043))):
        parts.append(K.box_uv(K.box(f'tiles_{i}', (.0560 if i == 0 else .0962, y0, z), (.0660 if i == 0 else .1050, y1, .0440), tile), .24))
    posts = ((.5095, .0053, -.0060), (.1730, .0053, -.0060), (-.5640, .0110, -.0050)) if slim else ((.5000, .0110, .0010),
             (.1800, .0110, .0010), (-.5640, .0110, -.0050))
    parts += [K.box(f'post_{i}', (x, y-w, -.0044 if i < 2 else ground+.0002), (.0850, y+w, .4950), post, .001, 1) for i, (y, w, x) in enumerate(posts)]
    y0, y1 = posts[1][0]+posts[1][1]+.0002, posts[0][0]-posts[0][1]-.0002
    wall = K.box('wall', (.0470, y0, -.0043), (.0600, y1, .4800), wash, .001, 1)
    K.box_uv(wall, .5)
    parts += [wall, K.box('wall_top', (.0010, y0, .4802), (.0850, y1, .4948), post)]
    parts += _planter('planter_1', -.1720, .0900, ((-.1040, .105, .026),), teal, planters)+_planter('planter_2', -.4450,
                      -.1840, ((-.2450, .100, .026), (-.3050, .110, .025)), teal, planters)
    parts.append(K.sweep('rail', [(.1850, -.5529, .1000), (.1850, .1688, .1000)], K.circle(.0060, 12), white, (0, 0, 1)))
    # Cabinets under it.
    parts += [K.box('cabinet_left', (-.1900, .1800, ground+.02), (.0700, .5400, -.0247), body, .002, 1),
              K.box('cabinet_right', (-.1900, -.5400, ground+.02), (.0700, -.1760, -.0247), body, .002, 1),
              K.box('cabinet_mid', (-.1800, -.1756, ground+.02), (.0700, .1796, -.1602), body, .002, 1),
              K.box('plinth', (-.1700, -.53, ground+.0002), (.0600, .53, ground+.0198), post)]
    return parts, {'spout': dict(joint='hinge', axis=[0., 0., 1.], limits=[radians(-100), radians(110)], q0=radians(turn))}


@K.model
def plush_carrot(length=.092, r=.0170):
    """Yellow plush carrot lying along x, its tip towards +x and flat green leaves at the other end; rests on z = 0."""
    skin, leaf = K.material('carrot_yellow', (.98, .62, .01), .85), K.material('felt_green', (.36, .74, .28), .95)
    line = [(0, 0), (.45*r, .0008), (.80*r, .0060), (.97*r, .0160), (r, .0260), (.90*r, .0450), (.66*r, .0670), (.40*r, .0830), (.22*r, .0900), (0, length)]
    parts = [K.move(K.revolve('carrot', line, skin, 40), (0, 0, r), (0, 90, 0))]
    for i, (q, l, z) in enumerate(((158, .050, .0002), (-160, .046, .0042), (180, .040, .0082))):
        blade = [(0, -.004), (.30*l, -.010), (.70*l, -.014), (.95*l, -.008), (l, 0), (.95*l, .008), (.70*l, .014), (.30*l, .010), (0, .004)]
        parts.append(K.move(K.extrude(f'leaf_{i}', [(p[0], p[1]) for p in K.smooth(blade, 3, closed=True)], 0, .0030, leaf, .0006, 1),
                            (.0060*cos(radians(q)), .0060*sin(radians(q)), z), (0, 0, q)))
    return parts


@K.model
def toy_banana(length=.112, r=.0138, bend=70):
    """Yellow plastic toy banana lying on its side on z = 0: an arc along x that bulges towards -y, the stem at +x."""
    skin, R = K.material('banana_yellow', (.86, .82, .08), .45), length/radians(bend)
    n, loops = 36, []
    for t, f in ((0, .30), (.02, .52), (.06, .74), (.14, .92), (.28, 1.), (.50, 1.), (.68, .92), (.80, .74), (.87, .52), (.91, .40), (.97, .38), (1., .42)):
        q, h = radians(bend)*(t-.5), r*f
        c = np.array([R*sin(q), -R*cos(q)+R*cos(radians(bend/2)), .97*r if f > .9 else .97*r*(.35+.65*f/.9)])
        loops.append([tuple(c+h*(cos(2*pi*k/n)*np.array([sin(q), -cos(q), 0])+max(sin(2*pi*k/n), -c[2]/h)*np.array([0, 0, 1.]))) for k in range(n)])
    return [K.loft('banana', loops, skin)]
