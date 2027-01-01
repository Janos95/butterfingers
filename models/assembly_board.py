"""Models: the assembly board of the RoCo gearbox and task board demonstrations (real Piper robot, episode 0). Metres.
Sizes from the outside picture (a camera solved from the four corners of the board and a D cell of 34.2 x 61.5, which then gives 16 x 52 for the AA cell and 40.2 between the gear pins: module 1, 20 and 60 teeth) and the
wrist pictures. The frame is the board's: x to the right, y away from the person, its front left corner at (0, 0), its top at z = 0."""
from math import cos, pi, radians, sin

from models import kit as K

SIZE = (.408, .377)
SMALL, BIG = (.1645, .3475), (.1530, .3090)                 # the gear pins, 40.2 apart
KEYED = (.1085, .2490)
D_HOLE, R_HOLE, O_HOLE = (.1213, .1965), (.0830, .1965), (.1501, .1965)
SHAFT, PIN = (.1115, .0850), (.1453, .1232)                 # holes in the square plate
SHAFT0, PIN0 = (.2780, .1950), (.3235, .2520)               # and in the stand
D_CELL, AA_CELL = (.2363, .1005), (.2817, .0955)            # the holders
KEYS, PLATE, STAND = .011, .010, .016                       # heights of the three plates
POST_R, POST_H, KEY_Z = .0045, .018, (.0092, .0125)


def _white():
    return K.material('white print', (.80, .80, .77), .62)


def _grey():
    return K.material('grey print', (.25, .27, .27), .6)


def d_shape(x0, x1, y, r, n=8):
    """Flat on the left, its two right corners rounded with radius r."""
    a = [(x1-r+r*cos(radians(t)), -y+r+r*sin(radians(t))) for t in [-90+90*k/n for k in range(n+1)]]
    b = [(x1-r+r*cos(radians(t)), y-r+r*sin(radians(t))) for t in [90*k/n for k in range(n+1)]]
    return [(x0, -y)]+a+b+[(x0, y)]


def gear_outline(teeth, m=.001, slack=.00010):
    """Teeth with straight flanks of 20 degrees, thinner by `slack` on each side."""
    r, out = teeth*m/2, []
    for k in range(teeth):
        for dr, half in ((-1.15*m, pi*m/4+1.15*m*.364), (.95*m, pi*m/4-.95*m*.364)):
            h = (half-slack)/r
            out.append((k, dr, h))
    pts = []
    for k in range(teeth):
        lo, hi = out[2*k], out[2*k+1]
        c = 2*pi*k/teeth
        for dr, a in ((lo[1], c-lo[2]), (hi[1], c-hi[2]), (hi[1], c+hi[2]), (lo[1], c+lo[2])):
            pts.append(((r+dr)*cos(a), (r+dr)*sin(a)))
    return pts


@K.model
def assembly_board():
    w = _white()
    inner = K.material('hole', (.62, .60, .55), .7)
    parts = [K.box('board', (0, 0, -.0075), (*SIZE, 0), w, .0006, 1)]
    keys = K.box('keyplate', (.0565, .1755, .0001), (.1778, .2130, KEYS), w, .0006, 1)
    for n, (cx, cy), o in (('d', D_HOLE, d_shape(-.0057, .0057, .0077, .0052)),
                           ('r', R_HOLE, [(-.0038, -.0075), (.0038, -.0075), (.0038, .0075), (-.0038, .0075)]),
                           ('o', O_HOLE, K.rounded_rect((-.0027, -.0077), (.0027, .0077), .00269, 6))):
        keys = K.cut(keys, K.extrude('c', [(cx+x, cy+y) for x, y in o], KEYS-.009, .02, inner))
    plate = K.box('plate', (.0530, .0485, .0001), (.1690, .1500, PLATE), w, .0006, 1)
    holes = [(SHAFT, .0083), (PIN, .00395)]+[((x, y), .0021) for x, y in ((.0630, .0590), (.1580, .0600), (.0640, .1440), (.1590, .1450), (.0680, .1220))]
    for (x, y), r in holes:
        plate = K.cut(plate, K.move(K.extrude('c', K.circle(r, 40 if r > .003 else 16), PLATE-.006, .02, inner), (x, y, 0)))
    stand = K.box('stand', (.2460, .1730, .0001), (.4025, .2680, STAND), w, .0006, 1)
    for (x, y), r in ((SHAFT0, .0083), (PIN0, .00395)):
        stand = K.cut(stand, K.move(K.extrude('c', K.circle(r, 40), STAND-(.014 if r > .005 else .010), .03, inner), (x, y, 0)))
    parts += [keys, plate, stand]
    for n, (x, y), half, long, wall, floor, end, side in (('D', D_CELL, .0176, .0313, .0024, .002, .020, .0160),
            ('AA', AA_CELL, .0077, .02575, .0017, .002, .012, .0090)):
        parts += [K.box(f'{n}floor', (x-half-wall, y-long-wall, .0001), (x+half+wall, y+long+wall, floor), w)]
        for s in (-1, 1):
            parts += [K.box(f'{n}end{s}', (x-half-wall, min(y+s*long, y+s*(long+wall)), floor),
                            (x+half+wall, max(y+s*long, y+s*(long+wall)), end), w, .0004, 1),
                      K.box(f'{n}side{s}', (min(x+s*half, x+s*(half+wall)), y-long+.00005, floor),
                            (max(x+s*half, x+s*(half+wall)), y+long-.00005, side), w, .0004, 1)]
    tube = [(.0016, POST_H-.006), (.0016, POST_H), (.0034, POST_H), (POST_R, POST_H-.0016), (POST_R, .0001), (0, .0001), (0, POST_H-.006)]
    for n, (x, y) in (('small', SMALL), ('big', BIG), ('keyed', KEYED)):
        parts.append(K.move(K.revolve(f'{n}post', tube, w, 40), (x, y, 0)))
    x, y = KEYED
    parts += [K.box('foot', (x-.010, y-.010, .0001), (x+.010, y+.010, .0014), w, .0003, 1),
              K.extrude('nub',
                        [(y+.004, KEY_Z[0]), (y+.0064, KEY_Z[0]), (y+.0064, KEY_Z[1]-.0006), (y+.0058, KEY_Z[1]), (y+.004, KEY_Z[1])],
                        x-.0013, x+.0013, w, axes='yzx')]
    return parts


@K.model
def assembly_table(x0=-.55, x1=.75, y0=-.075, y1=.62):
    return [K.box('top', (x0, y0, -.0325), (x1, y1, -.0076), K.material('table', (.72, .73, .74), .45), .003, 2)]


@K.model
def assembly_gear(teeth, face, hub, total, bore=.0048):
    """Origin at the middle of its lower face; a tooth points along +x."""
    g = _grey()
    body = K.extrude('teeth', gear_outline(teeth), 0, face, g)
    boss = K.extrude('hub', K.circle(hub, 48), face-.0005, total, g, .0004, 1)
    one = K.join(body, boss)
    return [K.cut(one, K.extrude('b', K.circle(bore, 40), -.01, total+.01, g))]


@K.model
def grey_cell(r, h, nub, high):
    """A battery of one grey print, standing, its plus end up."""
    return [K.revolve('cell',
                      [(0, 0), (r-.0006, 0), (r, .0006), (r, h-high-.0006), (r-.0006, h-high), (nub, h-high), (nub, h-.0003), (nub-.0003, h), (0, h)],
                      _grey(), 48)]


@K.model
def notch_cap(r=.0070, h=.0125, bore=.00475, deep=.0105, slot=.0016):
    """Open below; the notch for the nub goes through its wall all the way up, on the +y side."""
    g = _grey()
    c = K.revolve('cap', [(0, deep), (bore, deep), (bore, .0004), (bore+.0004, 0), (r, 0), (r, h-.0005), (r-.0005, h), (0, h)], g, 48)
    return [K.cut(c, K.box('n', (-slot, .0036, -.01), (slot, .02, .02), g))]


@K.model
def assembly_key(kind):
    """Standing on its shank, the head above."""
    g, z = _grey(), .0165
    if kind == 'd':
        shank = K.extrude('shank', d_shape(-.0055, .0055, .0075, .0050), 0, z+.0002, g)
        head = K.extrude('head',
                         [(-.0065, -.0095), (.0030, -.0095), (.0070, -.0050), (.0070, .0050), (.0030, .0095), (-.0065, .0095)],
                         z, z+.0125, g, .0004, 1)
    else:
        shank = K.extrude('shank', [(-.0036, -.0073), (.0036, -.0073), (.0036, .0073), (-.0036, .0073)], 0, z+.0002, g)
        head = K.box('head', (-.0053, -.0085, z), (.0053, .0085, z+.0125), g, .0004, 1)
    return [K.bevel(shank, .0003, 1), head]


@K.model
def assembly_shaft(r=.0080, h=.055):
    return [K.revolve('shaft', [(0, 0), (r-.0006, 0), (r, .0006), (r, h-.0006), (r-.0006, h), (0, h)], _grey(), 48)]


@K.model
def assembly_pin(r=.0037, h=.022, head=.0065, tall=.008):
    return [K.revolve('pin', [(0, 0), (r-.0005, 0), (r, .0005), (r, h-tall), (head, h-tall), (head, h-.0005), (head-.0005, h), (0, h)], _grey(), 40)]
