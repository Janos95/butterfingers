"""Wooden drawing machine of a kit: deck with motor, turning disc, two yellow wheels, slotted arm.

Sizes from the film (BitBastelei on diode.zone, CC BY 3.0 DE; only watched), +- 5 %. Scale: the yellow toy gear motor, 70 x 22.5 x 19 mm, shaft 5.4 mm with two flats 3.7 mm apart (standard)."""
from math import cos, pi, sin

from models import kit as K, plotter_surfaces as S

DECK, HOLDER, AXIS, SHAFT, PIN = (.040, .043), .051, -.054, .028, (.083, .010)      # deck's faces; top of the orange holder; disc's axis, motor's shaft (x), thin pin at the edge
MOTOR, SEAT, TOP = .062, .0625, .0695                                               # top of the motor, seat of the crank wheel, its upper face, on which the arm lies
RADIUS, CRANK, HOLE, SLOT = .018, .014, (-.065, .100), (.044, .088)                 # wheels; crank pin's distance from its axis; arm's ends and slot seen from its hole
ROD, BORE = .0010, .00105



def _wood():
    return K.material('plotter_ply', (.90, .83, .66), .7)


def _edge():
    return K.material('plotter_ply_edge', (.62, .44, .25), .8)


def _yellow():
    return K.material('plotter_yellow', (.965, .952, .052), .31)


def _hole(name, r, lo, hi, x, y, mat, n=24):
    return K.move(K.revolve(name, [(0, lo), (r, lo), (r, hi), (0, hi)], mat, n), (x, y, 0))


def _flat(r, half, n=48):
    """Circle with two flats at y = +- half."""
    return [(r*cos(2*pi*k/n), max(-half, min(half, r*sin(2*pi*k/n)))) for k in range(n)]


@K.model
def plot_deck():
    """The deck on its four legs, everything that stays on it: motor with its shaft, battery box, orange holder, thin pin. z = 0 the table, disc's end at -x."""
    wood, edge, yellow, orange, white, steel, black, red = _wood(), _edge(), _yellow(), K.material('plotter_orange',
            (1., .58, .035), .36), K.material('plotter_shaft', (.90, .90, .88), .4), K.material('plotter_rod',
            (.66, .66, .67), .3, .85), \
        K.material('plotter_box', (.085, .077, .076), .4), K.material('plotter_red', (.70, .06, .05), .5)
    deck = K.extrude('deck', K.rounded_rect((-.080, -.055), (.088, .055), .004, 4), *DECK, wood)
    K.cut(deck, _hole('b', .0015, .03, .05, AXIS, 0, edge))
    holder = K.extrude('holder',
                       [(-.080, -.012), (-.072, -.012), (-.072, -.004), (-.034, -.004), (-.034, .004), (-.072, .004), (-.072, .012), (-.080, .012)],
                       DECK[1]-.0002, HOLDER, orange, .0006, 2)
    K.cut(holder, K.move(K.revolve('b', K.mm([(0, 40), (1.25, 40), (1.25, 50.4), (1.9, 51.1), (0, 51.1)]), orange, 24), (AXIS, 0, 0)))
    for k in range(5):
        if k != 2:
            K.cut(holder, _hole('e', .0012, .049, .06, AXIS+(k-2)*.008, 0, orange, 12))
    legs = [K.box(f'leg{i}{j}', (x-.005, y-.0015, 0), (x+.005, y+.0015, DECK[0]+.0002),
                  wood) for i, x in enumerate((-.074, .080)) for j, y in enumerate((-.050, .050))]
    body = K.extrude('motor', K.rounded_rect((.009, -.01125), (.062, .01125), .004, 4), DECK[1]-.0002, MOTOR, yellow, .0012, 2)
    nose = K.revolve('nose', K.mm([(0, 61), (4.2, 61), (4.2, 62.5), (0, 62.5)]), yellow, 32)
    shaft = K.extrude('shaft', _flat(.0027, .00185), MOTOR-.001, TOP-.0004, white)
    tray = K.box('tray', (.036, .017, DECK[1]-.0002), (.086, .052, .056), black, .001, 2)
    for k in range(3):
        K.cut(tray, K.move(K.revolve('bay', K.mm([(0, 0), (5.3, 0), (5.3, 45), (0, 45)]), black, 24), (.0385, .0232+k*.0112, .0565), (0, 90, 0)))
    pin = [_hole('pin', ROD, DECK[1]-.0003, .084, *PIN, steel, 16),
           _hole('sleeve0', .0024, DECK[1]-.0002, .047, *PIN, orange, 20),
           _hole('sleeve1', .0024, .0655, TOP, *PIN, orange, 20)]
    return [S.plywood(deck), holder, *map(S.plywood, legs), S.injection(body), K.move(nose, (SHAFT, 0, 0)),
            K.move(shaft, (SHAFT, 0, 0)), tray, *pin, *_motor_details(black, red, yellow)]


def _motor_details(black, red, yellow):
    """The jaws hold the gearbox near x=24. Hardware stays on the rear of the case."""
    nickel = K.material('plotter_nickel', (.85, .81, .72), .28, .76)
    brass = K.material('plotter_brass', (.80, .56, .26), .33, .69)
    phenolic = K.material('plotter_endbell', (.24, .18, .14), .43)
    tin = K.material('plotter_tin', (.78, .77, .73), .33, .62)
    can = K.revolve('can', K.mm([(0, 60), (9.3, 60), (9.65, 61.8), (9.65, 72.5),
                                 (9.45, 73.1), (8.95, 73.3), (0, 73.3)]), tin, 28)
    parts = [K.move(can, (0, 0, .05285), (0, 90, 0))]
    for name, profile, mat in [
            ('crimp', [(9.58, 61.5), (9.86, 61.5), (9.86, 62.6), (9.58, 62.6)], nickel),
            ('brush_cap', [(0, 73), (9.1, 73), (8.9, 74.8), (8.4, 75.2), (0, 75.2)], phenolic),
            ('bearing', [(0, 75), (4.1, 75), (4, 76.6), (2.5, 76.6), (2.3, 77), (0, 77)], brass)]:
        parts.append(K.move(K.revolve(name, K.mm(profile), mat, 24), (0, 0, .05285), (0, 90, 0)))
    for side in (-1, 1):
        z = .05285+side*.0035
        y = side*.005
        parts += [K.box('lug', (.075, y-.0012, z-.00028), (.078, y+.0012, z+.00028), brass),
                  _hole('solder', .00095, z-.0005, z+.00075, .0774, y, tin, 10)]
        # The two crosshead screws sit just outside the swept crank.
        screw = K.revolve('screw', K.mm([(0, 61.9), (1.8, 61.9), (1.8, 62.45),
                                         (1.4, 62.9), (0, 62.9)]), nickel, 16)
        for angle in (18, 108):
            K.cut(screw, K.move(K.box('drive', (-.0011, -.00025, .06235),
                                      (.0011, .00025, .064), nickel), rot=(0, 0, angle)))
        parts.append(K.move(screw, (.049, side*.008, 0)))
    # Snap catch over the back of the motor, and the two cheeks of the fork.
    parts.append(K.box('catch', (.055, -.0034, .0618), (.0624, .0034, .0628), yellow, .00035, 1))
    for y in (-.003, .002):
        parts.append(K.box('cheek', (.055, y, .0626), (.060, y+.001, .0648), yellow, .0003, 1))

    # Three alternating spring and button contacts in the empty AAA holder.
    for i, y in enumerate((.0232, .0344, .0456)):
        sign = (-1)**i
        end = .061+.0225*sign
        x = end-sign*.0004
        parts.append(K.box('leaf', (x-.00045, y-.0033, .0525), (x+.00045, y+.0033, .0558), nickel))
        coil = [(x-sign*.0056*t, y+(.0034-.00155*t)*cos(6*pi*t), .055+.003*sin(6*pi*t))
                for t in (k/33 for k in range(34))]
        parts.append(K.sweep('spring', coil, K.circle(.00031, 5), nickel))
        parts.append(K.move(K.revolve('button', K.mm([(0, -.3), (3.3, -.3), (3.3, .4), (2, .4),
                                                     (1.55, 1.2), (0, 1.2)]), nickel, 12),
                            (.122-end, y, .055), (0, sign*90, 0)))
    # Both wires leave the left end of the holder, bend around the guide and
    # terminate at the solder joints. The crank covers x=10..46 at z=62.5.
    leads = [[(36.3, 35, 51), (35.1, 32, 51), (35, 20, 51), (39, 15, 52), (54, 15, 54),
              (79, 17, 56), (86, 15, 55), (87, 6, 54), (82, 4, 55), (77.4, 5, 56.4)],
             [(36.4, 28, 48), (35, 24, 48), (36, 16, 47), (39, 13, 47), (61, 12.5, 46.8), (77, 9, 46),
              (80, 0, 46), (77, -11, 46), (74, -13, 47), (73, -9, 49), (77.4, -5, 49.35)]]
    for i, lead in enumerate(leads):
        path = K.smooth([tuple(a*.001 for a in p) for p in lead], 3)
        parts.append(K.sweep(f'wire{i}', path, K.circle(.00068, 7), [red, black][i], up=(0, 0, 1)))
    return parts


@K.model
def plot_disc():
    """Turning disc, 125 mm. z = 0 the lower face of its white hub, which lies on the holder; its thin steel shaft reaches 20 mm below."""
    wood, white, steel = _wood(), K.material('plotter_hub', (.88, .88, .86), .4), K.material('plotter_rod', (.66, .66, .67), .3, .85)
    plate = K.revolve('plate', K.mm([(0, 7), (62.5, 7), (62.5, 10), (0, 10)]), wood, 144)
    hub = K.revolve('hub', K.mm([(0, 0), (3.2, 0), (3.2, 4), (6, 4.6), (6, 7.1), (0, 7.1)]), white, 32)
    rod = K.revolve('rod', K.mm([(0, -20), (.6, -20), (1.0, -19.4), (1.0, 1), (0, 1)]), steel, 20)
    for s in (-1, 1):
        K.cut(plate, _hole('h', .0008, 0, .02, s*.0055, 0, wood, 10))
    return [S.plywood(plate), hub, rod]


def _wheel(name, z0, z1, bore):
    """Yellow wheel with a groove in its rim, six ribs, a bore."""
    y = _yellow()
    a, b = 1000*z0, 1000*z1
    m = (a+b)/2
    w = K.revolve(name, K.mm([(0, a), (5.5, a), (5.5, a+1.6), (14.6, a+1.6), (14.6, a), (17.7, a), (18, a+.3), (18, m-1.4),
                              (16.4, m), (18, m+1.4), (18, b-.3), (17.7, b), (14.6, b), (14.6, b-1.6), (5.5, b-1.6),
                              (5.5, b), (0, b)]), y, 72)
    for q in bore:
        K.cut(w, q)
    return S.injection(w)


@K.model
def plot_wheel():
    """The lower wheel, 36 x 7.4 mm, alike on both sides, z = 0 its middle. A tongue in the bore presses on the shaft (slide 'tongue', outwards +)."""
    y, dark = _yellow(), K.material('plotter_tongue', (.80, .76, .08), .4)
    bore = [K.revolve('b', K.mm([(0, -5), (2.0, -5), (2.0, -3.7), (1.05, -2.7), (1.05, 2.7), (2.0, 3.7), (2.0, 5), (0, 5)]), y, 24),
            K.box('p', (0, -.0013, -.0021), (.0042, .0013, .0021), y)]
    tongue = K.extrude('tongue',
                       [(.00080, -.0009), (.00135, -.0017), (.0032, -.0017), (.0032, .0017), (.00135, .0017), (.00080, .0009)],
                       -.0011, .0011, dark, axes='xzy')
    return [_wheel('wheel', -.0037, .0037, bore), tongue], dict(tongue=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .0006]))


@K.model
def plot_crank():
    """Crank wheel, 36 x 7 mm. z = 0 its lower face; the bore has two flats (+-y); a steel pin stands on it, 14 mm off the axis towards +y."""
    y, steel = _yellow(), K.material('plotter_rod', (.66, .66, .67), .3, .85)
    b = K.extrude('b', _flat(.00278, .00193), -.001, .010, y)
    mouth = K.loft('m', [[(q[0]*f, q[1]*f, z) for q in _flat(.00278, .00193)] for f, z in ((1.30, -.0002), (1.0, .0009))], y)
    pin = K.revolve('pin', K.mm([(0, 3), (1, 3), (1, 32.5), (.6, 33), (0, 33)]), steel, 20)
    foot = K.revolve('foot', K.mm([(0, 1.7), (2.2, 1.7), (2.2, 6.6), (0, 6.6)]), y, 20)
    return [_wheel('crank', 0., .007, [b, mouth]), K.move(foot, (0, CRANK, 0)), K.move(pin, (0, CRANK, 0))]


@K.model
def plot_arm():
    """Drawing arm, 165 x 13 x 3 mm. z = 0 its lower face, the hole at x = y = 0, the slot towards +x."""
    wood = _wood()
    arm = K.extrude('arm', K.rounded_rect((HOLE[0], -.0065), (HOLE[1], .0065), .0015, 3), 0, .003, wood)
    K.cut(arm, _hole('h', .0013, -.01, .01, 0, 0, wood, 24))
    K.cut(arm, K.extrude('s', K.rounded_rect((SLOT[0], -.0014), (SLOT[1], .0014), .0013, 4), -.01, .01, wood))
    for c in (-.058, -.043):
        for k in range(5):
            K.cut(arm, _hole('d', .0008, -.01, .01, c+.0034*cos(2*pi*k/5), .0034*sin(2*pi*k/5), wood, 8))
    return [S.plywood(arm)]


@K.model
def plot_box(size=(.20, .06, .08)):
    """The kit's carton, standing: the disc leans on it at the start. y = 0 its front."""
    card, label = S.carton()
    x, y, z = size
    box = K.box('carton', (-x/2, 0, 0), (x/2, y, z), card, .0015, 2)
    paper = K.box('label', (-x*.36, -.0003, z*.30), (x*.36, .001, z*.80), label)
    return [K.box_uv(box, .16), K.fit_uv(paper, (-x*.36, z*.30), (x*.36, z*.80), (0, 2))]


@K.model
def plot_desk(size=(.80, .80), top=.03, height=.74):
    """Grey-blue laminate electronics bench, z = 0 at the work surface."""
    leg = K.material('plotter_plot_leg', (.25, .26, .28), .5)
    x, y = size[0]/2, size[1]/2
    slab = K.box('top', (-x, -y, -top), (x, y, 0), S.laminate(), .003, 2)
    return [K.box_uv(slab, .52), _leaflet(), *_spares(), *_tools()] + [K.box(f'leg{i}{j}', (a-.02, b-.02, -height),
                                          (a+.02, b+.02, -top-.0002), leg)
                                    for i, a in enumerate((-x+.06, x-.06))
                                    for j, b in enumerate((-y+.06, y-.06))]


def _leaflet():
    # Accordion folds and slightly lifted ends of a single sheet.
    folds = [(-.107, .0028), (-.101, .001), (-.081, 0), (-.054, .0001),
             (-.026, .0026), (0, .0041), (.027, .0016), (.054, 0), (.096, .0005), (.107, .002)]
    paper = K.extrude('leaflet', folds+[(x, z+.00026) for x, z in reversed(folds)],
                      -.073, .073, S.instructions(), axes='xzy')
    K.paint(paper, K.material('paper', (.96, .96, .93)), lambda p, n: n.z < .5)
    K.fit_uv(paper, (-.107, -.073), (.107, .073))
    return K.move(paper, (-.045, .193, 0), rot=(0, 0, -7))


def _spares():
    steel = K.material('spare_steel', (.77, .77, .77), .29, .8)
    white = K.material('nylon', (.96, .955, .94), .36)
    amber = K.material('latex', (.77, .49, .085), .58)
    parts = []
    for x, y, angle in [(-.143, .056, 17), (-.10, .075, -22)]:
        # Two concentric turns and the reverse bend of a Gem clip.
        path = [(.007, -.003, .00047)]
        for cx, r, start in [(-.009, .002, -1), (.010, .003, 1), (-.009, .004, -1)]:
            path.extend([(cx-start*r*sin(-pi*k/9), (r-.004)*.5+start*r*cos(pi*k/9), .00047)
                         for k in range(10)])
        path.append((.005, .004, .00047))
        clip = K.sweep('clip', path, K.circle(.00044, 6), steel, up=(0, 0, 1))
        parts.append(K.move(clip, (x, y, 0), (0, 0, angle)))
    gear = K.extrude('gear', [(r*cos(a), r*sin(a)) for i in range(38)
                               for j, r in enumerate((.0118, .0129, .0129, .0118))
                               for a in [(i+j/4)*2*pi/38]], 0, .002, white)
    for x, y in [(0, 0), (.006, 0), (-.006, 0), (0, -.006), (0, .006)]:
        K.cut(gear, _hole('h', .00135, -.001, .004, x, y, white, 12))
    hub = K.revolve('gear_hub', K.mm([(1.35, 1.95), (3.1, 1.99), (3.1, 5), (1.35, 5)]), white, 16)
    for piece in (gear, hub):
        parts.append(K.move(piece, (-.129, .019, 0)))
    for x, y, angle, length in [(-.142, -.012, -14, .033), (-.13, -.018, -17, .02)]:
        pin = K.revolve('axle', [(0, 0), (.001, 0), (.001, length), (0, length)], steel, 12)
        parts.append(K.move(K.move(pin, rot=(0, 90, 0)), (x, y, .001), (0, 0, angle)))
    band = K.revolve('band', K.mm([(31, 0), (32.5, 0), (32.5, 1.4), (31, 1.4)]), amber, 48)
    for v in band.data.vertices:
        v.co.x *= 1.1
        v.co.y *= .71
        v.co.x += 8*v.co.y*v.co.x
    parts.append(K.move(band, (.115, .170, 0), (0, 0, 21)))
    return parts


def _tools():
    rubber = K.material('tool_rubber', (.079, .065, .073), .47)
    red = K.material('tool_grip', (.68, .077, .085), .38)
    steel = K.material('chrome', (.81, .8, .77), .24, .87)
    parts = []
    for i, (x, y, angle) in enumerate([(.096, -.083, 26), (.306, -.095, 106)]):
        # Pocket Phillips screwdriver and insulated driver. Axial dimensions in mm.
        size = (1, 1.45)[i]
        for name, mat, profile in [
                ('grip', red if i else rubber, [(0, 0), (2.5, 0), (3.4, 1), (3.4, 15), (3, 24),
                                                (3.4, 33), (3.4, 39), (2.8, 40), (0, 40)]),
                ('shank', steel if not i else rubber, [(0, 40), (1.35, 40), (1.35, 68), (1.03, 69),
                                                        (.7, 71), (.3, 72), (0, 72)]),
                ('collar', rubber, [(2.9, 32), (3.65, 32), (3.65, 34), (3.3, 34)])]:
            ob = K.revolve(name, [(r*size/1000, z*size/1000) for r, z in profile], mat, 16)
            K.move(ob, rot=(0, 90, 0))
            parts.append(K.move(ob, (x, y, .00365*size), (0, 0, angle)))
    # Offcut from the laser sheet at the far right, empty slot for the arm.
    scrap = K.box('offcut', (-.015, -.094, 0), (.015, .094, .003), _wood())
    for x in (-.006, .007):
        K.cut(scrap, K.box('waste', (x-.005, -.088, -.001), (x+.005, .088, .004), _wood()))
    parts.append(K.move(S.plywood(scrap), (.31, .135, 0), (0, 0, -4)))

    # Solder bobbin with a stepped flange, a hollow core and the free end of the solder.
    blue = K.material('reel', (.055, .135, .42), .3)
    solder = K.material('solder_roll', (.61, .59, .53), .33, .78)
    bobbin = K.revolve('spool', K.mm([(8, 0), (31, 0), (31, 2), (13, 2), (13, 41),
                                       (31, 41), (31, 43), (8, 43)]), blue, 44)
    K.paint(bobbin, S.reel_label(), lambda p, n: n.z > .99 and p.z > .042)
    K.fit_uv(bobbin, (-.031, -.031), (.031, .031))
    wire = K.revolve('solder_roll', K.mm([(13, 2), (26, 2), (26, 4), (25, 4), (25, 35),
                                          (24, 35), (24, 39), (21, 41), (13, 41)]), solder, 38)
    for ob in (bobbin, wire):
        parts.append(K.move(ob, (.204, .226, 0)))
    path = [(.182, .214, .025), (.190, .204, .026), (.213, .199, .024),
            (.236, .194, .017), (.25, .18, .012), (.274, .177, .004)]
    parts.append(K.sweep('solder_tail', K.smooth(path, 4), K.circle(.0007, 6), steel, up=(0, 0, 1)))
    return parts


@K.model
def plot_room():
    """Private workshop. Only the worktop is visible in the source. Surroundings inferred."""
    paint = K.material('warm_plaster', (.88, .86, .81), .85)
    blue = K.material('drawer_frame', (.17, .22, .28), .43)
    grey = K.material('drawer', (.50, .56, .57), .42)
    floor = K.material('linoleum', (.36, .32, .29), .54)
    parts = [K.box('floor', (-2, -2, -.10), (2, 1.52, 0), floor),
             K.box('ceiling', (-2, -2, 2.58), (2, 1.52, 2.68), paint),
             K.box('back', (-2, 1.52, 0), (2, 1.62, 2.58), paint),
             K.box('front', (-2, -2.1, 0), (2, -2, 2.58), paint)]
    for x in (-2.05, 2.05):
        parts.append(K.box('wall', (x-.05, -2, 0), (x+.05, 1.52, 2.58), paint))
    parts.append(K.box('parts_cabinet', (-.76, 1.06, .08), (.76, 1.51, .86), blue, .009, 1))
    for x in (-.5, 0, .5):
        for i in range(4):
            z = .1+i*.187
            parts += [K.box('drawer', (x-.244, 1.04, z), (x+.244, 1.06, z+.178), grey, .003, 1),
                      K.box('pull', (x-.085, 1.015, z+.13), (x+.085, 1.04, z+.147), blue, .002, 1)]
    for i, (x, y, flux, color) in enumerate([(.58, -.12, 20, (1., .974, .91)),
                                             (-.64, -.4, 16, (.91, .935, 1.)),
                                             (.15, .82, 13, (.98, .99, 1.))]):
        lamp = K.material(f'strip_{i}', color, emit=flux)
        parts += [K.box('case', (x-.105, y-.48, 2.23), (x+.105, y+.48, 2.58), paint),
                  K.box('diffuser', (x-.097, y-.47, 2.21), (x+.097, y+.47, 2.23), lamp)]
    return parts
