"""Pressure cooker. Sizes and where they come from stand in the sims."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


def rod(name, a, b, r, mat, n=12, rings=1):
    """A round bar from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b-a)/np.linalg.norm(b-a)
    up = (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)
    return K.sweep(name, [tuple(a+(b-a)*t) for t in np.linspace(0, 1, rings+1)], K.circle(r, n), mat, up=up)


# --- the weight on the valve of a pressure cooker (HD-EPIC P04-20240415-184003, CC BY-NC 4.0)
LID = .150                                               # the middle of the lid above the pot's foot


@K.model
def aluminium_cooker(stem=.0036, head=.0043, pin=.026, R=.0985, body=.080):
    """Aluminium pressure cooker with its lid on. Origin: middle of its foot; both handles towards -x. In the middle of the lid the steam pipe: a stem with a slightly wider head."""
    alu, black = K.material('pressure_alu', (.70, .70, .71), .30, .75), K.material('pressure_bakelite', (.035, .032, .032), .38)
    blue = K.material('pressure_blue', (.10, .38, .62), .35)
    pot = K.revolve('pot', [(0, 0), (.030, 0), (.060, 0), (body-.006, 0), (body-.001, .003), (body, .009), (body, .050),
                            (body, .104), (R-.006, .110), (R-.001, .1115), (R, .1145), (R-.001, .1175), (R-.010, .1195),
                            (R-.0125, .1225), (R-.0135, .1310), (R-.0165, .1390), (R-.0235, .1445), (.060, .1470),
                            (.040, .1485), (.020, .1497), (0, .1500)], alu, 72)
    z = LID-.0006
    pipe = K.revolve('pipe', [(0, z), (.0075, z), (.0075, z+.0022), (stem+.0008, z+.0030), (stem, z+.0040), (stem, z+.009),
                              (stem, z+pin*.55), (stem, z+pin-.0070), (head, z+pin-.0062), (head, z+pin-.0018),
                              (head-.0016, z+pin), (0, z+pin)], alu, 24)
    K.paint(pipe, blue, lambda c, n: c.z > z+pin-.0068)
    upper = K.box('lid_handle', (-.255, -.0165, .1190), (-.078, .0165, .1400), black, .006, 3)
    lower = K.box('pot_handle', (-.258, -.0165, .0900), (-.074, .0165, .1165), black, .006, 3)
    badge = K.move(K.revolve('badge', [(0, 0), (.0105, 0), (.0105, .0006), (0, .0006)], K.material('pressure_badge', (.62, .55, .36), .5), 24),
                   (.044, .006, .1484))
    return [K.join(pot, pipe), upper, lower, badge]


@K.model
def black_weight(bore=.0050, seat=.0220, r=.0170, high=.0300, stub=.0090, neck=.0072):
    """The cooker's weight: a black cap on a metal core that sticks out below it; in the core a blind hole. Origin: middle of the core's lower end, the way it sits on the pipe."""
    black, steel = K.material('pressure_cap', (.030, .028, .028), .36), K.material('pressure_core', (.74, .73, .70), .30, .7)
    dark = K.material('pressure_hole', (.20, .19, .18), .5, .3)
    top = stub+high
    ob = K.revolve('cap', [(0, seat), (bore*.5, seat), (bore, seat-.0025), (bore, seat*.70), (bore, seat*.45),
                           (bore, seat*.22), (bore, .0010), (bore+.0009, 0), (neck-.0008, 0), (neck, .0008),
                           (neck, stub*.5), (neck, stub),
                           (r-.0012, stub), (r, stub+.0012), (r, stub+.005), (r, stub+.010), (r, stub+.015), (r, stub+.020),
                           (r, top-.0045), (r-.0015, top-.0012), (r-.0040, top), (0, top)], black, 36)
    K.paint(ob, steel, lambda c, n: c.z < stub+.0001 and np.hypot(c.x, c.y) < neck+.0001 and (n.z < -.3 or n.x*c.x+n.y*c.y > 0))
    K.paint(ob, dark, lambda c, n: np.hypot(c.x, c.y) < bore+.0001 and c.z > .0012 and c.z < seat+.001)
    return [ob]


@K.model
def steel_grid(long=.500, step=.040, bars=8, r=.0030, z=.025):
    """Wire grid of steel: eight long bars on two cross bars with black rubber feet. Origin: under the middle; the bars run along x, their tops z high."""
    steel, rubber = K.material('pressure_steel', (.72, .72, .73), .25, .85), K.material('pressure_rubber', (.03, .03, .03), .7)
    out, w = [], step*(bars-1)
    for i in range(bars):
        out.append(rod(f'bar{i}', (-long/2, i*step-w/2, z-r), (long/2, i*step-w/2, z-r), r, steel, 12, 10))
    for i, x in enumerate((-long*.36, long*.36)):
        out.append(rod(f'cross{i}', (x, -w/2-.012, z-3*r+.0003), (x, w/2+.012, z-3*r+.0003), r*.95, steel, 12, 4))
        for j, y in enumerate((-w/2+.020, w/2-.020)):
            out.append(K.move(K.revolve(f'foot{i}{j}', [(0, 0), (.0075, 0), (.0075, z-3*r-.001), (0, z-3*r-.001)], rubber, 16), (x, y, 0)))
    return out


@K.model
def pressure_cooker_kitchen(board=(-.225, .235, -.105, .400), thick=.030, back=.520):
    """Grey worktop with a tiled wall behind it, a thick bamboo board lying on it, a white cutting board with grey edges leaning on the wall, an induction hob on the right. Origin: on the worktop."""
    grey, wood = K.material('pressure_top', (.60, .57, .55), .5), K.material('pressure_bamboo', (.80, .55, .29), .5)
    wall = K.material('pressure_wall', (.71, .68, .66), .7)
    white, edge = K.material('pressure_white', (.89, .88, .90), .5), K.material('pressure_edge', (.32, .32, .33), .6)
    glass = K.material('pressure_glass', (.03, .03, .035), .12)
    steel, front = K.material('pressure_hobside', (.72, .72, .72), .35, .5), K.material('pressure_front', (.82, .81, .79), .6)
    a, b, c, d = board
    parts = [K.box('worktop', (-1.10, -.125, -.040), (1.10, back, 0), grey, .003, 2),
             K.box('wall', (-1.6, back+.0002, -.90), (1.6, back+.06, 1.3), wall),
             K.box('cupboards', (-1.10, -.095, -.90), (1.10, back, -.0402), front),
             K.box('bamboo', (a, c, .0001), (b, d, thick), wood, .004, 2)]
    for i, y in enumerate(np.linspace(c, d, 5)[1:-1]):   # the joints between its strips
        parts.append(K.box(f'strip{i}', (a+.004, y-.0006, thick-.001), (b-.004, y+.0006, thick+.0001), K.material('pressure_joint', (.62, .40, .19), .6)))
    lean = K.extrude('white_board', K.rounded_rect((-.205, 0), (.205, .285), .025, 6), 0, .009, white, .002, 2)
    K.paint(lean, edge, lambda q, n: abs(q.x) > .172)
    parts.append(K.move(lean, (-.035, back-.070, .0035), (78, 0, 0)))
    parts += [K.box('hob', (.470, .060, .0002), (.760, .430, .050), steel, .006, 3),
              K.box('hob_glass', (.478, .066, .0498), (.752, .424, .0540), glass, .002, 2)]
    parts.append(K.move(K.revolve('ring', [(.088, 0), (.090, 0), (.090, .0004), (.088, .0004)], K.material('aluminium_ring', (.55, .55, .56), .4), 48),
                        (.615, .285, .0540)))
    parts += [K.box('switches', (-.05, back-.008, .345), (.10, back, .435), steel, .002, 2),
              K.box('red_switch', (-.035, back-.012, .372), (-.012, back-.0078, .412), K.material('pressure_red', (.80, .05, .05), .4))]
    return parts


@K.model
def shell(half=(2.2, 2.6), floor=-.90, high=1.55, back=.62, rgb=(.80, .78, .75), light=13.):
    """Plain room: floor, walls, ceiling, two long lamps under it. z = 0 is the table's top; the back wall at y = back."""
    wall, ground = K.material('pressure_plaster', rgb, .85), K.material('pressure_floor', (.46, .42, .38), .7)
    lamp = K.material('pressure_lamp', (1., .97, .93), .5, emit=light)
    w, d = half
    f = back-2*d
    parts = [K.box('floor', (-w-.1, f-.1, floor-.05), (w+.1, back+.1, floor), ground), K.box('ceiling', (-w-.1, f-.1, high), (w+.1, back+.1, high+.05), wall),
             K.box('back_wall', (-w-.1, back, floor), (w+.1, back+.1, high), wall), K.box('front_wall', (-w-.1, f-.1, floor), (w+.1, f, high), wall),
             K.box('left_wall', (-w-.1, f, floor), (-w, back, high), wall), K.box('right_wall', (w, f, floor), (w+.1, back, high), wall)]
    for i, y in enumerate((back-.62, back-1.75)):
        parts.append(K.box(f'lamp{i}', (-.65, y-.10, high-.045), (.65, y+.10, high-.005), lamp))
    return parts


# --- the writing brush and its rack (RH20T task_0045, scene 4, cfg3 episode 162, CC BY-SA 4.0)
@K.model
def clear_brush():
    """Writing brush with its clear cap on, 241 mm. Origin: at the end with the cord, the brush along -z (it hangs like that). The cord is a cable of the scene; its ends come out of the small neck."""
    black, white = K.material('pressure_lacquer', (.02, .02, .022), .18), K.material('pressure_label', (.93, .90, .82), .5)
    brown, red = K.material('pressure_cane', (.50, .20, .06), .35), K.material('pressure_band', (.62, .10, .08), .5)
    cap, hair = K.material('pressure_clear', (.86, .90, .90), .25, clear=.8), K.material('pressure_hair', (.80, .78, .72), .8)
    r = [(0, -.1740), (.0036, -.1740), (.0040, -.1735), (.0041, -.1560), (.0041, -.1555)]
    z = [-.150-.005*k for k in range(-1, 0)]
    stick = r+[(.0040, -.1550)]+[(.0041, -.150+.005*k) for k in range(18)]+[(.0043, -.0598)]+[(.0043, -.055+.005*k) for k in range(7)]+[(.0043, -.0240),
            (.0042, -.0200), (.0042, -.0100), (.0036, -.0065), (.0022, -.0052), (.0020, -.0040), (.0020, -.0004),
            (.0016, 0), (0, 0)]
    b = K.revolve('stick', stick, brown, 20)
    K.paint(b, black, lambda c, n: c.z > -.0242 or c.z < -.1552)
    K.paint(b, white, lambda c, n: -.0598 < c.z < -.0242)
    K.paint(b, red, lambda c, n: -.0550 < c.z < -.0500)
    c = K.revolve('clear_cap', [(.0042, -.1580), (.0049, -.1580), (.0049, -.1650), (.0047, -.1900), (.0044, -.2150),
                                (.0040, -.2405), (.0036, -.2410), (0, -.2410), (0, -.2400), (.0031, -.2396),
                                (.0033, -.2150), (.0036, -.1900), (.0038, -.1745), (.0042, -.1735)], cap, 20)
    return [b, c, K.revolve('hair', [(0, -.2320), (.0010, -.2250), (.0024, -.2050), (.0031, -.1850), (.0031, -.1745), (0, -.1742)], hair, 12)]


PEG, BEAM = .0366, .3375                                 # from peg to peg; the middle of the beam above the mat (the pegs' axes are 8 mm lower)


@K.model
def brush_rack(neck=.0021, bulb=.0038, long=.018, thick=.014, tall=.018):
    """Black wooden rack for writing brushes: a beam with dragon heads on two legs, six turned pegs on one side (-y) and five on the other. Origin: on the mat, below the middle of the beam; the beam along x."""
    wood, dark = K.material('pressure_ebony', (.075, .070, .068), .42), K.material('pressure_pegs', (.10, .095, .092), .30)
    t, z = thick/2, BEAM
    parts = [K.box('beam', (-.140, -t, z-tall/2), (.140, t, z+tall/2), wood, .0015, 2)]
    for s in (-1, 1):
        head = [(.138, z-.009), (.150, z-.010), (.166, z-.004), (.186, z-.003), (.198, z+.003), (.196, z+.009),
                (.184, z+.010), (.194, z+.016), (.188, z+.022), (.172, z+.018), (.160, z+.026), (.152, z+.018),
                (.138, z+.012)]
        o = [(s*x, y) for x, y in head]
        parts.append(K.extrude(f'dragon{s}', o if s > 0 else o[::-1], -.008, .008, wood, .0015, 2, 'xzy'))
        leg = K.revolve(f'leg{s}', [(0, .018), (.0075, .018), (.0085, .030), (.0060, .050), (.0085, .075), (.0060, .082),
                                    (.0075, .100), (.0075, .200), (.0070, z-tall/2-.012), (.0085, z-tall/2-.006),
                                    (.0070, z-tall/2-.0002), (0, z-tall/2-.0002)], wood, 24)
        parts.append(K.move(leg, (s*.124, 0, 0)))
        foot = [(-.068, 0), (-.046, 0), (-.040, .006), (.040, .006), (.046, 0), (.068, 0), (.066, .010), (.045, .014),
                (.030, .030), (.012, .036), (-.012, .036), (-.030, .030), (-.045, .014), (-.066, .010)]
        parts.append(K.move(K.extrude(f'foot{s}', foot, -.007, .007, wood, .001, 1, 'xzy'), (s*.124, 0, 0), (0, 0, 90)))
    parts.append(K.box('rail', (-.117, -.005, .066), (.117, .005, .080), wood, .001, 1))
    prof = [(0, -.004), (neck+.0008, -.004), (neck+.0008, .0022), (neck, .0030), (neck, .0055), (neck, .0080),
            (neck+.0004, .0092), (bulb-.0006, .0108), (bulb, .0128), (bulb-.0003, .0145), (bulb-.0014, .0163),
            (.0011, .0176), (0, long)]
    for side, ks in ((-1, range(6)), (1, range(1, 6))):
        for k in ks:
            parts.append(K.move(K.revolve(f'peg{side}_{k}', prof, dark, 20), ((k-2.5)*PEG, side*t, z-.008), (-90*side, 0, 0)))
    return parts


def _painting(path):
    """The mat: a dark blue evening over a red and yellow sky, as far as it matters."""
    from PIL import Image, ImageDraw, ImageFilter
    w, h = 900, 700
    im = Image.new('RGB', (w, h), (20, 28, 40))
    d, rng = ImageDraw.Draw(im), np.random.default_rng(4)
    for i, c in enumerate(((24, 50, 88), (20, 96, 128), (70, 160, 170), (226, 176, 140), (232, 110, 70), (238, 190, 70))):
        d.polygon([(380+90*i, 0), (w, 0), (w, h), (250+100*i, h)], fill=c)
    im = im.filter(ImageFilter.GaussianBlur(22))
    d = ImageDraw.Draw(im)
    for i in range(46):
        x, y = rng.uniform(420, 860), rng.uniform(60, 640)
        d.polygon([(x, y), (x+rng.uniform(40, 120), y+rng.uniform(-14, 14)), (x+30, y+rng.uniform(4, 12))],
                  fill=[(24, 40, 70), (190, 50, 70), (30, 120, 150)][i % 3])
    im.save(path)
    return path


@K.model
def painted_mat(size=(.90, .70)):
    """Printed cloth mat on a grey table with grooves. Origin: on the mat, in its middle."""
    w, d = size
    top = K.box('mat', (-w/2, -d/2, -.003), (w/2, d/2, 0), K.material('pressure_mat', rough=.75, image=_painting(K.TEX/'pressure_mat.png')), .001, 1)
    grey, dark = K.material('pressure_table', (.62, .63, .63), .45, .3), K.material('pressure_groove', (.20, .20, .21), .7)
    parts = [K.fit_uv(top, (-w/2, -d/2), (w/2, d/2)), K.box('table', (-.70, -.55, -.043), (.70, .55, -.0032), grey, .002, 2)]
    return parts+[K.box(f'groove{i}', (-.70, y-.004, -.0040), (.70, y+.004, -.0030), dark) for i, y in enumerate((-.52, -.46, -.40, .40, .46, .52))]+[
        K.box(f'table_leg{i}', (x-.03, y-.03, -.90), (x+.03, y+.03, -.0432),
              grey) for i, (x, y) in enumerate(((-.64, -.49), (.64, -.49), (-.64, .49), (.64, .49)))]


# --- the ladle and the rail over the cooker (HD-EPIC P05-20240425-173353, CC BY-NC 4.0). The rail's axis is y = 0, z = 0 of these models; +y is the wall, 75 mm behind it
RAIL, WIRE, LOOP, LOW, TIP = .0060, .0017, .0125, .0514, .0090     # radius of the rail, of the hooks' wire, of the lower loop (wire's middle); its middle's depth below the rail; end of the wire above that
WALL = .075


@K.model
def brass_hook():
    """S hook of 3.4 mm brass wire, 75 mm high, as it hangs on the rail; its wide lower loop opens to the front (-y)."""
    up = RAIL+WIRE+.0003
    pts = [(up*cos(radians(a)), up*sin(radians(a))) for a in range(-30, 181, 10)]
    pts += [(-up, -.004), (-up*.90, -.012), (-.0035, -.0230), (.0050, -.0330), (LOOP*.90, -LOW+.0095), (LOOP, -LOW+.0030)]
    pts += [(LOOP*cos(radians(a)), -LOW+LOOP*sin(radians(a))) for a in range(0, -181, -12)]+[(-LOOP*1.02, -LOW+TIP*.5), (-LOOP*1.05, -LOW+TIP)]
    fine = []
    for q in K.smooth([(0, y, z) for y, z in pts], 4):
        if not fine or (q-fine[-1]).length > .0022:
            fine.append(q)
    return [K.sweep('hook', fine, K.circle(WIRE, 10), K.material('pressure_brass', (.62, .47, .25), .35, .8), (1, 0, 0))]


@K.model
def ladle(wide=.0055, tall=.0090, wire=.0015, r=.0062, long=.232, bowl=.045):
    """Steel soup ladle, 31 cm, with a wire eye at the end of its tube handle. Origin: middle of the eye; the handle along -z, the eye's opening along y, the bowl opens to -y and up."""
    steel, dark = K.material('ladle', (.78, .78, .79), .22, .9), K.material('pressure_seal', (.05, .05, .05), .6)
    a, b = wide+wire, tall+wire
    eye = [(-.0030, 0, -.0170),
           (-.0040, 0, -.0125)]+[(-a*cos(radians(t)), 0, b*sin(radians(t))) for t in range(-45, 226, 15)]+[(.0040, 0, -.0125),
           (.0030, 0, -.0170)]
    ring = K.sweep('eye', eye, K.circle(wire, 10), steel, (0, 1, 0))
    prof = [(0, -.150), (.0045, -.1495), (r-.0005, -.1480)]+[(r, -.146+.005*k) for k in range(25)]+[(r, -.0235),
            (r-.0008, -.0225), (r-.0008, -.0215), (r-.0006, -.0205), (r-.0006, -.0165), (r-.0018, -.0140), (0, -.0135)]
    tube = K.revolve('tube', prof, steel, 20)
    K.paint(tube, dark, lambda c, n: -.0226 < c.z < -.0204)
    rod_ = K.sweep('rod', [(0, 0, -.148), (0, .0005, -.170), (0, .0010, -.195), (0, .0010, -.215), (0, .0005, -long)],
                   [(.0032*sin(t), .0050*cos(t)) for t in (2*pi*(k+.5)/12 for k in range(12))], steel, (0, 1, 0))
    cup = [(0, -.0340), (.0140, -.0325), (.0260, -.0270), (.0355, -.0180), (.0415, -.0085), (bowl-.001, -.0004),
           (bowl, .0004), (bowl-.0010, .0012), (bowl-.0032, .0004), (.0395, -.0080), (.0338, -.0165), (.0246, -.0250),
           (.0132, -.0303), (0, -.0318)]
    d = K.revolve('bowl', cup, steel, 40)
    K.move(d, (0, -.6*bowl+.0010, -long-.8*bowl+.006), (degrees_(.8, .6), 0, 0))
    return [K.join(K.join(ring, tube), rod_), d]


def degrees_(s, c):
    """The turn about x that takes z to (0, -s, c)."""
    return float(np.degrees(np.arctan2(s, c)))


def _strap(name, w, thick, end, mat, hole=.0050):
    """Flat strap hanging from z = 0, the middle of its hole."""
    ring = K.move(K.revolve(name, [(hole, -thick/2), (w/2, -thick/2), (w/2, thick/2), (hole, thick/2)], mat, 28), rot=(90, 0, 0))
    return K.join(ring, K.box(name+'_', (-w/2+.0003, -thick/2+.0001, end), (w/2-.0003, thick/2-.0001, -hole-.0004), mat))


@K.model
def hanging_turner():
    """Fish slice: a bright strap with a hole, rivets, a brown grip and a steel blade. Origin: middle of the hole, hanging along -z."""
    steel, brown = K.material('pressure_bright', (.86, .86, .87), .25, .7), K.material('pressure_rosewood', (.30, .14, .07), .4)
    s = _strap('strap', .0154, .0024, -.200, steel)
    parts = [K.join(s, K.box('blade', (-.0375, -.0011, -.290), (.0375, .0011, -.198), steel)),
             K.box('grip', (-.0090, -.0060, -.175), (.0090, .0060, -.098), brown, .003, 2)]
    return parts


@K.model
def painted_strip():
    """A flat tool with a painted handle. Origin: middle of the hole, hanging along -z."""
    c = [K.material(f'pressure_paint{i}', x, .4) for i, x in enumerate(((.88, .72, .34), (.80, .22, .10), (.30, .52, .22), (.90, .84, .66)))]
    s = _strap('strip', .0144, .0030, -.182, c[0])
    s = K.join(s, K.box('strip2', (-.0066, -.0012, -.186), (.0066, .0012, -.182+.001), c[0]))
    return [s]+[K.box(f'patch{i}', (-.0069, -.00175, -.020-.022*i-.017), (.0069, .00175, -.020-.022*i), c[(1, 2, 3, 1, 2, 0, 1)[i]]) for i in range(7)]


@K.model
def hearth(rail=1.05, top=-.80, front=-.33):
    """What stands and hangs around the rail: a wooden shelf on a red-brown bracket, the iron rail ending in it (x = 0), under it a brick arch over a blue tiled hearth with a black cooker; right of the bracket a sieve and tea towels."""
    M = K.material
    wood, red = M('pressure_shelf', (.52, .28, .13), .5), M('pressure_bracket', (.26, .10, .07), .55)
    iron, white = M('pressure_iron', (.16, .15, .14), .45, .6), M('pressure_chimney', (.82, .82, .84), .8)
    brick, tile = M('pressure_brick', (.36, .15, .10), .85), M('pressure_tile', (.03, .04, .22), .25)
    black, cream = M('pressure_enamel', (.025, .025, .028), .2), M('pressure_oven', (.80, .79, .76), .35)
    parts = [K.box('shelf', (-1.30, WALL-.215, .070), (.125, WALL-.0002, .100), wood, .003, 2), rod('rail', (-rail, 0, 0), (.004, 0, 0), RAIL, iron, 20, 60)]
    side = [(WALL-.0002, .0698), (WALL-.0002, -.140), (.045, -.140), (.030, -.118), (.004, -.062), (-.030, -.012),
            (-.062, .022), (-.082, .050), (-.088, .0698)]
    parts.append(K.extrude('bracket', side, 0, .024, red, .0015, 1, axes='yzx'))
    parts += [K.box('board', (-.052, WALL-.022, -.155), (0-.0002, WALL-.0002, .0698), red, .001, 1),
              K.box('far_bracket', (-rail-.024, -.030, -.10), (-rail, WALL-.0002, .0698), red)]
    # the chimney breast, open below the arch
    x0, half, spring, rise = -.56, .50, -.40, .16
    arch = lambda x: spring+rise*(1-((x-x0)/half)**2)
    X = np.linspace(x0-half, x0+half, 17)
    o = [(-1.60, .70), (-1.60, top-.10), (x0-half, top-.10)]+[(x, arch(x)) for x in X]+[(x0+half, top-.10), (.60, top-.10), (.60, .70)]
    parts.append(K.extrude('chimney', o, WALL, WALL+.12, white, axes='xzy'))
    for i in range(14):
        x = x0-half+.036+i*(2*half-.072)/13
        t = np.degrees(np.arctan(-2*rise*(x-x0)/half**2))
        parts.append(K.move(K.box(f'brick{i}', (-.031, WALL-.004, .004), (.031, WALL+.02, .200 if i % 2 else .097), brick, .002, 1),
                            (x, 0, arch(x)), (0, -t, 0)))
        if not i % 2:
            parts.append(K.move(K.box(f'brick_{i}', (-.031, WALL-.004, .107), (.031, WALL+.02, .200), brick, .002, 1), (x, 0, arch(x)), (0, -t, 0)))
    parts += [K.box('tiles', (x0-half-.05, WALL+.45, top-.10), (x0+half+.05, WALL+.50, spring+rise+.1), tile),
              K.box('tiles_l', (x0-half-.05, WALL+.1201, top-.10), (x0-half, WALL+.45, spring+rise+.1), tile),
              K.box('tiles_r', (x0+half, WALL+.1201, top-.10), (x0+half+.05, WALL+.45, spring+rise+.1), tile),
              K.box('cooker', (x0-half+.004, front, top-.04), (x0+half-.004, WALL+.44, top), black, .006, 2),
              K.box('oven', (x0-half+.01, front+.02, top-.90), (x0+half-.01, WALL+.44, top-.0402), cream, .004, 2)]
    # right of the bracket, for the eye and as things in the way
    grey, cloth, blue = M('pressure_mesh', (.45, .46, .48), .5, .5), M('pressure_towel', (.62, .05, .06), .9), M('pressure_stripes', (.12, .20, .42), .9)
    parts += [K.move(K.revolve('sieve', [(.094, -.004), (.100, -.004), (.100, .004), (.094, .004)], grey, 40), (.150, .010, -.265), (90, 0, 0)),
              K.move(K.revolve('net', [(0, -.0008), (.0945, -.0008), (.0945, .0008), (0, .0008)], grey, 40), (.150, .010, -.265), (90, 0, 0)),
              rod('sieve_handle', (.150, .010, -.168), (.150, .010, .015), .003, grey),
              rod('sieve_hook', (.150, .010, .012), (.150, .010, .0705), .0017, black),
              K.box('towel', (.262, -.020, -.360), (.320, .020, .040), cloth, .006, 2),
              K.box('towel2', (.325, -.015, -.560), (.400, .030, .040), blue, .006, 2)]
    return parts


# --- a silicon wafer into its cassette with tweezers (YouTube GOnVmfyR_Ig, nano@stanford, Creative Commons Attribution)
PITCH, FIRST, DEEP, NARROW = .00476, .01397, .0508, .0462        # from slot to slot; the first slot behind the front end; half the width from pocket to pocket, from tooth to tooth
CASE = (.1422, .116, .110)                               # length (y), width (x), height


@K.model
def wafer(r=.050, thick=.000525, flat=.0325):
    """Silicon wafer, 100 mm, with its flat at the bottom. Origin in the middle; it stands upright, x across, thickness along y."""
    grey = K.material('pressure_silicon', (.36, .36, .41), .28, .45)
    h, c = thick/2, .00012
    ring = [r-c, r-.003, r-.006, r-.009, r-.012, r-.017, .024, .012]
    ob = K.revolve('wafer', [(0, -h)]+[(x, -h) for x in ring[::-1]]+[(r, -h+c), (r, h-c)]+[(x, h) for x in ring]+[(0, h)], grey, 96)
    K.move(ob, rot=(90, 0, 0))
    return [K.cut(ob, K.box('flat', (-.03, -.01, -.06), (.03, .01, -(r*r-flat*flat/4)**.5), grey))]


@K.model
def green_tweezers(hinge=.068, tip=.064, wide=.0062, paddle=.0125, long=.018):
    """Wafer tweezers, 132 mm, green plastic on the tips, shut on a wafer. Origin where the jaws hold them; the tips point to -z, the legs lie side by side along x.
    One leg turns about the closed end; its lower part gives way sideways on a spring, as both real legs together do when they bend."""
    steel, green = K.material('pressure_tw_steel', (.60, .58, .55), .3, .9), K.material('pressure_tw_green', (.05, .36, .10), .5)
    line = [(hinge, .0008), (hinge-.006, .0010), (.050, .0018), (.036, .0025), (.022, .0029), (.011, .0030), (.0055, .0030),
            (0, .0030), (-.0055, .0030), (-.011, .0030), (-.013, .0030), (-.020, .0028), (-.032, .0023),
            (-tip+long+.002, .0018)]
    part = lambda name, s, rows: K.loft(name, rows if s > 0 else [r[::-1] for r in rows], steel if 'tip' not in name else green)
    shank = lambda s, line: [[(s*(x+dx), y, z) for dx, y in ((-.0006, -wide/2), (-.0006, -wide/6), (-.0006, wide/6),
                               (-.0006, wide/2), (.0006, wide/2), (.0006, wide/6), (.0006, -wide/6),
                               (.0006, -wide/2))] for z, x in line]

    def end(name, s):
        ins, thick = .000265, .0011
        rows = [[(s*(ins+(thick if k else 0)), y, z) for k, y in ((0, -w/2), (0, -w/6), (0, w/6), (0, w/2), (1, w/2), (1, w/6), (1, -w/6), (1, -w/2))]
                for z, w in ((-tip+long+.007, .0066), (-tip+long, .0070), (-tip+.0125, paddle*.92), (-tip+.0095, paddle),
                             (-tip+.0063, paddle), (-tip+.0032, paddle), (-tip, paddle))]
        rows[0] = [(x+s*.0010, y, z) for x, y, z in rows[0]]
        return part(name, s, rows)
    still = K.join(part('leg', -1, shank(-1, line)), end('leg_tip', -1))
    turns = part('spring', 1, shank(1, line[:11]))
    front = K.join(part('bend', 1, shank(1, line[10:])), end('bend_tip', 1))
    K.move(turns, (0, 0, -hinge))
    turns.location = (0, 0, hinge)
    return [still, turns, front], {'spring': dict(joint='hinge', axis=[0., -1., 0.], limits=[-.070, .075], q0=0.),
            'bend': dict(joint='slide', axis=[1., 0., 0.], limits=[0., .012], q0=0., on='spring')}


def _comb(z, x0, x1, back, sharp=0.):
    """One side wall at height z, from above: the inner side with its 25 pockets (their floor x0 from the middle, the teeth's ends x1), the outer side `back` from the middle. Towards +x."""
    l = CASE[0]
    o = [(back, 0), (back, l), (x1, l)]
    for k in range(24, -1, -1):
        y = FIRST+k*PITCH
        a, b = .0008+sharp*.35, (PITCH-.0009)/2+sharp*.40
        o += [(x1, y+b), (x0, y+a), (x0, y-a), (x1, y-b)]
    return [(x, y-l/2, z) for x, y in o+[(x1, 0)]]


@K.model
def wafer_cassette():
    """White wafer cassette for 25 wafers of 100 mm, standing on its feet. Origin: on the bench, below its middle; the slots lie one behind the other along y, the first one behind the end with the crossbar (-y)."""
    white = K.material('pressure_pfa', (.90, .91, .93), .4)
    l, w, h = CASE
    lean = (DEEP-.0400)/(.045-.022)
    rows = [(h, DEEP, NARROW+.0016, .0538, .0009), (h-.006, DEEP, NARROW, .0538, 0), (.092, DEEP, NARROW, .0538, 0),
            (.078, DEEP, NARROW, .0538, 0), (.064, DEEP, NARROW, .0538, 0), (.054, DEEP, NARROW, .0538, 0),
            (.045, DEEP, NARROW, .0538, 0), (.036, DEEP-.009*lean, NARROW-.009*lean, .0538-.009*lean, 0),
            (.029, DEEP-.016*lean, NARROW-.016*lean, .0538-.016*lean, 0), (.022, .0400, .0354, .0432, 0)]
    parts = []
    for s in (-1, 1):
        loops = [[(s*x, y, z) for x, y, z in _comb(*r)] for r in rows]
        wall = K.loft(f'side{s}', loops if s > 0 else [q[::-1] for q in loops], white)
        parts += [wall, K.box(f'foot{s}', *[(min(a, b), y, z) if k == 0 else (max(a, b), y,
                z) for k, (a, b, y, z) in enumerate(((s*.0402, s*.0430, -l/2+.0002, 0), (s*.0402, s*.0430, l/2-.0002, .0224)))], white),
                  K.box(f'lip{s}', *[(f(s*.0530, s*w/2), y, z) for f, y, z in ((min, -l/2-.0008, h-.004), (max, l/2+.0008, h+.0002))], white, .0008, 1),
                  K.box(f'rib{s}', *[(f(s*.0500, s*.0560), y, z) for f, y, z in ((min, -l/2-.0010, .040), (max, -l/2+.0035, h-.001))], white, .0006, 1)]
        gusset = [(s*.0525, .034), (s*.0525, .074), (s*.0350, .060), (s*.0350, .0405)]
        parts.append(K.extrude(f'gusset{s}', gusset if s > 0 else gusset[::-1], -l/2, -l/2+.0025, white, axes='xzy'))
    parts += [K.box('plate', (-.0360, -l/2, .0405), (.0360, -l/2+.0025, .060), white),
              K.box('bar', (-.0480, -l/2-.0022, .040), (.0480, -l/2+.0027, .0455), white, .0008, 1)]
    dip = [(-.0525, .034), (-.040, .024), (.040, .024), (.0525, .034), (.0525, h-.002),
           (.0470, h-.002)]+[(.0455*cos(radians(a)), h+.004-.0455*sin(radians(a))) for a in range(10, 171, 10)]+[(-.0470, h-.002),
           (-.0525, h-.002)]
    parts.append(K.extrude('end', dip, l/2-.0030, l/2-.0002, white, axes='xzy'))
    return parts


@K.model
def dark_bench(half=(.75, .45)):
    """Dark steel bench of a clean room with a sheet of white paper. Origin: on its top."""
    steel, leg = K.material('dark_bench', (.20, .20, .23), .28, .75), K.material('pressure_bench_leg', (.55, .55, .56), .4, .6)
    paper = K.material('pressure_paper', (.92, .93, .95), .7)
    w, d = half
    sheet = K.box('paper', (-.15, -.105, .0002), (.15, .105, .0007), paper)
    return [K.box('top', (-w, -d, -.03), (w, d, 0), steel, .002, 2), K.move(sheet, (.16, -.27, 0),
                  (0, 0, 8))]+[K.box(f'leg{i}', (x-.02, y-.02, -.8998), (x+.02, y+.02, -.0302),
                  leg) for i, (x, y) in enumerate(((-w+.05, -d+.05), (w-.05, -d+.05), (-w+.05, d-.05), (w-.05, d-.05)))]


# --- a colander that clicks into its bowl (HD-EPIC P03-20240217-091657, CC BY-NC 4.0). r: from the axis both share; the two ears lie at +x and -x of either thing
TOP = .105                                               # the bowl's rim above the worktop; the colander's ears lie on it
SLOT = (.1155, .1240, .0140)                             # the slot in the rim: from r to r, half its length


@K.model
def colander_bowl():
    """White plastic bowl, 242 mm, its rim widened to a grip at +x and -x, each with a slot; into the slot sticks a tongue that gives way inwards. Origin: middle of its foot."""
    white = K.material('pressure_pp', (.90, .89, .86), .42)
    t = np.radians(np.linspace(0, 90, 13))
    out, inn = [(.050+.0652*sin(a), .0035+.0990*(1-cos(a))) for a in t], [(.048+.0650*sin(a), .0060+.0980*(1-cos(a))) for a in t]
    prof = [(0, .0015), (.046, .0015), (.047, 0), (.050, 0), (.0505, .0010)]+out[1:]+[(.1205, TOP-.0025),
            (.1212, TOP-.0018), (.1212, TOP-.0006), (.1206, TOP), (.1140, TOP)]+inn[::-1]+[(0, .0040)]
    b = K.revolve('bowl', prof, white, 96)
    tongues = []
    for s in (-1, 1):
        a = np.radians(np.linspace(-52, 52, 40))
        o = [(s*(.1180+.0150*cos(1.73*x)**1.0)*cos(x), (.1180+.0150*cos(1.73*x))*sin(x)) for x in a]
        i = [(s*.1170*cos(x), .1170*sin(x)) for x in a[::-1]]
        g = K.extrude(f'grip{s}', (o+i) if s > 0 else (o+i)[::-1], TOP-.0025, TOP, white, .0005, 1)
        b = K.join(b, g)
    for s in (-1, 1):
        lo, hi = sorted((s*SLOT[0], s*SLOT[1]))
        b = K.cut(b, K.box('slot', (lo, -SLOT[2], TOP-.0060), (hi, SLOT[2], TOP+.01), white))
        z = TOP-.0025
        side = [(.1172, z+.0001), (.1206, z+.0001), (.1210, z+.0005), (.1210, z+.0014), (.1201, z+.0024), (.1172, z+.0024)]
        o = [(s*x, h) for x, h in side]
        k = K.extrude('left' if s < 0 else 'right', o if s > 0 else o[::-1], -.0105, .0105, white, axes='xzy')
        tongues.append(k)
    return [b, *tongues], {'left': dict(joint='slide', axis=[1., 0., 0.], limits=[0., .0016], q0=0.),
            'right': dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .0016], q0=0.)}


def _sieve(path):
    """The colander from above: rings of short slits, a field of small holes in the middle. They are painted, not cut."""
    from PIL import Image, ImageDraw
    n, S = 2048, 2048/.256
    im = Image.new('RGB', (n, n), (232, 216, 192))
    d = ImageDraw.Draw(im)
    for r0, r1, m in ((.050, .058, 96), (.0605, .0695, 104), (.072, .081, 112), (.0835, .0920, 120), (.0945, .1010, 128)):
        for k in range(m):
            a = 2*pi*k/m
            d.line([(n/2+S*r*cos(a), n/2+S*r*sin(a)) for r in (r0, r1)], fill=(146, 122, 98), width=14)
    for i in range(1, 10):
        for k in range(6*i):
            a, r = 2*pi*k/(6*i), .0040*i
            x, y = n/2+S*r*cos(a), n/2+S*r*sin(a)
            d.ellipse((x-6, y-6, x+6, y+6), fill=(150, 126, 102))
    im.save(path)
    return path


@K.model
def cream_colander(deep=.091):
    """The bowl's colander, cream coloured, 220 mm, with two ears that lie on the bowl's rim; from each a leg with a hook hangs down. Origin: on its axis, at the ears' lower side."""
    cream = K.material('pressure_cream', rough=.45, image=_sieve(K.TEX/'pressure_sieve.png'))
    t = np.radians(np.linspace(0, 90, 13))
    out, inn = [(.042+.0680*sin(a), -deep+.002+(deep-.002)*(1-cos(a))) for a in t], [(.0415+.0663*sin(a), -deep+.0042+(deep-.0042)*(1-cos(a))) for a in t]
    prof = [(0, -deep+.0010), (.0380, -deep+.0010), (.0385, -deep), (.0415, -deep),
            (.0420, -deep+.0008)]+out[1:]+[(.1100, .0036), (.1096, .0040), (.1082, .0040),
            (.1078, .0036)]+inn[::-1]+[(0, -deep+.0030)]
    b = K.revolve('colander', prof, cream, 96)
    leg = [(.1090, .0001), (.1216, .0001), (.1216, -.0028), (.1203, -.0039), (.1203, -.0045), (.1216, -.0064),
           (.1228, -.0066), (.1234, -.0061), (.1234, .0014), (.1228, .0020), (.1090, .0020)]
    for s in (-1, 1):
        o = [(s*x, z) for x, z in leg]
        b = K.join(b, K.extrude(f'ear{s}', o if s > 0 else o[::-1], -.0125, .0125, cream, axes='xzy'))
    return [K.fit_uv(b, (-.128, -.128), (.128, .128))]


@K.model
def oak_counter(front=-.22, back=.46):
    """Oak worktop on white cupboards before a white wall; at its back a rice cooker, a red kettle and a grey microwave oven, right a steel sink's edge. Origin: on the worktop."""
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(3)
    grain = np.zeros((512, 1024, 3))
    for r in range(16):
        x = 0
        while x < 1024:
            w = int(rng.uniform(160, 420))
            c = np.array([176, 128, 88])*rng.uniform(.86, 1.08)
            grain[r*32:r*32+32, x:x+w] = c+rng.normal(0, 7, (32, 1, 1))
            grain[r*32:r*32+32, x:x+1] *= .8
            x += w
        grain[r*32] *= .85
    p = K.TEX/'pressure_oak.png'
    Image.fromarray(grain.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.8)).save(p)
    M = K.material
    white, steel = M('pressure_cupboard', (.86, .85, .84), .5), M('pressure_sink', (.66, .66, .67), .3, .8)
    black, red = M('pressure_black', (.03, .03, .035), .25), M('pressure_kettle', (.62, .03, .04), .25)
    grey = M('pressure_micro', (.42, .42, .44), .4, .5)
    top = K.fit_uv(K.box('worktop', (-.95, front, -.04), (.62, back, 0), M('pressure_oak', rough=.45, image=p), .003, 2), (-.95, front), (.62, back))
    parts = [top, K.box('cupboards', (-.95, front+.03, -.90), (1.10, back, -.0402), white),
             K.box('wall', (-1.7, back+.0002, -.90), (1.7, back+.06, 1.5), M('pressure_wall2', (.80, .77, .76), .8)),
             K.box('sink_edge', (.6202, front, -.04), (1.10, back, .002), steel, .002, 2)]
    pot = K.revolve('pot', [(0, .008), (.100, .008), (.104, .012), (.118, .060), (.120, .150), (.120, .165), (0, .165)], steel, 64)
    lid = K.revolve('lid', [(0, .1652), (.128, .1652), (.130, .172), (.129, .190), (.115, .208), (.080, .218), (0, .220)], black, 64)
    plate = K.revolve('plate', [(0, .2195), (.070, .2195), (.069, .2225), (0, .2228)], grey, 48)
    foot = K.revolve('foot', [(0, 0), (.108, 0), (.108, .0078), (0, .0078)], black, 48)
    panel = K.box('panel', (-.035, -.128, .100), (.035, -.108, .155), black, .006, 3)
    parts += [K.move(o, (.03, .310, .0001)) for o in (pot, lid, plate, foot, panel)]
    k = [K.revolve('kettle', [(0, .022), (.070, .022), (.074, .030), (.070, .110), (.058, .190), (.050, .212), (0, .220)], red, 48),
         K.revolve('kettle_foot', [(0, 0), (.080, 0), (.080, .012), (.070, .0218), (0, .0218)], black, 48),
         K.sweep('kettle_handle',
                 K.smooth([(.052, 0, .200), (.090, 0, .205), (.108, 0, .170), (.104, 0, .100), (.070, 0, .055)], 5),
                 K.circle(.009, 10), black, (0, 1, 0))]
    parts += [K.move(o, (.262, .330, .0001), (0, 0, -50)) for o in k]
    m = [K.box('micro', (-.23, -.16, .012), (.23, .16, .262), grey, .006, 2),
         K.box('micro_door', (-.222, -.1665, .022), (.110, -.1602, .252), black, .002, 1),
         K.box('micro_panel', (.118, -.1645, .022), (.222, -.1602, .252), M('pressure_silver', (.62, .62, .64), .35, .5), .001, 1)]
    m += [K.box(f'micro_foot{i}', (x-.015, y-.015, 0), (x+.015, y+.015, .0122),
                black) for i, (x, y) in enumerate(((-.19, -.12), (.19, -.12), (-.19, .12), (.19, .12)))]
    return parts+[K.move(o, (.640, .270, .0022), (0, 0, -28)) for o in m]


# --- the pan grates of a gas hob (EPIC-KITCHENS-100 P22_109, CC BY-NC 4.0). The hob's plate is z = 0, its middle x = y = 0, +y is the wall
GRATE = dict(long=.440, half=.117, bar=.0040, rod=.0030, high=.018, back=.205, side=.245)     # from the rear bar to the front bar; half its width; radii; the rear bar above the plate; where the blocks stand
BURNERS = ((-.245, .110, .024), (-.245, -.095, .024), (0, .010, .040), (.245, .110, .024), (.245, -.095, .037))
SEAT, WELL, PIN, PIN_AT = .0035, .0211, .0252, (150., 215.)          # of the two open cups: height of the seat, radius of the well, the ignition pin's distance from the middle and where it stands (degrees)


@K.model
def grate():
    """Black enamelled wire grate, 242 x 448 mm. Origin: middle of the rear bar, which lies in the block; the rest towards -y. The front bar lies 14 mm lower; three cross rods and one long rod carry the pans, 7 mm higher."""
    black = K.material('grate', (.030, .029, .028), .38)
    g = GRATE
    w, l, r = g['half'], g['long'], .022
    arc = lambda cx, cy, a0, a1: [(cx+r*cos(radians(a)), cy+r*sin(radians(a))) for a in np.linspace(a0, a1, 6)]
    flat = [(x, 0) for x in np.linspace(0, w-r, 6)[:-1]]+arc(w-r, -r, 90,
            0)+[(w, y) for y in np.linspace(-r, -l+r, 18)[1:-1]]+arc(w-r, -l+r, 0,
            -90)+[(x, -l) for x in np.linspace(w-r, 0, 6)[1:]]
    flat += [(-x, y) for x, y in flat[-2:0:-1]]
    fall = lambda y: -.014*np.clip((-y-.350)/.060, 0, 1)**2*(3-2*np.clip((-y-.350)/.060, 0, 1))
    half = len(flat)//2
    P = [(x, y, float(fall(y))) for x, y in flat]
    a = K.sweep('frame_r', P[:half+1], K.circle(g['bar'], 12), black, (.1, .1, 1))
    b = K.sweep('frame_l', P[half:]+P[:1], K.circle(g['bar'], 12), black, (.1, .1, 1))
    ends = [K.move(K.revolve(f'weld{i}', [(0, -.0040)]+[(.0040*cos(radians(t)), .0040*sin(radians(t))) for t in range(-75, 76, 15)]+[(0, .0040)], black, 12),
                   p) for i, p in enumerate((P[0], P[half]))]
    ob = K.join(K.join(K.join(a, b), ends[0]), ends[1])
    up = .0068
    for i, y in enumerate((-.090, -.195, -.300)):
        ob = K.join(ob, rod(f'cross{i}', (-w-.0005, y, up), (w+.0005, y, up), g['rod'], black, 10, 12))
    mid = [(0, -.001, 0), (0, -.0180, 0), (0, -.0230, .0012), (0, -.0290, .0052),
           (0, -.0340, up)]+[(0, y, up) for y in np.linspace(-.050, -.385, 18)]+[(0, -.392, .0050), (0, -.408, -.0040),
           (0, -.424, -.0110), (0, -l+.001, -.0138)]
    ob = K.join(ob, K.sweep('long', mid, K.circle(g['rod'], 10), black, (1, 0, 0)))
    return [ob]


@K.model
def hob():
    """Steel gas hob, 740 x 510 mm, with five burner cups, knobs, a raised front edge and at the back three black blocks with a groove for the rear bar of a grate ; the right grate lies on it. Worktop, tiles, two green jars, a knife block.
    Origin: on the hob's plate, in its middle."""
    M, g = K.material, GRATE
    steel, dull, black = M('hob', (.70, .66, .58), .28, .85), M('pressure_cup', (.62, .60, .56), .4, .8), M('pressure_block', (.035, .033, .032), .55)
    cream, tile = M('pressure_cream_top', (.86, .81, .66), .45), M('pressure_tiles', (.72, .76, .82), .25)
    joint, wood = M('pressure_joints', (.20, .22, .26), .8), M('pressure_doors', (.52, .30, .16), .5)
    green = M('pressure_jar', (.22, .48, .10), .3)
    parts = [K.box('plate', (-.370, -.2425, -.0060), (.370, .255, 0), steel, .001, 1)]
    edge = [(-.2424, -.0060), (-.2424, .0020), (-.2436, .0036), (-.2460, .0042), (-.2520, .0040), (-.2580, .0010), (-.2620, -.0060)]
    parts.append(K.extrude('edge', [(y, z) for y, z in edge], -.370, .370, steel, axes='yzx'))
    for i, (x, y, r) in enumerate(BURNERS):              # a cup with a rim that holds the cap
        if i < 2:                                        # the two open ones on the left: a flat seat round a well, beside it the ignition's white pin
            parts.append(K.move(K.revolve(f'cup{i}', [(0, .0001), (.0400, .0001), (.0392, .0012), (.0330, SEAT),
                    (WELL+.0004, SEAT), (WELL, SEAT-.0004), (WELL, .0006), (0, .0006)], dull, 48), (x, y, 0)))
            a = radians(PIN_AT[i])
            parts.append(K.move(K.revolve(f'pin{i}',
                                          [(0, .0008), (.0021, .0008), (.0021, .0085), (.0014, .0094), (0, .0094)],
                                          M('pressure_ceramic', (.86, .85, .80), .35), 16), (x+PIN*cos(a), y+PIN*sin(a),
                                          0)))
            continue
        parts.append(K.move(K.revolve(f'cup{i}', [(0, .0001), (r+.014, .0001), (r+.013, .0030), (r+.0060, .0048),
                (r+.0050, .0100), (r+.0020, .0106), (r+.0012, .0100), (r+.0012, .0085), (0, .0085)], dull, 40), (x, y, 0)))
        parts.append(K.move(K.revolve(f'fixed_cap{i}', cap_(r), M('pressure_burner', (.045, .042, .040), .5), 40), (x, y, .0086)))
    for i, x in enumerate((-g['side'], 0, g['side'])):
        y, z = g['back'], g['high']-g['bar']
        b = K.box(f'block{i}', (x-.014, y-.0120, .0001), (x+.014, y+.0120, .0235), black, .0008, 2)
        b = K.cut(b, K.box('groove', (x-.03, y-.0045, z), (x+.03, y+.0045, .05), black))
        parts.append(K.cut(b, K.box('slot', (x-.0040, y-.03, g['high']-g['rod']-.0004), (x+.0040, y, .05), black)))
    for i in range(5):
        knob = K.revolve(f'knob{i}', [(0, 0), (.017, 0), (.018, .003), (.015, .006), (.013, .018), (.012, .020), (0, .0205)], black, 24)
        parts.append(K.move(knob, (-.16+.08*i, -.2712, -.0350), (90, 0, 0)))
    top, back, front = -.0061, .300, -.270
    parts += [K.box('worktop_l', (-1.10, front, top-.035), (1.10, back, top), cream, .002, 2),
              K.box('doors', (-1.10, front+.02, -.90), (1.10, back, top-.0352), wood, .002, 1),
              K.box('wall', (-1.7, back+.0002, -.90), (1.7, back+.06, 1.5), joint)]
    n = .100
    for i in range(-9, 10):
        for j in range(4):
            parts.append(K.box(f'tile{i}_{j}', (i*n+.001, back-.004, .030+j*n+.001), (i*n+n-.001, back+.001, .030+j*n+n-.001), tile))
    parts.append(K.box('ledge', (-1.10, back-.022, top), (1.10, back, .029), M('pressure_ledge', (.78, .68, .48), .5), .003, 2))
    for i, x in enumerate((-.700, -.800)):
        parts.append(K.move(K.revolve(f'jar{i}',
                                      [(0, 0), (.040, 0), (.044, .006), (.044, .090), (.036, .102), (.036, .118), (.030, .122), (0, .122)],
                                      green, 32), (x, .195, top+.0001)))
    parts.append(K.box('knives', (.430, .060, top+.0001), (.520, .240, .180), black, .006, 2))
    parts.append(K.move(grate()[0], (g['side'], g['back'], g['high']+.0001)))
    return parts


def cap_(r):
    """Outline of a burner's cap: lies on the cup, its foot inside the rim."""
    return [(0, 0), (r, 0), (r, .0024), (r+.0040, .0030), (r+.0045, .0042), (r+.0040, .0062), (r+.0015, .0074), (0, .0078)]


@K.model
def aluminium_ring():
    """Toothed aluminium ring of a small gas burner, 54 mm. Below a collar that goes into the cup's well, in its edge a notch for the ignition pin (at +x), above a hollow for the cap. Origin: on the axis, at the lower side of the body."""
    alu, dark = K.material('aluminium_ring', (.60, .57, .50), .45, .7), K.material('pressure_tooth', (.12, .10, .08), .8)
    n = 72
    b = K.revolve('ring', [(.0040, .0022), (.0180, .0022), (.0180, -.0026), (.0184, -.0029), (.0202, -.0029),
                           (.0206, -.0025), (.0206, 0), (.0268, 0), (.0271, .0004), (.0271, .0076), (.0267, .0080),
                           (.0220, .0080), (.0216, .0076), (.0216, .0045), (.0040, .0045), (.0040, .0022)][:-1], alu, n)
    b = K.cut(b, K.box('notch', (.0222, -.0030, -.01), (.0300, .0030, .02), alu))
    K.paint(b, dark, lambda c, m: abs(m.z) < .3 and c.x**2+c.y**2 > .0262**2 and .001 < c.z < .0072 and int((np.arctan2(c.y, c.x)+pi)/(2*pi)*n) % 2 == 0)
    return [b]


@K.model
def black_ring_cap():
    """Black enamel cap of that ring, 57 mm; its foot goes into the ring's hollow. Origin: on the axis, at the lower side of the body."""
    return [K.revolve('ring_cap', [(0, -.0024), (.0200, -.0024), (.0208, -.0016), (.0208, 0), (.0280, 0), (.0285, .0006),
                                   (.0285, .0030), (.0276, .0043), (.0240, .0050),
                                   (0, .0052)], K.material('pressure_burner', (.045, .042, .040), .5), 48)]


# --- two ink cartridges and the front of a small printer (HoloAssist z153-aug-25-22-printer_small, CDLA-Permissive-2.0; an HP DeskJet 2720e, 425 x 304 x 154 mm)
# printer: x along its front, y = 0 the front face, z = 0 the desk. A seated cartridge: front of its body at INK_FRONT, underside at INK_BASE; the stalls' middles at +-INK_STALL from the carriage's
INK_FRONT, INK_BASE, INK_STALL, INK_RIBS = .050, .065, .017, .0510
INK_LID = dict(wide=.028, over=.0025, thick=.003)            # the thin lid sticks out of the body in front and at the sides
INK_BODY = (.024, .0455, .026)                               # width, depth, height without the lid
INK_NOSE = (.022, .012, .009)                                # the print head under its far end
INK_PLAY, INK_ROOF = .0006, .0018                                # to each side; above


@K.model
def printer_ink(colour=False):
    """Ink cartridge, lid up. Origin: middle of the width, front of the body, underside; depth along +y. colour: magenta lid, otherwise black; a white label on the lid."""
    w, d, h = INK_BODY
    ink = K.material('printer_ink', (.035, .035, .038), .42)
    lid = K.material(*(('pressure_magenta', (.62, .03, .30), .4) if colour else ('pressure_ink_lid', (.045, .045, .05), .42)))
    paper, gold = K.material('pressure_ink_label', (.90, .90, .88), .6), K.material('pressure_ink_gold', (.55, .38, .16), .4, .6)
    out = K.box('cartridge', (-w/2, 0, 0), (w/2, d, h+.001), ink, .0008, 1)
    K.join(out, K.box('nose', (-INK_NOSE[0]/2, d-INK_NOSE[1]-.004, -INK_NOSE[2]), (INK_NOSE[0]/2, d-.004, .002), ink, .0008, 1))
    K.join(out, K.box('lid', (-INK_LID['wide']/2, -INK_LID['over'], h), (INK_LID['wide']/2, d, h+INK_LID['thick']), lid, .0005, 1))
    K.join(out, K.box('label', (-.0100, .006, h+INK_LID['thick']-.0005), (.0100, .034, h+INK_LID['thick']+.0002), paper))
    return [K.paint(out, gold, lambda c, n: n.z < -.9 and c.z < -INK_NOSE[2]+.0003)]


@K.model
def white_printer(size=(.425, .304, .146), window=(-.1565, .1145, .028, .113)):
    """The white printer, tray and inner flap open. The carriage with two stalls slides along x; in each stall a sprung pawl at the outer side goes under the cartridge's lid. The flap turns about its lower edge: 0 flat, 90 shut."""
    white, pale = K.material('pressure_pr_white', (.88, .89, .89), .4), K.material('pressure_pr_pale', (.80, .84, .86), .45)
    dark, metal = K.material('pressure_pr_dark', (.05, .05, .055), .55), K.material('pressure_pr_rod', (.60, .60, .62), .3, .9)
    grey = K.material('pressure_pr_grey', (.42, .45, .48), .5)
    w, d, h = size
    x0, x1, z0, z1 = window
    case = K.extrude('case', K.rounded_rect((-w/2, 0), (w/2, d), .030, 5), .004, h, white, .006, 2)
    K.cut(case, K.extrude('inside', K.rounded_rect((-w/2+.004, .004), (w/2-.004, d-.004), .026, 5), .008, h-.008, dark))
    K.cut(case, K.extrude('window', K.rounded_rect((x0, z0), (x1, z1), .012, 4), -.01, .03, white, axes='xzy'))
    K.cut(case, K.box('notch', (-.0295, -.01, z1-.004), (.0035, .010, z1+.004), white))
    K.paint(case, grey, lambda c, n: c.z > h-.012 and n.z > .3)
    parts = [case, K.box('scanner', (-w/2+.060, .012, h+.0002), (w/2-.012, d-.040, h+.008), white, .004, 2),
             K.box('panel', (-w/2+.018, .035, h+.0002), (-w/2+.042, .120, h+.0012), dark, .0004, 1),
             K.box('sheets', (-.105, d-.035, h+.0002), (.105, d-.030, h+.16), K.material('pressure_pr_paper', (.95, .95, .94), .7))]
    parts.append(K.extrude('tray',
                           [(.0035, .010), (.0035, .022), (-.050, .0185), (-.110, .0165), (-.110, .0055), (-.050, .007)],
                           x0+.004, x1-.004, white, axes='yzx'))
    parts.append(K.box('tray_arm', (.002, -.195, .0060), (.072, -.1102, .0105), white, .0015, 1))
    parts.append(K.box('sill', (x0+.002, .0045, .0085), (x1-.002, .0125, .040), pale, .001, 1))
    parts.append(K.box('deck', (x0-.02, .0285, .0085), (x1+.05, .150, INK_RIBS-.0025), dark, .001, 1))
    for i in range(12):
        x = x0+.012+i*(x1-x0-.024)/11
        parts.append(K.extrude(f'rib_{i}',
                               [(.0240, INK_RIBS-.0060), (.0660, INK_RIBS-.0060), (.0660, INK_RIBS), (.0310, INK_RIBS), (.0240, INK_RIBS-.0050)],
                               x-.0025, x+.0025, pale, .0004, 1, axes='yzx'))
    for i, (y, z) in enumerate(((.128, .118), (.128, .072))):
        parts.append(rod(f'rod_{i}', (-.20, y, z), (.20, y, z), .004, metal, 16))
    # the carriage, drawn with its middle at x = 0
    wall, W, D, top = K.material('pressure_pr_carriage', (.82, .82, .80), .5), INK_LID['wide']/2+INK_PLAY, INK_BODY[1], INK_BASE+INK_BODY[2]+INK_LID['thick']
    y0, y1, a, roof = INK_FRONT-INK_LID['over'], INK_FRONT+D+.0010, INK_STALL+W, top+INK_ROOF
    c = K.box('carriage', (-a-.003, y1, INK_BASE-.004), (a+.003, .1235, roof+.003), wall)
    m = INK_STALL-W                                      # walls thinner at their front edge
    K.join(c, K.extrude('middle', [(-.0008, y0), (.0008, y0), (m, y0+.0030), (m, y1+.001), (-m, y1+.001), (-m, y0+.0030)], INK_BASE-.004, roof+.003, wall))
    K.join(c, K.box('roof', (-a-.003, y0+.022, roof), (a+.003, y1+.001, roof+.003), wall))
    K.join(c, K.box('brow', (-INK_STALL+W-.0020, y0, roof), (INK_STALL-W+.0020, y0+.023, roof+.003), wall))
    K.join(c, K.extrude('shelf', [(y1+.001, INK_BASE-.004), (y1+.001, INK_BASE-.0002), (y1-.0028, INK_BASE-.0002),
                                  (y1-.0045, INK_BASE-.0022),
                                  (y1-.0045, INK_BASE-.004)][::-1], -a-.001, a+.001, wall, axes='yzx'))
    joints = dict(carriage=dict(joint='slide', axis=[1., 0., 0.], limits=[-.10, .06], q0=0.))
    pawls = []
    for s in (-1, 1):
        lo, hi = sorted((s*a, s*(a+.003)))
        o = [(s*(a+.0016), y0), (s*(a+.0030), y0), (s*(a+.0030), y1+.001), (s*a, y1+.001), (s*a, y0+.0030)]
        K.join(c, K.extrude('side', o if s > 0 else o[::-1], INK_BASE-.004, INK_BASE+.0165, wall))
        K.join(c, K.box('side_top', (lo, y0+.0185, INK_BASE+.016), (hi, y1+.001, roof+.003), wall))
        K.join(c, K.box('hood', *zip(*(sorted(v) for v in ((s*(a-.0020), s*(a+.003)), (y0, y0+.023), (roof, roof+.003)))), wall))
    # each stall has two sprung pawls that go under the lid's side edges; those in the middle wall stand one behind the other
    K.cut(c, K.box('pocket', (-m-.001, y0+.0053, INK_BASE+.0168), (m+.001, y0+.0197, roof-.0003), wall))
    z = top-INK_LID['thick']-.0002                       # just under the lid of a seated cartridge
    for n, cx, s, ya, yb, deep, way in (('pawl_1', -INK_STALL, -1, .0055, .0175, .0032, .0030),
            ('pawl_2', -INK_STALL, 1, .0055, .0120, .0027, .0020), ('pawl_3', INK_STALL, -1, .0130, .0195, .0027, .0020),
            ('pawl_4', INK_STALL, 1, .0055, .0175, .0032, .0030)):
        tip, w0 = INK_BODY[0]/2+INK_PLAY+.0001, W
        o = [(cx+s*tip, z), (cx+s*(w0+deep), z), (cx+s*(w0+deep), z-.0085), (cx+s*(w0+.0002), z-.0085), (cx+s*(w0+.0002), z-.0062), (cx+s*tip, z-.0030)]
        p = K.extrude(n, o if s < 0 else o[::-1], y0+ya, y0+yb, wall, .0002, 1, axes='xzy')
        checkerboard_ = [(cx+s*(tip-.001), y0+ya-.0005), (cx+s*(w0+.0010), y0+ya-.0005), (cx+s*(w0+.0010), y0+ya), (cx+s*(tip-.001), y0+ya+.0045)]      # bevelled in front: what slides in pushes it aside
        K.cut(p, K.extrude('bevel', checkerboard_ if s > 0 else checkerboard_[::-1], .070, .110, wall))
        pawls.append(p)
        joints[n] = dict(joint='slide', axis=[float(s), 0., 0.], limits=[0., way], q0=0., on='carriage')
    # the flap: drawn flat towards the front, its pull a bulge near the free edge
    f = K.box('flap', (x0+.007, -.065, -.002), (x1-.007, -.0015, .002), white, .0008, 1)
    K.join(f, K.box('pull', (-.0295, -.0640, .001), (.0035, -.0450, .0115), pale, .001, 1))
    f.location = 0, .021, .048
    joints['flap'] = dict(joint='hinge', axis=[-1., 0., 0.], limits=[-.28, pi/2], q0=0.)
    return parts+[c, *pawls, f], joints


# belt drive in a training cabinet (HoloAssist R200-7Nov-Belt). Wheels stand on motor flanges before a slotted wall, axes along y, the groove at y = 0, seen from -y
DRIVE = dict(left=(-.22, .46, .075, .012, .052), right=(.22, .46, .075, .012, .052), lower=(0., .24, .045, .011, .030))      # x, z, rim radius, groove depth, flange behind
PRESS = (.560, .030, .008)                               # height of the tension wheel when it is up, rim, depth
DRIVE_WALL, DRIVE_HALF, DRIVE_CLAMP = .046, .0125, .750  # wall, half the wheel's width, height of the lever's pin


def drive_wheel(name, rim, deep, mat, n=72, bore=.006, more=0.):
    """Groove 11 mm wide at its bottom, 18 at its mouth, rounded rims; the front face a little hollow around a steel hub.
    more: so much deeper with the same flanks (16 to 18 degrees each): the belt then hangs between them and does not reach the bottom."""
    r, b, m, w = rim-deep-more, .0055-more*.0030/(deep-.0016), .0090, DRIVE_HALF
    p = [(bore, -w), (rim-.0015, -w), (rim-.0004, -w+.0004), (rim, -w+.0012), (rim-.0004, -m-.0004), (rim-.0016, -m+.0005),
         (r, -b), (r, b), (rim-.0016, m-.0005), (rim-.0004, m+.0004), (rim, w-.0012), (rim-.0004, w-.0004), (rim-.0015, w),
         (bore, w)]
    return K.move(K.revolve(name, p, mat, n), rot=(90, 0, 0))     # +z of the section comes to -y, the front


@K.model
def belt_drive():
    """Cabinet wall with three wheels that turn, a tension wheel under a clamp and its red lever."""
    black, plate, grey, zinc, red, dark, white = [K.material('pressure_drive_'+n, *v) for n, v in dict(
        black=((.045, .045, .05), .40), plate=((.66, .67, .69), .35, .7), grey=((.20, .195, .19), .45, .5),
        zinc=((.70, .71, .72), .3, .8), red=((.62, .02, .025), .4), dark=((.02, .02, .022), .8),
        white=((.80, .80, .81), .5)).items()]
    y0 = DRIVE_WALL
    parts = [K.box('back', (-.42, y0+.012, .02), (.42, y0+.020, .92), dark)]
    bars = []                                            # horizontal slats with staggered links between: the slots
    for i in range(40):
        z = .03+.022*i
        bars.append(K.box(f'bar_{i}', (-.42, y0, z), (.42, y0+.010, z+.012), plate, .0008, 1))
        for k in range(8):
            x = -.42+.112*k+(.056 if i % 2 else 0)
            if x+.030 < .42:
                bars.append(K.box(f'link_{i}_{k}', (x, y0+.0005, z+.011), (x+.030, y0+.0095, z+.023), plate))
    parts += bars
    parts += [K.box('side_l', (-.44, -.10, .0), (-.42, y0+.02, .94), white, .001, 1),
              K.box('side_r', (.42, -.10, .0), (.44, y0+.02, .94), dark, .001, 1),
              K.box('floor', (-.44, -.10, 0), (.44, y0+.02, .02), dark, .001, 1),
              K.box('sill', (-.44, -.115, 0), (.44, -.10, .05), white, .002, 2)]
    joints = {}
    for n, (x, z, rim, deep, flange) in DRIVE.items():
        parts.append(K.move(K.revolve(n+'_flange', [(0, -y0-.001), (flange, -y0-.001), (flange, -DRIVE_HALF-.0018),
                (flange-.001, -DRIVE_HALF-.0008), (0, -DRIVE_HALF-.0008)], grey, 48), (x, 0, z), (90, 0, 0)))
        w = drive_wheel(n, rim, deep, black, more=.0025)
        h = rim*.55
        K.join(w, K.move(K.revolve('hub', [(0, DRIVE_HALF-.002), (h, DRIVE_HALF-.002), (h, DRIVE_HALF+.0022),
                (h-.001, DRIVE_HALF+.003), (.010, DRIVE_HALF+.003), (.010, DRIVE_HALF+.012), (.009, DRIVE_HALF+.013),
                (0, DRIVE_HALF+.013)], grey, 40), rot=(90, 0, 0)))
        for k in range(4):
            a = pi/4+k*pi/2
            K.join(w, K.move(K.revolve('bolt', [(0, 0), (.0052, 0), (.0052, .0035), (.0045, .0042), (0, .0042)], zinc, 6),
                             (h*.68*cos(a), -DRIVE_HALF-.0028, h*.68*sin(a)), (90, 0, 0)))
        w.location = x, 0, z
        parts.append(w)
        joints[n] = dict(joint='hinge', axis=[0., 1., 0.], limits=[-40., 40.], q0=0.)
    # the tension wheel in its bracket on the clamp's plunger
    z, rim, deep = PRESS
    p = drive_wheel('press', rim, deep, black, 48, bore=.0045)
    K.join(p, K.box('front', (-.022, -.0200, -.018), (.022, -.0165, .046), grey, .0008, 1))
    K.join(p, K.box('roof', (-.0212, -.0185, .0420), (.0212, .008, .0452), grey, .0008, 1))
    K.join(p, K.move(K.revolve('axle', [(0, -DRIVE_HALF+.002), (.006, -DRIVE_HALF+.002), (.006, .0180), (0, .0180)], zinc, 24), rot=(90, 0, 0)))
    K.join(p, K.move(K.revolve('nut', [(0, .0192), (.0075, .0192), (.0075, .0245), (.0066, .0255), (0, .0255)], zinc, 6), rot=(90, 0, 0)))
    K.join(p, K.revolve('rod', [(0, .0435), (.0055, .0435), (.0055, .183), (0, .183)], zinc, 24))
    K.join(p, K.revolve('locknut', [(0, .0447), (.0095, .0447), (.0095, .054), (0, .054)], zinc, 6))
    p.location = 0, 0, z
    parts.append(p)
    joints['press'] = dict(joint='slide', axis=[0., 0., -1.], limits=[0., .120], q0=0.)
    # clamp body on the wall and its lever: up along the wall when open, pulled to the front when shut
    c = DRIVE_CLAMP
    tube = K.revolve('clamp', [(.0068, 0), (.0105, 0), (.0110, .0006), (.0110, .0480), (.0105, .0486), (.0068, .0486)], zinc, 32)
    parts.append(K.move(tube, (0, 0, c-.125)))
    parts.append(K.box('clamp_foot', (-.016, .0095, c-.130), (.016, y0+.001, c-.020), zinc, .001, 1))
    parts.append(K.box('clamp_plate', (-.032, y0-.004, c-.140), (.032, y0+.001, c-.010), zinc, .001, 1))
    for s in (-1, 1):
        parts.append(K.box(f'cheek_{s}', *zip(*(sorted(v) for v in ((s*.0085, s*.0115), (-.009, .0110), (c-.035, c+.010)))), zinc, .0008, 1))
    l = K.box('lever', (-.0045, -.0050, -.006), (.0045, .0050, .050), zinc, .001, 1)
    K.join(l, K.box('grip', (-.0085, -.0065, .046), (.0085, .0065, .135), red, .0035, 3))
    l.location = 0, 0, c
    parts.append(l)
    joints['lever'] = dict(joint='hinge', axis=[1., 0., 0.], limits=[0., 1.75], q0=0.)
    return parts, joints


# flow chamber on a microscope's table (PLOS ONE 0284444, S2 Video). Every part's origin: middle of its underside; a stack in the holder's bore stands on a ledge
FLOW_RIM, FLOW_DEEP, FLOW_BORE, FLOW_OUT = .0190, .0058, .0207, .0310          # holder: height of its rim, depth of the ledge, bore, outer radius
FLOW = dict(ring=(.0150, .0200, .0010), glass=(0, .0200, .0015), rubber=(0, .0200, .0010), cover=(0, .0200, .0008), white=(.0140, .0195, .0025))      # inner, outer radius, thickness


def washer(name, a, b, h, mat, e=.00015, n=96):
    return K.revolve(name, [(a, e), (a+e, 0), (b-e, 0), (b, e), (b, h-e), (b-e, h), (a+e, h), (a, h-e)] if a else [(0, 0),
                            (b-e, 0), (b, e), (b, h-e), (b-e, h), (0, h)], mat, n)


@K.model
def flow_part(which='glass'):
    """One of the five discs and rings, or the metal ring that goes over all of them."""
    steel = K.material('pressure_flow_steel', (.66, .65, .62), .28, .9)
    if which == 'collar':
        o, i, l = .0375, FLOW_OUT+.0007, .0150
        c = K.revolve('collar', [(l, .0005), (l+.0005, 0), (i, 0), (i, -.0062), (i+.0008, -.0070), (o-.0005, -.0070),
                                 (o, -.0065), (o, .0040), (o-.0012, .0050), (.0250, .0050), (l+.0006, .0022),
                                 (l, .0016)], steel, 96)
        return [c]
    a, b, h = FLOW[which]
    mat = dict(ring=lambda: K.material('pressure_flow_ring', (.86, .52, .40), .6),
               glass=lambda: K.material('pressure_flow_glass', (.93, .96, .96), .05, clear=.97),
               rubber=lambda: K.material('pressure_flow_rubber', (.84, .60, .60), .55),
               cover=lambda: K.material('pressure_flow_cover', (.97, .98, .98), .04, clear=.985),
               white=lambda: K.material('pressure_flow_white', (.95, .95, .94), .45))[which]()
    p = washer(which, a, b, h, mat)
    if which == 'glass':                                 # two grooves in its upper side
        for s in (-1, 1):
            K.cut(p, K.box('groove', (s*.0095-.0012, -.0075, h-.0007), (s*.0095+.0012, .0075, h+.001),
                           K.material('pressure_flow_groove', (.92, .48, .20), .5)))
    if which == 'rubber':
        K.cut(p, K.box('window', (-.0090, -.0040, -.001), (.0090, .0040, h+.001), mat))
    return [p]


@K.model
def flow_table():
    """The microscope's black table with a clear round plate, the metal holder on it, an objective beside it, a white bench in front with five small stands."""
    black, steel, white, dark, brass, clear, grey = [K.material('pressure_flow_'+n, *v[:2],
            *v[2:3]) if len(v) < 4 else K.material('pressure_flow_'+n, v[0], v[1], clear=v[3]) for n, v in dict(
        black=((.035, .037, .037), .5), steel=((.66, .65, .62), .28, .9), white=((.90, .90, .89), .55),
        dark=((.10, .10, .11), .5), brass=((.72, .55, .22), .3, .9), clear=((.93, .95, .94), .08, 0, .95),
        grey=((.72, .73, .73), .5)).items()]
    parts = [K.box('table', (-.17, -.105, -.016), (.20, .17, 0), black, .002, 2),
             K.box('bench', (-.26, -.255, -.030), (.26, -.108, 0), white, .003, 2),
             K.box('foot', (-.12, -.06, -.12), (.14, .13, -.0162), dark, .004, 2),
             K.box('desk', (-.26, -.255, -.12), (.26, -.12, -.0302), grey, .002, 1)]
    parts.append(K.move(K.revolve('plate', [(0, 0), (.0765, 0), (.078, .0015), (.078, .0045), (.0772, .0050), (0, .0050)], clear, 96), (.030, .006, .0002)))
    r, b, o, z = FLOW_RIM, FLOW_BORE, FLOW_OUT, FLOW_RIM-FLOW_DEEP
    parts.append(K.revolve('holder', [(.0150, .0055), (o-.004, .0055), (o-.004, .0085), (o, .0095), (o, r-.0006),
            (o-.0006, r), (b+.0009, r), (b, r-.0009), (b, z), (.0154, z), (.0150, z-.0004)], steel, 96))
    for a in (-28, -20):                                 # the two thin tubes for the fluid
        parts.append(K.move(K.revolve('tube', [(0, 0), (.0009, 0), (.0009, .022), (0, .022)], dark if a < -25 else steel, 12),
                            (.0262*cos(radians(a)), .0262*sin(radians(a)), .0072), (0, 90, a)))
    # the microscope: its body at the left, the objective turned away to the back
    parts.append(K.box('body', (-.17, -.06, .0005), (-.100, .15, .16), white, .008, 3))
    lens = K.revolve('objective', [(0, 0), (.0070, 0), (.0085, .004), (.0125, .010), (.0125, .036), (.0140, .037), (.0140, .052), (0, .052)], steel, 48)
    K.paint(lens, brass, lambda c, n: .012 < c.z < .0355 and c.x**2+c.y**2 > .0124**2 and .0 < 1)
    parts.append(K.move(lens, (-.050, .066, .030), (0, -90, 0)))
    for i, x in enumerate(FLOW_STANDS):
        parts.append(K.move(K.revolve(f'stand_{i}', [(0, 0), (.0172, 0), (.0172, .0066), (.0168, .0070), (0, .0070)], grey, 48), (x, -.180, .0001)))
    return parts


FLOW_STANDS = (-.16, -.08, 0, .08, .16)


# small motor with a hollow shaft (Figshare 30401416). Plate, wheel and bearing are drawn where they sit on each other: z 0 is the plate's upper side, below the green board
MOTOR = dict(half=.0310, plate=.0030, board=.0016, step=.0020, top=.0070, collar=.0124, hole=.0095,      # plate and board; the collar in the middle: height of its step and of its top, outer radius, hole
             bore=.0125, out=.0185, high=.0070,           # ball bearing 6805
             low=.0076, seat=.0090, face=.0120, wheel=.0290, shaft=.0078, end=-.0140,                    # wheel: underside, floor of its recess (lies on the bearing), upper side, radius; shaft: radius, its end
             body=.0210, thick=.0110, eye=.00794, plug=.0128, reach=.0280,                               # sensor: half its width, thickness, hole; its socket: height, how far it reaches
             box=.0343, inner=.0312, cave=.0286, floor=.0030, rest=.0144, rim=.0190, pit=.0008, window=.0070)    # housing: outside, where the plate lies, cavity below; heights: floor, step for the plate, rim, floor of the pit for the socket


@K.model
def motor_plate():
    """Metal plate with a collar in the middle, screwed under a green board with 18 coils round it. Origin: middle, upper side of the metal."""
    m = MOTOR; h = m['half']
    alu, green, ferrite, tin, steel = K.material('pressure_motor_alu', (.80, .81, .82), .28, .85), K.material('pressure_motor_board', (.02, .24, .10), .4), K.material('pressure_motor_ferrite', (.10, .10, .115), .55), K.material('pressure_motor_tin', (.75, .75, .74), .3, .8), K.material('pressure_motor_screw', (.78, .78, .77), .25, .9)
    p = K.box('plate', (-h, -h, -m['plate']), (h, h, 0), alu, .0004, 1)
    K.join(p, K.box('board', (-h+.0002, -h+.0002, -.0002), (h-.0002, h-.0002, m['board']), green, .0001, 1))
    r = m['collar']
    K.join(p, K.revolve('collar', [(0, -.0010), (.0137, -.0010), (.0137, m['step']), (r, m['step']), (r, m['top']-.0008), (r-.0008, m['top']), (0, m['top'])], alu, 96))
    K.cut(p, K.revolve('hole', [(0, -.01), (m['hole'], -.01), (m['hole'], .02), (0, .02)], alu, 72))
    for k in range(18):
        a = 20*k
        c = K.box('coil', (.0221, -.0029, m['board']+.0004), (.0279, .0029, m['board']+.0045), ferrite, .0007, 1)
        K.join(c, K.box('feet', (.0220, -.0017, m['board']-.0002), (.0280, .0017, m['board']+.0008), tin))
        K.join(p, K.move(c, rot=(0, 0, a)))
    for x in (-.0245, .0245):
        for y in (-.0245, .0245):
            s = K.revolve('screw', [(0, m['board']-.0003), (.0027, m['board']-.0003), (.0027, m['board']+.0006), (.0018, m['board']+.0011), (0, m['board']+.0011)], steel, 24)
            K.cut(s, K.box('slot', (-.003, -.0004, m['board']+.0006), (.003, .0004, m['board']+.002), steel))
            K.join(p, K.move(s, (x, y, 0), (0, 0, 30+900*x+400*y)))
    return [p]


@K.model
def motor_bearing():
    """Ball bearing 6805-2RS, 25 x 37 x 7 mm. Origin: middle of its underside."""
    m = MOTOR; a, b, h, c = m['bore'], m['out'], m['high'], .0004
    steel, seal = K.material('pressure_motor_steel', (.74, .75, .76), .22, .9), K.material('pressure_motor_seal', (.03, .03, .032), .5)
    p = K.revolve('bearing', [(a+c, 0), (b-c, 0), (b, c), (b, h-c), (b-c, h), (.0172, h), (.0170, h-.0003), (.0140, h-.0003), (.0138, h), (a+c, h), (a, h-c), (a, c)], steel, 96)
    K.paint(p, seal, lambda c, n: .0141 < (c.x**2+c.y**2)**.5 < .0169 and c.z > h-.0005)
    return [p]


@K.model
def motor_wheel():
    """Black wheel with 24 magnets under a flat iron ring, a hollow shaft below. Origin as the plate's when it is in its place: the shaft hangs down to z -14 mm."""
    m = MOTOR; r, w = m['shaft'], m['wheel']
    black, iron, magnet = K.material('pressure_motor_black', (.028, .028, .030), .75), K.material('pressure_motor_iron', (.62, .62, .61), .32, .9), K.material('pressure_motor_magnet', (.80, .80, .81), .2, .9)
    f, e, lo, seat = m['face'], m['end'], m['low'], m['seat']
    p = K.revolve('wheel', [(.0060, e), (r-.0006, e), (r, e+.0006), (r, seat-.0006), (r+.0006, seat), (m['out']+.0001, seat), (m['out']+.0001, lo+.0004), (m['out']+.0005, lo), (w-.0003, lo), (w, lo+.0003), (w, f-.0003), (w-.0003, f), (.0203, f), (.0203, f+.0009), (.0200, f+.0012), (.0060, f+.0012)], black, 96)
    K.join(p, K.revolve('iron', [(.0204, f-.0002), (.0286, f-.0002), (.0286, f+.0010), (.0204, f+.0010)], iron, 96))
    for k in range(24):
        a = 2*pi*k/24
        K.join(p, K.move(K.revolve('magnet', [(0, lo-.0001), (.0022, lo-.0001), (.0022, lo+.0010), (0, lo+.0010)], magnet, 16), (.0250*cos(a), .0250*sin(a), 0)))
    for k in range(4):
        a = pi/4+k*pi/2
        K.cut(p, K.move(K.revolve('hole', [(0, f-.002), (.0011, f-.002), (.0011, f+.01), (0, f+.01)], black, 12), (.0140*cos(a), .0140*sin(a), 0)))
    return [p]


@K.model
def motor_sensor():
    """Grey square sensor with a round hole and a white socket at one side (+x). Origin: middle of the side that lies on the plate; the visible face is up."""
    m = MOTOR; h, t, e = m['body'], m['thick'], .0045
    grey, black, blue, white, tin = K.material('pressure_motor_grey', (.47, .47, .46), .5), K.material('pressure_motor_sleeve', (.03, .03, .033), .4), K.material('pressure_motor_print', (.03, .05, .13), .4), K.material('pressure_motor_socket', (.87, .85, .76), .5), K.material('pressure_motor_pins', (.8, .8, .78), .3, .9)
    o = [(-h+e, -h), (h-e, -h), (h, -h+e), (h, h-e), (h-e, h), (-h+e, h), (-h, h-e), (-h, -h+e)]
    p = K.extrude('sensor', o, 0, t, grey, .0003, 1)
    K.cut(p, K.revolve('ring', [(0, .0062), (.0150, .0062), (.0150, .02), (0, .02)], blue, 72))
    K.cut(p, K.box('split', (-.03, -.0006, t-.0012), (-.0140, .0006, t+.01), black))
    K.join(p, K.revolve('sleeve', [(0, .0001), (.0112, .0001), (.0112, t-.0006), (.0108, t-.0002), (0, t-.0002)], black, 72))
    r = m['eye']
    K.cut(p, K.revolve('eye', [(0, -.001), (r+.0010, -.001), (r+.0010, 0), (r, .0010), (r, t-.0010), (r+.0006, t-.0002), (r+.0006, t+.01), (0, t+.01)], black, 96))
    for x, y in ((-.0165, .0165), (.0165, -.0165)):
        K.cut(p, K.move(K.revolve('hole', [(0, -.01), (.0014, -.01), (.0014, .02), (0, .02)], black, 16), (x, y, 0)))
    s = K.box('socket', (h-.0010, -.0098, .0032), (m['reach'], .0098, m['plug']), white, .0004, 1)
    K.cut(s, K.box('mouth', (h+.0020, -.0084, .0046), (m['reach']+.01, .0084, m['plug']-.0012), white))
    for k in range(9):
        K.join(s, K.box('pin', (h+.0015, -.0074+.00180*k, .0080), (m['reach']-.0010, -.0070+.00180*k, .0084), tin))
    K.join(p, s)
    return [p]


@K.model
def motor_housing():
    """Black printed box: a step all round on which the plate lies, a round hole in its floor, one side open for the socket (+x), a pit in the floor before it. Origin: middle of its underside, the opening is up."""
    m = MOTOR; b, i, c = m['box'], m['inner'], m['cave']
    black = K.material('pressure_motor_box', (.020, .020, .022), .7)
    p = K.box('housing', (-b, -b, 0), (b, b, m['rim']), black, .0006, 1)
    K.cut(p, K.box('rebate', (-i, -i, m['rest']), (i, i, .05), black))
    K.cut(p, K.box('cave', (-c, -c, m['floor']), (c, c, .04), black))
    K.cut(p, K.box('gate', (.0170, -.0140, m['floor']), (.05, .0140, .045), black))
    K.cut(p, K.box('pit', (.0190, -.0135, m['pit']), (c+.0001, .0135, .02), black))
    K.cut(p, K.revolve('window', [(0, -.01), (m['window'], -.01), (m['window'], .01), (0, .01)], black, 64))
    for y in (-.0175, .0175):
        K.cut(p, K.move(K.revolve('hole', [(0, -.01), (.0016, -.01), (.0016, .01), (0, .01)], black, 16), (0, y, 0)))
    return [p]


@K.model
def motor_desk():
    """White desk with an angled key and a red screwdriver lying at the back."""
    white, steel = K.material('motor_desk', (.86, .86, .85), .25), K.material('pressure_motor_key', (.05, .05, .052), .4, .6)
    red, yellow = K.material('pressure_motor_red', (.62, .02, .03), .4), K.material('pressure_motor_yellow', (.85, .68, .05), .45)
    parts = [K.box('desk', (-.45, -.30, -.025), (.45, .35, 0), white, .002, 2),
             K.box('leg_l', (-.43, -.28, -.74), (-.39, .33, -.0252), steel),
             K.box('leg_r', (.39, -.28, -.74), (.43, .33, -.0252), steel)]
    k = rod('key', (.02, .215, .0014), (.075, .210, .0014), .00125, steel, 6)
    K.join(k, rod('bend', (.0745, .2108, .0014), (.0755, .190, .0014), .00125, steel, 6))
    parts.append(k)
    d = rod('blade', (.150, .240, .0135), (.235, .150, .0135), .0025, red, 12)
    K.join(d, rod('neck', (.2330, .1522, .0135), (.2460, .1385, .0135), .0095, yellow, 16))
    K.join(d,
           rod('grip', (.2455, .1390, .0135), (.3000, .0813, .0135), .0132, red, 12))
    parts.append(d)
    return parts
