"""Computer and scales. Dimensions here in mm."""
import numpy as np
from models import kit as K


def box(name, lo, hi, color, radius=0):
    return K.box(name, np.array(lo)*.001, np.array(hi)*.001, color, radius*.001, 2)


def lamp():
    light = K.material('arcade_light', (1., .985, .96), .5, emit=12.)
    return box('light', (-440, -620, 1280), (360, 80, 1290), light)


def palette():
    return [K.material('arcade_'+name, rgb, .42, metal) for name, rgb, metal in [
        ('black', (.028, .032, .038), 0), ('steel', (.52, .54, .56), .55),
        ('board', (.02, .11, .16), 0), ('gold', (.88, .56, .13), .4),
        ('white', (.8, .8, .78), 0), ('red', (.67, .045, .026), 0)]]


@K.model
def computer_bench():
    black, steel, board, gold, white, red = palette()
    return [lamp(), box('table', (-620, -440, -32), (620, 440, 0), black, 3),
            box('wall', (-1500, 460, -800), (1500, 480, 1500), white)]


@K.model
def tower_graphics_card():
    black, steel, board, gold, white, red = palette()
    parts = [box('pcb', (5, -.8, 8), (166, .8, 108), board),
             box('bracket', (4, -2, 2), (5, 16, 112), steel),
             box('toe', (4, 2, -10), (5, 12, 2), steel),
             box('flange', (-7, -2, 111), (4, 16, 112), steel),
             box('sink', (22, .8, 17), (155, 12, 98), black, 2)]
    for x, end in [(16, 27), (29, 105)]:
        parts.append(box('contacts', (x, -.8, 0), (end, .8, 8), gold, .18))
    for z in (24, 59, 88):
        parts.append(box('port', (5, .8, z-6), (20, 14, z+6), steel))
    for x in (40, 136):
        parts.append(box('backplate', (x, -2, 30), (x+8, -.8, 90), black))
    for r, h, mat in [(36, 15, steel), (31, 16, black), (10, 17, steel)]:
        fan = K.extrude('fan', K.circle(.001*r, 32), 0, .001, mat)
        parts.append(K.move(fan, (.098, (h-3)*.001, .058), (-90, 0, 0)))
    return parts


@K.model
def computer_tower():
    black, steel, board, gold, white, red = palette()
    p = [box('tray', (0, -58, 0), (416, 257, 1), steel),
         box('mainboard', (6, -36, 10), (250, 242, 12), board),
         box('near', (0, -58, 1), (416, -57, 172), steel),
         box('far', (0, 256, 1), (416, 257, 172), steel),
         box('front', (415, -57, 1), (416, 256, 172), steel),
         box('drives', (282, 80, 1), (415, 255, 155), black),
         box('supply', (1, 170, 12), (138, 255, 154), steel),
         box('cpu', (62, 81, 12), (132, 162, 95), steel),
         box('rear', (0, -57, 1), (1, 256, 8), steel),
         box('back', (0, 58, 8), (1, 256, 170), steel),
         box('rail', (-7, -57, 126), (3, 58, 127), steel),
         box('lip', (2.7, -36, 1), (3.7, 58, 16), steel),
         box('guide', (5.3, -36, 1), (6, 58, 16), steel)]
    for y in range(-40, 61, 20):
        p.append(box('rib', (0, y-3, 8), (1, y-1, 126), steel))
    for x in (154, 163, 172, 181):
        p.append(box('ram', (x, 73, 12), (x+5, 209, 46), black))
    for y, end in [(0, 105), (40, 105), (20, 39), (-20, 39)]:
        mat = black if end == 105 else white
        p.append(box('base', (14, y-4, 12), (end+2, y+4, 16), mat))
        for a, b in [(-4, -1), (1, 4)]:
            p.append(box('socket', (14, y+a, 16), (end+2, y+b, 24), mat, .22))
        for a, b in [(14, 15.7), (27.3, 28.7), (end+.3, end+2)]:
            p.append(box('key', (a, y-1, 16), (b, y+1, 24), mat))
    return p


def disc(name, r, z, h, mat, x=0, y=0, bevel=0):
    part = K.extrude(name, K.circle(.001*r, 48), .001*z, .001*(z+h), mat, bevel*.001, 2)
    return K.move(part, (.001*x, .001*y, 0))


@K.model
def coin():
    black, steel, board, gold, white, red = palette()
    cell = K.revolve('cell', [(0, 0), (.0087, 0), (.009, .0003), (.009, .0005),
                              (.0097, .0005), (.01, .0008), (.01, .0029),
                              (.0097, .0032), (0, .0032)], steel, 48)
    return [cell]


@K.model
def scales():
    black, steel, board, gold, white, red = palette()
    shell = box('scales', (-87, -107, 3), (87, 107, 20), black, 7)
    K.cut(shell, box('recess', (-28, 36, 17), (28, 68, 23), black, 1))
    for x in (-12, 12):
        K.cut(shell, disc('well', 10.25, 13.5, 10, black, x, 52))
    parts = [shell, box('glass', (-87, -107, 0), (87, 107, 3), steel, 1),
             box('label', (-20, -14, 20), (20, 9, 20.1), white)]
    for x in (-71, 71):
        for y in (-90, 90):
            parts.append(disc('foot', 7, 20, 3, black, x, y, .6))
    for x in (-12, 12):
        parts.append(disc('terminal', 6, 13.5, .3, steel, x, 52))
    return parts


@K.model
def scale_tile(grey=False):
    """Unstrained boundary only. Opposite sides use the same cutting line."""
    mat = K.material('tile', (.27, .39, .45) if grey else (.91, .91, .88), .74)
    edge = []
    for k in range(8):
        for u, v in [(0, 0), (18, 0), (15, 14), (34, 14), (31, 0)]:
            edge.append((-150+37.5*k+u, v))
    edge.append((150, 0))
    # Stop before each corner. Both cuts displace in the positive direction.
    outline = ([(x, -150+y) for x, y in edge[:-1]] +
               [(150+y, x) for x, y in edge[:-1]] +
               [(x, 150+y) for x, y in edge[:0:-1]] +
               [(-150+y, x) for x, y in edge[:0:-1]])
    return [K.extrude('foam', np.array(outline)*.001, 0, .010, mat)]


@K.model
def pool_table():
    black, steel, blue, gold, white, red = palette()
    return [lamp(), box('felt', (-400, -280, -48), (520, 390, 0), blue),
            box('cushion', (-400, -280, 0), (-370, 390, 28), black, 4),
            box('wall', (-450, -600, -600), (-420, 620, 900), white)]


@K.model
def computer_stool():
    from models.threads import ridge
    black, steel, board, gold, white, red = palette()
    seat = disc('seat', 160, 0, 16, white, bevel=3)
    for a in np.arange(8)*np.pi/4+np.pi/8:
        K.cut(seat, disc('hole', 16, -1, 18, white, 98*np.cos(a), 98*np.sin(a)))
    parts = [seat, box('lower', (-137, -11, 16), (137, 11, 28), white, 2),
             box('upper', (-11, -137, 28), (11, 137, 40), white, 2),
             disc('washer', 9, 40, 2, steel), disc('stud', 3.3, 42, 10, steel),
             ridge('male', .0033, .0007, .00068, .00125, 7.2, 0, .04245, steel, 24, .0001)]
    for angle in range(0, 360, 90):
        z = .022 if angle % 180 == 0 else .034
        leg = K.sweep('tube', [(.125, 0, z), (.148, 0, z+.004), (.157, 0, z+.017),
                               (.16, 0, z+.035), (.19, 0, .447)], K.circle(.010, 16), white, up=(0, 1, 0))
        parts.append(K.move(leg, rot=(0, 0, angle)))
        a = np.radians(angle)
        parts.append(disc('cap', 10, 447, 5, white, 190*np.cos(a), 190*np.sin(a)))
    return parts


@K.model
def computer_nut():
    from models.threads import ridge
    steel = palette()[1]
    nut = K.extrude('nut', K.circle(.013/np.sqrt(3), 6), 0, .0065, steel, .00025, 2)
    K.cut(nut, disc('bore', 4.1, -1, 9, steel))
    return [nut, ridge('female', .0041, -.0007, .00068, .00125, 4.4, 0, .000575, steel, 24, .0001)]


@K.model
def computer_spanner():
    steel = palette()[1]
    tool = disc('ring', 11, 0, 3, steel)
    K.join(tool, box('handle', (8, -6, 0), (137, 6, 3), steel, .4))
    K.cut(tool, K.extrude('hex', K.circle(.0133/np.sqrt(3), 6), -.001, .004, steel))
    return [tool]


@K.model
def enclosure():
    from models.threads import ridge
    steel = palette()[1]
    body = box('casting', (-50, -50, 0), (50, 50, 44), steel, 2)
    K.cut(body, box('hollow', (-37, -37, 3), (37, 37, 46), steel, 2))
    parts = [body]
    for x in (-43, 43):
        for y in (-43, 43):
            K.cut(body, disc('tap', 2.08, 29, 18, steel, x, y))
            helix = ridge('tapthread', .00208, -.00039, .00037, .0007, 15, 0, .0329, steel, 16, .00006)
            parts.append(K.move(helix, (.001*x, .001*y, 0)))
    return parts


@K.model
def computer_lid():
    steel = palette()[1]
    lid = box('lid', (-50, -50, 0), (50, 50, 6), steel, 1)
    for x in (-43, 43):
        for y in (-43, 43):
            K.cut(lid, disc('through', 2.3, -1, 8, steel, x, y))
            K.cut(lid, disc('sink', 3.9, 2, 5, steel, x, y))
    return [lid, box('tape', (46, -6, 6), (50, 6, 6.2), palette()[5])]


@K.model
def computer_screw():
    from models.threads import ridge
    black = palette()[0]
    head = disc('head', 3.5, 0, 3.8, black, bevel=.25)
    K.cut(head, K.extrude('drive', K.circle(.00315/np.sqrt(3), 6), .0014, .005, black))
    return [head, disc('shaft', 1.61, -12, 12, black),
            ridge('thread', .00161, .00039, .00037, .0007, 16, 0, -.01165, black, 16, .00006)]


@K.model
def computer_rack():
    block = box('rack', (-22, -6, 0), (22, 6, 16), K.material('rack_green', (.02, .34, .14)))
    for x in (-15, 0, 15):
        K.cut(block, disc('hole', 2.35, 2, 16, palette()[1], x))
    return [block]


@K.model
def computer_driver():
    black, steel, board, gold, white, red = palette()
    handle = disc('motor', 18, 65, 155, black, bevel=3)
    bit = K.extrude('bit', K.circle(.003/np.sqrt(3), 6), 0, .010, steel)
    K.join(bit, disc('extension', 4, 9, 49, steel))
    K.join(bit, disc('chuck', 11, 57, 8, steel, bevel=.8))
    return [handle, bit], dict(bit=dict(joint='hinge', axis=[0., 0., 1.],
                                        limits=[-1000., 1000.], q0=0.))


@K.model
def ivory_workbench():
    white = palette()[4]
    return [lamp(), box('top', (-560, -440, -30), (560, 440, 0), white),
            box('wall', (-600, 440, -600), (600, 470, 900), white)]


@K.model
def computer_needle():
    black, steel, board, gold, white, red = palette()
    grey = K.material('base_grey', (.52, .51, .52))
    eye = K.extrude('eye', K.rounded_rect((-.0021, .083), (.0021, .097), .002, 8),
                    -.0008, .0008, steel, axes='xzy')
    K.cut(eye, K.extrude('opening', K.rounded_rect((-.0011, .086), (.0011, .094), .001, 8),
                         -.002, .002, steel, axes='xzy'))
    return [eye, disc('needle', .85, 8, 75, steel),
            box('base', (-50, -20, 0), (50, 20, 8), grey, 1),
            disc('bolt', 2.3, 8, 1, black, -40), disc('bolt', 2.3, 8, 1, black, 40)]


# Looking into the cabinet. Offset coil pair breaks half-turn symmetry.
PINS = [(x, z) for x in (-6, 6) for z in (-11, -4, 3, 9)]


@K.model
def computer_relay():
    black, steel, board, gold, white, red = palette()
    return [box('relay', (-10, -32, -15), (10, 0, 15), K.material('amber', (.57, .28, .06)), .7),
            box('index', (-7, -32.3, 8), (7, -32, 12), white)] + [
        box('blade', (x-1, 0, z-.25), (x+1, 7, z+.25), steel, .08) for x, z in PINS]


@K.model
def computer_panel():
    black, steel, board, gold, white, red = palette()
    socket = box('socket', (-13, 0, -22), (13, 15, 22), black, .6)
    for x, z in PINS:
        K.cut(socket, box('slot', (x-1.2, -1, z-.45), (x+1.2, 9, z+.45), steel))
    worklight = box('worklight', (-200, -690, 390), (200, -515, 400),
                    K.material('worklight', (1., .98, .97), .5, emit=24.))
    parts = [socket, worklight, box('index', (-7, -.3, 17), (7, 0, 20), white),
             box('rail', (-93, 15, -24), (110, 25, 24), steel),
             box('plate', (-150, 25, -110), (180, 29, 250), black),
             box('base', (-150, -135, -115), (180, 29, -110), black),
             box('left', (-150, -135, -110), (-144, 25, 245), black),
             box('right', (174, -135, -110), (180, 25, 245), black),
             box('breaker', (-96, -36, -31), (-20, 15, 43), steel),
             box('contactor', (55, -53, -51), (135, 15, 28), white),
             box('terminal', (-120, -50, 95), (142, 25, 198), steel)]
    for x in (-10.75, 10.75):
        parts.append(box('guide', (x-.5, -5, -15), (x+.5, 0, 15), black))
    for i, x in enumerate(range(-105, 136, 20)):
        parts.append(K.move(disc('lug', 6, 0, 5, gold), (.001*x, -.05, .112), (90, 0, 0)))
        arc = [(x, -38, 95), (x, -45, 71), (x+12, -32, 56),
               (x+18, -7, 52), (x+18, 25, 52)]
        parts.append(K.sweep('loom', np.array(arc)*.001, K.circle(.005, 10),
                             red if i % 5 == 1 else black, up=(1, 0, 0)))
    for i in range(4):
        arc = [(65+i*12, -24, 28), (57+i*11, -28, 39),
               (32+i*5, -19, 36), (25+i*4, 24, -8)]
        parts.append(K.sweep('wire', np.array(arc)*.001, K.circle(.002, 8),
                             (red, gold, board, black)[i], up=(0, 0, 1)))
    return parts


@K.model
def game_console():
    black, steel, board, gold, white, red = palette()
    case = box('shell', (-86, -51, 0), (86, 51, 14), black, 2)
    K.cut(case, box('slot', (41.25, 15, 5.25), (62.75, 53, 8.75), black))
    parts = [case, box('screen', (-73, -42, 14), (73, 42, 14.4), board),
             box('ejector', (42, 17, 5.5), (62, 19, 8.5), steel)]
    for s, color in [(-1, K.material('blue', (.015, .27, .58))), (1, red)]:
        x = s*102
        parts.append(box('control', (x-16, -51, 0), (x+16, 51, 14), color, 6))
        parts.append(disc('stick', 8, 14, 8, black, x, -s*21, 1))
        for a, b in [(7, 0), (-7, 0), (0, 7), (0, -7)]:
            parts.append(disc('key', 2.6, 14, 2, black, x+a, s*19+b))
    return parts, dict(ejector=dict(joint='slide', axis=[0., 1., 0.], limits=[-.001, .0045], q0=.0045))


@K.model
def game_card():
    black, steel, board, gold, white, red = palette()
    shape = [(-.0105, 0), (.008, 0), (.0105, .0025), (.0105, .031), (-.0105, .031)]
    case = K.extrude('card', shape, -.0015, .0015, black, .00012, 2)
    K.paint(case, red, lambda c, n: n.z > .99)
    K.paint(case, gold, lambda c, n: n.z < -.99)
    return [case]


@K.model
def controller():
    black = palette()[0]
    return [box('grip', (-59, -32, 0), (59, 32, 26), black, 8)] + [
        box('handle', (x-15, -49, 0), (x+15, -32, 25), black, 6) for x in (-42, 42)]


@K.model
def taped_preserve_jar():
    black, steel, board, gold, white, red = palette()
    glass = K.material('preserve', (.072, .019, .009), .2)
    body = K.revolve('glass', [(0, 0), (.032, 0), (.035, .004), (.035, .098),
                              (.034, .108), (.029, .115), (.029, .13), (0, .13)], glass, 48)
    K.paint(body, red, lambda c, n: .005 < c.z < .098)
    return [body, disc('lid', 31.5, 130, 10, board, bevel=.8),
            disc('seal', 26, 140, .15, white), disc('foot', 46, -4, 4, black),
            box('tape', (-55, -67, -4), (55, -46, -3.6), steel),
            box('tape', (-55, 46, -4), (55, 67, -3.6), steel)]


@K.model
def honey_workbench():
    wood = K.material('honey', (.66, .32, .081))
    return [lamp(), box('wood', (-510, -410, -34), (510, 410, 0), wood),
            box('wall', (-700, 445, -710), (700, 465, 1200), palette()[0])]


@K.model
def roll_tweezers(bend=0, length=120):
    """Two 0.8 mm spring strips, joined at the blunt end. Rest surfaces."""
    black, steel = palette()[:2]
    parts = [box('weld', (-4.5, length/2-18, 0), (4.5, length/2, 2), black, .4)]
    for s in (-1, 1):
        sections = []
        for d, w, gap, lift in [(18, 9, .2, 0), (50, 9, 2.2, .9),
                                (length-24, 6, 5, 2.3), (length-11, 2.4, 6, 2.8),
                                (length, .8, 6.5, 3.05)]:
            z = 1 + lift + (gap/2+.4)*s
            sections.append([(.001*(x+bend*max(0, (d-length+11)/11)),
                              .001*(length/2-d), .001*(z+q))
                             for x, q in [(-w/2, -.4), (w/2, -.4), (w/2, .4), (-w/2, .4)]])
        part = K.loft('arm', sections, black)
        K.paint(part, steel, lambda c, n: c.y < -.001*(length/2-24))
        parts.append(part)
    return parts


@K.model
def orange_tool_roll():
    """Unloaded envelope. Both binding and mat need deformable cloth."""
    black, steel = palette()[:2]
    orange = K.material('binding', (.96, .24, .018))
    pieces = [box('canvas', (-110, -96, 0), (110, 96, 2), black, .7)]
    for s in (-1, 1):
        pieces.append(box('edge', (-110, s*98-2, 0), (110, s*98+2, 2), orange))
        pieces.append(box('binding', (s*112-2, -100, 0), (s*112+2, 100, 2), orange))
    for i in range(12):
        x = (i-5.5)*16
        # 4 filled left places and two on right, plus driver and a pick.
        occupied = i not in (4, 5, 6, 7)
        h = 8 if occupied else 0
        if occupied:
            pieces += [box('stored', (x-5, -49, 2), (x+5, 64, 10), black, 1),
                       box('tip', (x-2, -74, 4), (x+2, -49, 8), steel, .5)]
        # Shared stitched ends and the strip spanning each tool.
        profile = [(-8, 0), (-5, h), (5, h), (8, 0)] if h else [(-8, 0), (8, 0)]
        poly = [(x+u, 2+v) for u, v in profile]+[(x+u, 3+v) for u, v in profile[::-1]]
        pieces.append(K.extrude('elastic', np.array(poly)*.001, .012, .022, orange, axes='xzy'))
    return pieces


@K.model
def baking_peg(blue=True):
    mat = K.material('peg', (.032, .16, .49) if blue else (.12, .11, .10))
    edge = [(0, -25), (4, -25), (6, -7), (6, 4), (9, 39), (5, 39),
            (1.5, 5), (1.5, -6), (3, -11), (.1, -18), (0, -19)]
    a = K.extrude('lever', .001*np.array(edge), -.0055, .0055, mat)
    b = K.extrude('moving', .001*np.array([(-x, y) for x, y in edge[::-1]]), -.0055, .0055, mat)
    return [a, b, disc('pin', 1.5, -5.5, 11, palette()[1])], dict(
        moving=dict(joint='hinge', axis=[0., 0., -1.], limits=[0., .35], q0=0.))


@K.model
def loaf_tin():
    steel = palette()[1]
    tin = box('tin', (-110, -56, 0), (110, 56, 62), steel, 2)
    K.cut(tin, box('interior', (-109.3, -55.3, .7), (109.3, 55.3, 65), steel, 1.3))
    rim = box('rolled', (-111, -57, 60), (111, 57, 63), steel, 1)
    K.cut(rim, box('opening', (-108, -54, 59), (108, 54, 65), steel, 1))
    return [tin, rim]


@K.model
def folded_liner():
    """Two crossed lengths, unloaded creases along four edges. 60 micron paper."""
    paper = K.material('parchment', (.76, .77, .73))
    parts = []
    for a, width, axes, z in [(107, 53, 'xzy', 0), (53, 106, 'yzx', .06)]:
        half = [(a, .7+z), (a, 64), (a+7, 64), (a+12, 22)]
        points = [(-x, y) for x, y in half[::-1]]+half
        inner = [(a-.06, .76+z), (a-.06, 64.06), (a+7.06, 64.06), (a+12.06, 22)]
        outline = points+inner[::-1]+[(-x, y) for x, y in inner]
        parts.append(K.extrude('paper', .001*np.array(outline), -.001*width, .001*width, paper, axes=axes))
    return parts


@K.model
def folded_jeans():
    denim = K.material('denim', (.045, .084, .151), .9)
    edge = K.material('loop', (.08, .15, .24), .87)
    parts = [box('waist', (-179, -64, 0), (179, 69, 12), denim, 3),
             box('hem', (-179, -64, 12), (179, 6, 16), denim, 1)]
    for x in (-91, 91):
        parts.append(box('fold', (x-88, 69, 0), (x+88, 215, 18), denim, 5))
    for x in (-141, 0, 141):
        for y in (-58, -1):
            parts.append(box('sewn', (x-7, y-3, 16), (x+7, y+3, 17.5), edge))
        parts.append(box('loop', (x-7, -55, 16), (x+7, -4, 17.5), edge))
    return parts


@K.model
def braided_belt():
    brown = K.material('braid', (.116, .052, .023), .8)
    tan = K.material('leather', (.34, .133, .068))
    steel = palette()[1]
    # Bent back on the counter, total length ~920 mm, with leather leading end.
    angles = np.linspace(-np.pi/2, np.pi/2, 36)
    def arc(r):
        return [(316+r*np.cos(a), -180+r*np.sin(a)) for a in angles]
    outer = [(-184, -267.5)]+arc(87.5)+[(89, -92.5)]
    inner = [(-184, -232.5)]+arc(52.5)+[(89, -127.5)]
    strap = K.extrude('belt', np.array(outer+inner[::-1])*.001, 0, .003, brown)
    tip = K.extrude('tip', np.array([(52, -110), (60, -127.5), (89, -127.5),
                                      (89, -92.5), (60, -92.5)])*.001, 0, .004, tan)
    buckle = box('buckle', (-234, -274, 0), (-184, -226, 6), steel, 1.5)
    K.cut(buckle, box('gap', (-229, -269, -2), (-189, -231, 8), steel))
    return [strap, tip, buckle]


def edison_shell(name, socket, mat):
    """E27 rounded helical surface (TIS 4 fig A.3), generated from one single arc spec."""
    from math import pi, sqrt
    from models.threads import arc_ridge
    pitch = .003629
    r_wall = .01335 if socket else .012055
    out = -.001095 if socket else .001095
    slope = .001155 / sqrt(.00205**2 - .001155**2)
    ridge_ob = arc_ridge(
        f'{name}_thread', r_wall, out, .001025, pitch, .02 / pitch,
        pi if socket else 0., 0., mat, fade=.00175, slope=slope, down=True, face=.02, foot=.0005,
    )
    if socket:
        wall = K.revolve(name, [(r_wall, 0), (.017, 0), (.017, .02), (r_wall, .02)], mat, 72)
    else:
        wall = K.revolve(name, [(0, 0), (r_wall, 0), (r_wall, .02), (0, .02)], mat, 72)
    return [wall, ridge_ob]


@K.model
def screw_lamp():
    black, steel, board, gold, white, red = palette()
    cap = edison_shell('cap', False, steel)
    return [*cap, disc('button', 4, -5, 2, gold),
            K.revolve('insulator', [(0, -.003), (.005, -.003), (.012, 0), (0, 0)], black, 32),
            K.revolve('sink', [(0, .02), (.014, .02), (.024, .041), (.024, .05), (0, .05)], steel, 40),
            K.revolve('globe', [(0, .05), (.024, .05), (.024, .085), (.022, .09),
                                 (.017, .093), (0, .094)], white, 40)]


@K.model
def clamped_socket():
    black, steel, board, gold, white, red = palette()
    from models.closures import socket_contact
    pads, joint = socket_contact()
    switch = box('switch', (-20, -20, 0), (20, 20, 19), white, 2)
    K.cut(switch, disc('spring_well', 5.25, 16, 5, steel))
    return [*[K.move(o, (0, 0, .024)) for o in edison_shell('socket', True, gold)],
            switch,
            box('button', (-9, -23, 4), (9, -20, 16), red),
            K.revolve('collar', [(.017, .019), (.02, .019), (.02, .044), (.017, .044)], white, 40),
            box('bar', (20, -3, 8), (161, 3, 16), steel),
            box('clamp', (-32, -6, 0), (-20, 6, 24), black),
            box('jaw', (-51, -49, 0), (-32, 6, 24), black, 3),
            box('frame', (-51, -62, 0), (154, -49, 24), black, 4)]+pads, joint


@K.model
def green_laundry_table():
    green = K.material('laundry_felt', (.072, .24, .223), .95)
    return [lamp(), box('felt', (-490, -370, -30), (490, 370, 0), green, 5),
            box('wall', (-700, 500, -700), (700, 540, 1300), palette()[4])]


@K.model
def foam_display_head():
    white = palette()[4]
    # Horizontal elliptical sections incl. recessed neck and chin.
    rings = []
    for z, rx, ry, dy in [(0, 72, 72, 0), (10, 72, 72, 0), (24, 52, 49, 0),
                          (59, 43, 46, 0), (72, 44, 51, -2), (84, 49, 68, -19),
                          (109, 58, 76, -14), (148, 69, 89, -6), (190, 73, 96, 0),
                          (218, 73, 94, 2), (245, 68, 84, 3), (268, 53, 67, 4),
                          (282, 35, 43, 4), (289, 12, 18, 4)]:
        rings.append([(.001*rx*np.cos(a), .001*(dy+ry*np.sin(a)), .001*z)
                      for a in np.arange(36)*np.pi/18])
    form = K.loft('form', rings, white)
    K.join(form, K.extrude('profile', np.array([(-89, 126), (-110, 134),
                                                (-88, 167)])*.001, -.01, .01, white, axes='yzx'))
    return [form]


@K.model
def clip_badge():
    black, steel, board, gold, white, red = palette()
    # Clip bar through which the flat strap runs, its opening faces +/- x.
    return [box('card', (-27, -105, 0), (27, -15, 1.6), white, .7),
            box('stem', (-5, -19, 1.6), (5, -3, 3.6), steel),
            box('bridge', (-4, -5, 0), (4, 5, 1.3), steel),
            box('back', (-4, 4, 1.3), (4, 5, 19), steel),
            box('front', (-4, -5, 1.3), (4, -4, 19), steel),
            box('cross', (-4, -5, 19), (4, 5, 20.3), steel)]


@K.model
def badge_desk():
    blue = K.material('badge_cloth', (.018, .081, .124))
    return [lamp(), box('felt', (-570, -410, -30), (570, 410, 0), blue),
            box('wall', (-700, 480, -620), (700, 510, 1200), palette()[0])]


@K.model
def linen_trolley():
    black, steel, blue, gold, white, red = palette()
    brown = K.material('bag', (.125, .054, .025))
    # The target pouch is pinned along the perimeter of the bottom gusset.
    parts = [box('panel', (-186, 0, 0), (186, 17, 606), brown),
             box('stitched_base', (-128, -19, 329.4), (-6, 0, 331.1), brown),
             box('rail', (-193, -22, 595), (202, 8, 620), steel, 8),
             box('post', (186, -14, 0), (208, 18, 619), steel, 4),
             box('bin', (208, 0, 0), (457, 173, 600), black)]
    for x in (-62, 62):
        parts += [box('clip', (x-13, -10, 516), (x+13, 0, 579), steel, 4),
                  box('loop', (x-20, -14, 547), (x+20, -10, 596), brown)]
    for z in (80, 206, 332):
        for x in (-67, 67):
            if x < 0 and z == 332:
                continue
            parts += [box('pouch', (x-61, -43, z), (x+61, -41, z+111), brown),
                      box('seam', (x-61, -41, z), (x-59, 0, z+111), brown),
                      box('seam', (x+59, -41, z), (x+61, 0, z+111), brown),
                      box('item', (x-26, -35, z), (x+26, -5, z+(117 if z == 206 and x < 0 else 133)), white if z != 80 else black)]
    return parts


@K.model
def blue_linen_packet():
    return [box('packet', (-46, -3, -31), (46, 3, 31), K.material('navy', (.018, .037, .36)), 1.4),
            box('label', (-31, -3.12, -21), (-5, -3, -14), palette()[4])]


@K.model
def open_mint_folder():
    mint = K.material('mint', (.45, .69, .47))
    return [box('back', (-156, -177, 0), (135, 177, .85), mint),
            box('front', (-450, -164, 0), (-156, 164, .85), mint),
            box('side', (80, -177, .85), (135, 177, 4), mint, .6),
            box('bottom', (-139, -177, .85), (80, -152, 4), mint, .6),
            box('top', (-139, 152, .85), (80, 177, 4), mint, .6),
            disc('snap', 11, .85, 3, palette()[1], -187, -87)]


@K.model
def filing_desk():
    black, steel, blue, gold, white, red = palette()
    grey = K.material('woodgrain', (.36, .34, .31))
    return [lamp(), box('worktop', (-630, -172, -28), (347, 465, 0), grey),
            box('back', (-630, 229, 0), (347, 245, 660), grey),
            box('shelf', (-630, 80, 303), (347, 229, 321), grey),
            box('shelf_top', (-630, 80, 635), (347, 229, 657), grey),
            box('divider', (116, 80, 0), (135, 229, 635), grey),
            box('divider', (-322, 80, 321), (-303, 229, 635), grey),
            box('felt', (-630, 80, 321), (116, 229, 322), red)]


@K.model
def rear_feed_printer():
    black, steel, board, gold, white, red = palette()
    return [box('printer', (-198, -260, 0), (198, -6, 126), white, 7),
            box('base', (-190, -6, 0), (190, 31, 84), white, 3),
            box('roller', (-107, -6, 84), (107, 6, 87), black),
            box('back', (-111, 6, 84), (111, 11, 231), white, 1),
            box('right', (107, -6, 84), (121, 6, 147), white),
            box('guide', (-118, -6, 84), (-107, 6, 146), steel),
            box('key', (138, -44, 126), (170, -21, 129), red, 1),
            box('keyboard', (-194, 62, 0), (220, 205, 19), black, 3)]


@K.model
def blue_tape_dispenser():
    """Fixed housing, origin on spindle. Unloaded exposed tape until peel/tear."""
    blue = K.material('blue_dispenser', (.024, .109, .48), .25)
    film = K.material('tape_frost', (.94, .95, .93), .17, clear=.91)
    black, steel, board, gold, white, red = palette()
    parts = [box('base', (-22, -82, -49), (22, 49, -38), blue, 3),
             box('back', (-22, 40, -40), (22, 48, 30), blue, 2),
             box('front', (-22, -82, -40), (22, -71, 27), blue, 2),
             box('anvil', (-14, -78, 26), (14, -71, 33.5), steel),
             box('exposed', (-9.5, -77, 33.5), (9.5, 0, 33.55), film)]
    for x in (-22, 13):
        parts += [box('wall', (x, -42, -42), (x+9, 45, 23), blue, 2),
                  box('lip', (x, -80, -41), (x+9, -41, -7), blue, 2)]
    for x in range(-12, 12, 2):
        tooth = K.extrude('tooth', np.array([(x,32), (x+2,32), (x+1,35)])*.001, 0, .00045, steel)
        parts.append(K.move(tooth, (0, -.078, 0), (90, 0, 0)))
    parts.append(K.move(disc('spindle', 12.6, -14, 28, black), rot=(0, 90, 0)))
    roll = K.revolve('roll', [(.0128,-.0095), (.0335,-.0095), (.0335,.0095), (.0128,.0095)], white, 64)
    parts.append(K.move(roll, rot=(0, 90, 0)))
    return parts, dict(roll=dict(joint='hinge', axis=[1., 0., 0.], limits=[-1000.,1000.], q0=0.))


@K.model
def packing_bench():
    green = K.material('packing_green', (.028, .223, .158))
    return [lamp(), box('table', (-620, -150, -40), (620, 540, 0), green),
            box('rail', (-620, -154, -40), (620, -150, 0), palette()[1])]


@K.model
def parcel_station():
    black, steel, board, gold, white, red = palette()
    wood = K.material('label_table', (.29, .129, .052))
    yellow = K.material('release_paper', (.89, .78, .35))
    parts = [lamp(), box('desk', (-560, -270, -32), (560, 270, 0), wood, 3),
             box('backing', (35, -112, 0), (205, 112, .18), yellow)]
    for y in (0, 59):
        parts.append(box('unused', (42, y-27, .18), (142, y+27, .28), white))
        for x in range(50, 82, 3):
            parts.append(box('bars', (x, y-14, .28), (x+1, y+10, .34), black))
    return parts


@K.model
def orange_parcel():
    orange = K.material('parcel_wrap', (.91, .245, .014), .37)
    return [box('packet', (-130, -106, 0), (130, 106, 47), orange, 17),
            box('seal', (-132, -109, 18), (132, 109, 20), orange, .7)]

