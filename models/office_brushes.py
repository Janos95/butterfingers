"""DROID's IRIS lab, the office with the long oak table, and the things on it (22 May 2023)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import _cork, _weave, lab_stand

DEEP, LONG = .93, 2.11                                   # the table: from the arm's side to the wall, along the wall


def _yellow_oak(path):
    n = 1024
    long, fine = T._noise(n, n, (90, 4), 6), T._noise(n, n, (300, 9), 7)
    return T._save(path, T._mix([.62, .455, .10], [.78, .60, .185], np.clip(.55*long+.45*fine, 0, 1)))


def _sweet(name, x, y, yaw):
    """Wrapped sweet, 6 cm with its twisted ends: white in the middle, brown and green ends."""
    white, green = K.material('foosball_sweet_white', (.86, .87, .86), .35), K.material('foosball_sweet_green', (.03, .30, .06), .3, .3)
    brown = K.material('foosball_sweet_brown', (.20, .045, .02), .3, .3)
    rows = [(-.030, .017, .003), (-.022, .013, .005), (-.0135, .005, .005), (-.0125, .013, .011), (-.008, .0165, .0135),
            (.008, .0165, .0135), (.0125, .013, .011), (.0135, .005, .005), (.022, .013, .005), (.030, .017, .003)]
    ob = K.loft(name, [[(a, .5*w*cos(2*pi*k/14), .0070+.5*h*sin(2*pi*k/14)) for k in range(14)] for a, w, h in rows], white)
    K.paint(ob, green, lambda c, n: c.x > .0130)
    K.paint(ob, brown, lambda c, n: c.x < -.0130)
    return K.move(ob, (x, y, .0003), (0, 0, yaw))


@K.model
def oak_office(ground=-.72, sweets=()):
    """The oak table, z = 0 is its top, and the room round it. Origin: the table's corner at the arm's left; x towards the wall behind the table, y along the wall to the left,
    so the table lies at negative y. sweets: x, y, yaw of wrapped sweets lying fast on it."""
    oak = K.material('foosball_yellow_oak', rough=.32, image=_yellow_oak(K.TEX/'foosball_yellow_oak.jpg'))
    black, chrome = K.material('chair_black', (.018, .018, .02), .5), K.material('chrome', (.68, .68, .69), .18, .9)
    white, far = K.material('foosball_office_wall', (.62, .625, .60), .8), K.material('foosball_office_far', (.13, .14, .14), .8)
    floor = K.material('carpet', rough=.98, image=_weave(K.TEX/'carpet_dark.jpg', [.052, .056, .064], [.022, .024, .029], 14))
    alu, cork = K.material('board_frame', (.42, .42, .43), .35, .8), K.material('cork', rough=.9, image=_cork(K.TEX/'cork.jpg'))
    lamp = K.material('panel_light', (1., .98, .95), .5, emit=9.)
    edge = K.material('foosball_oak_edge', (.22, .11, .035), .5)
    x0, x1, y0, y1, h = -3.0, DEEP+.004, -4.6, 4.4, 2.0
    parts = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor, .8, 0),
             K.box('wall_board', (x1, -2.75, ground), (x1+.1, 3.0, h), white),
             K.box('wall_next', (x1+.0, 3.0002, ground), (x1+.1, y1+.1, h), far),
             K.box('wall_open', (x1, y0, ground), (x1+.1, -2.7502, h), far),
             K.box('wall_right', (x0-.1, y0-.1, ground), (x1+.1, y0, h), far),
             K.box('wall_left', (x0-.1, y1, ground), (x1+.1, y1+.1, h), far),
             K.box('wall_back', (x0-.1, y0, ground), (x0, y1, h), far),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white)]
    tiles = (('red', .30, .15), ('red', .30, .74), ('orange', -.30, -1.66), ('orange', -.90, .74), ('red', -.30, 1.90),
             ('orange', -.90, 1.90), ('orange', -1.5, 1.32), ('orange', -1.5, 2.5), ('red', -2.1, -.45),
             ('orange', -2.1, 1.9))
    for i, (c, a, b) in enumerate(tiles):
        parts.append(K.box(f'tile_{i}', (a+.002, b+.002, ground+.0002), (a+.590, b+.590, ground+.0012),
                           K.material(f'foosball_tile_{c}', (.30, .014, .008) if c == 'red' else (.72, .33, .006), .97)))
    for n, a, b in (('main', -LONG, 0), ('next', .855, 2.23)):
        top = K.slab(f'table_{n}', (0, a, -.028), (DEEP, b, 0), oak, .9, .0015, 1)
        K.paint(top, edge, lambda c, n: abs(n.z) < .5)
        parts.append(top)
        for i, y in enumerate((a+.28, b-.30)):
            parts += [K.box(f'post_{n}_{i}', (.44, y, ground+.04), (.50, y+.04, -.0282), black, .003, 1),
                      K.box(f'foot_{n}_{i}', (.12, y-.005, ground+.0014), (.82, y+.045, ground+.0398), chrome, .004, 1)]
    # Cork board: its corner next to the table was measured, the rest follows it.
    y, z = .50, .185
    parts += [K.box('cork_board', (x1-.0145, y+.018, z+.018), (x1-.0002, 2.15, 1.35), cork),
              K.box('frame_low', (x1-.020, y, z), (x1-.0002, 2.15, z+.0178), alu, .002, 1),
              K.box('frame_side', (x1-.020, y, z+.018), (x1-.0002, y+.0178, 1.35), alu, .002, 1)]
    K.box_uv(parts[-3], .5)
    # Black chair beside the table with a coral jumper over its back.
    coral = K.material('foosball_coral', (.70, .115, .095), .95)
    chair = [K.box('seat', (-.22, -.22, ground+.43), (.22, .22, ground+.46), black, .012, 3),
             K.box('back', (-.21, .205, ground+.50), (.21, .225, ground+.75), black, .010, 3)]
    chair += [K.box(f'leg_{i}', (a-.009, b-.009, ground+.0014), (a+.009, b+.009, ground+.4298),
                    chrome) for i, (a, b) in enumerate(((-.2, -.2), (.2, -.2), (-.2, .2), (.2, .2)))]
    chair += [K.box(f'arm_{i}', (a-.009, .2252, ground+.40), (a+.009, .240, ground+.72), chrome) for i, a in enumerate((-.12, .12))]
    loops, rng = [], np.random.default_rng(4)
    ph = rng.uniform(0, 2*pi, 6)
    for z, a, b in ((-.40, .150, .075), (-.34, .165, .085), (-.24, .175, .090), (-.12, .180, .092), (0., .182, .090),
                    (.06, .175, .080), (.10, .150, .062), (.125, .090, .035)):
        loop = []
        for k in range(72):
            t = 2*pi*k/72
            q = 1+.05*sin(7*t+ph[0]+9*z)+.035*sin(12*t+ph[1]-14*z)+.03*sin(3*t+ph[2]+22*z)
            loop.append((.86*a*q*cos(t), .86*b*q*sin(t), .9*z+.022*sin(2*t+ph[3])+.010*sin(5*t+ph[4])))
        loops.append(loop)
    chair.append(K.move(K.loft('jumper', loops, coral), (.02, .215, ground+.665)))
    parts += [K.move(p, (.055, .16, 0), (0, 0, -66)) for p in chair]
    # What the cameras show of the rest of the room: more chairs, a white table, dark cupboards, lit windows.
    for i, (x, y, a) in enumerate(((-1.35, 1.35, 20), (-1.9, 2.3, 100))):
        more = [K.box(f'seat{i}', (-.21, -.21, ground+.44), (.21, .21, ground+.465), black, .010, 3),
                K.box(f'back{i}', (-.20, .20, ground+.50), (.20, .222, ground+.84), black, .008, 3)]
        more += [K.box(f'chrome{i}_{k}', (p-.008, q-.008, ground+.0014), (p+.008, q+.008, ground+.4398),
                       chrome) for k, (p, q) in enumerate(((-.19, -.19), (.19, -.19), (-.19, .19), (.19, .19)))]
        parts += [K.move(p, (x, y, 0), (0, 0, a)) for p in more]
    pale, grey = K.material('laminate_white', (.86, .875, .90), .32), K.material('foosball_cupboard', (.24, .25, .26), .5)
    parts += [K.box('far_top', (-2.4, 2.75, -.04), (-1.4, 3.6, -.015), pale, .002, 1),
              K.box('far_leg', (-1.93, 3.15, ground+.0014), (-1.87, 3.21, -.0402), chrome)]
    parts += [K.box(f'cupboard_{i}', (.45, -3.35-.62*i, ground+.0014), (.92, -2.76-.62*i, .30), grey, .003, 1) for i in range(2)]
    parts += [K.box('window', (-1.9, y1-.012, -.10), (.4, y1-.0002, 1.2), K.material('foosball_window', (.75, .85, .95), .5, emit=1.2)),
              K.box('print', (x1-.012, 3.05, .10), (x1-.0002, 4.2, 1.2), K.material('foosball_print', (.42, .40, .42), .6))]
    parts += [K.box(f'light_{i}', (x-.3, y-.6, h-.02), (x+.3, y+.6, h-.001), lamp, .004,
                    1) for i, (x, y) in enumerate(((-.3, -1.4), (-.3, .9), (-2., -1.4), (-2., .9), (-1.2, 3.)))]
    return K.cut_up(parts+[_sweet(f'sweet_{i}', *s) for i, s in enumerate(sweets)])


def _hair(path):
    n = 512
    return T._save(path, T._mix([.030, .030, .036], [.17, .17, .19], T._noise(n, n, (190, 3), 31)**2))


def _oval(x, half, top, low, power, n=40):
    """Cross-section across x: a rounded box."""
    s = lambda v: (1 if v > 0 else -1)*abs(v)**(2/power)
    return [(x, half*s(cos(t)), (top+low)/2+(top-low)/2*s(sin(t))) for t in (2*pi*(k+.5)/n for k in range(n))]


@K.model
def office_brush():
    """Hand brush as it rests on z = 0: the handle's end at x = 0, 35 mm up, its bristles at x = .29. White shell, black handle 36.6 mm wide with an orange eye."""
    shell, rubber = K.material('foosball_brush_white', (.86, .87, .87), .25), K.material('foosball_brush_handle', (.032, .032, .036), .5)
    orange = K.material('foosball_brush_orange', (.80, .10, .015), .4)
    hair = K.material('foosball_bristle', rough=.95, image=_hair(K.TEX/'foosball_hair.jpg'))
    keys = np.array([(0, .0080, .0355, .0265, 2.2), (.002, .0120, .0385, .0225, 2.2), (.007, .0160, .0410, .0185, 2.3),
                     (.014, .0178, .0425, .0168, 2.4), (.037, .0183, .0430, .0155, 2.5), (.070, .0183, .0390, .0125, 2.5),
                     (.107, .0180, .0345, .0080, 2.5),
                     (.120, .0240, .0338, .0055, 2.6), (.140, .0410, .0330, .0020, 2.8), (.160, .0560, .0320, .0004, 3.),
                     (.180, .0655, .0310, .0000, 3.2), (.205, .0715, .0290, .0005, 3.4), (.2325, .0735, .0265, .0025, 3.6)])
    at = sorted({*keys[:, 0], *np.arange(.012, .230, .005).round(4), *np.arange(.0192, .056, .0012).round(4)})   # dense: the pads touch at corners of triangles
    ob = K.loft('brush', [_oval(x, *(float(np.interp(x, keys[:, 0], keys[:, k])) for k in range(1, 5)), 64) for x in at], shell)
    K.paint(ob, rubber, lambda c, n: c.x < .1065)
    K.paint(ob, orange, lambda c, n: ((c.x-.037)/.0165)**2+(c.y/.0095)**2 < 1 and n.z > .5)
    rows = [(.226, .0680, .0230, .0050), (.240, .0685, .0215, .0040), (.260, .0690, .0190, .0022), (.280, .0690, .0165, .0004), (.292, .0685, .0145, .0000)]
    return [ob, K.box_uv(K.loft('bristles', [_oval(x, a, b, c, 5., 48) for x, a, b, c in rows], hair), 6.)]


def _square(w, r, z, n=8):
    return [(x, y, z) for x, y in K.rounded_rect((-w/2, -w/2), (w/2, w/2), r, n)]


@K.model
def office_red_lid(w=.120, r=.042, h=.0125):
    """Red plastic lid of the food box, lying as it is used: raised rim 6 mm wide, a groove inside it, a low panel in the middle; hollow below."""
    red = K.material('foosball_lid_red', (.62, .022, .008), .3)
    q = lambda d, z: _square(w-2*d, max(r-d, .006), z)
    rows = [q(.030, .0062), q(.0090, .0062), q(.0062, .0080), q(.0030, .0080), q(.0022, .0002), q(.0008, 0), q(0, .0010),
            q(.0004, h-.0020), q(.0016, h-.0004), q(.0030, h), q(.0050, h), q(.0064, h-.0006), q(.0078, .0086),
            q(.0110, .0082), q(.0250, .0082), q(.0262, .0092), q(.0400, .0092)]
    return [K.loft('red_lid', rows, red)]


@K.model
def clear_food_box(w=.125, foot=.092, h=.068, inside=True):
    """Clear food box, drawn pale and solid: rounded square, wider at the top, with a flat rim. inside: with a wrapped sweet lying fast in it."""
    pale = K.material('clear_food_box', (.62, .52, .30), .2)
    k = w/.125
    ring = lambda a, r, z: _square(a, r, z)
    rows = [ring(foot-.030, .015, .0012), ring(foot-.012, .024, .0012), ring(foot-.008, .026, 0),
            ring(foot-.002, .029, .0008), ring(foot+.003, .031, .006), ring(.1085*k, .042, h*.52),
            ring(.1155*k, .0455, h-.0100), ring(w-.0010, .0490, h-.0088), ring(w, .0495, h-.0076), ring(w, .0495, h-.0010),
            ring(w-.0012, .0490, h), ring(w-.0062, .0465, h), ring(w-.0074, .0460, h-.0012), ring(.1130*k, .0440, h-.0100),
            ring(.1060*k, .0405, h*.52), ring(foot, .0295, .0064), ring(foot-.006, .027, .0030),
            ring(foot-.030, .015, .0026)]
    return [K.loft('food_box', rows, pale)]+([K.move(_sweet('sweet', 0, 0, 0), (.004, -.006, .0026), (0, 0, 35))] if inside else [])


def _xmas(path):
    """The mug's band: dark green with white flowers and red berries, over white. u around, v up."""
    from PIL import Image, ImageDraw
    w, h = 2048, 512
    im, rng = Image.new('RGB', (w, h), (226, 228, 226)), np.random.default_rng(8)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 20, w, 300), fill=(22, 62, 44))
    for k in range(26):
        d.ellipse((k*w/26, 270, k*w/26+w/26+4, 325), fill=(22, 62, 44))
    for k in range(18):
        x, y, red = (k+.5)*w/18+rng.uniform(-20, 20), rng.uniform(100, 240), k % 2
        for a in np.arange(5)*2*pi/5+rng.uniform(0, 1):
            d.ellipse((x+22*cos(a)-13, y+22*sin(a)-13, x+22*cos(a)+13, y+22*sin(a)+13), fill=(176, 34, 30) if red else (222, 226, 214))
    im.save(path, quality=94)
    return path


@K.model
def xmas_mug(r=.0605, height=.090, wall=.0042):
    """Wide low mug, white with a green Christmas band under its rim; the handle towards +x."""
    white, band = K.material('mug_white', (.88, .88, .87), .25), K.material('foosball_xmas', rough=.3, image=_xmas(K.TEX/'foosball_xmas.jpg'))
    out = K.smooth([(r-.016, .0002), (r-.008, .0035), (r-.0022, .016), (r-.0004, .032)], 5)
    inn = K.smooth([(r-wall-.0002, .034), (r-wall-.002, .019), (r-.016, .0085), (r-.028, .0066)], 5)
    mug = K.revolve('mug', [(0, .0014), (r-.022, .0014), (r-.0205, 0), (r-.0165, 0)]+[tuple(p) for p in out]+[(r, .040),
                            (r, .055), (r, .070), (r, height-.0016), (r-.0012, height), (r-wall+.0012, height),
                            (r-wall, height-.0016), (r-wall, .070),
                            (r-wall, .050)]+[tuple(p) for p in inn]+[(0, .0062)], white, 96)
    uv = mug.data.uv_layers['UVMap'].data
    for f in mug.data.polygons:
        for li in f.loop_indices:
            uv[li].uv[1] = min(max(mug.data.vertices[mug.data.loops[li].vertex_index].co.z/height, 0), 1)
    K.paint(mug, band, lambda c, n: n.x*c.x+n.y*c.y > .5*c.xy.length and .034 < c.z < height-.002)
    line = K.smooth([(r-.0016, 0, .074), (r+.010, 0, .0755), (r+.022, 0, .070), (r+.0285, 0, .054), (r+.026, 0, .036),
                     (r+.014, 0, .024), (r-.0030, 0, .021)], 5)
    ring = [(.0085*abs(cos(a))**.7*(1 if cos(a) > 0 else -1), .0037*abs(sin(a))**.8*(1 if sin(a) > 0 else -1)) for a in (2*pi*k/20 for k in range(20))]
    return [K.join(mug, K.sweep('handle', line, ring, white, up=(0, 1, 0)))]


@K.model
def office_low_stand(ground=-.78):
    """lab_stand on shorter legs, down to this floor."""
    black = K.material('stand_black', (.030, .032, .036), .38)
    return [p for p in lab_stand() if not p.name.startswith('stand_leg')]+[K.box(f'stand_leg_{i}', (x, y, ground+.0002),
            (x+.05, y+.05, -.0452), black, .003,
            1) for i, (x, y) in enumerate(((-.60, -.44), (.11, -.42), (-.60, .24), (.11, .23)))]
