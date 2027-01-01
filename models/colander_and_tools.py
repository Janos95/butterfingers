"""Things of (DROID recordings of RAIL, IRIS, ILIAD, TRI): each measured in both room pictures of its recording. z = 0 is the foot of every thing."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


def _slab(name, lo, hi, mat, scale, r=0., shift=0.):
    ob = K.box_uv(K.box(name, lo, hi, mat, r, 2), scale)
    if shift:
        for d in ob.data.uv_layers['UVMap'].data:
            d.uv = d.uv[0]+shift, d.uv[1]+.37*shift
    return ob


@K.model
def salt_shaker(foot=.0350, top=.0285, body=.0535, height=.0785, cap=.0147):
    """Diner salt shaker: a square white body that narrows upwards, a round steel cap with five holes. foot, top: sides of the square below and at the shoulder; cap: radius."""
    white, steel = K.material('colander_white', (.90, .89, .86), .35), K.material('colander_cap_steel', (.72, .72, .72), .28, .9)
    levels = [(0., foot/2-.0010), (.0012, foot/2)] + [(z, foot/2+(top-foot)/2*z/body) for z in (.012, .024, .036, .046, body-.0015)] + [(body, top/2-.0012)]
    ob = K.loft('shaker', [[(x, y, z) for x, y in K.rounded_rect((-a, -a), (a, a), .0030, 4)] for z, a in levels], white)
    z = body-.0006
    line = [(0, z), (.0098, z), (.0098, body+.0024), (cap-.0010, body+.0034), (cap, body+.0050), (cap, body+.0085), (cap, body+.0125)]
    h = height-(body+.0125)
    line += [(cap*cos(q), body+.0125+h*sin(q)) for q in np.radians((18, 36, 54, 72))]+[(0, height)]
    K.join(ob, K.revolve('cap', line, steel, 40))
    return [ob]


@K.model
def deep_steel_bowl(r=.0582, foot=.0462, height=.0485, wall=.0014):
    """Deep steel bowl with a flat bottom and a narrow rolled rim."""
    mat, b = K.material('colander_bowl_steel', (.66, .65, .64), .24, .92), r-.0018
    out = [(0, 0), (foot-.0050, 0), (foot-.0018, .0008), (foot, .0042)]+[(foot+(b-foot)*t, .0042+(height-.0066)*t) for t in (.33, .66, 1.)]
    rim = [(r-.0004, height-.0020), (r, height-.0010), (r-.0006, height), (r-.0020, height)]
    ins = [(b-wall, height-.0030)]+[(foot-wall+(b-foot)*t, .0046+(height-.0070)*t) for t in (.66, .33, 0.)]+[(foot-wall-.0022, .0024),
            (foot-.0085, wall), (0, wall)]
    return [K.revolve('bowl', out+rim+ins, mat, 64)]


def _fruit(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (1024, 280), (235, 150, 20))
    d, r = ImageDraw.Draw(im), np.random.default_rng(3)
    for _ in range(26):
        x, y, s = r.integers(0, 1024), r.integers(0, 280), r.integers(40, 80)
        d.ellipse((x-s, y-s, x+s, y+s), fill=((240, 190, 40), (225, 70, 15), (245, 165, 25))[r.integers(3)])
    d.rectangle((90, 0, 400, 280), fill=(228, 220, 205))
    d.ellipse((190, 12, 330, 62), fill=(200, 40, 30))
    for i in range(7):
        d.rectangle((115, 78+i*27, 370-15*(i % 3), 84+i*27), fill=(120, 110, 100))
    im.save(path)
    return path


@K.model
def fruit_tin(r=.0318, height=.0560):
    """Empty opened tin of fruit: orange label with a pale panel, bare steel inside."""
    steel, w = K.material('colander_tin', (.62, .64, .67), .35, .7), .0011
    line = [(0, .0008), (r-.003, .0008), (r-.002, 0), (r-.0002, .0006), (r-.0002, .0020), (r-.0008, .0032),
            (r-.0008, height-.0040), (r, height-.0028), (r, height-.0006), (r-.0006, height), (r-.0016, height-.0004),
            (r-.0008-w, height-.0030), (r-.0008-w, .0030), (r-.004, .0022), (0, .0022)]
    ob = K.revolve('tin', line, steel, 56)
    label = K.material('colander_fruit_label', rough=.45, image=_fruit(K.TEX/'colander_fruit_label.png'))
    K.paint(ob, label, lambda c, n: .0032 < c.z < height-.0040 and np.hypot(c.x, c.y) > r-.0012)
    uv, slot, me = ob.data.uv_layers['UVMap'].data, len(ob.data.materials)-1, ob.data
    for p in me.polygons:
        if p.material_index == slot:
            for i in p.loop_indices:
                uv[i].uv = uv[i].uv[0], min(max((me.vertices[me.loops[i].vertex_index].co.z-.0032)/(height-.0072), 0), 1)
    return [ob]


@K.model
def colander_screwdriver(r=.0150, handle=.0970, tip=.1945):
    """Screwdriver lying along x, its tip towards +x: a black handle with four yellow pads, a waist before the blue collar, a steel blade. The origin is on the axis in the middle of the handle.
    Points every 4 mm where jaws hold it."""
    black, yellow = K.material('colander_grip_black', (.045, .045, .05), .38), K.material('colander_grip_yellow', (.90, .72, .04), .4)
    blue, steel = K.material('colander_collar_blue', (.05, .08, .42), .35), K.material('colander_blade', (.66, .66, .67), .26, .9)
    n, a = 56, -handle/2
    line = [(.012, .0030), (.0008, .0045), (0, .0085), (.0022, .0118), (.0060, .0138),
            (.0100, .0147)]+[(x, r) for x in np.arange(.0130, .0440, .0030)]+[(.0460, .0147), (.0500, .0141),
            (.0540, .0133), (.0580, .0124), (.0620, .0117),
            (.0660, .0113), (.0700, .0112), (.0740, .0114), (.0780, .0119), (.0820, .0126), (.0850, .0131), (.0862, .0133),
            (.0868, .0139), (.0890, .0143), (.0930, .0143), (.0958, .0134), (handle, .0112), (handle+.0002, .0040)]
    ob = K.loft('driver', [[(a+x, q*cos(t), q*sin(t)) for t in (2*pi*j/n for j in range(n))] for x, q in line], black)
    pad = lambda c: min(abs((np.arctan2(c.z, c.y)-pi/4-k*pi/2+pi) % (2*pi)-pi) for k in range(4))
    K.paint(ob, yellow, lambda c, m: ((c.x-a-.0290)/.0190)**2+(pad(c)/.44)**2 < 1 and c.x > a+.004)
    K.paint(ob, blue, lambda c, m: c.x > a+.0860)
    x, e = handle/2, a+tip
    rod = [(0, x-.004), (.0032, x-.004), (.0032, e-.0110), (.0029, e-.0060), (.0014, e-.0006), (0, e)]
    return [K.join(ob, K.move(K.revolve('shaft', rod, steel, 18), (0, 0, 0), (0, 90, 0)))]


@K.model
def white_colander(r=.1340, height=.1530, foot=.0600, wall=.0026):
    """White plastic colander: a deep round bowl on a flat foot with a broad lip. Its slits and holes are painted, not cut: nothing in our scenes goes through them."""
    white, slit = K.material('colander_colander_white', (.90, .90, .89), .4), K.material('colander_slit', (.10, .085, .06), .8)
    out = K.smooth([(foot, .0010), (foot+.0060, .0060), (.0760, .0170), (.0890, .0330), (.0980, .0520), (.1050, .0760),
                    (.1105, .1020), (.1150, .1270), (.1180, height-.0100)], 2)
    out = [(float(p[0]), float(p[1])) for p in out]
    ins = [(p-wall, max(z, 0)+wall*max(0., 1-z/.06)) for p, z in out if z > .004]
    lip = [(.1200, height-.0062), (.1270, height-.0050), (r-.0012, height-.0072), (r, height-.0058),
           (r-.0004, height-.0030), (r-.0040, height-.0008), (r-.0090, height), (.1190, height-.0014),
           (.1165, height-.0050)]
    ob = K.revolve('colander', [(0, .0010), (foot-.004, .0010), (foot-.003, 0),
                                (foot-.0008, 0)]+out+lip+ins[::-1]+[(.0560, .0056), (.0460, .0047), (.0400, .0045),
                                (.0370, .0044), (.0310, .0042), (.0280, .0041), (.0220, .0040), (.0190, .0040),
                                (0, .0039)], white, 144)
    turn = lambda c: int(np.degrees(np.arctan2(c.y, c.x))/2.5 // 1) % 144
    def hole(c, n):
        q, k = np.hypot(c.x, c.y), turn(c)
        return .0230 < c.z < .0800 and k % 6 == 0 or c.z < .0060 and (.0190 < q < .0220 and k % 16 == 0 or .0280 < q < .0310 and k % 12 == 0 or .0370 < q < .0400 and k % 9 == 0)
    return [K.paint(ob, slit, hole)]


@K.model
def mixing_bowl(r=.1234, height=.1410, foot=.0480, wall=.0016, shirts=False):
    """Steel mixing bowl with a narrow lip. shirts: green and white striped cloth lies in it, own closed parts of the same body."""
    steel = K.material('colander_mixing_steel', (.60, .59, .56), .27, .92)
    out = K.smooth([(foot, .0006), (foot+.016*r/.12, .0070), (.70*r, .24*height), (.835*r, .42*height),
                    (.915*r, .64*height), (.955*r, .84*height), (.965*r, height-.0030)], 5)
    out = [(float(p[0]), max(float(p[1]), 0.)) for p in out]
    ins = [(p-wall, z+wall*max(0., 1-z/.05)) for p, z in out if z > .003]
    ob = K.revolve('bowl', [(0, .0008), (foot-.003, .0008), (foot-.002, 0)]+out+[(r-.0004, height-.0026), (r, height-.0012),
                            (r-.0008, height), (.965*r-wall, height-.0006)]+ins[::-1]+[(foot-.006, .0026),
                            (0, .0026)], steel, 96)
    if not shirts:
        return [ob]
    rng, white = np.random.default_rng(4), K.material('colander_shirt_white', (.86, .86, .83), .9)
    green = K.material('colander_shirt_green', (.10, .19, .12), .9)
    cloth = []
    for i, (x, y, z, a, b, h, yaw) in enumerate(((-.035, .010, .100, .050, .034, .060, 20),
            (.030, .030, .096, .046, .034, .044, 100), (.045, -.030, .094, .038, .030, .036, 40),
            (-.010, -.045, .090, .050, .036, .030, 160), (0, 0, .060, .075, .070, .040, 0))):
        loops = []
        for k in range(1, 9):
            t = pi*k/9
            loops.append([(a*sin(t)*cos(q)*(1+.16*sin(3*q+i+2*t)), b*sin(t)*sin(q)*(1+.16*sin(3*q+i+2*t)),
                           -h*cos(t)*(1+.05*sin(4*q))) for q in 2*pi*np.arange(28)/28])
        lump = K.move(K.move(K.loft(f'lump_{i}', loops, white), rot=(rng.uniform(-15, 15), 0, yaw)), (x, y, z))
        c0, s0 = cos(radians(yaw)), sin(radians(yaw))
        if i < 4:
            K.paint(lump, green, lambda c, n: ((c.x-x)*c0+(c.y-y)*s0+.05*(c.z-z)) % .020 < .008)
        cloth.append(lump)
    return [ob, *cloth]


@K.model
def sanitizer(w=.088, d=.054, shoulder=.180, top=.268):
    """Big clear bottle of hand sanitizer with a white pump, its width along x, nearly empty. The engine has no clear things: it is drawn pale."""
    clear, label = K.material('colander_clear', (.52, .54, .52), .12), K.material('colander_clear_label', (.80, .81, .80), .5)
    blue, white = K.material('colander_label_blue', (.10, .12, .45), .45), K.material('colander_pump_white', (.90, .90, .89), .4)
    a, b = w/2, d/2
    ring = lambda a, b, q, z: [(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), q, 7)]
    ob = K.loft('bottle', [ring(a-.004, b-.004, .016, 0), ring(a-.0008, b-.0008, .020, .0014), ring(a, b, .021, .006),
                           ring(a, b, .021, .034), ring(a, b, .021, .046), ring(a, b, .021, .130),
                           ring(a, b, .021, shoulder-.040), ring(a-.004, b-.002, .021, shoulder-.024),
                           ring(a-.014, b-.006, .019, shoulder-.009), ring(.0180, .0165, .0150, shoulder)], clear)
    K.paint(ob, label, lambda c, n: abs(n.y) > .75 and .046 < c.z < .131)
    K.paint(ob, blue, lambda c, n: abs(n.y) > .75 and .034 < c.z < .046)
    z = shoulder
    K.join(ob, K.revolve('neck', [(0, z-.003), (.0150, z-.003), (.0150, z+.005), (.0165, z+.006), (.0165, z+.028),
                                  (.0130, z+.032), (.0070, z+.034), (.0055, z+.036), (.0055, top-.012), (.0100, top-.011),
                                  (.0105, top-.002), (0, top)], white, 32))
    K.join(ob, K.box('nozzle', (-.0055, 0, top-.0095), (.0055, .042, top-.0015), white, .002, 2))
    ob.name = 'bottle'
    return [ob]


def _bar_plan():
    """The dark counter seen from above, in the arm's frame."""
    return [(1.20, .95), (.700, .95), (.680, .45), (.678, .25), (.692, .02), (.722, -.16), (.742, -.30), (.765, -.39),
            (.800, -.455), (.850, -.505), (.920, -.545), (1.0, -.560), (1.10, -.540), (1.17, -.47), (1.20, -.35)]


@K.model
def bar_kitchen(top=.0435, bar=.2040, ground=-.7065, h=1.75, yaw=11.):
    """Kitchen of an old flat, in the arm's frame: a maple table before the arm, behind it a higher dark bar with a rounded end, at the left a cream worktop with drawers, at the right a panelled wall;
    beyond the bar a living room with windows, a red sofa, a low white shelf with a television and a whiteboard. Table and bar are measured, the rest only roughly."""
    from models.kitchen_robot_stand import _maple, _oak_floor
    from models.dining_room import _mahogany
    maple = K.material('colander_maple', rough=.42, image=_maple(K.TEX/'maple.jpg'))
    dark = K.material('colander_bar_wood', rough=.28, image=_mahogany(K.TEX/'counter_mahogany.jpg'))
    edge = K.material('colander_bar_edge', (.20, .070, .030), .3)
    cream, paint = K.material('colander_cream', (.82, .79, .66), .8), K.material('colander_paint', (.83, .81, .68), .45)
    tile = K.material('colander_worktop', (.86, .85, .76), .3)
    oak = K.material('colander_oak', rough=.4, image=_oak_floor(K.TEX/'oak.jpg'))
    grey, black = K.material('colander_blue_grey', (.36, .39, .42), .85), K.material('colander_black', (.03, .03, .035), .5)
    red, white = K.material('colander_sofa', (.34, .06, .04), .8), K.material('colander_shelf_white', (.74, .75, .74), .5)
    sky, lamp = K.material('colander_window', (.90, .95, 1.), .3, emit=2.4), K.material('cream_tube', (1., .93, .78), .5, emit=15.)
    leg = K.material('colander_leg', (.72, .52, .30), .5)
    parts = []
    # the table: 52 x 104 cm, its corner towards the arm and the far wall at (.297, -.567)
    t = [K.slab('table', (0, 0, top-.036), (.520, 1.035, top), maple, .75, .002, 1)]+[K.box(f'table_leg_{i}',
                (x, y, ground+.0002), (x+.055, y+.055, top-.0362), leg, .003,
                2) for i, (x, y) in enumerate(((.012, .012), (.453, .012), (.012, .968), (.453, .968)))]
    parts += [K.move(K.move(o, rot=(0, 0, 9.5)), (.297, -.567, 0)) for o in t]
    plan = _bar_plan()
    slab_ = K.extrude('bar', plan, bar-.022, bar, dark, .004, 2)
    K.box_uv(slab_, .8)
    parts.append(slab_)
    inner = [(x+(.012 if x < .95 else -.012 if x > 1.15 else 0), y+(.012 if y < 0 else 0)) for x, y in plan]
    parts.append(K.extrude('bar_moulding', inner, bar-.052, bar-.0222, edge, .003, 2))
    parts.append(K.box('bar_base', (.875, -.30, ground+.0002), (1.13, .945, bar-.0522), edge))
    room = [K.slab('floor', (-2.2, -2.9, ground-.08), (3.7, 3.4, ground), oak, 1.15, 0), K.box('ceiling', (-2.2, -2.9, h), (3.7, 3.4, h+.08), cream)]
    room += [K.box('door_wall', (-1.6, -.86, ground+.0002), (.93, -.745, h-.0002), cream),
             K.box('wall_back', (-2.2, 1.02, ground+.0002), (.62, 1.12, h-.0002), cream),
             K.box('wall_left', (-2.3, -2.9, ground), (-2.2, 3.4, h), cream),
             K.box('wall_far', (3.6, -2.9, ground+.0002), (3.7, 3.4, h-.0002), grey),
             K.box('wall_y0', (.94, -2.9, ground+.0002), (3.59, -2.8, h-.0002), grey),
             K.box('wall_y1', (.63, 3.3, ground+.0002), (3.59, 3.4, h-.0002), grey)]
    for i, (a, b) in enumerate(((-1.10, -.66), (-.60, -.10), (.12, .48), (.54, .86))):
        room.append(K.box(f'panel_{i}', (a, -.7448, ground+.10), (b, -.730, 1.45), paint, .006, 2))
    room += [K.box('notes_0', (-.36, -.7298, .52), (-.12, -.7270, .95), white), K.box('notes_1', (-.66, -.7298, .56), (-.42, -.7270, 1.0), white)]
    f = .385
    room += [K.box('cupboards', (-.40, f, ground+.0002), (.60, 1.018, .1398), paint),
             K.box('worktop', (-.41, f-.030, .140), (.615, 1.018, .180), tile, .004, 2),
             K.box('wall_cupboard', (-1.2, .70, .46), (.28, 1.018, 1.45), paint, .004, 2)]
    for i, x in enumerate((-.385, .110)):
        for j, (z0, z1) in enumerate(((-.090, .095), (-.285, -.105), (-.480, -.300), (-.690, -.495))):
            room += [K.box(f'front_{i}{j}', (x, f-.018, z0), (x+.48, f-.0002, z1), paint, .005, 2),
                     K.box(f'knob_{i}{j}', (x+.225, f-.036, (z0+z1)/2-.012), (x+.255, f-.0182, (z0+z1)/2+.012), black, .006, 2)]
    room += [K.box('carton', (.24, .76, .1802), (.35, .83, .33), K.material('colander_salt_carton', (.86, .80, .74), .6), .001, 1),
             K.box('toaster', (-.25, .72, .1802), (.02, .96, .36), K.material('colander_dull_steel', (.42, .43, .44), .35, .7), .015, 3)]
    for i, (a, b, z0, z1) in enumerate(((1.85, 2.70, .28, 1.25), (.40, 1.05, .05, 1.15))):
        room.append(K.box(f'window_{i}', (3.585, a, z0), (3.5998, b, z1), sky))
    room += [K.box('sofa_seat', (1.75, .70, ground+.05), (2.55, 2.25, -.30), red, .05, 3),
             K.box('sofa_back', (2.36, .70, -.2998), (2.58, 2.25, .02), red, .05, 3),
             K.box('sofa_arm', (1.75, .50, ground+.05), (2.55, .6998, -.10), red, .05, 3)]
    room += [K.box('shelf_top', (3.05, -1.40, -.16), (3.50, -.20, -.12), white), K.box('shelf_low',
                   (3.05, -1.40, ground+.04), (3.50, -.20, ground+.09), white)]+[K.box(f'shelf_side_{i}',
                   (3.06, y, ground+.0902), (3.49, y+.03, -.1602), white) for i, y in enumerate((-1.39, -.82, -.24))]
    room += [K.box('television', (3.20, -1.02, -.10), (3.24, -.22, .44), black, .006, 2),
             K.box('television_foot', (3.16, -.80, -.1198), (3.28, -.44, -.1002), black),
             K.box('whiteboard', (3.57, -2.75, -.15), (3.5998, -1.75, 1.05), white, .004, 2)]
    room += [K.box(f'tube_{i}', (x-.45, y-.06, h-.05), (x+.45, y+.06, h-.001), lamp, .008, 2) for i, (x, y) in enumerate(((-.35, .15), (2.4, -.3)))]
    parts += [K.move(o, rot=(0, 0, yaw)) for o in room]
    return parts


@K.model
def black_bag(low=.0070, high=.0420):
    """A limp black bag on a sheet of brown paper: a flat end, where the blade of the screwdriver lies above it, and a thicker heap. z = 0 is the counter; x, y as in the arm's frame."""
    black, paper = K.material('colander_bag_black', (.022, .022, .026), .75), K.material('colander_brown_paper', (.62, .52, .40), .8)
    sheet = K.extrude('paper', [(-.105, .085), (-.125, .015), (-.055, -.070), (.035, -.066), (.085, .060), (.040, .110)], 0, .0012, paper)
    flat = K.extrude('flap', K.rounded_rect((-.080, -.055), (.030, .040), .025, 5), .0013, low, black, .002, 2)
    loops = [[(.012+k*(.100+.010*sin(3*q))*cos(q), .068+k*(.058+.006*cos(2*q))*sin(q),
               z*(1+.10*sin(2*q+1)*(z > .02))) for q in 2*pi*np.arange(40)/40] for k, z in ((.96, .0015), (1., .008), (.97,
               .022), (.86, .034), (.60, high-.003), (.30, high), (.05, high))]
    return [K.join(sheet, K.join(flat, K.loft('heap', loops, black)))]


@K.model
def turquoise_scoop(r=.0300, height=.0330, handle=.0480):
    """Turquoise plastic measuring scoop, its handle along +x."""
    m = K.material('colander_turquoise', (.18, .62, .66), .45)
    ob = K.revolve('scoop', [(0, 0), (r*.72, 0), (r*.80, .0012), (r, height-.0010), (r-.0004, height), (r-.0016, height),
                             (r*.80-.0014, .0030), (r*.70, .0016), (0, .0016)], m, 40)
    return [K.join(ob, K.box('grip', (r-.0012, -.0075, height-.0045), (r+handle, .0075, height-.0005), m, .0015, 2))]


@K.model
def colander_sheet(size=(.2160, .2790, .0006), rgb=(.80, .80, .78)):
    """A sheet of paper."""
    return [K.box('sheet', (-size[0]/2, -size[1]/2, 0), (size[0]/2, size[1]/2, size[2]), K.material(f'colander_sheet_{rgb[0]:.2f}', rgb, .8))]


@K.model
def wristband(r=.0330, height=.0075, wall=.0022):
    """Black rubber band, lying."""
    return [K.revolve('band', [(r, 0), (r, height), (r-wall, height), (r-wall, 0)], K.material('colander_band', (.03, .028, .03), .6), 48)]


@K.model
def white_shaker(foot=.0258, neck=.0186, cap=.0153, height=.0690):
    """Salt shaker of milky plastic: a round body that narrows upwards, a shoulder at 52 mm and a white cap. Points every 4 mm where jaws hold it."""
    milk, white = K.material('colander_milk', (.80, .80, .79), .4), K.material('colander_cap_white', (.90, .90, .90), .45)
    body = [(0, .0008), (foot-.0040, .0008), (foot-.0030, 0), (foot-.0012, .0002), (foot, .0022),
            (foot-.0002, .0050)]+[(foot-.0002+(neck-foot)*((z-.005)/.041)**.9, z) for z in np.arange(.0090, .0470, .0040)]+[(neck, .0480),
            (neck-.0004, .0505), (neck-.0018, .0520)]
    top = [(cap+.0006, .0521), (cap+.0006, .0560), (cap, .0572), (cap, .0610), (cap-.0002, height-.0036),
           (cap-.0014, height-.0012), (cap-.0040, height), (0, height)]
    return [K.paint(K.revolve('shaker', body+top, milk, 56), white, lambda c, n: c.z > .0522)]


@K.model
def colander_red_mug(r=.0406, rim=.0441, height=.0800, wall=.0036):
    """Red mug with straight sides and a flared rim, its handle towards +x."""
    red = K.material('colander_mug_red', (.62, .07, .05), .3)
    out = [(r-.0060, .0008), (r-.0050, 0), (r-.0030, 0), (r-.0004, .0030),
           (r, .0070)]+[(r, z) for z in np.arange(.014, height-.020, .006)]+[(r+.0004, height-.0170),
           (r+.0014, height-.0100), (rim-.0006, height-.0030), (rim, height-.0012), (rim-.0008, height)]
    ins = [(rim-wall+.0004, height-.0004), (rim-wall-.0004, height-.0030), (r+.0014-wall, height-.0100),
           (r-wall, height-.0170)]+[(r-wall, z) for z in np.arange(height-.024, .012, -.006)]+[(r-wall-.0006, .0090),
           (r-wall-.0040, .0052), (r-wall-.0090, .0040), (0, .0040)]
    ob = K.revolve('mug', [(0, .0008)]+out+ins, red, 64)
    way = K.smooth([(r-.0018, 0, height*.76), (r+.0120, 0, height*.80), (r+.0230, 0, height*.66), (r+.0240, 0, height*.44),
                    (r+.0140, 0, height*.24), (r-.0018, 0, height*.20)], 6)
    ob = K.join(ob, K.sweep('handle', way, [(.0062*a, .0040*b) for a, b in K.circle(1., 16)], red, up=(0, 1, 0)))
    ob.name = 'mug'
    return [ob]


@K.model
def small_knob_lid(r=.0512, inner=.0440, dome=.0100, knob=.0085):
    """Lid of a small steel pot: a dome with one step and a round knob; z = 0 is the rim's lower face, 3.5 mm of it go into the pot."""
    steel = K.material('colander_lid_steel', (.66, .66, .65), .16, .95)
    top = [(r-.0010, 0), (r, .0010), (r, .0024), (r-.0025, .0030), (r-.0060, .0036), (.0380, .0072), (.0300, .0098),
           (.0240, dome+.0008), (.0225, dome+.0026), (.0140, dome+.0040), (.0050, dome+.0046), (.0045, dome+.0085),
           (knob-.0008, dome+.0098), (knob, dome+.0120), (knob-.0006, dome+.0150), (knob-.0030, dome+.0168),
           (0, dome+.0172)]
    low = [(0, dome+.0020), (.0200, dome+.0008), (.0290, .0078), (.0370, .0052), (inner-.0020, .0014), (inner-.0020, -.0035), (inner, -.0035), (inner, 0)]
    lid = K.revolve('lid', low+top, steel, 40)
    for a in np.radians(np.arange(6)*60.):                   # it stands on six flat bumps of .8 mm: a whole ring on a ring makes more contacts than the engine takes
        K.join(lid, K.move(K.box('bump', (-.0012, -.0012, -.0008), (.0012, .0012, .0006), steel), ((r+inner)/2*cos(a), (r+inner)/2*sin(a), 0)))
    return [lid]


def _floss(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (420, 520), (18, 60, 170))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((14, 14, 406, 506), 50, fill=(24, 84, 200))
    d.ellipse((60, 90, 360, 210), fill=(235, 240, 250))
    d.ellipse((72, 102, 348, 198), fill=(16, 40, 130))
    d.rectangle((120, 135, 300, 165), fill=(240, 240, 250))
    for y, a, b in ((235, 60, 360), (275, 110, 310), (310, 140, 280), (400, 120, 300)):
        d.rectangle((a, y, b, y+(26 if y == 235 else 12)), fill=(205, 220, 245))
    im.save(path)
    return path


@K.model
def flat_floss_box(size=(.0410, .0520, .0190), r=.0085):
    """Flat blue box of dental floss with round corners; the name along x, the lid's hinge towards +y. Points every 5 mm on its sides, where jaws hold it."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    blue = K.material('colander_floss_blue', (.05, .15, .60), .35)

    def ring(k, z):
        x, y, q = a-k, b-k, r-min(k, r-.002)
        out = []
        for sx, sy, t0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            cx, cy = sx*(x-q), sy*(y-q)
            out += [(cx+q*cos(radians(t0+t)), cy+q*sin(radians(t0+t))) for t in (0, 18, 36, 54, 72, 90)]
            nx, ny = {0: (-(x-q), y), 90: (-x, -(y-q)), 180: (x-q, -y), 270: (x, y-q)}[t0]
            px, py = out[-1]
            n = max(2, round(max(abs(nx-px), abs(ny-py))/.005))
            out += [(px+(nx-px)*i/n, py+(ny-py)*i/n) for i in range(1, n)]
        return [(px, py, z) for px, py in out]
    ob = K.loft('box', [ring(.0030, 0), ring(.0010, .0008), ring(0, .0030), ring(0, h/2-.0006), ring(.0005, h/2),
                        ring(0, h/2+.0006), ring(0, h-.0030), ring(.0010, h-.0008), ring(.0030, h)], blue)
    K.box_uv(ob)
    label = K.material('colander_floss_label', rough=.35, image=_floss(K.TEX/'colander_floss_label.png'))
    K.paint(ob, label, lambda c, n: n.z > .7 and c.z > h-.0006)
    uv, slot, me = ob.data.uv_layers['UVMap'].data, len(ob.data.materials)-1, ob.data
    for p in me.polygons:
        if p.material_index == slot:
            for i in p.loop_indices:
                c = me.vertices[me.loops[i].vertex_index].co
                uv[i].uv = .5+c.x/size[0], .5+c.y/size[1]
    return [ob]


@K.model
def cream_tube(length=.150, wide=.052, cap=.0175, body=(.88, .88, .87), lid=(.93, .62, .02), print_=(.10, .30, .55)):
    """A tube of cream lying on its flat side: its round cap towards +x, its flat end towards -x; z = 0 is what it lies on."""
    white = K.material(f'colander_tube_{body[0]:.2f}{body[2]:.2f}', body, .45)
    c = K.material(f'colander_tube_lid_{lid[0]:.2f}{lid[2]:.2f}', lid, .4)
    ink = K.material(f'colander_tube_ink_{print_[2]:.2f}', print_, .4)
    x1 = length/2
    foot = K.move(K.revolve('cap', [(0, 0), (cap-.0015, 0), (cap, .0015), (cap, .0230), (cap-.001, .0240), (0, .0240)], c, 40),
                  rot=(0, 90, 0))
    K.move(foot, (x1-.024, 0, cap))
    rows = [(x1-.0242, cap-.002, cap-.002, cap), (x1-.030, cap, cap, cap), (x1-.050, cap+.002, cap-.002, cap-.002),
            (x1-.080, wide*.42, .0125, .0130), (-x1+.040, wide*.47, .0080, .0085), (-x1+.012, wide/2, .0030, .0036),
            (-x1, wide/2, .0016, .0024)]
    tube = K.loft('tube', [[(x, a*u, z+b*v) for u, v in K.circle(1., 36)] for x, a, b, z in rows[::-1]], white)
    K.paint(tube, ink, lambda c_, n: n.z > .5 and -x1+.035 < c_.x < -x1+.060)
    return [K.join(tube, foot)]


@K.model
def soap_pump(r=.0320, height=.1680):
    """Green bottle of hand soap with a pale collar and a black pump."""
    green, pale = K.material('colander_soap_green', (.40, .52, .24), .35), K.material('colander_soap_white', (.86, .87, .84), .4)
    black, label = K.material('colander_pump_black', (.03, .03, .03), .4), K.material('colander_soap_label', (.66, .74, .52), .5)
    ob = K.revolve('bottle', [(0, .0020), (r-.006, .0020), (r-.004, 0), (r-.0010, .0010),
                              (r, .0040)]+[(r, z) for z in np.arange(.012, .098, .008)]+[(r, .0980), (r-.0030, .1080),
                              (r-.0120, .1165), (.0130, .1190), (.0130, .1220), (0, .1220)], green, 48)
    K.paint(ob, pale, lambda c, n: c.z > .0965)
    K.paint(ob, label, lambda c, n: .030 < c.z < .078 and np.cos(np.arctan2(c.y, c.x)) > .35)
    K.join(ob, K.revolve('neck', [(0, .1210), (.0125, .1210), (.0125, .1360), (.0060, .1400), (.0045, .1420),
                                  (.0045, height-.010), (.0110, height-.009), (.0110, height-.001),
                                  (0, height)], black, 32))
    return [K.join(ob, K.box('nozzle', (.002, -.0045, height-.0085), (.036, .0045, height-.0020), black, .002, 2))]


def _board(name, lo, hi, white, kraft, out=None):
    """One board of a carton, white on the face that looks towards `out` (axis, sign), kraft elsewhere."""
    ob = K.box(name, lo, hi, kraft, .0008, 1)
    if out:
        K.paint(ob, white, lambda c, n: (n.x, n.y, n.z)[out[0]]*out[1] > .7)
    return ob


@K.model
def colander_carton(length=.385, wide=.307, height=.260, wall=.0040, holes=True):
    """Open carton of white-faced cardboard, brown inside; its length along x; an oval hand hole in both short sides. Without holes and low: its lid, lying on its back."""
    white, kraft = K.material('colander_carton_white', (.84, .83, .82), .6), K.material('colander_kraft', (.66, .47, .29), .75)
    a, b, w = length/2, wide/2, wall
    parts = [_board('floor', (-a+w, -b+w, 0), (a-w, b-w, w), white, kraft)]
    for s, name in ((-1, 'near'), (1, 'far')):
        parts.append(_board(f'long_{name}', (-a, min(s*b, s*(b-w)), 0), (a, max(s*b, s*(b-w)), height), white, kraft, (1, s)))
        end = _board(f'short_{name}', (min(s*a, s*(a-w)), -b+w, 0), (max(s*a, s*(a-w)), b-w, height), white, kraft, (0, s))
        if holes:
            K.cut(end, K.extrude('hole', [(y+dy, height-.052+z) for y, dy, z in [(s2*.030, .0125*np.cos(q),
                    .0125*np.sin(q)) for s2, qs in ((1, np.linspace(-pi/2, pi/2, 9)),
                    (-1, np.linspace(pi/2, 3*pi/2, 9))) for q in qs]], s*a-.02, s*a+.02, kraft, axes='yzx'))
        parts.append(end)
    return parts


@K.model
def flat_carton(length=.226, wide=.157, height=.031):
    """Closed flat brown carton with a sheet of paper on it, a black mark in the sheet's corner; its length along x."""
    kraft, paper = K.material('colander_kraft_pale', (.60, .42, .23), .75), K.material('colander_paper', (.88, .88, .87), .6)
    black = K.material('colander_paper_black', (.03, .03, .035), .5)
    box = K.box('box', (-length/2, -wide/2, 0), (length/2, wide/2, height), kraft, .002, 1)
    sheet = K.box('sheet', (-length*.25, -wide*.48, height), (length*.28, wide*.24, height+.0004), paper)
    mark = K.box('mark', (length*.10, wide*.06, height+.0004), (length*.24, wide*.23, height+.0006), black)
    return [box, sheet, mark]


@K.model
def white_paper_bag(length=.200, wide=.110, height=.255):
    """White paper bag that stands, its top pressed flat, with two string handles."""
    white = K.material('colander_bag_white', (.86, .85, .84), .7)
    ring = lambda a, b, z: [(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), min(a, b)*.2, 3)]
    ob = K.loft('bag',
                [ring(length/2, wide/2, 0), ring(length/2, wide/2, height*.45), ring(length*.49, wide*.42, height*.75), ring(length*.48, wide*.22, height)],
                white)
    for s in (-1, 1):
        way = K.smooth([(-.035, s*wide*.15, height-.02), (-.033, s*wide*.16, height+.03), (0, s*wide*.18, height+.055),
                        (.033, s*wide*.16, height+.03), (.035, s*wide*.15, height-.02)], 5)
        K.join(ob, K.sweep('handle', way, [(.0022*x, .0022*y) for x, y in K.circle(1., 8)], white, up=(0, 1, 0)))
    return [ob]


@K.model
def day_kitchen(light=5., floor=-.914):
    """A flat of 5085c3ce by day: one level counter of granite along the kitchen wall and out into the room, cupboards over it, two chairs, two windows with blinds. z = 0 is the counter's top; x and y are the arm's
    (0, 0 beyond the counter's near edge). The wall of the kitchen stands at y = 1.12."""
    from models.peninsula_kitchen import _chair, _stone, _wood
    wood, stone = _wood(), _stone()
    steel, white = K.material('peninsula_steel', (.60, .60, .59), .28, .9), K.material('colander_radiator', (.80, .82, .83), .5)
    black = K.material('peninsula_black', (.012, .012, .014), .16)
    wall, dark = K.material('colander_day_wall', (.66, .69, .70), .85), K.material('colander_carpet', (.17, .20, .23), .9)
    lamp = K.material('colander_lamp', (1., .90, .74), .5, emit=light)
    beech, day = K.material('peninsula_beech', (.74, .48, .27), .5), K.material('colander_day', (.85, .93, 1.), .5, emit=light*.8)
    blind = K.material('colander_blind', (.62, .68, .68), .8)
    X0, X1, Y0, Y1, H = -2.4, 4.6, -2.2, 1.12, 1.62
    parts = [_slab('top_a', (.2500, -.1600, -.0350), (.9000, .4298, 0), stone, .6, .004),
             _slab('top_a2', (.9002, -.1600, -.0350), (1.5200, .4298, 0), stone, .6, .004),
             _slab('top_b', (-1.60, .4300, -.0350), (.2498, Y1-.0202, 0), stone, .6),
             _slab('top_c', (.2500, .4300, -.0350), (.9000, Y1-.0202, 0), stone, .6),
             _slab('top_d', (.9002, .4300, -.0350), (1.5200, Y1-.0202, 0), stone, .6),
             _slab('base_a', (.2800, -.1300, floor+.0002), (1.2000, .4298, -.0352), wood, .9),
             _slab('base_b', (-1.60, .4600, floor+.0002), (.2798, Y1-.0202, -.0352), wood, .9),
             _slab('splash', (-1.60, Y1-.0200, .0002), (1.05, Y1-.0002, .5198), stone, .6),
             _slab('cupboards', (-1.60, .8200, .5200), (1.05, Y1-.0002, H-.0002), wood, .9),
             K.box('strip', (-1.2, .90, .5100), (.90, .96, .5196), lamp)]
    for i, (a, b) in enumerate(zip((-1.2, -.80, -.40, 0., .36, .71), (-.80, -.40, 0., .36, .71, 1.05))):
        x = a+.042 if i % 2 else b-.042
        parts += [_slab(f'door_{i}', (a+.0015, .8002, .5205), (b-.0015, .8198, H-.02), wood, .9, .0012, .17*i),
                  K.sweep(f'grip_{i}', [(x, .771, .574), (x, .771, .776)], K.circle(.006, 12), steel)]
    parts += [K.box('wall_kitchen', (X0, Y1, floor+.0002), (X1, Y1+.1, H), wall),
              K.box('wall_far', (X1, Y0-.1, floor+.0002), (X1+.1, Y1+.1, H), wall),
              K.box('wall_side', (X0, Y0-.1, floor+.0002), (X1, Y0, H), wall),
              K.box('wall_back', (X0-.1, Y0-.1, floor+.0002), (X0-.0002, Y1+.1, H), wall),
              K.box('ceiling', (X0-.1, Y0-.1, H+.0002), (X1+.1, Y1+.1, H+.08), wall),
              K.box('floor', (X0-.1, Y0-.1, floor-.06), (X1+.1, Y1+.1, floor), dark)]
    for i, (y0, y1) in enumerate(((-.95, -.05), (-2.0, -1.25))):
        parts += [K.box(f'frame_{i}', (X1-.05, y0, -.05), (X1-.0002, y1, 1.25), black, .004, 1),
                  K.box(f'pane_{i}a', (X1-.056, y0+.05, .0), (X1-.0502, y1-.05, .40), day),
                  K.box(f'pane_{i}b', (X1-.056, y0+.05, .44), (X1-.0502, y1-.05, .80), day),
                  K.box(f'blind_{i}', (X1-.09, y0-.02, .82), (X1-.0602, y1+.02, 1.27), blind),
                  K.box(f'radiator_{i}', (X1-.16, y0-.05, floor+.12), (X1-.02, y1+.05, -.35), white, .01, 1)]
    parts += [K.box('sofa', (2.7, -2.0, floor+.0002), (3.5, -1.0, -.50), K.material('colander_sofa', (.55, .55, .52), .7), .05, 3),
              K.box('sofa_back', (3.5002, -2.0, floor+.0002), (3.7, -1.0, -.10), K.material('colander_sofa', (.55, .55, .52), .7), .05, 3),
              K.box('piano', (.30, Y0+.0002, floor+.0002), (1.70, Y0+.62, -.10), black, .01, 2),
              K.box('cartons', (3.6, .20, floor+.0002), (4.1, .70, -.55), white, .004, 1),
              K.box('laptop', (1.10, .15, .0002), (1.42, .37, .0160), white, .004, 2)]
    for i, (y, a) in enumerate(((.62, 90), (.05, 94))):
        parts += _chair(f'chair_{i}', (1.72, y), -a, floor, beech)
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, H-.03), (x+.2, y+.2, H-.0002), lamp, .01, 2) for i, (x, y) in enumerate(((-.4, .2), (1.6, -.6)))]
    return K.cut_up(parts)


@K.model
def teacup(r=.0308, height=.0520, foot=.0190, wall=.0032):
    """Small white cup with a flat strap handle towards +x; it reaches 50 mm from the cup's axis."""
    white = K.material('colander_cup_white', (.90, .90, .89), .22)
    out = [(0, .0006), (foot-.0025, .0006), (foot-.0018, 0), (foot-.0006, 0), (foot, .0012), (.0229, .0080), (.0262, .0160),
           (.0283, .0250), (.0296, .0360), (r-.0004, height-.0080), (r, height-.0012), (r-.0007, height-.0002)]
    ins = [(r-.0016, height), (r-wall+.0005, height-.0008), (r-wall-.0004, height-.0080), (.0296-wall, .0360),
           (.0283-wall, .0250), (.0262-wall, .0165), (.0229-wall-.0010, .0092), (.0140, .0052), (0, .0046)]
    ob = K.revolve('cup', out+ins, white, 56)
    way = K.smooth([(.0282, 0, .0420), (.0400, 0, .0440), (.0478, 0, .0405), (.0486, 0, .0310), (.0420, 0, .0215), (.0252, 0, .0150)], 4)
    ob = K.join(ob, K.sweep('handle', way, K.rounded_rect((-.0050, -.0024), (.0050, .0024), .0014, 2), white, up=(0, 1, 0)))
    ob.name = 'cup'
    return [ob]


@K.model
def white_saucer(r=.0600, height=.0180, well=.0225):
    """White saucer: a foot ring, a flat hollow for the cup's foot 5.6 mm above the table, a low ring round it and a wide rising rim."""
    white = K.material('colander_cup_white', (.90, .90, .89), .22)
    top = [(0, .0056), (well, .0056), (well+.0010, .0066), (well+.0030, .0068), (.0380, .0082), (.0480, .0118),
           (r-.0040, height-.0024), (r-.0012, height), (r-.0002, height-.0006), (r, height-.0016)]
    low = [(r-.0030, height-.0050), (.0500, .0086), (.0400, .0044), (.0355, .0030), (.0350, .0002), (.0344, 0), (.0326, 0),
           (.0320, .0002), (.0310, .0024), (0, .0024)]
    return [K.revolve('saucer', low[::-1]+top[::-1], white, 72)]


@K.model
def colander_tile_counter(light=14., floor=-.905, depth=.61):
    """Office kitchen of TRI 52ca9b6a, the stretch right of the sink: white counter, grey tiles with white grout, sockets, dishwasher, brown cupboards; at the wall two piles of paper cups on a plate, a steel
    holder and a clear one with napkins, a glass board with a black mould. z = 0 is the counter's top, x = 0 its front edge, +x towards the wall, y to the left."""
    from models.candy_jar import _wall_tiles
    quartz, tile = K.material('counter_quartz', (.89, .89, .87), .22), K.material('colander_tile', (.30, .31, .32), .3)
    grout = K.material('counter_grout', (.72, .73, .72), .75)
    steel, chrome = K.material('counter_sink_steel', (.52, .53, .55), .28, .85), K.material('counter_chrome', (.82, .84, .86), .12, .92)
    wood, dark = K.material('counter_cab_lower', (.12, .06, .045), .48), K.material('counter_cab_upper', (.03, .028, .03), .45)
    washer = K.material('colander_washer', (.30, .30, .31), .35, .6)
    ground, wall = K.material('colander_grey_floor', (.10, .10, .11), .6), K.material('colander_dark_wall', (.35, .35, .35), .8)
    lamp = K.material('colander_cold_lamp', (.97, .98, 1.), .5, emit=light)
    paper, plastic = K.material('colander_napkin', (.90, .90, .89), .8), K.material('colander_white_plastic', (.85, .85, .85), .4)
    clear, black = K.material('colander_glass_board', (.74, .79, .80), .08), K.material('colander_mould', (.015, .015, .017), .5)
    red, gold = K.material('colander_sachet_red', (.60, .06, .04), .4), K.material('colander_sachet_gold', (.70, .46, .06), .4)
    cups = K.material('colander_cup_pile', (.80, .79, .75), .6)
    pattern = K.material('colander_cup_shadow', (.24, .22, .18), .7)
    D, y0, y1, s0, s1 = depth, -1.6, 1.7, .765, 1.35
    P = [K.box('top_right', (0, y0, -.038), (D, s0, 0), quartz, .002, 2),
         K.box('top_left', (0, s1, -.038), (D, y1, 0), quartz, .002, 2),
         K.box('top_front', (0, s0, -.038), (.16, s1, 0), quartz, .002, 2),
         K.box('top_back', (.53, s0, -.038), (D, s1, 0), quartz, .002, 2), K.box('curb', (D-.016, y0, 0), (D, y1, .095), quartz, .001, 1),
         K.box('sink_floor', (.15, s0-.01, -.215), (.54, s1+.01, -.200), steel)]
    P += [K.box(f'sink_{i}', a, b, steel) for i, (a, b) in enumerate((((.15, s0-.01, -.2), (.16, s1+.01, -.001)),
            ((.53, s0-.01, -.2), (.54, s1+.01, -.001)), ((.16, s0-.01, -.2), (.53, s0, -.001)),
            ((.16, s1, -.2), (.53, s1+.01, -.001))))]
    for i, (y, h, reach, q) in enumerate(((.86, .17, .10, .008), (1.02, .30, .17, .011))):
        P.append(K.move(K.revolve(f'tap_{i}', [(0, 0), (.024, 0), (.024, .006), (q*1.4, .010), (q*1.4, .055), (0, .055)], chrome, 24), (.565, y, 0)))
        P.append(K.sweep(f'neck_{i}',
                         K.smooth([(.565, y, .05), (.565, y, h*.75), (.565-reach*.3, y, h), (.565-reach*.75, y, h*.98), (.565-reach, y, h*.72)], 6),
                         K.circle(q, 14), chrome, (0, 1, 0)))
    P += _wall_tiles(D, y0, y1, .095, .62, tile, grout, h=.115, w=.46)
    for i, (y, wide) in enumerate(((.075, .070), (-.010, .070), (-.430, .074), (-1.150, .150))):
        P.append(K.box(f'socket_{i}', (D-.007, y-wide/2, .215), (D-.002, y+wide/2, .330), plastic, .002, 1))
        if i:
            P += [K.box(f'slot_{i}_{j}', (D-.0078, y-.012, z), (D-.0068, y+.012, z+.018), black) for j, z in enumerate((.240, .287))]
    P += [K.box('cupboard', (D-.34, y0, .60), (D, y1, 1.3), dark), K.box('lower', (.03, y0, floor), (D, .10, -.038), wood),
          K.box('washer', (.02, .11, floor+.10), (D, .72, -.045), washer, .004, 1),
          K.box('panel', (.016, .16, -.16), (.021, .40, -.09), black),
          K.box('lower_left', (.03, .73, floor), (D, y1, -.24), wood),
          K.box('wall', (D+.026, y0-.5, floor), (D+.06, y1+.5, 1.75), wall),
          K.box('floor', (-2.2, y0-.5, floor-.03), (D+.06, y1+.5, floor), ground),
          K.box('ceiling', (-2.2, y0-.5, 1.75), (D+.06, y1+.5, 1.8), wall),
          K.box('lamp_0', (-1.0, -1.0, 1.72), (-.4, -.2, 1.749), lamp),
          K.box('lamp_1', (-1.0, .5, 1.72), (-.4, 1.3, 1.749), lamp),
          K.box('side', (-2.2, y0-.55, floor), (D+.06, y0-.5, 1.75), wall), K.box('back', (-2.25, y0-.5, floor), (-2.2, y1+.5, 1.75), wall)]
    P.append(K.move(K.revolve('pile_plate', [(0, 0), (.070, 0), (.098, .012), (.100, .016), (.096, .016), (.070, .005), (0, .005)], plastic, 40),
                    (.455, -.695, 0)))
    for i, (x, y, n) in enumerate(((.490, -.645, 30), (.430, -.715, 42))):          # a pile of paper cups: a cone, then one ring per cup
        prof = [(0, .006), (.030, .006), (.0425, .105)]
        for k in range(n):
            z = .105+k*.0082
            prof += [(.0425, z), (.0440, z+.0012), (.0440, z+.0036), (.0425, z+.0048)]
        pile = K.move(K.revolve(f'pile_{i}', prof+[(0, .105+n*.0082)], cups, 28), (x, y, 0))
        P.append(K.paint(pile, pattern, lambda c, n_, x=x, y=y: ((c.x-x)**2+(c.y-y)**2)**.5 < .0432 and c.z > .105) or pile)
    P += [K.move(K.revolve('lids', [(0, 0), (.040, 0), (.044, .004), (.044, .050), (.036, .058), (0, .058)], plastic, 32), (.485, -.752, .006))]
    P += [K.box('holder', (.445, -.135, 0), (.570, -.128, .105), steel),
          K.box('holder_1', (.445, -.012, 0), (.570, -.005, .105), steel),
          K.box('holder_2', (.445, -.128, 0), (.452, -.012, .070), steel),
          K.box('holder_paper', (.454, -.126, 0), (.565, -.014, .118), paper, .004, 1),
          K.box('clear_box', (.463, .067, 0), (.585, .357, .018), clear, .002, 1),
          K.box('clear_paper', (.480, .080, .018), (.570, .345, .125), paper, .012, 2),
          K.box('glass_board', (.405, -.455, 0), (.588, -.150, .006), clear, .001, 1),
          K.box('mould', (.440, -.400, .006), (.490, -.270, .022), black, .003, 1),
          K.move(K.revolve('mould_a', [(0, 0), (.017, 0), (.017, .030), (0, .030)], black, 20), (.465, -.290, .020)),
          K.move(K.revolve('mould_b', [(0, 0), (.017, 0), (.017, .030), (0, .030)], black, 20), (.465, -.380, .020)),
          K.box('sachet_a', (.510, -.420, .006), (.550, -.330, .012), red, .003, 1),
          K.box('sachet_b', (.500, -.350, .006), (.530, -.270, .013), gold, .003, 1)]
    return K.cut_up(P)


@K.model
def dish_with_sachet(r=.0400, height=.0190):
    """Small white dish with a yellow sachet in it."""
    white, gold = K.material('colander_cup_white', (.90, .90, .89), .22), K.material('colander_sachet_yellow', (.80, .58, .05), .35)
    dish = K.revolve('dish', [(0, .0010), (.022, .0010), (.0235, 0), (.0265, 0), (.0280, .0020), (r, height-.0008),
                              (r-.0010, height), (r-.0024, height-.0008), (.0265, .0050), (0, .0042)], white, 48)
    return [dish, K.move(K.box('sachet', (-.030, -.016, -.003), (.030, .016, .003), gold, .002, 1), (0, 0, .0185), (6, 0, 0))]


@K.model
def white_adapter(length=.0660, wide=.0172, height=.0290):
    """White stick-shaped adapter, lying on its narrow long side: length along x, wide along y (what the jaws take), a dark socket in the end towards -x."""
    white, dark = K.material('colander_adapter_white', (.88, .88, .87), .3), K.material('colander_adapter_dark', (.03, .03, .035), .5)
    a, b, q = length/2, wide/2, .0035
    rows = [(x, w, h) for x, w, h in ((-a, b-.0012, .0012), (-a+.0015, b, 0),
             *[(x, b, 0) for x in np.linspace(-a+.006, a-.006, 12)], (a-.0015, b, 0), (a, b-.0012, .0012))]
    ob = K.loft('adapter', [[(x, y, z+height/2) for y, z in K.rounded_rect((-w, -height/2+h), (w, height/2-h), q, 3)] for x, w, h in rows], white)
    return [K.join(ob, K.box('socket', (-a-.0002, -.0040, height/2-.006), (-a+.001, .0040, height/2+.006), dark))]


@K.model
def hopper(width=.197, deep=.260, height=.181, lip=.092, wall=.0045, pile=.092):
    """Grey plastic bin with a low front (towards -x) and slanting side edges, a label on the front; what lies in it belongs to it: a clear bag, a white packet, a blue one, black cables up to `pile`, coils behind."""
    grey, label = K.material('colander_hopper_grey', (.50, .49, .42), .5), K.material('colander_label', (.88, .88, .86), .5)
    ink = K.material('colander_ink', (.10, .10, .10), .6)
    bag, white = K.material('colander_dark_bag', (.10, .10, .11), .18), K.material('colander_packet_white', (.82, .82, .81), .55)
    blue, black = K.material('colander_packet_blue', (.42, .56, .64), .4), K.material('colander_cable_black', (.012, .012, .013), .4)
    a, b, w = deep/2, width/2, wall
    side = [(-a, 0), (a, 0), (a, height), (-a+.008, height), (-a, lip)]
    P = [K.box('floor', (-a+w, -b+w, 0), (a-w, b-w, w), grey), K.box('front', (-a, -b+w, 0), (-a+w, b-w, lip), grey),
         K.box('back', (a-w, -b+w, 0), (a, b-w, height), grey)]
    P += [K.extrude(f'side_{i}', side, y, y+w, grey, 0, 1, axes='xzy') for i, y in enumerate((-b, b-w))]
    P += [K.box('rim', (-a-.004, -b, lip-.010), (-a, b, lip), grey),
          K.box('rib_0', (-a-.003, -b*.62, .004), (-a, -b*.62+.003, lip-.010), grey),
          K.box('rib_1', (-a-.003, b*.62, .004), (-a, b*.62+.003, lip-.010), grey),
          K.box('label', (-a-.0008, -.045, lip*.50), (-a, .045, lip*.50+.020), label),
          K.box('writing', (-a-.0010, -.034, lip*.50+.0085), (-a-.0007, .034, lip*.50+.0115), ink)]
    rng, n = np.random.default_rng(5), 18
    X, Y = np.linspace(-a+w+.0005, a-w-.0005, n+6), np.linspace(-b+w+.0005, b-w-.0005, n)
    bump = sum(rng.uniform(.4,
                           1.)*np.exp(-((X[:, None]-x)**2+(Y[None]-y)**2)/(2*s*s)) for x, y, s in zip(rng.uniform(-a, a, 34),
                           rng.uniform(-b, b, 34), rng.uniform(.010, .022, 34)))
    H = pile-.024+.014*bump/bump.max()+.070*np.clip((X[:, None]+a*.45)/a, 0, 1)
    ring = lambda i: [(X[i], Y[0], w+.0005)]+[(X[i], y, h) for y, h in zip(Y, H[i])]+[(X[i], Y[-1], w+.0005)]
    P.append(K.loft('heap', [ring(i) for i in range(len(X))], bag))
    P.append(K.move(K.box('packet', (-.038, -.030, -.009), (.038, .030, .009), white, .004, 2), (-a+.112, -.004, pile+.018), (6, -24, 24)))
    P.append(K.move(K.box('packet_blue', (-.030, -.022, -.002), (.030, .022, .002), blue, .001, 1), (-a+.120, .055, pile+.022), (24, -34, -10)))
    for i, (x, y, z, r, q) in enumerate(((.072, .020, height+.018, .066, 72), (.082, .010, height+.024, .070, 80),
            (.062, .030, height+.012, .062, 64), (.094, -.050, height+.044, .046, 84))):
        way = [(r*cos(t), r*sin(t), .006*sin(3*t+i)) for t in np.linspace(0, 2*pi, 40)[:-1]]
        P.append(K.move(K.sweep(f'coil_{i}', way+[(r-.0045, .002, .004)], K.circle(.0032, 8), black, up=(0, 0, 1)), (x, y, z), (0, q, 15*i)))
    for i, (y0, y1) in enumerate(((.020, .060), (.034, .078), (.050, .070))):
        P.append(K.sweep(f'cable_{i}',
                         K.smooth([(-a+.070, y1, pile-.004), (-a+.120, y0+.03, pile+.022), (0, y0, height*.86), (.040, y0-.02, height+.006)], 6),
                         K.circle(.0032, 8), black, up=(0, 0, 1)))
    return P


@K.model
def steel_cabinet(floor=-1.0, light=14.):
    """Open steel cabinet in the store room of AUTOLab 5d05c5aa with its things. z = 0 is the top of the board worked on, x = 0 its front edge, y = 0 the middle, +x into the cabinet."""
    white = K.material('colander_shelf_white', (.62, .63, .63), .45)
    chrome = K.material('colander_shelf_chrome', (.62, .63, .64), .18, .95)
    inside = K.material('colander_shelf_inside', (.42, .43, .43), .5)
    card, green = K.material('colander_card', (.80, .80, .80), .6), K.material('colander_card_green', (.02, .12, .08), .5)
    silver, yellow = K.material('colander_silver_bag', (.62, .63, .65), .2, .8), K.material('colander_drill_yellow', (.80, .50, .02), .4)
    black = K.material('colander_tool_black', (.018, .018, .02), .5)
    brown, orange = K.material('colander_brown_card', (.42, .27, .13), .7), K.material('colander_orange_case', (.70, .07, .015), .4)
    blue, grey = K.material('colander_blue_box', (.03, .10, .38), .4), K.material('colander_hopper_grey', (.50, .49, .42), .5)
    carpet, wall = K.material('colander_carpet_dark', (.06, .065, .07), .95), K.material('colander_store_wall', (.45, .45, .46), .8)
    lamp, desk = K.material('colander_cold_lamp', (.97, .98, 1.), .5, emit=light), K.material('colander_cells', (.30, .33, .38), .35)
    W, D, t = .415, .450, .022
    P = [K.box(f'board_{i}', (0, -W, z-t), (D, W, z), white, .002, 1) for i, z in enumerate((0, .420, -.300, -.620))]
    P += [K.box('back', (D, -W-.02, floor), (D+.012, W+.02, 1.0), inside)]+[K.box(f'side_{i}', (.012, y, floor),
                (D, y+.012, 1.0), inside) for i, y in enumerate((-W-.014, W+.002))]
    P += [K.box(f'post_{i}', (-.012, y, floor), (.018, y+.034, 1.0), chrome, .003, 1) for i, y in enumerate((-W-.036, W+.002))]
    P += [K.move(K.box(f'door_{i}', (-.43, 0, floor+.05), (0, .020, .95), chrome, .003, 1), (-.02, y, 0),
                 (0, 0, q)) for i, (y, q) in enumerate(((-W-.036, 12), (W+.030, -12)))]
    P += [K.box('connect_box', (.012, .241, .0002), (.230, .408, .085), card, .002, 1),
          K.box('connect_green', (.040, .290, .085), (.220, .350, .0856), green),
          K.move(K.box('silver_bag', (-.09, -.09, 0), (.09, .09, .085), silver, .030, 3), (.140, .310, .086), (0, 6, 8))]
    P += [K.box('drill_foot', (.010, .165, .0002), (.095, .235, .040), black, .008, 2),
          K.box('drill_foot_top', (.014, .170, .040), (.090, .230, .052), yellow, .006, 2),
          K.move(K.extrude('drill_grip', K.oval(0, 0, .016, .020, .020, 2., 16), 0, .100, black, .002, 1), (.055, .200, .050)),
          K.move(K.extrude('drill_head', K.oval(0, 0, .028, .030, .030, 2.4, 20), -.080, .090, yellow, .006, 2, axes='yzx'), (.065, .200, .170)),
          K.move(K.extrude('drill_nose', K.circle(.020, 20), 0, .045, black, .004, 1, axes='yzx'), (.155, .200, .172))]
    P += [K.move(K.extrude('charger', [(-.060, 0), (.060, 0), (.060, .030), (.020, .075), (-.030, .070), (-.060, .025)],
                           -.045, .045, black, .006, 2, axes='xzy'), (.062, .095, .0002), (0, 0, 28))]
    P += [K.move(K.box('switch', (-.035, -.044, 0), (.035, .044, .034), black, .002, 1), (.150, -.247, .0002), (0, 0, -17)),
          K.box('cells', (.035, -.375, .0002), (.110, -.295, .105), desk, .012, 2),
          K.box('cells_band', (.032, -.368, .040), (.036, -.302, .062), K.material('colander_cells_band', (.70, .20, .03), .4)),
          K.move(K.box('blue_box', (-.07, -.055, 0), (.07, .055, .170), blue, .002, 1), (.330, -.300, .0002), (0, 0, 14)),
          K.move(K.box('white_flap', (-.09, -.065, 0), (.02, .065, .003), card, .001, 1), (.235, -.315, .165), (0, 38, 14)),
          K.box('tall_box', (.020, -.412, .0002), (.170, -.388, .165), card, .002, 1)]
    P += [K.box('case', (-.03, -.30, .4202), (.36, .22, .56), orange, .02, 2),
          K.box('low_box_0', (.03, .18, -.2998), (.35, .40, -.12), brown, .003, 1),
          K.box('low_box_1', (.03, -.38, -.6198), (.33, -.02, -.40), brown, .003, 1),
          K.box('low_bin_0', (.05, -.02, -.2998), (.33, .16, -.16), grey, .004, 1),
          K.box('low_bin_1', (.07, -.38, -.2998), (.36, -.20, -.14), grey, .004, 1),
          K.move(K.revolve('tape', [(.018, 0), (.045, 0), (.045, .030), (.018, .030)], card, 28), (.045, -.080, -.2998))]
    P += [K.box('floor', (-2.2, -1.9, floor-.03), (1.0, 1.9, floor), carpet),
          K.box('wall_far', (.80, -1.9, floor), (.84, 1.9, 1.75), wall),
          K.box('wall_back', (-2.24, -1.9, floor), (-2.2, 1.9, 1.75), wall),
          K.box('wall_0', (-2.2, -1.94, floor), (.84, -1.9, 1.75), wall),
          K.box('wall_1', (-2.2, 1.9, floor), (.84, 1.94, 1.75), wall),
          K.box('ceiling', (-2.24, -1.94, 1.75), (.84, 1.94, 1.8), wall),
          K.box('lamp_0', (-1.3, -.9, 1.72), (-.5, -.3, 1.749), lamp),
          K.box('lamp_1', (-1.3, .3, 1.72), (-.5, .9, 1.749), lamp)]
    return K.cut_up(P)
