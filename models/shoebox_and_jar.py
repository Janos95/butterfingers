"""Laptops, boxes with lids, cupboards and a fridge that are opened."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T


def _merge(name, parts):
    import bmesh
    import bpy
    bm, mats = bmesh.new(), []
    bm.loops.layers.uv.new('UVMap')
    for ob in parts:
        before, slots = len(bm.faces), []
        for m in ob.data.materials:
            if m not in mats:
                mats.append(m)
            slots.append(mats.index(m))
        bm.from_mesh(ob.data)
        bm.faces.ensure_lookup_table()
        for f in bm.faces[before:]:
            f.material_index = slots[f.material_index]
        bpy.data.objects.remove(ob)
    out = K._object(name, bm, mats[0])
    for m in mats[1:]:
        out.data.materials.append(m)
    return out

BARS = (.19, .27), (.345, .42), (.495, .57)              # white bars of the shoe box, as shares of its length from the end with the label


def _bars(path, print_at=False):
    """Black card with three white bars across; u runs along the box from the far end to the label."""
    from PIL import Image, ImageDraw
    w, h = 1024, 512
    t = T._noise(h, w, (9, 14), 5)*.6+T._noise(h, w, (160, 160), 3)*.4
    im = Image.fromarray((np.array([25, 25, 27])*(.75+.6*t[..., None])).clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for a, b in BARS:
        d.rectangle([w*(1-b), 0, w*(1-a), h], fill=(232, 231, 226))
    im.save(path)
    return path


def _kraft():
    return K.material('shoebox_kraft', (.67, .53, .35), .85)


@K.model
def shoe_box(L=.330, W=.2225, h=.1176, flap=.037, bite=(.020, .140)):
    """Black shoe box with three white bars, 330 x 222 x 118 mm; its lid hangs on the long side at -y (part 'lid': 0 shut), has a front flap and two end flaps that reach down over the box, the label end is +x.
    Two dark shoes lie in it as one body with the box. Origin under its middle. bite: where along x the flap's lower edge has a point every 5 mm, for the finger."""
    black, kraft, white = K.material('shoebox_bars', rough=.45, image=_bars(K.TEX/'shoebox_bars.png')), _kraft(), K.material('shoebox_label', (.72, .70, .64), .6)
    dark = K.material('shoebox_black', (.030, .030, .033), .45)
    t, gap = .0030, .0012
    a, b = L/2-t-gap, W/2-t-gap
    base = K.box('box', (-a, -b, .0002), (a, b, h-t-.0010), black, .0010, 1)
    K.fit_uv(base, (-L/2, 0), (L/2, h), (0, 2))
    K.cut(base, K.box('room', (-a+t, -b+t, t), (a-t, b-t, h), kraft))
    K.paint(base, dark, lambda c, n: abs(n.x) > .7 and abs(c.x) > a-.0015)
    K.paint(base, kraft, lambda c, n: n.z > .7)
    label = K.box('label', (a-.0002, -.030, .012), (a+.0006, .055, .060), white, 0)
    shoes = []
    for i, (y, turn, c) in enumerate(((-.050, 4, (.030, .034, .060)), (.048, -5, (.022, .026, .046)))):
        rows = [(-.135, .020, .020), (-.125, .034, .045), (-.080, .038, .062), (-.020, .042, .075), (.040, .043, .068), (.090, .044, .046), (.125, .034, .032), (.138, .015, .018)]
        body = K.loft(f'shoe_{i}', [[(x, w*cos(2*pi*k/20), .012+z*(.5+.5*sin(2*pi*k/20))) for k in range(20)] for x, w, z in rows], K.material(f'shoebox_shoe_{i}', c, .8))
        sole = K.extrude(f'sole_{i}', [(x, s*w*1.02) for s, r in ((-1, rows), (1, rows[::-1])) for x, w, _ in r], .0045, .0170, K.material('shoebox_sole', (.62, .62, .63), .6))
        shoes.append(K.move(K.join(body, sole), (0, y, 0), (0, 0, turn)))
    # the lid lies shut with its hinge edge on the axis y = -W/2, z = h
    lid = K.box('lid', (-L/2, 0, -t), (L/2, W, 0), black, 0)
    for s in (-1, 1):
        lid = K.join(lid, K.box('end', (s*L/2-(t if s > 0 else 0), .004, -flap), (s*L/2+(0 if s > 0 else t), W, -t/2), black, 0))
    xs = [-L/2, *np.arange(bite[0], bite[1]+.001, .005), L/2]
    front = K.extrude('front', [(x, -flap) for x in xs]+[(x, -t/2) for x in xs[::-1]], W-t, W, black, axes='xzy')
    lid = K.join(lid, front)
    K.fit_uv(lid, (-L/2, 0), (L/2, 1.), (0, 1))
    K.paint(lid, dark, lambda c, n: abs(n.x) > .7 and abs(c.x) > L/2-.0005)
    K.paint(lid, kraft, lambda c, n: n.z < -.7 or n.y < -.7 and c.y > .01 or abs(n.x) > .7 and abs(c.x) < L/2-.0005)
    return [base, label, *shoes, lid], {'lid': K.hinged(lid, (0, -W/2, h), (0, radians(165)), 0., (1., 0., 0.))}


def _carton(name, size, mat, wall=.005, flaps=((1, 60), (1, 60), (1, 60), (1, 60)), deep=.10):
    """An open cardboard box, its foot on z = 0: walls and four flaps ((there or not, how far folded out from upright) at +x, -x, +y, -y)."""
    x, y, z = size[0]/2, size[1]/2, size[2]
    b = K.box(name, (-x, -y, 0), (x, y, z), mat, .002, 1)
    K.cut(b, K.box('room', (-x+wall, -y+wall, wall), (x-wall, y-wall, z+.1), mat))
    out = [K.box_uv(b, .5)]
    for i, ((there, lean), (cx, cy, w, turn)) in enumerate(zip(flaps, ((x, 0, 2*y, 90), (-x, 0, 2*y, -90), (0, y, 2*x, 180), (0, -y, 2*x, 0)))):
        if there:
            f = K.box(f'{name}_flap{i}', (-w/2+.003, -.002, .001), (w/2-.003, .002, deep), mat)
            out.append(K.move(K.move(f, rot=(lean, 0, 0)), (cx, cy, z+.0025), (0, 0, turn)))
    return out


def _cup(name, x, y, rgb, r=.041, h=.092, turn=0., inside=None, z=0.):
    m, white = K.material(f'shoebox_cup_{name}', rgb, .25), K.material('shoebox_cup_in', (.82, .82, .80), .25)
    ob = K.revolve(f'cup_{name}', [(0, .0003), (r-.006, .0003), (r, .006), (r, h-.001), (r-.001, h), (r-.003, h-.001), (r-.0036, .008), (0, .006)], m, 40)
    K.paint(ob, white, lambda c, n: np.hypot(c.x, c.y) < r-.0025 and c.z > .004)
    line = K.smooth([(r-.001, 0, h*.80), (r+.018, 0, h*.82), (r+.029, 0, h*.55), (r+.018, 0, h*.26), (r-.001, 0, h*.22)], 4)
    return [K.move(K.join(ob, K.sweep('ear', line, K.circle(.0048, 8), m, up=(0, 1, 0))), (x, y, z), (0, 0, turn))]


@K.model
def shoe_room(ground=-.720, h=1.60):
    """A small dining room: a pale wooden table with a chair pushed to it, on the table cardboard boxes, a grey bin, seven mugs and a green soap bottle; white walls, a red flag, a door, a rack with shoes.
    x, y are the robot's, z = 0 the table's top."""
    maple = K.material('shoebox_maple', rough=.42, image=T.planks(K.TEX/'shoebox_planks.jpg')) if False else K.material('shoebox_table', (.80, .64, .42), .4)
    beech, white, floor = K.material('shoebox_beech', (.72, .52, .32), .45), K.material('shoebox_wall', (.80, .79, .76), .9), K.material('shoebox_floor', rough=.45, image=T.planks(K.TEX/'planks.jpg'))
    kraft, grey, dark = _kraft(), K.material('shoebox_grey', (.20, .22, .24), .5), K.material('shoebox_dark', (.05, .05, .055), .5)
    table = [(.4026, -.426), (1.266, -.490), (1.3013, .3758), (.4378, .4399)]
    parts = [K.extrude('table', table, -.030, 0, maple, .004, 2)]
    for i, (x, y) in enumerate(((.47, -.36), (1.20, -.42), (1.23, .31), (.50, .37))):
        parts.append(K.box(f'leg_{i}', (x-.025, y-.025, ground+.0002), (x+.025, y+.025, -.0302), beech, .003, 1))
    # chair at the robot's side: posts, top rail, slats, seat under the table
    c = [K.box('seat', (.02, -.21, -.300), (.40, .21, -.265), beech, .008, 2)]
    c += [K.box(f'slat_{i}', (-.012, y-.011, -.262), (.002, y+.011, -.0505), beech, .002, 1) for i, y in enumerate(np.linspace(-.17, .17, 6))]
    c += [K.box(f'post_{i}', (-.022, y-.016, ground+.0002), (.014, y+.016, -.0605), beech, .004, 1) for i, y in enumerate((-.225, .225))]
    c += [K.box(f'front_{i}', (.36, y-.018, ground+.0002), (.395, y+.018, -.3002), beech, .004, 1) for i, y in enumerate((-.19, .19))]
    c.append(K.sweep('rail', K.smooth([(.004, -.265, -.045), (-.020, -.14, -.020), (-.028, 0, -.012), (-.020, .14, -.020), (.004, .265, -.045)], 6), [(-.022, -.013), (.022, -.013), (.022, .013), (-.022, .013)], beech, (0, 0, 1)))
    parts += [K.move(o, (.352, .020, 0), (0, 0, -6)) for o in c]
    near = _carton('near_box', (.290, .318, .230), kraft, flaps=((1, 25), (1, -28), (0, 0), (1, 35)), deep=.075)
    near.append(K.box('sticker', (-.1458, -.03, .10), (-.1452, .11, .20), K.material('shoebox_paper', (.84, .83, .80), .7)))
    near += [K.box(f'sticker_{i}', (-.1458, *lo), (-.1452, *hi), K.material(n, rgb, .7)) for i, (lo, hi, n, rgb) in enumerate((((.12, .045), (.145, .085), 'shoebox_yellow', (.80, .70, .08)), ((-.145, .02), (-.095, .07), 'shoebox_paper', (.84, .83, .80))))]
    near.append(K.box('blue_tape', (-.1462, -.157, .206), (-.1452, .157, .229), K.material('shoebox_tape', (.30, .36, .78), .5)))
    parts += [K.move(o, (.857, -.385, .0002), (0, 0, 8.2)) for o in near]
    far = _carton('far_box', (.20, .245, .245), kraft, flaps=((1, 15), (1, 70), (1, 65), (1, 65)), deep=.09)
    far.append(K.box('far_sticker', (-.1008, -.05, .11), (-.1002, .055, .20), K.material('shoebox_paper', (.84, .83, .80), .7)))
    parts += [K.move(o, (1.185, .130, .0002), (0, 0, -24)) for o in far]
    bin_ = K.box('bin', (-.085, -.130, 0), (.085, .130, .340), grey, .012, 2)
    K.cut(bin_, K.box('room', (-.078, -.123, .008), (.078, .123, .5), grey))
    parts += [K.move(bin_, (1.130, -.300, .0002), (0, 0, 8)), K.move(K.revolve('tube', [(0, 0), (.026, 0), (.026, .40), (0, .40)], K.material('shoebox_tube', (.55, .42, .28), .8), 24), (1.105, -.330, .110), (0, -8, 0))]
    for i, (n, x, y, rgb, turn) in enumerate((('white', .889, .212, (.82, .82, .80), 100), ('navy', .887, .083, (.02, .09, .12), -140), ('blue', .955, .000, (.80, .80, .78), -60), ('grey', 1.010, .079, (.66, .68, .72), -30),
                                              ('orange', 1.006, .200, (.76, .30, .05), 60), ('spotted', .958, .144, (.55, .57, .62), 170))):
        parts += _cup(n, x, y, rgb, turn=turn, r=.040 if n != 'grey' else .045, h=.088 if n != 'grey' else .115, z=.0002)
    soap = K.loft('soap', [[(a*cos(2*pi*k/28), b*sin(2*pi*k/28), z) for k in range(28)] for a, b, z in ((.034, .020, 0), (.040, .025, .010), (.041, .026, .10), (.034, .023, .16), (.016, .014, .205), (.012, .012, .215), (.012, .012, .222))], K.material('shoebox_soap', (.01, .38, .14), .15))
    parts += [K.move(soap, (1.046, .306, .0002), (0, 0, 80)), K.move(K.revolve('soap_cap', [(0, .2225), (.015, .2225), (.014, .262), (0, .262)], K.material('shoebox_cap', (.80, .82, .80), .4), 24), (1.046, .306, .0002))]
    # room, turned as the table is
    X0, X1, Y0, Y1 = -2.1, 1.42, -2.2, 1.78
    lamp = K.material('shoebox_lamp', (1., .93, .82), .6, emit=11.)
    room = [K.box('lamp', (.15, -.75, h-.06), (.75, -.15, h-.02), lamp, .01, 1), K.box('lamp_far', (-1.4, -1.6, h-.06), (-.9, -1.1, h-.02), lamp, .01, 1), K.box_uv(K.box('floor', (X0-.1, Y0-.1, ground-.08), (X1+.1, Y1+.1, ground), floor), 1.2), K.box('ceiling', (X0-.1, Y0-.1, h), (X1+.1, Y1+.1, h+.08), white), K.box('wall_far', (X1, Y0-.1, ground+.0002), (X1+.1, Y1+.1, h-.0002), white),
            K.box('wall_door', (X0, Y1, ground+.0002), (X1-.0002, Y1+.1, h-.0002), white), K.box('wall_near', (X0-.1, Y0-.1, ground+.0002), (X0-.0002, Y1+.1, h-.0002), white), K.box('wall_right', (X0, Y0-.1, ground+.0002), (X1-.0002, Y0, h-.0002), white),
            K.box('door', (.10, Y1-.030, ground+.003), (.98, Y1-.0003, 1.30), K.material('shoebox_door', (.86, .86, .84), .5), .003, 1), K.box('lock', (.19, Y1-.055, .16), (.25, Y1-.0303, .34), dark, .008, 2),
            K.box('handle', (.19, Y1-.085, .055), (.33, Y1-.0650, .080), K.material('shoebox_steel', (.62, .62, .60), .3, .8), .006, 2), K.box('handle_neck', (.20, Y1-.0648, .058), (.225, Y1-.0303, .077), K.material('shoebox_steel', (.62, .62, .60), .3, .8)),
            K.box('flag', (X1-.012, -1.55, .72), (X1-.0004, .43, 1.35), K.material('shoebox_flag', (.72, .06, .03), .8))]
    wood = K.material('shoebox_rack', (.42, .34, .27), .6)
    room += [K.box(f'rack_{i}', (-.42, Y1-.60, z), (-.06, Y1-.02, z+.02), wood, .002, 1) for i, z in enumerate((-.56, -.34, -.02))]
    room += [K.box(f'rack_post_{i}', (x, y, ground+.0002), (x+.018, y+.018, .0), K.material('shoebox_dark', (.05, .05, .055), .5)) for i, (x, y) in enumerate(((-.4385, Y1-.60), (-.0595, Y1-.60), (-.4385, Y1-.04), (-.0595, Y1-.04)))]
    parts += [K.move(o, (0, 0, 0), (0, 0, -4)) for o in room]
    return parts


@K.model
def green_jar(r=.037, height=.183):
    """Square-shouldered plastic jar full of green tabs, with a green screw lid; one closed piece."""
    green, lid = K.material('shoebox_jar', (.05, .34, .20), .2), K.material('shoebox_jar_lid', (.16, .62, .14), .45)
    label = K.material('shoebox_jar_label', (.60, .66, .62), .5)
    ring = lambda q, z: [(q*np.sign(cos(a))*abs(cos(a))**.55, q*np.sign(sin(a))*abs(sin(a))**.55, z) for a in (2*pi*k/40 for k in range(40))]
    j = K.loft('jar', [ring(r-.004, .0002), ring(r, .004), ring(r, .035), ring(r, .115), ring(r, .140), ring(r-.008, .154),
                       ring(r-.008, .1565), ring(r-.004, .157), ring(r-.004, height-.002), ring(r-.006, height)], green)
    K.paint(j, lid, lambda c, n: c.z > .1555)
    return [K.paint(j, label, lambda c, n: .035 < c.z < .115 and abs(n.z) < .3)]


@K.model
def white_tile_kitchen(door=(-.2513, .1285), axis=(.2288, -.2220), front=.268, low=.490, high=1.280, knob=(.1090, .5335), ground=-.86, wall=.575, h=1.62):
    """The kitchen with white tiled counters (rolltop_kitchen) at its other end, beside the range. z = 0 the counter's top, the origin a crossing of its tiles 4.7 cm behind the edge, x to the wall, y to the left as one
    stands before it. Of the pair of wall cupboards with a round chrome knob each the right one is hinged at the right (part 'door', 0 shut) and has some things in it; the left one is fixed."""
    from models.rolltop_desk import _counter_tile, _door, _knob, _paint, _wall_tile, TILE
    from models.oak_cupboards import _heap
    tile, wtile, paint, chrome = _counter_tile(), _wall_tile(), _paint(), K.material('rolltop_chrome', (.72, .72, .73), .18, .9)
    plaster, trim = K.material('rolltop_plaster', (.80, .76, .68), .85), K.material('shoebox_trim', (.90, .89, .87), .4)
    floor = K.material('shoebox_floor_pale', (.62, .56, .48), .5)
    white, iron = K.material('shoebox_range', (.88, .88, .87), .25), K.material('shoebox_iron', (.05, .05, .055), .55)
    grey, dark = K.material('shoebox_mid', (.45, .46, .47), .4), K.material('shoebox_dark', (.05, .05, .055), .5)
    Y0, Y1 = -.262, .590                                 # the counter
    parts = [K.box_uv(K.box('counter', (0, Y0, -.040), (wall-.0002, Y1, 0), tile), TILE),
             K.extrude('counter_edge',
                       [(-.047, -.040), (-.0002, -.040), (-.0002, 0), (-.020, 0), (-.036, -.005), (-.045, -.016)], Y0, Y1,
                       K.material('rolltop_tile_edge', (.92, .91, .87), .14), axes='xzy'),
             K.box('base', (-.012, Y0+.004, ground+.10), (wall-.0002, Y1-.01, -.0402), paint, .002, 1)]
    for i, y in enumerate((-.250, .165)):
        parts += _door(f'drawer_{i}', (-.030, y, -.205), (-.0122, y+.400, -.058), paint)+_door(f'low_door_{i}',
                       (-.030, y, ground+.12), (-.0122, y+.400, -.220), paint)
        parts += [_knob(f'drawer_knob_{i}', (-.0300, y+.20, -.13), 0, chrome),
                  _knob(f'low_knob_{i}', (-.0300, y+(.355 if i == 0 else .045), -.275), 0, chrome)]
    parts += [K.box('wall', (wall, -2.2, ground), (wall+.10, .92, h), plaster),
              K.box_uv(K.box('wall_tiles', (wall-.0113, Y0, .0002), (wall-.0002, Y1, low-.003), wtile), TILE)]
    parts += [K.box('outlet', (wall-.0170, -.082, .150), (wall-.0115, -.010, .268), trim, .002, 1),
              K.box('charger', (wall-.062, -.050, .165), (wall-.0172, -.004, .222), trim, .004, 2)]
    # the cupboard: a hollow case behind the right door, a full one behind the left
    t, x0 = .017, front+.0275                          # 7 mm behind the doors: their inner edge swings back that far
    case = K.box('case', (x0, door[0]+.002, low), (wall-.0002, door[1]+.420, high), paint)
    K.cut(case, K.box('room', (x0-.1, door[0]+.002+t, low+t), (wall-.012, door[1]-.004, high-t), paint))
    parts += [case, K.box('board', (x0+.02, door[0]+.0195, low+.30), (wall-.0125, door[1]-.0045, low+.317), paint)]
    parts += _door('left_door', (front, door[1]+.004, low), (front+.0205, door[1]+.419, high),
                   paint)+[_knob('left_knob', (front-.0002, door[1]+.0506, knob[1]), 0, chrome)]
    parts += [K.box('tea', (.40, .02, low+t+.0002), (.46, .09, low+t+.150), K.material('shoebox_tea', (.10, .16, .19), .5), .002, 1),
              K.box('coffee', (.42, -.09, low+t+.0002), (.50, -.02, low+t+.120), K.material('shoebox_coffee', (.28, .06, .035), .5), .002, 1),
              K.move(K.revolve('mug',
                               [(0, .0002), (.032, .0002), (.036, .010), (.036, .085), (.033, .085), (.033, .008), (0, .008)],
                               K.material('shoebox_mug', (.62, .38, .32), .35), 32), (.36, .080, low+t))]
    # the range right of the counter, its hood, a paper bag on it
    a, b = Y0-.008, Y0-.768
    parts += [K.box('range', (-.055, b, ground+.08), (.50, a, .008), white, .008, 2),
              K.box('range_back', (.44, b, .0083), (wall-.03, a, .262), white, .012, 2),
              K.box('range_clock', (.4390, b+.33, .150), (.4398, b+.47, .215), dark)]
    for i, (u, v) in enumerate(((.08, a-.19), (.32, a-.19), (.08, b+.19), (.32, b+.19))):
        g = K.box(f'grate_{i}', (u-.110, v-.110, .0083), (u+.110, v+.110, .040), iron, .003, 1)
        for sx in (-1, 1):
            for sy in (-1, 1):
                K.cut(g, K.box('gap', (u+sx*.056-.046, v+sy*.056-.046, 0), (u+sx*.056+.046, v+sy*.056+.046, .1), iron))
        parts += [g]
    parts += [K.box('hood', (.13, b, .640), (wall-.0002, a-.002, .790), white, .006, 2),
              K.box('over_hood', (x0-.012, b, .7902), (wall-.0002, a-.012, high), paint, .002, 1)]
    bag = K.loft('bag',
                 [[(x*q, y*q, z) for x, y in ((-.17, -.11), (.17, -.11), (.17, .11), (-.17, .11))] for q, z in ((1, 0), (1, .24), (1.05, .33))],
                 K.material('shoebox_bag', (.40, .23, .13), .85))
    parts.append(K.move(bag, (.16, b+.22, .0405), (0, 0, 75)))
    cloth = K.box_uv(_heap('cloth', (-.135, -.150, .0002), (.135, .150, 0), .070, 5, K.material('shoebox_cloth', (.20, .38, .48), .95), .05), .3)
    parts.append(K.move(cloth, (.285, .235, 0), (0, 0, 25)))
    # the end of the counter: a door frame, a dark room behind; far walls
    parts += [K.box('end_wall', (.30, .80, ground), (wall-.0002, .92, h), plaster),
              K.box('jamb', (.27, .785, ground), (.2998, .94, h), trim, .003, 1),
              K.box('jamb_left', (-.72, .80, ground), (-.62, .93, h), trim, .003, 1),
              K.box('side_wall', (-2.0, .81, ground), (-.7202, .92, h), plaster),
              K.box('lintel', (-.6198, .81, 1.25), (.2698, .92, h), plaster),
              K.box('far_wall', (-2.0, 3.0, ground), (1.0, 3.1, h), K.material('shoebox_blue_grey', (.30, .36, .44), .9)),
              K.box('far_window', (-.55, 2.985, .10), (.35, 2.9998, .85), K.material('shoebox_window', (.55, .72, .90), .4, emit=2.)),
              K.box('far_side', (.9, .9202, ground), (1.0, 2.9998, h), K.material('shoebox_blue_grey', (.30, .36, .44), .9)),
              K.box('far_table', (-.5, 2.0, -.16), (.6, 2.5, -.12), dark)]
    parts += [K.box_uv(K.box('floor', (-2.0, -2.2, ground-.05), (1.0, 3.1, ground-.0002), floor), .6),
              K.box('back_wall', (-2.1, -2.2, ground), (-2.0002, 3.1, h), plaster),
              K.box('right_wall', (-2.0, -2.3, ground), (wall, -2.2002, h), plaster),
              K.box('ceiling', (-2.1, -2.3, h+.0002), (1.0, 3.1, h+.05), plaster)]
    lamp = K.material('shoebox_panel', (1., .97, .92), .5, emit=10.)
    parts += [K.box(f'lamp_{i}', (x, y, h-.03), (x+.55, y+.55, h-.0002), lamp) for i, (x, y) in enumerate(((-.75, -.30), (-1.6, -1.4)))]
    # the door that opens
    dx, dy = axis
    leaf = K.box('door', (front, door[0], low), (front+.0205, door[1], high), paint, .004, 2)
    K.join(leaf, K.box('field', (front-.0035, door[0]+.055, low+.075), (front+.002, door[1]-.055, high-.075), paint, .003, 2))
    k = K.revolve('knob', [(0, -.003), (.0055, -.003), (.0055, .0100), (.0050, .0185), (.0100, .0192), (.0150, .0205),
                           (.0160, .0222), (.0160, .0240), (.0125, .0276), (.0060, .0290), (0, .0290)], chrome, 32)
    K.join(leaf, K.move(K.move(k, rot=(0, -90, 0)), (front, knob[0], knob[1])))
    return K.cut_up(parts)+[K.move(leaf, (-dx, -dy, 0))], {'door': K.hinged(leaf, (dx, dy, 0), (0, radians(110)))}


def _oak(path):
    """Orange-brown cupboard laminate; the grain runs along v (upright)."""
    n = 1024
    t = .55*T._noise(n, n, (3, 60), 4)+.25*T._noise(n, n, (10, 300), 2)+.20*T._noise(n, n, (2, 7), 3)
    return T._save(path, T._mix([.70, .455, .205], [.52, .305, .115], np.clip(1.5*t-.25, 0, 1)))


def _slate(path):
    """Black tiles as a wall lining: long thin tiles, 15 x 60 cm, with fine paler joints; one image is 60 cm square."""
    n = 1024
    a = np.full((n, n), .040)+.012*T._noise(n, n, (12, 12), 5)
    for i in range(4):
        a[int(i*n/4):int(i*n/4)+4] = .075
        a[int(i*n/4):int((i+1)*n/4), int((i % 2)*n/2):int((i % 2)*n/2)+4] = .075
    return T._save(path, np.repeat(a[..., None], 3, 2)*np.array([1., 1., 1.03]))


def _hob():
    """The range: a black top 8 cm above the counter, a sloping steel front with knobs and a black display, grates, a slotted rail behind."""
    steel, iron = K.material('shoebox_range_steel', (.55, .54, .52), .3, .85), K.material('shoebox_iron', (.05, .05, .055), .55)
    black, chrome = K.material('shoebox_enamel', (.015, .015, .017), .2), K.material('shoebox_chrome', (.75, .75, .75), .15, .9)
    a, b, top = -.785, -.030, .084
    parts = [K.box('hob', (-.270, a, -.60), (.250, b, top), black, .003, 1),
             K.extrude('hob_front',
                       [(-.390, -.060), (-.2705, -.060), (-.2705, top+.002), (-.290, top+.002), (-.388, -.030)], a, b,
                       steel, .002, 1, axes='xzy'),
             K.box('oven', (-.365, a+.002, -.62), (-.2705, b-.002, -.0605), steel, .003, 1),
             K.box('oven_glass', (-.3665, a+.10, -.50), (-.3652, b-.10, -.20), black),
             K.box('oven_low', (-.33, a, -.910), (.250, b, -.6205), black)]
    parts.append(K.sweep('oven_bar', [(-.405, a+.05, -.125), (-.405, b-.05, -.125)], K.circle(.009, 14), steel, up=(0, 0, 1)))
    parts += [K.box(f'bar_foot_{i}', (-.404, y-.008, -.133), (-.3652, y+.008, -.117), steel) for i, y in enumerate((a+.08, b-.08))]
    lean = np.degrees(np.arctan2(.098, .116))
    slope = lambda s: (-.290-.098*s, top+.002-.116*s)              # down the sloping front
    for i, (y, s) in enumerate(((-.090, .30), (-.105, .72), (-.700, .30), (-.715, .72))):
        x, z = slope(s)
        k = K.revolve(f'dial_{i}', [(0, .0004), (.021, .0004), (.021, .006), (.016, .008), (.015, .026), (0, .027)], chrome, 28)
        parts.append(K.move(K.join(k, K.box('grip', (-.019, -.005, .020), (.019, .005, .036), chrome, .002, 1)), (x, y, z), (0, -(90-lean), 0)))
    x, z = slope(.5)
    parts.append(K.move(K.box('display', (-.045, -.13, .0003), (.045, .13, .0015), black), (x, -.40, z), (0, -(90-lean), 0)))
    for i, (u, v) in enumerate(((-.155, a+.135), (-.155, (a+b)/2), (-.155, b-.135), (.085, a+.135), (.085, (a+b)/2), (.085, b-.135))):
        g = K.box(f'grate_{i}', (u-.112, v-.118, top+.0003), (u+.112, v+.118, top+.028), iron, .002, 1)
        for sx in (-1, 0, 1):
            for sy in (-1, 1):
                K.cut(g, K.box('gap', (u+sx*.074-.030, v+sy*.058-.050, 0), (u+sx*.074+.030, v+sy*.058+.050, .3), iron))
        K.cut(g, K.box('under', (u-.104, v-.110, 0), (u+.104, v+.110, top+.012), iron))
        parts += [g, K.revolve(f'burner_{i}', [(0, top+.0003), (.032, top+.0003), (.030, top+.010), (0, top+.011)], iron, 28)]
        parts[-1] = K.move(parts[-1], (u, v, 0))
    parts.append(K.box('vent', (.2503, a, -.02), (.2990, b, top+.045), black, .004, 1))
    return parts


@K.model
def shoebox_black_kitchen(axis=(.0056, -.0078), door=(-.3865, -.0015), low=.519, high=1.330,
                          bar=(-.0290, -.3350, .5685, .6665), ground=-.915, wall=.300, h=1.75):
    """A corner kitchen in a laboratory: black counter with a steel sink, a range, black tiles, orange-brown wall cupboards with steel bow handles. z = 0 the counter's top, x to the wall, y to the left as one
    stands before it; the origin is under the front lower corner of the gap where the door that opens has its hinges. That door (part 'door', 0 shut, 110 at most) is the left one of the pair above the range;
    the right one of the pair stands open at a right angle, snacks lie on the shelf behind them. All else is fixed."""
    from models.oak_cupboards import _heap
    oak = K.material('shoebox_oak', rough=.42, image=_oak(K.TEX/'shoebox_oak.jpg'))
    edge, dark = K.material('shoebox_oak_edge', (.62, .42, .22), .5), K.material('shoebox_inside', (.022, .021, .021), .5)
    black = K.material('shoebox_blackboard', (.030, .030, .033), .45)
    tile = K.material('shoebox_slate', rough=.5, image=_slate(K.TEX/'shoebox_slate.jpg'))
    top, steel = K.material('shoebox_top', (.050, .051, .056), .5), K.material('shoebox_steel', (.62, .62, .60), .3, .8)
    chrome = K.material('shoebox_chrome', (.75, .75, .75), .15, .9)
    white, paper = K.material('shoebox_wall', (.80, .79, .76), .9), K.material('shoebox_paper', (.84, .83, .80), .7)
    t = .019

    def front(name, y0, y1, handle=None, hang=0):
        """A cupboard door in its place, wood outside, black inside; handle: y of the bar."""
        d = K.box(name, (0, y0, low), (t, y1, high), oak, .001, 1)
        K.box_uv(d, .8)
        K.paint(d, edge, lambda c, n: abs(n.y) > .7 or abs(n.z) > .7)
        K.paint(d, dark, lambda c, n: n.x > .7)
        return [d]+([_bow(f'{name}_bow', handle)] if handle is not None else [])

    def _bow(name, y):
        z0, z1, out = bar[2], bar[3], bar[0]
        return K.sweep(name, K.smooth([(.0003, y, z0), (out+.012, y, z0), (out+.003, y, z0+.003), (out, y, z0+.012),
                                       (out, y, z1-.012), (out+.003, y, z1-.003), (out+.012, y, z1),
                                       (.0003, y, z1)], 4), K.circle(.0050, 16), steel, up=(0, 1, 0))
    # counter with the sink let in, cupboards below
    y1 = 1.50
    sink = (-.245, .178, .105, .700)
    c = K.box('counter', (-.325, -.0290, -.038), (wall-.0002, y1, 0), top, .002, 1)
    K.cut(c, K.box('hole', (sink[0]+.012, sink[1]+.012, -.1), (sink[2]-.012, sink[3]-.012, .1), top))
    right = K.box('counter_right', (-.325, -1.42, -.038), (wall-.0002, -.7862, 0), top, .002, 1)
    basin = K.box('basin', (sink[0], sink[1], -.190), (sink[2], sink[3], .004), steel, .004, 2)
    K.cut(basin, K.box('hollow', (sink[0]+.028, sink[1]+.028, -.184), (sink[2]-.090, sink[3]-.028, .1), steel, .02, 3))
    K.cut(basin, K.box('outer_x', (sink[0]-.1, sink[1]-.1, -.30), (sink[0]+.0135, sink[3]+.1, .0003), steel))
    K.cut(basin,
          K.box('outer_X', (sink[2]-.0135, sink[1]-.1, -.30), (sink[2]+.1, sink[3]+.1, .0003), steel))
    K.cut(basin, K.box('outer_y', (sink[0]-.1, sink[1]-.1, -.30), (sink[2]+.1, sink[1]+.0135, .0003), steel))
    K.cut(basin,
          K.box('outer_Y', (sink[0]-.1, sink[3]-.0135, -.30), (sink[2]+.1, sink[3]+.1, .0003), steel))
    parts = [c, right, basin, K.move(K.revolve('drain',
            [(0, -.1838), (.042, -.1838), (.042, -.1815), (.030, -.1815), (.026, -.1832), (0, -.1832)], chrome, 36), (-.10,
            .43, 0))]
    for n, a, b in (('left', -.0290, y1), ('right', -1.42, -.7862)):
        lowc = K.box(f'base_{n}', (-.290, a, ground+.09), (wall-.0002, b, -.0382), oak)
        if n == 'left':
            K.cut(lowc, K.box('room', (sink[0]-.02, sink[1]-.02, -.25), (sink[2]+.02, sink[3]+.02, .1), oak))
        parts += [K.box_uv(lowc, .8), K.box(f'plinth_{n}', (-.240, a, ground+.0002), (wall-.0002, b, ground+.0898), dark)]
    for i, y in enumerate((.02, .425, .83)):
        parts += [K.box_uv(K.box(f'low_door_{i}', (-.309, y, ground+.10), (-.2902, y+.395, -.050), oak, .001, 1), .8), K.sweep(f'low_bow_{i}', K.smooth([(-.3088, y+(.045 if i % 2 else .35), z) if k in (0, 3) else (-.338, y+(.045 if i % 2 else .35), z) for k, z in enumerate((-.10,
                -.10, -.198, -.198))], 5), K.circle(.005, 12), steel, up=(0, 1, 0))]
    # tap, small tap, soap bottles, sponge
    parts += [K.sweep('tap', K.smooth([(.060, .470, .0045), (.060, .470, .16), (.045, .462, .215), (-.010, .447, .235),
            (-.075, .430, .215),
            (-.110, .420, .165)], 6), K.circle(.0165, 18), chrome, up=(0, 1, 0)), K.revolve('tap_foot', [(0, .0042), (.030,
            .0042), (.026, .040), (0, .040)], chrome, 32)]
    parts[-1] = K.move(parts[-1], (.060, .470, 0))
    parts += [K.sweep('lever', [(.060, .470, .150), (.110, .480, .235)], K.circle(.009, 12), chrome,
                      up=(0, 1, 0)), K.sweep('small_tap',
                      K.smooth([(.070, .225, .0045), (.070, .225, .13), (.045, .235, .165), (.005, .245, .150), (-.005, .247, .125)], 5),
                      K.circle(.0055, 12), chrome, up=(0, 1, 0))]
    parts.append(K.move(K.revolve('side_knob', [(0, .0042), (.026, .0042), (.024, .055), (0, .057)], chrome, 28), (.060, .640, 0)))
    clear, green = K.material('shoebox_clear', (.55, .58, .56), .15), K.material('shoebox_cap_green', (.02, .36, .20), .4)
    violet = K.material('shoebox_violet', (.09, .02, .34), .3)
    s1 = K.loft('soap_a', [[(a*cos(2*pi*k/28), b*sin(2*pi*k/28), z) for k in range(28)] for a, b, z in ((.020, .032, .0003),
            (.023, .036, .008), (.022, .034, .10), (.021, .031, .14), (.012, .014, .185), (.012, .013, .195))], clear)
    parts += [K.move(s1, (.135, .050, 0)), K.move(K.revolve('soap_a_cap', [(0, .1953), (.015, .1953), (.013, .235), (0, .236)], green, 24), (.135, .050, 0))]
    s2 = K.loft('soap_b', [[(a*cos(2*pi*k/28), b*sin(2*pi*k/28), z) for k in range(28)] for a, b, z in ((.020, .034, .0003),
            (.023, .038, .008), (.022, .036, .09), (.012, .014, .120), (.012, .012, .128))], paper)
    parts += [K.move(s2, (.205, .120,
                          0)), K.move(K.join(K.revolve('pump', [(0, .1283), (.012, .1283), (.010, .145), (.004, .146), (.004, .172), (0, .172)], paper, 20),
                          K.box('spout', (-.036, -.006, .164), (.010, .006, .176), paper, .002, 1)), (.205, .120, 0))]
    v = K.revolve('soap_c', [(0, 0), (.022, .001), (.024, .006), (.024, .13), (.012, .150), (.012, .165), (0, .165)], violet, 28)
    parts += [K.move(v, (.140, .115, .0243), (-90, 0, 12)),
              K.box('sponge', (.045, .285, .0044), (.090, .385, .030), K.material('shoebox_sponge', (.55, .52, .05), .9), .003, 1)]
    # behind the sink: kettle, dish rack, paper roll
    parts += [K.move(K.revolve('kettle',
                               [(0, .0003), (.075, .0003), (.075, .02), (.062, .15), (.055, .22), (.030, .235), (0, .24)],
                               steel, 40), (-.03, 1.20, 0)), K.move(K.sweep('kettle_grip',
                               K.smooth([(-.060, 0, .20), (-.13, 0, .215), (-.145, 0, .12), (-.085, 0, .03)], 5),
                               K.circle(.011, 12), black, up=(0, 1, 0)), (-.03, 1.20, 0)),
              K.move(K.revolve('roll', [(.02, .0003), (.055, .0003), (.055, .27), (.02, .27)], paper, 36), (-.12, 1.36, 0)),
              K.box('rack', (-.12, .78, .0003), (.18, 1.07, .085), black, .004, 1),
              K.box('rack_box', (-.05, .83, .0853), (.10, 1.0, .16), clear, .01, 2)]
    # range, on it a green colander, a black cloth and a grey dish
    parts += _hob()
    zz = .1125
    lime = K.material('shoebox_lime', (.42, .74, .02), .35)
    bowl = K.revolve('colander',
                     [(0, .0003), (.055, .0003), (.085, .030), (.108, .080), (.114, .098), (.110, .099), (.104, .082), (.081, .034), (.052, .006), (0, .006)],
                     lime, 56)
    ear = K.extrude('ear', [(.100, -.050), (.150, -.036), (.168, 0), (.150, .036), (.100, .050)], .086, .096, lime, .002, 1)
    parts += [K.move(K.join(bowl, ear), (-.045, -.195, zz), (0, 0, -75)), K.move(K.box('fork', (-.080, -.010, 0),
                            (.080, .010, .005), K.material('shoebox_blue_plastic', (.32, .44, .60), .5), .001, 1), (-.065,
                            -.180, zz+.084), (0, 14, 35))]
    dish = K.revolve('dish',
                     [(0, .0003), (.095, .0003), (.118, .050), (.122, .052), (.119, .055), (.112, .052), (.090, .005), (0, .005)],
                     K.material('shoebox_mid', (.45, .46, .47), .4), 48)
    parts += [K.move(dish, (.060, -.500, zz)), K.move(K.revolve('yellow',
                            [(0, .0053), (.088, .0053), (.100, .030), (0, .034)],
                            K.material('shoebox_yolk', (.85, .62, .01), .6), 40), (.060, -.500, zz)), K.move(_heap('cloth',
                            (-.13, -.15, .0002), (.13, .15, 0), .060, 5, black, .05), (-.080, -.430, zz+.058), (0, 0, 15))]
    # right of the range: black microwave with three clear boxes, then the side of a tall black cupboard
    parts += [K.box('microwave', (-.100, -1.36, .0003), (.260, -.90, .290), black, .006, 2),
              K.box('microwave_door', (-.1040, -1.34, .02), (-.1003, -1.03, .275), K.material('shoebox_enamel', (.015, .015, .017), .2))]
    parts += [K.box(f'clear_box_{i}', (.01+.004*i, -1.16, .2904+.045*i), (.17+.004*i, -.95, .3330+.045*i),
                    K.material('shoebox_clear_pale', (.68, .70, .70), .3), .003, 1) for i in range(3)]
    parts += [K.box('tall', (-.330, -2.05, ground+.0002), (wall-.0002, -1.4205, h-.0002), black)]
    # wall and wall cupboards
    parts += [K.box('wall', (wall, -2.6, ground), (wall+.10, y1+.02, h), white),
              K.box_uv(K.box('lining', (wall-.0100, -1.42, .0003), (wall-.0002, y1, low-.0002), tile), .6),
              K.box('note', (wall-.0112, .395, .16), (wall-.0102, .54, .35), paper)]
    end = -.7745
    case = K.box('case', (.0215, end, low), (wall-.0002, .0, high), dark)
    K.cut(case, K.box('room', (.0, end+.017, low+.045), (wall-.012, -.017, high-.017), dark))
    rail = K.box_uv(K.box('rail', (.0200, end, low), (.0213, .0, low+.0452), oak), .8)
    parts += [case, rail,
              K.box('liner', (.022, end+.0172, low+.0452), (wall-.0125, -.0172, low+.0480), K.material('shoebox_liner', (.17, .20, .25), .7)),
              K.box('board', (.045, end+.0172, low+.36), (wall-.0125, -.0172, low+.378), dark)]
    for i, y in enumerate((.0, .3865, .773, 1.1595)):
        rest = K.box(f'case_{i}', (.0195, y+.0003, low), (wall-.0002, y+.3862, high), dark)
        parts += [rest]+front(f'shut_{i}', y+.0015, y+.3850, y+(.329 if i % 2 == 0 else .057))
    other = front('open_door', 0, .385, .329)
    parts += [K.move(o, (.0005, end-.0195, 0), (0, 0, 90)) for o in other]
    z = low+.0483
    orange, red = K.material('shoebox_orange', (.80, .25, .02), .5), K.material('shoebox_red_bag', (.40, .02, .02), .4)
    leaf = K.material('shoebox_trail', (.28, .62, .06), .5)
    parts += [K.move(K.loft('keto', [[(a*x, b*y, q) for x, y in K.circle(1., 24)] for q, a, b in ((0, .018, .055),
            (.03, .028, .060), (.17, .024, .060), (.25, .006, .062),
            (.27, .002, .060))], paper), (.170, -.095, z), (0, 0, 22)),
              K.move(K.box('keto_print', (-.0297, -.040, .035), (-.0285, .040, .085), orange), (.170, -.095, z), (0, 0, 22)),
              K.box('stash', (.225, -.260, z), (.275, -.150, z+.180), paper, .001, 1),
              K.box('stash_top', (.2242, -.260, z+.130), (.2248, -.150, z+.180), dark)]
    trail = K.box('trail', (.105, -.560, z), (.200, -.262, z+.145), leaf, .001, 1)
    K.cut(trail, K.box('mouth', (.09, -.545, z+.055), (.190, -.300, z+.3), leaf))
    K.cut(trail,
          K.box('inside', (.108, -.557, z+.003), (.197, -.265, z+.3), leaf))
    parts += [trail, K.box('trail_mark', (.1042, -.335, z+.012), (.1048, -.300, z+.046), orange), K.loft('red_bag', [[(.232+a*x,
            -.430+b*y, z+q) for x, y in K.circle(1., 24)] for q, a, b in ((0, .020, .085), (.04, .030, .090), (.22, .026,
            .090), (.28, .004, .088))], red)]
    # the laboratory: floor, white divider, far walls, windows behind the range's side
    floor = K.material('shoebox_floor_dark', (.10, .095, .09), .8)
    parts += [K.box('floor', (-2.6, -2.6, ground-.05), (wall, 3.6, ground), floor),
              K.box('ceiling', (-2.6, -2.6, h), (wall+.1, 3.6, h+.05), K.material('shoebox_ceiling', (.12, .12, .12), .9)),
              K.box('far', (-2.6, 3.6, ground), (wall+.1, 3.7, h), K.material('shoebox_far', (.16, .16, .17), .9)),
              K.box('side', (wall, y1+.0202, ground), (wall+.1, 3.5998, h), K.material('shoebox_concrete', (.42, .41, .39), .9)),
              K.box('near', (-2.7, -2.6, ground), (-2.6002, 3.7, h), white),
              K.box('window', (-2.6, -2.7, ground), (wall+.1, -2.6002, h), K.material('shoebox_glass_wall', (.55, .68, .68), .4, emit=1.2)),
              K.box('divider', (-1.75, 1.95, ground+.10), (-.42, 1.99, .05), white, .004, 1),
              K.box('poster', (wall-.003, 1.70, .10), (wall-.0002, 2.6, .85), K.material('shoebox_poster', (.62, .62, .66), .7)),
              K.box('chair', (-.25, 2.1, -.45), (.10, 2.5, -.10), K.material('shoebox_teal', (.02, .16, .24), .8), .03, 3),
              K.box('desk', (-1.2, 3.0, -.20), (.1, 3.5, -.16), oak)]
    parts += [K.box(f'files_{i}', (-.9+.33*i, 3.05, -.1598), (-.62+.33*i, 3.35, .06+.05*(i % 2)), paper) for i in range(3)]
    lamp = K.material('shoebox_panel', (1., .97, .92), .5, emit=10.)
    parts += [K.box(f'lamp_{i}', (x, y, h-.03), (x+.6, y+.6, h-.0002), lamp) for i, (x, y) in enumerate(((-1.05, -.70), (-1.05, .80), (-2.2, -.2)))]
    # the door that opens
    dx, dy = axis
    leaf_ = front('door', *door, bar[1])
    leaf_ = K.join(*leaf_)
    return K.cut_up(parts)+[K.move(leaf_, (-dx, -dy, 0))], {'door': K.hinged(leaf_, (dx, dy, 0), (0, radians(110)), 0., (0., 0., -1.))}


def _blue_tile(path):
    """Blue-grey wall tiles, 5 x 20 cm in a brick bond, with darker joints; one image is 40 cm square."""
    n = 1024
    a = np.full((n, n), .185)+.035*T._noise(n, n, (10, 10), 5)
    for i in range(8):
        a[int(i*n/8):int(i*n/8)+4] = .09
        for k in range(2):
            u = int((k+.5*(i % 2))*n/2) % n
            a[int(i*n/8):int((i+1)*n/8), u:u+4] = .09
    return T._save(path, a[..., None]*np.array([.86, .95, 1.22]))


def _airpot(name, at, orange=None):
    """A steel pump pot with a black top and its lever up; at: x, y, z of its foot. Lever and spout point to -x."""
    steel, black = K.material('shoebox_steel', (.62, .62, .60), .3, .8), K.material('shoebox_blackboard', (.030, .030, .033), .45)
    b = K.revolve(name, [(0, 0), (.066, 0), (.068, .006), (.068, .225), (.071, .228), (.071, .255), (.066, .280), (.040, .288), (0, .290)], steel, 40)
    K.paint(b, black, lambda c, n: c.z > .2255)
    parts = [K.join(b, K.box('spout', (-.098, -.018, .222), (-.060, .018, .252), black, .006, 2)), K.sweep(f'{name}_lever',
                    K.smooth([(.030, 0, .2850), (.012, 0, .320), (-.020, 0, .352), (-.055, 0, .372)], 5),
                    [(.013*cos(t), .007*sin(t)) for t in np.linspace(0, 2*pi, 13)[:-1]], black, up=(0, 1, 0)),
             K.box(f'{name}_note', (-.0720, -.050, .150), (-.0685, .050, .185), K.material('shoebox_paper', (.84, .83, .80), .7))]
    if orange:
        parts.append(K.box(f'{name}_tab', (-.104, -.022, .224), (-.0985, .022, .256), K.material('shoebox_orange', (.80, .25, .02), .5), .002, 2))
    return [K.move(p, at) for p in parts]


@K.model
def shoebox_coffee_corner(knob=(.030, .079), tilt=5.9, stop=98.8, ground=-1.32, wall=.330, h=1.30):
    """A kitchen corner with a coffee grinder (two glass-like bins for beans side by side, each with a steel lid and a round black knob), pump pots on a black tray, a tall black coffee machine on the left, a sink on the
    right. The origin is the front end of the hinge between the grinder's two lids, z up, x to the wall, y to the left as one stands before it; the counter's top is at z = -.421.
    The right lid turns about that hinge (part 'lid', 0 shut, when it hangs down by `tilt` degrees; `stop`: leaning just past upright). knob: its middle, from the lids' front edge and from the hinge."""
    steel, black = K.material('shoebox_steel', (.62, .62, .60), .3, .8), K.material('shoebox_blackboard', (.030, .030, .033), .45)
    dark = K.material('shoebox_panel_grey', (.060, .064, .080), .4)
    beans, smoke = K.material('shoebox_beans', (.060, .035, .018), .6), K.material('shoebox_smoke', (.27, .28, .25), .2)
    paper = K.material('shoebox_paper', (.84, .83, .80), .7)
    oak = K.material('shoebox_oak', rough=.42, image=_oak(K.TEX/'shoebox_oak.jpg'))
    tile = K.material('shoebox_blue_tile', rough=.45, image=_blue_tile(K.TEX/'shoebox_blue_tile.jpg'))
    stone = K.material('shoebox_top', (.050, .051, .056), .5)
    white, chrome = K.material('shoebox_wall', (.80, .79, .76), .9), K.material('shoebox_chrome', (.75, .75, .75), .15, .9)
    brown = K.material('shoebox_mat', (.115, .090, .075), .8)
    zc, D = -.421, .2447
    # the grinder: bins with a wall between, beans, body, foot
    top = lambda y: -.0150+min(0., y)*.1033              # the bins' rim lies just under the lids
    t = .0040
    out = [(-.1050, -.150), (.1060, -.150), (.1060, top(.1)), (0., top(0.)), (-.1050, top(-.105))]
    bins = K.extrude('bins', [(y, z) for y, z in out], .0060, D-.004, smoke, axes='yzx')
    for y0, y1 in ((-.1050+t, -.0020), (.0020, .1060-t)):
        K.cut(bins, K.box('room', (.0060+t, y0, -.146), (D-.004-t, y1, .1), smoke))
    parts = [bins]
    for i, (y0, y1) in enumerate(((-.1050+t+.0002, -.0022), (.0022, .1060-t-.0002))):
        g = K.box(f'beans_{i}', (.0060+t+.0002, y0, -.1458), (D-.0042-t, y1, -.076), beans, .003, 1)
        parts.append(g)
    front = K.box('front_beans', (.0048, -.1046, -.1496), (.0058, .1056, -.078), beans)
    parts += [front, K.box('note_left', (.0030, .010, -.082), (.0046, .100, -.040), paper),
              K.box('badge', (.0036, -.090, -.072), (.0046, -.030, -.055), black),
              K.box('bracket', (-.0032, -.024, -.036), (.0056, .024, -.0155), chrome, .001, 1)]
    parts += [K.revolve(f'screw_{i}', [(0, 0), (.005, 0), (.004, .003), (0, .0035)], black, 16) for i in range(2)]
    for p, y in zip(parts[-2:], (-.013, .013)):
        K.move(K.move(p, rot=(0, -90, 0)), (-.0033, y, -.026))
    parts += [K.box('body', (.0157, -.0930, -.3050), (.2600, .1085, -.1502), steel, .005, 2),
              K.box('panel', (.0135, -.0850, -.2980), (.0155, .1005, -.1570), dark, .001, 1),
              K.box('switch', (.0110, -.0700, -.270), (.0133, -.0560, -.235), black),
              K.box('switch_on', (.0095, -.0670, -.262), (.0108, -.0590, -.248), paper),
              K.box('bunn', (.0128, .055, -.172), (.0134, .092, -.164), paper),
              K.box('back', (.120, -.070, zc+.0070), (.2580, .085, -.3052), steel),
              K.box('chute', (.050, -.020, -.335), (.110, .035, -.3052), black),
              K.box('foot', (.040, -.0930, zc+.0030), (.2600, .1230, zc+.0068), steel, .001, 1),
              K.box('lip', (.036, .070, zc+.0030), (.0398, .1230, zc+.014), chrome),
              K.box('lip_r', (.036, -.0930, zc+.0030), (.0398, -.050, zc+.014), chrome)]

    def cover(name, side):
        """One lid, flat: a plate with a rim turned down all round, on it the knob."""
        a, b = (.0006, .1102) if side > 0 else (-.1113, -.0006)
        o = K.box(name, (0, a, -.0122), (D, b, 0), steel, .0010, 1)
        K.cut(o, K.box('under', (.0016, a+.0016, -.1), (D-.0016, b-.0016, -.0016), steel))
        k = K.revolve('knob', [(0, -.0008), (.0095, -.0008), (.0085, .0040), (.0080, .0090), (.0110, .0140), (.0165, .0180),
                               (.0188, .0200), (.0190, .0215), (.0190, .0245), (.0180, .0258), (.0100, .0275),
                               (0, .0280)], black, 40)
        return K.join(o, K.move(k, (knob[0], side*knob[1], 0)))
    parts.append(cover('lid_left', 1))
    # left: the tall coffee machine on its tray, beyond it another machine
    parts += [K.box('tray', (-.200, .205, zc+.0002), (.310, .420, zc+.030), black, .008, 2),
              K.box('column', (.040, .235, zc+.0304), (.300, .400, -.0402), dark, .006, 2),
              K.box('head', (-.240, .215, -.040), (.300, .430, .050), black, .012, 3),
              K.move(K.loft('basket', [[(a*x, a*y, z) for x, y in K.circle(1., 32)] for a, z in ((.060, -.130), (.082, -.0404))], black), (-.100, .322, 0)),
              K.box('yellow', (-.2412, .300, -.030), (-.2402, .345, .040), K.material('shoebox_yellow', (.80, .70, .04), .6)),
              K.box('warning', (.0385, .270, -.300), (.0398, .355, -.250), paper),
              K.box('blue_note', (-.150, .2135, .000), (-.115, .2148, .030), K.material('shoebox_pale_blue', (.35, .55, .80), .6)),
              K.box('soda', (-.150, .455, zc+.0002), (.300, .800, .150), K.material('shoebox_grey_box', (.30, .31, .32), .4), .006, 2),
              K.box('soda_red', (-.1520, .480, -.200), (-.1503, .700, .120), K.material('shoebox_deep_red', (.45, .02, .02), .4))]
    # right: tray with three pump pots, cup, kettle, sink with things behind it
    zt = zc+.0750
    parts += [K.box('pot_tray', (.010, -.570, zc+.0030), (.290, -.127, zt), black, .004, 1)]
    parts += [K.box(f'label_{i}', (.0080, y-.055, zc+.020), (.0098, y+.055, zc+.062), paper) for i, y in enumerate((-.195, -.350, -.500))]
    parts += [K.move(K.revolve(f'drip_{i}', [(0, .0002), (.050, .0002), (.050, .010), (0, .012)], black, 32),
                     (.068, y, zt)) for i, y in enumerate((-.200, -.350, -.500))]
    for i, y in enumerate((-.200, -.352, -.504)):
        parts += _airpot(f'pot_{i}', (.205, y, zt+.0002), orange=i == 1)
    cup = K.revolve('cup', [(0, 0), (.030, 0), (.044, .115), (.0425, .115), (.0285, .003), (0, .003)], K.material('shoebox_cloudy', (.60, .62, .61), .2), 36)
    parts += [K.move(cup, (-.083, -.690, zc+.0032)), K.move(K.revolve('paper_cup',
                           [(0, 0), (.030, 0), (.040, .100), (.038, .100), (.028, .003), (0, .003)],
                           K.material('shoebox_cup_brown', (.09, .06, .05), .6), 36), (.030, -.670, zc+.0032)),
              K.move(K.revolve('kettle', [(0, 0), (.062, 0), (.066, .02), (.058, .150), (.050, .190), (0, .195)], steel,
                               40), (.150, -.700, zc+.0032)), K.move(K.sweep('kettle_grip',
                               K.smooth([(-.054, 0, .170), (-.105, 0, .165), (-.108, 0, .080), (-.060, 0, .040)], 5),
                               K.circle(.009, 12), black, up=(0, 1, 0)), (.150, -.700, zc+.0032))]
    lime, violet = K.material('shoebox_lime', (.42, .74, .02), .35), K.material('shoebox_violet', (.09, .02, .34), .3)
    parts += [K.move(K.revolve('green_cup', [(0, .0002), (.030, .0002), (.040, .095), (0, .095)], lime, 32), (.02, -1.42, zc)),
              K.move(K.revolve('tumbler', [(0, .0002), (.032, .0002), (.040, .130), (0, .135)], violet, 32), (-.06, -1.46, zc)),
              K.box('toaster', (.06, -1.78, zc+.0002), (.24, -1.50, zc+.190), steel, .02, 3),
              K.box('crate', (.02, -2.05, zc+.0002), (.17, -1.85, zc+.070), oak),
              K.revolve('crate_cup', [(0, zc+.0704), (.035, zc+.0704), (.045, zc+.17), (0, zc+.17)], K.material('shoebox_red_bag', (.40, .02, .02), .4), 28)]
    K.move(parts[-1], (.09, -1.95, 0))
    # counter with the mat and the sink, cupboards below
    c = K.box('counter', (-.215, -2.40, zc-.040), (wall-.0002, 1.30, zc), stone, .002, 1)
    K.cut(c, K.box('hole', (-.120, -1.29, zc-.2), (.200, -.775, zc+.1), stone))
    b = K.box('basin', (-.132, -1.302, zc-.190), (.212, -.763, zc+.0030), steel, .003, 2)
    K.cut(b, K.box('hollow', (-.100, -1.27, zc-.184), (.150, -.795, zc+.1), steel, .02, 3))
    K.cut(b, K.box('x0', (-.3, -1.4, zc-.3), (-.1185, -.7, zc+.0002), steel))
    K.cut(b,
          K.box('x1', (.1985, -1.4, zc-.3), (.4, -.7, zc+.0002), steel))
    K.cut(b,
          K.box('y0', (-.3, -1.4, zc-.3), (.4, -1.2885, zc+.0002), steel))
    K.cut(b,
          K.box('y1', (-.3, -.7765, zc-.3), (.4, -.6, zc+.0002), steel))
    low = K.box('cupboards', (-.180, -2.40, ground+.09), (wall-.0002, 1.30, zc-.0402), oak)
    K.cut(low, K.box('room', (-.14, -1.31, zc-.25), (.22, -.755, zc), oak))
    parts += [c, b, K.box('mat', (-.155, -.755, zc+.0002), (.255, .185, zc+.0028), brown), K.box_uv(low, .8),
              K.box('plinth', (-.130, -2.40, ground+.0002), (wall-.0002, 1.30, ground+.0898), black)]
    ys = (.245, -.362, -.665, -.968, -1.271, -1.70)
    for i, (y1, y0) in enumerate(zip((.852, *ys), ys)):
        if i < 2:
            parts.append(K.box_uv(K.box(f'drawer_{i}', (-.1990, y0+.0015, zc-.190), (-.1802, y1-.0015, zc-.045), oak, .001, 1), .8))
            parts.append(K.sweep(f'pull_{i}', K.smooth([(-.1988, (y0+y1)/2+s*.060, zc-.085) if s in (-1.001,
                    1.001) else (-.228, (y0+y1)/2+s*.060, zc-.085) for s in (-1.001, -1, 1,
                    1.001)], 4), K.circle(.005, 12), steel, up=(0, 0, 1)))
        parts.append(K.box_uv(K.box(f'door_{i}', (-.1990, y0+.0015, ground+.10), (-.1802, y1-.0015, zc-(.193 if i < 2 else .045)), oak, .001, 1), .8))
    parts += [K.box('compost', (-.2003, .055, zc-.182), (-.1992, .225, zc-.105), K.material('shoebox_compost', (.03, .20, .09), .6)),
              K.box('compost_white', (-.2010, -.030, zc-.182), (-.1992, .053, zc-.105), paper)]
    # wall and wall cupboards
    parts += [K.box_uv(K.box('wall', (wall, -2.40, ground), (wall+.10, 1.30, h), tile), 1/.4),
              K.box_uv(K.box('upper', (.100, -2.40, .020), (wall-.0002, -.585, .800), oak, .001, 1), .8),
              K.box('sign', (.0975, -.790, .060), (.0997, -.612, .172), paper),
              K.box('sign_violet', (.0965, -.778, .070), (.0973, -.628, .162), K.material('shoebox_violet_paper', (.10, .03, .22), .6)),
              K.box_uv(K.box('upper_left', (.0, -.10, .635), (wall-.0002, 1.2998, h-.0002), oak, .001, 1), .8),
              K.box('chart', (wall-.0030, .560, .02), (wall-.0002, .780, .33), paper),
              K.box('outlet', (wall-.006, -.140, -.045), (wall-.0002, -.070, .030), paper)]
    # the office behind: carpet, a glass wall, a white board
    grey = K.material('shoebox_carpet', (.10, .10, .11), .95)
    parts += [K.box('carpet', (-3.4, -2.40, ground-.05), (wall, 2.9, ground), grey),
              K.box('ceiling', (-3.4, -2.50, h), (wall+.1, 3.0, h+.05), white),
              K.box('end', (-.60, 1.3002, ground), (wall+.1, 1.36, h), white),
              K.box('board', (-3.4, 2.9002, ground), (wall+.1, 3.0, h), K.material('shoebox_board', (.72, .75, .80), .4)),
              K.box('post', (-.68, 1.29, ground), (-.6002, 1.37, h), K.material('shoebox_alu', (.45, .46, .47), .4, .5)),
              K.box('near', (-3.5, -2.50, ground), (-3.4002, 3.0, h), white),
              K.box('right', (-3.4, -2.50, ground), (wall+.1, -2.4002, h), white)]
    lamp = K.material('shoebox_panel', (1., .97, .92), .5, emit=10.)
    parts += [K.box(f'lamp_{i}', (x, y, h-.03), (x+.6, y+.6, h-.0002), lamp) for i, (x, y) in enumerate(((-1.2, -.9), (-1.2, .5), (-2.4, -.2)))]
    lid = K.move(cover('lid', -1), rot=(tilt, 0, 0))
    return K.cut_up(parts)+[lid], {'lid': K.hinged(lid, (0, 0, 0), (0, radians(stop)), 0., (-1., 0., 0.))}


def _bottle(name, x, y, z, r, h, glass, cap, neck=.35, label=None):
    """A bottle for a shelf: body, neck, cap, one solid piece with a label round it."""
    b = [K.revolve(name, [(0, 0), (r-.003, 0), (r, .004), (r, .58*h), (r*neck, .82*h), (r*neck, .90*h), (0, .90*h)], glass, 24),
         K.revolve(name+'_cap', [(0, .9002*h), (r*neck+.004, .9002*h), (r*neck+.004, h), (0, h)], cap, 24)]
    if label:
        b.append(K.revolve(name+'_label', [(r+.0003, .15*h), (r+.0008, .15*h), (r+.0008, .50*h), (r+.0003, .50*h)], label, 24))
    return [K.move(p, (x, y, z)) for p in b]


@K.model
def shoebox_fridge(W=.7668, t=.0618, hinge=(.0471, -.0251), low=-1.040, ground=-1.130, gap=.0294, bar=(-.7087, .0300),
                   round_=.010, back=.780, wall=.056, h=1.45):
    """A white fridge with the freezer above, in the corner of a kitchen: wall with a poster on the left, wood panel, counter with an air fryer, range on the right. z = 0 the upper edge of the lower door, x into the
    fridge, y to the left as one stands before it; the origin is the door's upper front corner on the hinge side. The lower door (part 'door', 0 shut, 85 at most: beyond, its handle would go into the wall) carries its handle, a bin with a clear cover
    and two shelves with bottles. bar: the handle's middle and its width, round_: radius of its front edges. All else is fixed."""
    white, inner = K.material('shoebox_enamel', (.78, .79, .78), .35), K.material('shoebox_liner', (.86, .87, .87), .4)
    rubber = K.material('shoebox_gasket', (.62, .62, .59), .6)
    lit = K.material('shoebox_lit', (.95, .95, .92), .6, emit=.8)
    plaster, dark = K.material('shoebox_plaster', (.70, .69, .60), .9), K.material('shoebox_strip', (.13, .13, .11), .6)
    wood = K.material('shoebox_oak', rough=.42, image=_oak(K.TEX/'shoebox_oak.jpg'))
    black, steel = K.material('shoebox_blackboard', (.030, .030, .033), .45), K.material('shoebox_steel', (.62, .62, .60), .3, .8)
    paper, red = K.material('shoebox_paper', (.84, .83, .80), .7), K.material('shoebox_deep_red', (.45, .02, .02), .4)
    teal, orange, green, cola, milk, wine = (K.material(f'shoebox_{n}', c, .35) for n, c in (('teal_box', (.02, .30, .34)),
            ('juice', (.85, .30, .03)), ('green_box', (.10, .22, .07)), ('cola', (.10, .06, .06)),
            ('milk', (.88, .89, .88)), ('wine', (.22, .02, .05))))

    def handle(name, z0, up):
        """The bar: at the seam between the doors a flat arm on the door's edge, from there it runs along the door and bends into it, its front edges are round. up: -1 for the lower door."""
        front = [(-.0690, 0), (-.0680, .040), (-.0640, .090), (-.0600, .142), (-.0550, .199), (-.0460, .274), (-.0340, .338), (-.0120, .423)]
        behind = [(-.0480, .0140), (-.0480, .040), (-.0440, .101), (-.0390, .169), (-.0310, .212), (-.0210, .281),
                  (-.0100, .321), (-.0002, .3500), (-.0002, .423)]
        loops, w = [], bar[1]/2
        for z in np.linspace(.0142, .423, 66):
            a, b = (np.interp(z, [q[1] for q in c], [q[0] for q in c]) for c in (front, behind))
            r = min(round_, (b-a)*.8)
            side = [(b, w), ((a+r+b)/2, w)]+[(a+r-r*sin(q), w-r+r*cos(q)) for q in np.radians(np.linspace(0, 90, 6))]
            loops.append([(x, bar[0]+y, z0+up*z) for x, y in [(x, -y) for x, y in side]+side[::-1]])
        return [K.loft(name, loops[::-1] if up > 0 else loops, white),
                K.box(name+'_arm', (-.0690, bar[0]-w, min(z0, z0+up*.0140)), (-.0002, bar[0]+w, max(z0, z0+up*.0140)), white, .003, 2)]

    def _fine(line, step=.006):
        q = []
        for (x0, z0), (x1, z1) in zip(line, line[1:]):
            n = max(1, round(np.hypot(x1-x0, z1-z0)/step))
            q += [(x0+(x1-x0)*i/n, z0+(z1-z0)*i/n) for i in range(n)]
        return q+[line[-1]]
    top = gap+.560
    # freezer door, box of the fridge with its inside
    parts = [K.box('freezer', (0, -W, gap), (t, 0, top), white, .006, 3), *handle('freezer_bar', gap, 1),
             K.box('freezer_gasket', (t+.0002, -W+.02, gap+.012), (t+.0128, -.02, top-.012), rubber),
             K.box('note', (-.0008, -.110, gap+.325), (-.0002, -.080, gap+.365), K.material('shoebox_grey_note', (.45, .46, .46), .6))]
    x0 = t+.0140
    body = K.box('body', (x0, -W, ground+.02), (back-.035, 0, top-.002), white, .003, 1)
    room = K.box('room', (x0-.1, -W+.036, low+.075), (back-.10, -.045, -.022), lit)
    K.cut(body, room)
    parts += [body, K.box('grille', (.050, -W+.01, ground+.0002), (x0-.0004, -.01, low-.030), dark),
              K.box('lamp_box', (.24, -.45, -.060), (.36, -.33, -.0224), rubber)]
    parts += [K.box('glow', (back-.1034, -W+.0364, low+.0754), (back-.1004, -.0454, -.0224), lit)]
    for i, z in enumerate((-.330, -.560)):
        parts.append(K.box(f'rack_{i}', (.260, -W+.0364, z), (back-.1040, -.0454, z+.006), inner))
    parts += [K.box('drawers', (.260, -W+.0364, low+.0754), (back-.1040, -.0454, -.740), K.material('shoebox_smoky', (.45, .47, .47), .25), .004, 1)]
    for i, (y, r, q, m) in enumerate(((-.17, .040, .13, orange), (-.27, .038, .12, orange), (-.36, .055, .07, milk),
            (-.48, .060, .06, milk), (-.60, .042, .15, red), (-.12, .04, .10, green))):
        parts.append(K.move(K.revolve(f'food_{i}', [(0, 0), (r, 0), (r, .8*q), (.8*r, q), (0, q)], m, 24), (.33+.05*(i % 2), y, -.3238)))
    for i, (y, q, m) in enumerate(((-.16, .11, green), (-.34, .08, green), (-.58, .13, milk))):
        parts.append(K.box(f'pack_{i}', (.30, y-.06, -.5538), (.44, y+.06, -.5538+q), m, .008, 2))
    # the door: slab, seal, liner with a rim at both sides, bin with its cover, shelves
    d = [K.box('door', (0, -W, low), (t, 0, 0), white, .006, 3), *handle('bar', 0, -1),
         K.box('arm', (-.0002, bar[0]-bar[1]/2, .0002), (.036, bar[0]+bar[1]/2, .0030), white, .0008, 1),
         K.move(K.revolve('cap', [(0, .0002), (.016, .0002), (.016, .0050), (0, .0060)], white, 32), (.034, bar[0]-.0343, 0)),
         K.box('seal', (t+.0002, -W+.022, low+.022), (t+.0118, -.022, -.020), rubber)]
    for i, y in enumerate((bar[0]-.004, bar[0]+.004)):
        d.append(K.move(K.revolve(f'screw_{i}', [(0, .0032), (.003, .0032), (.003, .0045), (0, .0045)], black, 12), (.012+.012*i, y, 0)))
    panel = K.box('liner', (t+.0120, -W+.050, low+.050), (t+.0150, -.050, -.036), inner)
    d.append(panel)
    side = _fine([(t+.0152, -.036), (.095, -.040), (.108, -.075), (.118, -.180), (.105, -.340), (.120, -.400),
                  (.165, -.560), (.165, -.660), (.130, -.720), (.165, -.800), (.165, low+.060), (t+.0152, low+.060)], .02)
    for n, y in (('rim_l', -.062), ('rim_r', -W+.050)):
        d.append(K.extrude(n, side[::-1], y, y+.012, inner, axes='xzy'))
    d.append(K.box('rim_top', (t+.0152, -W+.0622, -.046), (.088, -.0622, -.036), inner, .002, 1))
    lid = _fine([(t+.0152, -.064), (.110, -.068), (.150, -.084), (.172, -.112), (.182, -.155), (.176, -.215), (.150, -.262),
                 (.110, -.282), (t+.0152, -.285)], .008)
    clear = K.material('shoebox_bin', (.62, .67, .68), .25)
    d += [K.extrude('bin', lid[::-1], -.6960, -.4560, clear, axes='xzy')]
    d += [K.box('ledge', (t+.0152, -W+.0622, -.372), (.100, -.0622, -.358), inner, .003, 1)]
    for i, (z, q) in enumerate(((-.650, .085), (-.985, .100))):
        d += [K.box(f'shelf_{i}', (t+.0152, -W+.0622, z-.014), (.168, -.0622, z), inner, .003, 1),
              K.box(f'rail_{i}', (.168, -W+.0560, z+q-.026), (.176, -.0560, z+q), inner, .003, 2),
              K.box(f'rail_low_{i}', (.1682, -W+.0560, z-.014), (.1740, -.0560, z+.022), inner, .002, 1)]
    z = -.6498
    d += [*_bottle('green_jar', .120, -.592, z, .037, .235, teal, teal, .85, K.material('shoebox_yellowish', (.62, .55, .22), .5)),
          *_bottle('sauce', .125, -.482, z, .027, .225, cola, teal, .4, green),
          *_bottle('coke', .125, -.420, z, .031, .190, cola, black, .4, paper),
          *_bottle('small', .125, -.665, z, .030, .09, milk, black, .9),
          K.box('juice', (.090, -.332, z), (.150, -.266, z+.240), orange, .001, 1),
          K.box('carton', (.090, -.256, z), (.150, -.204, z+.235), green, .001, 1),
          *_bottle('milk', .125, -.160, z, .034, .260, milk, K.material('shoebox_blue_cap', (.05, .15, .55), .4), .5)]
    z = -.9848
    d += [*_bottle('wine', .125, -.570, z, .042, .235, wine, red, .35, paper),
          *_bottle('water', .125, -.665, z, .030, .185, K.material('shoebox_cloudy', (.60, .62, .61), .2), teal, .4),
          K.box('small_carton', (.095, -.490, z), (.145, -.440, z+.195), K.material('shoebox_pale_blue', (.35, .55, .80), .6), .001, 1)]
    # corner of the room on the left: wall with poster and switch, the room's door beyond
    grey = K.material('shoebox_carpet', (.045, .045, .043), .9)
    parts += [K.box('wall_left', (-3.0, wall, ground), (back+.1, wall+.10, h), plaster),
              K.box('strip', (-.86, wall-.012, ground+.0002), (.02, wall-.0002, ground+.090), dark),
              K.box('poster', (-.617, wall-.0040, .161), (-.399, wall-.0002, .560), paper, .001, 1),
              K.box('poster_low', (-.617, wall-.0052, .161), (-.399, wall-.0042, .212), dark),
              K.box('poster_high', (-.617, wall-.0052, .500), (-.399, wall-.0042, .560), dark)]
    parts += [K.box(f'poster_line_{i}', (-.605, wall-.0052, z), (-.411, wall-.0042, z+.010),
                    red) for i, z in enumerate((.268, .345, .482))]+[K.box(f'print_{i}', (-.600, wall-.0050, z),
                    (-.416, wall-.0042, z+.022),
                    K.material('shoebox_print', (.52, .52, .50), .7)) for i, z in enumerate((.225, .285, .310, .365, .395, .425, .455))]
    parts += [K.box('switch', (-.700, wall-.0060, -.063), (-.625, wall-.0002, .053), paper, .003, 2),
              K.box('toggle', (-.667, wall-.0170, -.012), (-.657, wall-.0062, .008), paper, .002, 1),
              K.box('frame', (-.835, wall-.018, ground+.0002), (-.785, wall-.0002,
                              h-.0002), plaster, .003, 1), K.box('room_door', (-1.74, wall-.010, ground+.004), (-.8352,
                              wall-.0002, h-.0002), K.material('shoebox_door_paint', (.66, .63, .52),
                              .7)), K.move(K.revolve('knob',
                              [(0, 0), (.030, 0), (.030, .008), (.012, .014), (.012, .030), (.026, .040), (.028, .055), (.018, .066), (0, .068)],
                              steel, 32), (-.905, wall-.0104, -.160), (90, 0, 0))]
    # right: wood panel, counter with the air fryer, cupboards, range
    y1, y0, cz = -.8010, -1.066, -.287
    stone = K.material('shoebox_granite', (.30, .25, .16), .4)
    parts += [K.box_uv(K.box('panel', (.097, y1+.0002, ground+.0002), (back-.0002, y1+.0200, h-.0002), wood, .001, 1), .8),
              K.box('counter', (.100, y0, cz-.030), (back-.0002, y1-.0002, cz), stone, .002, 1),
              K.box_uv(K.box('low', (.140, y0+.003, ground+.09), (back-.0002, y1-.0004, cz-.0302), wood), .8),
              K.box('plinth', (.200, y0+.003, ground+.0002), (back-.0002, y1-.0004, ground+.0898), dark),
              K.box_uv(K.box('drawer', (.120, y0+.006, cz-.165), (.1398, y1-.004, cz-.040), wood, .001, 1), .8),
              K.box_uv(K.box('low_door', (.120, y0+.006, ground+.10), (.1398, y1-.004, cz-.168), wood, .001, 1), .8),
              K.sweep('drawer_bar',
                      K.smooth([(.1198, y1-.05, cz-.082), (.092, y1-.05, cz-.082), (.092, y0+.05, cz-.082), (.1198, y0+.05, cz-.082)], 3),
                      K.circle(.005, 12), steel, up=(0, 0, 1)), K.sweep('low_bar',
                      K.smooth([(.1198, y0+.045, cz-.215), (.092, y0+.045, cz-.215), (.092, y0+.045, cz-.42), (.1198, y0+.045, cz-.42)], 3),
                      K.circle(.005, 12), steel, up=(0, 1, 0)),
              K.box('back', (back, -2.70, ground), (back+.10, wall-.0002, h), K.material('shoebox_grey_wall', (.27, .26, .26), .8))]
    fry = K.loft('fryer', [[(.345+a*x, -.935+a*.92*y, cz+z) for x, y in K.circle(1., 40)] for z, a in ((.0002, .100),
            (.02, .118), (.18, .125), (.27, .118), (.300, .095), (.306, .040))], black)
    parts += [fry, K.box('fryer_front', (.212, -1.000, cz+.150), (.250, -.870, cz+.270), black, .008, 2),
              K.box('fryer_grip', (.185, -.952, cz+.030), (.235, -.918, cz+.130), steel, .008, 3),
              K.box('fryer_text', (.2112, -.958, cz+.235), (.2118, -.912, cz+.245), paper)]
    ry1, ry0 = y0-.004, y0-.764
    parts += [K.box('range', (.112, ry0, ground+.0002), (back-.0002, ry1, cz-.0002), white, .006, 2),
              K.box('range_top', (.085, ry0, cz), (back-.0002, ry1, cz+.018), white, .008, 3),
              K.box('oven_glass', (.1090, ry0+.12, cz-.50), (.1118, ry1-.12, cz-.18), black),
              K.box('oven_bar', (.065, ry0+.04, cz-.085), (.085, ry1-.04, cz-.060), white, .006, 2),
              K.box('oven_arm_a', (.0852, ry0+.05, cz-.085), (.1118, ry0+.09, cz-.060), white),
              K.box('oven_arm_b', (.0852, ry1-.09, cz-.085), (.1118, ry1-.05, cz-.060), white),
              K.box('range_back', (back-.090, ry0+.01, cz+.0182), (back-.0004, ry1-.01, cz+.225), white, .02, 3),
              K.box('clock', (back-.0915, -1.47, cz+.150), (back-.0902, -1.38, cz+.178), black)]
    for i, (x, y, r) in enumerate(((.255, -1.27, .100), (.255, -1.63, .078), (.545, -1.27, .078), (.545, -1.63, .100))):
        parts.append(K.revolve(f'coil_{i}', [(0, cz+.0182), (r, cz+.0182), (r, cz+.027), (0, cz+.027)], black, 40))
        K.move(parts[-1], (x, y, 0))
    parts += [K.move(K.revolve('pan', [(0, 0), (.088, 0), (.094, .080), (.090, .080), (.085, .004), (0, .004)], black, 40), (.545, -1.63, cz+.0272)),
              K.box_uv(K.box('upper', (back-.330, y0-.03, .275), (back-.0002, y1-.0002, 1.05), wood, .001, 1), .8),
              K.sweep('upper_bar',
                      K.smooth([(back-.3302, y0+.02, .33), (back-.356, y0+.02, .33), (back-.356, y0+.02, .50), (back-.3302, y0+.02, .50)], 3),
                      K.circle(.005, 12), steel, up=(0, 1, 0)), K.box('hood', (back-.45, ry0-.03, .355),
                      (back-.0002, ry1-.035, .520), white, .01, 2)]
    # floor and the far side of the room
    parts += [K.box('floor', (-3.0, -2.70, ground-.05), (back, wall-.0002, ground), K.material('shoebox_tiles_brown', (.17, .12, .08), .5)),
              K.box('carpet', (-3.0, -2.70, ground+.0002), (-.86, wall-.0002, ground+.006), grey),
              K.box('ceiling', (-3.0, -2.70, h), (back+.1, wall+.1, h+.05), K.material('shoebox_ceiling_white', (.62, .61, .57), .9)),
              K.box('far_wall', (-3.1, -2.70, ground), (-3.0002, wall+.1, h), plaster),
              K.box('side_wall', (-3.0, -2.80, ground), (back+.1, -2.7002, h), plaster),
              K.box('lamp', (-1.4, -1.6, h-.03), (-.5, -1.0, h-.0002), K.material('shoebox_panel', (1., .97, .92), .5, emit=10.))]
    leaf = _merge('door', d)
    return K.cut_up(parts)+[K.move(leaf, (-hinge[0], -hinge[1], 0))], {'door': K.hinged(leaf, (hinge[0], hinge[1], 0), (0, radians(85)), 0., (0., 0., -1.))}


def _sign(path, kind):
    """A printed sheet, 216 x 279 mm: green and yellow with a code and lines for text, or white with a big code."""
    from PIL import Image, ImageDraw
    w, h = 432, 558
    y, x = np.mgrid[0:h, 0:w]/np.array([h, w]).reshape(2, 1, 1)
    if kind == 'green':
        a, b, c = np.array((150, 200, 190.)), np.array((214, 222, 60.)), np.array((70, 150, 80.))
        s = np.clip(1-np.abs(y-.52-.1*np.sin(3*x))*2.6, 0, 1)[..., None]
        im = np.where(y[..., None] < .52, a, c)*(1-s)+b*s
    else:
        im = np.full((h, w, 3), 236.)
    im = Image.fromarray(im.astype(np.uint8))
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(5)
    ink = (20, 60, 40) if kind == 'green' else (30, 30, 32)
    x0, y0, s = (40, 390, 5) if kind == 'green' else (120, 250, 9)
    d.rectangle([x0-s, y0-s, x0+22*s, y0+22*s], fill=(240, 240, 235))
    for i in range(21):
        for j in range(21):
            if rng.random() < .5 or (min(i, 20-i) < 6 and j < 6):
                d.rectangle([x0+i*s, y0+j*s, x0+(i+1)*s-1, y0+(j+1)*s-1], fill=(15, 15, 15))
    if kind != 'green':
        d.rectangle([x0-2*s, y0+23*s, x0+23*s, y0+29*s], fill=(20, 20, 22))
        d.rectangle([x0-2*s, y0-2*s, x0+23*s, y0+29*s], outline=(20, 20, 22), width=6)
    for i, (q, n) in enumerate(((60, 7), (100, 9), (140, 6)) if kind == 'green' else ((50, 9), (95, 8), (140, 5))):
        u = 40
        for k in range(n):
            v = u+int(rng.integers(18, 44))
            d.rectangle([u, q, v, q+(18 if kind == 'green' else 14)], fill=ink)
            u = v+10
            if u > 380:
                break
    im.save(path)
    return path


@K.model
def sign_kitchen(W=.3919, axis=(-.0054, .0098), high=.985, wall=.290, ground=-1.284, h=1.09, out=.0305, beside=.0220):
    """The office kitchen with the nearly black stone counter (marble_sink, other part): a row of white wall cupboards with steel bars, two of them with a sheet of paper on the door. x to the wall, y to the left as one
    stands before it; the origin is the lower front corner, on the hinge side, of the door with the green and yellow sheet (part 'door', 0 shut, 110 at most). The counter's top is at z = -.439. All else is fixed."""
    from models.candy_and_cutlery import _marble, _panel_door, _planks
    white, inner = K.material('candy_white', (.86, .86, .85), .45), K.material('candy_inner', (.80, .80, .78), .6)
    grey = K.material('candy_wall_warm', (.60, .60, .54), .9)
    steel, black = K.material('candy_steel', (.55, .55, .54), .3, .9), K.material('candy_black', (.03, .03, .032), .5)
    stone = K.material('candy_marble', rough=.30, image=_marble(K.TEX/'candy_marble.jpg'))
    cz, cx, t, left, right = -.439, -.332, .0192, 1.347, -2.35

    def bar(name, x, y, z0, z1, out=.0290, flat=False):
        """Bent round steel, 9 mm thick, with a ring every 5 mm where a finger may lie. flat: from y = z0 to z1 at the height y."""
        s = np.linspace(z0+.010, z1-.010, 18)
        line = [(x-.0002, z0), (x-out+.010, z0), (x-out+.003, z0+.003)]+[(x-out, z) for z in s]+[(x-out+.003, z1-.003), (x-out+.010, z1), (x-.0002, z1)]
        return K.sweep(name, [(a, b, y) if flat else (a, y, b) for a, b in line], K.circle(.0045, 14), steel, up=(0, 0, 1) if flat else (0, 1, 0))

    def sheet(name, y0, y1, z0, z1, kind):
        s = K.box(name, (-.0014, y0, z0), (-.0003, y1, z1),
                  K.material(f'shoebox_sheet_{kind}', rough=.6, image=_sign(K.TEX/f'shoebox_sheet_{kind}.png', kind)))
        K.fit_uv(s, (y0, z0), (y1, z1), (1, 2), flip=True)
        return s
    parts = []
    # wall cupboards; the one that opens is hollow
    doors = [(.0030, .3949, 1), (.3979, .6810, -1), (.6840, .9690, 1), (-.7868, -.3949, 1), (-1.1787, -.7898, -1),
             (-1.5706, -1.1817, 1), (-1.9625, -1.5736, -1)]
    for i, (y0, y1, s) in enumerate(doors):
        parts += [_panel_door(f'upper_{i}', 0, y0, y1, .0003, high, t, white),
                  bar(f'upper_bar_{i}', 0, y1-.037 if s > 0 else y0+.037, .0730, .1757, beside if i == 3 else out)]
    c = K.box('carcase', (t+.0006, -1.9625, 0), (wall-.0003, .9690, high), white)
    K.cut(c, K.box('room', (-.1, -W+.017, .018), (wall-.012, -.017, high-.018), inner))
    parts += [c]+[K.box(f'shelf_{i}', (t+.006, -W+.0172, z), (wall-.0122, -.0172, z+.018), inner) for i, z in enumerate((.300, .620))]
    parts += [K.move(K.revolve('plates',
                               [(0, 0), (.055, 0), (.095, .012), (.110, .070), (.104, .072), (.080, .050), (0, .046)],
                               K.material('shoebox_plate', (.88, .88, .86), .35), 40), (.150, -.200, .0184)),
              K.box('snack', (.080, -.300, .3184), (.150, -.150, .420), K.material('shoebox_juice', (.85, .30, .03), .35), .004, 1),
              K.box('snack_blue', (.080, -.145, .3184), (.150, -.060, .400), K.material('shoebox_blue_cap', (.05, .15, .55), .4), .004, 1),
              K.box('red_box', (.100, -.300, .6384), (.240, -.120, .760), K.material('shoebox_deep_red', (.45, .02, .02), .4), .002, 1)]
    parts += [sheet('sheet_white', .095, .311, .036, .313, 'white'),
              K.move(K.revolve('lock', [(0, 0), (.010, 0), (.010, .006), (0, .006)], steel, 24), (-.0002, -.424, .223), (0, -90, 0))]
    # counter, fronts under it
    k = K.box('counter', (cx, right, cz-.038), (wall-.0002, left, cz), stone, .002, 2)
    K.box_uv(k, .9)
    p = K.box('splash', (wall-.0202, right, cz+.0003), (wall-.0002, left, cz+.088), stone, .0015, 1)
    K.box_uv(p, .9)
    parts += [k, p, K.box('low', (cx+.0400, right, ground+.10), (wall-.0002, left-.002, cz-.0383), white),
              K.box('toe', (cx+.09, right, ground+.0002), (cx+.105, left-.002, ground+.0998), black)]
    for i, y in enumerate((1.122, .749, .376, .003, -.370, -.743, -1.116, -1.489, -1.862, -2.235)):
        a, b = y-.370, y
        if a < right:
            break
        parts += [_panel_door(f'drawer_{i}', cx+.0200, a, b, cz-.200, cz-.045, .0195, white),
                  bar(f'drawer_bar_{i}', cx+.0200, cz-.145, (a+b)/2-.050, (a+b)/2+.050, flat=True),
                  _panel_door(f'low_door_{i}', cx+.0200, a, b, ground+.105, cz-.203, .0195, white),
                  bar(f'low_bar_{i}', cx+.0200, a+.035 if i % 2 else b-.035, cz-.350, cz-.240),
                  K.move(K.revolve(f'low_lock_{i}', [(0, 0), (.010, 0), (.010, .005), (0, .005)], steel, 20), (cx+.0198, a+.062, cz-.093), (0, -90, 0))]
    # on the counter
    cream, chrome = K.material('shoebox_cream', (.72, .74, .56), .3), K.material('shoebox_chrome', (.75, .75, .75), .15, .9)
    toaster = [K.box('toaster', (-.095, -.140, .012), (.095, .140, .190), cream, .030, 4), K.box('toaster_front',
                     (-.0990, -.128, .020), (-.0952, .128, .168), chrome, .001, 1), K.box('toaster_foot',
                     (-.105, -.148, .0003), (.105, .148, .0117), black, .004, 1)]+[K.box(f'slot_{j}',
                     (-.070+.050*(j//2)*1.6, -.115+.120*(j % 2), .1902), (-.045+.050*(j//2)*1.6, -.005+.120*(j % 2), .1908),
                     black) for j in range(4)]+[K.box(f'lever_{j}', (-.118, y-.012, .110), (-.0994, y+.012, .122), chrome,
                     .002, 1) for j, y in enumerate((-.06, .06))]
    parts += [K.move(q, (.030, .150, cz), (0, 0, 23)) for q in toaster]
    glass = K.material('shoebox_jar_glass', (.50, .52, .50), .1)
    parts += [K.move(K.revolve('jar',
                               [(0, .0003), (.050, .0003), (.055, .02), (.050, .06), (.088, .10), (.092, .16), (.080, .23), (.060, .24), (0, .24)],
                               glass, 40), (.170, -.420, cz)),
              *[K.move(q, (0, 0, .0003)) for q in _bottle('mayo', .055, -.640, cz, .030, .155,
                       K.material('shoebox_yellow', (.80, .70, .04), .6), K.material('shoebox_juice', (.85, .30, .03), .35),
                       .8)],
              K.box('tub', (.195, -.880, cz+.0003), (.260, -.610, cz+.230), K.material('shoebox_cloudy', (.60, .62, .61), .2), .008, 2),
              K.box('oven', (-.120, .990, cz+.0003), (.260, 1.330, cz+.290), black, .008, 2),
              K.box('oven_bar', (-.150, 1.00, cz+.02), (-.140, 1.01, cz+.28), steel),
              K.move(K.revolve('kettle', [(0, .0003), (.060, .0003), (.065, .03), (.050, .15), (0, .16)],
                               K.material('shoebox_mixer', (.70, .70, .68), .4), 32), (.190, .760, cz))]
    parts += [K.box('fridge', (-.42, 1.40, ground+.0003), (wall-.0002, 2.20, .10), black, .01, 2),
              K.box('fridge_front', (-.50, 1.41, ground+.05), (-.4202, 2.19, .09), steel, .01, 2)]
    # the room
    X, Y, L = -2.7, right-.4, 3.0
    floor = K.box('floor', (X, Y, ground-.06), (wall, L, ground),
                  K.material('candy_floor', rough=.45, image=_planks(K.TEX/'candy_floor.jpg')))
    K.box_uv(floor, 1.1)
    light = K.material('candy_wall', (.80, .80, .73), .9)
    parts += [floor, K.box('wall_back', (wall, Y-.1, ground), (wall+.1, L+.1, h), grey),
              K.box('wall_left', (X, L, ground), (wall, L+.1, h), light),
              K.box('wall_right', (X, Y-.1, ground), (wall, Y-.0002, h), light),
              K.box('wall_far', (X-.1, Y-.1, ground), (X-.0002, L+.1, h), light),
              K.box('ceiling', (X-.1, Y-.1, h+.0002), (wall+.1, L+.1, h+.06), K.material('shoebox_tiles_grey', (.55, .55, .51), .9)),
              K.box('fascia', (.05, right, high+.0003), (wall-.0002, .969, h-.0002), black),
              K.box('room_window', (-1.9, L-.012, -.30), (-.60, L-.0002, .75), K.material('candy_window', (.90, .95, 1.), .4, emit=3.)),
              K.box('room_door', (-2.62, L-.02, ground+.0002), (-2.0, L-.0002, .70), K.material('shoebox_oak_edge', (.62, .42, .22), .5)),
              K.box('red_mat', (-2.2, 1.6, ground+.0002), (-1.6, 2.3, ground+.004), K.material('shoebox_deep_red', (.45, .02, .02), .4))]
    lamp = K.material('candy_lamp', (1., .985, .95), .5, emit=14.)
    parts += [K.box(f'lamp_{i}', (x, y, h-.020), (x+.35, y+.9, h-.0002), lamp) for i, (x, y) in enumerate(((-1.0, -.9), (-1.0, .8), (-2.1, -.1)))]
    # the door that opens, with its sheet
    d = [_panel_door('door', 0, -W, 0, .0003, high, t, white), bar('door_bar', 0, -W+.0369, .0730, .1757),
         sheet('sheet_green', -.281, -.066, .045, .331, 'green')]
    leaf = _merge('door', d)
    return K.cut_up(parts)+[K.move(leaf, (-axis[0], -axis[1], 0))], {'door': K.hinged(leaf, (axis[0], axis[1], 0), (0, radians(110)), 0., (0., 0., -1.))}
