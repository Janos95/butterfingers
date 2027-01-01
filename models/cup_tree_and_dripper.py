"""Things: a chrome cup tree with its cups and the kitchen worktop it stands on. Sizes from the films named in the sims, about 5 %."""
from math import cos, degrees, pi, radians, sin

import numpy as np

from models import kit as K, textures as T

PEGS = tuple((z, a+180*k) for z, a in ((.315, 0.), (.230, -105.), (.147, -35.)) for k in (0, 1))      # height of the rod's axis, azimuth
REACH, ROD, BALL = .076, .0030, .0052                    # an arm's tip from the post's axis, the rod's radius, that of the bead on its tip


@K.model
def chrome_cup_tree(foot=.0750, post=.0100, top=.345):
    """Chrome cup tree for six cups: a heavy round foot, a tube with a ball on top, three level rods straight through it, a bead on each of the six tips."""
    chrome = K.material('blender_chrome', (.72, .71, .70), .16, .95)
    line = [(0, 0), (foot-.002, 0), (foot, .002), (foot, .006), (foot-.003, .009), (.030, .0125), (post+.004, .0140),
            (post, .020)]+[(post, z) for z in np.linspace(.04, top-.012, 24)]
    line += [(.0145*cos(a), top+.0145*sin(a)) for a in np.radians(np.arange(-40, 90, 13))]+[(0, top+.0145)]
    tree = K.revolve('tree', line, chrome, 32)
    for i, z, a in ((i, *PEGS[2*i]) for i in range(3)):
        s = [(-REACH-.0045, 0)]+[(-REACH+BALL*cos(t), BALL*sin(t)) for t in np.radians((150, 120, 90, 60))]
        s += [(-REACH+.0055+k*(2*REACH-.011)/30, ROD) for k in range(31)]
        s += [(-x, r) for x, r in s[4:0:-1]]+[(REACH+.0045, 0)]
        rod = K.revolve(f'rod_{i}', [(r, x) for x, r in s], chrome, 14)
        K.join(tree, K.move(K.move(rod, rot=(0, 90, 0)), (0, 0, z), (0, 0, a)))
    tree.name = 'tree'
    return [tree]


def _maggi(path):
    """Yellow below, a red band above with a blue and white word on it; u goes round the cup, v up."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (1536, 512), (222, 205, 92))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 60, 1536, 215), fill=(196, 22, 40))
    d.rectangle((0, 0, 1536, 60), fill=(232, 230, 226))
    for x in range(0, 1536, 24):
        d.polygon([(x, 215), (x+12, 236), (x+24, 215)], fill=(196, 22, 40))
    d.rounded_rectangle((330, 245, 520, 300), 16, fill=(40, 60, 150))
    d.rounded_rectangle((1010, 245, 1200, 300), 16, fill=(40, 60, 150))
    im.save(path)
    return path


@K.model
def hanging_cup(kind='white', r=.0400, base=.0400, height=.0950, wall=.0042, reach=.0350, strap=.0125, thick=.0085):
    """A cup on z = 0, its handle towards +x: a flat strap whose opening is reach-thick wide. base: radius of its foot. kind: white, big (white too), blue (dark, a bare pale foot), yellow (red band)."""
    m = K.material(f'blender_{kind}',
                   *{'white': ((.88, .88, .87), .2), 'big': ((.86, .86, .87), .2), 'blue': ((.035, .075, .22), .16)}.get(kind, ((.9, .9, .9), .25)),
                   **(dict(image=_maggi(K.TEX/'blender_yellow.png')) if kind == 'yellow' else {}))
    pale = K.material('blender_pale', (.86, .85, .82), .3)
    out = lambda z: base+(r-base)*(z/height)**.8         # a little fuller than a cone
    up = [(out(z), z) for z in (*np.linspace(.0070, height-.0370, 7), *np.arange(height-.0320, height-.0015, .0050))]
    line = [(0, .0015), (base-.012, .0015), (base-.0095, 0), (base-.0035, 0),
            (base-.0006, .0025)]+up+[(r-.0002, height-.0014), (r-.0012, height), (r-wall+.0012, height),
            (r-wall+.0002, height-.0014)]
    line += [(x-wall, z) for x, z in up[::-1] if z > .012]+[(out(.012)-wall-.004, .0075), (0, .0065)]
    cup = K.revolve('cup', line, m, 64)
    if kind == 'yellow':
        uv = cup.data.uv_layers['UVMap'].data
        for l in cup.data.loops:
            p = cup.data.vertices[l.vertex_index].co
            uv[l.index].uv = (uv[l.index].uv[0], min(max(p.z/height, .01), .99))
        K.paint(cup, pale, lambda c, n: c.xy.length < out(c.z)-.0012 or c.z < .0026)
    if kind == 'blue':
        K.paint(cup, pale, lambda c, n: c.z < .0026)
    high, low, e = height*.83, height*.21, reach-thick/2
    a, b = out(high), out(low)
    ear = K.smooth([(a-.0018, 0, high), (a+e*.50, 0, high+.0012), (a+e*.88, 0, high-.0060), (a+e, 0, high-.0200),
                    (a+e*.96, 0, (high+low)/2-.003), (b+e*.80, 0, low+.0120), (b+e*.45, 0, low+.0020),
                    (b-.0018, 0, low-.0010)], 4)
    ring = [(strap/2*abs(cos(t))**.7*np.sign(cos(t)), thick/2*abs(sin(t))**.9*np.sign(sin(t))) for t in 2*pi*np.arange(16)/16]
    K.join(cup, K.sweep('ear', ear, ring, pale if kind == 'yellow' else m, up=(0, 1, 0)))
    cup.name = 'cup'
    return [cup]


def _slate(path):
    n = 1024
    return T._save(path, T._mix([.030, .030, .036], [.060, .058, .066], T._noise(n, n, (160, 160), 7))[..., :3])


@K.model
def black_worktop(back=.22, front=-.40, left=-1.25, right=1.05, under=.50, deep=.33, ground=-.91, high=1.35):
    """Black worktop (its top at z = 0) and black wall behind it, white gloss cupboards over it (`under` over the worktop, `deep`), white units under it, a socket, floor and one side wall."""
    slate, white = K.material('blender_slate', rough=.38, image=_slate(K.TEX/'blender_slate.jpg')), K.material('blender_gloss', (.86, .84, .83), .12)
    steel, wall = K.material('blender_bar', (.62, .61, .60), .3, .9), K.material('blender_wall', (.80, .78, .75), .8)
    floor = K.material('blender_floor', (.42, .36, .31), .6)
    parts = [K.box_uv(K.box('worktop', (left, front, -.040), (right, back, 0), slate, .003, 2), .5),
             K.box_uv(K.box('splash', (left, back, -.04), (right, back+.012, under), slate), .5),
             K.box('wall', (left-1., back+.0121, ground), (right+1., back+.10, high+.35), wall),
             K.box('floor', (left-1., front-2.2, ground-.05), (right+1., back+.10, ground-.0001), floor),
             K.box('plinth', (left, front+.09, ground), (right, back, ground+.10), slate)]
    lamp, paint = K.material('blender_lamp', (1., .93, .84), .5, emit=11.), K.material('blender_ceiling', (.86, .84, .81), .8)
    parts += [K.box('ceiling', (left-1., front-2.2, high+.3501), (right+1., back+.10, high+.42), paint),
              K.box('far_wall', (left-1., front-2.3, ground), (right+1., front-2.2001, high+.35), wall)]
    parts += [K.box(f'lamp_{k}', (x-.28, -1.45, high+.318), (x+.28, -.85, high+.35), lamp) for k, x in enumerate((-.75, .65))]
    x = left
    w = (right-left)/5
    for i in range(5):
        parts.append(K.box(f'unit_{i}', (x+.0015+i*w, front+.025, ground+.1001), (x+(i+1)*w-.0015, back, -.0401), white, .002, 1))
        parts.append(K.box(f'cupboard_{i}', (x+.0015+i*w, back-deep, under+.0001), (x+(i+1)*w-.0015, back+.012, high), white, .002, 1))
        s = 1 if i % 2 else -1
        u = x+(i+.5)*w+s*(w/2-.045)
        for name, y, z0, z1 in (('hang', back-deep-.030, under+.035, under+.30), ('low', front-.005, -.36, -.09)):
            bar = K.move(K.revolve(f'bar_{name}{i}', [(0, z0), (.006, z0), (.006, z1), (0, z1)], steel, 16), (u, y, 0))
            for k, z in enumerate((z0+.03, z1-.03)):
                K.join(bar, K.box('pin', (u-.004, y, z-.004), (u+.004, y+.0315, z+.004), steel))
            parts.append(bar)
    sx, sz = .47, .26
    parts.append(K.box('socket', (sx-.073, back-.008, sz-.043), (sx+.073, back-.0001, sz+.043), K.material('blender_socket', (.85, .85, .84), .35), .003, 2))
    for k in (-1, 1):
        parts.append(K.box(f'plug_{k}', (sx+k*.036-.022, back-.045, sz-.030), (sx+k*.036+.022, back-.0081, sz+.020),
                           K.material('blender_plug', (.03, .03, .03), .4), .006, 2))
    return K.cut_up(parts)


@K.model
def blender_foot():
    """White foot of a blender without its jug: a squarish body that gets narrower upwards, a collar with a dark drive in it, a grey knob in front (-y)."""
    white, grey = K.material('blender_abs', (.86, .86, .85), .3), K.material('blender_grey', (.42, .43, .45), .4)
    dark = K.material('blender_dark', (.06, .06, .065), .5)
    rows = [[(x*s, y*s, z) for x, y in K.rounded_rect((-.078, -.082), (.078, .082), .028, 6)] for z, s in ((0, .97),
            (.006, 1.), (.050, 1.), (.110, .88), (.140, .80), (.146, .76))]
    body = K.loft('blender', rows, white)
    collar = K.revolve('collar', [(.047, .140), (.054, .140), (.054, .185), (.052, .187), (.049, .187), (.047, .185)], white, 40)
    for k in (0, 120, 240):
        K.cut(collar, K.move(K.box('gap', (.03, -.011, .168), (.07, .011, .20), white), rot=(0, 0, k)))
    knob = K.move(K.revolve('knob', [(0, 0), (.021, 0), (.020, .016), (.018, .018), (0, .018)], grey, 32), (0, -.0815, .040), (90, 0, 0))
    return [body, collar, K.revolve('drive', [(0, .1461), (.024, .1461), (.022, .158), (.010, .160), (0, .160)], dark, 24), knob]





CONE = (.0100, .0020, .0580)                             # the dripper inside: radius of the hole, its height over the jug's rim, radius at the top; 60 degrees


@K.model
def dripper(rgb=(.23, .23, .24), clear=.80):
    """A plastic cone dripper (60 degrees, 116 mm, one round hole, 24 curved ribs, a flange like a flower). z = 0: the rim of what it stands on; a skirt below it goes 10 mm into the neck."""
    m = K.material(f'blender_smoke_{clear}', rgb, .12, clear=clear)
    r0, z0, r1 = CONE
    t = np.tan(radians(30))
    z1 = z0+(r1-r0)/t
    w = .0025/cos(radians(30))
    s = np.linspace(0, 1, 9)
    line = [(r0+(r1-r0)*k, z0+(z1-z0)*k) for k in s]+[(r1+.0004, z1+.0012), (r1+.0030, z1+.0012), (r1+.0034, z1-.0010), (r1+.0030, z1-.0045)]
    line += [(r0+(r1-r0)*k+w, z0+(z1-z0)*k) for k in s[::-1] if .16 < k < .93]+[(.0275, .0030), (.0490-.004, .0030),
            (.0490-.004, .0002), (.0295, .0002), (.0290, -.0100), (.0268, -.0100), (.0268, .0001), (r0, .0001)]
    body = K.revolve('dripper', line, m, 96)
    a = np.radians(np.arange(0, 360, 5))
    r = .0465+.0030*np.abs(np.sin(4*a))**.6
    petals = [(x*cos(b), x*sin(b)) for x, b in zip(r, a)]
    inner = [(.0440*cos(b), .0440*sin(b)) for b in a]
    K.join(body, K.boolean(K.extrude('petals', petals, .0002, .0034, m), K.extrude('hole', inner, -.01, .01, m)))
    for i in range(24):
        k = np.linspace(.04 if i % 2 == 0 else .30, .93, 12)
        b = 2*pi*i/24+radians(55)*(1-k)
        rib = [((r0+(r1-r0)*q-.0002)*cos(c), (r0+(r1-r0)*q-.0002)*sin(c), z0+(z1-z0)*q) for q, c in zip(k, b)]
        K.join(body, K.sweep(f'rib_{i}', rib, [(.0007, -.0014), (.0007, .0014), (-.0007, .0014), (-.0007, -.0014)], m, up=(0, 0, 1)))
    grip = K.smooth([(-.0465, 0, .0017), (-.0600, 0, .0030), (-.0720, 0, .0120), (-.0735, 0, .0260), (-.0660, 0, .0360),
                     (-.0530, 0, .0390), (-.0325, 0, .0390)], 4)
    K.join(body, K.sweep('grip', grip, [(.0045*cos(q), .0022*sin(q)) for q in 2*pi*np.arange(10)/10], m, up=(0, 1, 0)))
    body.name = 'dripper'
    return [body]


@K.model
def small_jug(high=.095, r=.0440, neck=.0325):
    """A small clear glass jug, wall 2.2 mm, with a brown band round its neck. Its rim is at z = high."""
    g, wood = K.material('blender_glass', (.93, .95, .95), .05, clear=.96), K.material('blender_band', (.33, .19, .11), .6)
    out = [(r-.004, 0), (r-.0008, .0012), (r, .0060), (r, .0480), (r-.0015, .0580), (neck+.0045, .0680),
           (neck+.0020, .0740), (neck+.0020, .0900), (neck+.0022, high-.0006), (neck+.0012, high)]
    into = [(neck, high-.0006), (neck-.0002, .0900), (neck-.0002, .0740), (neck+.0023, .0670), (r-.0037, .0572),
            (r-.0022, .0480), (r-.0022, .0065), (r-.0045, .0034)]
    jug = K.revolve('jug', [(0, .0010), (r-.007, .0010)]+out+into+[(0, .0034)], g, 64)
    K.join(jug, K.revolve('band', [(neck+.0018, .0745), (neck+.0045, .0745), (neck+.0045, .0885), (neck+.0018, .0885)], wood, 64))
    jug.name = 'jug'
    return [jug]


def _marble(path):
    n = 1024
    return T._save(path, T._mix([.80, .72, .60], [.93, .90, .85], T._noise(n, n, (6, 6), 11))[..., :3])


@K.model
def coffee_table(x0=-.60, x1=.85, y0=-.30, y1=.62):
    """A table top that looks like pale marble, a grey wall behind it, a lamp above."""
    top = K.box('table', (x0, y0, -.03), (x1, y1, 0), K.material('blender_marble', (1, 1, 1), .22, image=_marble(K.TEX/'blender_marble.png')), .002)
    K.box_uv(top, 1.4)
    wall, lamp = K.material('blender_wall', (.66, .65, .70), .9), K.material('blender_tube', (1, .98, .95), .5, emit=9)
    parts = [top, K.box('wall', (x0-.6, y1+.002, -.03), (x1+.6, y1+.03, 1.5), wall),
             K.box('front_wall', (x0-.6, -2.4, -.8), (x1+.6, -2.37, 1.5), wall),
             K.box('ceiling', (x0-.6, -2.37, 1.5), (x1+.6, y1+.03, 1.53), wall)]
    parts.append(K.box('floor', (x0-.6, -2.37, -.83), (x1+.6, y1+.03, -.80), K.material('blender_grey_floor', (.38, .39, .40), .7)))
    return parts+[K.box(f'lamp_{i}', (x-.10, -.9, 1.47), (x+.10, .3, 1.498), lamp) for i, x in enumerate((-.35, .55))]


@K.model
def flat_soap():
    """A flat clear bottle of orange washing-up liquid with a pale label and a pink cap; full, so its liquid is its body."""
    m, label = K.material('flat_soap', (.93, .55, .36), .15), K.material('blender_label', (.78, .86, .90), .5)
    cap = K.material('blender_pink', (.93, .52, .55), .4)
    loops = [[(a*cos(q), b*sin(q), z) for q in 2*pi*np.arange(36)/36] for a, b, z in ((.034, .021, 0), (.037, .024, .004),
            (.038, .025, .05), (.036, .023, .10), (.028, .019, .135), (.014, .013, .160), (.012, .012, .172))]
    b = K.loft('soap', loops, m)
    K.paint(b, label, lambda c, n: .03 < c.z < .125 and abs(c.x) < .026)
    K.join(b, K.revolve('cap', [(0, .1715), (.014, .1715), (.0135, .186), (.008, .190), (.007, .207), (0, .207)], cap, 24))
    b.name = 'soap'
    return [b]


@K.model
def dark_grinder():
    """A dark grinder with a waist and a red top."""
    m, red = K.material('blender_dark', (.10, .09, .085), .25), K.material('blender_red', (.62, .13, .11), .35)
    b = K.revolve('grinder', [(0, 0), (.038, 0), (.040, .003), (.040, .040), (.033, .085), (.031, .110), (.034, .125), (.036, .140), (.036, .165), (.030, .172), (0, .173)], m, 48)
    K.paint(b, red, lambda c, n: c.z > .118)
    return [b]


@K.model
def dark_tote():
    """A canvas shopping bag, full, a dark flowered strip at its foot."""
    m, dark = K.material('blender_canvas', (.78, .72, .62), .95), K.material('blender_flowers', (.10, .11, .16), .9)
    b = K.loft('tote', [K.rounded_rect((-a, -d), (a, d), .03, 6) and [(x, y, z) for x, y in K.rounded_rect((-a, -d), (a, d), .03, 6)] for a, d, z in ((.14, .075, 0), (.145, .08, .01), (.148, .082, .07), (.150, .080, .16), (.150, .070, .27), (.149, .066, .28))], m)
    K.paint(b, dark, lambda c, n: .01 < c.z < .07)
    return [b]


CHESS = dict(king=(.0110, .066), queen=(.0105, .060), bishop=(.0095, .050), knight=(.0100, .045), rook=(.0095, .038), pawn=(.0085, .033))      # radius of the foot, height


def _turned(kind):
    """Outline (r, z) of a turned wooden piece, in m, from the axis below to the axis on top."""
    r, h = CHESS[kind]
    k = r/.010
    foot = [(0, 0), (r-.0006, 0), (r, .0006), (r, .0032), (r-.0008, .0042), (r-.0012, .0058), (r-.0030, .0078), (r-.0042*k, .0100)]
    ball = lambda q, z, a0, a1, n=6: [(q*cos(a), z+q*sin(a)) for a in np.radians(np.linspace(a0, a1, n))]
    if kind == 'pawn':
        return foot+[(.0036, .0150), (.0032, .0190), (.0056, .0198), (.0056, .0212), (.0034, .0220)]+ball(.0050, h-.0050, -45, 80)+[(0, h)]
    if kind == 'rook':
        return foot+[(.0050, .0150), (.0046, .0235), (.0064, .0245), (.0064, .0262), (.0056, .0270), (.0064, .0295),
                     (.0068, .0310), (.0068, h), (.0044, h), (.0042, h-.0030), (0, h-.0030)]
    if kind == 'bishop':
        return foot+[(.0048, .0160), (.0036, .0290), (.0062, .0302), (.0062, .0318), (.0040, .0328), (.0052, .0370),
                     (.0050, .0405), (.0034, .0450), (.0018, .0472)]+ball(.0018, h-.0018, -40, 80, 4)+[(0, h)]
    if kind == 'queen':
        return foot+[(.0054, .0170), (.0042, .0370), (.0070, .0384), (.0070, .0404), (.0046, .0416), (.0056, .0480),
                     (.0070, .0535), (.0062, .0548), (.0030, .0556)]+ball(.0022, h-.0022, -40, 80, 4)+[(0, h)]
    return foot+[(.0058, .0180), (.0046, .0395), (.0074, .0410), (.0074, .0432), (.0048, .0444), (.0060, .0510),
                 (.0070, .0560), (.0058, .0578), (.0024, .0586), (.0022, .0600), (0, .0600)]  # king, his cross apart


def _chess(kind, m, n=28):
    if kind == 'knight':
        ob = K.revolve('piece',
                       [(0, 0), (.0094, 0), (.0100, .0006), (.0100, .0032), (.0092, .0042), (.0088, .0058), (.0072, .0078), (.0062, .0100), (0, .0100)],
                       m, n)
        head = [(-.0058, .0095), (.0056, .0095), (.0050, .0160), (.0022, .0215), (.0060, .0235), (.0098, .0225),
                (.0112, .0255), (.0090, .0310), (.0060, .0365), (.0030, .0410), (.0012, .0450), (-.0012, .0420),
                (-.0050, .0370), (-.0078, .0290), (-.0080, .0200)]
        K.join(ob, K.extrude('head', head, -.0042, .0042, m, .0016, 2, axes='xzy'))
        return ob
    ob = K.revolve('piece', _turned(kind), m, n)
    if kind == 'king':
        K.join(ob, K.box('cross', (-.0010, -.0010, .0595), (.0010, .0010, .0660), m, .0003, 1))
        K.join(ob,
               K.box('beam', (-.0028, -.0009, .0620), (.0028, .0009, .0640), m, .0003, 1))
    return ob


@K.model
def dark_chess_piece(kind='pawn'):
    """A dark turned wooden chess piece of a small folding set (squares of 32 mm), its foot at z = 0."""
    ob = _chess(kind, K.material('blender_walnut', (.17, .085, .045), .3))
    ob.name = 'piece'
    return [ob]


def _squares(path):
    """The board's top, its frame with it: maple and walnut veneer."""
    from PIL import Image
    n = 1200
    a = T._noise(n, n, (90, 4), 5)
    b = T._noise(n, n, (80, 5), 9)
    im = T._mix([.20, .13, .10], [.34, .24, .19],
                           a)[..., :3]
    light = T._mix([.70, .62, .53], [.82, .75, .66], b)[..., :3]
    s = n*.032/.300
    o = n*.022/.300
    for i in range(8):
        for j in range(8):
            if (i+j) % 2 == 0:                           # the right corner in front is light
                x0, x1, y0, y1 = (round(v) for v in (o+(7-i)*s, o+(8-i)*s, n-o-(j+1)*s, n-o-j*s))
                im[y0:y1, x0:x1] = light[y0:y1, x0:x1]
    k = round(n*.0012/.300)
    e = [round(o)-3*k, round(n-o)+3*k]
    for v in e:
        im[v-k:v+k, e[0]:e[1]] = (.70, .62, .53)
        im[e[0]:e[1], v-k:v+k] = (.70, .62, .53)
    im[n//2-k:n//2+k] *= .35                             # the fold
    return T._save(path, im)


@K.model
def back_row_board(high=.022):
    """A folding chess board of 30 cm, open, with the sixteen light pieces standing on their squares at the far side. Middle of its underside at 0."""
    top = K.material('blender_squares', (1, 1, 1), .35, image=_squares(K.TEX/'blender_squares.png'))
    side, m = K.material('blender_frame', (.42, .31, .25), .5), K.material('blender_maple', (.86, .78, .66), .35)
    b = K.box('board', (-.15, -.15, 0), (.15, .15, high), side, .0012, 2)
    K.paint(b, top, lambda c, q: c.z > high-1e-4 and q.z > .9)
    uv = (b.data.uv_layers.active or b.data.uv_layers.new(name='UVMap')).data
    for l in b.data.loops:
        p = b.data.vertices[l.vertex_index].co
        uv[l.index].uv = (p.x/.3+.5, p.y/.3+.5)
    parts = [b, K.box('clasp', (-.006, -.1530, .009), (.006, -.1495, .017), K.material('blender_brass', (.70, .55, .28), .3, .9), .0006, 1)]
    for i, kind in enumerate(('rook', 'knight', 'bishop', 'king', 'queen', 'bishop', 'knight', 'rook')):
        for row, k in ((3.5, kind), (2.5, 'pawn')):
            parts.append(K.move(_chess(k, m, 20), ((i-3.5)*.032, row*.032, high), (0, 0, 90)))
            parts[-1].name = f'light_{i}_{k}'
    return parts


def _beech(path):
    n = 1024
    return T._save(path, T._mix([.70, .54, .36], [.80, .66, .47], T._noise(n, n, (70, 3), 13))[..., :3])


@K.model
def pale_booth(x0=-.62, x1=.62, y0=-.45, y1=.42):
    """The table of the recording booth: pale beech, dark rails round it, three white walls and lamps above."""
    top = K.box('table', (x0, y0, -.03), (x1, y1, 0), K.material('blender_beech', (1, 1, 1), .45, image=_beech(K.TEX/'blender_beech.png')), .001)
    K.box_uv(top, 1.2)
    wall, rail = K.material('pale_booth', (.74, .73, .74), .9), K.material('blender_rail', (.04, .045, .045), .5)
    lamp = K.material('blender_tube', (1, .98, .95), .5, emit=9)
    parts = [top,
             K.box('floor', (x0-.6, -2.37, -.78), (x1+.6, y1+.05, -.75), K.material('blender_grey_floor', (.38, .39, .40), .7)),
             K.box('back_rail', (x0-.03, y1+.001, -.03), (x1+.03, y1+.03, .03), rail, .002),
             K.box('back_wall', (x0-.6, y1+.031, -.75), (x1+.6, y1+.05, 1.5), wall),
             K.box('front_wall', (x0-.6, -2.4, -.8), (x1+.6, -2.37, 1.5), wall),
             K.box('ceiling', (x0-.6, -2.37, 1.5), (x1+.6, y1+.05, 1.53), wall)]
    return K.cut_up(parts, .3)+[K.box(f'lamp_{i}', (x-.10, -.9, 1.47), (x+.10, .3, 1.498), lamp) for i, x in enumerate((-.35, .55))]


def _hex(af, z):
    r = af/2/cos(pi/6)
    return [(r*cos(a), r*sin(a), z) for a in np.radians(np.arange(0, 360, 60))]


@K.model
def cap_screw(d=.004, pitch=.0007, length=.012, key=.00314):
    """M4 cap screw, 7 mm head with a 3 mm hexagon socket. z = 0: under the head; the shank runs towards +z, the head towards -z."""
    from models.metric_thread import metric_stud
    zinc = K.material('blender_zinc', (.66, .66, .65), .26, .8)
    shank = metric_stud(d, pitch, length)
    head = K.revolve('head', [(0, 0), (.0033, 0), (.0035, -.0002), (.0035, -.0036), (.0032, -.0040), (0, -.0040)], zinc, 24)
    K.cut(head, K.loft('socket', [_hex(key, -.0016), _hex(key, -.00375), _hex(key+.0005, -.0041)], zinc))
    for o in shank:
        o.data.materials[0] = zinc
    return [*shank, head]


@K.model
def power_driver():
    """A slim cordless screwdriver, held: tip of its 3 mm hexagon bit at z = 0, case above. The bit turns on a hinge of the case (the motor is given in the scene)."""
    black, steel = K.material('blender_case', (.045, .047, .052), .5), K.material('blender_bit', (.42, .42, .43), .3, .8)
    ring = K.material('blender_red_ring', (.55, .06, .05), .5)
    case = K.revolve('case', [(0, .0420), (.0060, .0420), (.0066, .0430), (.0072, .0580), (.0130, .0680),
                              (.0140, .0700)]+[(.0140, z) for z in np.arange(.0740, .1290, .0050)]+[(.0140, .1300),
                              (.0125, .1320), (0, .1320)], black, 36)
    K.paint(case, ring, lambda c, n: .0590 < c.z < .0685)
    bit = K.loft('bit', [_hex(.0026, 0), _hex(.0030, .0003), _hex(.0030, .0419)], steel)
    return [case, bit], dict(bit=dict(joint='hinge', axis=[0., 0., 1.], limits=[-100., 100.], q0=0.))


@K.model
def tapped_bar(thick=.034):
    """The black bar of the screw rig on its plank: a round pocket at the origin for a threaded insert (the insert is another object), four more inserts only to look at. z = 0: the bar's top."""
    black, pine = K.material('blender_anodised', (.030, .032, .036), .38), K.material('blender_pine', (.80, .68, .47), .6)
    steel = K.material('blender_insert', (.60, .60, .58), .25, .85)
    bar = K.box('bar', (-.025, -.075, -thick), (.025, .060, 0), black, .0008, 2)
    K.cut(bar, K.revolve('pocket', [(0, -.0125), (.0042, -.0125), (.0042, .002), (0, .002)], black, 16))
    parts = [bar, K.box('plank', (-.026, -.230, -thick-.008), (.026, .190, -thick-.0002), pine, .0008, 1)]
    for i, (x, y) in enumerate(((0, -.040), (0, .038), (-.017, -.066), (.017, -.066))):
        K.cut(bar, K.move(K.revolve('hole', [(0, -.010), (.0042, -.010), (.0042, .002), (0, .002)], black, 24), (x, y, 0)))
        parts.append(K.move(K.revolve(f'insert_{i}', [(.0019, -.0095), (.0041, -.0095), (.0041, -.0003), (.0019, -.0003)], steel, 24), (x, y, 0)))
    return parts


@K.model
def orange_plate(long=.048, deep=.024, thick=.0045, bore=.0048):
    """A loose orange plastic plate with a hole for an M4 screw in its middle (4.8 mm, coarse series). z = 0: its underside."""
    m = K.material('blender_orange_plastic', (.93, .47, .10), .45)
    p = K.box('plate', (-long/2, -deep/2, 0), (long/2, deep/2, thick), m, .0004, 2)
    return [K.cut(p, K.revolve('bore', [(0, -.001), (bore/2, -.001), (bore/2, thick+.001), (0, thick+.001)], m, 16))]


@K.model
def dark_workbench(x0=-.60, x1=.60, y0=-.42, y1=.42):
    """A black bench with fine scratches, a white foam pad on it, a dark case behind, a grey wall, lamps above."""
    top = K.box('table', (x0, y0, -.03), (x1, y1, 0), K.material('blender_black_top', (.045, .043, .042), .35), .001)
    wall, lamp = K.material('blender_room', (.50, .49, .49), .9), K.material('blender_tube', (1, .98, .95), .5, emit=9)
    foam = K.material('blender_foam_pad', (.90, .91, .90), .95)
    pad = K.move(K.box('pad', (-.055, -.045, .0001), (.055, .045, .012), foam, .002, 1), (-.115, -.055, 0), (0, 0, -32))
    case = K.box('case', (-.30, .26, .0001), (.30, .40, .16), K.material('blender_tool_case', (.055, .06, .065), .6), .008, 2)
    parts = [top,
             K.box('floor', (x0-.6, -2.37, -.78), (x1+.6, y1+.35, -.75), K.material('blender_grey_floor', (.38, .39, .40), .7)),
             K.box('wall', (x0-.6, y1+.35, -.75), (x1+.6, y1+.37, 1.5), wall),
             K.box('front_wall', (x0-.6, -2.4, -.75), (x1+.6, -2.37, 1.5), wall), K.box('ceiling', (x0-.6, -2.37, 1.5), (x1+.6, y1+.37, 1.53), wall)]
    return K.cut_up(parts, .3)+[pad, case]+[K.box(f'lamp_{i}', (x-.10, -.9, 1.47), (x+.10, .3, 1.498), lamp) for i, x in enumerate((-.35, .55))]


@K.model
def loose_washer(hole=.0084, wide=.016, t=.0016):
    return [K.revolve('washer', [(hole/2, 0), (wide/2, 0), (wide/2, t), (hole/2, t)], K.material('blender_plated', (.70, .70, .69), .28, .85), 16)]


@K.model
def shelf_bin():
    """A clear plastic shelf bin, 279 wide, 276 deep, 127 high, open in front above a lip of 45 mm. z = 0: its floor inside; the back towards +y."""
    m = K.material('blender_cloudy_plastic', (.86, .88, .90), .35, clear=.80)
    a, b, w, lo, hi = .1370, .1360, .0024, -.0030, .1240
    side = [(-b, lo), (b, lo), (b, hi), (-b+.055, hi), (-b, .045)]
    wall = lambda n, x0, x1: K.loft(n, [[(x, y, z) for y, z in side] for x in (x0, x1)], m)
    parts = [K.box('floor', (-a, -b, lo), (a, b, 0), m), K.box('back', (-a, b-w, .0002), (a, b, hi), m),
             K.box('lip', (-a, -b, .0002), (a, -b+w, .045), m), wall('left', -a-w, -a-.0002), wall('right', a+.0002, a+w)]
    return parts+[K.box('rim_l', (-a-w-.006, -b+.055, hi+.0001), (-a, b, hi+.003), m),
                  K.box('rim_r', (a, -b+.055, hi+.0001), (a+w+.006, b, hi+.003), m),
                  K.box('rim_b', (-a+.0002, b-w, hi+.0001), (a-.0002, b, hi+.003), m)]


@K.model
def louvred_panel():
    """A dark steel panel with rows of louvres on a foot, z = 0 is the floor of the bin that hangs before the origin; carpet 1.05 m below."""
    m, grey = K.material('blender_panel', (.20, .20, .205), .55), K.material('blender_foot', (.33, .33, .34), .5)
    parts = [K.box('sheet', (-.70, .1450, -1.0), (.30, .1530, .85), m), K.box('foot', (-.70, -.10, -1.049), (.30, .40, -1.0), grey, .004, 1)]
    for i in range(16):
        for j in range(22):
            x, z = -.66+.060*i, -.56+.056*j
            parts.append(K.box(f'l{i}_{j}', (x-.021, .1385, z), (x+.021, .1449, z+.014), m))
    return parts


@K.model
def workshop():
    """Dark carpet, pale walls, lamps."""
    wall, lamp = K.material('blender_shop_wall', (.74, .73, .71), .9), K.material('blender_shop_lamp', (1, .98, .95), .5, emit=11)
    parts = [K.box('carpet', (-2.2, -2.6, -1.08), (2.2, 1.8, -1.05), K.material('blender_carpet', (.13, .135, .15), .95)),
             K.box('ceiling', (-2.2, -2.6, 1.6), (2.2, 1.8, 1.63), wall)]
    parts += [K.box('w0', (-2.23, -2.6, -1.05), (-2.2, 1.8, 1.6), wall),
              K.box('w1', (2.2, -2.6, -1.05), (2.23, 1.8, 1.6), wall),
              K.box('w2', (-2.2, 1.8, -1.05), (2.2, 1.83, 1.6), wall),
              K.box('w3', (-2.2, -2.63, -1.05), (2.2, -2.6, 1.6), wall)]
    return K.cut_up(parts, .5)+[K.box(f'lamp_{i}', (x-.12, y-.6, 1.57), (x+.12, y+.6, 1.598), lamp) for i, (x, y) in enumerate(((-.9, -.9), (.7, -.9)))]


@K.model
def bin_tools():
    """What lies in the lower bin: an orange spirit level and two screwdrivers; z = 0: the bin's floor."""
    o, k = K.material('blender_level', (.90, .33, .06), .5), K.material('blender_grip', (.05, .05, .055), .5)
    s = K.material('blender_blade', (.6, .6, .6), .3, .8)
    drv = lambda n, x, y, a: [K.move(p, (x, y, .012),
            (0, 90, a)) for p in (K.revolve(n+'g', [(0, 0), (.011, 0), (.012, .02), (.010, .09), (0, .09)], k, 14),
            K.revolve(n+'b', [(0, .0901), (.003, .0901), (.003, .17), (0, .17)], s, 10))]
    return [K.box('level', (-.115, .06, .0002), (.115, .084, .045), o, .002, 1), *drv('a', -.09, -.03, 12), *drv('b', -.08, -.09, -6)]


def _cup(hx, y0, y1, c):
    """Outline of the rear half of the tray, seen from above: rear corners cut off by c."""
    return [(-hx, y0), (hx, y0), (hx, y1-c), (hx-c, y1), (-hx+c, y1), (-hx, y1-c)]


@K.model
def pixie_tray():
    """Drip tray of a small capsule machine, 184 long: a round front with a steel grille (towards -y, 110 wide, 26 high) and behind it the open black pan (100 wide, 24 high) for the capsule container.
    Origin: middle of the edge between them, below."""
    black, steel = K.material('blender_pixie_black', (.035, .035, .038), .32), K.material('blender_grille', (.72, .72, .71), .28, .85)
    dark = K.material('blender_slot', (.02, .02, .022), .7)
    arc = lambda r, y: [(r*cos(a), y+(r*.92)*sin(a)) for a in np.radians(np.linspace(180, 360, 25))]
    front = K.loft('front', [[(x, y, z) for x, y in [*arc(.0550-i, -.049), (.0550-i, 0), (-.0550+i, 0)]] for i, z in ((.002, 0),
            (0, .002), (0, .0244), (.0006, .0250))], black)
    pan = K.loft('pan', [[(x, y, z) for x, y in _cup(.0500, .0002, .0840, .009)] for z in (0, .0240)], black)
    K.cut(pan, K.loft('hollow', [[(x, y, z) for x, y in _cup(.0480, .0012, .0820, .0085)] for z in (.0025, .0300)], black))
    grille = K.loft('grille', [[(x, y, z) for x, y in [*arc(.0515, -.049), (.0515, -.001), (-.0515, -.001)]] for z in (.0251, .0262)], steel)
    parts = [front, pan, grille, K.box('slot_m', (-.0045, -.088, .0263), (.0045, -.012, .0265), dark)]
    for i in range(-6, 7):                               # the bars run across
        y = -.049+.0068*i
        for s in (-1, 1):
            w = .0485 if y > -.049 else float(np.sqrt(max(0, 1-((y+.049)/.0455)**2)))*.0485
            if w > .016:
                parts.append(K.box(f'slot_{i}_{s}', (min(s*.009, s*w), y-.0019, .0263), (max(s*.009, s*w), y+.0019, .0265), dark))
    return parts


@K.model
def capsule_bin():
    """Its clear container for used capsules: 95 high in front (towards -y), 48 behind, walls 2.4 mm, rear corners cut off, an oval hole in the floor. Origin: middle of the front wall's outside, below."""
    m = K.material('blender_clear_plastic', (.93, .94, .95), .12, clear=.93)
    b = K.loft('bin', [[(x, y, z) for x, y in _cup(.0472, 0, .0792, .0088)] for z in (0, .0950)], m)
    K.cut(b, K.loft('hollow', [[(x, y, z) for x, y in _cup(.0448, .0024, .0768, .0078)] for z in (.0024, .10)], m))
    K.cut(b, K.loft('slope',
                    [[(x, y, z) for y, z in ((.024, .10), (.024, .0951), (.0300, .0930), (.0560, .0480), (.09, .0480), (.09, .10))] for x in (-.06, .06)],
                    m))
    return [K.cut(b, K.loft('drain', [[(x, y+.040, z) for x, y in K.rounded_rect((-.014, -.0055), (.014, .0055), .0054, 5)] for z in (-.002, .006)], m))]


@K.model
def pixie():
    """The machine: two ribbed side panels, the bay between them for the tray (103 wide, 107 high, 86 deep), above it the round body with the spout and a chrome handle, water tank behind. Origin: middle of the bay's
    mouth, on the table; the bay runs towards +y."""
    black, matt = K.material('blender_pixie_black', (.035, .035, .038), .32), K.material('blender_pixie_matt', (.05, .05, .054), .5)
    chrome, tank = K.material('blender_chrome', (.80, .80, .81), .12, .95), K.material('blender_tank', (.10, .10, .11), .2)
    parts = []
    for s in (-1, 1):
        x = sorted((s*.0515, s*.0560))
        parts.append(K.box(f'side{s}', (x[0], 0, 0), (x[1], .235, .150), black))
        parts += [K.box(f'rib{s}_{i}', (min(s*.0561, s*.0578), .012, .012+.0095*i), (max(s*.0561, s*.0578), .226, .017+.0095*i), matt) for i in range(14)]
    parts += [K.box('back', (-.0514, .0862, 0), (.0514, .235, .1499), matt), K.box('roof', (-.0514, .0002, .1070), (.0514, .0860, .1499), matt)]
    lay = lambda ob, y, z: K.move(ob, (0, y, z), (-90, 0, 0))                                                   # a turned thing, laid along +y
    parts += [lay(K.revolve('body', [(0, 0), (.049, 0), (.052, .004), (.052, .232), (.049, .236), (0, .236)], black, 40), -.004, .2030),
              K.box('neck', (-.045, .004, .1501), (.045, .230, .165), matt),
              lay(K.revolve('head', [(0, 0), (.026, 0), (.031, .005), (.031, .0338), (0, .0338)], black, 32), -.038, .2030),
              K.revolve('spout', [(0, .148), (.009, .148), (.011, .1715), (0, .1715)], black, 20)]
    parts[-1] = K.move(parts[-1], (0, -.020, 0))
    ring = [(.057*cos(a), .010-.075*max(0, sin(a)), .213+.0*sin(a)) for a in np.radians(np.linspace(0, 180, 25))]
    parts.append(K.sweep('handle', [(.057, .060, .200), *ring, (-.057, .060, .200)],
                         [(.0035*cos(a), .0035*sin(a)) for a in np.radians(np.arange(0, 360, 45))], chrome, up=(0, 0, 1)))
    return parts+[K.loft('tank', [[(x, y, z) for x, y in [(.050, .2362),
                                    *[(.050*cos(a), .262+.055*sin(a)) for a in np.radians(np.linspace(0, 180, 17))],
                                    (-.050, .2362)]] for z in (.020, .215)], tank)]


@K.model
def takeaway_cup(rgb=(.70, .30, .24)):
    """A paper cup of coffee, 80 across, 94 high."""
    p, w = K.material(f'blender_cup_{int(100*rgb[0])}', rgb, .7), K.material('blender_cup_white', (.90, .89, .87), .6)
    c = K.material('blender_coffee', (.36, .20, .08), .3)
    a = K.revolve('cup', [(0, 0), (.0280, 0), (.0390, .0920), (.0400, .0935), (.0392, .0945), (.0378, .0935), (.0275, .0030), (0, .0030)], p, 36)
    K.paint(a, w, lambda q, n: q.z > .0905 or n.x*q.x+n.y*q.y < 0)
    return [a, K.revolve('coffee', [(0, .0032), (.0270, .0032), (.0312, .0400), (0, .0400)], c, 32)]


@K.model
def capsule_box():
    """Open cardboard box with a row of capsules."""
    card, white = K.material('blender_card', (.50, .36, .25), .85), K.material('blender_card_in', (.86, .85, .82), .8)
    parts = [K.box('low', (-.115, -.035, 0), (.115, .035, .034), card, .0008, 1),
             K.box('tray', (-.112, -.032, .0341), (.112, .032, .0355), white),
             K.move(K.box('lid', (-.115, 0, 0), (.115, .0015, .075), white), (0, .0352, .001), (-14, 0, 0))]
    for i, rgb in enumerate(((.03, .03, .03), (.55, .24, .14), (.04, .04, .05), (.45, .14, .10), (.10, .24, .16))):
        parts.append(K.move(K.revolve(f'cap_{i}',
                                      [(0, 0), (.0185, 0), (.0185, .001), (.0150, .0022), (.0125, .0190), (.006, .0240), (0, .0250)],
                                      K.material(f'blender_cap_{i}', rgb, .3, .7), 24), (-.084+.042*i, .012, .0356)))
    return parts


@K.model
def capsule_table(r=.52):
    """A pale round office table over dark carpet, pale walls, lamps."""
    top = K.revolve('top', [(0, -.026), (r-.004, -.026), (r, -.020), (r, -.003), (r-.002, 0), (0, 0)],
                    K.material('blender_table_grey', (.70, .69, .67), .45), 72)
    wall, lamp = K.material('blender_office_wall', (.72, .71, .68), .9), K.material('blender_office_lamp', (1, .98, .95), .5, emit=10)
    room = [K.box('carpet', (-1.9, -1.9, -.78), (1.9, 1.7, -.75), K.material('blender_carpet', (.13, .135, .15), .95)),
            K.box('ceiling', (-1.9, -1.9, 1.75), (1.9, 1.7, 1.78), wall),
            K.box('w0', (-1.93, -1.9, -.75), (-1.9, 1.7, 1.75), wall),
            K.box('w1', (1.9, -1.9, -.75), (1.93, 1.7, 1.75), wall),
            K.box('w2', (-1.9, 1.7, -.75), (1.9, 1.73, 1.75), wall), K.box('w3', (-1.9, -1.93, -.75), (1.9, -1.9, 1.75), wall)]
    return K.cut_up(room, .5)+[top, K.revolve('leg',
            [(0, -.749), (.22, -.749), (.22, -.735), (.035, -.720), (.035, -.0261), (0, -.0261)],
            K.material('blender_table_leg', (.45, .45, .46), .4, .6), 32)]+[K.box(f'lamp_{i}', (x-.12, y-.5, 1.72),
            (x+.12, y+.5, 1.748), lamp) for i, (x, y) in enumerate(((-.7, -.4), (.7, -.4)))]


@K.model
def used_capsule():
    """One used aluminium capsule, blue, 37 across its rim, 28 high, standing on the rim (z = 0)."""
    blue = K.material('blender_cap_blue', (.03, .16, .42), .3, .75)
    return [K.revolve('capsule', [(0, 0), (.0185, 0), (.0185, .0010), (.0150, .0020), (.0128, .0215), (.0065, .0270), (0, .0280)], blue, 28)]


@K.model
def waste_bin(rim=(.38, .27), foot=(.30, .20), high=.38):
    """Waste bin with a purple bag in it, its edge turned over the rim. Origin: middle of the rim's upper edge; the bin hangs below. The bag is a firm lining."""
    bag, grey = K.material('blender_bag_purple', (.20, .15, .45), .38), K.material('blender_bin_grey', (.30, .30, .31), .6)
    ring = lambda k, z, c=.045: [(x, y,
                                  z) for x, y in K.rounded_rect((-(foot[0]+(rim[0]-foot[0])*(1+z/high))/2-k, -(foot[1]+(rim[1]-foot[1])*(1+z/high))/2-k),
                                  ((foot[0]+(rim[0]-foot[0])*(1+z/high))/2+k, (foot[1]+(rim[1]-foot[1])*(1+z/high))/2+k), c,
                                  6)]
    body = K.loft('bag', [ring(0, -high+.0002), ring(0, 0)], bag)
    K.cut(body, K.loft('hollow', [ring(-.005, -high+.012), ring(-.005, .01)], bag))
    fold = K.loft('fold', [ring(.004, -.060), ring(.004, -.002)], bag)
    K.cut(fold, K.loft('fold_in', [ring(.0003, -.07), ring(.0003, .01)], bag))
    outer = K.loft('outer', [ring(.0026, -high+.0002), ring(.0026, -.0605)], grey)
    K.cut(outer,
                   K.loft('outer_in', [ring(.0003, -high-.01), ring(.0003, -.05)], grey))
    return [body, fold, outer]


@K.model
def scale():
    """Flat kitchen scale lying on its glass (z = 0), its back up: 180 along x, 125 along y, 16.5 high, four feet of 2.5 on the back. At x = +35 the open battery bay with three AAA cells in it (fixed there). The bay's cover
    (scale_cover) sits with its origin at (.035, 0, .0165): two tabs go under the edge at +x, a sprung nose catches under the edge at -x."""
    glass, body = K.material('blender_scale_glass', (.018, .018, .021), .08), K.material('blender_scale_back', (.085, .085, .09), .42)
    dark, copper = K.material('blender_scale_foot', (.03, .03, .032), .8), K.material('blender_cell_copper', (.72, .42, .22), .28, .85)
    zinc = K.material('blender_cell_zinc', (.75, .75, .74), .3, .9)
    black, white = K.material('blender_cell_black', (.045, .045, .05), .3, .3), K.material('blender_scale_print', (.75, .75, .76), .5)
    mark = K.material('blender_scale_mark', (.02, .02, .022), .7)
    top = K.extrude('glass', K.rounded_rect((-.090, -.0625), (.090, .0625), .009, 8), 0, .0035, glass, .0006, 2)
    B, X = .0165, .035
    back = K.loft('back', [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), r, 8)] for z, a, b, r in ((.0036, .0886, .0611, .0085),
            (.0130, .0886, .0611, .0085), (.0155, .0878, .0603, .0078), (B, .0868, .0593, .0070))], body)
    for lo, hi in (((X-.0193, -.0246, .0040), (X+.0193, .0246, .03)), ((X-.0193, -.0263, B-.0015), (X+.0193, .0263, .03)),
                   ((X-.0214, -.0066, B-.0062), (X-.0190, .0066, B-.0020)),
                   ((X+.0190, .0109, .0060), (X+.0222, .0205, B-.0016)),
                   ((X+.0190, -.0205, .0060), (X+.0222, -.0109, B-.0016))):
        K.cut(back, K.box('void', lo, hi, body))
    parts = [top, back]
    for i, (x, y) in enumerate(((-.0715, -.0445), (.0715, -.0445), (.0715, .0445), (-.0715, .0445))):
        parts.append(K.move(K.revolve(f'foot_{i}', [(0, B+.0001), (.0072, B+.0001), (.0072, B+.0020), (.0066, B+.0025), (0, B+.0025)], dark, 24), (x, y, 0)))
    for i in range(3):                                   # cells of 44.5 x 10.4, every other one the other way round
        s = 1 if i % 2 else -1
        for n, prof, m in (('neg', [(0, -.0222), (.0050, -.0222), (.0052, -.0218), (.0052, .0085), (0, .0085)], black),
                           ('pos', [(0, .00855), (.0052, .00855), (.0052, .0208), (.0048, .0212), (0, .0212)], copper),
                           ('tip', [(0, .02125), (.0019, .02125), (.0019, .0223), (0, .0223)], zinc)):
            parts.append(K.move(K.revolve(f'cell_{n}{i}', prof, m, 24), (X-.0106+.0106*i, 0, .0093), (-90*s, 0, 0)))
    parts += [K.box('hang_a', (.0690, -.004, B+.00005), (.0705, .004, B+.0002), mark),
              K.box('hang_b', (.0706, -.0075, B+.00005), (.0745, -.0060, B+.0002), mark)]
    parts += [K.extrude('notch', [(X-.0215-.0085*sin(a), .0085*cos(a)) for a in np.radians(np.linspace(180, 0, 13))], B+.00005, B+.0002, mark)]
    # the glass side: a ring round the middle of the pan and two signs, let in: the glass lies on its plane alone
    for i, (x, y, r, w) in enumerate(((.028, 0, .0445, .0005), (-.066, -.040, .0048, .0004), (-.066, .040, .0048, .0004))):
        ring = lambda n, z0, z1, e, m: K.move(K.revolve(n, [(r-w-e, z0), (r+w+e, z0), (r+w+e, z1), (r-w-e, z1)], m, 48), (x, y, 0))
        K.cut(top, ring('groove', -.001, .0003, .00002, glass))
        parts.append(ring(f'print_{i}', .00006, .00028, 0, white))
    return parts


@K.model
def scale_cover():
    """Battery cover of scale, 38 x 52, plate 1.5 thick. Origin: middle of its outer face, z up; it hangs 3.6 mm below. Two tabs at +x, a sprung latch with a nose at -x."""
    m, white = K.material('blender_scale_back', (.085, .085, .09), .42), K.material('blender_scale_print', (.75, .75, .76), .5)
    p = K.box('cover', (-.0190, -.0260, -.0015), (.0190, .0260, 0), m, .0002, 1)
    for s in (-1, 1):
        K.join(p, K.box('tab', (.0175, s*.0157-.0040, -.0029), (.0212, s*.0157+.0040, -.0018), m))
        K.join(p,
               K.box('web', (.0174, s*.0157-.0040, -.0032), (.0187, s*.0157+.0040, -.0014), m))
        K.join(p, K.box('rib', (-.0187, s*.0145-.0070, -.0036), (-.0170, s*.0145+.0070, -.0014), m))
    p.name = 'cover'
    latch = K.extrude('latch',
                      [(-.0188, -.0036), (-.0170, -.0036), (-.0170, -.0017), (-.0188, -.0017), (-.0188, -.0022), (-.0201, -.0022), (-.0201, -.0026)],
                      -.0050, .0050, m, axes='xzy')
    return [p, latch], dict(latch=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .0012]))


@K.model
def wood_counter(back=.36, front=-.20, left=-.95, right=.95, under=.62, deep=.30, ground=-.91, high=1.40):
    """Oiled wooden worktop (its top at z = 0) along x, grey splashback, pale cupboards over it, white units with steel handles under it, floor, walls, lamps."""
    wood, white = K.material('blender_oiled_wood', rough=.42, image=T.wood(K.TEX/'blender_wood.jpg')), K.material('blender_gloss', (.86, .84, .83), .12)
    steel, wall = K.material('blender_bar', (.62, .61, .60), .3, .9), K.material('blender_wall', (.80, .78, .75), .8)
    floor = K.material('blender_floor', (.42, .36, .31), .6)
    lamp, pale = K.material('blender_lamp', (1., .93, .84), .5, emit=11.), K.material('blender_pale_door', (.80, .74, .66), .5)
    grey = K.material('blender_splash', (.55, .56, .60), .4)
    parts = [K.box_uv(K.box('worktop', (left, front, -.030), (right, back, 0), wood, .0015, 2), .6),
             K.box('splash', (left, back, -.03), (right, back+.012, under), grey),
             K.box('wall', (left-.8, back+.0121, ground), (right+.8, back+.10, high+.35), wall),
             K.box('floor', (left-.8, front-2.0, ground-.05), (right+.8, back+.10, ground-.0001), floor),
             K.box('plinth', (left, front+.09, ground), (right, back, ground+.10), grey),
             K.box('ceiling', (left-.8, front-2.0, high+.3501), (right+.8, back+.10, high+.42), wall),
             K.box('far_wall', (left-.8, front-2.1, ground), (right+.8, front-2.0001, high+.35), wall)]
    parts += [K.box(f'lamp_{k}', (x-.28, -1.20, high+.318), (x+.28, -.60, high+.35), lamp) for k, x in enumerate((-.60, .60))]
    w = (right-left)/4
    for i in range(4):
        parts += [K.box(f'unit_{i}', (left+.0015+i*w, front+.015, ground+.1001), (left+(i+1)*w-.0015, back, -.0301), white, .002, 1),
                  K.box(f'cupboard_{i}', (left+.0015+i*w, back-deep, under+.0001), (left+(i+1)*w-.0015, back+.012, high), pale, .002, 1)]
        u = left+(i+.5)*w
        parts.append(K.box(f'handle_{i}', (u-.075, front-.012, -.115), (u+.075, front-.004, -.103), steel, .002, 1))
        parts += [K.box(f'post_{i}{s}', (u+s*.070-.004, front-.0039, -.113), (u+s*.070+.004, front+.0149, -.105), steel) for s in (-1, 1)]
    return K.cut_up(parts)


def _dense(lo, hi, r, step=.0055, n=5, along=None):
    """Rounded rectangle whose straight sides have points too (the jaws' faces need them). along: only the sides along x (0) or y (1)."""
    P = K.rounded_rect(lo, hi, r, n)
    out = []
    for a, b in zip(P, P[1:]+P[:1]):
        k = max(1, round(float(np.hypot(b[0]-a[0],
                                        b[1]-a[1]))/step)) if along is None or abs(b[1-along]-a[1-along]) < 1e-7 else 1
        out += [(a[0]+(b[0]-a[0])*i/k, a[1]+(b[1]-a[1])*i/k) for i in range(k)]
    return out


ACTION = dict(high=.0710, floor=.0680, hole=(.0024, .0020), card=(-.0080, -.0120), axis=(0, -.0380, .0355))      # camera on its side: rim, floor under the door, battery and card (x, y), hole of its two fingers


@K.model
def small_action_camera():
    """Small action camera (71 x 55 x 34, lens 5.6 proud) standing on its side: x = towards the scene (lens), -y = its under side with the two mounting fingers, z up = its side door. Origin: middle of the body, below.
    Under the door: the battery's hole (13.8 x 34.4), beside it the slot for a micro SD card. Joints: door (hinge at +y), card (push-push: in the slot, it stands 1.8 mm higher until it has clicked), contacts (springs under the battery)."""
    m, soft = K.material('blender_cam_body', (.050, .052, .056), .55), K.material('blender_cam_rubber', (.075, .078, .083), .8)
    dark, glass = K.material('blender_cam_dark', (.022, .022, .024), .5), K.material('blender_cam_glass', (.010, .010, .013), .06)
    steel, white = K.material('blender_cam_steel', (.72, .66, .45), .3, .9), K.material('blender_cam_print', (.70, .70, .71), .5)
    top, fl, (hx, hy), (cx, cy), (_, ay, az) = ACTION['high'], ACTION['floor'], ACTION['hole'], ACTION['card'], ACTION['axis']
    ring = lambda z, e: [(x, y, z) for x, y in _dense((-.0142+e, -.0275+e), (.0142-e, .0275-e), .0050-e*.5, .009, 3, 1)]
    b = K.loft('camera', [ring(0, .0012), ring(.0012, 0)]+[ring(z, 0) for z in (.0480, .0535, .0590, .0645, top-.0010)]+[ring(top, .0008)], m)
    K.join(b, K.loft('lens', [[(x, y, z) for y, z in K.rounded_rect((-.0135+e, .0050+e), (.0155-e, .0340-e), .0045, 5)] for x, e in ((.0130, 0),
            (.0190, 0), (.0198, .0008))], m))
    for s in (-1, 1):                                    # the two fingers, folded out
        z0, z1 = az+min(s*.0016, s*.0046), az+max(s*.0016, s*.0046)
        out = [(.0072*cos(a), ay+.0072*sin(a)) for a in np.radians(np.linspace(180, 360, 17))]+[(.0072, -.0270), (-.0072, -.0270)]
        k = .0004
        small = [(x*(1-k/.0072), y+(k if y < ay else 0)) for x, y in out]
        f = K.loft('finger', [[(x, y, z) for x, y in o] for z, o in ((z0, small), (z0+k, out), (z1-k, out), (z1, small))], m)
        K.cut(f, K.move(K.revolve('bore', [(0, z0-.001), (.00265, z0-.001), (.00265, z1+.001), (0, z1+.001)], m, 24), (0, ay, 0)))
        K.join(b, f)
    K.cut(b, K.loft('recess', [[(x, y, z) for x, y in K.rounded_rect((-.0120, -.0220), (.0120, .0220), .0030, 5)] for z in (fl, .08)], m))
    K.cut(b, K.box('hole', (hx-.00692, hy-.01722, .0266), (hx+.00692, hy+.01722, .08), m))
    K.cut(b,
          K.box('lip', (hx, hy-.0121, fl-.0022), (.0113, hy+.0121, .08), m))
    w, t = .00565, .00055                                # the card's slot, its mouth .4 mm chamfered
    K.cut(b, K.box('slot', (cx-t, cy-w, .0500), (cx+t, cy+w, .08), m))
    K.cut(b, K.loft('mouth',
                    [[(cx-t-e, cy-w-e, z), (cx+t+e, cy-w-e, z), (cx+t+e, cy+w+e, z), (cx-t-e, cy+w+e, z)] for z, e in ((fl-.0004, 0), (fl+.0001, .0005))],
                    m))
    b.name = 'camera'
    parts = [b, K.loft('glass', [[(x, y, z) for y, z in K.rounded_rect((-.0112, .0073), (.0132, .0317), .003, 5)] for x in (.0197, .0200)], glass),
             K.loft('front', [[(x, y, z) for y, z in K.rounded_rect((-.0120, .0420), (.0150, .0650), .002, 4)] for x in (.0141, .01445)], glass),
             K.loft('back', [[(x, y, z) for y, z in K.rounded_rect((-.0210, .0050), (.0210, .0660), .002, 4)] for x in (-.01445, -.0141)], glass),
             K.revolve('eye', [(0, .0201), (.0072, .0201), (.0078, .0204), (.0095, .0204), (.0095, .0199), (0, .0199)], dark, 32)]
    parts[-1] = K.move(K.move(parts[-1], rot=(0, 90, 0)), (0, .0010, .0195))
    parts += [K.box(f'mark{i}', (.0141, -.0215+.0*i, .0445+.0042*i), (.0143, -.0165, .0480+.0042*i), white) for i in range(4)]
    c = _micro_card()
    K.move(c, (cx, cy, .0538))
    c.name = 'card'
    pads = K.box('contacts', (hx-.0045, hy-.0100, .0268), (hx+.0045, hy+.0100, .0278), steel)
    Y, Z = .0272, .0718                                  # the door, drawn shut; then its origin goes to the hinge
    d = K.loft('door',
               [[(x, y, z) for x, y in _dense((-.0138+e, -.0270+e), (.0138-e, .0270-e), .0048-e*.5)] for z, e in ((.0711, 0), (.0728, 0), (.0737, .0009))],
               soft)
    plug = K.loft('plug', [[(x, y, z) for x, y in K.rounded_rect((-.0116+e, -.0216+e), (.0116-e, .0216-e), .0028, 4)] for z, e in ((.0686, .0006),
            (.0692, 0), (.0714, 0))], soft)
    K.cut(plug, K.box('room', (-.0100, cy-.0070, .06), (cx+.0014, cy+.0070, .0709), soft))
    K.join(d, plug)
    K.join(d,
          K.box('latch', (-.0060, -.0282, .0714), (.0060, -.0265, .0728), soft, .0003, 1))
    d.name = 'door'
    K.move(d, (0, -Y, -Z))
    d.location = (0, Y, Z)
    return [*parts, c, pads, d], dict(door=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., 2.452], q0=2.45),
            card=dict(joint='slide', axis=[0., 0., 1.], limits=[-.0005, .0018], q0=.0018),
            contacts=dict(joint='slide', axis=[0., 0., 1.], limits=[0., .0012], q0=.0012))


@K.model
def action_battery():
    """Its battery: black block 12.8 x 33.4 x 38, a blue cap of 2.2 on it that stands out 1.8 on one side (+x). Origin: middle below (contacts), z up = the cap."""
    black, blue = K.material('blender_batt', (.035, .035, .038), .45), K.material('blender_batt_cap', (.02, .33, .62), .45)
    gold, white = K.material('blender_cam_steel', (.72, .66, .45), .3, .9), K.material('blender_cam_print', (.70, .70, .71), .5)
    ring = lambda z, e: [(x, y, z) for x, y in _dense((-.0064+e, -.0167+e), (.0064-e, .0167-e), .0012-e*.5, .0050, 1, 0)]
    b = K.loft('battery', [ring(0, .0006), ring(.0006, 0)]+[ring(z, 0) for z in (.0230, .0280, .0330, .0380)], black)
    c = K.loft('cap', [ring(.0380, 0), ring(.0397, 0), ring(.0402, .0005)], blue)
    K.join(c, K.loft('lip', [[(x, y,
            z) for x, y in K.rounded_rect((.0040, -.0115+e), (.0082-e, .0115-e), .0008, 3)] for z, e in ((.0380, 0), (.0397,
            0), (.0402, .0005))], blue))
    K.join(b, c)
    b.name = 'battery'
    return [b, K.box('strip', (-.0030, -.0060, -.00004), (.0030, .0060, .0001), gold),
            K.box('label', (.00632, -.0120, .0100), (.00645, .0120, .0210), white),
            K.box('pull', (-.0040, -.0145, .04015), (.0040, -.0060, .04028), K.material('blender_batt_pull', (.01, .20, .42), .5))]


def _micro_card():
    """micro SD card 11 x 15 x .9, z up = the end one holds. Origin: middle, below."""
    black, red = K.material('blender_sd', (.03, .03, .032), .5), K.material('blender_sd_red', (.62, .06, .05), .5)
    box = lambda n, z, m: K.loft(n, [[(-.00045+e, -.0055+e, h), (.00045-e, -.0055+e, h), (.00045-e, .0055-e, h), (-.00045+e, .0055-e, h)] for h, e in z], m)
    b = box('card', ((0, .0002), (.0003, 0), (.0070, 0)), black)
    K.join(b,
            box('red', ((.0070, 0), (.0110, 0), (.0148, 0), (.0150, .0001)), red))
    b.name = 'card'
    return b


@K.model
def float_grip():
    """Yellow floating hand grip for an action camera, lying along -y: three prongs of 3 mm (3.2 between them) round a hole along z, a steel nut under the lowest. Origin: middle of the hole."""
    y, steel = K.material('blender_float', (.92, .60, .02), .4), K.material('blender_nut', (.70, .70, .70), .25, .9)
    black = K.material('blender_strap', (.03, .03, .03), .8)
    line = [(0, -.1520)]+[(.0170*cos(a), -.1350+.0170*sin(a)) for a in np.radians(np.linspace(-80, 0, 9))]+[(.0170,
             z) for z in np.linspace(-.118, -.042, 4)]+[(.0165, -.0330), (.0145, -.0260), (.0115, -.0205), (.0085,
             -.0175), (0, -.0175)]
    g = K.move(K.revolve('grip', line, y, 24), rot=(-90, 0, 0))
    K.join(g, K.box('neck', (-.0070, -.0230, -.0078), (.0070, -.0075, .0078), y))
    for i in (-1, 0, 1):
        z0, z1, k = .0063*i-.0015, .0063*i+.0015, .0004
        out = [(.0074*cos(a), .0074*sin(a)) for a in np.radians(np.linspace(0, 180, 17))]+[(-.0074, -.0120),
                (.0074, -.0120)]
        small = [(u*(1-k/.0074), v-(k if v > 0 else 0)) for u, v in out]
        f = K.loft('prong', [[(u, v, z) for u, v in o] for z, o in ((z0, small), (z0+k, out), (z1-k, out), (z1, small))], y)
        K.join(g, f)
    K.cut(g, K.revolve('bore', [(0, -.009), (.00265, -.009), (.00265, .0074), (.0031, .0081), (0, .0081)], y, 24))
    g.name = 'grip'
    nut = K.revolve('nut', [(.00265, -.0078), (.0045, -.0078), (.0045, -.0110), (.0030, -.0130), (.00265, -.0130)], steel, 6)
    return [g, nut]


@K.model
def mount_screw():
    """Black thumb screw for it: shank 4.9 thick and 18 long towards -z, a round shoulder, a flat lever 18 x 5 to turn it by. Origin: under the shoulder."""
    m = K.material('blender_thumb', (.045, .045, .048), .5)
    steel = K.material('blender_shank', (.55, .55, .56), .3, .85)
    s = K.revolve('screw', [(0, -.0180), (.0017, -.0180), (.00245, -.0171), (.00245, -.012), (.00245, -.006), (.00245, 0),
                            (.0058, 0), (.0062, .0004), (.0062, .0085), (.0050, .0095), (0, .0095)], m, 24)
    K.join(s, K.loft('lever', [[(x, y, z) for x, y in _dense((-.0025+e, -.0090+e), (.0025-e, .0090-e), .0012-e*.4, .0065, 3)] for z, e in ((.0085, 0),
            (.0130, 0), (.0180, 0), (.0225, 0), (.0230, .0005))], m))
    s.name = 'screw'
    return [s]


@K.model
def grip_bed(high=.0355, y0=-.0215, y1=-.1523):
    """The foam half of a black case in which the grip lies: a round trough, a wall at its far end. Origin: on the table under the grip's hole."""
    foam = K.material('blender_foam', (.045, .045, .048), .95)
    b = K.box('bed', (-.040, y1-.012, 0), (.040, y0, .0280), foam, .002, 2)
    K.cut(b, K.move(K.revolve('trough', [(0, -.1540), (.01715, -.1540), (.01715, 0), (0, 0)], foam, 48), (0, 0, high), (-90, 0, 0)))
    K.join(b, K.box('end', (-.040, y1-.012, .010), (.040, y1, .0420), foam, .001, 1))
    b.name = 'bed'
    return [b]


@K.model
def camera_tray():
    """White moulded tray 120 x 70 x 22 with a pit in which the thumb screw stands, a round and a long hollow. Origin: the pit, on the table."""
    w = K.material('blender_tray', (.86, .86, .84), .5)
    t = K.loft('tray',
               [[(x, y, z) for x, y in K.rounded_rect((-.030-e, -.050-e), (.040+e, .070+e), .010, 6)] for z, e in ((0, .002), (.0205, 0), (.0220, -.0015))],
               w)
    K.cut(t, K.revolve('pit', [(0, .0020), (.0027, .0020), (.0027, .0215), (.0034, .0222), (0, .0222)], w, 24))
    K.cut(t,
          K.box('hollow', (-.018, .018, .006), (.028, .058, .03), w, .003, 2))
    t.name = 'tray'
    return [t]


@K.model
def brown_lab_bench():
    """Brown bench top (z = 0) with an aluminium rail at the back, an open black zip case with papers, a red box, wall and floor."""
    brown, alu = K.material('blender_bench', (.27, .15, .085), .55), K.material('blender_alu', (.62, .63, .65), .35, .85)
    black, paper = K.material('blender_case', (.035, .035, .038), .85), K.material('blender_paper', (.84, .84, .82), .7)
    red, wall = K.material('blender_red', (.62, .05, .05), .5), K.material('blender_lab_wall', (.70, .71, .72), .8)
    floor, lamp = K.material('blender_lab_floor', (.34, .33, .32), .7), K.material('blender_lamp', (1., .93, .84), .5, emit=11.)
    P = [K.box('top', (-.70, -.42, -.030), (.70, .50, 0), brown, .002, 2),
         K.box('rail', (-.70, .40, .0002), (.70, .43, .030), alu, .002, 2),
         K.box('case', (-.32, .13, .0002), (-.02, .33, .060), black, .010, 3),
         K.box('lid', (-.32, .335, .0002), (-.02, .375, .200), black, .010, 3),
         K.box('zip', (-.318, .3345, .060), (-.022, .3352, .0625), red),
         K.box('leaf', (-.25, .16, .0601), (-.11, .27, .0615), paper),
         K.box('leaf2', (-.21, .19, .0616), (-.09, .29, .0626), paper),
         K.box('carton', (.22, .20, .0002), (.36, .34, .13), red, .002, 1),
         K.box('legs', (-.66, -.36, -.75), (.66, .46, -.0302), wall),
         K.box('floor', (-2.2, -2.2, -.80), (2.2, 1.4, -.7501), floor),
         K.box('wall', (-2.2, 1.2, -.75), (2.2, 1.3, 1.6), wall), K.box('left', (-2.3, -2.2, -.75), (-2.2, 1.3, 1.6), wall),
         K.box('right', (2.2, -2.2, -.75), (2.3, 1.3, 1.6), wall)]
    return P+[K.box(f'lamp{i}', (x-.35, y-.12, 1.58), (x+.35, y+.12, 1.60), lamp) for i, (x, y) in enumerate(((-.6, -.5), (.6, -.5), (0, .4)))]


# A knob lock for a door. Every part has its axis along z, z = 0 at the door's inner face, +z towards the person, +x towards the door's free edge.
LOCK = dict(hole=.0270, back=.0600, thick=.0350, post=.0165, deep=-.0175, tail=(.0095, .0107), lips=(.0118, .0127), seat=.0140)


@K.model
def orange_lock_door():
    """Piece of an orange door (220 x 300 x 35) with the round hole for a knob lock, 60 mm from its free edge (+x). The outer half of the lock is on: cover and knob behind, two bolts of 5 mm through the hole, their tips 12 mm out in front.
    Joint: latch (slide, inwards), its tail with a cross head in the middle of the hole."""
    paint_, inner = K.material('blender_door', (.62, .235, .045), .30), K.material('blender_door_wood', (.55, .36, .18), .8)
    steel, brass = K.material('blender_brushed', (.56, .55, .52), .32, .9), K.material('blender_brass', (.62, .47, .20), .30, .9)
    L = LOCK
    b = K.box('board', (-.1600, -.1500, -L['thick']), (L['back'], .1500, 0), paint_, .0012, 2)
    K.cut(b, K.revolve('hole', [(0, -.05), (L['hole'], -.05), (L['hole'], .01), (0, .01)], inner, 32))
    K.cut(b,
          K.move(K.revolve('bore', [(0, 0), (.0118, 0), (.0118, .05), (0, .05)], inner, 24), (.015, 0, L['deep']), (0, 90, 0)))
    K.cut(b, K.box('rebate', (.0574, -.0290, L['deep']-.0128), (.07, .0290, L['deep']+.0128), inner))
    b.name = 'board'
    tube = K.move(K.revolve('tube', [(.0070, 0), (.0114, 0), (.0114, .0290), (.0070, .0290)], steel, 24), (.0286, 0, L['deep']), (0, 90, 0))
    face = K.box('face', (.0576, -.0285, L['deep']-.0125), (.0600, .0285, L['deep']+.0125), steel, .0004, 1)
    K.cut(face,
                 K.box('window', (.05, -.0085, L['deep']-.0068), (.07, .0085, L['deep']+.0068), steel))
    parts = [b, tube, face]
    out = K.revolve('outside', [(0, -.0352), (.0340, -.0352), (.0350, -.0362), (.0350, -.0400), (.0200, -.0480),
                                (.0150, -.0490), (.0150, -.0640), (.0190, -.0690), (.0255, -.0790), (.0262, -.0880),
                                (.0235, -.0990), (.0150, -.1060), (0, -.1080)], steel, 40)
    parts.append(out)
    for s in (-1, 1):
        parts.append(K.move(K.revolve(f'bolt{s}', [(0, -.0353), (.0025, -.0353), (.0025, .0105), (.0014, .0120), (0, .0120)], brass, 10),
                            (0, s*L['post'], 0)))
    a, c = L['tail']
    d = L['deep']
    t = K.box('latch', (a, -.0065, d-.0040), (c, .0065, d+.0040), steel, .0002, 1)
    K.join(t,
              K.box('stem', (c-.0003, -.0022, d-.0030), (.0580, .0022, d+.0030), steel))
    K.join(t, K.loft('nose', [[(x, -.0080, d-.0063), (x, .0080, d-.0063), (x, .0080, z),
                               (x, -.0080, z)] for x, z in ((.0560, d+.0063), (.0605, d+.0063),
                               (.0705, d-.0045))], steel))
    t.name = 'latch'
    return [*parts, t], dict(latch=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .0115], q0=0.))


@K.model
def lock_body():
    """The body of the lock (46 mm across, 32 long) on its far end: a slot right through for the latch's tail, on the +x side the hook that takes the tail's cross head; two holes for the bolts; in front the shaft with two flats and a window.
    Joints: shaft (turns), hook (slides inwards, geared to the shaft)."""
    zinc, brass = K.material('blender_zinc', (.60, .59, .55), .38, .85), K.material('blender_brass', (.62, .47, .20), .30, .9)
    steel = K.material('blender_brushed', (.56, .55, .52), .32, .9)
    L = LOCK
    b = K.revolve('body', [(0, -.0345), (.0224, -.0345), (.0224, -.0020), (.0115, -.0020), (.0115, .0094), (.0109, .0100), (0, .0100)], brass, 16)
    K.cut(b, K.box('slot', (-.03, -.0105, -.04), (.03, .0105, -.0085), zinc))
    for s in (-1, 1):
        K.cut(b, K.move(K.revolve('h', [(0, -.04), (.0052, -.04), (.0036, -.0325), (.0036, .001), (0, .001)], zinc, 8), (0, s*L['post'], 0)))
    b.name = 'body'
    a = K.revolve('shaft', [(0, .0102), (.0080, .0102), (.0080, .0545), (.0066, .0560), (0, .0560)], steel, 16)
    for s in (-1, 1): K.cut(a, K.box('flat', (-.02, min(s*.0065, s*.02), .0145), (.02, max(s*.0065, s*.02), .06), steel))
    K.cut(a, K.box('window', (-.02, -.0030, .0402), (.02, .0030, .0450), steel))
    K.cut(a,
          K.move(K.revolve('deep', [(0, .0480), (.0035, .0480), (.0035, .06), (0, .06)], steel, 8)))
    a.name = 'shaft'
    x0, x1 = L['lips']
    h = K.box('hook', (.0035, -.0098, -.0325), (.0055, .0098, -.0100), zinc)
    for s in (-1, 1):
        q = lambda p, r: (min(s*p, s*r), max(s*p, s*r))
        u, v = q(.0080, .0098)
        K.join(h, K.box('arm', (.0054, u, -.0325), (x1, v, -.0100), zinc))
        lip = [[(x, s*p, z) for x, p in ((x0+e, .0031+e), (x1-e*.3, .0031+e), (x1-e*.3, .0081), (x0+e, .0081))][::s] for z, e in ((-.0325, .0006),
                (-.0313, 0), (-.0100, 0))]
        K.join(h, K.loft('lip', lip, zinc))
    h.name = 'hook'
    return [b, a, h], dict(shaft=dict(joint='hinge', axis=[0., 0., 1.], limits=[0., .9], q0=0.),
            hook=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .0105], q0=0.))


@K.model
def lock_plate():
    """Round brass plate (64 mm) with a rim behind, a middle hole of 25 and two of 6.8 for the bolts, +-16.5 mm on y."""
    brass = K.material('blender_brass', (.62, .47, .20), .30, .9)
    p = K.revolve('plate',
                  [(.0300, .0010), (.0316, .0010), (.0320, .0014), (.0320, .0060), (.0315, .0065), (.0124, .0065), (.0124, .0045), (.0300, .0045)],
                  brass, 30)
    for s in (-1, 1):
        K.cut(p, K.move(K.revolve('h', [(0, 0), (.0039, 0), (.0039, .0045), (.0034, .0054), (.0034, .01), (0, .01)], brass, 10), (0, s*LOCK['post'], 0)))
    for a in (0, 120, 240): K.join(p, K.move(K.box('foot', (.0301, -.0035, 0), (.0314, .0035, .0020), brass), rot=(0, 0, a)))
    p.name = 'plate'
    return [p]


@K.model
def lock_cover():
    """Brushed steel cover (72 mm, 14 high) that goes over the plate, a hole of 19 for the shaft."""
    steel = K.material('blender_brushed', (.56, .55, .52), .32, .9)
    c = K.revolve('cover', [(.0345, 0), (.0355, 0), (.0360, .0005), (.0360, .0080), (.0350, .0092), (.0220, .0136),
                            (.0190, .0140), (.0095, .0140), (.0095, .0126), (.0210, .0125), (.0325, .0068), (.0337, .0066),
                            (.0337, .0008)], steel, 30)
    for a in range(30, 390, 60): K.join(c, K.move(K.loft('rib',
            [[(.0326+e, -.0020, z), (.0345, -.0020, z), (.0345, .0020, z), (.0326+e, .0020, z)] for z, e in ((.0010, .0008), (.0030, 0), (.0070, 0))],
            steel), rot=(0, 0, a)))
    c.name = 'cover'
    return [c]


@K.model
def lock_knob():
    """Brushed steel knob (52 mm) standing on its neck, a turn bar on its front along x; in the neck a bore with two flats (+-y) and a sprung tongue (+x). Joint: tongue (slides outwards)."""
    steel, dark = K.material('blender_brushed', (.56, .55, .52), .32, .9), K.material('blender_lock_dark', (.10, .10, .10), .5)
    brass = K.material('blender_brass', (.62, .47, .20), .30, .9)
    k = K.revolve('knob', [(0, 0), (.0144, 0), (.0150, .0006), (.0150, .0150), (.0190, .0200), (.0238, .0280),
                           (.0260, .0335), (.0260, .0375), (.0260, .0420), (.0260, .0465), (.0235, .0540), (.0170, .0610),
                           (.0110, .0635), (0, .0640)], steel, 26)
    bore = K.revolve('bore', [(0, -.001), (.0102, -.001), (.0088, .0012), (.0088, .0450), (0, .0450)], dark, 16)
    for s in (-1, 1): K.cut(bore, K.box('flat', (-.02, min(s*.0071, s*.02), .0014), (.02, max(s*.0071, s*.02), .06), dark))
    K.cut(k, bore)
    K.cut(k, K.box('room', (.0050, -.0028, .0262), (.0170, .0028, .0312), dark))
    k.name = 'knob'
    t = K.loft('tongue',
               [[(y, -.0023, z), (.0120, -.0023, z), (.0120, .0023, z), (y, .0023, z)] for z, y in ((.0268, .0085), (.0292, .0063), (.0306, .0063))],
               brass)
    t.name = 'tongue'
    return [k, K.box('bar', (-.0085, -.0020, .0630), (.0085, .0020, .0685), steel, .0006, 2),
            t], dict(tongue=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .0030], q0=0.))


# An aircraft piston and its spring rings. Bore 3.875 inch; grooves counted from the bottom one up.
PISTON = dict(r=.0492, high=.0920, bottom=.0446, width=.00255, grooves=(.0680, .0744, .0808), ring=(.0469, .0507, .0024), half=5.6)


@K.model
def piston():
    """Aluminium piston on its skirt, crown up (98.4 mm across, 92 high): three empty grooves near the crown (PISTON: their middles), the lowest ring in its groove at the skirt, a flat and the pin's hole on the -y side."""
    alu, dark = K.material('blender_cast_alu', (.66, .66, .65), .42, .85), K.material('blender_pin_hole', (.05, .05, .05), .6)
    iron = K.material('blender_ring_iron', (.33, .33, .34), .35, .9)
    P = PISTON
    R, B, H, w, c = P['r'], P['bottom'], P['high'], P['width']/2, .0004
    line = [(0, .0003), (R-.0009, .0003), (R, .0012), (R, .0062), (R-.004, .0062), (R-.004, .0096), (R, .0096)]
    for z in P['grooves']: line += [(R, z-w-c), (R-c, z-w), (B, z-w), (B, z+w), (R-c, z+w), (R, z+w+c)]
    line += [(R, H-.0010), (R-.0010, H), (.030, H), (.020, H-.0008), (0, H-.0008)]
    p = K.revolve('piston', line, alu, 60)
    K.cut(p, K.box('flat', (-.0170, -.06, .0180), (.0170, -.0455, .0560), alu))
    K.cut(p,
          K.move(K.revolve('pin', [(0, 0), (.0117, 0), (.0117, .030), (0, .030)], dark, 32), (0, -.030, .0370), (90, 0, 0)))
    for a in range(45, 405, 90): K.join(p, K.move(K.box('foot', (R-.008, -.004, 0), (R-.002, .004, .002), alu), rot=(0, 0, a)))
    p.name = 'piston'
    return [p, K.revolve('old_ring', [(R-.0035, .0065), (R+.0012, .0065), (R+.0012, .0093), (R-.0035, .0093)], iron, 60)]


@K.model
def piston_ring(pieces=4, facets=12):
    """Open spring ring of iron, slack: 93.8 mm inside, 101.4 outside, 2.4 high (z from 0), its gap of 9.5 mm at +y; a small white mark, 1.8 by 5.2 mm, in the face z = 2.4 beside the gap, on the +x side.
    Bends at three hinges (positive: opens): the root lies from -y to +x, `east` goes on to the gap, `west` from -y to -x, `end` from there to the gap."""
    iron, dark = K.material('blender_ring_iron', (.33, .33, .34), .35, .9), K.material('blender_white_dab', (.90, .89, .84), .7)
    a, b, h = PISTON['ring']
    m, half, c = (a+b)/2, radians(PISTON['half']), .00025
    arc = (2*pi-2*half)/4
    cut = [(a, c), (a+c, 0), (b-c, 0), (b, c), (b, h-c), (b-c, h), (a+c, h), (a, h-c)]

    def piece(name, u, v, at):
        lean = lambda i: 0. if i in (1, 2, facets-2, facets-1) else .00006          # it bears on two places a piece, the rest stands back by less than a hair
        o = K.loft(name, [[(r*cos(w)-at[0], r*sin(w)-at[1],
                            z+(lean(i) if z < h/2 else -lean(i))) for r, z in cut] for i, w in enumerate(np.linspace(u, v,
                            facets+1))], iron)
        o.location = (*at, 0)
        return o
    d = -pi/2
    J = [(m*cos(d+arc), m*sin(d+arc)), (m*cos(d), m*sin(d)), (m*cos(d-arc), m*sin(d-arc))]
    root, east = piece('ring', d, d+arc, (0, 0)), piece('east', d+arc, d+2*arc, J[0])
    w = d+2*arc-radians(6.)
    K.cut(east, K.move(K.box('dot', (-.0009, -.0026, h-.0003), (.0009, .0026, h+.001), dark),
                       ((m-.0006)*cos(w), (m-.0006)*sin(w), 0), (0, 0, degrees(w))))
    east.name = 'east'
    j = lambda s: dict(joint='hinge', axis=[0., 0., s], limits=[-.02, .60], q0=0.)
    return [root, east, piece('west', d-arc, d, J[1]), piece('end', d-2*arc, d-arc, J[2])], dict(east=j(-1.), west=j(1.), end=dict(j(1.), on='west'))


@K.model
def ring_pliers():
    """Ring pliers lying flat (z from 0): the hinge at the origin, both tips at y = -55 beside each other, the handles towards +y. Squeezing the handles (34 mm to each side) spreads the tips. Joint: `arm`, the lever on the -x side."""
    steel, bright = K.material('blender_tool_steel', (.42, .42, .43), .35, .9), K.material('blender_tool_grey', (.55, .55, .56), .45, .8)

    def lever(name, s, z0, z1, mat):
        q = lambda L: [(s*x, y) for x, y in L][::s]
        o = K.extrude(name,
                      q([(.0014, -.0573), (.0041, -.0527), (.0052, -.0480), (.0095, -.0200), (.0095, .0020), (.0004, .0020), (.0004, -.0573)]),
                      0, .0040, mat, .0003, 1)
        K.join(o, K.revolve('hub', [(0, z0), (.0095, z0), (.0095, z1), (0, z1)], mat, 24))
        K.join(o, K.extrude('neck',
                            q([(-.0020, -.0060), (.0070, -.0085), (.0245, .0330), (.0282, .0469), (.0220, .0480), (.0020, .0080)]),
                            z0, z1, mat, .0003, 1))
        # the outside is flat to the jaws when the pliers are shut (y 66 to 82) and when each lever has turned by 17 degrees (47 to 66)
        K.join(o, K.extrude('grip', q([(.0215, .0420), (.0268, .0420), (.0282, .0469), (.0340, .0660), (.0340, .0820),
                                       (.0320, .0980), (.0270, .0980), (.0268, .0660)]), 0, .0140, mat, .0005, 1))
        o.name = name
        return o
    return [lever('pliers', 1, 0, .0049, steel), lever('arm', -1, .0051, .0100, steel), K.revolve('rivet',
                  [(0, .0095), (.0042, .0095), (.0036, .0112), (0, .0112)], bright, 20)], dict(arm=dict(joint='hinge',
                  axis=[0., 0., -1.], limits=[0., .80], q0=0.))


@K.model
def piston_bench(front=-.0800, back=.62):
    """Work bench with a worn sheet metal top (z = 0) whose front edge is near, a manual, a vice block and a row of small bolts far back, wall and floor."""
    top, wood = K.material('blender_sheet', (.36, .36, .35), .45, .7), K.material('blender_bench_wood', (.36, .25, .16), .6)
    paper, steel = K.material('blender_manual', (.80, .79, .74), .75), K.material('blender_tool_steel', (.42, .42, .43), .35, .9)
    wall, floor = K.material('blender_shop_wall', (.52, .54, .52), .8), K.material('blender_shop_floor', (.30, .29, .27), .7)
    lamp = K.material('blender_lamp', (1., .93, .84), .5, emit=11.)
    P = [K.box('top', (-.75, front, -.004), (.75, back, 0), top, .001, 1),
         K.box('board', (-.75, front+.004, -.040), (.75, back, -.0041), wood, .001, 1),
         K.box('legs', (-.70, front+.12, -.75), (.70, back-.04, -.0401), wood),
         K.box('manual', (-.36, .40, .0002), (-.14, .56, .012), paper, .001, 1),
         K.box('block', (.20, .42, .0002), (.32, .52, .070), steel, .003, 2),
         K.box('floor', (-2.2, -2.4, -.80), (2.2, 1.4, -.7501), floor),
         K.box('wall', (-2.2, 1.2, -.75), (2.2, 1.3, 1.6), wall), K.box('left', (-2.3, -2.4, -.75), (-2.2, 1.3, 1.6), wall),
         K.box('right', (2.2, -2.4, -.75), (2.3, 1.3, 1.6), wall)]
    P += [K.revolve(f'bolt{i}', [(0, .0002), (.007, .0002), (.007, .006), (.004, .006), (.004, .035), (0, .035)], steel, 12) for i in range(5)]
    for i in range(5): P[-5+i].location = .02+.032*i, .50+.012*(i % 2), 0
    return P+[K.box(f'lamp{i}', (x-.35, y-.12, 1.58), (x+.35, y+.12, 1.60), lamp) for i, (x, y) in enumerate(((-.6, -.7), (.6, -.7), (0, .4)))]
