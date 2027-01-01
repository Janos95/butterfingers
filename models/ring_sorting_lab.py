"""AUTOLab's workshop table (DROID), its room and the toys on it: counting rack, wooden rings, black bowl, mallet. Things stand on z = 0."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import _weave

HOLES = (.153, .707), (.149, .547), (.025, .669), (.0225, .587)      # screw holes in the table's top, seen in every recording: from its near right corner


def _bench(path):
    """The whole top, u across (.61 m), v along (1.22 m): glued staves 38 mm wide, each its own brown, a few dark screw holes."""
    h, w = 1952, 976
    r = np.random.default_rng(11)
    fine, long = T._noise(h, w, (10, 180), 3), T._noise(h, w, (4, 36), 4)
    tone = np.zeros((h, w))
    for i in range(16):
        a, b = i*w//16, (i+1)*w//16
        y = -int(r.integers(0, 700))
        while y < h:
            n = int(r.integers(480, 1000))
            tone[max(y, 0):max(y+n, 0), a:b] = r.uniform(0, 1)
            y += n
    t = np.clip(.42*tone+.34*fine+.24*long, 0, 1)
    rgb = T._mix([.66, .42, .125], [.90, .65, .245], t)
    y, x = np.mgrid[0:h, 0:w]
    for a, b in HOLES:
        d = np.hypot((x+.5)/w*.61-a, (h-y-.5)/h*1.22-b)
        rgb[d < .0045] = [.12, .07, .04]
    return T._save(path, rgb)


@K.model
def ring_sorting_bench(ground=-.70):
    """Workshop table, 61 x 122 cm of glued beech staves on a black steel frame. Origin: the corner of the top at the arm's side, x away from the arm, y along; z = 0 is the top."""
    wood, steel = K.material('bench_wood', rough=.42, image=_bench(K.TEX/'ring_sorting_bench.jpg')), K.material('bench_steel', (.035, .035, .04), .5)
    top = K.box('top', (0, 0, -.038), (.61, 1.22, 0), wood, .0025, 2)
    K.fit_uv(top, (0, 0), (.61, 1.22))
    parts = [top]
    for i, (x, y) in enumerate(((.03, .03), (.54, .03), (.03, 1.15), (.54, 1.15))):
        parts.append(K.box(f'leg_{i}', (x, y, ground+.0002), (x+.04, y+.04, -.0382), steel, .003, 1))
    parts += [K.box(f'rail_{i}', (x+.008, .0702, -.20), (x+.032, 1.1498, -.16), steel, .003, 1) for i, x in enumerate((.03, .54))]
    parts += [K.box(f'end_{i}', (.0702, y+.008, -.20), (.5398, y+.032, -.16), steel, .003, 1) for i, y in enumerate((.03, 1.15))]
    return K.cut_up(parts)


@K.model
def ring_sorting_stand(ground=-.70, x1=.17):
    """The arm's own table: black perforated plate on black legs. The arm stands on it at z = 0."""
    black, alu = K.material('stand_black', (.045, .047, .052), .55), K.material('profile', (.70, .71, .72), .35, .7)
    parts = [K.box('plate', (-.70, -.42, -.040), (x1, .42, -.0006), black, .003, 1)]
    parts += [K.box(f'foot_{i}', (x, y, ground+.0002), (x+.05, y+.05, -.0402), black, .003,
                    1) for i, (x, y) in enumerate(((-.68, -.40), (-.68, .35), (x1-.08, -.40), (x1-.08, .35)))]
    parts += [K.box(f'bar_{i}', (-.30, y, -.0003), (.10, y+.03, .0300), alu, .002, 1) for i, y in enumerate((-.21, .18))]
    return K.cut_up(parts)


def _fringe(path):
    """Curtain of printed strips: red, green, blue and pale ones side by side, a dark line across every 6 cm. One image: 32 x 60 cm."""
    h, w = 960, 512
    r = np.random.default_rng(5)
    c = np.array([[.78, .34, .20], [.42, .66, .50], [.34, .44, .66], [.90, .92, .86], [.76, .38, .24], [.46, .70, .56], [.88, .90, .92], [.40, .50, .72]])
    y, x = np.mgrid[0:h, 0:w]
    i, j = x*16//w, (y+(x*16//w % 2)*48)*10//h
    rgb = c[i % 8]*r.uniform(.75, 1.1, (11, 16))[np.minimum(j, 10), i][..., None]
    u, v = x*16/w % 1, (y+(i % 2)*48)*10/h % 1
    rgb[(u < .08) | (v < .05)] = [.20, .20, .21]
    return T._save(path, np.clip(rgb, 0, 1))


@K.model
def ring_sorting_room(fringe=((1.25, -.95), (-1.3, -.95)), black=(), cabinet=(1.25, -.35, 0.), stool=(.62, .95),
                      chairs=((1.95, -1.1, 15), (1.95, .55, -20), (1.5, 1.75, 60)), ground=-.70, h=1.75):
    """Open robot lab: dark carpet, pale walls with a whiteboard, desks with screens, a grey steel cabinet, office chairs; a curtain of coloured strips and black curtains, each hanging from a to b.
    x, y are the arm's; the floor lies at `ground`."""
    carpet = K.material('sorting_carpet', rough=.98, image=_weave(K.TEX/'sorting_carpet.jpg', [.21, .215, .225], [.10, .105, .115], 8))
    pale, white = K.material('sorting_wall', (.60, .62, .64), .85), K.material('sorting_board', (.84, .86, .87), .25)
    grey = K.material('sorting_steel', (.36, .37, .39), .5)
    dark, desk = K.material('sorting_dark', (.03, .03, .034), .5), K.material('sorting_desk', (.55, .37, .20), .5)
    wood = K.material('sorting_stool', (.72, .53, .32), .5)
    strips, cloth = K.material('sorting_strips', rough=.8, image=_fringe(K.TEX/'sorting_fringe.jpg')), K.material('sorting_cloth', (.022, .022, .026), .95)
    glow, lamp = K.material('sorting_screen', (.20, .34, .62), .4, emit=.7), K.material('sorting_lamp', (1., .985, .95), .5, emit=11.)
    sky = K.material('sorting_window', (.55, .72, .90), .5, emit=1.3)
    X0, X1, Y0, Y1 = -2.3, 3.6, -3.1, 3.3
    fl = K.box('floor', (X0-.1, Y0-.1, ground-.08), (X1+.1, Y1+.1, ground), carpet)
    K.box_uv(fl, .7)
    parts = [fl, K.box('ceiling', (X0-.1, Y0-.1, h), (X1+.1, Y1+.1, h+.08), K.material('sorting_ceiling', (.62, .62, .62), .9)),
             K.box('wall_a', (X0, Y0-.1, ground+.0002), (X1, Y0, h-.0002), pale), K.box('wall_b', (X0, Y1, ground+.0002), (X1, Y1+.1, h-.0002), pale),
             K.box('wall_c', (X0-.1, Y0-.1, ground+.0002), (X0-.0002, Y1+.1, h-.0002), pale),
             K.box('wall_d', (X1+.0002, Y0-.1, ground+.0002), (X1+.1, Y1+.1, h-.0002), pale),
             K.box('board', (X1-.03, -2.4, .10), (X1-.0002, .9, 1.35), white, .004, 1),
             K.box('window', (X1-.03, 1.2, .0), (X1-.0002, 3.1, 1.4), sky, .004, 1),
             K.box('window_b', (.4, Y1-.03, .0), (3.2, Y1-.0002, 1.4), sky, .004, 1)]

    def hang(name, a, b, mat, thick=.02):
        a, b = np.array(a, float), np.array(b, float)
        L = float(np.hypot(*(b-a)))
        ob = K.box(name, (0, -thick, ground+.10), (L, 0, h-.12), mat)
        uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
        for l in ob.data.loops:
            p = ob.data.vertices[l.vertex_index].co
            uv[l.index].uv = p.x/.32, p.z/.60
        return K.move(ob, (*a, 0), (0, 0, float(np.degrees(np.arctan2(*(b-a)[::-1])))))
    if fringe:
        parts.append(hang('fringe', *fringe, strips))
    parts += [hang(f'cloth_{i}', a, b, cloth, .04) for i, (a, b) in enumerate(black)]
    if cabinet:
        x, y, a = cabinet
        c = [K.box('cabinet', (0, -.45, ground+.0002), (.55, .45, .02), grey, .006, 1),
             K.box('cabinet_top', (-.02, -.47, .0202), (.57, .47, .055), desk, .004, 1)]
        c += [K.box(f'drawer_{i}', (-.012, -.42, ground+.08+.15*i), (-.0002, .42, ground+.20+.15*i), dark, .003, 1) for i in range(4)]
        parts += [K.move(o, (x, y, 0), (0, 0, a)) for o in c]
    if stool:
        x, y = stool
        parts.append(K.move(K.revolve('stool', [(0, -.04), (.15, -.04), (.16, -.03), (.16, -.01), (.15, 0), (0, 0)], wood, 40), (x, y, -.02)))
        parts += [K.sweep(f'stool_leg_{i}',
                          [(x+.09*cos(a), y+.09*sin(a), -.0602), (x+.17*cos(a), y+.17*sin(a), ground+.003)],
                          K.circle(.013, 10), wood, (sin(a), -cos(a), 0)) for i, a in enumerate(pi/4+pi/2*np.arange(4))]
    for i, (x, y, a) in enumerate(((2.75, -1.3, 0), (2.75, .7, 0), (1.9, 2.75, 90))):
        d = [K.box('desk', (-.35, -.75, .0), (.35, .75, .03), desk, .004, 1)]
        d += [K.box(f'desk_leg_{k}', (u, v, ground+.0002), (u+.05, v+.05, -.0002), dark, .003,
                    1) for k, (u, v) in enumerate(((-.32, -.72), (.27, -.72), (-.32, .67), (.27, .67)))]
        for k, v in enumerate((-.36, .36)):
            d += [K.box(f'screen_{k}', (.10, v-.29, .12), (.13, v+.29, .47), dark, .004, 1),
                  K.box(f'glow_{k}', (.0975, v-.27, .14), (.0998, v+.27, .45), glow),
                  K.box(f'post_{k}', (.10, v-.03, .0302), (.14, v+.03, .1198), dark, .003, 1)]
        for o in d:
            o.name = f'{o.name}_{i}'
        parts += [K.move(o, (x, y, 0), (0, 0, a)) for o in d]
    for i, (x, y, a) in enumerate(chairs):
        c = [K.box('seat', (-.23, -.23, -.27), (.23, .23, -.21), dark, .02, 2),
             K.box('back', (-.27, -.21, -.10), (-.23, .21, .28), grey, .015, 2),
             K.box('spine', (-.262, -.03, -.2098), (-.238, .03, -.1002), dark, .004, 1),
             K.box('column', (-.025, -.025, ground+.0702), (.025, .025, -.2702), dark, .004, 1),
             K.box('foot_a', (-.27, -.03, ground+.0002), (.27, .03, ground+.07), dark, .01, 1)]
        for o in c:
            o.name = f'{o.name}_{i}'
        parts += [K.move(o, (x, y, 0), (0, 0, a)) for o in c]
    parts += [K.box(f'lamp_{i}', (x-.15, y-.6, h-.04), (x+.15, y+.6, h-.0005),
                    lamp) for i, (x, y) in enumerate(((.6, 0), (1.9, -1.4), (1.9, 1.4), (-1., 1.4), (-1., -1.2)))]
    return K.cut_up(parts)


ORANGE, RED, YELLOW, BLUE = (.86, .33, .0), (.70, .10, .0), (.80, .68, .0), (.05, .28, .64)


def _ring(name, rgb, r=.0202, hole=.0045, t=.0097):
    """Turned wooden disc with a hole, edges rounded."""
    e = .0016
    line = [(hole, .0008), (hole+.0008, 0), (r-e, 0), (r-e*.3, e*.3), (r, e), (r, t-e), (r-e*.3, t-e*.3), (r-e, t), (hole+.0008, t), (hole, t-.0008)]
    return K.revolve(name, line, K.material('ring_'+'_'.join(f'{100*c:.0f}' for c in rgb), rgb, .6), 56)


@K.model
def painted_ring(rgb=ORANGE, r=.0202, hole=.0045, t=.0097):
    """Painted wooden ring, 40 mm wide, 10 mm thick, a 9 mm hole; lying."""
    return [_ring('ring', rgb, r, hole, t)]


PITCH, BOARD, PEG = .0410, .0165, .00318


def peg_top(n):
    """Height of the peg for n rings above the rack's foot."""
    return BOARD+.0040+.0093*n


def _numbers(path):
    """Top of the counting rack: pale wood with the printed numbers 1 to 5, each in its colour with a black outline. 216 x 51 mm at 5 px per mm."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1080, 255
    grain = T._noise(h, w, (3, 60), 7)
    rgb = T._mix([.82, .65, .40], [.90, .75, .50], grain)
    im = Image.fromarray((255*rgb).astype(np.uint8))
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(205)
    paint = {1: (25, 75, 185), 2: (20, 135, 80), 3: (225, 185, 40), 4: (225, 80, 20), 5: (205, 35, 20)}
    for n, c in paint.items():
        at = w/2+5*1e3*PITCH*(n-3), h/2
        d.text(at, str(n), fill=c, font=f, anchor='mm', stroke_width=11, stroke_fill=(15, 14, 13))
        d.text(at, str(n), fill=c, font=f, anchor='mm', stroke_width=7, stroke_fill=c)
    return T._save(path, np.asarray(im)/255)


@K.model
def ring_rack(rings=((1, BLUE),)):
    """Counting rack: a board 216 x 51 x 16.5 mm, on it five pegs in a row, 1 to 5 rings tall, a printed number under each. x runs from peg 1 (-82 mm) to peg 5 (+82 mm).
    rings: (peg, colours from below) that stay on their pegs."""
    wood, stick = K.material('rack_wood', rough=.55, image=_numbers(K.TEX/'ring_rack.jpg')), K.material('rack_peg', (.70, .55, .38), .55)
    board = K.box('rack', (-.108, -.0255, 0), (.108, .0255, BOARD), wood, .0014, 2)
    K.fit_uv(board, (-.108, -.0255), (.108, .0255))
    out = [board]
    for n in range(1, 6):
        top = peg_top(n)
        out.append(K.move(K.revolve(f'peg_{n}', [(0, BOARD+.0001), (PEG, BOARD+.0001), (PEG, top-.0008), (PEG-.0008, top), (0, top)], stick, 24),
                          (PITCH*(n-3), 0, 0)))
    for n, *colours in rings:
        for k, rgb in enumerate(colours):
            out.append(K.move(_ring(f'on_{n}_{k}', rgb, hole=PEG+.0002), (PITCH*(n-3), 0, BOARD+.0002+.0098*k)))
    return out


@K.model
def mallet(head=.064, r=.0170, handle=.155, stick=.0052, rgb=(.80, .65, .46)):
    """Little wooden mallet, lying as it does on a table: the head's axis along y, the handle along +x down to its end."""
    pale = K.material('mallet_wood', rgb, .6)
    h = K.move(K.revolve('mallet', [(0, -head/2), (r-.002, -head/2), (r, -head/2+.002), (r, head/2-.002), (r-.002, head/2), (0, head/2)], pale, 40),
               (0, 0, r), (90, 0, 0))
    a = np.array([0, 0, r]), np.array([handle, 0, stick+.0002])
    s = K.sweep('stick', [tuple(a[0]), tuple(a[0]+.5*(a[1]-a[0])), tuple(a[1])], K.circle(stick, 20), pale, (0, 1, 0))
    ob = K.join(h, s)
    ob.name = 'mallet'
    return [ob]


@K.model
def black_bowl(r=.0856, height=.068, flat=.045, wall=.0032, rgb=(.028, .029, .031), rough=.5):
    """Matt black bowl: a wide flat floor, a steep side, a thin rim."""
    m = K.material('black_bowl', rgb, rough)
    k, h = r/.0856, height/.068
    inn = K.smooth([(flat*.55, wall), (flat, wall), (.0555*k, wall+.0042*h), (.0665*k, wall+.0155*h), (.0750*k, .0345*h),
                    (.0805*k, .052*h), (r-wall*.8, height-.0009)], 5)
    q = np.array(inn, float)
    n = np.gradient(q, axis=0)
    n = np.column_stack([n[:, 1], -n[:, 0]])/np.hypot(*n.T)[:, None]
    out = [tuple(p) for p in q+wall*n]
    out = [(a, max(b, 0)) for a, b in out if a > flat*.6][:-1]
    return [K.revolve('bowl', [(0, 0)]+out+[(r-.0002, height-.0014), (r-.0007, height-.0002), (r-wall*.5, height),
            (r-wall*.8, height-.0009)]+[tuple(p) for p in q[::-1][1:]]+[(0, wall)], m, 112)]
