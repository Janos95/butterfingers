"""Workbenches of DROID's WEIRD lab (November 2023 to January 2024) and the kitchen things on them. The rooms are dark: black curtains, screens, grey carpet."""
from math import pi, sin

import numpy as np

from models import kit as K, textures as T


def _staves(path, seed=11, rows=19, long=2.0, wide=.63, n=2048):
    """Glued maple staves along u, 3.3 cm wide, each of pieces of its own length and tone; one picture covers long x wide metres."""
    r, m = np.random.default_rng(seed), n//2
    tone = np.zeros((m, n))
    seam = np.zeros((m, n), bool)
    edges = np.linspace(0, m, rows+1).astype(int)
    for a, b in zip(edges, edges[1:]):
        cuts, base = np.sort(r.uniform(0, n, r.integers(3, 7))).astype(int), r.normal(0, .10)
        for i, j in zip(np.r_[0, cuts], np.r_[cuts, n]):
            tone[a:b, i:j] = np.clip(.50+base+r.normal(0, .21), 0, 1)
        tone[a:b, :cuts[0]] = tone[a:b, cuts[-1]:][:, :1]          # the picture repeats along u
        seam[a, :] = True
        for c in cuts:
            seam[a:b, c] = True
    grain, slow = T._noise(m, n, (170, 12), 3), T._noise(m, n, (50, 5), 4)
    rgb = T._mix([.66, .47, .24], [.86, .70, .43], np.clip(tone+.30*(slow-.5)+.28*(grain-.5), 0, 1))
    return T._save(path, rgb*(1-.13*seam)[..., None])


def _carpet(path, n=1024):
    a, b = T._noise(n, n, (300, 14), 3), T._noise(n, n, (420, 420), 2)
    return T._save(path, T._mix([.10, .105, .11], [.33, .33, .325], np.clip(.25+.9*(a-.35)+.5*(b-.5), 0, 1)))


def _wood():
    return K.material('checkerboard_maple', rough=.36, image=_staves(K.TEX/'checkerboard_maple.jpg'))


def bench(name, y0, y1, depth, ground, wood):
    """A top 45 mm thick with round corners on a black steel frame; its top at z = 0, its front edge at x = 0, its length along y."""
    black = K.material('checkerboard_frame', (.018, .018, .020), .5)
    top = K.extrude(f'{name}_top', K.rounded_rect((0, y0), (depth, y1), .010, 5), -.045, 0, wood, .0025, 2)
    uv = K.box_uv(top, 1.).data.uv_layers['UVMap'].data
    for d in uv:
        d.uv = d.uv[1]/2.0, d.uv[0]/.63
    parts = [top, K.box(f'{name}_beam_0', (.030, y0+.03, -.115), (.075, y1-.03, -.0452), black, .002, 1),
             K.box(f'{name}_beam_1', (depth-.075, y0+.03, -.115), (depth-.030, y1-.03, -.0452), black, .002, 1)]
    for i, y in enumerate((y0+.10, y1-.16)):
        parts.append(K.box(f'{name}_low_{i}', (.0752, y, ground+.16), (depth-.0752, y+.06, ground+.22), black, .002, 1))
        for j, x in enumerate((.030, depth-.075)):
            parts.append(K.box(f'{name}_leg_{i}{j}', (x, y, ground+.0002), (x+.045, y+.06, -.1152), black, .002, 1))
    return parts


@K.model
def maple_dark_lab(gap=.007, depth=.62, right=1.62, left=1.25, ground=-.7415):
    """Two maple workbenches end to end in a dark lab. The origin is on the front corner of the right one at the gap, z = 0 its top; x into the depth, y to the left.
    Behind them two black screens on a stand, a whiteboard on wheels, black curtains, a white wall with yellow bins, a glass door to the right."""
    wood, carpet = _wood(), K.material('checkerboard_carpet', rough=.95, image=_carpet(K.TEX/'checkerboard_carpet.jpg'))
    black, screen = K.material('checkerboard_black', (.020, .020, .023), .6), K.material('checkerboard_screen', (.008, .008, .010), .12)
    dark = K.material('checkerboard_curtain', (.075, .078, .088), .9)
    white, board = K.material('checkerboard_white_wall', (.62, .63, .64), .85), K.material('checkerboard_board', (.60, .62, .62), .22)
    alu = K.material('checkerboard_alu', (.62, .63, .64), .35, .7)
    bins, red = K.material('checkerboard_bins', (.80, .74, .03), .5), K.material('checkerboard_stool_red', (.66, .085, .035), .45)
    x0, x1, y0, y1, h = -1.75, 2.95, -2.75, 2.45, 1.95
    parts = bench('right', -right, 0., depth, ground, wood)+bench('left', gap, gap+left, depth, ground, wood)
    parts += [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), carpet, .9, 0),
              K.box('wall_far', (x1, y0, ground), (x1+.1, y1+.1, h), white),
              K.box('wall_near', (x0-.1, y0, ground), (x0, y1+.1, h), dark),
              K.box('wall_left', (x0, y1, ground), (x1, y1+.1, h), white),
              K.box('wall_right', (x0-.1, y0-.1, ground), (x1+.1, y0, h), dark),
              K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white)]
    # black curtains in folds before the far wall, with a white piece between them
    for k, (a, b) in enumerate(((-2.70, -.45), (.10, .75))):
        n = round((b-a)/.05)
        wave = [(x1-.055+.022*sin(2*pi*i/4+.3*sin(i)), a+(b-a)*i/n) for i in range(n+1)]
        parts.append(K.extrude(f'curtain_{k}', [(x1-.004, a), *[(x, y) for x, y in wave], (x1-.004, b)][::-1], ground+.03, h-.05, dark))
    # two large screens on one black stand
    for k, (a, b, z) in enumerate(((-.62, .70, -.12), (.78, 1.85, .02))):
        parts += [K.box(f'screen_{k}', (1.18+.05*k, a, z), (1.225+.05*k, b, z+.74), black, .004, 2),
                  K.box(f'glass_{k}', (1.1790+.05*k, a+.02, z+.02), (1.1798+.05*k, b-.02, z+.72), screen)]
    for k, y in enumerate((-.05, .22, 1.30)):
        parts += [K.box(f'post_{k}', (1.30, y, ground+.05), (1.36, y+.07, .70), black, .003, 1),
                  K.box(f'base_{k}', (.98, y, ground+.0002), (1.62, y+.07, ground+.0498), black, .003, 1)]
    parts.append(K.box('shelf', (.80, -.12, -.36), (1.17, .42, -.335), black, .003, 1))
    parts.append(K.box('shelf_arm', (1.1702, .10, -.40), (1.2998, .16, -.34), black))
    # whiteboard on wheels behind the right bench
    parts += [K.box('board', (.800, -1.95, -.10), (.818, -.66, .40), board),
              K.box('board_top', (.794, -1.97, .4002), (.824, -.64, .422), alu, .003, 1),
              K.box('board_low', (.794, -1.97, -.122), (.824, -.64, -.1002), alu, .003, 1),
              K.box('board_a', (.794, -.6598, -.10), (.824, -.64, .40), alu, .003, 1),
              K.box('board_b', (.794, -1.97, -.10), (.824, -1.9502, .40), alu, .003, 1),
              K.box('board_tray', (.750, -1.65, .235), (.7998, -1.10, .247), alu, .002, 1)]
    for k, y in enumerate((-.70, -1.93)):
        parts += [K.box(f'board_leg_{k}', (.796, y, ground+.0902), (.822, y+.03, -.1222), alu),
                  K.box(f'board_foot_{k}', (.62, y, ground+.055), (1.00, y+.03, ground+.090), alu, .003, 1)]
        for j, x in enumerate((.66, .96)):
            parts.append(K.move(K.revolve(f'wheel_{k}{j}', [(0, -.011), (.024, -.011), (.026, -.006), (.026, .006), (.024, .011), (0, .011)], black, 20),
                                (x, y+.015, ground+.0265), (90, 0, 0)))
    # yellow bins against the left wall, red stools under the benches, shelves with small things
    for i in range(3):
        for j in range(7):
            z = -.42+.17*j
            tub = K.box(f'bin_{i}_{j}', (1.70+.24*i, 2.14, z), (1.915+.24*i, 2.40, z+.125), bins, .006, 2)
            parts.append(K.cut(tub, K.box('in', (1.712+.24*i, 2.152, z+.012), (1.903+.24*i, 2.388, z+.2), bins)))
    parts.append(K.box('bin_rack', (1.66, 2.4005, ground+.0002), (2.46, 2.445, .80), alu))
    for k, (x, y) in enumerate(((.72, .62), (.86, 1.45))):
        parts.append(K.extrude(f'stool_{k}', K.rounded_rect((x-.155, y-.155), (x+.155, y+.155), .02, 5), -.290, -.262, red, .006, 2))
        for i, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            parts.append(K.sweep(f'stool_{k}_leg_{i}', [(x+a*.135, y+b*.135, -.2902), (x+a*.175, y+b*.175, ground+.001)],
                                 K.rounded_rect((-.016, -.016), (.016, .016), .005, 3), red, (0, 1, .1)))
    glass, sign = K.material('checkerboard_door_glass', (.05, .062, .07), .08), K.material('checkerboard_sign', (.75, .73, .72), .7)
    parts += [K.box('door_pane', (1.2, y0+.001, ground+.12), (2.6, y0+.012, 1.45), glass),
              K.box('door_bar', (1.88, y0+.0125, ground+.02), (1.95, y0+.05, 1.5), black),
              K.box('door_push', (1.30, y0+.0125, .20), (1.86, y0+.07, .24), alu, .006, 2),
              K.box('sign_0', (1.50, y0+.0122, .62), (1.78, y0+.0145, .80), sign), K.box('sign_1', (2.10, y0+.0122, .58), (2.38, y0+.0145, .76), sign)]
    lamp = K.material('checkerboard_tube', (1., .985, .955), .5, emit=16.)
    parts += [K.box(f'tube_{i}', (x-.65, y-.07, h-.045), (x+.65, y+.07, h-.0002),
                    lamp) for i, (x, y) in enumerate(((.25, .55), (.25, -.75), (2.0, -.2), (-1.0, -.1), (1.9, 1.5)))]
    return K.cut_up(parts)


@K.model
def grey_laptop(width=.312, depth=.221, open=112):
    """Grey laptop, open; the origin under the middle of its base, the screen's hinge towards +x."""
    alu, key = K.material('grey_laptop', (.33, .335, .35), .38, .6), K.material('checkerboard_keys', (.02, .02, .022), .55)
    glass = K.material('checkerboard_laptop_glass', (.012, .012, .014), .08)
    a, b, t = depth/2, width/2, .0155
    parts = [K.extrude('base', K.rounded_rect((-a, -b), (a, b), .010, 5), 0, t, alu, .002, 2),
             K.box('pad', (-a+.008, -.065, t+.0001), (-a+.084, .065, t+.0005), K.material('checkerboard_pad', (.27, .275, .29), .3, .5)),
             K.box('keys', (-a+.093, -b+.020, t+.0001), (a-.022, b-.020, t+.0009), key)]
    for i in range(5):
        for j in range(13):
            x, y = -a+.0965+.0195*i, -b+.0255+.0203*j
            parts.append(K.box(f'key_{i}_{j}', (x, y, t+.0010), (x+.0165, y+.0172, t+.0016), K.material('checkerboard_key', (.045, .045, .05), .5)))
    lid = [K.extrude('lid', K.rounded_rect((0, -b), (depth-.006, b), .010, 5), 0, .0045, alu, .001, 1),
           K.extrude('screen', K.rounded_rect((.004, -b+.004), (depth-.010, b-.004), .008, 4), .0046, .0053, glass)]
    return parts+[K.move(p, (a-.004, 0, t+.004), (0, -(180-open), 0)) for p in lid]


@K.model
def black_folded_cloth(size=(.25, .22), t=.0100, layers=4, rgb=(.006, .006, .008)):
    """Thick black cloth folded to a flat pile, its corners round and each layer a little beside the next; a white label on top. Middle at 0."""
    m = K.material(f'checkerboard_cloth_{rgb[2]:.3f}', rgb, 1.)
    r, parts = np.random.default_rng(3), []
    for k in range(layers):
        dx, dy = r.uniform(-.008, .008, 2)
        a, b = size[0]/2-.004*k, size[1]/2-.003*k
        parts.append(K.extrude(f'fold_{k}',
                               [(x+dx+.004*sin(17*y), y+dy+.004*sin(15*x+k)) for x, y in K.subdivide(K.rounded_rect((-a, -b), (a, b), .026, 5), .03)],
                               k*t+(.0002 if k else 0), (k+1)*t, m, .0040, 3))
    h = layers*t
    return parts+[K.box('label', (.02, -.05, h+.0002), (.062, -.005, h+.0008), K.material('checkerboard_label', (.80, .80, .78), .8))]


def _charuco(path, nx=9, ny=6, cell=96):
    from PIL import Image
    r = np.random.default_rng(4)
    m = cell//3
    im = np.full((ny*cell+2*m, nx*cell+2*m), 240, np.uint8)
    for j in range(ny):
        for i in range(nx):
            y, x = m+j*cell, m+i*cell
            if (i+j) % 2 == 0:
                im[y:y+cell, x:x+cell] = 18
            else:
                bits = np.ones((6, 6), np.uint8)
                bits[1:5, 1:5] = 1-r.integers(0, 2, (4, 4))
                q = np.kron(1-bits, np.ones((11, 11), np.uint8))*222+18
                o = (cell-66)//2
                im[y+o:y+o+66, x+o:x+o+66] = q
    Image.fromarray(im).convert('RGB').save(path, quality=94)
    return path


@K.model
def checker_board(long=.2975, short=.206, t=.005):
    """Flat calibration board: black and white squares with small codes, printed on a white sheet on a black plate. Longer along x."""
    a, b = long/2, short/2
    face = K.box('print', (-a, -b, t-.0012), (a, b, t), K.material('checkerboard_charuco', rough=.5, image=_charuco(K.TEX/'checkerboard_charuco.jpg')))
    K.fit_uv(face, (-a, -b), (a, b))
    return [K.box('plate', (-a, -b, 0), (a, b, t-.0014), K.material('checkerboard_plate', (.02, .02, .022), .5)), face]


@K.model
def measuring_cup(r=.0305, h=.0365, low=.0260, long=.066, wall=.0013, wide=(.0148, .0176), rise=.15, end=-.0025, rgb=(.80, .035, .012), bent=.0030, cores=6):
    """Red plastic measuring cup with a flat steel handle along +x, which rises a little from the rim and then bends down. The cup's axis is z, its bottom at 0.
    Empty it tips onto the end of its handle, as the real ones do: steel weighs eight times as much as plastic, and all parts of a body here weigh the same per volume,
    so inside the handle there are closed cores that you do not see, each counted again."""
    red, steel = K.material('checkerboard_cup_red', rgb, .28), K.material('checkerboard_cup_steel', (.62, .62, .61), .22, .9)
    dark = K.material('checkerboard_cup_hole', (.05, .05, .05), .6)
    n = max(3, round(h/.0045))
    side = lambda z: low+(r-low)*(z/h)**.8
    zs = [.0025+(h-.0025)*k/n for k in range(n+1)]
    out = [(0, 0), (low*.5, 0), (low-.0025, 0)]+[(side(z), z) for z in zs]
    cup = K.revolve('cup',
                    out+[(side(z)-wall, z) for z in zs[:0:-1]]+[(low-.0035, wall+.0008), (low*.5, wall+.0002), (0, wall+.0002)],
                    red, round(2*pi*r/.0045))
    z0, s = h-.0030, np.r_[np.linspace(0, .87, round(long/.0040)), .90, .925, .95, .97, .985, .995, 1]
    line = lambda u, d=0.: z0+rise*u+(end-rise*long)*(u/long)**2-d
    half = lambda u: (wide[0]+(wide[1]-wide[0])*max(0., u/long*1.25-.25))/2*min(1., max(.02, 1-max(0., (u-long+.0085)/.0085)**2.4)**.5)

    def plate(name, grow, top, low, mat, a=0., b=1., across=4):
        rows = []
        for t in a+(b-a)*s:
            u, w = t*long, max(.0010, half(t*long)-grow)
            y = [w*(2*k/across-1) for k in range(across+1)]
            lip = low+bent*max(0., t-.86)/.14*(low > .003)            # the far end is folded down
            rows.append([(r-wall*.6+u, q, line(u, top)) for q in y]+[(r-wall*.6+u, w, line(u, (top+lip)/2))]+[(r-wall*.6+u,
                          q, line(u, lip)) for q in y[::-1]]+[(r-wall*.6+u, -w, line(u, (top+lip)/2))])
        return K.loft(name, rows, mat)
    handle = plate('handle', 0., 0., .0036, steel)
    hole = K.move(K.extrude('hole', K.subdivide(K.rounded_rect((-.0075, -.0033), (.0065, .0033), .0030, 5), .004), -.02, .02, dark), (r+long-.0150, 0, z0))
    K.cut(handle, hole)
    lug = K.extrude('lug',
                    [(r-.0010, -wide[0]/2-.0035), (r+.0045, -wide[0]/2-.0008), (r+.0045, wide[0]/2+.0008), (r-.0010, wide[0]/2+.0035)],
                    h-.0120, h-.0072, red)
    cores = [plate(f'core_{i}', .0012, .0009, .0027, steel, .04, .66) for i in range(cores)]
    return [cup, handle, lug]+cores


@K.model
def small_bowl(r=.0867, h=.0880, foot=.0275, wall=.0026, rgb=(.80, .77, .76), power=.62, n=96):
    """Smooth plastic bowl on a small foot; bottom at 0."""
    m = K.material(f'checkerboard_bowl_{rgb[0]:.2f}_{rgb[2]:.2f}', rgb, .30)
    z = np.linspace(0, 1, 15)
    f = lambda t: foot+(r-foot)*t**power
    out = [(0, .0015), (foot-.004, .0015), (foot-.003, 0), (foot, 0)]+[(f(t), .003+(h-.003)*t) for t in z[1:]]
    return [K.revolve('bowl', out+[(f(t)-wall, .003+(h-.003)*t+(.0 if t == 1 else wall*.7)) for t in z[:0:-1]]+[(foot*.8, .0045), (0, .0045)], m, n)]


def _stool(name, x, y, top, ground, mat, seat):
    """Bar stool: a round seat on four splayed square legs with two rungs."""
    parts = [K.move(K.revolve(f'{name}_seat', [(0, top-.030), (.150, top-.030), (.158, top-.022), (.158, top-.006), (.150, top), (0, top)], seat, 40),
                    (x, y, 0))]
    for i, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        parts.append(K.sweep(f'{name}_leg_{i}', [(x+a*.085, y+b*.085, top-.0302), (x+a*.165, y+b*.165, ground+.001)],
                             K.rounded_rect((-.015, -.015), (.015, .015), .004, 3), mat, (0, 1, .1)))
    return parts


@K.model
def kalas_bowl(rgb=(.02, .34, .74), r=.0600, h=.0500, low=.0430, wall=.0014, floor=.0075, n=92):
    """Small child's bowl of thin coloured plastic, straight sides, three rings in its floor. Two of them stack: the upper one's foot stands on the lower one's floor, its rim 7.5 mm higher."""
    m = K.material(f'checkerboard_kalas_{rgb[0]:.2f}_{rgb[1]:.2f}', rgb, .25)
    z = np.linspace(.0030, h-.0006, 12)
    f = lambda t: low+(r-low)*t/h
    out = [(0, .0006), (low-.0060, .0006), (low-.0048, 0), (low-.0016, 0), (f(.0012)-.0002, .0012)]+[(f(t), t) for t in z]+[(r-.0004, h)]
    ins = [(r-wall+.0003, h)]+[(f(t)-wall, t) for t in z[:0:-1]]+[(f(floor+.0012)-wall-.0003, floor+.0012), (f(floor)-wall-.0016, floor)]
    return [K.revolve('bowl', out+ins+[(.030, floor), (.0292, floor-.0008), (.0220, floor-.0008), (.0212, floor),
            (.0140, floor), (.0132, floor-.0008), (.0060, floor-.0008), (.0052, floor), (0, floor)], m, n)]


def _beans(path, n=640):
    """Seen from above: brown lentils, dark coffee beans and a few red ones."""
    from PIL import Image, ImageDraw
    r, s = np.random.default_rng(9), 2
    im = Image.new('RGB', (n*s, n*s), (70, 46, 28))
    for k in range(2600):
        x, y, a, kind = r.uniform(0, n*s), r.uniform(0, n*s), r.uniform(0, 180), r.random()
        u, v, c = (31, 24, (168, 124, 78)) if kind < .72 else (46, 31, (52, 34, 27)) if kind < .94 else (34, 26, (205, 34, 20))
        c = np.array(c)*r.uniform(.50, .85)
        t = Image.new('L', (110, 110), 0)
        ImageDraw.Draw(t).ellipse([55-u, 55-v, 55+u, 55+v], fill=255)
        t = t.rotate(a)
        im.paste(tuple(int(min(255, q*.5)) for q in c), (int(x)-55+3, int(y)-55+4), t)
        im.paste(tuple(int(min(255, q)) for q in c), (int(x)-55, int(y)-55), t)
    im.resize((n, n), Image.LANCZOS).save(path, quality=93)
    return path


@K.model
def markers():
    """Four marker pens side by side along x, a red, a black and two blue ones with light barrels; the origin on the table under their middle."""
    light, parts = K.material('checkerboard_pen_white', (.78, .79, .82), .35), []
    for k, (rgb, r, x) in enumerate((((.02, .05, .50), .0062, -.010), ((.03, .07, .42), .0062, .004),
            ((.012, .012, .014), .0056, .014), ((.62, .06, .02), .0050, -.004))):
        ink, y = K.material(f'checkerboard_pen_{k}', rgb, .4), -.0215+.0140*k
        barrel = K.revolve(f'pen_{k}', [(0, -.066), (r*.8, -.066), (r, -.064), (r, .0118), (0, .0118)], light if k < 2 else ink, 20)
        cap = K.revolve(f'cap_{k}', [(0, .012), (r+.0004, .012), (r+.0004, .062), (r*.7, .066), (0, .066)], ink, 20)
        parts += [K.move(m, (x, y, r+.0005), (0, 90, 0)) for m in (barrel, cap)]
    return parts


def _picture(path, size, draw, back=(235, 235, 232)):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', size, back)
    font = lambda n: ImageFont.load_default(n)
    draw(ImageDraw.Draw(im), font)
    im.save(path, quality=92)
    return path


def _walnut(path, n=1024):
    a, b = T._noise(n, n, (9, 220), 3), T._noise(n, n, (3, 40), 5)
    return T._save(path, T._mix([.150, .082, .043], [.32, .185, .105], np.clip(.15+.75*a+.45*(b-.5), 0, 1)))


@K.model
def kitchen_lab(gap=.013, depth=.62, right=1.62, left=2.05, ground=-.92):
    """The same benches in a dark lab kitchen: walnut cupboards above and below a black counter, a steel stove, microwave and fridge, concrete and white walls, posters, stools.
    The origin is on the front corner of the right bench at the gap, z = 0 its top; x into the depth, y to the left."""
    wood, floor = _wood(), K.material('checkerboard_epoxy', (.075, .078, .080), .35)
    black, steel, dim = K.material('checkerboard_black', (.020, .020, .023), .6), K.material('checkerboard_stainless', (.50, .50, .50), .30, .85), K.material('checkerboard_black_steel', (.12, .12, .125), .32, .45)
    walnut, stone, splash = K.material('checkerboard_walnut', rough=.42, image=_walnut(K.TEX/'checkerboard_walnut.jpg')), K.material('checkerboard_counter', (.028, .029, .032), .25), K.material('checkerboard_splash', (.035, .036, .040), .5)
    white, concrete, dark = K.material('checkerboard_white_wall', (.62, .63, .64), .85), K.material('checkerboard_concrete', (.34, .34, .33), .9), K.material('checkerboard_curtain', (.030, .031, .035), .9)
    glass, seat, red = K.material('checkerboard_oven_glass', (.010, .010, .012), .08), K.material('checkerboard_stool_seat', (.60, .42, .24), .5), K.material('checkerboard_stool_red', (.66, .085, .035), .45)
    x0, x1, y0, y1, h = -1.9, 3.20, -3.3, 3.6, 1.95
    parts = bench('right', -right, 0., depth, ground, wood)+bench('left', gap, gap+left, depth, ground, wood)
    parts += [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor, .9, 0), K.box('wall_far_l', (x1, 1.97, ground), (x1+.1, y1+.1, h), concrete), K.box('wall_far_m', (x1, -1.95, ground), (x1+.1, 1.9698, h), splash),
              K.box('wall_far_r', (x1, y0, ground), (x1+.1, -1.9502, h), white), K.box('wall_near', (x0-.1, y0, ground), (x0, y1+.1, h), dark), K.box('wall_left', (x0, y1, ground), (x1, y1+.1, h), dark),
              K.box('wall_right', (x0-.1, y0-.1, ground), (x1+.1, y0, h), white), K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), concrete)]

    def front(name, x, a, b, z, t, pull=None):
        """A cupboard door with its handle, a small upright steel bow at y = pull, or a lying one."""
        out = [K.box(name, (x-.020, a+.002, z+.002), (x-.0002, b-.002, t-.002), walnut, .001, 1)]
        K.box_uv(out[0], 1.4)
        if pull:
            y, zz, up = pull
            s = K.circle(.005, 8)
            way = [(x-.0195, y, zz), (x-.045, y, zz), (x-.045, y, zz+.10), (x-.0195, y, zz+.10)] if up else [(x-.0195, y-.05, zz), (x-.045, y-.05, zz), (x-.045, y+.05, zz), (x-.0195, y+.05, zz)]
            out.append(K.sweep(f'{name}_pull', way, s, steel, (0, 1, .1) if up else (0, .1, 1)))
        return out
    # upper cupboards; the last one on the right stands open
    X = 2.88
    parts += [K.box('upper', (X, -.52, .44), (x1-.0002, 1.95, 1.26), walnut)]
    edges = [1.95, 1.53, 1.12, .70, .285, -.13, -.52]
    for i, (b, a) in enumerate(zip(edges, edges[1:])):
        parts += front(f'upper_{i}', X, a, b, .44, 1.26, ((a+.045) if i % 2 == 0 else (b-.045), .48, True))
    parts += [K.box('open_low', (X, -.86, .44), (x1-.0002, -.5202, .46), walnut), K.box('open_side', (X, -.88, .44), (x1-.0002, -.8602, 1.26), walnut), K.box('open_top', (X, -.86, 1.24), (x1-.0002, -.5202, 1.26), walnut), K.box('open_door', (X-.36, -.885, .44), (X-.0003, -.865, 1.26), walnut),
              K.box('open_0', (X, -.86, .70), (x1-.0002, -.5202, .715), walnut), K.box('open_1', (X, -.86, .97), (x1-.0002, -.5202, .985), walnut)]
    toys = [K.material(f'checkerboard_toy_{i}', c, .5) for i, c in enumerate(((.45, .10, .30), (.35, .36, .50), (.60, .62, .45), (.65, .10, .06)))]
    parts += [K.box(f'toy_{i}', (X+.03, -.80+.12*(i % 2), z+.0002), (X+.20, -.70+.12*(i % 2), z+.12), toys[i], .02, 3) for i, z in enumerate((.985, .715, .715, .46))]
    # base cupboards and counter
    F = 2.58
    parts += [K.box('base_l', (F, .5902, ground+.10), (x1-.0002, 1.24, -.0902), walnut), K.box('base_r', (F, -.90, ground+.10), (x1-.0002, -.2102, -.0902), walnut), K.box('toe', (F+.06, -.90, ground+.0002), (x1-.0002, 1.90, ground+.0998), black),
              K.box('dish', (F-.015, 1.2402, ground+.10), (x1-.0002, 1.90, -.0902), dim, .003, 1), K.box('dish_bar', (F-.045, 1.30, -.19), (F-.0152, 1.84, -.165), steel, .005, 2),
              K.box('counter_l', (F-.035, .5902, -.090), (x1-.0002, 1.92, -.050), stone, .003, 1), K.box('counter_r', (F-.035, -.90, -.090), (x1-.0002, -.2102, -.050), stone, .003, 1)]
    for i, (a, b) in enumerate(((.915, 1.24), (.59, .915))):
        parts += front(f'base_l{i}', F, a, b, ground+.10, -.21, ((a+.04) if i == 0 else (b-.04), -.36, True))
    parts += front('base_ld', F, .59, 1.24, -.21, -.092)
    for i, (a, b) in enumerate(((-.555, -.21), (-.90, -.555))):
        parts += front(f'base_r{i}', F, a, b, ground+.10, -.23, ((a+.04) if i == 0 else (b-.04), -.38, True))+front(f'base_rd{i}', F, a, b, -.23, -.092, ((a+b)/2, -.16, False))
    # stove
    parts += [K.box('stove', (F-.02, -.2098, ground+.03), (x1-.03, .5898, -.055), steel, .003, 1), K.box('oven', (F-.045, -.20, -.66), (F-.0202, .58, -.13), glass, .004, 2), K.box('oven_drawer', (F-.045, -.20, ground+.06), (F-.0202, .58, -.67), steel, .004, 2),
              K.sweep('oven_bar', [(F-.0452, -.14, -.165), (F-.085, -.14, -.165), (F-.085, .52, -.165), (F-.0452, .52, -.165)], K.circle(.011, 12), steel, (0, .1, 1)), K.box('hob', (F, -.205, -.0548), (x1-.04, .585, -.040), glass, .002, 1),
              K.box('knob_bar', (F-.040, -.205, -.115), (F-.0202, .585, -.045), steel, .004, 2)]
    parts += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.019, 0), (.017, .022), (0, .022)], dim, 20), (F-.0402, y, -.080), (0, -90, 0)) for i, y in enumerate((.52, .45, .07, 0, -.07, -.14))]
    for i, (x, y) in enumerate(((2.75, .42), (2.75, -.04), (3.0, .42), (3.0, -.04))):
        parts += [K.box(f'grate_{i}', (x-.10, y-.13, -.0398), (x+.10, y+.13, -.022), black, .004, 1)]
    paper = K.material('checkerboard_paper_note', rough=.8, image=_picture(K.TEX/'checkerboard_oven_note.jpg', (300, 420), lambda d, f: [d.text((150, 60+70*i), s, (40, 40, 45), font=f(42), anchor='mm') for i, s in enumerate(('FOR', 'RESEARCH', 'PURPOSES', 'ONLY'))]))
    note = K.box('oven_note', (F-.0465, .12, -.43), (F-.0452, .33, -.20), paper)
    K.fit_uv(note, (0, -.43), (0, -.20), (1, 2)) if False else K.fit_uv(note, (.33, -.43), (.12, -.20), (1, 2))
    sticky = K.box('sticky', (X-.0212, -.02, .62), (X-.0202, .06, .70), K.material('checkerboard_sticky', (.62, .74, .25), .8))
    parts += [note, sticky, K.box('switch', (x1-.004, .70, .12), (x1-.0002, .93, .27), white)]
    # microwave, fridge, cupboard over it
    parts += [K.box('microwave', (2.70, -.85, -.0498), (3.10, -.30, .24), steel, .004, 2), K.box('microwave_door', (2.692, -.69, -.015), (2.6998, -.33, .215), glass, .002, 1), K.box('microwave_keys', (2.692, -.835, -.015), (2.6998, -.71, .215), dim, .002, 1)]
    parts += [K.box(f'carton_{i}', (2.80, -.83+.01*i, .2402+.045*i), (3.02, -.60+.01*i, .283+.045*i), white, .003, 1) for i in range(3)]
    parts += [K.box('fridge', (2.36, -1.85, ground+.04), (x1-.02, -.93, .86), dim, .006, 2)]
    for i, (a, b) in enumerate(((-1.352, -.932), (-1.85, -1.358))):
        parts.append(K.box(f'fridge_door_{i}', (2.30, a, ground+.06), (2.3598, b, .855), dim, .008, 3))
        y = a+.05 if i == 0 else b-.05
        parts.append(K.sweep(f'fridge_bar_{i}', [(2.2998, y, -.55), (2.245, y, -.52), (2.245, y, .55), (2.2998, y, .58)], K.circle(.011, 10), steel, (0, 1, .1)))
    sheet = K.box('fridge_note', (2.2985, -1.72, .34), (2.2998, -1.46, .60), white)
    parts += [K.box('ice', (2.2960, -1.26, .02), (2.2998, -1.03, .33), glass), K.box('ice_lip', (2.27, -1.26, -.02), (2.2998, -1.03, .0), steel), sheet, K.box('over', (2.62, -1.95, .98), (x1-.0002, -.97, 1.62), walnut)]
    parts += front('over_0', 2.62, -1.46, -.97, .98, 1.62, (-1.42, 1.02, True))+front('over_1', 2.62, -1.95, -1.46, .98, 1.62, (-1.50, 1.02, True))
    # on the counter: kettle, rack with bottles, tubs on the stove
    parts += [K.move(K.revolve('kettle', [(0, 0), (.080, 0), (.078, .10), (.066, .21), (.03, .225), (0, .226)], steel, 40), (2.92, 1.72, -.0498)), K.sweep('kettle_bow', [(2.92, 1.795, .13), (2.92, 1.845, .12), (2.92, 1.85, .02), (2.92, 1.802, 0.)], K.circle(.010, 10), black, (1, 0, 0)),
              K.box('drain', (2.72, 1.16, -.0498), (3.05, 1.45, .045), black, .01, 2), K.box('drain_white', (2.80, 1.20, .0452), (2.98, 1.38, .12), white, .03, 3), K.box('sink', (2.66, .68, -.0498), (3.04, 1.12, -.044), steel, .002, 1),
              K.sweep('tap', K.smooth([(3.08, .90, -.0498), (3.08, .90, .16), (3.02, .90, .22), (2.93, .90, .20), (2.90, .90, .14)], 5), K.circle(.011, 12), steel, (0, 1, .1))]
    yellow, clear = K.material('checkerboard_yellow_lid', (.82, .72, .03), .4), K.material('checkerboard_tub', (.50, .52, .53), .2)
    parts += [K.box('tub_0', (2.70, .18, -.0218), (2.88, .42, .065), clear, .02, 3), K.box('tub_0_lid', (2.69, .17, .0652), (2.89, .43, .085), yellow, .008, 2), K.box('tub_1', (2.66, -.09, -.0218), (2.84, .14, .03), clear, .02, 3),
              K.move(K.revolve('bottle', [(0, 0), (.028, 0), (.027, .14), (.018, .16), (.020, .19), (0, .19)], clear, 24), (3.0, -.06, -.0218))]
    # posters on the concrete, shelves and a screen on a stand to the right, stools
    poster = K.material('checkerboard_poster', rough=.7, image=_picture(K.TEX/'checkerboard_poster.jpg', (420, 520), lambda d, f: [d.rectangle((0, 0, 420, 70), (58, 40, 96))]+[d.rectangle((25+130*(i % 3), 95+100*(i//3), 135+130*(i % 3), 100+100*(i//3)+(30 if i % 2 else 70)), (120+20*(i % 4), 120, 150)) for i in range(12)]))
    for i, (a, b) in enumerate(((2.05, 2.50), (2.58, 3.02))):
        parts.append(K.box(f'poster_{i}', (x1-.003, a, .22), (x1-.0002, b, .80), poster))
        K.fit_uv(parts[-1], (b, .22), (a, .80), (1, 2))
    parts += [K.box('shelf', (2.75, -2.50, ground+.0002), (3.15, -2.02, .55), black, .003, 1), K.box('tv', (1.75, -2.98, -.05), (1.79, -2.08, .50), black, .004, 2), K.box('tv_glass', (1.7488, -2.96, -.03), (1.7498, -2.10, .48), glass), K.box('tv_post', (1.80, -2.56, ground+.05), (1.86, -2.50, .30), black),
              K.box('tv_foot', (1.55, -2.85, ground+.0002), (2.1, -2.2, ground+.0498), black, .005, 1), K.box('exit', (x1-.006, -2.20, 1.02), (x1-.0002, -2.08, 1.14), K.material('checkerboard_exit', (.80, .09, .03), .5))]
    for k, (x, y) in enumerate(((-.30, .35), (-.22, .85), (-.30, 1.45), (.86, 1.1), (.90, -1.1))):
        parts += _stool(f'stool_{k}', x, y, -.24, ground, red, seat)
    lamp = K.material('checkerboard_tube', (1., .985, .955), .5, emit=16.)
    parts += [K.box(f'tube_{i}', (x-.65, y-.07, h-.045), (x+.65, y+.07, h-.0002), lamp) for i, (x, y) in enumerate(((.25, .75), (.25, -.75), (1.75, -.9), (1.75, .8), (-1.0, 0.), (1.7, 2.4)))]
    return K.cut_up(parts)
