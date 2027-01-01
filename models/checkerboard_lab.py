"""Workbenches of DROID's WEIRD lab (November 2023 to January 2024) and the kitchen things on them. The rooms are dark: black curtains, screens, grey carpet."""
from math import cos, pi, sin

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
def open_lab(gap=.018, depth=.62, right=1.45, left=2.05, ground=-.92):
    """The same benches in the open part of the lab: carpet, black shelves and yellow bins to the left, white wall with black panels far behind, desks with screens before it.
    The origin is on the front corner of the left bench at the gap, z = 0 its top; x into the depth, y to the left."""
    wood, carpet = _wood(), K.material('checkerboard_carpet', rough=.95, image=_carpet(K.TEX/'checkerboard_carpet.jpg'))
    black, dark = K.material('checkerboard_black', (.020, .020, .023), .6), K.material('checkerboard_panel', (.030, .032, .040), .85)
    white, alu, screen = K.material('checkerboard_white_wall', (.62, .63, .64), .85), K.material('checkerboard_alu', (.62, .63, .64), .35, .7), K.material('checkerboard_screen', (.008, .008, .010), .12)
    bins, red, seat, desk = K.material('checkerboard_bins', (.80, .74, .03), .5), K.material('checkerboard_stool_red', (.66, .085, .035), .45), K.material('checkerboard_stool_seat', (.60, .42, .24), .5), K.material('checkerboard_desk', (.62, .42, .20), .5)
    x0, x1, y0, y1, h = -1.75, 4.60, -3.3, 2.75, 1.75
    parts = bench('left', 0., left, depth, ground, wood)+bench('right', -right-gap, -gap, depth, ground, wood)
    parts += [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), carpet, .9, 0), K.box('wall_far', (x1, y0, ground), (x1+.1, y1+.1, h), white), K.box('wall_near', (x0-.1, y0, ground), (x0, y1+.1, h), dark),
              K.box('wall_left', (x0, y1, ground), (x1, y1+.1, h), white), K.box('wall_right', (x0-.1, y0-.1, ground), (x1+.1, y0, h), dark), K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white)]
    for k, (a, b) in enumerate(((-3.2, -1.7), (-.85, .15), (.85, 1.75))):
        parts.append(K.box(f'panel_{k}', (x1-.03, a, ground+.1), (x1-.0002, b, h-.10), dark, .004, 1))
    for k, y in enumerate((-.42, -.99, -2.0, .75, 1.35)):
        parts += _stool(f'stool_{k}', .42 if k in (0, 3) else .74, y, -.24, ground, red, seat)
    # black shelf to the left, yellow bins behind the bench
    parts += [K.box('rack_side_0', (.80, 2.18, ground+.0002), (.84, 2.62, 1.05), black), K.box('rack_side_1', (1.95, 2.18, ground+.0002), (1.99, 2.62, 1.05), black)]
    for j in range(5):
        parts.append(K.box(f'rack_{j}', (.8402, 2.18, -.72+.42*j), (1.9498, 2.62, -.69+.42*j), black))
    for j, (x, z, w, c) in enumerate(((.95, .1502, .22, black), (1.30, .1502, .30, alu), (1.05, .5702, .34, black), (1.55, .5702, .25, white), (1.0, -.2698, .4, black))):
        parts.append(K.box(f'thing_{j}', (x, 2.26, z), (x+w, 2.52, z+.17), c, .006, 2))
    for i in range(4):
        for j in range(8):
            z = -.80+.19*j
            tub = K.box(f'bin_{i}_{j}', (2.40+.21*i, 1.95, z), (2.60+.21*i, 2.25, z+.175), bins, .004, 1)
            parts.append(K.cut(tub, K.box('in', (2.412+.21*i, 1.90, z+.012), (2.588+.21*i, 2.238, z+.163), bins)))
    # desks with screens, chairs
    for k, (x, y) in enumerate(((2.55, -.95), (2.75, .55), (2.9, -2.35))):
        parts += [K.box(f'desk_{k}', (x, y-.55, -.20), (x+.70, y+.55, -.17), desk if k else black, .003, 1)]
        for i, (a, b) in enumerate(((.03, -.52), (.62, -.52), (.03, .47), (.62, .47))):
            parts.append(K.box(f'desk_{k}_leg_{i}', (x+a, y+b, ground+.0002), (x+a+.05, y+b+.05, -.2002), black))
        for i, a in enumerate((-.40, .12)):
            parts += [K.box(f'monitor_{k}_{i}', (x+.42, y+a-.12, -.06), (x+.45, y+a+.34, .24), black, .004, 2), K.box(f'image_{k}_{i}', (x+.4190, y+a-.11, -.05), (x+.4198, y+a+.33, .23), screen),
                      K.box(f'monitor_{k}_{i}_foot', (x+.40, y+a+.04, -.1698), (x+.52, y+a+.18, -.0602), black, .003, 1)]
    for k, (x, y) in enumerate(((1.95, -.55), (2.1, .75))):
        parts += [K.box(f'chair_{k}', (x-.23, y-.23, -.50), (x+.23, y+.23, -.44), black, .02, 3), K.box(f'chair_{k}_back', (x-.27, y-.21, -.40), (x-.23, y+.21, .06), black, .015, 3), K.box(f'chair_{k}_spine', (x-.262, y-.03, -.4398), (x-.232, y+.03, -.4002), black),
                  K.box(f'chair_{k}_post', (x-.03, y-.03, ground+.08), (x+.03, y+.03, -.5002), black), K.box(f'chair_{k}_a', (x-.28, y-.025, ground+.02), (x+.28, y+.025, ground+.0798), black, .01, 2)]
    lamp = K.material('checkerboard_tube', (1., .985, .955), .5, emit=16.)
    parts += [K.box(f'tube_{i}', (x-.65, y-.07, h-.045), (x+.65, y+.07, h-.0002), lamp) for i, (x, y) in enumerate(((.25, .75), (.25, -.75), (2.4, -.9), (2.4, 1.0), (-1.0, 0.), (3.8, 0.)))]
    return K.cut_up(parts)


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
def filled_kalas_bowl(rgb=(.045, .50, .075), level=.027, r=.0600, h=.0500, low=.0430, wall=.0014):
    """The same bowl with a mound of lentils and coffee beans in it, of one piece."""
    bowl, f = kalas_bowl(rgb)[0], lambda t: low+(r-low)*t/h-wall-.0003
    food = K.material('checkerboard_beans', rough=.6, image=_beans(K.TEX/'checkerboard_beans.jpg'))
    rows = [(0, .0078), (f(.0100)-.0012, .0078), (f(.0100), .0100), (f(level), level), (f(level)*.86, level+.0030), (f(level)*.6, level+.0052), (f(level)*.3, level+.0058), (0, level+.0062)]
    mound = K.revolve('beans', rows, food, 48)
    K.fit_uv(mound, (-.055, -.055), (.055, .055))
    return [bowl, mound]


@K.model
def small_towel(size=(.155, .20), height=.055, rgb=(.115, .245, .265), seed=2):
    """A small blue-green towel thrown down in folds: a closed lump with a flat bottom, longer along y. Middle at 0."""
    r, m = np.random.default_rng(seed), K.material('small_towel', rgb, .97)
    nx, ny, loops = 45, 36, []
    ph = r.uniform(0, 6.28, 6)
    for i in range(nx):
        u = 2*i/(nx-1)-1
        half = size[1]/2*(1-abs(u)**5)**.4*(.86+.10*sin(2.3*u+ph[0])+.05*sin(7*u+ph[1]))+.004
        top = []
        for j in range(ny):
            v = 2*j/(ny-1)-1
            edge = (1-abs(v)**6)*(1-abs(u)**6)
            fold = .50+.26*sin(6.0*u+2.2*v+ph[2])+.17*sin(9*v-4*u+ph[3])+.12*sin(15*u+5*v+ph[4])
            top.append((size[0]/2*u, half*v+.010*sin(3*u+ph[5]), .0035+height*max(.04, fold)*edge**.5))
        loops.append([(size[0]/2*u, half*v+.010*sin(3*u+ph[5]), 0) for v in np.linspace(1, -1, 10)]+top)
    return [K.loft('towel', loops, m)]


@K.model
def black_level(long=.42, wide=.046, t=.021):
    """Black spirit level lying on its side, longer along x: pale green edges, three windows with yellow-green tubes."""
    black, pale, tube = K.material('checkerboard_level_black', (.03, .032, .035), .45), K.material('checkerboard_level_edge', (.62, .66, .46), .5), K.material('checkerboard_level_tube', (.55, .68, .06), .15)
    body = K.box('level', (-long/2, -wide/2+.0052, 0), (long/2, wide/2-.0052, t), black, .001, 1)
    parts = [body]
    for k, x in enumerate((-.15, 0, .15)):
        K.cut(body, K.box('window', (x-.020, -.011, t-.012), (x+.020, .011, t+.01), black))
        parts.append(K.box(f'tube_{k}', (x-.017, -.005, t-.0118), (x+.017, .005, t-.003), tube, .002, 2))
    return parts+[K.box(f'edge_{s}', (-long/2, s*(wide/2-.0025)-.0025, 0), (long/2, s*(wide/2-.0025)+.0025, t+.0012), pale, .0008, 1) for s in (-1, 1)]


@K.model
def white_dish(r=.068, low=.060, h=.064, wall=.004):
    """White straight dish, half full of coffee beans."""
    white = K.material('white_dish', (.72, .71, .68), .25)
    food = K.material('checkerboard_beans', rough=.6, image=_beans(K.TEX/'checkerboard_beans.jpg'))
    f = lambda z: low+(r-low)*z/h
    beans = K.revolve('dish_beans', [(0, .0052), (f(.0052)-wall-.0004, .0052), (f(.040)-wall-.0004, .040), (.030, .046), (0, .047)], food, 40)
    K.fit_uv(beans, (-.064, -.064), (.064, .064))
    return [K.revolve('dish', [(0, 0), (low-.002, 0), (low, .002), (r, h-.002), (r-.002, h), (r-wall, h-.001), (f(.005)-wall, .005), (0, .005)], white, 56), beans]


@K.model
def spilled_beans(long=.19, wide=.034, n=62, seed=5):
    """Coffee beans spilled in a long low heap, longer along x."""
    r, m, parts = np.random.default_rng(seed), K.material('checkerboard_bean', (.085, .050, .032), .5), []
    prof = [(0, -.0033), (.0026, -.0024), (.0036, 0), (.0026, .0024), (0, .0033)]
    at = []
    while len(at) < n:
        x, y = r.normal(0, long/4.2), r.normal(0, wide/4.5)
        if abs(x) < long/2 and all((x-a)**2+(y-b)**2 > .0104**2 for a, b in at):
            at.append((x, y))
    for i, (x, y) in enumerate(at):
        b = K.revolve(f'bean_{i}', prof, m, 8)
        for v in b.data.vertices:
            v.co.x *= 1.35
        parts.append(K.move(b, (x, y, .0035), (0, 0, float(r.uniform(0, 180)))))
    return parts


@K.model
def checkerboard_red_plate(r=.125, h=.017, rgb=(.62, .025, .020)):
    m = K.material('checkerboard_red_plate', rgb, .22)
    return [K.revolve('plate', [(0, 0), (.070, 0), (.074, .002), (.092, .0060), (r-.002, h-.002), (r, h-.0005), (r-.002, h), (.092, .0092), (.074, .0052), (0, .0048)], m, 72)]


@K.model
def yellow_mug(r=.0405, h=.092, rgb=(.74, .47, .045)):
    m = K.material('yellow_mug', rgb, .3)
    body = K.revolve('mug', [(0, 0), (r-.003, 0), (r, .003), (r, h-.001), (r-.0015, h), (r-.0035, h-.001), (r-.0042, .008), (r-.008, .005), (0, .005)], m, 60)
    arch = [(r-.0015+.030*sin(pi*t)**.7, 0, .020+.052*t) for t in np.linspace(0, 1, 15)]
    return [K.join(body, K.sweep('mug_handle', arch, [(a*.0062, b*.0045) for a, b in K.circle(1., 14)], m, (0, 1, 0)))]


@K.model
def bread_bag(size=(.15, .30, .115)):
    """A loaf in a blue-green plastic bag, its neck tied; longer along y, the neck at -y."""
    blue, tie, clear = K.material('checkerboard_bag_blue', (.035, .165, .215), .18), K.material('checkerboard_bag_tie', (.02, .36, .62), .4), K.material('checkerboard_bag_clear', (.55, .60, .60), .15)
    r, loops = np.random.default_rng(6), []
    for i, y in enumerate(np.linspace(-.49, .49, 23)):
        s = (1-abs(2*y)**4)**.32
        ring = K.oval(0, 0, size[0]/2*s, size[2]/2*(.12+.88*s), size[2]/2*(.12+.88*s), 2.6, 40)
        loops.append([(x*(1+.03*sin(k*.8+i)), size[1]*y, size[2]/2+z*(1+.03*sin(k*1.1+1.7*i)*(z > 0))) for k, (x, z) in enumerate(ring)])
    bag = K.loft('bag', loops, blue)
    K.paint(bag, clear, lambda c, n: c.y > size[1]*.36 or abs(c.x+.02) < .018 and n.z > .5)
    neck = K.loft('neck', [[(w*cos(a), -size[1]/2-d, .045+t*sin(a)) for a in np.linspace(0, 2*pi, 20, endpoint=False)] for d, w, t in ((.001, .016, .012), (.022, .010, .009), (.05, .030, .013), (.10, .055, .012), (.125, .06, .009))], blue)
    return [bag, neck, K.move(K.revolve('tie', [(.0115, -.004), (.0150, -.004), (.0150, .004), (.0115, .004)], tie, 20), (0, -size[1]/2-.020, .045), (90, 0, 0))]


@K.model
def pumpkin(r=.062, h=.082):
    m, stem = K.material('pumpkin', (.86, .30, .015), .5), K.material('checkerboard_stem', (.25, .20, .08), .8)
    loops = []
    for i in range(17):
        a = -pi/2+pi*(i+.35)/16.7
        loops.append([(r*(cos(a)**.8 if cos(a) > 0 else .01)*(1-.09*abs(cos(4*b))**6)*cos(b),
                       r*(cos(a)**.8 if cos(a) > 0 else .01)*(1-.09*abs(cos(4*b))**6)*sin(b),
                       h/2+h/2*sin(a)) for b in np.linspace(0, 2*pi, 64, endpoint=False)])
    return [K.loft('pumpkin', loops, m), K.move(K.revolve('stem', [(0, 0), (.007, 0), (.005, .016), (0, .017)], stem, 10), (0, 0, h+.0003))]


@K.model
def checkerboard_paper_roll(r=.056, h=.27):
    return [K.revolve('roll', [(.019, 0), (r, 0), (r, h), (.019, h)], K.material('checkerboard_paper', (.78, .78, .76), .95), 48)]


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


@K.model
def dustpan(high=.0725, t=.0022):
    """Grey plastic dustpan with a black rubber lip, a comb inside its rim and an open channel as its handle. The lip lies along y at x = 0, the pan goes back to x = .198, the handle to x = .302; the table at z = 0."""
    grey, rubber = K.material('dustpan', (.135, .165, .190), .24), K.material('checkerboard_dustpan_lip', (.010, .010, .012), .4)
    half = [(.0010, .1140, .0065), (.012, .1130, .014), (.029, .1090, .031), (.060, .1045, .048), (.097, .0985, .065),
            (.120, .0960, .0708), (.143, .0915, high), (.158, .0845, high), (.172, .0720, high), (.184, .0555, high),
            (.1925, .0360, high), (.1970, .0170, high), (.1980, 0, high)]
    line = np.array(K.smooth([(x, y, z) for x, y, z in half]+[(x, -y, z) for x, y, z in half[-2::-1]], 8))
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]
    s = np.linspace(0, at[-1], round(at[-1]/.0048)+1)
    line = np.stack([np.interp(s, at, c) for c in line.T], 1)
    way = np.gradient(line[:, :2], axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    inward = np.stack([way[:, 1], -way[:, 0]], 1)
    inward *= np.sign((inward*(np.array([.09, 0])-line[:, :2])).sum(1))[:, None]
    wide = np.interp(line[:, 0], [0, .03, .10, .145, .175, .2], [.0035, .0060, .010, .017, .027, .0285])
    m, p, rows = 15, 6, []
    for (x, y, z), n, w in zip(line, inward, wide):
        q = lambda d, u: (x+n[0]*d, y+n[1]*d, u)
        up = np.linspace(.0006, z-.0008, m)
        rows.append([q(0, u) for u in up]+[q(.0008+(w-.0008)*k/p, z-.0010*k/p) for k in range(p+1)]+[q(w-(w-t)*k/p,
                       z-t-.0010*(1-k/p)) for k in range(p+1)]+[q(t, u) for u in np.linspace(z-t-.0008, .0006, m) if True])
    wall = K.loft('wall', rows, grey)
    inner = [(x+n[0]*.0012, y+n[1]*.0012) for (x, y, _), n in zip(line, inward)]
    floor = K.extrude('floor', [(x, -y) for x, y in inner] if line[0, 1] > 0 else inner, .0002, .0026, grey)
    lip = K.box('lip', (-.0040, -.1140, 0), (.0095, .1140, .0042), rubber, .0008, 1)
    parts = [wall, floor, lip]
    for i in range(16):
        y = -.0675+.0090*i
        if abs(y-.0030) > .0205:
            parts.append(K.box(f'tooth_{i}', (.1580, y-.0013, high-.0033), (.1735, y+.0013, high-.0013), grey, .0006, 1))
    # the handle: two rails over the pan, behind it a channel with an oval hole at its end
    c, b = .0030, .0165
    for k, side in enumerate((-1, 1)):
        rail = [[(x, c+side*b-(side > 0)*.0024, z0), (x, c+side*b+(side < 0)*.0024, z0), (x, c+side*b+(side < 0)*.0024, z1),
                 (x, c+side*b-(side > 0)*.0024, z1)] for x, z0, z1 in ((.1575, .0700, .0745), (.165, .0700, .0800),
                 (.175, .0705, .0880), (.186, .0700, .0930), (.1975, .0700, .0955))]
        parts.append(K.loft(f'rail_{k}', rail, grey))
    rows = []
    for x in np.linspace(.1900, .3020, 24):
        z0, z1 = .0745+.02*(x-.19), .0955+.02*(x-.19)
        u = np.linspace(z0+.0024, z1, 5)
        rows.append([(x, c-b, z) for z in np.linspace(z1, z0+.003, 5)]+[(x, c-b+.003, z0)]+[(x, c+b-.003, z0)]+[(x, c+b,
                      z) for z in np.linspace(z0+.003, z1, 5)]+[(x, c+b-.0024, z) for z in u[::-1]]+[(x, c-b+.0024,
                      z) for z in u])
    channel = K.loft('channel', rows, grey)
    K.cut(channel, K.move(K.extrude('slot', K.subdivide(K.rounded_rect((-.009, -.0038), (.009, .0038), .0037, 6), .004), -.02, .02, grey), (.289, c, .078)))
    return parts+[channel]


@K.model
def checkerboard_kitchen_things():
    """What else stands on the bench of the dustpan recording, all fixed, in the frame of the arm's base with z = 0 on the table: tumbler, lunch bag, paper cups, tub, stacked bowls, ladle, pens, cardboard, clips, bucket, notes, laptop box, speakers, oats, book."""
    col = lambda n, rgb, rough=.5, metal=0.: K.material(f'checkerboard_{n}', rgb, rough, metal)
    white, black, turquoise = col('things_white', (.78, .78, .76)), col('things_black', (.014, .014, .016), .3), col('turquoise', (.045, .46, .56), .3)
    put = lambda ob, x, y, z=.0001, yaw=0: K.move(ob, (x, y, z), (0, 0, yaw))
    parts = [put(K.revolve('tumbler', [(0, 0), (.033, 0), (.035, .003), (.037, .085), (.046, .110), (.0475, .176), (0, .176)], turquoise, 56), .895, .250), put(K.revolve('tumbler_lid', [(0, .1762), (.0475, .1762), (.0475, .184), (.040, .187), (0, .187)], col('smoke', (.10, .10, .11), .15), 56), .895, .250)]
    bag = K.loft('bag', [[(x*a, y*b, z) for x, y in K.rounded_rect((-1, -1), (1, 1), .16, 5)] for z, a, b in ((0, .045, .076), (.004, .050, .080), (.13, .050, .084), (.150, .044, .083))], white)
    parts += [put(bag, .905, .092, yaw=4), put(K.box('bag_lid', (-.052, -.086, .1502), (.052, .086, .160), col('sage', (.45, .52, .33)), .004, 2), .905, .092, yaw=4)]
    for k in range(4):
        cup = [(0, .0005), (.0255, .0005), (.0385, .092), (.0400, .094), (.0385, .0955), (.0365, .094)]+([(.0245, .003), (0, .003)] if k == 3 else [(.0300, .05), (0, .05)])
        parts.append(put(K.revolve(f'cup_{k}', cup, white, 48), .826, .000, .0001+.0082*k)) if k in (0, 3) else parts.append(put(K.revolve(f'cup_{k}', [(.0392, .0900), (.0402, .092), (.0402, .0945), (.0392, .0955)], white, 48), .826, .000, .0001+.0082*k))
    parts.append(K.sweep('cup_stick', [(.826, .005, .06), (.838, -.030, .150)], [(-.007, -.0015), (.007, -.0015), (.007, .0015), (-.007, .0015)], col('orange_stick', (.80, .24, .03)), (1, 0, 0)))
    label = K.material('checkerboard_tub_label', rough=.4, image=_picture(K.TEX/'checkerboard_tub_label.jpg', (600, 160), lambda d, f: [d.ellipse((60+300*i, 20, 160+300*i, 120), (196, 150, 40)) or d.ellipse((190+300*i, 60, 260+300*i, 150), (214, 60, 120)) or d.text((230+300*i, 30), 'oats', (90, 90, 95), font=f(30), anchor='mm') for i in range(2)]))
    parts += [put(K.revolve('tub', [(0, 0), (.036, 0), (.038, .002), (.043, .080), (0, .080)], label, 56), .742, -.048), put(K.revolve('tub_lid', [(0, .0802), (.0455, .0802), (.0455, .089), (.043, .092), (0, .090)], col('lid', (.72, .73, .74), .2), 56), .742, -.048)]
    f = lambda z: .043+.017*z/.052
    for k, rgb in enumerate(((.012, .16, .165), (.20, .05, .12))):
        parts.append(put(K.revolve(f'stack_{k}', [(0, 0), (.041, 0), (.043, .002), (.060, .050), (.0600, .052), (.0582, .052), (.0415, .0035), (0, .0035)] if k == 0 else [(.0595, .0522), (.0605, .0522), (.0625, .083), (.0612, .083), (.0560, .0560), (.050, .0545), (0, .0545), (0, .0522)], col(f'stack_{k}', rgb, .3), 64), .766, -.196))
    # black ladle, two pens, a clip with a ring
    neck = K.smooth([(.7230, -.0650, .020), (.700, -.110, .012), (.688, -.150, .020), (.676, -.210, .0125), (.655, -.268, .0092)], 8)
    parts += [K.sweep('ladle', neck, [(a*.0085, b*.0045) for a, b in K.circle(1., 12)], black, (0, 0, 1)), put(K.revolve('ladle_bowl', [(0, 0), (.012, .001), (.026, .010), (.031, .021), (.029, .022), (.022, .012), (0, .005)], black, 32), .7330, -.0420),
              K.sweep('pen_blue', [(.631, -.2260, .0052), (.700, -.3480, .0052)], K.circle(.0050, 12), col('pen_blue', (.030, .025, .16)), (0, 0, 1)), K.sweep('fob', [(.768, -.283, .0090), (.744, -.350, .0090)], [(a*.0085, b*.0055) for a, b in K.circle(1., 12)], black, (0, 0, 1)),
              K.sweep('marker', [(.700, .501, .0072), (.768, .4715, .0072)], K.circle(.0070, 14), white, (0, 0, 1)), K.sweep('marker_cap', [(.7683, .4714, .0078), (.788, .4628, .0078)], K.circle(.0076, 14), col('marker_blue', (.03, .04, .28)), (0, 0, 1))]
    card = K.extrude('card', K.subdivide([(.561, -.321), (.581, -.373), (.655, -.4700), (.760, -.520), (.815, -.470), (.818, -.438), (.750, -.372), (.690, -.3480)], .03), .0001, .0016, col('card', (.42, .34, .25), .9))
    parts += [card]
    # bag clips, one standing on its edge
    parts += [K.sweep('clip_0', [(.665, -.504, .024), (.486, -.500, .024)], [(-.009, -.022), (.009, -.022), (.009, .022), (-.009, .022)], white, (0, 0, 1)), K.sweep('clip_1', [(.478, -.470, .0112), (.572, -.700, .0112)], [(-.011, -.009), (.011, -.009), (.011, .009), (-.011, .009)], white, (0, 0, 1)),
              K.sweep('clip_2', [(.462, -.510, .0105), (.520, -.672, .0105)], [(-.010, -.006), (.010, -.006), (.010, .006), (-.010, .006)], white, (0, 0, 1)), K.sweep('clip_3', [(.690, -.5235, .021), (.545, -.5195, .021)], [(-.006, -.020), (.006, -.020), (.006, .020), (-.006, .020)], black, (0, 0, 1))]
    parts.append(put(K.revolve('bucket', [(0, 0), (.062, 0), (.065, .003), (.073, .108), (.0735, .111), (.0715, .111), (.0630, .005), (0, .004)], col('bucket', (.60, .57, .52), .35), 64), .618, -.603))
    parts += [K.extrude('note_0', [(.663, -.690), (.600, -.6900), (.590, -.745), (.655, -.752)][::-1], .0001, .0010, col('pink', (.86, .10, .28), .8)), K.extrude('note_1', [(.585, -.870), (.520, -.870), (.520, -.950), (.585, -.950)][::-1], .0001, .0010, col('pink', (.86, .10, .28), .8))]
    # flat black laptop box with cables, speakers, oats, book
    slate = K.material('checkerboard_box_print', rough=.35, image=_picture(K.TEX/'checkerboard_laptop_box.jpg', (640, 400), lambda d, f: [d.text((60, 300), 'your meeting', (190, 190, 195), font=f(34)), d.text((60, 250), 'Meeting OWL Pro', (60, 130, 190), font=f(38))], (24, 25, 28)))
    box = K.extrude('laptop_box', [(.404, -.573), (.330, -.800), (.548, -.872), (.622, -.7000)], .0001, .026, slate)
    K.fit_uv(box, (.33, -.87), (.62, -.57))
    parts += [box]
    for k, (x, y, yaw) in enumerate(((.300, -.640, 12), (.178, -.640, -18))):
        body = K.loft(f'speaker_{k}', [[(px*a, py*b, z) for px, py in K.rounded_rect((-1, -1), (1, 1), .25, 4)] for z, a, b in ((.020, .040, .036), (.14, .040, .036), (.165, .034, .036), (.172, .024, .034))], black)
        parts += [put(body, x, y, yaw=yaw), put(K.box(f'speaker_foot_{k}', (-.045, -.045, 0), (.045, .045, .0198), black, .006, 2), x, y, yaw=yaw), put(K.box(f'speaker_face_{k}', (-.030, .0362, .03), (.030, .0375, .15), col('mesh', (.16, .16, .17), .8)), x, y, yaw=yaw)]
    oats = K.material('checkerboard_oats', rough=.45, image=_picture(K.TEX/'checkerboard_oats.jpg', (400, 560), lambda d, f: [d.text((200, 60), 'STONE MILL', (90, 90, 95), font=f(24), anchor='mm'), d.text((200, 150), 'Rolled Oats', (40, 38, 40), font=f(66), anchor='mm'), d.ellipse((90, 280, 290, 400), (196, 150, 96)), d.ellipse((150, 300, 240, 370), (180, 80, 40))], (216, 214, 206)))
    pack = K.loft('oats', [[(.095*a*px, .045*b*py, z) for px, py in K.rounded_rect((-1, -1), (1, 1), .4, 5)] for z, a, b in ((0, .95, .9), (.01, 1, 1), (.12, 1.02, .95), (.20, 1.02, .55), (.25, 1.03, .14), (.262, 1.03, .10))], oats)
    K.fit_uv(pack, (.0975, 0), (-.0975, .262), (0, 2))
    parts += [put(pack, .215, -.905, yaw=6)]
    book = K.box('book', (-.095, -.130, .0002), (.095, .130, .014), white, .002, 1)
    parts += [put(book, .885, .965, yaw=-14), put(K.box('book_cover', (-.0955, -.112, .0142), (.0955, .112, .0152), K.material('checkerboard_book', rough=.4, image=_picture(K.TEX/'checkerboard_book.jpg', (400, 460), lambda d, f: [d.text((200, 120), 'BREAKING', (225, 225, 230), font=f(44), anchor='mm'), d.text((200, 180), 'THE MARKET', (150, 175, 205), font=f(36), anchor='mm')], (18, 28, 62)))), .885, .965, yaw=-14)]
    return parts


@K.model
def plant_mug():
    """White straight mug with a printed plant, full of lentils; its handle at -y."""
    draw = lambda d, f: [d.text((150+400*i, 40+48*j), s, (40, 42, 40), font=f(44), anchor='mm') for i in range(2) for j, s in enumerate(('PLEASE', 'DO NOT', 'LEAF ME', 'ALONE'))]+[d.polygon([(290+400*i+int(60*cos(a)), 90+int(46*sin(a))), (285+400*i, 150), (296+400*i, 150)], (52, 92, 50)) for i in range(2) for a in np.linspace(pi, 2*pi, 9)]+[d.polygon([(262+400*i, 150), (320+400*i, 150), (310+400*i, 200), (272+400*i, 200)], (176, 122, 66)) for i in range(2)]
    m, food = K.material('plant_mug', rough=.2, image=_picture(K.TEX/'plant_mug.jpg', (800, 230), draw)), K.material('checkerboard_beans', rough=.6, image=_beans(K.TEX/'checkerboard_beans.jpg'))
    glaze = K.material('checkerboard_mug_white', (.80, .80, .77), .2)
    body = K.revolve('mug', [(0, 0), (.036, 0), (.040, .004), (.041, .010), (.041, .057), (.0400, .060), (.0375, .060), (.0365, .057), (.0360, .008), (0, .006)], m, 64)
    K.paint(body, glaze, lambda c, n: n.z > .3 or n.z < -.3 or c.x*n.x+c.y*n.y < 0)
    mound = K.revolve('beans', [(0, .0065), (.0350, .0065), (.0352, .044), (.030, .047), (.015, .049), (0, .0495)], food, 40)
    K.fit_uv(mound, (-.055, -.055), (.055, .055))
    bow = K.sweep('mug_bow', [(0, -.0385-.026*sin(pi*q)**.7, .014+.034*q) for q in np.linspace(0, 1, 13)], [(a*.0055, b*.0040) for a, b in K.circle(1., 12)], glaze, (1, 0, 0))
    return [body, mound, bow]


@K.model
def plush_pumpkin(r=.080, h=.130):
    """Orange plush pumpkin, dark red seams, and a small red ball beside it."""
    orange, seam, ball = K.material('checkerboard_plush_orange', (.58, .125, .001), .95), K.material('checkerboard_plush_seam', (.22, .012, .010), .9), K.material('checkerboard_ball', (.70, .035, .015), .4)
    loops = []
    for i in range(25):
        a = -pi/2+pi*(i+.35)/24.7
        q = cos(a)**.75 if cos(a) > 0 else .01
        loops.append([(r*q*(1-.05*abs(cos(4*b))**10)*cos(b), r*q*(1-.05*abs(cos(4*b))**10)*sin(b), h/2+h/2*sin(a)) for b in np.linspace(0, 2*pi, 144, endpoint=False)])
    body = K.loft('pumpkin', loops, orange)
    K.paint(body, seam, lambda c, n: abs(cos(4*np.arctan2(c.y, c.x))) > .985)
    return [body, K.move(K.revolve('ball', [(.0225*cos(a) if abs(a) < 1.57 else 0, .0225*sin(a)) for a in np.linspace(-pi/2, pi/2, 17)], ball, 32), (.035, .098, .0290))]


@K.model
def long_benches(gap=.007, depth=.62, right=1.45, left=1.55, ground=-.92):
    """The two maple workbenches alone, end to end; the origin on the front corner of the left one at the gap, z = 0 its top, x into the depth, y to the left."""
    wood = _wood()
    return K.cut_up(bench('left', 0., left, depth, ground, wood)+bench('right', -right-gap, -gap, depth, ground, wood))


def _caution(path):
    """A yellow poster: a black triangle with an exclamation mark, one word on a black bar, two pale lines."""
    def draw(d, font):
        d.polygon([(600, 60), (420, 330), (780, 330)], fill=(20, 17, 8))
        d.rounded_rectangle((590, 130, 610, 250), 9, fill=(158, 104, 10))
        d.ellipse((588, 270, 612, 294), fill=(158, 104, 10))
        d.rectangle((70, 370, 1130, 480), fill=(20, 17, 8))
        d.text((600, 425), 'CAUTION', (158, 104, 10), font(100), anchor='mm')
        d.text((600, 555), 'TESTING IN PROGRESS', (176, 128, 44), font(72), anchor='mm')
        d.text((600, 645), 'DO NOT DISTURB', (176, 128, 44), font(72), anchor='mm')
    return _picture(path, (1200, 780), draw, (158, 104, 10))


@K.model
def caution_room(ground=-.92):
    """The lab around the two benches as seen from an arm at (0, 0), z = 0 at the benches' top: a whiteboard on wheels with a yellow CAUTION poster behind them, black screens to its right,
    yellow bins and black racks beyond, a pale wall to the left, round stools."""
    carpet, black = K.material('checkerboard_carpet', rough=.95, image=_carpet(K.TEX/'checkerboard_carpet.jpg')), K.material('checkerboard_black', (.020, .020, .023), .6)
    screen, dark = K.material('checkerboard_screen', (.008, .008, .010), .12), K.material('checkerboard_curtain', (.075, .078, .088), .9)
    white, board, alu = K.material('checkerboard_white_wall', (.62, .63, .64), .85), K.material('checkerboard_board_grey', (.42, .43, .43), .35), K.material('checkerboard_alu', (.62, .63, .64), .35, .7)
    bins, red, seat = K.material('checkerboard_bins', (.80, .74, .03), .5), K.material('checkerboard_stool_red', (.66, .085, .035), .45), K.material('checkerboard_stool_seat', (.60, .42, .24), .5)
    card, violet = K.material('checkerboard_card', (.50, .36, .22), .85), K.material('checkerboard_violet', (.10, .04, .16), .5)
    x0, x1, y0, y1, h = -1.9, 4.2, -3.1, 2.75, 1.75
    parts = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), carpet, .9, 0), K.box('wall_far', (x1, y0, ground), (x1+.1, y1+.1, h), dark), K.box('wall_near', (x0-.1, y0, ground), (x0, y1+.1, h), dark),
             K.box('wall_left', (x0, y1, ground), (x1, y1+.1, h), white), K.box('wall_right', (x0-.1, y0-.1, ground), (x1+.1, y0, h), dark), K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white)]
    # whiteboard with the poster, 1.56 m in front of the arm
    a, b, z0, z1 = -.375, .81, -.78, .415
    parts += [K.box('board', (1.5702, a+.0302, z0+.0302), (1.588, b-.0302, z1-.0302), board), K.box('board_top', (1.56, a, z1-.03), (1.595, b, z1), alu, .003, 1), K.box('board_low', (1.56, a, z0), (1.595, b, z0+.03), alu, .003, 1),
              K.box('board_a', (1.56, a, z0+.0302), (1.595, a+.03, z1-.0302), alu, .003, 1), K.box('board_b', (1.56, b-.03, z0+.0302), (1.595, b, z1-.0302), alu, .003, 1), K.box('board_tray', (1.50, -.16, .325), (1.5598, .30, .337), alu, .002, 1),
              K.box('board_tray_arm', (1.5601, -.05, .325), (1.5698, .19, .337), alu)]
    poster = K.box('poster', (1.5676, -.25, -.255), (1.5698, .62, .325), K.material('checkerboard_caution', rough=.45, image=_caution(K.TEX/'checkerboard_caution.jpg')))
    K.fit_uv(poster, (-.25, -.255), (.62, .325), (1, 2), flip=True)
    parts.append(poster)
    for k, (y, z) in enumerate(((-.225, .300), (-.225, -.232), (.597, .300), (.597, -.232))):
        parts.append(K.box(f'magnet_{k}', (1.5560, y-.022, z-.022), (1.5672, y+.022, z+.022), black, .006, 2))
    for k, y in enumerate((a+.10, b-.13)):
        parts += [K.box(f'board_foot_{k}', (1.33, y, ground+.0002), (1.83, y+.03, ground+.05), alu, .003, 1), K.box(f'board_leg_{k}', (1.565, y, ground+.0502), (1.590, y+.03, z0-.0002), alu)]
    # black screens on their stand to the right of it
    for k, (x, y, w) in enumerate(((1.95, -.95, .52), (1.72, -1.95, .92))):
        parts += [K.box(f'screen_{k}', (x, y, -.28), (x+.05, y+w, .62), black, .004, 2), K.box(f'glass_{k}', (x-.0010, y+.02, -.26), (x-.0002, y+w-.02, .60), screen),
                  K.box(f'screen_{k}_post', (x+.0502, y+w/2-.04, ground+.05), (x+.11, y+w/2+.04, .5), black), K.box(f'screen_{k}_base', (x-.25, y+w/2-.04, ground+.0002), (x+.35, y+w/2+.04, ground+.0498), black)]
    parts += [K.box('desk_right', (.55, -2.75, -.12), (1.45, -1.95, -.09), black, .003, 1)]+[K.box(f'desk_right_leg_{i}', (x, y, ground+.0002), (x+.05, y+.05, -.1202), black) for i, (x, y) in enumerate(((.57, -2.73), (1.38, -2.73), (.57, -2.02), (1.38, -2.02)))]
    parts += [K.box('desk_monitor', (.75, -2.60, -.0898), (1.15, -2.55, .24), black, .004, 2), K.box('desk_device', (1.18, -2.45, -.0898), (1.42, -2.20, .02), white, .006, 2)]
    # yellow bins behind the board, black racks to the left of them, a violet column
    for i in range(5):
        for j in range(6):
            z = -.10+.25*j
            tub = K.box(f'bin_{i}_{j}', (3.05, .55+.30*i, z), (3.35, .835+.30*i, z+.235), bins, .004, 1)
            parts.append(K.cut(tub, K.box('in', (3.0, .562+.30*i, z+.012), (3.338, .823+.30*i, z+.223), bins)))
    parts.append(K.box('bin_rack', (3.02, .52, ground+.0002), (3.38, 2.10, -.1002), alu))
    parts += [K.box('rack_side_0', (.62, 2.30, ground+.0002), (.66, 2.70, 1.35), black), K.box('rack_side_1', (2.10, 2.30, ground+.0002), (2.14, 2.70, 1.35), black), K.box('rack_back', (.6602, 2.66, ground+.0002), (2.0998, 2.70, 1.35), black)]
    for j in range(6):
        parts.append(K.box(f'rack_{j}', (.6602, 2.30, -.72+.40*j), (2.0998, 2.6598, -.69+.40*j), black))
    for j, (x, z, w, c) in enumerate(((.75, .1102, .22, black), (1.10, .1102, .30, alu), (1.6, .1102, .34, card), (.8, .5102, .30, black), (1.45, .5102, .25, white), (1.0, -.2898, .4, black))):
        parts.append(K.box(f'thing_{j}', (x, 2.36, z), (x+w, 2.60, z+.17), c, .006, 2))
    parts += [K.box('door', (-1.25, y1-.03, ground+.0002), (-.40, y1-.0002, 1.25), white, .004, 1), K.box('door_handle', (-.55, y1-.075, .02), (-.44, y1-.0302, .05), black, .004, 1), K.box('door_frame', (-.3998, y1-.05, ground+.0002), (-.30, y1-.0002, 1.35), alu),
              K.move(K.revolve('column', [(0, ground+.0002), (.055, ground+.0002), (.055, 1.2), (0, 1.2)], violet, 24), (1.45, 1.75, 0))]
    # round stools
    for k, (x, y, r) in enumerate(((.31, .76, .125), (.36, 1.09, .125), (1.16, -.33, .165), (1.17, .16, .155))):
        parts.append(K.move(K.revolve(f'stool_{k}_seat', [(0, -.27), (r-.008, -.27), (r, -.262), (r, -.246), (r-.008, -.238), (0, -.238)], seat, 40), (x, y, 0)))
        for i, (p, q) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            parts.append(K.sweep(f'stool_{k}_leg_{i}', [(x+p*.06, y+q*.06, -.2702), (x+p*.11, y+q*.11, ground+.001)], K.rounded_rect((-.013, -.013), (.013, .013), .004, 3), red, (0, 1, .1)))
    lamp = K.material('checkerboard_tube', (1., .985, .955), .5, emit=16.)
    parts += [K.box(f'tube_{i}', (x-.65, y-.07, h-.045), (x+.65, y+.07, h-.0002), lamp) for i, (x, y) in enumerate(((.25, .75), (.25, -.75), (2.4, -.9), (2.4, 1.0), (-1.0, 0.)))]
    return K.cut_up(parts)


@K.model
def caution_things():
    """What stands around on the benches of the CAUTION room and is not touched, in the arm's coordinates, z = 0 at their top: a sheet of paper with a brown basket, a green bag and a tub with a yellow
    lid on it, a tape dispenser, a small black box, and two flat cardboard boxes on the right bench."""
    paper, wicker = K.material('checkerboard_sheet', (.74, .73, .73), .8), K.material('checkerboard_wicker', rough=.8, image=_strands(K.TEX/'checkerboard_wicker.jpg', (.40, .25, .11), (.66, .46, .24)))
    green, yellow, clear = K.material('checkerboard_bag_green', (.02, .26, .10), .35), K.material('checkerboard_tub_yellow', (.85, .62, .03), .4), K.material('checkerboard_tub_clear', (.60, .62, .58), .2)
    black, tape, card = K.material('checkerboard_dispenser', (.018, .018, .020), .45), K.material('checkerboard_tape', (.75, .74, .68), .3), K.material('checkerboard_card', (.50, .36, .22), .85)
    sheet = K.extrude('sheet', [(.396, .532), (.775, .548), (.782, .92), (.398, .90)], 0, .0008, paper)
    bowl = K.revolve('brown_basket', [(0, 0), (.060, 0), (.075, .012), (.108, .052), (.110, .058), (.106, .058), (.071, .016), (.056, .006), (0, .006)], wicker, 48)
    bag = K.move(K.loft('bag', [[(x*w, y*t, z) for x, y in K.circle(1., 24)] for z, w, t in ((0, .085, .035), (.03, .10, .042), (.07, .095, .035), (.10, .10, .010), (.108, .098, .004))], green), (.68, .86, .0010), (0, 0, 20))
    tub = K.loft('tub', [_tub_ring(z, s) for z, s in ((0, .90), (.004, .94), (.040, .97))], yellow)
    top = K.loft('tub_top', [_tub_ring(z, s) for z, s in ((.0402, .97), (.070, 1.), (.072, 1.05), (.080, 1.05), (.092, .90), (.095, .60))], clear)
    lid = K.loft('tub_lid', [_tub_ring(z, s) for z, s in ((.0952, .56), (.097, .52))], yellow)
    parts = [sheet, K.move(bowl, (.520, .795, .0010))]+[bag]+[K.move(p, (.735, .660, .0010), (0, 0, 14)) for p in (tub, top, lid)]
    body = K.extrude('dispenser', [(-.075, 0), (.070, 0), (.078, .018), (.052, .030), (.020, .034), (-.010, .060), (-.045, .062), (-.072, .040)], -.024, .024, black, .003, 2, 'xzy')
    roll = K.revolve('roll', [(.014, -.009), (.030, -.009), (.030, .009), (.014, .009)], tape, 32)
    parts += [K.move(p, (.862, .452, z), (0, 0, -30)) for p, z in ((body, .0002),)]+[K.move(roll, (.846, .4612, .0935), (90, 0, -30)), K.move(K.box('black_box', (-.030, -.022, 0), (.030, .022, .045), black, .004, 2), (.735, .425, .0002), (0, 0, 10))]
    for k, (x, y, long, wide, tall, yaw) in enumerate(((.232, -.728, .30, .20, .095, -19), (.500, -.850, .24, .20, .060, -19))):
        tray = K.box(f'carton_{k}', (-long/2, -wide/2, 0), (long/2, wide/2, tall), card)
        K.cut(tray, K.box('in', (-long/2+.004, -wide/2+.004, .004), (long/2-.004, wide/2-.004, tall+.01), card))
        parts.append(K.move(tray, (x, y, .0002), (0, 0, yaw)))
    return parts


def _tub_ring(z, s, a=.105, b=.068):
    return [(x*s, y*s, z) for x, y in K.oval(0, 0, a, b, b, 2.6, 48)]


def _strands(path, low, high, ribs=44, rows=30, w=2112, h=720):
    """Basket work: flat strands around, over and under upright ribs. u once around, v along the wall."""
    y, x = np.mgrid[:h, :w]
    row, v = (y*rows//h), (y*rows/h) % 1
    u = x*ribs/w
    bump = np.sin(pi*v)**.5*(.62+.38*np.cos(pi*(u+row)))
    tone = T._noise(h, w, (rows, 5), 7)
    return T._save(path, T._mix(list(low), list(high), np.clip(.12+.72*bump+.35*(tone-.5), 0, 1)))


@K.model
def straw_basket(a=.1174, b=.0855, foot=(.092, .069), h=.0555, wall=.0030):
    """An oval basket of pale green-yellow straw, longer along x, with a white paper clip and a small clear pack with a red part and two pens lying in it, fast."""
    straw, rim = K.material('checkerboard_straw', rough=.75, image=_strands(K.TEX/'checkerboard_straw.jpg', (.46, .43, .17), (.90, .87, .58))), K.material('checkerboard_straw_rim', (.70, .70, .42), .7)
    milky, grey, dot = K.material('checkerboard_clip', (.60, .61, .61), .3), K.material('checkerboard_clip_steel', (.55, .55, .56), .25, .9), K.material('checkerboard_clip_dot', (.02, .02, .022), .5)
    n, m, prof = 72, .10, [(0, 0), (.5, 0), (.92, 0), (1., .0025)]+[(1., .0025+(h-.0035)*k/9) for k in range(1, 10)]+[(.99, h), (.955, h-.0006)]+[(.955, .0055+(h-.0065)*k/9) for k in range(8, -1, -1)]+[(.86, .0036), (.5, .0034), (0, .0034)]
    ob = K.revolve('basket', [(r*m, z) for r, z in prof], straw, n)
    for v in ob.data.vertices:
        t = max(0., min(1., v.co.z/h))**.85
        v.co.x *= (foot[0]+(a-foot[0])*t)/m
        v.co.y *= (foot[1]+(b-foot[1])*t)/m
    K.paint(ob, rim, lambda c, m: c.z > h-.0022)
    # the clip: a broad jaw and a handle with a black dot, lying on its side
    jaw = K.extrude('clip_jaw', [(-.040, 0), (.040, 0), (.041, .010), (.016, .020), (.013, .028), (-.013, .028), (-.016, .020), (-.041, .010)], 0, .012, milky, .002, 2)
    grip = K.extrude('clip_grip', [(-.013, .0284), (.013, .0284), (.016, .043), (.010, .050), (-.010, .050), (-.016, .043)], .002, .010, milky, .002, 2)
    knob = K.move(K.revolve('clip_dot', [(0, 0), (.0095, 0), (.0095, .0012), (0, .0012)], dot, 24), (0, .038, .0102))
    parts = [K.move(p, (-.035, .0000, .0040), (0, 0, 19)) for p in (jaw, grip, knob)]
    pack = K.box('pack', (-.030, -.022, 0), (.030, .022, .0040), K.material('checkerboard_pack', (.66, .64, .52), .15), .001, 1)
    bit = K.box('pack_red', (-.0195, -.018, .0042), (-.0125, .012, .0075), K.material('checkerboard_pack_red', (.75, .10, .02), .4), .001, 1)
    # two pens beside them, a blue one with a light barrel and a black one
    parts += [K.move(K.move(p, rot=(90, 0, 0)), (-.0193, -.0230, .0103), (0, 0, 267.3)) for p in checkerboard_pen(cap=(.030, .035, .30), barrel=(.32, .50, .62), r=.0062, thin=.0057, length=.136, lid=.062)]
    parts += [K.move(K.move(p, rot=(90, 0, 0)), (-.0018, -.0350, .0087), (0, 0, 265.5)) for p in checkerboard_pen(cap=(.015, .015, .018), barrel=(.03, .03, .034), r=.0046, thin=.0044, length=.126, lid=.045)]
    return [ob]+parts+[K.move(p, (.048, .018, .0040), (0, 0, -13)) for p in (pack, bit)]


@K.model
def spoon_bowl():
    """White bowl on a small foot with a dark plastic spoon in it, whose handle leans on the rim at +x; of one body."""
    bowl = small_bowl(r=.0887, h=.0712, foot=.0322, rgb=(.80, .79, .78))
    dark = K.material('checkerboard_spoon', (.030, .030, .032), .4)
    line = [(-.036, 0, .0220), (-.033, 0, .0212), (-.024, 0, .0200), (-.012, 0, .0200), (-.002, 0, .0215), (.004, 0, .0240),
            (.050, 0, .0520), (.085, 0, .0735), (.104, 0, .0850)]
    half = [.004, .0105, .0165, .0165, .0105, .0050, .0042, .0062, .0055]
    rows = [[(x, -w, z), (x, 0, z-.0008), (x, w, z), (x, w, z+.0026), (x, 0, z+.0018), (x, -w, z+.0026)] for (x, _, z), w in zip(line, half)]
    return bowl+[K.loft('spoon', rows, dark)]


@K.model
def tall_paper_cup(r=.0459, foot=.0318, h=.1318, wall=.0012, floor=.0200):
    """Tall white paper cup with a rolled rim and a coloured print towards -x. Its pens stand 15 to 25 mm too high for its real floor: something lies below them, so the floor here is higher."""
    def draw(d, font):
        x = 0
        for c, t in zip(((60, 62, 70), (175, 60, 45), (215, 150, 40), (60, 62, 70), (60, 100, 70), (150, 60, 50)), 'Goodly'):
            d.text((800+x, 1165), t, c, font(165))
            x += d.textlength(t, font(165))
    white = K.material('checkerboard_cup_paper', rough=.5, image=_picture(K.TEX/'checkerboard_cup_print.jpg', (2048, 2048), draw, (231, 231, 230)))
    f = lambda z: foot+(r-.0022-foot)*z/h
    zs = np.linspace(.0010, h-.0040, 24)
    prof = [(0, floor-.012), (f(0)-.004, floor-.012), (f(0)-.0034, 0), (f(0), 0)]+[(f(z), z) for z in zs]+[(r-.0004, h-.0034), (r, h-.0018), (r-.0006, h-.0003), (r-.0020, h), (r-.0036, h-.0012)]
    prof += [(f(z)-wall, z) for z in zs[::-1] if z > floor+.0025]+[(f(floor)-wall, floor), ((f(floor)-wall)*.5, floor), (0, floor)]
    return [K.revolve('cup', prof, white, 72)]


@K.model
def checkerboard_pen(cap=(.055, .035, .36), barrel=(.80, .81, .83), end=None, r=.0058, thin=.0053, length=.139, lid=.053, ring=None):
    """A capped pen standing along z, the cap up, the origin in its middle. ring: a lip round the cap."""
    tag = '_'.join(f'{c:.2f}' for c in cap)
    top, light = K.material('checkerboard_pen_'+tag, cap, .35), K.material('checkerboard_barrel_'+'_'.join(f'{c:.2f}' for c in barrel), barrel, .4)
    a, s = length/2, length/2-lid
    lower = [(0, -a), (thin*.55, -a), (thin*.78, -a+.0012)]+[(thin*(.80+.20*min(1., k/3)), -a+.004+(s+a-.0045)*k/16) for k in range(17)]
    upper = [(r, s), (r, s+.0010)]+[(r*(1-.10*k/9), s+.001+(lid-.010)*k/9) for k in range(1, 10)]+[(r*.84, a-.0050), (r*.72, a-.0012), (r*.50, a), (0, a)]
    pen = K.revolve('pen', lower+upper, light, 28)
    K.paint(pen, top, lambda p, n: p.z > s-.0002)
    if end:
        K.paint(pen, K.material('checkerboard_end_'+'_'.join(f'{c:.2f}' for c in end), end, .4), lambda p, n: p.z < -a+.012)
    out = [pen]
    if ring:
        out.append(K.revolve('ring', [(r*1.001, s+.030), (ring, s+.030), (ring, s+.036), (r*1.001, s+.036)], top, 28))
    return out
