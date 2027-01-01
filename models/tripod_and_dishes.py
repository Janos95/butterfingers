"""Rooms and things in which two or three things are put away one after the other."""
from math import cos, pi, sin

import numpy as np

from PIL import Image, ImageDraw

from models import kit as K, textures as T
from models.microwave_and_mugs import shell
from models.compost_trolley import _spoon_part


@K.model
def tripod(r=.0128, axis=.0252, y0=-.115, y1=.258):
    """Folded table tripod lying on a bench, along y: a black tube on a knurled collar at one end and a square ball-head clamp at the other, and a black battery box behind the collar. Fixed."""
    black, knurl = K.material('tripod_tube', (.020, .021, .023), .28), K.material('tripod_knurl', (.045, .046, .05), .6)
    red, plate = K.material('tripod_red', (.62, .10, .03), .5), K.material('tripod_box', (.055, .056, .062), .5)
    tube = K.move(K.revolve('tube', [(0, y0), (r-.001, y0), (r, y0+.001), (r, y1-.001), (r-.001, y1), (0, y1)], black, 28), (0, 0, axis), (-90, 0, 0))
    collar = K.move(K.revolve('collar', [(0, y0-.0602), (.0190, y0-.0602), (.0205, y0-.0587), (.0205, y0-.0317),
            (.0190, y0-.0302), (.0190, y0-.0017), (.0175, y0-.0002), (0, y0-.0002)], knurl, 28), (0, 0, axis), (-90, 0, 0))
    head = K.box('head', (-.030, y1+.0002, .0002), (.030, y1+.062, .052), plate, .004, 2)
    knob = K.move(K.revolve('knob', [(0, 0), (.0085, 0), (.0085, .018), (0, .018)], black, 20), (0, y1+.0622, .034), (-90, 0, 0))
    battery = K.box('battery', (-.080, y0-.110, .0002), (.065, y0-.0604, .040), plate, .004, 2)
    grip = K.move(K.revolve('grip', [(0, 0), (.0075, 0), (.0095, .004), (.0095, .055), (.006, .062), (0, .062)], red, 20), rot=(0, 90, 0))
    return [tube, collar, head, knob, battery, K.move(grip, (-.048, .222, .0098), (0, 0, -20))]


@K.model
def tripod_tumbler(rim=.0366, foot=.0282, height=.0845, wall=.0026, rgb=(.72, .10, .32), n=48):
    """Tapered plastic cup, open at the top, points every 4.5 mm on both sides of its wall."""
    m = K.material(f'tripod_cup_{rgb[0]:.2f}_{rgb[1]:.2f}', rgb, .4)
    side = lambda z: foot+(rim-foot)*z/height
    out = K.densify([(foot-.0012, 0), (side(.0015), .0015), (side(height-.0012), height-.0012)], .0045)
    inn = K.densify([(side(height-.0012)-wall, height-.0012), (side(.006)-wall, .006)], .0045)
    return [K.revolve('cup', [(0, .0010), (foot-.0055, .0010), (foot-.0042, 0)]+out+[(side(height)-.0007, height-.0002),
                              (side(height)-wall+.0007, height-.0002)]+inn+[(foot-wall-.0025, .0034), (0, .0032)], m, n)]


@K.model
def wide_bowl(r=.0576, foot=.0455, height=.0480, wall=.0026, rgb=(.0, .43, .60), n=72):
    """Low plastic bowl with a wide flat floor and a steep side; points every 4.5 mm on both sides of its wall."""
    m = K.material('tripod_blue', rgb, .4)
    out = K.densify([(foot-.0010, .0004), (foot+.0035, .0022), (foot+.0062, .0062), (r-.0030, .0260), (r-.0002, height-.0012)], .0045)
    inn = K.densify([(r-.0002-wall, height-.0012), (r-.0030-wall, .0260), (foot+.0062-wall, .0075), (foot+.0024-wall, .0042), (foot-.004, .0030)], .0045)
    return [K.revolve('bowl', [(0, .0010), (foot-.0070, .0010), (foot-.0052, 0),
                               (foot-.0030, 0)]+out+[(r-.0008, height-.0002),
                               (r+.0006-wall, height-.0002)]+inn+[(0, .0028)], m, n)]


@K.model
def yellow_plate(r=.0920, height=.0135, flat=.0690, t=.0022, rgb=(.60, .74, .05)):
    """Yellow-green plastic plate: a flat middle and a low rim that slopes out."""
    m = K.material('tripod_yellow', rgb, .4)
    top = [(0, t), (flat-.004, t), (flat+.001, t+.0010), (r-.0016, height-.0004), (r-.0008, height)]
    low = [(r, height-.0006), (r-.0002, height-.0016), (flat+.0036, .0012), (flat, 0), (flat-.006, 0), (flat-.008, .0006), (0, .0006)]
    return [K.revolve('plate', top+low, m, 72)]


@K.model
def clear_soap(r=.0365, height=.175):
    """Clear bottle of dish soap with a white pump on it, drawn pale and solid."""
    clear, white = K.material('tripod_clear', (.52, .53, .46), .15), K.material('tripod_pump', (.86, .87, .86), .4)
    b = K.revolve('soap',
                  [(0, .001), (r-.008, .001), (r-.004, 0), (r, .005), (r, height-.035), (r*.86, height-.014), (.0165, height), (0, height)],
                  clear, 36)
    p = K.revolve('pump', [(0, height+.0002), (.0175, height+.0002), (.0175, height+.0230), (.0060, height+.0260),
                           (.0060, height+.0520), (.0095, height+.0530), (.0095, height+.0620),
                           (0, height+.0640)], white, 28)
    K.join(p, K.box('nozzle', (0, -.0055, height+.0535), (.040, .0055, height+.0615), white, .002, 2))
    return [b, p]


@K.model
def red_strip(length=.30):
    """Red plastic strip that lies along the foot of the counter's wall, along y."""
    return [K.box('strip', (-.006, -length/2, .0002), (.006, length/2, .022), K.material('tripod_strip', (.80, .06, .02), .4), .004, 2)]


@K.model
def pink_spoon(length=.175, wide=.0275, rgb=(.62, .03, .17)):
    """Child's spoon of pink plastic, 175 mm long, along x: the round end of the handle at 0, hollow side up, the bowl's bottom on z = 0. The handle narrows from 22 to 10 mm."""
    bowl, loops, n = length-.047, [], 24
    xs = [.0004, .0015, .0035, .0070, .0110]+list(np.linspace(.0155, bowl-.004, 27))+list(np.linspace(bowl, length-.0035, 13))+[length-.0012, length-.0002]
    for x in xs:
        s = np.clip((x-bowl)/(length-bowl), 0, 1)
        w = np.interp(x, (0, .011, .054, .100, bowl-.008, bowl), (.022, .022, .0198, .0145, .0100, .0110))
        if x < .011:
            w *= np.sqrt(max(.02, 1-(1-x/.011)**2))
        if s > 0:
            w = max(.0110*(1-s)**2, wide*np.sqrt(max(.006, 1-((s-.52)/.49)**2)))
        up = np.clip((x-bowl+.012)/.026, 0, 1)
        up = up*up*(3-2*up)
        t = (.0060*(1-up)+.0021*up)*(np.sqrt(max(.1, 1-(1-min(1, x/.005))**2)))
        z, dish = .0085*(1-up)+.00105*up+.0045*np.clip((s-.70)/.30, 0, 1)**2, .0062*np.sin(pi*np.clip(s, 0, 1))
        loop = []
        for k in range(n):
            c, q, e = cos(2*pi*k/n), sin(2*pi*k/n), .30+.25*np.clip((x-.085)/.030, 0, 1)      # nearly flat edges where the jaws press
            y = w/2*np.sign(c)*abs(c)**e
            loop.append((x, y, z+dish*(2*y/w)**2+t/2*np.sign(q)*abs(q)**e))
        loops.append(loop)
    return [K.loft('spoon', loops, K.material(f'tripod_spoon_{rgb[0]:.2f}', rgb, .4))]


@K.model
def grey_tray(gap=False):
    """Grey plastic cutlery tray, 304 x 236 x 48 mm, long side along x, origin under its middle: three long compartments (forks, spoons, knives, from +y) and two short ones, measured in the room camera; the cutlery lies fixed in it. gap: the walls beside the spoons are cut low in their middle, as in the real tray."""
    grey, steel = K.material('tripod_grey', (.23, .24, .25), .5), K.material('ts_steel', (.60, .59, .57), .28, .85)
    blue = K.material('tripod_knife', (.0, .22, .52), .4)
    a, b, h, floor = .152, .118, .048, .003
    body = K.extrude('tray', K.rounded_rect((-a, -b), (a, b), .014, 6), 0, h, grey, .002, 2)
    for i, (p, q) in enumerate((((-a+.005, .0713), (a-.005, b-.005)), ((-a+.005, .0133), (a-.005, .0653)),
                                ((-a+.005, -.0540), (a-.005, .0073)), ((-a+.005, -b+.005), (-.0467, -.0600)),
                                ((-.0407, -b+.005), (a-.005, -.0600)))):
        K.cut(body, K.extrude(f'hole_{i}', K.rounded_rect(p, q, .009, 5), floor, h+.01, grey))
    if gap:
        K.cut(body, K.extrude('gap',
                              [(-.050, h+.01), (-.050, .022), (-.044, .014), (.004, .014), (.040, .030), (.075, .0425), (.105, .0470), (.110, h+.01)],
                              .0060, .0745, grey, axes='xzy'))
    z = floor+.0006
    parts = [body]+[K.move(_spoon_part(name, steel, length, fork=fork), (x, y, z)) for name, length, fork, x, y in
                    (('fork', .190, True, -.075, .0920), ('spoon', .188, False, -.044, .0452), ('spoon_2', .172, False, -.032, -.0870))]
    parts.append(K.box('blue_knife', (-.105, -.0090, z), (.095, .0040, z+.009), blue, .003, 2))
    parts += [K.box(f'knife_{i}', (-.120+.012*i, y, z), (.090+.012*i, y+.012, z+.007), steel, .002, 2) for i, y in enumerate((-.0265, -.0430))]
    return parts


def _bar(name, size, z0, z1, mat, step=.0075, r=.002, wedge=0.):
    """Block of size (along x, along y) round the origin with points every `step`, long edges rounded by r; wedge: how much lower its top lies at the -x end."""
    a, b = size[0]/2, size[1]/2
    ys, xs = np.linspace(-b+r, b-r, max(2, round(2*b/step))+1), np.linspace(-a, a, max(2, round(2*a/step))+1)
    q = r*(1-2**-.5)
    loops = []
    for x in xs:
        top = z1-wedge*(a-x)/(2*a)
        zs = np.linspace(z0+r, top-r, max(1, round((top-z0)/.005))+1)
        loops.append([(x, y, z0) for y in ys]+[(x, b-q, z0+q)]+[(x, b, z) for z in zs]+[(x, b-q, top-q)]+[(x, y,
                       top) for y in ys[::-1]]+[(x, -b+q, top-q)]+[(x, -b, z) for z in zs[::-1]]+[(x, -b+q, z0+q)])
    return K.loft(name, loops, mat)


def _covers(path, front):
    """Worn white paperback cover with red print: a block of small lines (back) or a title of two lines (front). Drawn marks, no real text."""
    w, h, r = 1098, 726, np.random.default_rng(4 if front else 5)
    im = Image.new('RGB', (w, h), (226, 222, 208))
    d, red = ImageDraw.Draw(im), (176, 40, 44)
    if front:
        for k, (x, big) in enumerate(((1010, 30), (950, 44))):                   # the title runs across the short side, at the +x end
            y = 60
            while y < 330:
                n = int(r.integers(12, 26))
                d.rounded_rectangle([x-big//2, y, x+big//2-(0 if r.random() < .3 else big//3), y+n], 5, fill=red if k else (188, 96, 96))
                y += n+7
        d.ellipse([60, 560, 120, 640], outline=(200, 120, 120), width=6)
    else:
        for k in range(20):
            x, y, end = 990-44*k, 80, r.integers(480, 660)
            while y < end:
                n = int(r.integers(8, 44))
                d.rectangle([x-5, y, x+5, y+n], fill=red if k % 2 else (120, 110, 104))
                y += n+9
    a = np.asarray(im, float)/255*(.93+.10*T._noise(h, w, (4, 6), 4))[..., None]
    return T._save(path, a[::-1] if front else a)              # the front is seen from below


@K.model
def white_paperback(size=(.183, .121, .0100)):
    """White paperback with red print, one stiff block; long side along x, the back cover up, the spine at -y; origin in its middle."""
    a, b, t = size[0]/2, size[1]/2, size[2]/2
    page, spine = K.material('tripod_page', (.80, .76, .64), .8), K.material('tripod_spine', (.86, .84, .78), .6)
    back, front = (K.material(f'tripod_{n}', rough=.55, image=_covers(K.TEX/f'tripod_{n}.jpg', n == 'front')) for n in ('back', 'front'))
    ob = K.fit_uv(_bar('book', (2*a, 2*b), -t, t, page, step=.0045, r=.0015), (-a, -b), (a, b))
    K.paint(ob, back, lambda c, n: n.z > .9)
    K.paint(ob, front, lambda c, n: n.z < -.9)
    K.paint(ob, spine, lambda c, n: n.y < -.9)
    return [ob]


@K.model
def dark_remote(size=(.172, .0452, .0170), keys='grey'):
    """Dark grey remote control, long side along x, keys upward; keys='tv': the black one with white, red, yellow, green and blue keys."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    tv = keys == 'tv'
    body = K.material('tripod_tv' if tv else 'tripod_xf', (.022, .022, .024) if tv else (.075, .080, .090), .42)
    key, mark = K.material('tripod_key', (.11, .115, .125), .5), K.material('tripod_mark', (.62, .63, .64), .5)
    parts, r = [_bar('remote', size[:2], 0, h, body, r=.003)], np.random.default_rng(2)
    rows = 14 if tv else 6
    for i in range(rows):
        x = a-.022-i*(.0125 if tv else .0135)-(0 if tv or i < 3 else .058)
        for j in (-1, 0, 1):
            colour = K.material('tripod_yellow_key', (.80, .66, .08),
                                .5) if tv and i == 7 and j == 0 else K.material('tripod_red_key', (.75, .07, .07),
                                .5) if (tv and i in (7, 13) and j == 1) or (not tv and i == 2 and j == 0) else mark if tv or r.random() < .3 else key
            wide = .0030 if tv or colour is mark else .0048
            parts.append(K.box(f'key_{i}_{j}', (x-.0030, j*b*.56-wide, h+.0001), (x+.0030, j*b*.56+wide, h+.0010), colour, .0004, 1))
    return parts


@K.model
def small_side_table(half=(.2110, .2465), rim=.0265, lip=.0300, ground=-.507):
    """Small square mahogany side table whose top lies in a raised frame; origin in the middle of the sunk top, two drawers with ring handles toward -x."""
    red = K.material('tripod_mahogany', (.150, .062, .045), .30)
    dark, brass = K.material('tripod_mahogany_dark', (.085, .036, .028), .45), K.material('tripod_handle', (.10, .07, .05), .4, .5)
    a, b = half
    parts = [K.box('top', (-a+.004, -b+.004, -.018), (a-.004, b-.004, 0), red)]
    line = [(0, .0002), (.0055, lip-.0050), (.0085, lip-.0008), (.0110, lip), (rim-.004, lip), (rim, lip-.006), (rim, .0002)]          # from the inner edge outward
    for name, p, q, n in (('x1', (a, -b), (a, b), (1, 0)), ('x0', (-a, -b), (-a, b), (-1, 0)),
                          ('y1', (-a, b), (a, b), (0, 1)), ('y0', (-a, -b), (a, -b), (0, -1))):
        loops = []
        for end, c in ((1, p), (-1, q)):
            along = (0, end) if n[0] else (end, 0)                                 # mitred corners
            loops.append([(c[0]-n[0]*(rim-u)+along[0]*((rim-u)+.0001), c[1]-n[1]*(rim-u)+along[1]*((rim-u)+.0001), z) for u, z in line])
        parts.append(K.loft(f'rim_{name}', loops, red))
    parts += [K.box('case', (-a+.030, -b+.030, ground+.0002), (a-.030, b-.030, -.0182), dark),
              K.box('foot', (-a+.020, -b+.020, ground), (a-.020, b-.020, ground+.06), red, .006, 2)]
    for i, (p, q) in enumerate(((-.045, -.200), (-.215, -.420))):
        parts.append(K.box(f'drawer_{i}', (-a+.018, -b+.050, q), (-a+.0298, b-.050, p), red, .004, 2))
        parts += [K.box(f'pull_{i}_{j}', (-a+.004, y-.018, (p+q)/2-.012), (-a+.0178, y+.018, (p+q)/2+.012), brass, .005,
                        2) for j, y in enumerate((-.10, .10))]
    return parts


@K.model
def sofa_corner(ground=-.60, light=16., day=7.):
    """Corner of a living room in the arm's own frame: white wall behind the side table, an olive sofa along it on the left, a white door on the right, plank floor, a window far left."""
    g, h = ground, 1.7
    white, trim = K.material('tripod_wall', (.88, .89, .89), .85), K.material('tripod_trim', (.86, .87, .87), .45)
    floor = K.material('tripod_floor', rough=.4, image=_planks(K.TEX/'tripod_floor.jpg'))
    cloth, pillow = K.material('tripod_sofa', (.36, .30, .17), .95), K.material('tripod_pillow', (.80, .79, .74), .9)
    black = K.material('tripod_bag', (.03, .03, .035), .7)
    lamp, sky = K.material('tripod_lamp', (1., .96, .88), .5, emit=light), K.material('tripod_day', (.90, .95, 1.), .3, emit=day)
    x0, x1, y0, y1 = -2.4, .800, -2.4, 2.5
    parts = shell('', x0, x1, y0, y1, h, g, white, floor, 1.2, trim)
    parts += [K.box('skirting', (x1-.014, -.26, g+.0002), (x1-.0002, y1-.0002, g+.14), trim, .003, 1),
              K.box('door', (.09, -.760, g+.0002), (x1-.0002, -.720, h-.0002), trim, .002, 1),
              K.box('jamb', (x1-.10, -.7198, g+.0002), (x1-.06, -.700, h-.0002), trim, .003, 1),
              K.box('window', (-1.6, y1-.010, .15), (.10, y1-.0002, 1.30), sky),
              K.box('window_sill', (-1.66, y1-.05, .11), (.16, y1-.0002, .1498), trim, .003, 1)]
    top = -.060
    parts += [K.box('sofa_base', (-.02, .372, g+.03), (.785, 2.05, -.30), cloth, .03, 3),
              K.box('sofa_arm', (-.03, .345, g+.05), (.785, .575, top), cloth, .06, 4),
              K.box('sofa_arm_far', (-.03, 1.90, g+.05), (.785, 2.10, top), cloth, .06, 4),
              K.box('sofa_back', (.50, .580, -.29), (.790, 1.895, .150), cloth, .08, 4),
              K.box('sofa_seat_0', (-.04, .580, -.295), (.495, 1.235, -.165), cloth, .04, 3),
              K.box('sofa_seat_1', (-.04, 1.240, -.295), (.495, 1.895, -.165), cloth, .04, 3)]
    parts += [K.move(K.box('pillow', (-.05, -.17, -.17), (.05, .17, .17), pillow, .045, 3), (.42, .800, .012), (0, -18, 20)),
              K.box('bag', (.18, 1.30, -.163), (.45, 1.62, .22), black, .05, 3)]
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, h-.03), (x+.25, y+.25, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((-.3, .5), (-1.4, -1.0)))]
    return K.cut_up(parts)


def _planks(path, light=(.50, .27, .11), dark=(.36, .17, .06)):
    """Narrow orange-brown oak planks, along u."""
    n = 1024
    rgb = T._mix(list(light), list(dark), T._noise(n, n, (90, 3), 4))
    v = (np.arange(n)*20//n)
    tone = np.random.default_rng(8).uniform(.82, 1.12, 20)[v][:, None, None]
    gap = ((np.arange(n)*20/n) % 1 < .035)[:, None, None]
    return T._save(path, rgb*tone*np.where(gap, .45, 1.))


def _rod(name, line, r, mat, n=8, up=(0, 0, 1), step=.006):
    """Round bar of radius r along a line of points, at least one ring every `step`."""
    P = [np.array(line[0], float)]
    for q in line[1:]:
        q = np.array(q, float)
        k = max(1, int(np.ceil(np.linalg.norm(q-P[-1])/step)))
        a = P[-1]
        P += [a+(q-a)*i/k for i in range(1, k+1)]
    return K.sweep(name, [tuple(p) for p in P], [(r*cos(2*pi*i/n+pi/n), r*sin(2*pi*i/n+pi/n)) for i in range(n)], mat, up)


@K.model
def white_gas_range(ground=-.905, finger_top=.0260, tip_top=.0205):
    """White gas range, 60 cm wide, in its own frame: origin on the enamel between the two grates, +x to the wall behind it. Two black grates of round bars (each over two burners), low back guard with vents, five knobs, oven door."""
    white, black = K.material('tripod_enamel', (.86, .87, .88), .22), K.material('tripod_grate', (.022, .022, .024), .42)
    dark = K.material('tripod_well', (.018, .018, .02), .6)
    cap, knob = K.material('tripod_burner', (.26, .25, .23), .55, .4), K.material('tripod_knob', (.88, .88, .87), .35)
    gap = K.material('tripod_oven_gap', (.05, .05, .055), .5)
    a0, a1, b, r = -.265, .2985, .300, .0042
    parts = [K.box('body', (a0+.012, -b+.004, ground+.06), (a1, b-.004, -.0302), white, .003, 1),
             K.box('top', (a0, -b, -.030), (a1, b, 0), white, .012, 3),
             K.box('plinth', (a0+.05, -b+.03, ground), (a1-.02, b-.03, ground+.0598), gap)]
    parts += [K.box('guard', (.256, -b, .0002), (a1, b, .112), white, .008, 3)]+[K.box(f'vent_{i}',
                    (.2545, -.075+.0105*i, .030), (.2558, -.071+.0105*i, .052), dark) for i in range(9)]
    front = K.extrude('front', [(a0+.0118, -.0302), (a0-.040, -.052), (a0-.050, -.150), (a0+.0118, -.156)], -b+.002, b-.002, white, axes='xzy')
    parts.append(front)
    parts += [K.box('oven', (a0-.030, -b+.006, -.62), (a0+.0118, b-.006, -.172), white, .008, 2),
              K.box('oven_glass', (a0-.0312, -.19, -.50), (a0-.0302, .19, -.30), dark),
              K.box('drawer', (a0-.030, -b+.006, -.835), (a0+.0118, b-.006, -.632), white, .008, 2)]
    parts += [_rod('oven_bar', [(a0-.072, -.255, -.205), (a0-.072, .255, -.205)], .011, white, 12,
                   step=.03)]+[K.box(f'oven_bar_{i}', (a0-.072, y-.012, -.214), (a0-.0302, y+.012, -.196), white, .003,
                   1) for i, y in enumerate((-.23, .23))]
    for i, y in enumerate((.215, .100, .000, -.100, -.215)):
        k = K.revolve(f'knob_{i}', [(0, 0), (.025, 0), (.024, .008), (.019, .010), (.018, .022), (0, .023)], knob, 28)
        parts.append(K.move(k, (a0-.0466, y, -.098), (0, -84, 0)))
    for s, name in ((1, 'l'), (-1, 'r')):
        m = s*.1744
        lo, hi, c = (-.2135, m-.1130), (.2135, m+.1130), .030
        ring = [(lo[0]+c, lo[1]), (hi[0]-c, lo[1]), (hi[0]-c*.3, lo[1]+c*.3), (hi[0], lo[1]+c), (hi[0], hi[1]-c),
                (hi[0]-c*.3, hi[1]-c*.3), (hi[0]-c, hi[1]), (lo[0]+c, hi[1]), (lo[0]+c*.3, hi[1]-c*.3), (lo[0], hi[1]-c),
                (lo[0], lo[1]+c), (lo[0]+c*.3, lo[1]+c*.3)]
        ring = ring+[ring[0]]
        for i, (p, q) in enumerate(zip(ring, ring[1:])):
            p, q = np.array(p), np.array(q)
            e = (q-p)/np.linalg.norm(q-p)*.0012
            parts.append(_rod(f'frame_{name}{i}', [(*(p-e), r+.0004), (*(q+e), r+.0004)], r, black, step=.02))
        z0, z1, z2 = r+.0004, finger_top-r, tip_top-r                                      # a finger: up from the frame, over the burner, a little down to its tip

        def finger(tag, x, y, dx, dy, length):
            up = [(x, y, z0), (x, y, z1-.006), (x+dx*.002, y+dy*.002, z1-.002), (x+dx*.007, y+dy*.007, z1), (x+dx*length, y+dy*length, z2)]
            parts.append(_rod(f'finger_{name}_{tag}', up, r, black, up=(-dy, dx, 0)))
        for j, x in enumerate((-.175, -.105, -.040, .040, .105, .175)):
            reach = .083 if abs(abs(x)-.105) < .001 else .062
            finger(f'a{j}', x, lo[1], 0, 1, reach)
            finger(f'b{j}', x, hi[1], 0, -1, reach)
        finger('front', lo[0], m, 1, 0, .080)
        finger('back', hi[0], m, -1, 0, .080)
        parts.append(_rod(f'cross_{name}',
                          [(0, lo[1], z0), (0, lo[1], z1-.004), (0, lo[1]+.004, z1), (0, hi[1]-.004, z1), (0, hi[1], z1-.004), (0, hi[1], z0)],
                          r, black, up=(1, 0, 0)))
        parts += [_rod(f'finger_{name}_c{j}', [(x*.02, m, z1), (x*.077, m, z2)], r, black, up=(0, 1, 0)) for j, x in enumerate((-1, 1))]
        for j, x in enumerate((-.105, .105)):
            parts += [K.move(K.revolve(f'well_{name}{j}', [(0, .0002), (.054, .0002), (.053, .0008), (0, .0008)], dark,
                                       40), (x, m, 0)), K.move(K.revolve(f'burner_{name}{j}',
                                       [(0, .001), (.034, .001), (.036, .003), (.034, .0095), (.030, .0112), (0, .0112)],
                                       cap, 36), (x, m, 0))]
    return parts


@K.model
def tripod_steel_bowl(rim=.0870, height=.0880, foot=.0450, power=1.9, lip=.0090, wall=.0020, n=96):
    """Mixing bowl of brushed steel: small flat foot, round side, a flat rim that turns out by lip; points every 4.5 mm on both sides."""
    steel = K.material('tripod_bowl_steel', (.56, .55, .53), .27, .92)
    q, t = rim-lip+wall, .0032
    u = 1-np.cos(np.linspace(0, pi/2, 30))
    out = [(foot+(q-foot)*(1-(1-w)**power)**(1/power), w*height) for w in u if w*height < height-t-.0004]
    out = K.densify([(foot-.004, 0)]+[(foot, .0004)]+out[1:]+[(q, height-t)], .0045)
    inn = [(r-wall, z+wall*max(0., 1-z/.02)) for r, z in out if r-wall > foot-.002]
    top = [(q+.0012, height-t+.0002), (rim-.0010, height-t+.0002), (rim, height-t+.0010), (rim, height-.0008),
           (rim-.0008, height), (q-wall+.0012, height), (q-wall, height-.0010)]
    return [K.revolve('bowl', [(0, 0)]+out+top+inn[::-1]+[(0, wall)], steel, n)]


@K.model
def tripod_steel_spoon(length=.199, wide=.041):
    """Steel table spoon along x, end of the handle at 0, lying on z = 0 on its bowl and the end of its handle, hollow side up; the handle is 10 mm wide where it is held (91 mm from its end)."""
    steel = K.material('ts_steel', (.60, .59, .57), .28, .85)
    neck, n, loops = .134, 24, []
    xs = [.0004, .0020, .0050, .0090, .0135]+list(np.linspace(.018, .066, 11))+list(np.linspace(.069, .117,
            21))+list(np.linspace(.120, neck-.003, 4))+list(np.linspace(neck, length-.004, 15))+[length-.0016, length-.0002]
    for x in xs:
        s = float(np.clip((x-neck)/(length-neck), 0, 1))
        w = np.interp(x, (0, .015, .040, .075, .091, .115, neck), (.021, .021, .0165, .0112, .0100, .0080, .0074))
        if x < .010:
            w *= np.sqrt(max(.03, 1-(1-x/.010)**2))
        t = np.interp(x, (0, .05, .08, neck, neck+.012, length), (.0022, .0028, .0036, .0038, .0022, .0018))
        z = np.interp(x, (0, .015, .050, .090, .118, neck), (.0011, .0018, .0092, .0135, .0135, .0120))
        dish = 0.
        if s > 0:
            w = max(.0074*(1-s)**3, wide*np.sqrt(max(.004, 1-((s-.53)/.50)**2)))
            z, dish = .0120+.0070*s, .0145*np.sin(pi*min(1., s*1.02))**.8
        loop = []
        for k in range(n):
            c, q, e = cos(2*pi*k/n), sin(2*pi*k/n), .3+.3*min(1., 4*s)          # the edge the jaws press on is nearly flat
            y = w/2*np.sign(c)*abs(c)**e
            loop.append((x, y, z-dish*(1-(2*y/w)**2)+t/2*np.sign(q)*abs(q)**e))
        loops.append(loop)
    low = min(p[2] for l in loops for p in l)
    return [K.loft('spoon', [[(x, y, z-low) for x, y, z in l] for l in loops], steel)]


@K.model
def tripod_kettle(r=.098):
    """Whistling kettle of brushed steel with a high black handle; spout toward +x."""
    steel, black = K.material('tripod_bowl_steel', (.56, .55, .53), .27, .92), K.material('tripod_kettle_black', (.018, .018, .02), .4)
    side = [(r*.88, 0), (r*.93, .006), (r*.985, .030), (r, .050), (r*.97, .072), (r*.88, .092), (r*.72, .110),
            (r*.55, .120), (.040, .124), (.036, .128), (.020, .131), (0, .132)]
    parts = [K.revolve('body', [(0, .0005)]+side, steel, 64),
             K.revolve('lid_knob', [(0, .1322), (.006, .1322), (.006, .141), (.013, .146), (.014, .154), (.008, .161), (0, .162)], black, 24)]
    parts.append(K.move(K.revolve('spout', [(0, 0), (.020, 0), (.016, .055), (0, .055)], steel, 24), (r*.72, 0, .088), (0, 48, 0)))
    parts.append(K.move(K.revolve('whistle', [(0, .0552), (.018, .0552), (.018, .070), (.013, .082), (0, .084)], black, 24), (r*.72, 0, .088), (0, 48, 0)))
    arch = [(.066*cos(t), 0, .150+.080*sin(t)) for t in np.linspace(pi+.55, -.55, 26)]
    parts.append(K.sweep('handle', arch,
                         [(.012, -.006), (.012, .006), (.006, .009), (-.006, .009), (-.012, .006), (-.012, -.006), (-.006, -.009), (.006, -.009)],
                         black, (0, 1, 0)))
    return parts


@K.model
def stove_room(ground=-.905, light=12., day=5.):
    """Old small kitchen in the frame of its gas range: cream boards and a white panel behind the range, the white side of a fridge on its left, on the right a beige door and a counter with drawers and a microwave, plank floor."""
    g, h = ground, 1.45
    cream, white = K.material('tripod_cream', (.72, .69, .55), .7), K.material('tripod_panel', (.84, .84, .80), .6)
    trim = K.material('tripod_beige', (.70, .62, .40), .55)
    floor = K.material('tripod_oak', rough=.45, image=_planks(K.TEX/'tripod_oak.jpg', (.36, .24, .12), (.25, .155, .070)))
    fridge, black = K.material('tripod_fridge', (.84, .86, .88), .4), K.material('tripod_oven_gap', (.05, .05, .055), .5)
    lamp, sky = K.material('tripod_lamp', (1., .96, .88), .5, emit=light), K.material('tripod_day', (.90, .95, 1.), .3, emit=day)
    brass, groove = K.material('tripod_brass', (.45, .36, .20), .4, .7), K.material('tripod_groove', (.45, .43, .33), .8)
    x0, x1, y0, y1 = -2.7, .330, -1.85, 2.3
    parts = shell('', x0, x1, y0, y1, h, g, cream, floor, 1.2, white)
    parts += [K.box('panel', (x1-.014, -.420, .195), (x1-.0002, .419, h-.0002), white, .002, 1)]+[K.box(f'groove_{i}',
                    (x1-.0012, y, -.05), (x1-.0002, y+.003, .1948),
                    groove) for i, y in enumerate(np.arange(-.39, .41, .058))]
    parts += [K.box('fridge', (-.36, .425, g+.02), (x1-.03, 1.12, .82), fridge, .012, 3),
              K.box('fridge_split', (-.3612, .428, .30), (-.3602, 1.117, .306), black)]
    parts += [K.box('door', (x1-.030, -1.090, g+.0002), (x1-.0002, -.470, h-.0002), trim, .003, 1),
              K.box('door_panel', (x1-.036, -1.00, .10), (x1-.0302, -.56, .60), K.material('tripod_beige_2', (.76, .69, .47), .55), .002, 1)]
    c = -1.180
    parts += [K.box('counter', (-1.60, y0+.0002, -.040), (x1-.0002, c+.02, 0), K.material('tripod_counter', (.72, .62, .36), .4), .004, 1),
              K.box('cupboard', (-1.60, y0+.0002, g+.0002), (-.16, c, -.0402), white, .003, 1),
              K.box('cupboard_in', (-.1598, y0+.0002, g+.0002), (x1-.0002, c-.30, -.0402), black)]
    for i in range(3):
        for j, (p, q) in enumerate(((-.16, -.060), (-.32, -.175), (-.53, -.335), (-.80, -.545))):
            x = -.60-.45*i
            parts += [K.box(f'drawer_{i}{j}', (x, c+.0002, p), (x+.42, c+.016, q), white, .003, 1),
                      K.move(K.revolve(f'pull_{i}{j}', [(0, 0), (.013, 0), (.010, .016), (0, .018)], brass, 16), (x+.21, c+.0162, (p+q)/2), (-90, 0, 0))]
    parts += [K.box('microwave', (-.28, y0+.05, .0002), (.20, c-.10, .27), fridge, .010, 2),
              K.box('microwave_glass', (-.14, c-.0998, .05), (.17, c-.0985, .23), black, .0004, 1)]
    parts += [K.box('window', (-1.55, y0+.0002, .22), (-.45, y0+.010, 1.15), sky),
              K.box('window_frame', (-1.62, y0+.0002, .16), (-.38, y0+.04, .2198), white, .003, 1)]
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, h-.03), (x+.25, y+.25, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((-.55, .2), (-1.7, -.5)))]
    return K.cut_up(parts)


@K.model
def purple_pump_bottle(r=.0235, body=.137):
    """Pump bottle with a purple sleeve, lying along x: its foot at 0, its axis at z = 0, the nozzle toward -y and a little down. Points every 4.5 mm where the jaws hold it."""
    purple, clear = K.material('tripod_purple', (.085, .020, .20), .35), K.material('tripod_clear_end', (.60, .60, .66), .25)
    white = K.material('tripod_pump', (.86, .87, .86), .4)
    line = [(0, 0), (r-.003, 0), (r-.0006, .001), (r, .003)]
    line = line+K.densify([(r, .003), (r, body)], .0045)[1:]+[(r-.002, body+.006), (.0165, body+.016), (.0135, body+.018),
                          (.0135, body+.030), (.005, body+.032), (.0045, body+.042), (0, body+.042)]
    b = K.revolve('bottle', line, purple, 36)
    K.paint(b, clear, lambda c, n: c.z < .017 or c.z > body-.004)
    K.paint(b, white, lambda c, n: c.z > body+.017 or .024 < c.z < .0285 or .078 < c.z < .0825 or (.092 < c.z < .110 and abs(c.y) < .009 and c.x > 0))
    head = K.box('head', (-.007, -.032, body+.0415), (.007, .007, body+.051), white, .003, 2)
    b = K.join(b, head)
    b.name = 'bottle'
    return [K.move(K.move(b, rot=(0, 0, 15)), rot=(0, 90, 0))]
