"""(DROID): a dark enamel mug and an orange whiteboard marker on the white lab table with blue tape lines (TRI, 25 September 2023)."""
from math import cos, pi, radians, sin

import bpy
from mathutils import Vector
import numpy as np

from models import kit as K
from models.kitchen_island import bar, bowl



def _speckle(path, rgb=(8, 40, 46), n=512):
    """Dark teal enamel with small pale specks."""
    from PIL import Image, ImageDraw
    g = np.random.default_rng(3)
    im = Image.new('RGB', (n, n), rgb)
    d = ImageDraw.Draw(im)
    for x, y, r, c in zip(g.uniform(0, n, 420), g.uniform(0, n, 420), g.choice([1, 1, 1, 2, 2, 3], 420), g.uniform(.25, .8, 420)):
        d.ellipse([x-r, y-r, x+r, y+r], fill=tuple(int(a+(b-a)*c*.6) for a, b in zip(rgb, (120, 170, 170))))
    im.save(path)
    return path


@K.model
def teal_mug(r=.0526, body=.0486, wall=.0046, height=.0915):
    """Straight dark teal speckled mug, 10.5 cm wide, with a thick black rolled rim and a wide strap handle towards +x. Stands on z = 0. Points every 4.5 mm on the wall below the rim."""
    teal = K.material('tape_table_teal', (.05, .17, .19), .22, image=_speckle(K.TEX/'tape_table_teal.png'))
    black = K.material('tape_table_rim', (.012, .016, .022), .12)
    q, lip, c = body-wall, .0036, height-.0036
    mid = .5*(r+q)                                       # the rim's own middle; it is wider than high
    half = .5*(r-q)
    roll = [(mid+half*cos(a), c+lip*sin(a)) for a in np.radians(np.linspace(-62, 180, 14))]
    low = K.densify([(0, .0012), (body-.0120, .0012), (body-.0095, 0), (body-.0075, .0002), (body-.0030, .0022),
                     (body-.0006, .0062), (body, .0100), (body, height-.0095)], .0070)
    inside = K.densify([(q, height-.0040), (q, .034)], .0045)[1:]+[(q-.005+.005*cos(a), .0170-.005*sin(a)) for a in np.linspace(0, pi/2, 5)]+[(0, .0120)]
    mug = K.revolve('mug', low+roll+inside, teal, 72)
    K.paint(mug, black, lambda p, n: p.z > height-.0086 or np.hypot(p.x, p.y) < q+.0010 and p.z > .0045)          # a thick floor (a guess): the marker then rests as high in it as in the pictures
    ear = K.smooth([(body-.0020, .0740), (body+.0120, .0765), (body+.0245, .0690), (body+.0275, .0480), (body+.0215, .0260),
                    (body+.0100, .0135), (body-.0020, .0105)], 6)
    K.join(mug, K.sweep('ear', [(x, 0, z) for x, z in ear], K.rounded_rect((-.0090, -.0028), (.0090, .0028), .0024, 3), teal, (0, 1, 0)))
    return [mug]


def _print(path):
    """Print of the marker, unrolled: along u round the barrel, along v from its white end to the cap."""
    from PIL import Image, ImageDraw, ImageFont
    n, brown, white = 1024, (122, 46, 22), (232, 230, 226)
    im = Image.new('RGB', (n, n), brown)                 # drawn lying, white end at the right
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, n, 210], fill=white)
    d.rectangle([600, 300, 960, 560], outline=white, width=8)
    d.text((780, 430), 'chisel', fill=white, font=ImageFont.load_default(90), anchor='mm')
    d.text((300, 440), 'EXPO', fill=white, font=ImageFont.load_default(230), anchor='mm', stroke_width=7, stroke_fill=white)
    d.text((420, 700), 'low odor   dry erase', fill=(240, 190, 160), font=ImageFont.load_default(64), anchor='mm')
    im.rotate(-90, expand=True).save(path)
    return path


@K.model
def tape_expo_marker(r=.0088, length=.1165, cap=.032, tail=.021):
    """Whiteboard marker lying along x, its orange cap at +x, a brown label, the other end white. The origin is in its middle, on its axis."""
    orange, white = K.material('tape_table_cap', (.86, .27, .05), .3), K.material('expo_white', (.86, .86, .85), .30)
    label = K.material('tape_table_label', rough=.32, image=_print(K.TEX/'tape_table_label.png'))
    a, c = length/2, length/2-cap
    z0, z1 = -a+tail, c-.0060
    line = [(0, -a), (r*.86, -a), (r*.97, -a+.0009), (r, -a+.0025), (r, z0-.0006), (r*.985, z0), (r*.985, z1),
            (r, z1+.0006), (r, c-.0006), (r*.97, c), (r, c+.0006), (r, c+.019), (r*.97, a-.0085), (r*.84, a-.0070),
            (r*.80, a-.0010), (r*.70, a), (0, a)]
    pen = K.revolve('marker', K.densify(line, .0042), white, 36)
    K.paint(pen, orange, lambda q, n: q.z > c+.0002)
    K.paint(pen, label, lambda q, n: z0 < q.z < z1 and abs(n.z) < .3)
    uv, slot, me = pen.data.uv_layers['UVMap'].data, len(pen.data.materials)-1, pen.data
    for p in me.polygons:
        if p.material_index == slot:
            for i in p.loop_indices:
                uv[i].uv = uv[i].uv[0], (me.vertices[me.loops[i].vertex_index].co.z-z0)/(z1-z0)
    K.move(pen, (0, 0, 0), (0, 90, 0))
    return [pen]


def _lines(path, lo, hi, px=900):
    """The white table top over lo..hi in metres with its blue tape lines."""
    from PIL import Image, ImageDraw
    w, h = hi[0]-lo[0], hi[1]-lo[1]
    im = Image.new('RGB', (round(w*px), round(h*px)), (226, 226, 222))
    d = ImageDraw.Draw(im)
    at = lambda x, y: ((x-lo[0])*px, (hi[1]-y)*px)
    for a, b in (((.592, -.329), (.620, hi[1])), ((lo[0], -.329), (.620, -.302))):
        (x0, y1), (x1, y0) = at(*a), at(*b)
        d.rectangle([x0, y0, x1, y1], fill=(38, 74, 178))
    im.save(path)
    return path


@K.model
def tape_table(x0=.100, x1=.878, y0=-1.72, y1=.322, ground=-.68):
    """Long white table with two lines of blue tape that meet in a corner; x along its short side away from the arm, origin under the arm, z = 0 its top."""
    lo, hi = (x0, y0), (x1, y1)
    top = K.extrude('top', K.rounded_rect(lo, hi, .030, 8), -.030, 0,
                    K.material('tape_table_top', rough=.28, image=_lines(K.TEX/'tape_table_table.png', lo, hi)), .003, 2)
    K.fit_uv(top, lo, hi)
    leg = K.material('tape_table_leg', (.30, .31, .32), .5)
    parts = [top]
    for i, y in enumerate((y0+.18, y1-.22)):
        parts += [K.box(f'leg_{i}', (.45, y-.035, ground+.03), (.53, y+.035, -.0302), leg, .004, 1),
                  K.box(f'foot_{i}', (x0+.06, y-.03, ground+.0002), (x1-.06, y+.03, ground+.0298), leg, .004, 1)]
    return parts


@K.model
def tape_lab(ground=-.71, h=2.0):
    """The hall round it: a frosted blind before a window behind the table's near end, grey walls, a dark steel shelf with wooden boards along the far side, a second table and a post with a hazard strip at the far end,
    a black tub and a screen beside the arm. Origin under the arm, z = 0 the table's top."""
    M = K.material
    grey, floor = M('tape_table_wall', (.52, .54, .55), .85), M('tape_table_floor', (.33, .33, .33), .6)
    blind = M('tape_table_blind', (.74, .78, .84), .6, emit=.55)
    dark, board, white = M('tape_table_steel', (.06, .065, .07), .5), M('tape_table_board', (.66, .46, .27), .55), M('tape_table_top2', (.80, .80, .79), .4)
    tub, red, yellow = M('tape_table_tub', (.035, .035, .045), .45), M('tape_table_red', (.45, .05, .04), .6), M('tape_table_yellow', (.85, .66, .06), .5)
    x0, x1, y0, y1, t = -1.7, 2.5, -4.2, 1.10, .08
    parts = [K.box('floor', (x0-t, y0-t, ground-t), (x1+t, y1+t, ground), floor),
             K.box('ceiling', (x0-t, y0-t, h), (x1+t, y1+t, h+t), M('tape_table_ceiling', (.60, .60, .60), .9)),
             K.box('wall_x0', (x0-t, y0-t, ground), (x0, y1+t, h), grey),
             K.box('wall_x1', (x1, y0-t, ground), (x1+t, y1+t, h), grey),
             K.box('wall_y0', (x0, y0-t, ground), (x1, y0, h), grey),
             K.box('wall_y1', (x0, y1, ground), (x1, y1+t, h), grey),
             K.box('blind', (-.55, y1-.03, -.60), (1.75, y1-.004, 1.55), blind)]
    parts += [K.box(f'lamp_{i}', (x-.6, y-.16, h-.04), (x+.6, y+.16, h-.001),
                    M('tape_table_lamp', (1., .98, .95), .5, emit=9.)) for i, (x, y) in enumerate(((.6, -.2), (.6, -2.2)))]
    # shelf along the far side
    for i, y in enumerate((-2.6, -1.3, .05)):
        parts += [K.box(f'post_{i}{j}', (x, y-.04, ground+.0002), (x+.08, y+.04, 1.6), dark) for j, x in enumerate((1.35, 2.05))]
    for i, z in enumerate((-.20, .52, 1.20)):
        parts += [K.box(f'beam_{i}', (1.36, -2.5595, z-.05), (1.42, -1.3405, z), dark),
                  K.box(f'beam_{i}b', (1.36, -1.2595, z-.05), (1.42, .0095, z), dark),
                  K.box(f'boards_{i}', (1.4202, -2.5595, z-.03), (2.049, .0095, z-.006), board)]
    parts += [K.box('red_panel', (1.60, -3.6, ground+.0002), (1.66, -2.75, 1.3), red),
              K.box('table_2', (.05, -3.1, -.10), (.95, -2.15, -.06), white, .01, 2),
              K.box('table_2_foot', (.42, -2.70, ground+.0002), (.58, -2.55, -.1002), dark),
              K.box('grey_box', (.20, -3.0, -.0598), (.80, -2.75, .06), M('tape_table_box', (.34, .35, .37), .6), .008, 2),
              K.box('hazard', (-.05, -1.98, ground+.0002), (.0, -1.93, .16), yellow, .004, 1),
              K.box('note', (-.06, -1.9298, -.05), (.10, -1.926, .06), white)]
    # beside the arm
    parts += [K.box('tub', (-.95, .36, ground+.0002), (-.30, .80, -.05), tub, .02, 3),
              K.box('tub_rim', (-.98, .33, -.0498), (-.27, .83, -.02), tub, .008, 2),
              K.box('screen', (-.85, .845, .02), (-.35, .875, .32), tub, .004, 1),
              K.box('screen_pane', (-.835, .8425, .035), (-.365, .8448, .305), M('tape_table_pane', (.02, .03, .05), .2)),
              K.box('screen_foot', (-.62, .85, ground+.0002), (-.58, .87, .0198), tub)]
    return parts


@K.model
def teaspoon(L=.1340, a=.0210, b=.0145, depth=.0066):
    """Plain steel teaspoon, 134 mm long: the end of the handle at the origin, the bowl towards +x. The bowl's underside and the end of the handle touch z = 0. Points every 4 mm along the handle, where the jaws hold it."""
    m = K.material('tape_table_spoon', (.62, .61, .60), .26, .9)
    H, rim, t = L-2*a, depth+.0012, .0012
    line = [(0, t), (.0012, t+.0003), (.004, t+.0010), (.012, .0030), (.030, .0060), (H*.60, .0085), (H*.82, .0085),
            (H-.003, rim+.0016), (H+.0043, rim+.0001), (H+.0087, rim-.0024)]
    half = [(.0026, .0009), (.0042, t), (.0053, t), (.0055, t), (.0049, t), (.0039, .0015), (.0036, .0018), (.0037, .0018), (.0050, .0014), (.0034, .0012)]
    xs = np.unique(np.r_[[x for x, _ in line], np.arange(.016, H-.006, .004)])
    xs = xs[np.r_[True, np.diff(xs) > .0009]]
    lx = [x for x, _ in line]
    way = [(float(x), 0, float(np.interp(x, lx, [z for _, z in line]))) for x in xs]
    size = [(float(np.interp(x, lx, [w for w, _ in half])), float(np.interp(x, lx, [h for _, h in half]))) for x in xs]
    return [bowl('spoon', L-a, a, b, depth, .0012, m, rim), bar('spoon_grip', way, size, m, 2.6, 1)]


def _flowers(path, n=1024):
    """Print of the mug, unrolled: u round it from the ear, v from its foot to its rim: three orange flowers with olive leaves on cream."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (n, n//2), (226, 220, 204))
    d = ImageDraw.Draw(im)
    for u, v, r, turn in ((.31, .47, 118, 0), (.56, .52, 118, 20), (.79, .47, 118, 8)):
        x, y = u*n, (1-v)*n//2
        for k in range(8):
            a = radians(45*k+turn)
            px, py = x+r*.62*cos(a), y+r*.62*sin(a)
            d.ellipse([px-r*.33, py-r*.33, px+r*.33, py+r*.33], fill=(206, 74, 34))
        d.ellipse([x-r*.55, y-r*.55, x+r*.55, y+r*.55], fill=(206, 74, 34))
        d.ellipse([x-r*.20, y-r*.20, x+r*.20, y+r*.20], fill=(74, 62, 48))
        for a, s in ((60, 1.), (120, .85)):
            q = [(x+r*(1.0+.55*s*t)*cos(radians(a))-w*sin(radians(a)),
                  y+r*(1.0+.55*s*t)*sin(radians(a))+w*cos(radians(a))) for t, w in ((0, 0), (.5, 17), (1.1, 12), (1.5, 0),
                  (1.1, -12), (.5, -17))]
            d.polygon(q, fill=(96, 90, 48))
    im.save(path)
    return path


@K.model
def tall_flower_mug(r=.0403, height=.1018, strap=.0186, wall=.0036):
    """Tall cream mug, 81 mm wide, with orange flowers; its ear, a flat strap 18.6 mm wide, points to +x. Stands on z = 0. The strap has points every 5 mm along it."""
    glaze = K.material('tape_table_mug', rough=.15, image=_flowers(K.TEX/'tape_table_mug.png'))
    plain = K.material('tape_table_mug_plain', (.76, .72, .62), .15)
    f = r-.0030
    out = [(0, .0022), (f-.0060, .0022), (f-.0045, 0), (f-.0015, 0), (f, .0012), (f+.0012, .0060), (r-.0008, .0180),
           (r, .0320)]+[(r, z) for z in np.arange(.040, height-.004, .008)]+[(r, height-.0022)]
    rim = [(r-.0006, height-.0006), (r-wall/2, height), (r-wall+.0006, height-.0006), (r-wall, height-.0022)]
    inn = [(r-wall, .0200), (r-wall-.0030, .0100), (r-wall-.0100, .0066), (0, .0062)]
    mug = K.revolve('mug', out+rim+inn, plain, 72)
    K.paint(mug, glaze, lambda c, n: np.hypot(c.x, c.y) > r-.0012 and .014 < c.z < height-.004)
    uv = mug.data.uv_layers.active or mug.data.uv_layers.new(name='UVMap')
    for p in mug.data.polygons:
        a = np.array([np.arctan2(mug.data.vertices[mug.data.loops[i].vertex_index].co.y,
                                 mug.data.vertices[mug.data.loops[i].vertex_index].co.x) % (2*pi) for i in p.loop_indices])
        a[a < a.max()-pi] += 2*pi
        for i, q in zip(p.loop_indices, a):
            uv.data[i].uv = (q/(2*pi), mug.data.vertices[mug.data.loops[i].vertex_index].co.z/height)
    ear = K.smooth([(r-.0018, .0860), (r+.0130, .0880), (r+.0265, .0815), (r+.0330, .0640), (r+.0305, .0450), (r+.0190, .0300), (r-.0018, .0240)], 5)
    K.join(mug, K.sweep('ear', [(x, 0, z) for x, z in ear], K.rounded_rect((-strap/2, -.0031), (strap/2, .0031), .0026, 3), plain, (0, 1, 0)))
    return [mug]


@K.model
def tape_white_plate(r=.1092, height=.0310, floor=.0110):
    """White china plate, 218 mm wide, deep, curved evenly from its flat middle to its rim. Stands on z = 0."""
    white, t = K.material('tape_table_china', (.78, .76, .71), .18), .0048
    up = [(.050, floor), (.062, floor+.0012), (.074, floor+.0042), (.086, floor+.0090), (.098, floor+.0150), (r-.0022, height-.0010)]
    under = [(a+.0010, z-t) for a, z in up[1:-1]]
    return [K.revolve('plate', [(0, floor-t), (.0500, floor-t), (.0520, .0004), (.0535, 0), (.0565, 0), (.0580, .0006),
                                (.0600, floor-t+.0008)]+under[1:]+[(r-.0004, height-.0034), (r, height-.0014),
                                (r-.0010, height)]+up[::-1]+[(.025, floor), (0, floor)], white, 96)]


@K.model
def plastic_knife(L=.1575):
    """White throw-away knife, 158 mm long: the end of the handle at the origin, the round tip of the blade at +x, the edge towards -y. Outline from the hand's own picture: the handle runs from 16 mm down to a neck of 9 mm, 85 mm from its end, and the blade swells to 15 mm again, faster on the side of its edge; there the jaws take it. Drawn full; points every 4 mm around the neck."""
    m = K.material('tape_table_knife', (.80, .80, .80), .4)
    at = np.array([0, .0015, .006, .030, .050, .0675, .080, .090, .098, .1035, .1135, .124, .140, .150, L-.0035, L-.0008, L])
    back = np.array([.0040, .0060, .0076, .0077, .0068, .0052, .0046, .0045, .0044, .0045, .0060, .0072, .0076, .0076, .0066, .0045, .0035])
    edge = np.array([.0040, .0060, .0076, .0077, .0068, .0052, .0046, .0045, .0047, .0062, .0078, .0077, .0074, .0062, .0020, -.0008, -.0020])
    high = np.array([.0040, .0050, .0056, .0056, .0056, .0056, .0056, .0056, .0055, .0052, .0042, .0034, .0027, .0025, .0023, .0018, .0014])
    xs = np.unique(np.r_[at, np.arange(.066, .122, .004)].round(5))
    u, d, h = (np.interp(xs, at, v) for v in (back, edge, high))
    return [K.loft('knife', [[(float(x), y+float(p-q)/2, z) for y, z in K.oval(0, float(t)/2, float(p+q)/2, float(t)/2,
                               float(t)/2, 5., 24)] for x, p, q, t in zip(xs, u, d, h)], m)]


@K.model
def tape_lemon_things():
    """What lies on the lemon cloth and is not touched, in one body: z = 0 is the cloth, x and y the arm's. Pan with a keyboard on it, tennis ball, scraper, sheet of paper, blue ladle in a black block, two small tubs, a pen, laptop, a box."""
    M, parts = K.material, []
    black, blue = M('tape_table_black', (.022, .022, .025), .4), M('tape_table_ladle', (.015, .045, .30), .4)
    steel = M('tape_table_alu', (.55, .56, .57), .35, .7)

    def add(obs, x, y, z=.0002, turn=0.):
        parts.extend(K.move(o, (x, y, z), (0, 0, turn)) for o in obs)
    add([K.revolve('pan', [(0, 0), (.085, 0), (.098, .006), (.104, .058), (.106, .060), (.101, .060), (.095, .010), (0, .004)], black, 56),
         K.box('pan_grip', (.100, -.013, .040), (.300, .013, .056), black, .006, 3)], .985, .080, turn=62)
    board = [K.box('board', (-.222, -.066, 0), (.222, .066, .018), black, .004, 2)]
    grey = M('tape_table_key', (.05, .05, .055), .35)
    for j in range(5):
        board += [K.box('key', (-.214+.0268*i, -.058+.0235*j, .0182), (-.214+.0268*i+.0222, -.058+.0235*j+.0190, .0230), grey, .0012, 1) for i in range(16)]
    parts.extend(K.move(o, (1.015, .046, .074), (0, -4, -8)) for o in board)
    ball = K.revolve('ball', [(.0328*sin(a) if 0 < a < pi else 0, .0328-.0328*cos(a)) for a in np.linspace(0, pi, 17)],
                     M('tape_table_ball', (.45, .52, .13), .95), 32)
    add([ball], .7715, -.0155)
    add([K.box('block', (-.030, -.026, 0), (.030, .026, .040), black, .004, 2)], .862, -.062, turn=15)
    add([K.box('scraper', (-.165, -.012, 0), (.165, .012, .012), steel, .003, 2)], .888, .164, turn=1.5)
    paper = K.extrude('paper', [(1.176, .262), (1.0146, .150), (.7385, .295), (.9475, .392)][::-1], .0002, .0014, M('tape_table_paper', (.80, .81, .85), .9))
    parts.append(paper)
    add([K.box('case', (-.032, -.030, 0), (.032, .030, .036), black, .004, 2),
         K.box('ladle_grip', (.0322, -.007, .012), (.160, .007, .022), blue, .004, 2),
         K.revolve('scrap', [(0, 0), (.001, 0), (0, .001)], blue, 6)][:2], .985, -.190, turn=-40)
    dish = K.revolve('ladle', [(0, 0), (.022, .003), (.038, .016), (.043, .034), (.040, .034), (.035, .018), (.020, .006), (0, .004)], blue, 40)
    add([dish], 1.139, -.319)
    add([K.revolve('scoop', [(0, 0), (.020, 0), (.029, .024), (.027, .024), (.018, .003), (0, .003)], M('tape_table_teal_scoop', (.10, .42, .46), .5), 36)],
        .919, -.026)
    add([K.revolve('tub', [(0, 0), (.020, 0), (.030, .034), (.028, .034), (.018, .003), (0, .003)], M('tape_table_pink', (.62, .03, .30), .45), 36)],
        1.190, .244)
    pen = K.move(K.revolve('pen', [(0, 0), (.0055, 0), (.0055, .118), (.0020, .132), (0, .132)], M('tape_table_orange_pen', (.82, .17, .03), .4), 20),
                 (0, 0, .0056), (0, 90, 0))
    add([pen], .815, -.150, turn=-26)
    add([K.box('laptop', (-.175, -.120, 0), (.175, .120, .018), M('tape_table_navy', (.030, .036, .075), .4), .006, 3)], 1.500, .150, turn=30)
    add([K.box('carton', (-.055, -.025, 0), (.055, .025, .090), M('tape_table_violet', (.20, .10, .42), .5), .001, 1)], 1.560, .560, turn=-30)
    return parts


def _liner(path, n=512):
    """Blue shelf paper with pale leaf curls."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (n, n), (58, 78, 92))
    d = ImageDraw.Draw(im)
    for i in range(8):
        for j in range(8):
            x, y = 64*i+(32 if j % 2 else 0), 64*j
            d.arc([x+4, y+6, x+44, y+46], 200, 480, fill=(140, 158, 164), width=4)
            d.ellipse([x+20, y+20, x+34, y+40], outline=(140, 158, 164), width=3)
    im.save(path)
    return path


def _tea_sides(path, w=512, h=512):
    """The four sides of the tea carton side by side: address side, tables, back, front with its orange wash."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (4*w, h), (222, 218, 208))
    d = ImageDraw.Draw(im)
    f = lambda s: ImageFont.load_default(s)
    ink, red, orange = (40, 46, 60), (196, 44, 36), (226, 104, 44)
    d.text((150, 60), 'Chai Tea', fill=ink, font=f(54))
    d.text((150, 125), 'MASALA', fill=red,
           font=f(54))
    d.text((120, 185), 'INSTANT CHAI TEA LATTE', fill=ink, font=f(24))
    d.rounded_rectangle((70, 235, 440, 400), 14, outline=(120, 120, 125), width=3)
    for i in range(22):
        d.rectangle((330+4*i, 262, 331+4*i+(i % 3), 340), fill=ink)
    for i in range(5):
        d.rectangle((90, 262+18*i, 200+(i*37) % 60, 267+18*i),
                    fill=(120, 120, 125))
        d.rectangle((150, 420+14*i, 380-(i*29) % 80, 424+14*i), fill=(130, 130, 135))
    for k in (1, 2):
        for c in (0, 1):
            for i in range(17):
                d.rectangle((k*w+50+220*c, 60+17*i, k*w+230+220*c-(i*41) % 70, 65+17*i), fill=(120, 122, 130))
        d.polygon([(k*w, 512), (k*w, 390), (k*w+70, 430), (k*w+110, 512)], fill=orange)
    d.polygon([(3*w, 0), (3*w+330, 0), (3*w+260, 60), (3*w+210, 60), (3*w+190, 170), (3*w+110, 190), (3*w+90, 280), (3*w, 330)], fill=orange)
    d.text((3*w+190, 180), 'Chai Tea', fill=ink, font=f(60))
    d.text((3*w+190, 250), 'MASALA', fill=red, font=f(58))
    d.ellipse((3*w+330, 330, 3*w+450, 470), fill=(150, 90, 60))
    d.ellipse((3*w+350, 345, 3*w+430, 410), fill=(224, 190, 150))
    im.save(path)
    return path


def _tea_lid(path, w=640, h=420):
    """The lid from outside: a dark blue disc between orange corners."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (w, h), (222, 218, 208))
    d = ImageDraw.Draw(im)
    for p in ([(0, 0), (150, 0), (90, 60), (60, 150), (0, 190)], [(w, h), (w-170, h), (w-120, h-70), (w-70, h-150), (w, h-200)]):
        d.polygon(p, fill=(226, 104, 44))
    d.ellipse((200, 60, 480, 340), fill=(32, 34, 84))
    d.text((262, 165), 'Chai Tea', fill=(220, 220, 230), font=ImageFont.load_default(40))
    d.text((560, 300), '20', fill=(40, 46, 60), font=ImageFont.load_default(34))
    im.save(path)
    return path


def _side_uv(ob, a, b, h):
    """Each upright side takes its quarter of the picture; the rest a blank spot."""
    uv = (ob.data.uv_layers.active or ob.data.uv_layers.new()).data
    for f in ob.data.polygons:
        n, c = f.normal, f.center
        out = (c.y < -b+.0008 and n.y < -.5, c.x < -a+.0008 and n.x < -.5, c.y > b-.0008 and n.y > .5, c.x > a-.0008 and n.x > .5)
        k = out.index(True) if True in out else None
        for i in f.loop_indices:
            v = ob.data.vertices[ob.data.loops[i].vertex_index].co
            s = 0 if k is None else ((v.x+a)/2/a, (b-v.y)/2/b, (a-v.x)/2/a, (v.y+b)/2/b)[k]
            uv[i].uv = (.005, .985) if k is None else ((k+min(max(s, .002), .998))/4, v.z/h)


@K.model
def tape_tea_box(a=.0505, b=.0635, h=.1270, wall=.0022):
    """Open carton of instant tea, 101 x 127 x 127 mm, card 2.2 mm as the jaws measured it (its walls are double at the top, 1 mm below). The address is on the side at -y; the lid hangs on the top edge at -x, stands up and leans over the opening. Six sachets of about 24 g stand on the bottom: they are most of its weight and keep it low.
    Origin: the table under its middle. Points every 5 mm on the upper half of the walls, where the jaws hold them."""
    card = K.material('tape_table_tea_card', rough=.55, image=_tea_sides(K.TEX/'tape_table_tea_sides.png'))
    sachet = K.material('tape_table_sachet', (.16, .20, .13), .5)
    def ring(d, z):
        c = [(-a+d, -b+d), (a-d, -b+d), (a-d, b-d), (-a+d, b-d)]
        return [(c[k][0]+(c[(k+1) % 4][0]-c[k][0])*i/n, c[k][1]+(c[(k+1) % 4][1]-c[k][1])*i/n, z) for k, n in enumerate((20, 10, 10, 10)) for i in range(n)]
    up = [0., .03, .055]+[float(z) for z in np.arange(.065, h-.002, .005)]+[h]
    box = K.loft('tea_box', [ring(0, z) for z in up]+[ring(wall if z > .056 else .0010, z) for z in up[:0:-1]]+[ring(.0010, .0022)], card)
    _side_uv(box, a, b, h)
    lid_mat = K.material('tape_table_tea_lid', rough=.55, image=_tea_lid(K.TEX/'tape_table_tea_lid.png'))
    line = K.smooth([(-a+.0012, h-.0008), (-a+.0010, h+.012), (-a+.0070, h+.034), (-a+.0220, h+.054), (-a+.0450, h+.069)], 4)
    loops = []
    for i, p in enumerate(line):
        q, o = line[min(i+1, len(line)-1)], line[max(i-1, 0)]
        t = np.array(q)-np.array(o)
        n = np.array([-t[1], t[0]])/np.hypot(*t)*.0011
        w = b-.0015-(.010 if i == len(line)-1 else .003 if i == len(line)-2 else 0)
        loops.append([(p[0]+n[0], w, p[1]+n[1]), (p[0]+n[0], -w, p[1]+n[1]), (p[0]-n[0], -w, p[1]-n[1]), (p[0]-n[0], w, p[1]-n[1])])
    lid = K.loft('tea_lid', loops, lid_mat)
    uv = (lid.data.uv_layers.active or lid.data.uv_layers.new()).data
    for f in lid.data.polygons:
        for i in f.loop_indices:
            v = lid.data.vertices[lid.data.loops[i].vertex_index].co
            uv[i].uv = ((b-v.y)/2/b, (v.z-h)/.070) if f.normal.x < .1 and f.normal.z > -.3 else (.40, .02)
    bags = [K.move(K.box(f'sachet_{i}', (-.040, -.0055, 0), (.040, .0055, .052), sachet, .002, 1),
                   (0, -.040+.0160*i, .0026), (0, 0, 2*(-1)**i)) for i in range(6)]
    return [box, lid]+bags


@K.model
def purple_cup(r=.0392, foot=.0313, height=.0890, wall=.0020):
    """Plain purple plastic tumbler."""
    m = K.material('tape_table_purple', (.42, .07, .27), .45)
    q = lambda z: foot+(r-foot)*z/height
    return [K.revolve('tumbler', [(0, .0012), (foot-.004, .0012), (foot-.0025, 0), (foot-.0008, 0),
                                  (foot, .0012)]+[(q(z), z) for z in np.arange(.02, height-.004, .012)]+[(r, height-.0008),
                                  (r-wall/2, height),
                                  (r-wall, height-.0008)]+[(q(z)-wall, z) for z in np.arange(height-.012, .018, -.012)]+[(foot-wall, .0045),
                                  (foot-wall-.004, .0030), (0, .0030)], m, 56)]


@K.model
def tape_cupboard():
    """The kitchen of wall_tap_sink with its wall cupboard as it is: a frame with two openings, the left door stands open, the right one hangs on the joint `door` (hinge on its left, opens towards the arm) and has a green glass knob.
    Shelves, jars, cups; a white microwave and a glass on the counter. Origin and axes as there; the wall stands 40 mm further back, as the room cameras of this recording show it."""
    from models.wall_tap import wall_sink_things, wall_tap_sink
    back, parts = .040, []
    for p in wall_tap_sink()[0]+[q for q in wall_sink_things() if q.name not in ('water', 'towel')]:
        if p.name == 'wall_cupboard':
            bpy.data.objects.remove(p)
            continue
        if p.name.split('_')[0] in ('counter', 'edge', 'sink', 'drain', 'cupboards', 'cupboard', 'door', 'knob', 'floor') and p.name != 'floor':
            for v in p.data.vertices:
                v.co.x = v.co.x*(1+back/.49)+(p.location.x*back/.49 if p.location.x else 0)
        K.move(p, (back, 0, 0)) if p.name != 'lever' else setattr(p, 'location', (p.location.x+back, p.location.y, p.location.z))
        parts.append(p)
    paint, wood = K.material('kitchen_paint'), K.material('tape_table_shelf', (.78, .77, .66), .55)
    liner = K.material('tape_table_liner', rough=.6, image=_liner(K.TEX/'tape_table_liner.png'))
    white, dark = K.material('tape_table_mw_white', (.86, .86, .84), .35), K.material('tape_table_mw_black', (.03, .035, .04), .2)
    grey = K.material('tape_table_mw_grey', (.52, .53, .54), .5)
    tile, yellow, cream = K.material('old_tile'), K.material('yellow_tile'), K.material('kitchen_cream')
    b = back-.0005
    # The counter goes on to the left, with the wall behind it.
    parts += [K.box('counter_left', (-.490, 1.0502, -.030), (b, 1.42, .0548), tile),
              K.box('edge_left', (-.552, 1.0502, -.028), (-.4902, 1.42, .055), yellow, .008, 2),
              K.box('cupboards_left', (-.520, 1.0502, -.62), (b, 1.42, -.0302), paint),
              K.box('wall_end', (-.552, 1.4202, -.72), (b, 1.47, 1.75), cream)]
    # Frame, boards and what is behind the doors.
    f0, f1, lo, hi = -.293, -.2742, .397, 1.40
    for n, y0, y1 in (('right', .3452, .3850), ('mid', .7852, .8290), ('left', 1.1900, 1.2300)):
        parts.append(K.box(f'stile_{n}', (f0, y0, lo), (f1, y1, hi), paint, .001, 1))
    parts += [K.box('case_right', (f0, .3250, lo), (b, .3450, hi), paint, .001, 1),
              K.box('case_mid', (f1+.0004, .7980, .4204), (b, .8160, 1.3796), wood),
              K.box('case_left', (f0, 1.2302, lo), (b, 1.2500, hi), paint, .001, 1),
              K.box('case_top', (f1+.0004, .3452, 1.3800), (b, 1.2300, hi), paint),
              K.box('rail_top_r', (f0, .3852, 1.3855), (f1, .7850, hi), paint),
              K.box('rail_top_l', (f0, .8292, 1.3650), (f1, 1.1898, hi), paint),
              K.box('rail_low_l', (f0, .8292, lo), (f1, 1.1898, .4215), paint)]
    for k, (z0, z1) in enumerate(((.400, .420), (.692, .712), (.977, .997))):
        for s, y0, y1 in (('r', .3452, .7978 if k else .8178), ('l', .8162 if k else .8180, 1.2300)):
            parts.append(K.box_uv(K.box(f'board_{k}{s}', (f1+(.0006 if k else .0072), y0, z0), (b, y1, z1), wood if k else liner, .001, 1), .16))
            if not k:
                parts.append(K.box(f'lip_{s}', (f1+.0006, y0, z0), (f1+.0070, y1, z1), paint, .001, 1))
    # The door that opens.
    H = (f0, .7835, 0.)
    door = K.box('door', (0, -.3965, .3995), (.0188, -.0015, 1.3835), paint, .0015, 2)
    K.cut(door, K.box('panel', (-.01, -.3640, .4710), (.0060, -.0470, 1.3150), paint))
    glass, brass = K.material('tape_table_green_glass', (.07, .25, .14), .08), K.material('tape_table_dark_brass', (.12, .10, .07), .4, .7)
    Y, Z = .4110-H[1], .7720
    K.join(door, K.move(K.revolve('rose', [(0, -.001), (.0115, -.001), (.0115, .003), (.0065, .006), (.0065, .016), (0, .016)], brass, 24),
                        (0, Y, Z), (0, -90, 0)))
    def ring(r, x):
        o = [(r*cos(pi*(k+.5)/4), r*sin(pi*(k+.5)/4)) for k in range(8)]
        m = 3
        return [(-x, Y+o[k][0]+(o[(k+1) % 8][0]-o[k][0])*i/m, Z+o[k][1]+(o[(k+1) % 8][1]-o[k][1])*i/m) for k in range(8) for i in range(m)]
    K.join(door, K.loft('knob', [ring(r, x) for r, x in ((.0085, .0105), (.0125, .0125), (.0160, .0160), (.0166, .0195),
            (.0166, .0235), (.0166, .0275), (.0150, .0310), (.0110, .0335), (.0045, .0342))], glass))
    door.name = 'door_right'
    door.location = H
    # The left one stands open; the small white hinges.
    other = K.box('door_left', (-.0188, -.3600, .3995), (0, -.0015, 1.3620), paint, .0015, 2)
    parts.append(K.move(other, (f0-.0002, 1.1900, 0), (0, 0, -98)))
    for z in (.515, 1.26):
        parts.append(K.box(f'hinge_{round(z*100)}', (f0-.0022, .7880, z-.020), (f0-.0002, .8060, z+.020), white, .0008, 1))
    # Inside, right: tumblers, a jar, glasses and mugs above; left: jars, packets, an oat tin.
    teal, clear = K.material('tape_table_teal', (.03, .20, .18), .3), K.material('tape_table_clear', (.52, .58, .56), .12)
    red = K.material('tape_table_red', (.55, .07, .06), .5)
    brown, blue = K.material('tape_table_brown', (.10, .055, .03), .35), K.material('tape_table_navy', (.10, .13, .24), .5)
    orange, paper = K.material('tape_table_orange', (.85, .33, .05), .55), K.material('tape_table_paper', (.80, .79, .74), .7)
    def pot(name, x, y, z, r, h, m, top=None, cap=.018):
        parts.append(K.move(K.revolve(name, [(0, 0), (r*.93, 0), (r, .003), (r, h-.003), (r*.95, h), (0, h)], m, 28), (x, y, z)))
        if top:
            parts.append(K.move(K.revolve(name+'_cap', [(0, 0), (r*.75, 0), (r*.75, cap), (0, cap)], top, 24), (x, y, z+h+.0002)))
    for i, y in enumerate((.405, .485, .565)):
        pot(f'tumbler_{i}', -.045, y, .4202, .036, .150, teal)
    pot('salt', -.120, .7700, .4202, .0190, .090, clear, white)
    for i, (x, y, r, h, m) in enumerate(((-.19, .43, .032, .12, clear), (-.19, .51, .032, .12, clear),
            (-.20, .595, .038, .10, paper), (-.18, .70, .040, .11, grey), (-.08, .46, .034, .12, clear),
            (-.08, .62, .036, .12, blue))):
        pot(f'shelf_{i}', x, y, .7122, r, h, m)
    for i, (x, y, r, h, m) in enumerate(((-.18, .44, .034, .13, teal), (-.18, .52, .034, .13, teal), (-.17, .66, .040, .12, clear))):
        pot(f'high_{i}', x, y, .9972, r, h, m)
    for i, (x, y, r, h, m, c) in enumerate(((-.20, .860, .025, .185, brown, brown), (-.22, .915, .022, .110, brown, red),
            (-.19, .965, .020, .120, paper, orange), (-.17, 1.02, .034, .130, brown, brown),
            (-.22, 1.095, .036, .120, orange, white), (-.12, 1.15, .030, .150, red, white))):
        pot(f'jar_{i}', x, y, .4202, r, h, m, c)
    for i, (x, y, r, h, m, c) in enumerate(((-.20, .880, .050, .185, red, None), (-.21, .965, .026, .120, paper, None),
            (-.19, 1.045, .046, .095, brown, teal), (-.17, 1.150, .045, .120, blue, None))):
        pot(f'tin_{i}', x, y, .7122, r, h, m, c)
    parts += [K.box('oats_band', (-.2510, .835, .745), (-.2490, .925, .800), paper),
              K.box('packet_a', (-.24, .90, .9972), (-.10, 1.01, 1.17), orange, .01, 2),
              K.box('packet_b', (-.23, 1.03, .9972), (-.10, 1.17, 1.13), blue, .02, 2)]
    # Microwave: a body, a bulging door with its black oval, a panel with keys. It stands 12 degrees askew.
    mw = [K.box('mw_body', (.0002, .0, .008), (.300, .470, .262), white, .006, 2),
          K.extrude('mw_front', [(0, 0)]+[(-.034*sin(pi*(.12+.76*k/16))**1.0+.010, .470*k/16) for k in range(17)]+[(0, .470)], .008, .262, white, 0.),
          K.box('mw_feet', (.02, .02, 0), (.28, .45, .0078), dark),
          K.box('mw_panel', (-.0170, .016, .040), (-.0060, .094, .238), white, .003, 1),
          K.box('mw_screen', (-.0180, .028, .200), (-.0165, .082, .226), dark)]
    mw.append(K.move(K.extrude('mw_window', [(.150*cos(q), .082*sin(q)) for q in np.linspace(0, 2*pi, 40, endpoint=False)], 0, .004, dark),
                     (-.0215, .285, .135), (90, 0, 90)))
    for i in range(12):
        mw.append(K.box(f'mw_key_{i}', (-.0182, .030+.019*(i % 3), .180-.022*(i//3)), (-.0168, .043+.019*(i % 3), .192-.022*(i//3)), grey))
    parts += [K.move(p, (-.262, .806, .0552), (0, 0, 12)) for p in mw]
    # A glass, a teal cup on its side and a wrapper on the counter.
    pot('glass', -.205, .615, .0552, .0330, .120, clear)
    parts.append(K.move(K.revolve('fallen_cup', [(0, 0), (.030, 0), (.040, .115), (.037, .115), (.027, .004), (0, .004)], teal, 32),
                        (-.150, .690, .0952), (0, 86, 28)))
    wrap = K.material('tape_table_wrap', (.44, .60, .50), .3)
    parts.append(K.move(K.box('wrapper', (-.055, -.028, 0), (.055, .028, .016), wrap, .007, 3), (-.170, .505, .0552), (0, 0, -40)))
    return parts+[door], {'door_right': dict(joint='hinge', axis=[0., 0., -1.], limits=[0., radians(125)], q0=0.)}


def _rod(name, line, half, m, power=2., n=16):
    """A rod through points in space, its section an oval (half width level, half height)."""
    P, loops = [Vector(p) for p in line], []
    for i, p in enumerate(P):
        t = (P[min(i+1, len(P)-1)]-P[max(i-1, 0)]).normalized()
        side = t.cross(Vector((0, 0, 1)) if abs(t.z) < .9 else Vector((1, 0, 0))).normalized()
        up = side.cross(t)
        loops.append([tuple(p+side*a+up*b) for a, b in K.oval(0, 0, half[0], half[1], half[1], power, n)])
    return K.loft(name, loops, m)


@K.model
def plush_radish(r=.0330):
    """Soft toy radish, 180 mm long: the white tip at +x, red body 66 mm thick, three grey-green cloth leaves on short stems at -x. The origin is in the middle of its body. Between body and stems it is pressed flat, 15 mm thick (y), 50 mm high:
    the jaws squeeze the soft body to that in the video, here it is so from the start. Points every 4 mm there."""
    path = K.TEX/'tape_table_radish.png'
    from PIL import Image
    red, white = np.array([176, 44, 20.]), np.array([214, 204, 194.])
    w = np.clip((np.linspace(0, 1, 128)-.62)/.20, 0, 1)[None, :, None]
    Image.fromarray(np.repeat(red*(1-w)+white*w, 8, 0).astype('uint8')).save(path)
    skin, leaf = K.material('tape_table_radish_skin', rough=.95, image=path), K.material('tape_table_radish_leaf', (.25, .30, .24), .95)
    line = [(-.0410, .0050, .008, .009), (-.0385, .0070, .015, .017), (-.0340, .0075, .0215, .0240),
            (-.0285, .0075, .0225, .0265), (-.0240, .0075, .0230, .0280), (-.0195, .0075, .0235, .0290),
            (-.0150, .0075, .0245, .0300), (-.0105, .0075, .0265, .0310),
(-.0070, .0120, .0290, .0318), (-.0040, .0185, .0302, .0322), (.0, .0245, .0312, .0325), (.0060, .0300, .0322, r),
(.0120, .0325, .0327, r), (.0170, r, r, r), (.0230, .0310, .0310, .0310), (.0290, .0255, .0255, .0255),
(.0350, .0180, .0180, .0180), (.0400, .0105, .0105, .0105), (.0440, .0062, .0062, .0062), (.0465, .0038, .0038, .0038),
(.0480, .0015, .0015, .0015)]
    body = K.loft('radish', [[(x, y, z) for y, z in K.oval(0, 0, a, low, high, 3.6 if a < .01 and x < 0 else 2., 44)] for x, a, high, low in line], skin)
    uv = (body.data.uv_layers.active or body.data.uv_layers.new()).data
    for f in body.data.polygons:
        for i in f.loop_indices:
            uv[i].uv = (min(max((body.data.vertices[body.data.loops[i].vertex_index].co.x+.041)/.089, .01), .99), .5)
    parts = [body]
    for k, q in enumerate((-40, 0, 40)):
        c, s = cos(radians(180+q)), sin(radians(180+q))
        at = lambda d, z: (-.0360+c*d, s*d, z)
        parts.append(_rod(f'stem_{k}', [at(0, 0), at(.012, -.001), at(.034, -.004)], (.0040, .0040), leaf))
        loops = []
        for d, w, h, z in ((.028, .004, .003, -.0035), (.034, .012, .0035, -.0045), (.046, .021, .0035, -.0065),
                           (.062, .0265, .0035, -.0095), (.078, .0245, .0035, -.0125), (.090, .016, .0032, -.0150),
                           (.098, .006, .0025, -.0165)):
            p = at(d, z)
            loops.append([(p[0]-s*a, p[1]+c*a, p[2]+b) for a, b in K.oval(0, 0, w, h, h, 2.4, 20)])
        parts.append(K.loft(f'leaf_{k}', loops, leaf))
    return parts


def _snack_sides(path, w=512, h=512):
    """Four sides of the blue snack carton: right side (packs), front (bar code, small print, table), left side (packs and the count), back."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (4*w, h), (40, 34, 150))
    d, f = ImageDraw.Draw(im), (lambda s: ImageFont.load_default(s))
    pale = (206, 206, 214)
    for k in (0, 2):
        for i, c in enumerate(((34, 82, 170), (60, 130, 190), (150, 60, 40), (36, 60, 140))):
            x, y = k*w+30+(i % 2)*200, 30+(i//2)*240
            d.rounded_rectangle((x, y, x+180, y+215), 10, fill=c)
            d.ellipse((x+45, y+90, x+135, y+180),
                                fill=(176, 120, 66))
            d.text((x+30, y+25), ('OREO', 'CHIPS', 'NUTTER', 'RITZ')[i],
                                fill=(230, 230, 230), font=f(36))
    d.rectangle((2*w+436, 0, 2*w+512, 512), fill=pale)
    t = Image.new('RGB', (400, 70), pale)
    ImageDraw.Draw(t).text((40, 4), '30 PACKS', fill=(24, 24, 40),
                  font=f(56))
    im.paste(t.rotate(-90, expand=True), (2*w+440, 80))
    d.rectangle((w+80, 60, w+230, 160), fill=pale)
    d.rectangle((w+360, 25, w+470, 130), outline=(150, 150, 200), width=6)
    for i in range(20):
        d.rectangle((w+95+6*i, 72, w+97+6*i+(i % 3), 140), fill=(30, 30, 40))
    for i in range(8):
        d.rectangle((w+70+(i*53) % 40, 185+17*i, w+470, 191+17*i), fill=(150, 150, 205))
    d.rectangle((w+70, 335, w+470, 490), fill=pale)
    for i in range(12):
        d.rectangle((w+80, 344+12*i, w+455-(i*47) % 60, 348+12*i), fill=(90, 92, 110))
    for i in range(1, 6):
        d.rectangle((w+70+66*i, 335, w+72+66*i, 490), fill=(90, 92, 110))
    d.rectangle((3*w, 0, 3*w+3, 4), fill=pale)
    im.save(path)
    return path


@K.model
def snack_carton(a=.1200, b=.0785, h=.2300, wall=.0030):
    """Empty blue carton of snack packs, open at the top, white inside, 240 x 157 x 230 mm; the bar code on the side at -x. Origin: the table under its middle."""
    out = K.material('tape_table_snack_print', rough=.5, image=_snack_sides(K.TEX/'tape_table_snack_sides.png'))
    inside = K.material('tape_table_snack_inside', (.74, .74, .72), .8)
    ring = lambda d, z: [(-a+d, -b+d, z), (a-d, -b+d, z), (a-d, b-d, z), (-a+d, b-d, z)]
    box = K.loft('snack_carton', [ring(0, z) for z in (0, h)]+[ring(wall, z) for z in (h, .0030)], out)
    _side_uv(box, a, b, h)
    box.data.materials.append(inside)
    for f in box.data.polygons:
        x, y, z = f.center
        if z > h-.0005 or (z > .001 and abs(x) < a-.0015 and abs(y) < b-.0015):
            f.material_index = 1
    return [box]


@K.model
def black_knife(L=.1700):
    """Black throw-away knife: the outline of the white one, 170 mm long."""
    return _recolour(plastic_knife(L))


def _recolour(parts):
    m = K.material('tape_table_black_plastic', (.045, .045, .05), .35)
    for p in parts:
        p.data.materials.clear()
        p.data.materials.append(m)
    return parts


@K.model
def tape_black_spoon():
    """Black throw-away spoon, 155 mm long, the end of its handle at the origin."""
    return _recolour(teaspoon(.155, .0235, .0165, .0085))


@K.model
def evening_round_table(r=.450, height=.74):
    """Round white table with a glass edge that shines green, on a white column with a round foot, and what stands on it and is not touched, in one body: tub of modelling clay, brown plush monkey, dark block, wooden board with five pegs, blue plush.
    Origin: the middle of the top; its axes are the arm's."""
    white, green = K.material('tape_table_night_white', (.74, .75, .75), .35), K.material('tape_table_green_edge', (.05, .55, .38), .2)
    foot = K.material('tape_table_foot', (.76, .76, .76), .4)
    clay, pink = K.material('tape_table_clay', (.86, .74, .05), .4), K.material('tape_table_clay_lid', (.78, .22, .42), .45)
    brown = K.material('tape_table_monkey', (.26, .15, .08), .95)
    dark, pine = K.material('tape_table_dark', (.05, .05, .05), .6), K.material('tape_table_pine', (.76, .62, .42), .6)
    blue, orange = K.material('tape_table_blue_plush', (.06, .12, .55), .95), K.material('tape_table_orange_paint', (.78, .22, .06), .5)
    ball = lambda name, p, s, m, turn=(0, 0,
            0): K.move(K.revolve(name, [(0, -s[2])]+[(s[0]*cos(radians(q)), s[2]*sin(radians(q))) for q in range(-75, 76, 15)]+[(0, s[2])], m, 24),
            p, turn)
    parts = [K.revolve('night_top', [(0, -.0080), (r-.004, -.0080), (r-.004, -.0010), (r-.005, 0), (0, 0)], white, 96),
             K.revolve('night_edge', [(r-.0038, -.0085), (r, -.0080), (r, -.0008), (r-.0038, -.0002)], green, 96),
             K.revolve('night_column', [(0, -height), (.215, -height), (.215, -height+.006), (.05, -height+.016),
                                        (.028, -height+.030), (.028, -.030), (.11, -.0085), (0, -.0085)], foot, 48)]
    t = lambda x, y, z=0.: (x-.567, y-.149, z)
    parts += [K.move(K.revolve('clay_tub', [(0, 0), (.0215, 0), (.0245, .038), (0, .038)], clay, 32), t(.6505, -.0045)),
              K.move(K.revolve('clay_lid', [(0, .0382), (.0275, .0382), (.0275, .052), (.0255, .055), (0, .055)], pink, 32), t(.6505, -.0045))]
    parts += [K.move(K.box('dark_block', (-.045, -.022, 0), (.045, .022, .028), dark, .006), t(.800, -.085), (0, 0, -60))]
    m = t(.640, -.185)
    parts += [ball('monkey_body', (m[0], m[1], .070), (.030, .030, .050), brown, (0, 12, 0)),
              ball('monkey_head', (m[0]+.008, m[1], .138), (.027, .027, .030), brown)]
    parts += [_rod(f'monkey_{i}', [(m[0]+x0, m[1]+y0, z0), (m[0]+(x0+x1)/2, m[1]+(y0+y1)/2, (z0+z1)/2+.012),
                                   (m[0]+x1, m[1]+y1, z1)], (.011,
                                   .011), brown) for i, (x0, y0, z0, x1, y1, z1) in enumerate(((-.015, .012, .042, -.095, .030, .0125),
                                   (-.015, -.012, .042, -.080, -.045, .0125), (-.018, .020, .095, -.050, .040, .040),
                                   (-.010, -.022, .095, .010, -.060, .050)))]
    board = [K.box('peg_board', (-.115, -.022, .0002), (.115, .022, .015), pine, .003)]+[K.revolve(f'peg_{i}',
                   [(0, .0152), (.0035, .0152), (.0035, .062), (0, .064)], pine, 12) for i in range(5)]
    for i, p in enumerate(board[1:]):
        K.move(p, (-.088+.044*i, .006, 0))
    board += [K.box(f'digit_{i}', (-.098+.044*i, -.016, .0152), (-.080+.044*i, .000, .0162), orange) for i in range(5)]
    parts += [K.move(p, t(.560, .470), (0, 0, 118)) for p in board]
    return parts+[ball('blue_plush', t(.430, .420, .020), (.055, .055, .0198), blue)]


def _night(path, w=1536, h=768):
    """What the window shows at night: black, lit rooms far off, a ring lamp and a green sign mirrored in the glass."""
    from PIL import Image, ImageDraw
    im, d0 = Image.new('RGB', (w, h), (7, 8, 10)), np.random.default_rng(4)
    d = ImageDraw.Draw(im)
    d.rectangle((60, 90, 420, 470), fill=(44, 44, 46))
    d.rectangle((150, 170, 330, 420),
                fill=(92, 92, 92))
    d.rectangle((60, 90, 420, 150), fill=(58, 57, 56))
    d.ellipse((80, 170, 340, 235), outline=(226, 214, 226), width=11)
    d.rectangle((300, 120, 345, 150), fill=(20, 170, 120))
    for i in range(170):
        x, y = d0.integers(0, w), int(h*.52+abs(d0.normal(0, 90)))
        s, c = d0.integers(1, 4), d0.integers(60, 190)
        d.rectangle((x, y, x+int(s)*2, y+int(s)), fill=(int(c), int(c*.86), int(c*.6)))
    for i in range(6):
        d.rectangle((500+90*i, 300+14*(i % 3), 540+90*i, 312+14*(i % 3)), fill=(120, 110, 84))
    im.save(path)
    return path


@K.model
def evening_office(ground=-.64, h=2.7):
    """The corner of an office at night: a grey wall along x at y = 0 with one seam, tall dark windows along y at x = 0 with posts and a rail, dark carpet, a folding chair of pale wood. Origin: the corner, at the height of the arm's foot."""
    wall, post = K.material('tape_table_night_wall', (.40, .40, .40), .8), K.material('tape_table_night_post', (.09, .09, .095), .5)
    rail = K.material('tape_table_night_rail', (.62, .60, .55), .35, .6)
    floor = K.material('tape_table_night_carpet', (.075, .078, .078), .95)
    seat, wood = K.material('tape_table_night_seat', (.13, .13, .135), .9), K.material('tape_table_night_wood', (.62, .38, .13), .5)
    view = K.material('tape_table_night_view', rough=.9, image=_night(K.TEX/'tape_table_night_view.png'))
    glass = K.box('night_view', (-.12, .02, ground), (-.10, 5.0, ground+h), view)
    uv = (glass.data.uv_layers.active or glass.data.uv_layers.new()).data
    for f in glass.data.polygons:
        for i in f.loop_indices:
            v = glass.data.vertices[glass.data.loops[i].vertex_index].co
            uv[i].uv = (v.y/5., (v.z-ground)/h)
    parts = [glass, K.box('night_wall_a', (-.12, -.12, ground), (.990, 0, ground+h), wall),
             K.box('night_wall_b', (.994, -.12, ground), (4.2, 0, ground+h), wall),
             K.box('night_carpet', (-.12, -.12, ground-.03), (4.2, 5., ground), floor)]
    parts += [K.box(f'night_post_{i}', (-.0998, y, ground+.0002), (.02, y+w, ground+h),
                    post) for i, (y, w) in enumerate(((.0002, .12), (1.45, .07), (2.85, .07), (4.25, .07)))]
    parts += [K.box('night_rail', (-.030, .1204, -.045), (.0, 4.9, -.010), rail)]
    lamp = K.material('tape_table_night_lamp', (1., .97, .92), .5, emit=8.)
    parts += [K.box(f'night_lamp_{i}', (x, .55, ground+h-.06), (x+.30, 1.75, ground+h-.02), lamp) for i, x in enumerate((1.35, 2.35))]
    c = [K.box('chair_seat', (-.22, -.21, .400), (.20, .21, .430), wood, .004)]
    c += [_rod(f'chair_{s}_{i}', [(x0, s*.225, .004+z0), (x1, s*.225, z1)], (.012, .018), wood, 4.) for s in (-1,
               1) for i, (x0, z0, x1, z1) in enumerate(((-.24, .014, .22, .640), (.24, .014, -.20, .420), (-.24, .640, .22, .640)))]
    c += [_rod('chair_back', [(.23, -.20, .50), (.30, 0, .66), (.23, .20, .50)], (.012, .12), seat, 3.)]
    return parts+[K.move(p, (.84, 1.77, ground), (0, 0, 60)) for p in c]
