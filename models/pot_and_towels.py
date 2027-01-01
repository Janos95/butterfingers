"""The round white table at Mila and what stands on it in the DROID recordings REAL+de601749+2023-06-17-11h: a black pot with a glass lid, folded kitchen towels, a red bowl and small things; the room around them.

Sizes from triangulated edges, circles and corners in both room cameras (two recordings agree within 1 to 3 mm)."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T


def _black():
    return K.material('cart_bakelite', (.020, .020, .021), .38)


def coated_pot(r, height, wall, black, out_t=(.2, .4, .6, .8, 1.), inn_t=(0, .2, .4, .6, .8, 1.), n=112):
    coat, inside = K.material('cart_pot_out', (.035, .035, .037), .42), K.material('cart_pot_in', (.022, .022, .023), .36)
    lip, steel = K.material('cart_pot_lip', (.74, .74, .73), .22, .9), K.material('cart_pot_stub', (.72, .72, .71), .2, .95)
    q, h = r-wall, height
    out = [(0, 0), (.035, 0), (.070, 0), (.1010, 0), (.1085, .0016), (.1150, .0075), (.1185, .0170),
           (.1200, .0300)]+[(.1200+(r-.1200)*t, .0300+(h-.0318)*t) for t in out_t]
    top = [(r-.0004, h-.0006), (r-.0012, h), (q+.0010, h), (q+.0002, h-.0006)]
    inn = [(q-(q-.1168)*t, h-.0018-(h-.0318)*t) for t in inn_t]+[(.1155, .0190), (.1115, .0100),
            (.1050, .0058), (.0980, .0045), (.070, .0045), (.035, .0045), (0, .0045)]
    pot = K.revolve('pot', out+top+inn, coat, n)
    K.paint(pot, inside, lambda c, n: (c.x*n.x+c.y*n.y < 0 or n.z > .5) and c.z > .003)
    K.paint(pot, lip, lambda c, n: c.z > h-.0019)
    for s in (1, -1):                                    # drawn at +x, then turned; the loop rises by 9 degrees
        z = h-.0265
        stub = K.move(K.sweep('stub', [(r-.0045, 0, 0), (r+.0030, 0, 0), (r+.0200, 0, 0)],
                              K.rounded_rect((-.0145, -.0060), (.0145, .0060), .0045, 4), steel, (0, 1, 0)), (0, 0, z))
        ring = [(.0002, -.012), (.0002, .012)]+[tuple(p) for p in K.smooth([(.0060, .0330), (.0180, .0440), (.0340, .0420),
                (.0480, .0290), (.0560, 0), (.0480, -.0290), (.0340, -.0420), (.0180, -.0440), (.0060, -.0330)], 5)]
        loop = K.extrude('loop', ring[::-1], -.0068, .0068, black, .0045, 3)
        K.cut(loop, K.extrude('hole', K.oval(.0325, 0, .0125, .0255, .0255, 2.4, 40), -.02, .02, black))
        K.move(loop, (r+.0180, 0, z+.0010), (0, -9, 0))
        pot = K.join(K.join(pot, K.move(stub, rot=(0, 0, 0 if s > 0 else 180))), K.move(loop, rot=(0, 0, 0 if s > 0 else 180)))
    pot.name = 'pot'
    return [pot]


@K.model
def black_pot(r=.1222, height=.1055, wall=.0030):
    """Black coated pot, 24 cm, with a bright lip and two black loop handles on steel stubs at +x and -x."""
    return coated_pot(r, height, wall, _black())


@K.model
def pot_towels_lid(r=.1243, ring=.1160, low=.0055):
    """Glass lid of the pot, domed, with a steel band round its edge and a black knob: a disc, a neck and a ball 46 mm wide. z = 0 is the lower face of the band; a ring below it goes `low` into the pot.
    Our pictures know no glass: it is drawn as a pale, shiny, solid dome. The ball has mesh points every 2 to 3 mm, where the jaws hold it."""
    glass, steel, black = K.material('cart_glass', (.55, .60, .59), .06), K.material('cart_band', (.60, .60, .58), .22, .95), _black()
    a, t = .1165, .0042

    def h(q):
        return .0095+.0125*(1-(q/a)**2)
    line = [(0, h(0)-t), *((q, h(q)-t) for q in np.linspace(.012, .100, 8)), (.1060, .0010), (.1085, .0015-low),
            (.1105, -low), (ring-.0025, -low), (ring-.0008, .0009-low), (ring, .0027-low), (ring, 0)]
    line += [(.1200, 0), (r-.0018, .0004), (r-.0004, .0022), (r, .0045), (r, .0085), (r-.0010, .0104), (r-.0032, .0114),
             (a+.0015, .0114), (a, h(a)), *((q, h(q)) for q in np.linspace(.108, .012, 10)), (0, h(0))]
    lid = K.revolve('lid', line, glass, 112)
    K.paint(lid, steel, lambda c, n: (c.x**2+c.y**2)**.5 > a or c.z < .0002)
    z = h(0)
    spacer = K.revolve('spacer', [(0, z-.002), (.0125, z-.002), (.0125, z+.0024), (0, z+.0024)], K.material('cart_spacer', (.62, .63, .62), .4), 40)
    ball = [(.0150, .0295), (.0168, .0325), (.0196, .0355), (.0214, .0383), (.0225, .0410), (.0229, .0438), (.0229, .0464),
            (.0221, .0488), (.0200, .0510), (.0165, .0526), (.0110, .0535), (.0050, .0538), (0, .0538)]
    knob = K.revolve('knob', [(0, z+.0020), (.0285, z+.0020), (.0300, z+.0032), (.0300, z+.0055), (.0288, z+.0066), (.0180, z+.0072)]+ball, black, 64)
    lid = K.join(K.join(lid, spacer), knob)
    lid.name = 'lid'
    return [lid]


def _towel_picture(path, rgb, band, seed, length=.42, width=.24):
    """White herringbone cotton with two stripes across, `band` metres from its near end; u along the towel."""
    f = K.TEX/path
    if not f.exists():
        from PIL import Image
        n, m = 1680, 960
        r, y = np.random.default_rng(seed), np.arange(m)[:, None]
        x = np.arange(n)[None]
        weave = .985+.015*np.sign(np.sin(2*pi*(x+np.abs(y % 24-12))/8.))
        im = np.array([.86, .86, .845])[None, None]*np.repeat((weave*np.ones((m, n)))[..., None], 3, 2)
        u = x/n*length-band
        dots = .5+.5*np.sign(np.sin(2*pi*(x+y)/9.)*np.sin(2*pi*(x-y)/9.))
        on = ((np.abs(u+.0105) < .0065) | (np.abs(u-.0105) < .0065))*(.72+.28*dots)
        im = im*(1-on[..., None])+np.array(rgb)[None, None]*on[..., None]
        im = im*(1+.012*r.normal(size=(m, n, 1)))
        Image.fromarray((np.clip(im, 0, 1)*255).astype(np.uint8)).save(f, quality=93)
    return f


def _towel(name, outline, yaw, near, band, thick, rgb, image, layers=2):
    """Folded towel lying flat: outline in the arm's frame, its length along yaw from the point `near`; layers with a small step at the near end."""
    c, s = cos(radians(yaw)), sin(radians(yaw))
    local = [((x-near[0])*c+(y-near[1])*s, -(x-near[0])*s+(y-near[1])*c) for x, y in outline]
    white = K.material(f'{name}_cotton', rough=.95, image=_towel_picture(image, rgb, band, len(name)))
    parts, d = [], thick/layers
    for i in range(layers):
        step = .004*(layers-1-i)
        line = [(x-(step if x < .06 else 0), y-(.5*step if y < 0 else 0)) for x, y in local]
        round_ = []
        for k, p in enumerate(line):
            p, a, b = np.array(p), np.array(line[k-1]), np.array(line[(k+1) % len(line)])
            a, b = (a-p)/np.linalg.norm(a-p), (b-p)/np.linalg.norm(b-p)
            round_ += [tuple(p+.009*a), tuple(p+.0026*(a+b)), tuple(p+.009*b)]
        slab = K.extrude(f'{name}_{i}', K.subdivide(round_, .03), i*d+.0001, (i+1)*d, white, min(.0012, d*.4), 2)
        K.fit_uv(slab, (0, -.12), (.42, .12))
        parts.append(K.move(slab, (*near, 0), (0, 0, yaw)))
    return parts


@K.model
def towels(red=.0070, blue=.0045):
    """Three folded white towels as they lie on the table, in the arm's frame: two with red stripes side by side, the lid's place, and one with blue stripes under the pot. z = 0 is the table."""
    return (_towel('towel_left', [(.404, .272), (.420, .129), (.741, .176), (.724, .322)], 8.6, (.412, .200), .076, red, (.70, .12, .13), 'cart_towel_a.jpg')
            + _towel('towel_mid',
                     [(.374, .121), (.369, -.032), (.500, -.030), (.560, -.0105), (.625, -.0105), (.722, -.030), (.707, .148)],
                     1.5, (.371, .045), .081, red, (.70, .12, .13), 'cart_towel_b.jpg')
            + _towel('towel_pot', [(.396, -.095), (.473, -.273), (.722, -.186), (.705, -.053), (.492, -.048)], 25.,
                     (.4345, -.184), .100, blue, (.10, .30, .68), 'cart_towel_c.jpg'))


@K.model
def pot_table(r=.460, ground=-.727):
    """Round white table on one white column; z = 0 is its top."""
    white = K.material('cart_table_white', (.86, .86, .86), .30)
    top = K.extrude('table_top', K.circle(r, 120), -.024, 0, white, .004, 3)
    foot = K.revolve('table_foot',
                     [(0, ground+.0002), (.25, ground+.0002), (.25, ground+.010), (.045, ground+.030), (.038, ground+.045), (.038, -.0242), (0, -.0242)],
                     white, 48)
    return K.cut_up([top, foot])


@K.model
def pot_red_bowl(r=.081, height=.062, foot=.040, wall=.0030):
    """Shiny red plastic bowl."""
    red = K.material('cart_red', (.62, .025, .020), .22)
    out = [tuple(p) for p in K.smooth([(foot, .0010), (.0560, .0110), (.0690, .0300), (.0765, .0500), (r, height-.0030)], 5)]
    inn = [tuple(p) for p in K.smooth([(r-wall, height-.0020), (.0735, .0500), (.0660, .0315), (.0530, .0145), (.0360, .0052), (0, .0042)], 5)]
    return [K.revolve('bowl', [(0, .0014), (foot-.006, .0014), (foot-.004, 0), (foot-.0015, 0)]+out+[(r-wall/2, height)]+inn, red, 80)]


@K.model
def steel_cup(r=.0375, height=.066, wall=.0018):
    """Small steel pan with a wire loop on both sides; an orange and a green plastic spoon head stick out of it, fixed to it."""
    steel, orange = K.material('cart_cup_steel', (.62, .61, .59), .25, .9), K.material('cart_orange', (.80, .16, .03), .4)
    green = K.material('cart_green', (.02, .42, .22), .4)
    q = r-wall
    cup = K.revolve('cup', [(0, 0), (r-.004, 0), (r-.001, .0012), (r, .005), (r, height-.003), (r+.0018, height-.0008),
                            (r+.0008, height), (q, height-.0010), (q, .0040), (0, .0036)], steel, 64)
    for i, s in enumerate((-1, 1)):
        path = K.smooth([(s*(r-.0010), -.010, height-.012), (s*(r+.007), -.011, height-.010), (s*(r+.013), 0, height-.008),
                         (s*(r+.007), .011, height-.010), (s*(r-.0010), .010, height-.012)], 5)
        K.join(cup, K.sweep(f'wire_{i}', path, K.circle(.0014, 8), steel, (0, 0, 1)))
    K.join(cup, K.move(K.revolve('green', [(0, .0030), (.0130, .0030), (.0145, .030), (.0200, .052), (.0215, .066), (.0170, .072), (0, .073)], green, 32),
                       (.0125, .005, 0)))
    K.join(cup, K.move(K.revolve('orange', [(0, .0030), (.0080, .0030), (.0100, .040), (.0125, .058), (.0080, .066), (0, .067)], orange, 28),
                       (-.0205, -.006, 0)))
    cup.name = 'cup'
    return [cup]


@K.model
def small_things(z=0.):
    """What stands at the far edge of the table and does not matter, in the arm's frame, z = 0 on the table: a measuring cup with coffee, a red mug, eggs in a clear box, a salt shaker."""
    pale, dark = K.material('cart_clear', (.60, .62, .64), .15), K.material('cart_coffee', (.055, .035, .030), .9)
    red, shell = K.material('cart_mug_red', (.55, .025, .022), .3), K.material('cart_eggs', (.80, .62, .42), .55)
    white = K.material('cart_salt', (.86, .86, .84), .35)
    cup = K.revolve('measure', [(0, 0), (.0360, 0), (.0375, .002), (.0425, .095), (.0405, .097), (.0390, .095), (.0372, .062), (0, .060)], pale, 48)
    K.paint(cup, dark, lambda c, n: n.z > .7 and .055 < c.z < .066)
    K.paint(cup, K.material('cart_coffee_seen', (.27, .27, .28), .4), lambda c, n: abs(n.z) < .5 and c.z < .061 and c.x*n.x+c.y*n.y > 0)
    grip = K.sweep('measure_grip', K.smooth([(.040, 0, .082), (.066, 0, .080), (.070, 0, .060), (.060, 0, .018)], 5),
                   K.rounded_rect((-.006, -.0025), (.006, .0025), .002, 3), pale, (0, 1, 0))
    parts = [K.move(K.join(cup, grip), (.884, -.149, .0001), (0, 0, -75))]
    mug = K.revolve('mug',
                    [(0, 0), (.0390, 0), (.0405, .002), (.0410, .094), (.0425, .097), (.0400, .0975), (.0375, .094), (.0370, .006), (0, .005)],
                    red, 48)
    ear = K.sweep('mug_ear',
                  K.smooth([(.0395, 0, .078), (.058, 0, .078), (.066, 0, .055), (.058, 0, .030), (.0395, 0, .024)], 5),
                  K.rounded_rect((-.006, -.0025), (.006, .0025), .002, 3), red, (0, 1, 0))
    parts.append(K.move(K.join(mug, ear), (1.013, -.126, .0001), (0, 0, -80)))
    box = K.box('egg_box', (-.052, -.078, 0), (.052, .078, .012), K.material('cart_egg_box', (.74, .75, .74), .15), .003, 2)
    parts.append(K.move(box, (1.016, .083, .0001), (0, 0, 8)))
    for i in range(6):
        egg = K.revolve(f'egg_{i}', [(0, 0)]+[(.0215*sin(pi*k/12), .027*(1-cos(pi*k/12))) for k in range(1, 12)]+[(0, .054)], shell, 28)
        parts.append(K.move(egg, (1.016-.0245+.049*(i % 2), .083-.050+.050*(i//2), .0122)))
    parts.append(K.move(K.revolve('salt',
                                  [(0, 0), (.0170, 0), (.0185, .002), (.0180, .048), (.0150, .058), (.0145, .066), (.0100, .071), (0, .072)],
                                  white, 40), (.803, .062, .0001)))
    return parts


def _concrete(path):
    n = 1024
    f, g = T._noise(n, n, (5, 5), 11), T._noise(n, n, (40, 40), 12)
    return T._save(path, T._mix((.30, .295, .27), (.41, .405, .37), np.clip(.7*f+.3*g, 0, 1)))


def _writing(path, seed=5):
    """Whiteboard with a few faint lines of a sketch."""
    f = K.TEX/path
    if not f.exists():
        from PIL import Image, ImageDraw
        r = np.random.default_rng(seed)
        im = Image.new('RGB', (1024, 600), (206, 214, 214))
        d = ImageDraw.Draw(im)
        for i in range(9):
            x, y = int(r.integers(120, 700)), int(r.integers(200, 520))
            pts = [(x, y)]
            for _ in range(int(r.integers(8, 20))):
                pts.append((pts[-1][0]+int(r.integers(4, 26)), y+int(r.integers(-9, 9))))
            d.line(pts, fill=(96, 100, 112), width=3)
        for a, b in (((300, 330), (300, 470)), ((300, 470), (620, 470)), ((620, 250), (620, 470)), ((300, 330), (430, 330))):
            d.line([a, b], fill=(80, 84, 96), width=3)
        im.save(f, quality=92)
    return f


def _seat(name, at, yaw, ground, white, wood):
    """Chair with a white seat and back in a dark wooden frame; the seat's middle at `at`, its back towards -x."""
    parts = [K.box(f'{name}_seat', (-.20, -.20, ground+.42), (.20, .20, ground+.455), white, .010, 2),
             K.move(K.box(f'{name}_back', (-.012, -.19, 0), (.012, .19, .30), white, .006, 2), (-.235, 0, ground+.52), (0, -10, 0))]
    for i, y in enumerate((-.225, .225)):
        parts += [K.box(f'{name}_side_{i}', (-.22, y-.0135, ground+.40), (.20, y+.0135, ground+.45), wood, .003, 1),
                  K.box(f'{name}_front_{i}', (.17, y-.0135, ground+.0002), (.205, y+.0135, ground+.3998), wood, .003, 1),
                  K.move(K.box(f'{name}_rear_{i}', (-.016, -.0135, 0), (.016, .0135, .84), wood, .003, 1), (-.165, y, ground+.004), (0, -9, 0))]
    return [K.move(p, (*at, 0), (0, 0, yaw)) for p in parts]


@K.model
def small_room(ground=-.955, h=1.70):
    """Small meeting room in the arm's frame: opposite the arm a white wall with a big whiteboard and an open door with a glass pane, on the left a corridor behind a glass partition, on the right dark cases and a carton. The arm's base is the origin."""
    X0, X1, Y0, Y1 = -1.6, 1.5, -2.35, 3.1
    wall, white = K.material('cart_wall', (.70, .71, .71), .85), K.material('cart_paint', (.80, .81, .81), .4)
    floor = K.material('cart_concrete', rough=.55, image=_concrete(K.TEX/'cart_concrete.jpg'))
    alu, base = K.material('cart_alu', (.42, .43, .44), .35, .6), K.material('cart_skirting', (.33, .34, .35), .6)
    board = K.material('cart_board', (.70, .73, .74), .16)
    dark, black = K.material('cart_dark', (.022, .022, .025), .45), K.material('cart_black', (.012, .012, .014), .35)
    glass, steel = K.material('cart_pane', (.64, .67, .67), .08), K.material('cart_door_steel', (.55, .55, .54), .3, .85)
    slab = K.box('floor', (X0-.1, Y0-.1, ground-.1), (3.5, Y1+.1, ground), floor)
    K.box_uv(slab, 1.7)
    parts = [slab, K.box('wall_front', (X1, Y0-.1, ground+.0002), (X1+.1, 1.17, h), wall),
             K.box('wall_right', (X0, Y0-.1, ground+.0002), (X1-.0002, Y0, h), wall),
             K.box('wall_back', (X0-.1, Y0-.1, ground+.0002), (X0-.0002, Y1, h), wall),
             K.box('wall_far', (X0, Y1, ground+.0002), (3.4998, Y1+.1, h), wall),
             K.box('wall_end', (3.40, 1.30, ground+.0002), (3.4998, Y1-.0002, h), wall),
             K.box('wall_side', (X1+.1002, 1.07, ground+.0002), (3.3998, 1.17, h), wall),
             K.box('ceiling', (X0-.1, Y0-.1, h+.0002), (3.5, Y1+.1, h+.1), K.material('cart_ceiling', (.78, .78, .77), .8)),
             K.box('skirting', (X0+.02, Y1-.014, ground+.0004), (3.38, Y1-.0002, ground+.10), base)]
    # whiteboard with its frame, plaque, switch
    y0, y1, z0, z1 = -2.33, -.185, -.385, 1.05
    parts += [K.box('board', (X1-.012, y0, z0), (X1-.0003, y1, z1), board),
              K.box('board_left', (X1-.020, y1+.0002, z0-.015), (X1-.0003, y1+.018, z1+.015), alu, .002, 1),
              K.box('board_low', (X1-.026, y0, z0-.018), (X1-.0003, y1, z0-.0002), alu, .002, 1)]
    ink = K.material('cart_ink', (.25, .26, .28), .6)
    parts += [K.box('plaque', (X1-.006, -.145, .315), (X1-.0003, .055, .455),
                    K.material('cart_plaque', (.86, .87, .87), .4), .002, 1)]+[K.box(f'plaque_line_{i}',
                    (X1-.0066, -.130, z), (X1-.0062, .040, z+.004),
                    ink) for i, z in enumerate((.335, .350, .372, .387, .402))]
    parts += [K.box('switch', (X1-.008, -.030, .170), (X1-.0003, .030, .290), K.material('cart_switch', (.88, .88, .87), .4), .003, 2)]
    # black tray stuck to the board
    parts += [K.box('tray_back', (X1-.0180, -.405, -.370), (X1-.0122, -.205, -.200), black, .001, 1),
              K.box('tray_floor', (X1-.105, -.405, -.378), (X1-.0182, -.205, -.366), black, .002, 1),
              K.box('tray_front', (X1-.110, -.405, -.378), (X1-.1052, -.205, -.345), black, .001, 1),
              K.box('tray_box', (X1-.080, -.390, -.3655), (X1-.035, -.270, -.335), K.material('cart_tray_box', (.62, .63, .64), .4), .003, 1)]
    # door leaf, half open: hinge at (1.50, 1.13), latch at (1.36, .22)
    w, H = .921, h-ground-.12
    leaf = K.box('door', (0, -.022, .012), (w, .022, H), white, .002, 1)
    K.cut(leaf, K.box('hole', (.150, -.1, .300), (w-.170, .1, H-.16), white))
    pane = K.box('door_pane', (.1502, -.004, .3002), (w-.1702, .004, H-.1602), glass)
    lever = [K.move(K.revolve('rose', [(0, 0), (.034, 0), (.034, .006), (.028, .012), (0, .012)], steel, 40),
                    (w-.070, s*.0222, 1.005), (-90*s, 0, 0)) for s in (-1, 1)]
    lever += [K.sweep('lever', K.smooth([(w-.070, s*.034, 1.005), (w-.070, s*.062, 1.005), (w-.085, s*.070, 1.005),
            (w-.120, s*.070, 1.003), (w-.185, s*.066, .996)], 4), K.circle(.0085, 12), steel, (0, 0, 1)) for s in (-1, 1)]
    parts += [K.move(p, (1.500-.02, 1.135, ground), (0, 0, -98.75)) for p in [leaf, pane]+lever]
    parts += [K.box('door_frame', (X1-.02, 1.172, ground+.0004), (X1+.12, 1.225, h-.0002), alu, .002, 1)]
    # second whiteboard, leaning behind the door
    small = K.box('small_board', (-.40, -.010, 0), (.40, .010, .62),
                  K.material('cart_small_board', rough=.3, image=_writing(K.TEX/'cart_small_board.jpg')), .002, 1)
    K.fit_uv(small, (-.40, 0), (.40, .62), (0, 2))
    rim = [K.box('small_rim_0', (-.415, -.014, .6202), (.415, .014, .638), alu, .003, 1),
           K.box('small_rim_1', (.4002, -.014, 0), (.418, .014, .6198), alu, .003, 1),
           K.box('small_rim_2', (-.418, -.014, 0), (-.4002, .014, .6198), alu, .003, 1)]
    parts += [K.move(p, (1.455, .490, ground+.010), (0, 0, -90)) for p in [small]+rim]
    # corridor: door with a dark window in the far wall, notice, glass partition with its post
    parts += [K.box('far_door', (2.42, Y1-.020, ground+.012), (3.18, Y1-.0003, h-.15), white, .002, 1),
              K.box('far_window', (2.52, Y1-.024, ground+.36), (2.92, Y1-.0205, h-.40), K.material('cart_dark_window', (.055, .060, .065), .12)),
              K.box('notice', (1.27, Y1-.004, .14), (1.86, Y1-.0003, .75),
                    K.material('cart_paper', (.80, .81, .80), .7))]+[K.box(f'notice_line_{i}', (1.31, Y1-.0048, .20+.042*i),
                    (1.82, Y1-.0043, .206+.042*i), ink) for i in range(12)]
    parts += [K.box('post', (.64, 1.72, ground+.0004), (.73, 1.80, h-.0002), alu, .003, 1),
              K.box('partition', (X0+.0002, 1.752, ground+.0302), (.6398, 1.768, h-.0002), K.material('cart_partition', (.66, .69, .70), .10)),
              K.box('partition_foot', (X0+.0002, 1.735, ground+.0004), (.6398, 1.785, ground+.0300), alu)]
    # chairs
    pale, wood = K.material('cart_seat', (.80, .80, .79), .5), K.material('cart_chair_wood', (.075, .058, .045), .5)
    parts += _seat('chair', (.265, .790), 97, ground, pale, wood)
    # cases, carton and trolley handle on the right
    grey = K.material('cart_case_edge', (.10, .10, .11), .6)
    for i, (z0, z1, x0, x1) in enumerate(((.0004, .34, .42, 1.12), (.342, .66, .44, 1.10), (.662, .86, .40, 1.14), (.862, 1.085, .46, 1.12))):
        parts += [K.box(f'case_{i}', (x0, -1.72, ground+z0), (x1, -1.02, ground+z1), dark, .012, 2),
                  K.box(f'case_rib_{i}', (x0+.04, -1.0198, ground+z0+.03), (x1-.04, -1.008, ground+z0+.07), grey, .003, 1)]
    kraft = K.material('cart_kraft', (.36, .235, .135), .85)
    box = K.box('carton', (-.18, -.14, 0), (.18, .14, .40), kraft, .002, 1)
    K.cut(box, K.box('carton_in', (-.176, -.136, .005), (.176, .136, .5), kraft))
    lid = [K.move(K.box('flap_0', (-.18, -.002, 0), (.18, .002, .13), kraft), (0, .1385, .4002), (-38, 0, 0)),
           K.move(K.box('flap_1', (-.18, -.002, 0), (.18, .002, .13), kraft), (0, -.1385, .4002), (25, 0, 0)),
           K.move(K.box('flap_2', (-.002, -.135, 0), (.002, .135, .15), kraft), (-.178, 0, .4004), (0, -52, 0))]
    parts += [K.move(p, (.80, -.84, ground+.26), (0, 0, 4)) for p in [box]+lid]+[K.box('carton_stand',
                     (.62, -.985, ground+.0004), (.98, -.70, ground+.258), dark, .006, 1)]
    for i, x in enumerate((1.16, 1.31)):
        parts.append(K.box(f'trolley_{i}', (x-.009, -1.12, ground+.50), (x+.009, -1.10, ground+.925), alu, .003, 1))
    parts += [K.box('trolley_grip', (1.145, -1.127, ground+.9252), (1.325, -1.093, ground+.955), black, .006, 2),
              K.box('trolley_case', (1.145, -1.24, ground+.0004), (1.37, -.98, ground+.4998), dark, .02, 2)]
    lamp = K.material('cart_lamp', (1., .99, .97), .5, emit=16.)
    for i, (x, y) in enumerate(((.55, .55), (.55, -.75), (2.3, 2.2), (-.7, 0.))):
        parts.append(K.box(f'lamp_{i}', (x-.60, y-.08, h-.03), (x+.60, y+.08, h-.0005), lamp))
    return K.cut_up(parts)
