"""The coffee corner of the white window counter in the DROID recordings TRI+52ca9b6a+2023-11-13: a pair of paper cups put into one another, a wooden dispenser, a carousel of coffee pods, the coffee machine
and what lies around. The counter itself is window_counter (window_counter.py).

Sizes: the cup's rims and the counter from three cameras in one fit, 1 to 2 px; the wrist camera from the chessboard that leans on the counter; dispenser and carousel from both room cameras, 1 to 6 mm."""
from math import cos, pi, sin

import numpy as np

from models import kit as K

M = K.material


def _swirls(path):
    """Our own drawing in the manner of a printed paper cup: grey-brown swirls with leaves near the rim, a green mug twice round, a blue band under it."""
    from PIL import Image, ImageDraw
    if path.exists():
        return path
    r, S = np.random.default_rng(3), 2
    w, h = 1024*S, 512*S
    im = Image.new('RGB', (w, h), (232, 226, 212))
    d = ImageDraw.Draw(im)
    ink, green, dark = (92, 80, 66), (112, 158, 92), (38, 66, 44)
    for i in range(26):
        x, y, s = (i*w/26+r.uniform(-15, 15)*S), h*(.14+.26*((i*7) % 5)/4), r.uniform(20, 34)*S*(1 if i % 2 else -1)
        a = np.linspace(0, 3.6*pi, 70)
        q = [(x+s*(1-t/12.5)*cos(t+i), y+abs(s)*(1-t/12.5)*sin(t+i)*.9) for t in a]
        d.line(q, fill=ink, width=4*S, joint='curve')
        d.ellipse((x+s*1.35-7*S, y-5*S, x+s*1.35+7*S, y+5*S), fill=ink)
    for k in (.18, .68):
        x, y = k*w, .62*h
        d.polygon([(x-78*S, y-66*S), (x+78*S, y-66*S), (x+58*S, y+58*S), (x-58*S, y+58*S)], fill=green, outline=dark, width=6*S)
        d.ellipse((x+56*S, y-44*S, x+118*S, y+30*S), outline=dark, width=10*S)
        d.ellipse((x-80*S, y-80*S, x+80*S, y-50*S), fill=(214, 208, 190), outline=dark, width=6*S)
        d.rectangle((x-120*S, .785*h, x+130*S, .925*h), fill=(88, 128, 164))
        d.rectangle((x-30*S, .820*h, x+26*S, .880*h), fill=(44, 62, 92))
    im.resize((1024, 512), Image.LANCZOS).save(path, quality=92)
    return path


def _board(path):
    """14 x 9 squares, the light ones with a blocky mark, made with random numbers."""
    from PIL import Image
    if not path.exists():
        r, a = np.random.default_rng(7), np.full((9*32, 14*32), 235, np.uint8)
        for i in range(9):
            for k in range(14):
                if (i+k) % 2:
                    a[32*i:32*i+32, 32*k:32*k+32] = 14
                else:
                    m = np.zeros((6, 6), bool)
                    m[1:5, 1:5] = r.random((4, 4)) < .45
                    a[32*i+4:32*i+28, 32*k+4:32*k+28] = np.where(np.kron(m, np.ones((4, 4), bool)), 235, 14)
        Image.fromarray(a).convert('RGB').save(path)
    return path


@K.model
def nested_paper_cups(r_bot=.0294, r_top=.0442, h=.1225, wall=.0022, out=.0105):
    """Two paper coffee cups pushed into one another, one piece: the inner one's rim stands `out` above the outer one's. Bottom middle at z = 0, open at the top. Points every 3 mm up the wall where it is held, and round it."""
    white, print_ = M('cups_white', (.93, .92, .88), .6), M('cups_print', rough=.6, image=_swirls(K.TEX/'pod_cup.jpg'))
    lean = (r_top-.0012-r_bot)/h
    at = lambda z: r_bot+lean*z
    z = np.r_[np.arange(.0030, .0480, .0030), np.arange(.0510, h-out-.0030, .0060)]
    side = [(at(a), a) for a in z]
    bead = lambda t, b: [(at(t-.0030), t-.0030), (at(t)+b, t-.0022), (at(t)+b, t-.0006), (at(t)+b*.4, t)]
    prof = [(0, .0050), (r_bot-.0032, .0050), (r_bot-.0026, 0), (r_bot, 0), *side, *bead(h-out, .0012),
            (at(h-out)-.0004, h-out+.0004), *bead(h, .0012), (at(h)-wall, h),
            *[(at(a)-wall, a) for a in np.linspace(h-.004, .0095, 14)], (0, .0080)]
    cup = K.revolve('cups', [(float(a), float(b)) for a, b in prof], white, 60)
    for l, q in zip(cup.data.loops, cup.data.uv_layers['UVMap'].data):
        q.uv = q.uv.x, cup.data.vertices[l.vertex_index].co.z/h
    K.paint(cup, print_, lambda c, n: .0045 < c.z < h-out-.0035 and c.x**2+c.y**2 > (at(c.z)-wall*.5)**2)
    return [cup]


@K.model
def pod_dispenser(w=.150, d=.165):
    """Wooden dispenser of three trays over one another, open to -x, the top one steep; front right foot at the origin, the front runs along +y, the sides back along +x. Creamer cups below, brown bags in the middle, straws and lids on top."""
    wood, back = M('disp_wood', (.66, .46, .20), .5), M('disp_dark', (.34, .22, .09), .7)
    side = [(0, 0), (.004, .055), (-.012, .100), (.006, .137), (-.010, .180), (.022, .222), (.000, .262), (-.004, .322), (d+.012, .404), (d, 0)]
    parts = [K.move(K.extrude(f'side_{i}', side, 0, .008, wood), (0, y, 0), (90, 0, 0)) for i, y in enumerate((.008, w))]
    for i, (x, z, e) in enumerate(((.004, .004, .150), (.006, .142, .150), (.002, .266, .160))):
        parts.append(K.box(f'floor_{i}', (x, .0082, z), (e, w-.0082, z+.007), wood))
    parts += [K.box('back', (d-.010, .0082, .004), (d-.002, w-.0082, .385), back)]
    for i, (x, z, t) in enumerate(((-.002, .012, .040), (.000, .150, .034), (-.003, .274, .045))):
        parts.append(K.box(f'lip_{i}', (x, .0084, z), (x+.004, w-.0084, z+t), wood if i < 2 else M('disp_lip', (.55, .52, .46), .2)))
    r, cream, brown = np.random.default_rng(5), M('creamer', (.90, .89, .85), .5), M('brown_bag', (.66, .48, .27), .8)
    for i in range(12):
        parts.append(K.move(K.revolve(f'creamer_{i}', [(0, 0), (.010, 0), (.0135, .018), (.0145, .019), (0, .019)],
                                      cream if i % 4 else M('creamer_red', (.80, .30, .25), .5), 14),
                            (.030+.026*(i % 3), .030+.029*(i//3 % 4), .030+.014*(i % 2)), tuple(r.uniform(-70, 70, 3))))
    for i in range(5):
        parts.append(K.move(K.box(f'bag_{i}', (-.004, -.028, 0), (.004, .028, .052), brown, .002, 1), (.024+.018*i, .046+.040*(i % 2), .152), (0, 22, 0)))
    for i in range(6):
        parts.append(K.move(K.box(f'straw_{i}', (0, -.004, -.004), (.190, .004, .004),
                                  M('straw_black', (.03, .03, .03), .4) if i < 2 else M('straw_white', (.90, .90, .88), .5)), (.012,
                                  .032+.018*i, .284), (0, -34 if i else -42, 0)))
    return parts


@K.model
def pod_carousel():
    """Carousel of coffee pods on a black foot of 80 mm radius: post, wire rings, and pods looking outwards and a little up. Middle of the foot at the origin."""
    black, white = M('car_black', (.035, .035, .04), .35), M('pod_white', (.91, .91, .90), .35)
    foils = [M(f'pod_foil_{i}', c, .3, .2) for i, c in enumerate(((.52, .10, .20), (.16, .42, .22), (.42, .28, .16)))]
    parts = [K.revolve('foot', [(0, 0), (.078, 0), (.080, .002), (.080, .007), (.077, .010), (0, .010)], black, 40),
             K.revolve('post', [(0, .0102), (.024, .0102), (.024, .322), (.030, .326), (.030, .334), (0, .338)], black, 24)]
    n = 0
    for k, (z, first, kind) in enumerate(((.058, -176, 1), (.082, -141, 0), (.120, -177, 1), (.143, -142, 0),
            (.180, -177, 1), (.207, -138, 0), (.268, -139, 0), (.292, 180, 1))):
        for j in range(5):
            a = first+72*j
            if j and (k*3+j) % 7 == 0:
                continue
            f = foils[kind if j == 0 else (k+j) % 3]
            pod = K.revolve(f'pod_{n}',
                            [(0, 0), (.0170, 0), (.0178, .0015), (.0215, .0405), (.0240, .0415), (.0240, .0435), (.0230, .0445), (0, .0445)],
                            white, 24)
            K.paint(pod, f, lambda c, m: c.z > .0440 and c.x**2+c.y**2 < .0205**2)
            parts.append(K.move(K.move(pod, (0, 0, .0345), (0, 78, 0)), (0, 0, z-.012), (0, 0, a)))
            n += 1
    return parts


@K.model
def pod_coffee_machine():
    """Black and steel pod coffee machine, open; middle of its front edge at the origin, looking to -x."""
    dark, steel, tank = M('machine_black', (.040, .040, .046), .3), M('machine_steel', (.46, .47, .48), .3, .8), M('machine_tank', (.16, .18, .20), .15)
    parts = [K.box('foot', (0, -.085, 0), (.250, .085, .036), dark, .010, 2),
             K.box('grid', (.010, -.062, .0362), (.090, .062, .040), M('machine_grid', (.24, .24, .25), .4, .6)),
             K.box('body', (.120, -.080, .0365), (.250, .080, .200), dark, .006, 2),
             K.box('head', (.020, -.082, .2005), (.250, .082, .290), steel, .018, 3),
             K.box('tank', (.080, .086, 0), (.250, .190, .310), tank, .008, 2)]
    lid = K.revolve('lid', [(0, 0), (.056, 0), (.066, .010), (.062, .050), (0, .056)], dark, 28)
    parts.append(K.move(lid, (.200, 0, .372), (0, -72, 0)))
    arch = [(0, .076*cos(t), .020+.135*sin(t)) for t in np.linspace(0, pi, 15)]
    parts.append(K.move(K.sweep('handle', arch, [(-.010, -.004), (.010, -.004), (.010, .004), (-.010, .004)], steel), (.150, 0, .272), (0, 12, 0)))
    return parts


@K.model
def pod_counter_things():
    """What else stands and lies on the counter and is not touched; x and y are the arm's, z = 0 the counter: steel bin and the hatch in the counter, paper towel, zip bag, small bag, stirrers, creamer cups, a black spoon,
    a printed board leaning on the carousel's foot, a sink, and the blue cable that comes over the edge."""
    steel, dark, paper = M('bin_steel', (.50, .50, .49), .3, .85), M('hatch_dark', (.012, .012, .014), .15), M('towel', (.90, .89, .85), .9)
    clear, teal, cream = M('bag_clear', (.70, .72, .70), .25), M('zip_teal', (.10, .50, .42), .4), M('creamer', (.90, .89, .85), .5)
    quad = K.extrude
    parts = [quad('hatch_frame', [(.505, .200), (.700, .195), (.712, .510), (.515, .515)], 0, .0025, steel),
             quad('hatch', [(.522, .222), (.684, .217), (.694, .492), (.531, .497)], .0027, .0034, dark)]
    parts += [K.move(K.box('bin', (0, -.120, 0), (.150, .120, .215), steel, .014, 3), (.722, .338, 0),
                     (0, 0, 2)), K.move(K.box('bin_neck', (.004, -.117, .2155), (.146, .117, .270), M('bin_steel_b', (.42, .42, .42), .35, .8), .012, 3),
                     (.722, .338, 0), (0, 0, 2)),
              K.move(K.box('bin_lid', (0, -.118, 0), (.010, .118, .140), steel, .004, 2), (.866, .338, .276), (0, 14, 2))]
    parts += [quad('towel', [(.372, .000), (.400, .128), (.660, .104), (.632, -.028)], 0, .0014, paper),
              quad('zip_bag', [(.450, -.002), (.470, .075), (.640, .050), (.618, -.060)], .0016, .0060, clear),
              quad('zip', [(.446, -.004), (.452, -.008), (.622, -.066), (.626, -.058)], .0062, .0080, teal)]
    parts += [quad('small_bag', [(.612, -.166), (.522, -.242), (.562, -.292), (.655, -.215)], 0, .0006, clear),
              quad('small_print', [(.595, -.188), (.538, -.238), (.564, -.268), (.624, -.212)], .0007, .0010, M('print_red', (.80, .42, .38), .6))]
    rod = lambda n, a, b, r, m: K.sweep(n, [a, b], K.circle(r, 8), m, up=(0, 0, 1))
    black = M('stirrer_black', (.035, .030, .030), .4)
    parts += [rod('stirrer_a', (.466, -.141, .0030), (.500, -.055, .0030), .0022, black),
              rod('stirrer_b', (.434, -.084, .0022), (.488, -.052, .0022), .0014, M('stirrer_wood', (.50, .40, .30), .6))]
    for i, (x, y) in enumerate(((.648, -.082), (.592, -.052))):
        parts.append(K.move(K.revolve(f'creamer_{i}', [(0, 0), (.0145, 0), (.0150, .002), (.0125, .030), (0, .030)], cream, 20),
                            (x, y, .0062 if i else .0002)))
    parts += [quad('sink', [(.375, -.890), (.600, -.600), (.900, -.830), (.690, -1.120)], 0, .0004, M('sink_dark', (.10, .105, .11), .35, .4))]
    path = K.smooth([(.250, -.262, -.120), (.280, -.254, -.080), (.2959, -.2518, -.0676), (.3144, -.2499, -.0379),
                     (.3404, -.2489, -.0091), (.3600, -.2505, .0060), (.3850, -.2545, .0140), (.4180, -.2610, .0180),
                     (.4537, -.2689, .0204), (.4850, -.2775, .0240), (.5121, -.2866, .0200), (.5600, -.2980, .0080),
                     (.6100, -.3090, .0042)], 4)
    parts.append(K.sweep('cable', path, K.circle(.0032, 8), M('cable_teal', (.05, .28, .34), .45), up=(0, 0, 1)))
    return parts


@K.model
def charuco_board():
    """Printed board of 14 x 9 squares of 20 mm, 5 mm thick, white, with small light squares in the dark ones; corner of the squares at the origin, printed side up."""
    white = M('board_white', (.90, .90, .89), .6)
    top = K.box('squares', (0, 0, .0002), (.28, .18, .0006), M('board_squares', rough=.6, image=_board(K.TEX/'pod_board.png')))
    uv = (top.data.uv_layers.get('UVMap') or top.data.uv_layers.new(name='UVMap')).data
    for l in top.data.loops:
        p = top.data.vertices[l.vertex_index].co
        uv[l.index].uv = p.x/.28, p.y/.18
    return [K.box('board', (-.012, -.012, -.0050), (.292, .192, 0), white, .002, 1), top]
