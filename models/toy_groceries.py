"""Things of (DROID recordings of RAIL's brown table: toy pot, toy food, wooden blocks), measured in both room pictures of their recordings. z = 0 is the foot of every thing.
What jaws may hold has mesh points every 5 mm."""
from math import atan2, cos, pi, sin

import numpy as np

from models import kit as K


def _tone(rgb):
    return '_'.join(f'{100*c:.0f}' for c in rgb)


@K.model
def cream_pot(r=.0625, foot=.0457, height=.0617, wall=.0030, tip=.0835):
    """Cream toy cooking pot: a round belly on a narrower foot, a teal stripe below the rim and two flat teal handles along x."""
    cream, teal = K.material('groceries_cream', (.90, .87, .74), .32), K.material('groceries_teal', (.015, .47, .50), .35)
    out = [(0, 0), (foot-.0030, 0), (foot, .0008), (.0535, .0045), (.0582, .0090), (.0605, .0150), (.0613, .0230),
           (.0618, .0330), (.0622, .0430), (.0624, .0455), (.0624, .0500), (.0624, .0545), (r, height-.0016),
           (r-.0006, height-.0004), (r-.0014, height)]
    ins = [(r-wall+.0010, height), (r-wall, height-.0010)]+[(.0624-wall, .0520), (.0621-wall, .0400), (.0615-wall, .0280),
           (.0600-wall, .0180), (.0560-wall, .0100), (.0490-wall, .0055), (.0400, .0042), (0, .0040)]
    pot = K.revolve('pot', K.densify(out, .0060)+K.densify(ins, .0060), cream, 72)
    K.paint(pot, teal, lambda c, n: .0456 < c.z < .0544 and np.hypot(c.x, c.y) > .0608)
    for i, s in enumerate((1, -1)):
        side = [(.0607, .0175), (tip-.0040, .0135), (tip-.0010, .0120), (tip, .0085)]
        line = [(s*x, s*y) for x, y in [(a, -b) for a, b in side]+[(a, b) for a, b in side[::-1]]]
        pot = K.join(pot, K.extrude(f'handle_{i}', line, .0478, .0528, teal, .0012, 2))
    pot.name = 'pot'
    return [pot]


@K.model
def flower_block(lobe=.0098, reach=.0122, height=.0400, rgb=(.06, .33, .78)):
    """Blue wooden block whose cross-section is a four-leaved flower: round lobes along +-x and +-y, 37 mm across two neighbours. Stands on z = 0."""
    paint, line = K.material('groceries_block_'+_tone(rgb), rgb, .5), []
    for q in np.linspace(0, 2*pi, 64, endpoint=False):
        d = (q+pi/4) % (pi/2)-pi/4                       # angle to the nearest lobe
        w = reach*cos(d)+(lobe**2-(reach*sin(d))**2)**.5
        line.append((w*cos(q), w*sin(q)))
    rows = [(0, .0006), (.0006, 0)]+[(z, 0) for z in np.linspace(.0050, height-.0050, 7)]+[(height-.0006, 0), (height, .0006)]
    return [K.loft('block', [[(x*(1-d/.022), y*(1-d/.022), z) for x, y in line] for z, d in rows], paint)]


def _corn(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (1024, 280), (28, 92, 48))
    d, r = ImageDraw.Draw(im), np.random.default_rng(5)
    for x in range(420, 1024, 14):                       # kernels
        for y in range(70, 230, 14):
            d.ellipse((x+r.integers(-2, 3), y, x+12, y+12), fill=((238, 196, 40), (224, 172, 24), (246, 214, 80))[r.integers(3)])
    d.rectangle((0, 0, 1024, 26), fill=(222, 178, 40))
    d.rectangle((110, 26, 400, 280), fill=(228, 226, 214))
    d.rectangle((150, 50, 360, 92), fill=(28, 92, 48))
    for i in range(6):
        d.rectangle((135, 112+i*25, 372-18*(i % 3), 118+i*25), fill=(110, 112, 104))
    im.save(path)
    return path


@K.model
def corn_tin(r=.0324, height=.0555):
    """Empty opened tin of corn: green label with yellow kernels and a pale panel, bare steel inside."""
    steel, w = K.material('groceries_tin', (.62, .64, .67), .35, .7), .0011
    line = [(0, .0008), (r-.003, .0008), (r-.002, 0), (r-.0002, .0006), (r-.0002, .0020), (r-.0008, .0032),
            (r-.0008, height-.0040), (r, height-.0028), (r, height-.0006), (r-.0006, height), (r-.0016, height-.0004),
            (r-.0008-w, height-.0030), (r-.0008-w, .0030), (r-.004, .0022), (0, .0022)]
    ob = K.revolve('tin', K.densify(line, .0060), steel, 56)
    K.paint(ob, K.material('groceries_corn_label', rough=.45, image=_corn(K.TEX/'groceries_corn_label.png')), lambda c,
            n: .0032 < c.z < height-.0040 and np.hypot(c.x, c.y) > r-.0012)
    uv, slot, me = ob.data.uv_layers['UVMap'].data, len(ob.data.materials)-1, ob.data
    for p in me.polygons:
        if p.material_index == slot:
            for i in p.loop_indices:
                uv[i].uv = uv[i].uv[0], min(max((me.vertices[me.loops[i].vertex_index].co.z-.0032)/(height-.0072), 0), 1)
    return [ob]


def _icing(path):
    """Pink icing from its edge (below) to its middle (above), with short dark sprinkles."""
    from PIL import Image, ImageDraw
    im, r = Image.new('RGB', (1024, 512), (226, 92, 140)), np.random.default_rng(11)
    d = ImageDraw.Draw(im)
    for _ in range(120):
        x, y, a = r.integers(0, 1024), 512-512*r.random()**.8, r.random()*pi
        d.line((x-15*cos(a), y-11*sin(a), x+15*cos(a), y+11*sin(a)), fill=((120, 18, 60), (246, 170, 196))[r.random() < .25], width=8)
    im.save(path)
    return path


@K.model
def cupcake(foot=.0154, r=.0259, height=.0482):
    """Toy cupcake: a pleated dark brown case and a dome of pink icing with sprinkles."""
    case, icing = K.material('groceries_case', (.145, .070, .045), .55), K.material('groceries_icing', rough=.35, image=_icing(K.TEX/'groceries_icing.png'))
    n, loops, skin = 72, [], [(0, foot-.0008), (.0008, foot), (.0060, foot+.0022), (.0120, foot+.0046), (.0180, foot+.0070), (.0215, foot+.0082)]
    for z, q in skin:
        loops.append([(q*(1-.022*(k % 3 == 0))*cos(2*pi*k/n), q*(1-.022*(k % 3 == 0))*sin(2*pi*k/n), z) for k in range(n)])
    body = K.loft('cupcake', loops, case)
    top = [(0, .0205), (.0215, .0205), (.0245, .0212), (r-.0002, .0235), (r, .0270), (r-.0010, .0315), (.0232, .0360),
           (.0205, .0395), (.0190, .0405), (.0168, .0440), (.0130, .0465), (.0070, .0478), (0, height)]
    dome = K.revolve('icing', top, icing, n)
    ob = K.join(body, dome)
    ob.name = 'cupcake'
    return [ob]


@K.model
def painted_cylinder(r=.0156, height=.0575, rgb=(.94, .86, .04)):
    """Painted wooden cylinder standing on z = 0."""
    paint = K.material('groceries_block_'+_tone(rgb), rgb, .5)
    return [K.revolve('cylinder', K.densify([(0, 0), (r-.0006, 0), (r, .0006), (r, height-.0006), (r-.0006, height), (0, height)], .0050), paint, 40)]


@K.model
def painted_block(size=(.0700, .0370, .0185), rgb=(.95, .36, .02)):
    """Painted wooden block lying on z = 0, points every 5 mm where jaws may hold it."""
    paint = K.material('groceries_block_'+_tone(rgb), rgb, .5)
    a, b, h = size[0]/2, size[1]/2, size[2]
    n, rows = K.subdivide([(a, -b), (a, b), (-a, b), (-a, -b)], .0052), max(2, round((h-.0012)/.0050))
    levels = [(0, .0006), (.0006, 0)]+[(.0006+(h-.0012)*k/rows, 0) for k in range(1, rows)]+[(h-.0006, 0), (h, .0006)]
    return [K.loft('block', [[(x*(1-d/a), y*(1-d/b), z) for x, y in n] for z, d in levels], paint)]


@K.model
def half_round(length=.0300, r=.0187, rgb=(.01, .50, .36)):
    """Half of a wooden cylinder lying on its flat face, its axis along x."""
    paint = K.material('groceries_block_'+_tone(rgb), rgb, .55)
    line = K.subdivide([(-r+.0004, 0), (r-.0004, 0)], .0052)[:-1]
    line = [p for p in line if p[1] == 0 and abs(p[0]) <= r]
    arc = [(r*cos(q), r*sin(q)) for q in np.linspace(.03, pi-.03, 21)]
    flat = [(x, 0.) for x in np.linspace(-r+.0006, r-.0006, 7)]
    n = max(2, round(length/.005))
    return [K.loft('half', [[(length*(k/n-.5), y, z) for y, z in flat+arc] for k in range(n+1)], paint)]


@K.model
def orange_cloth(corners=((.075, .080), (-.075, .080), (-.075, -.080), (.075, -.080)), thick=.0110, upper=.94):
    """Orange cloth folded twice and lying flat: its corners as they lie, counterclockwise; the upper layer covers a little less than the lower one."""
    felt = K.material('orange_cloth', (.98, .40, .0), .95)
    c = np.array(corners, float)

    def round_off(c):
        line = []
        for i in range(4):
            p, a, b = c[i], c[i-1], c[(i+1) % 4]
            a, b = (a-p)/np.linalg.norm(a-p), (b-p)/np.linalg.norm(b-p)
            line += [tuple(p+.012*a), tuple(p+.0035*(a+b)), tuple(p+.012*b)]
        return K.subdivide(line, .03)
    low = K.extrude('cloth', round_off(c), 0, .55*thick, felt, .0020, 2)
    mid = c.mean(0)
    top = K.extrude('fold', round_off(mid+(c-mid)*upper+(c[0]-mid)*(1-upper)*.8), .55*thick+.0001, thick, felt, .0020, 2)
    return [low, top]


@K.model
def shallow_red_bowl(r=.0887, height=.0455, foot=.0535, wall=.0030):
    """Shallow red plastic party bowl: a wide flat floor, sloping sides and a broad rim with a pressed pattern."""
    red = K.material('groceries_bowl_red', (.72, .035, .03), .28)
    out = [(0, .0006), (foot-.0060, .0006), (foot-.0040, 0), (foot, .0006), (foot+.0050, .0040), (r-.0190, height-.0110),
           (r-.0150, height-.0060), (r-.0030, height-.0042), (r, height-.0026), (r-.0004, height-.0004)]
    ins = [(r-.0020, height), (r-.0120, height-.0012), (r-.0150-.0014, height-.0030), (r-.0190-wall, height-.0095),
           (foot+.0050-wall, .0062), (foot-.0040, .0036), (0, .0034)]
    bowl = K.revolve('bowl', K.densify(out, .0070)+K.densify(ins, .0070), red, 80)
    for v in bowl.data.vertices:                             # the pattern: shallow notches along the rim
        q = np.hypot(v.co.x, v.co.y)
        if q > r-.0125 and v.co.z > height-.0014:
            v.co.z -= .0011*(round((atan2(v.co.y, v.co.x)/(2*pi)*80)) % 4 == 0)
    return [bowl]


@K.model
def basketball(r=.0285):
    """Small foam basketball resting on z = 0."""
    skin = K.material('groceries_ball', rough=.6, image=_ball(K.TEX/'groceries_ball.png'))
    line = [(0, 0)]+[(r*sin(q), r-r*cos(q)) for q in np.linspace(0, pi, 25)[1:-1]]+[(0, 2*r)]
    return [K.revolve('ball', line, skin, 48)]


def _ball(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (1024, 512), (224, 92, 20))
    d = ImageDraw.Draw(im)
    for x in (0, 256, 512, 768, 1023):
        d.line((x, 0, x, 512), fill=(40, 24, 18), width=11)
    d.line((0, 256, 1024, 256), fill=(40, 24, 18), width=9)
    im.save(path)
    return path


@K.model
def pliers(over=.0046):
    """Open slip-joint pliers as they lie: the pivot in the origin, z = 0 the table. One handle leads to -x, the other to +y, both steel, then orange, then black rubber towards their ends; two short jaws.
    One rigid piece. over: the end of the second handle lies so much higher (on a fork)."""
    steel = K.material('groceries_plier_steel', (.42, .42, .43), .32, .85)
    orange = K.material('groceries_plier_orange', (.80, .24, .04), .55)
    black = K.material('groceries_plier_black', (.022, .022, .024), .6)

    def bar(name, rows, mat):
        """rows: x, y, z of its middle, half width, half height"""
        P = [Vector2(*r[:2]) for r in rows]
        loops = []
        for i, (x, y, z, w, h) in enumerate(rows):
            t = P[min(i+1, len(P)-1)]-P[max(i-1, 0)]
            t = t/np.hypot(*t)
            n = np.array([-t[1], t[0]])
            loops.append([(x+n[0]*w*c, y+n[1]*w*c, z+h*s) for c, s in ((abs(cos(a))**.7*np.sign(cos(a)),
                    abs(sin(a))**.7*np.sign(sin(a))) for a in np.linspace(0, 2*pi, 20, endpoint=False))])
        return K.loft(name, loops, mat)

    def dense(rows, step=.0050):
        out = [rows[0]]
        for a, b in zip(rows, rows[1:]):
            k = max(1, int(np.ceil(np.hypot(b[0]-a[0], b[1]-a[1])/step)))
            out += [tuple(np.array(a)+(np.array(b)-np.array(a))*i/k) for i in range(1, k+1)]
        return out
    line = K.smooth([(-.0300, .0030, 0), (-.0550, .0010, 0), (-.0760, .0020, 0), (-.0980, .0110, 0), (-.1150, .0240, 0)], 5)
    one = [(p.x, p.y, .0070, .0072-.0010*k/len(line), .0068) for k, p in enumerate(line)]
    one = [(one[0][0]+.0010, one[0][1], .0070, .0040, .0045)]+one+[(one[-1][0]-.0028, one[-1][1]+.0022, .0070, .0036, .0036)]
    line = K.smooth([(-.0005, .0300, 0), (.0002, .0540, 0), (-.0040, .0740, 0), (-.0145, .0950, 0), (-.0290, .1110, 0)], 5)
    two = [(p.x, p.y, .0070+over*max(0, min(1, (k/len(line)-.35)/.35)), .0072-.0010*k/len(line), .0068) for k, p in enumerate(line)]
    two = [(two[0][0], two[0][1]-.0010, .0070, .0040, .0045)]+two+[(two[-1][0]-.0024, two[-1][1]+.0026, two[-1][2], .0036, .0036)]
    body = bar('pliers', dense([(-.0400, .0026, .0070, .0044, .0036), (-.0200, .0020, .0070, .0070, .0036),
                                (-.0060, .0010, .0070, .0110, .0036), (.0060, -.0010, .0070, .0105, .0036),
                                (.0200, -.0050, .0070, .0070, .0036), (.0320, -.0060, .0070, .0045, .0034),
                                (.0380, -.0040, .0070, .0022, .0028)]), steel)
    cross = bar('cross', dense([(.0000, .0400, .0070, .0044, .0030), (.0000, .0200, .0070, .0068, .0030),
                                (.0000, .0040, .0070, .0100, .0030), (.0030, -.0100, .0070, .0085, .0030),
                                (.0090, -.0220, .0070, .0055, .0030), (.0100, -.0320, .0070, .0026, .0026)]), steel)
    body = K.join(body, cross)
    body = K.join(body, K.revolve('bolt', [(0, .0010), (.0055, .0010), (.0062, .0020), (.0062, .0120), (.0055, .0130), (0, .0130)], steel, 24))
    for name, rows in (('one', one), ('two', two)):
        body = K.join(body, bar(name, dense(rows), black))
    K.paint(body, orange, lambda c,
            n: (-.0750 < c.x < -.0285 and abs(c.y) < .012 and np.hypot(c.x, c.y) > .0288) or (.0285 < c.y < .0730 and abs(c.x) < .012))
    body.name = 'pliers'
    return [body]


def Vector2(x, y):
    return np.array([x, y], float)


@K.model
def toy_groceries_corner(top=-.2140, ground=-.945):
    """Corner of an office lab with an arm in it: a black desk with a wooden shape sorter, two red bowls, a tube of toothpaste and two forks on it, a big carton behind, a white desk with a white box, an oak desk
    with a white plush toy, dark curtains and white blinds. In the arm's frame; the things on the black desk are measured, the rest is only roughly alike."""
    from models.white_cookware import white_cookware_table_fork
    from models.motions import paste_tube, sorter_box
    lack, leg = K.material('groceries_desk_black', (.030, .030, .032), .42), K.material('desk_black', (.025, .025, .028), .45)
    white, wall = K.material('groceries_desk_white', (.86, .86, .86), .4), K.material('groceries_wall', (.86, .86, .84), .9)
    carton, tape = K.material('carton_brown', (.50, .345, .19), .85), K.material('carton_tape', (.66, .48, .30), .5)
    dark = K.material('groceries_curtain', (.035, .035, .040), .95)
    blind, lid = K.material('groceries_blind', (.93, .95, .97), .9, emit=.6), K.material('groceries_bin', (.05, .065, .12), .45)
    screen = K.material('groceries_screen', (.02, .02, .025), .2)
    put = lambda parts, xy, z, yaw: [K.move(p, (*xy, z), (0, 0, yaw)) for p in parts]

    def desk(name, corner, yaw, a, b, z, mat):
        out = [K.box(name, (0, 0, z-.028), (a, b, z), mat, .003, 2)]
        out += [K.box(f'{name}_leg_{i}', (x, y, ground), (x+.05, y+.05, z-.0282), leg, .003,
                      1) for i, (x, y) in enumerate(((.03, .03), (a-.08, .03), (.03, b-.08), (a-.08, b-.08)))]
        return put(out, corner, 0, yaw)
    parts = desk('black_desk', (.2989-1.30*-.351, .2285-1.30*.936), 20.2, .66, 1.30, top, lack)
    parts += desk('white_desk', (.030, .345), 38., .50, .85, top, white)
    from models.birch_table_objects import oak_table
    parts += oak_table('oak_desk', (.845, .240), 12.2, (.80, 1.10), top, ground)
    s = sorter_box()
    parts += put(s[0] if isinstance(s, tuple) else s, (.8149, -.0619), top+.0002, -23.4)
    for i, (x, y) in enumerate(((.6778, .0210), (.7370, .2112))):
        b = shallow_red_bowl()
        b[0].name = f'bowl_{i}'
        parts += put(b, (x, y), top+.0002, 40*i)
    green, red = K.material('groceries_toy_green', (.02, .42, .16), .4), K.material('groceries_toy_red', (.80, .10, .06), .45)
    toy = K.loft('toy', [[(x, .5*w*c, .0245+w*s) for c, s in K.circle(1., 20)] for x, w in ((-.042, .010), (-.038, .020),
            (-.020, .0225), (.000, .0170), (.018, .0175), (.030, .0215), (.040, .0200), (.044, .010))], green)
    parts += put([K.move(toy, (0, 0, .012))], (.700, .008), top+.0040, 20)
    parts += put([K.box('toy_block', (-.016, -.016, 0), (.016, .016, .028), red, .001, 1)], (.6440, .0220), top+.0044, 30)
    parts += put([K.box('toy_block_2', (-.014, -.020, 0), (.014, .020, .026), red, .001, 1)], (.8380, .1500), top+.0004, 10)
    paste = paste_tube(width=.050, height=.150, cap=.0165, rgb=(.10, .28, .72), lid=(.90, .90, .92))
    paste = paste[0] if isinstance(paste, tuple) else paste
    parts += put([K.move(p, rot=(90, 0, 0)) for p in paste], (.600, -.0700), top+.0185, 62)
    for i, (at, yaw, length) in enumerate((((.6458, .1731), 148.5, .152), ((.6581, .1148), 224.4, .183))):
        f = white_cookware_table_fork(length=.193)
        for p in f[0] if isinstance(f, tuple) else f:
            p.data.transform(K.Matrix.Diagonal((length/.193, length/.193, .45, 1)))
            p.name += f'_{i}'
            parts += put([p], at, top+.0003, yaw)
    parts += put([K.box('big_carton', (0, 0, 0), (.50, .42, .400), carton, .002, 1), K.box('big_carton_tape', (.02, .4201, .180), (.48, .4204, .230), tape)],
                 (.8200-.42*-.42-.26, -.4350-.42*.91-.02), top+.0002, 24.8)
    parts += put([K.box('white_box', (0, 0, 0), (.30, .22, .30), white, .002, 1), K.box('white_box_print', (.03, -.0004, .05), (.16, -.0001, .22), lid)],
                 (.1700, .6500), top+.0002, 38)
    plush = K.revolve('plush',
                      [(0, 0), (.070, 0), (.088, .020), (.085, .060), (.070, .110), (.045, .150), (.020, .166), (0, .170)],
                      K.material('groceries_plush', (.90, .88, .85), .95), 40)
    parts += put([plush], (1.090, .560), top+.0002, 0)
    parts += put([K.box('dark_box', (-.07, -.05, 0), (.07, .05, .060), screen, .003, 2),
                  K.box('small_carton', (-.05, .13, 0), (.11, .21, .045), tape, .002, 1)], (.965, .480), top+.0002, 20)
    parts += put([K.box('bin_lid', (0, 0, 0), (.42, .62, .050), lid, .012, 3)], (1.080, -.330), top-.0290, 20.2)
    parts += put(desk('back_bench', (0, 0), 0, .60, .90, top-.032, leg), (1.075, -.460), 0, 20.2)
    floor = K.box('floor', (-1.6, -2.4, ground-.02), (4.0, 3.0, ground), K.material('groceries_carpet', (.085, .085, .095), .95))
    parts += [floor, K.box('wall_back', (4.0, -2.4, ground), (4.05, 3.0, 1.9), wall),
              K.box('wall_right', (-1.6, -2.45, ground), (4.0, -2.4, 1.9), wall),
              K.box('wall_left', (-1.6, 3.0, ground), (4.0, 3.05, 1.9), dark)]
    for i in range(4):
        parts.append(K.box(f'blind_{i}', (-1.0+1.25*i, -2.398, -.35), (.15+1.25*i, -2.385, 1.75), blind))
    parts.append(K.box('ceiling', (-1.6, -2.4, 1.9), (4.0, 3.0, 1.95), wall))
    lamp = K.material('panel_light', (1., .98, .95), .5, emit=9.)
    for i, (x, y) in enumerate(((.2, -.9), (.2, .9), (1.6, -.9), (1.6, .9), (3.0, 0))):
        parts.append(K.box(f'lamp_{i}', (x-.3, y-.3, 1.885), (x+.3, y+.3, 1.899), lamp))
    parts += [K.box('curtain_0', (3.96, .10, ground), (3.985, 1.90, 1.7), dark),
              K.box('blind_back', (3.985, -2.0, -.3), (3.998, -.2, 1.75), blind),
              K.box('monitor', (2.10, .20, -.02), (2.13, .72, .30), screen, .004, 2)]
    return parts
