"""Things of an ILIAD table of oak staves (lid of a small grey pot), brown RAIL tables (toy bread into a bowl, donut onto a plate) and a white PennPAL table. Names start with bricks_."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.kitchen_robot_stand import _strips


def _oak(path):
    return _strips(path, [.86, .67, .42], [.74, .53, .29], 22, 3, 21, .6)


@K.model
def oak_lab(table=(.354, 2.30, -.282, .605), ground=-.76, h=1.75, wood=True, sofa=1.35):
    """A long table of glued oak staves (x0, x1, y0, y1; top at z = 0) on dark legs in a room with black carpet: a black partition at its far end, an orange sofa behind its left side with a carton between, grey cupboards, lamps.
    `wood` False: without the table, for another one that stands there; `sofa`: where its seat begins along x."""
    x0, x1, y0, y1 = table
    top = K.material('bricks_oak', rough=.38, image=_oak(K.TEX/'bricks_oak.jpg'))
    dark, carpet = K.material('bricks_leg', (.05, .05, .055), .5), K.material('bricks_carpet', (.050, .052, .058), .95)
    wall = K.material('bricks_wall', (.60, .61, .63), .85)
    black, orange = K.material('bricks_partition', (.055, .058, .064), .8), K.material('bricks_sofa', (.80, .40, .05), .85)
    card = K.material('bricks_carton', (.27, .23, .19), .8)
    grey, white = K.material('bricks_grey', (.46, .48, .50), .6), K.material('bricks_white', (.82, .83, .84), .5)
    tote = K.material('bricks_tote', (.70, .74, .78), .3)
    lamp = K.material('bricks_lamp', (1., .98, .95), .5, emit=13.)
    X0, X1, Y0, Y1 = -2.0, 4.0, -2.8, 3.0
    parts = [] if not wood else [K.slab('top', (x0, y0, -.040), (x1, y1, 0.), top, .90, .004, 1)]
    parts += [] if not wood else [K.box(f'leg_{i}', (x-.03, y-.03, ground), (x+.03, y+.03, -.0405), dark, .003,
            1) for i, (x, y) in enumerate(((x0+.10, y0+.10), (x1-.10, y0+.10), (x0+.10, y1-.10), (x1-.10, y1-.10)))]
    parts += [K.box('floor', (X0, Y0, ground-.05), (X1, Y1, ground), carpet), K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.05), wall),
              K.box('wall_far', (X1+.0002, Y0, ground), (X1+.08, Y1, h), wall), K.box('wall_near', (X0-.08, Y0, ground), (X0-.0002, Y1, h), wall),
              K.box('wall_left', (X0, Y1+.0002, ground), (X1, Y1+.08, h), wall), K.box('wall_right', (X0, Y0-.08, ground), (X1, Y0-.0002, h), wall)]
    parts += [K.box('partition', (x1+.12, y0-.65, ground+.001), (x1+.17, y1+.45, .95), black, .004, 1)]
    a, b = sofa, y1+.75                                    # the sofa looks towards -y
    parts += [K.box('seat', (a, b, ground+.12), (a+1.75, b+.80, ground+.43), orange, .04, 3),
              K.box('back', (a, b+.60, ground+.4305), (a+1.75, b+.85, ground+.86), orange, .05, 3),
              K.box('arm_0', (a-.16, b, ground+.10), (a-.001, b+.85, ground+.62), orange, .04, 3),
              K.box('arm_1', (a+1.751, b, ground+.10), (a+1.91, b+.85, ground+.62), orange, .04, 3)]
    parts += [K.box(f'foot_{i}', (u, v, ground+.0002), (u+.04, v+.04, ground+.119),
                    dark) for i, (u, v) in enumerate(((a+.05, b+.05), (a+1.65, b+.05), (a+.05, b+.70), (a+1.65, b+.70)))]
    parts += [K.box('carton', (1.55, y1+.06, ground+.0002), (2.05, y1+.55, .02), card, .004, 1),
              K.box('tote', (1.60, y1+.10, .0202), (2.00, y1+.50, .20), tote, .01, 2),
              K.box('tote_lid', (1.58, y1+.08, .2002), (2.02, y1+.52, .222), white, .004, 1)]
    parts += [K.box('cupboard', (.2, 2.45, ground+.0002), (1.0, 2.95, .55), grey, .004, 1),
              K.box('cupboard_2', (3.3, -1.6, ground+.0002), (3.9, -.4, .70), grey, .004, 1),
              K.box('desk', (1.0, -2.6, ground+.68), (2.6, -1.9, ground+.72), white, .003, 1),
              K.box('desk_foot', (1.1, -2.5, ground+.0002), (1.2, -2.0, ground+.679), dark),
              K.box('desk_foot_2', (2.4, -2.5, ground+.0002), (2.5, -2.0, ground+.679), dark),
              K.box('box', (1.5, -2.5, ground+.7202), (2.0, -2.1, ground+1.0), card, .003, 1)]
    parts += [K.box(f'lamp_{i}', (x-.45, y-.10, h-.03), (x+.45, y+.10, h-.001), lamp, .002,
                    1) for i, (x, y) in enumerate(((.2, -.9), (.2, .9), (1.8, -.9), (1.8, .9), (-1.2, 0.)))]
    return K.cut_up(parts)


@K.model
def small_grey_pot(r=.0614, height=.0604, foot=.0545, wall=.0024):
    """Small grey pot, 12 cm wide: a black band below the pale rim and a flat black ear towards +x and -x."""
    grey, black = K.material('bricks_pot_grey', (.47, .50, .53), .35), K.material('bricks_pot_black', (.025, .025, .028), .35)
    prof = [(0, 0), (foot-.004, 0), (foot, .0030), (r-.0032, .032), (r-.0022, height-.018), (r-.0010, height-.0165),
            (r-.0010, height-.0030), (r, height-.0024), (r, height-.0006), (r-.0006, height), (r-wall-.0006, height),
            (r-wall-.0014, height-.0010), (r-wall-.0040, .030), (foot-.0040, .0060), (foot*.6, .0034), (0, .0034)]
    pot = K.revolve('pot', prof, grey, 64)
    K.paint(pot, black, lambda c, n: height-.0180 < c.z < height-.0026 and n.x*c.x+n.y*c.y > 0)
    for s in (1, -1):
        side = [(s*(r-.0022), -.0235), (s*(r+.0060), -.0190), (s*(r+.0195), -.0150), (s*(r+.0195), .0150), (s*(r+.0060), .0190), (s*(r-.0022), .0235)]
        K.join(pot, K.extrude('ear', side if s > 0 else side[::-1], height-.0125, height-.0045, black, .0018, 2))
    return [pot]


@K.model
def pot_black_lid(r=.0636, skirt=.0555, deep=.0055, edge=.0042, dome=.0110, knob=.0150, top=.0300, neck=.0105):
    """Domed lid of near black glass, 12.7 cm wide, with a round black knob. z = 0 is the lower face of its rim; the skirt under it goes `deep` into the pot."""
    black, brown = K.material('bricks_lid_black', (.022, .020, .020), .08), K.material('bricks_lid_knob', (.030, .030, .032), .30)
    up = [(q, edge+dome*(1-(q/(r-.003))**2)**.75) for q in np.linspace(r-.0045, .012, 9)]
    low = [(q, z-.0036) for q, z in up[1:][::-1]]
    prof = [(0, edge+dome-.0036)]+low+[(skirt-.0022, .0010), (skirt-.0018, -deep), (skirt, -deep), (skirt+.0004, 0),
            (r-.0012, 0), (r, .0012), (r, edge-.0014), (r-.0014, edge)]+up+[(0, edge+dome)]
    lid = K.revolve('lid', prof, black, 72)
    z0 = edge+dome
    a = z0+.0036
    side = [(knob, a+(top-.0022-a)*k/4) for k in range(5)]
    return [K.join(lid, K.revolve('knob', [(0, z0-.0020), (neck, z0-.0020), (neck, a-.0012),
            (knob-.0014, a-.0010)]+side+[(knob-.0018, top), (knob*.5, top), (0, top)], brown, 40))]


@K.model
def pot_green_bowl(r=.0779, height=.0562, foot=.0640, wall=.0030):
    """Mint green plastic bowl with a nearly flat floor and a round loop as ear on two sides (+x and -x)."""
    green = K.material('bricks_mint', (.52, .86, .62), .4)
    prof = [(0, .0008), (foot-.007, .0008), (foot-.005, 0), (foot-.001, 0), (foot+.0015, .0030), (r-.0045, height*.6),
            (r-.0018, height-.0040), (r, height-.0030), (r, height-.0008), (r-.0010, height), (r-wall-.0006, height),
            (r-wall-.0018, height-.0020), (r-wall-.0050, height*.6), (foot-.0010, .0065), (foot-.008, .0042), (foot*.5, .0040), (0, .0040)]
    bowl = K.revolve('bowl', prof, green, 64)
    for s in (1, -1):
        line = [(s*(r-.0034), -.0171, height-.0077), (s*(r+.0060), -.0165, height-.0074),
                (s*(r+.0150), -.0100, height-.0073), (s*(r+.0180), 0, height-.0072), (s*(r+.0150), .0100, height-.0073),
                (s*(r+.0060), .0165, height-.0074), (s*(r-.0034), .0171, height-.0077)]
        K.join(bowl, K.sweep('ear', K.smooth(line, 3), K.circle(.0030, 10), green, (0, 0, 1)))
    return [bowl]


@K.model
def plate_brick(n=6, rgb=(.04, .36, .86), pitch=.0159, body=.0096, stud=.0045):
    """Flat blue building plate for small children, n x 2 studs, long side along x."""
    blue = K.material('bricks_brick', rgb, .35)
    a, b = n*pitch/2, pitch
    ob = K.dense(K.box('brick', (-a, -b, 0), (a, b, body), blue, .0006, 1), .0055)
    for i in range(n):
        for j in (-.5, .5):
            K.join(ob, K.move(K.revolve('stud',
                                        [(0, body-.0005), (.0047, body-.0005), (.0047, body+stud-.0005), (.0042, body+stud), (0, body+stud)],
                                        blue, 14), ((i-(n-1)/2)*pitch, j*pitch, 0)))
    return [ob]


@K.model
def hole_block(size=(.085, .039, .0100), at=.0190):
    """Small flat beech block with two holes."""
    wood, dark = K.material('bricks_beech', (.70, .47, .25), .6), K.material('bricks_hole', (.12, .07, .04), .8)
    a, b, h = size
    ob = K.box('block', (-a/2, -b/2, 0), (a/2, b/2, h), wood, .0008, 1)
    for x in (-at, at):
        K.cut(ob, K.move(K.revolve('bore', [(0, .003), (.0062, .003), (.0062, h+.01), (0, h+.01)], dark, 20), (x, 0, 0)))
    return [ob]


@K.model
def grey_bolt(length=.044):
    """Grey plastic toy bolt lying along x, its square head at the end +x."""
    grey = K.material('grey_bolt', (.40, .42, .45), .45)
    ob = K.box('head', (length/2-.010, -.0085, 0), (length/2, .0085, .017), grey, .0010, 1)
    n = 14
    line = []
    for k in range(n):
        x = -length/2+(length-.009)*k/n
        line += [(x, .0040), (x+.0011, .0050)]
    line = [(-length/2-.0004, 0)]+line+[(length/2-.0095, .0046), (length/2-.0095, 0)]
    rod = K.move(K.move(K.revolve('rod', [(r, x) for x, r in line], grey, 14), (0, 0, 0), (0, 90, 0)), (0, 0, .0085))
    return [K.join(ob, rod)]


@K.model
def block_jar(r=.066, height=.205, n=26):
    """Big clear plastic jar with a wide neck, coloured wooden cubes lying in its lower third."""
    clear = K.material('bricks_jar', (.93, .95, .95), .08, clear=.92)
    t = .0022
    out = [(0, 0), (r-.006, 0), (r, .008), (r, height-.050), (r-.010, height-.030), (r-.016, height-.022), (r-.016, height),
           (r-.0185, height), (r-.0185, height-.023), (r-.0125, height-.0315), (r-t, height-.051), (r-t, .010),
           (r-.008, .0030), (0, .0030)]
    parts = [K.revolve('jar', out, clear, 48)]
    g, rgb = np.random.default_rng(4), ((.78, .60, .03), (.80, .28, .03), (.22, .05, .22), (.30, .06, .04), (.05, .14, .10), (.82, .30, .02))
    k = 0
    for z in (.0040, .0340, .0640):
        for u in (-.034, .001, .034):
            for v in (-.034, .001, .034):
                if u*u+v*v > .0476**2 or k >= n or (z > .06 and g.random() < .45):
                    continue
                c = K.material(f'bricks_cube_{k % 6}', rgb[k % 6], .5)
                parts.append(K.move(K.box(f'cube_{k}', (-.0125, -.0125, 0), (.0125, .0125, .025), c, .001, 1),
                                    (u*.86, v*.86, z), (0, 0, float(g.uniform(-8, 8)))))
                k += 1
    return parts


@K.model
def wood_lamp(r=.0767, elbow=(-.065, .240), head=(.172, .312)):
    """Desk lamp: dark round foot, two flat wooden arms (up to the elbow at x, z and back to the head) and a dark grey bell shade that looks down and to +x."""
    grey, wood = K.material('bricks_lamp_grey', (.115, .135, .155), .35), K.material('bricks_lamp_wood', (.80, .64, .40), .55)
    dull = K.material('bricks_lamp_white', (.66, .72, .70), .5)
    foot = K.revolve('foot', [(0, 0), (r-.001, 0), (r, .0015), (r, .0075), (r-.0015, .0090), (0, .0090)], grey, 56)
    parts = [foot, K.box('post', (-.012, -.012, .0092), (.012, .012, .060), grey, .001, 1)]
    ex, ez = elbow
    hx, hz = head
    for name, a, b, y in (('lower', (0, .050), (ex, ez), .0195), ('upper', (ex, ez), (hx, hz), -.0005)):
        d = np.array(b, float)-a
        n = np.array([-d[1], d[0]])/np.hypot(*d)*.011
        d = d/np.hypot(*d)*.012
        o = [tuple(np.array(a)-d-n), tuple(np.array(b)+d-n), tuple(np.array(b)+d+n), tuple(np.array(a)-d+n)]
        parts.append(K.extrude(name, o, y-.0065, y+.0065, wood, .001, 1, axes='xzy'))
    shade = K.revolve('shade', [(0, .0), (.024, .0), (.030, .004), (.036, .050), (.062, .085), (.084, .150), (.082, .150),
                                (.060, .087), (.034, .053), (.028, .007), (0, .003)], grey, 48)
    K.paint(shade, dull, lambda c, n: c.z > .004 and n.x*c.x+n.y*c.y < 0)
    K.move(shade, rot=(0, 118, 0))
    parts.append(K.move(shade, (hx+.030, -.0005, hz+.004)))
    return parts


@K.model
def braided_roll(n=44):
    """Yellow plastic toy loaf, plaited, 91 mm long along x, with a small knob at the end +x. Lies on a flat belly on z = 0."""
    yellow = K.material('bricks_roll', (.93, .60, .03), .30)
    line = K.smooth([(-.0452, .0040), (-.0440, .0100), (-.0395, .0160), (-.0310, .0202), (-.0230, .0208), (-.0150, .0188),
                     (-.0060, .0212), (.0040, .0208), (.0110, .0186), (.0200, .0214), (.0270, .0196), (.0320, .0148),
                     (.0350, .0104),
                     (.0385, .0094), (.0425, .0078), (.0452, .0036)], 3)
    loops = []
    for x, r in line:
        c = min(.0186, r*.92+.0006)
        a = [2*pi*k/n for k in range(n)]
        f = [1+(.035 if r > .015 else 0)*(cos(3*q+x*150)-1) for q in a]
        loops.append([(x, r*u*cos(q), max(0, c+.92*r*u*sin(q))) for q, u in zip(a, f)])
    return [K.loft('roll', loops, yellow)]


@K.model
def croissant(length=.040):
    """Small toy croissant lying flat: a bent roll with five rings, thick in the middle. Its horns point to -y."""
    gold = K.material('croissant', (.95, .58, .14), .45)
    loops, n, m = [], 28, 30
    for k in range(m+1):
        u = -1+2*k/m
        q = u*radians(112)
        R = length*.40
        r = (.0040+.0085*(1-abs(u)**1.7))*(1+.06*cos(u*5*pi))
        if k in (0, m):
            r = .0022
        cx, cy = R*sin(q), R*cos(q)
        loops.append([(cx+r*cos(a)*sin(q), cy+r*cos(a)*cos(q), max(0, (.0106)+r*sin(a)*.95-.0010)) for a in (2*pi*j/n for j in range(n))])
    return [K.loft('croissant', loops, gold)]


@K.model
def wide_orange_bowl(r=.0809, height=.0495, foot=.0560, wall=.0026):
    """Wide, shallow orange plastic bowl with a rounded lip and a flat floor."""
    orange = K.material('bricks_bowl_orange', (.93, .38, .003), .32)
    out = K.smooth([(foot, .0004), (foot+.0060, .0080), (foot+.0130, .0220), (r-.0030, height-.0060)], 5)
    inn = K.smooth([(r-wall-.0032, height-.0060), (foot+.0130-wall, .0228), (foot+.0040-wall*.5, .0095), (foot-.0040, .0044), (foot*.55, .0036)], 5)
    prof = [(0, .0012), (foot-.007, .0012), (foot-.005, 0),
            (foot-.0010, 0)]+[tuple(p) for p in out]+[(r-.0006, height-.0040), (r, height-.0022), (r-.0008, height-.0004),
            (r-.0022, height), (r-wall-.0014, height-.0016)]+[tuple(p) for p in inn]+[(0, .0036)]
    return [K.revolve('bowl', prof, orange, 80)]


@K.model
def pot_yellow_cloth(corners=((.152, .017), (.0, .168), (-.150, .02), (.03, -.13)), thick=.012):
    """Yellow cleaning cloth, folded, as one stiff flat piece; its corners counterclockwise."""
    yellow = K.material('bricks_cloth', (.93, .92, .13), .95)
    return [K.extrude('cloth', K.subdivide([tuple(p) for p in corners], .03), 0, thick, yellow, .0045, 3)]


@K.model
def child_spoon(handle=.070, bowl=.033):
    """Child's spoon lying flat along x: thick coral handle at +x, steel bowl at -x."""
    coral, steel = K.material('bricks_coral', (.95, .27, .10), .45), K.material('bricks_steel', (.72, .73, .74), .2, .95)
    n = 20
    ring = lambda x, w, t, z: [(x, w*cos(2*pi*j/n), z+t*sin(2*pi*j/n)) for j in range(n)]
    grip = K.loft('grip', [ring(x, w, t, t) for x, w, t in ((0, .0032, .0024), (.006, .0050, .0034), (.018, .0070, .0044),
                                (.038, .0084, .0052), (.056, .0080, .0050), (.066, .0056, .0040),
                                (handle, .0016, .0016))], coral)
    neck = K.loft('neck',
                  [ring(x, w, t, z) for x, w, t, z in ((-.022, .0040, .0008, .0032), (-.012, .0024, .0011, .0050), (.004, .0022, .0014, .0030))],
                  steel)
    b = K.loft('scoop', [ring(x, w, .0010, z) for x, w, z in ((-.020-bowl, .0015, .0040), (-.018-bowl, .0070, .0032),
                              (-.011-bowl, .0115, .0018), (-.036, .0128, .0012), (-.027, .0100, .0018),
                              (-.0195, .0038, .0031))], steel)
    return [K.join(K.join(grip, neck), b)]


@K.model
def donut(r=.0325, height=.030, hole=.0085):
    """Brown plastic toy donut with a wavy ring of black icing on top and a dent in place of the hole. z = 0 is its foot."""
    dough, icing = K.material('bricks_dough', (.60, .27, .055), .35), K.material('bricks_icing', (.016, .014, .014), .16)
    c, h = (r+hole*.5)/2, height/2
    a = r-c
    pts = [(c+a*abs(cos(q))**.85*(1 if cos(q) > 0 else -1), h+(h*abs(sin(q))**.85)*(1 if sin(q) > 0 else -1)) for q in np.linspace(-pi/2, pi*.86, 22)]
    prof = [(0, 0)]+[(max(x, .0005), z) for x, z in pts]
    dome = [(prof[-1][0]*f, prof[-1][1]+.0045*(1-f*f)) for f in (.75, .5, .25)]
    ob = K.revolve('donut', prof+dome+[(0, prof[-1][1]+.0045)], dough, 72)
    def wavy(p, _):
        q = np.arctan2(p.y, p.x)
        d = (p.x**2+p.y**2)**.5
        return p.z > height*.62 and hole*1.15 < d < r*(.86+.07*cos(6*q)) and p.z > height*(.80+.07*cos(6*q+pi)-.10)
    K.paint(ob, icing, wavy)
    return [ob]


@K.model
def orange_red_plate(r=.0917, height=.0205, foot=.066, wall=.0028):
    """Orange-red plastic plate, 18 cm wide, with a flat floor and a low steep rim."""
    red = K.material('bricks_plate_red', (.80, .055, .004), .30)
    prof = [(0, .0010), (foot-.006, .0010), (foot-.004, 0), (foot, 0), (foot+.0120, .0040), (r-.0045, .0110),
            (r-.0006, height-.0022), (r, height-.0008), (r-.0010, height), (r-wall, height-.0012), (r-wall-.0048, .0124),
            (foot+.0100, .0064), (foot-.002, .0036), (foot*.5, .0034), (0, .0034)]
    return [K.revolve('plate', prof, red, 80)]


@K.model
def mint_ball(r=.0310):
    """Mint green soft ball of a child, a little flattened below so that it stays where it is put. z = 0 is its foot."""
    mint = K.material('bricks_ball', (.10, .72, .50), .7)
    prof = [(0, .0008)]+[(r*sin(q), r-.0004+r*-cos(q)) for q in np.linspace(.24, pi, 26)][:-1]
    prof[1] = (prof[1][0], 0.0)
    return [K.revolve('ball', [(0, 0)]+prof[1:]+[(0, 2*r-.0004)], mint, 48)]


@K.model
def flat_green_block(size=(.060, .027, .0118)):
    """Flat green wooden building block, long side along x."""
    green = K.material('bricks_block_green', (.02, .55, .30), .45)
    a, b, h = size
    return [K.dense(K.box('block', (-a/2, -b/2, 0), (a/2, b/2, h), green, .0010, 1), .005)]


@K.model
def cork_table(x=.930, y=.575, ground=-.76):
    """Table of light brown particle board, its corner nearest to the arm's right hand at the origin, top at z = 0; to its right (-y) a second table under a white cloth."""
    from models.textures import _noise
    from PIL import Image
    path = K.TEX/'bricks_cork.jpg'
    n = 1024
    g = .5*_noise(n, n, (170, 170), 5)+.3*_noise(n, n, (400, 400), 6)+.2*_noise(n, n, (9, 9), 7)
    g = (g-g.mean())/g.std()
    Image.fromarray((np.clip(np.array([.72, .53, .29])*(1+.09*g[..., None]), 0, 1)*255).astype('uint8')).save(path, quality=92)
    top, dark = K.material('bricks_cork', rough=.36, image=path), K.material('bricks_leg', (.05, .05, .055), .5)
    cloth = K.material('bricks_cloth', (.82, .82, .81), .9)
    parts = [K.slab('top', (0, 0, -.030), (x, y, 0.), top, .60, .003, 1), K.box('cloth', (-.06, -1.05, -.60), (x+.35, -.002, -.0010), cloth, .012, 3)]
    parts += [K.box(f'leg_{i}', (a-.02, b-.02, ground), (a+.02, b+.02, -.0305), dark, .002,
                    1) for i, (a, b) in enumerate(((.05, .05), (x-.05, .05), (.05, y-.05), (x-.05, y-.05)))]
    return parts


@K.model
def grey_crate(length=.376, width=.280, height=.1035):
    """Grey plastic crate upside down, long side along x, with two panels of dark lattice in its long walls."""
    grey, dark = K.material('grey_crate', (.27, .285, .31), .55), K.material('bricks_lattice', (.05, .055, .065), .7)
    parts = [K.box('crate', (-length/2, -width/2, 0), (length/2, width/2, height), grey, .004, 2)]
    for s in (1, -1):
        for x in (-.115, .115):
            y = s*(width/2+.0004)
            parts.append(K.box(f'panel_{s}_{x}', (x-.030, min(y, y-s*.0006), .030), (x+.030, max(y, y-s*.0006), .088), dark))
            parts += [K.box(f'bar_{s}_{x}_{i}', (x-.030+.0145*i, min(y, y+s*.0008), .030),
                            (x-.030+.0145*i+.003, max(y, y+s*.0008), .088), grey) for i in range(5)]
    return parts


@K.model
def pot_cutlery_tray(size=(.436, .310, .0520), wall=.010, div=.0062, low=.0420, floor=.0060):
    """Cutlery tray of bamboo, long side along x, with cutlery that stays in it (one piece with the tray). The largest cell lies along the +y side: there a steel spoon, a knife with a red handle, a brown wooden spoon and a small
    blue one, and between the last two room for one more. z = 0 is its underside."""
    from models import kitchen_island as T3
    a, b, h = size
    wood = K.material('bricks_bamboo', rough=.45, image=_oak(K.TEX/'bricks_oak.jpg'))
    red, brown, blue, pale = K.material('bricks_red_grip', (.72, .035, .025), .3), (.23, .055, .022), (.02, .16, .62), (.36, .56, .80)
    yellow = (.82, .78, .33)
    X, Y = lambda u: u-a/2, lambda v: b/2-v                # u from the end near the arm, v from the +y side
    B = lambda n, u0, u1, v0, v1, z0, z1: K.slab(n, (X(u0), Y(v1), z0), (X(u1), Y(v0), z1), wood, .5, .0010, 1)
    parts = [B('floor', .0005, a-.0005, .0005, b-.0005, 0, floor), B('wall_0', 0, a, 0, wall, floor, h),
             B('wall_1', 0, a, b-wall, b, floor, h), B('end_0', 0, wall, wall, b-wall, floor, h),
             B('end_1', a-wall, a, wall, b-wall, floor, h),
             B('long', wall, a-wall, .1380, .1380+div, floor, low), B('cross', .3350, .3350+div, wall, .1380, floor, low)]
    parts += [B(f'cell_{i}', u, u+div, .1442, b-wall, floor, low) for i, u in enumerate((.0560, .1120, .1720))]
    parts += [B('long_b', .1782, a-wall, .2150, .2150+div, floor, low),
              B('cell_c', .2620, .2620+div, .2212, b-wall, floor, low),
              B('cell_d', .3000, .3000+div, .1442, .2150, floor, low)]
    def put(ps, u, v, yaw, z=floor):                       # a spoon's handle ends at u, v; yaw 180: its bowl towards the arm
        return [K.move(p, (X(u), Y(v), z), (0, 0, yaw)) for p in ps]
    def tone(n, rgb, rough=.4):
        return (n, rgb, rough)
    parts += put(T3.spoon('steel_spoon', L=.215), .262, .0340, 180)
    parts += put(T3.table_knife('red_knife', L=.170), .286, .0600, 180, floor+.0072)
    parts += put(T3.spoon('brown_spoon', L=.240, a=.030, b=.0165, m=tone('bricks_brown', brown)), .268, .0780, 180)
    parts += put(T3.spoon('blue_spoon', L=.118, a=.020, b=.0125, wide=.0085, neck=.0060, m=tone('bricks_blue', blue), arch=.010), .288, .1220, 180)
    parts += put(T3.spoon('yellow_spoon', L=.142, a=.022, b=.0135, wide=.0090, m=tone('bricks_yellow', yellow), arch=.010), .0330, .1500, -90)
    parts += put(T3.spoon('pale_spoon', L=.142, a=.022, b=.0135, wide=.0090, m=tone('bricks_pale', pale), arch=.010), .0880, .1500, -90)
    parts += put(T3.spoon('small_spoon', L=.105, a=.020, b=.0135, wide=.0085), .4200, .1780, 180)
    return parts


@K.model
def steel_butter_knife(L=.228, grip=.108, handle_rgb=None):
    """Steel table knife, the end of its handle at 0, the blade towards +x, 14 mm wide where it is held; rings every 4 mm along the handle for the jaws."""
    from models import kitchen_island as T3
    steel = T3.mat(T3.STEEL)
    line = [(.0004, .0030, .0022), (.0030, .0058, .0034), (.0080, .0072, .0040), (.0300, .0070, .0042),
            (.0600, .0062, .0042), (.0850, .0058, .0040), (.1000, .0060, .0040), (grip-.0030, .0068, .0042),
            (grip, .0060, .0030)]
    xs = np.r_[.0004, .0014, .0030, np.arange(.006, grip-.003, .004), grip-.0015, grip]
    w, t = (np.interp(xs, [q[0] for q in line], [q[i] for q in line]) for i in (1, 2))
    handle = K.loft('knife_handle', [[(x, y, z) for y, z in K.oval(0, 0, a, b, b, 2.6, 20)] for x, a, b in zip(xs, w, t)],
                    steel if handle_rgb is None else K.material('bricks_handle', handle_rgb, .38))
    blade = K.extrude('knife_blade', [(grip-.002, -.0045), (grip+.006, -.0085), (L-.040, -.0092), (L-.012, -.0060),
            (L, .0035), (L-.006, .0085), (L-.030, .0098), (grip+.006, .0088),
            (grip-.002, .0045)], -.0011, .0011, T3.mat(T3.BLADE), .0003, 1)
    return [handle, blade]


@K.model
def mesh_basket(size=(.190, .125), height=.055):
    """Low black tray of wire mesh, open at the top, long side along x."""
    black = K.material('bricks_wire', (.022, .022, .025), .55)
    a, b = size[0]/2, size[1]/2
    parts = [K.box('floor', (-a, -b, 0), (a, b, .0015), black)]
    for s in (1, -1):
        parts += [K.box(f'rim_x{s}', (-a, min(s*b, s*(b-.004)), height-.006), (a, max(s*b, s*(b-.004)), height), black),
                  K.box(f'rim_y{s}', (min(s*a, s*(a-.004)), -b+.0042, height-.006), (max(s*a, s*(a-.004)), b-.0042, height), black)]
        parts += [K.box(f'wire_x{s}_{i}', (x, min(s*(b-.001), s*(b-.003)), .0016),
                        (x+.0022, max(s*(b-.001), s*(b-.003)), height-.0061),
                        black) for i, x in enumerate(np.arange(-a+.0005, a-.002, .0098))]
        parts += [K.box(f'wire_y{s}_{i}', (min(s*(a-.001), s*(a-.003)), y, .0016),
                        (max(s*(a-.001), s*(a-.003)), y+.0022, height-.0061),
                        black) for i, y in enumerate(np.arange(-b+.0055, b-.007, .0098))]
    return parts
