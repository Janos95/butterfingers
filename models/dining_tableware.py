"""Things and room of DROID's IPRL recordings edf28ef3 (1 January 2024): a round black dining table by a window with upright blinds, a kitchen beside it.

Everything of the table stands with z = 0 on its top. The arm's cart was moved between the recordings, the room (wide_room) was not: it is placed at the table's middle,
turned by `yaw`: x along the window wall towards the kitchen, y towards that wall."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T

GROUND = -.76


def _waffle(path, a, b):
    n = 1024
    y, x = np.mgrid[0:n, 0:n]/n
    cell = .5+.25*np.sin(2*pi*64*x)+.25*np.sin(2*pi*64*y)
    return T._save(path, T._mix(a, b, np.clip(.45*cell+.55*T._noise(n, n, (5, 5), 41), 0, 1)))


def _planks(path):
    n, k = 1024, 8
    y, x = np.mgrid[0:n, 0:n]
    row = y*k//n
    r = np.random.default_rng(12)
    tone = r.uniform(.65, 1.15, k)[row]
    grain = np.clip(.5*T._noise(n, n, (90, 4), 43)+.5*T._noise(n, n, (240, 8), 44), 0, 1)
    rgb = T._mix([.085, .058, .040], [.20, .145, .10], grain)*tone[..., None]
    rgb[(y % (n//k)) < 2] *= .4
    return T._save(path, rgb)


@K.model
def dining_table(r=.531, ground=GROUND):
    """Round black wooden table, 1.06 m wide, on four tapering legs."""
    black = K.material('table_black', (.017, .0165, .017), .55)
    top = K.extrude('top', K.circle(r, 144), -.024, 0, black, .004, 2)
    parts = [top, K.revolve('apron', [(.395, -.110), (.415, -.110), (.415, -.0245), (.395, -.0245)], black, 64)]
    for i in range(4):
        a = radians(45+90*i)
        c, s = .372*cos(a), .372*sin(a)
        parts.append(K.loft(f'leg_{i}',
                            [[(c+x*w, s+y*w, z) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for w, z in ((.014, ground), (.024, -.12), (.024, -.0246))],
                            black))
    return parts


@K.model
def steel_pot(r=.1155, height=.111, wall=.0020, lip=.1215):
    """Brushed steel cooking pot, 24 cm, with a bent-out rim and two wire handles at +x and -x."""
    steel, bright = K.material('pot_steel', (.50, .49, .47), .24, .95), K.material('pot_inside', (.66, .65, .62), .34, .45)
    wire = K.material('pot_wire', (.72, .72, .71), .16, .95)
    q = r-wall
    out = [(0, 0), (.040, 0), (.075, 0), (r-.010, 0), (r-.003, .0022), (r, .009)]+[(r, z) for z in np.linspace(.020, height-.0055, 9)]
    rim = [(r+.0018, height-.0032), (lip-.0008, height-.0022), (lip, height-.0011), (lip-.0008, height), (r+.0004, height),
           (q+.0006, height-.0016), (q, height-.0040)]
    inside = [(q, z) for z in np.linspace(height-.010, .014, 9)]+[(q-.003, .0062), (q-.010, .0040), (.075, .0040), (.040, .0040), (0, .0040)]
    pot = K.revolve('pot', out+rim+inside, steel, 112)
    K.paint(pot, bright, lambda c, n: (c.x*n.x+c.y*n.y < 0 or n.z > .5) and c.z > .003)
    for i, s in enumerate((1, -1)):
        half = .041
        x = (r**2-half**2)**.5
        path = K.smooth([(s*(x-.0008), -half, .0800), (s*(x+.012), -half-.001, .0800), (s*(x+.034), -half+.006, .0830),
                         (s*(x+.045), -.018, .0850), (s*(x+.045), .018, .0850),
                         (s*(x+.034), half-.006, .0830), (s*(x+.012), half+.001, .0800), (s*(x-.0008), half, .0800)], 5)
        pot = K.join(pot, K.sweep(f'wire_{i}', path, K.circle(.0034, 12), wire, (0, 0, 1)))
    pot.name = 'pot'
    return [pot]


@K.model
def glass_lid(r=.1258, dome=.0225, top=.0642, foot=.050, wide=.0162, see=0.):
    """Domed glass lid of the pot, 25 cm, with a steel band round its edge and a bow handle of steel along y. z = 0 is the lower face of the band; a ring below it goes 5 mm into the pot.
    see: how clear the glass is (.96); 0: drawn as a pale, shiny, solid dome, as in the sims from before the renderer knew glass."""
    glass = K.material('lid_glass_clear', (.95, .97, .96), .05, clear=see) if see else K.material('lid_glass', (.60, .64, .64), .07)
    steel, bright = K.material('lid_band', (.70, .69, .67), .2, .95), K.material('lid_handle', (.76, .755, .74), .13, .95)
    a, t = .1172, .0042

    def h(q):
        return .0068+dome*(1-(q/a)**2)
    line = [(0, h(0)-t), *((q, h(q)-t) for q in np.linspace(.012, .104, 9)), (.1075, -.0050), (.1108, -.0050), (.1112, -.0004), (.1120, 0)]
    line += [(q, 0) for q in (.1165, .1215)]+[(r-.0014, .0003), (r, .0020), (r, .0062), (r-.0016, .0080), (a+.0006, .0084),
            (a-.0002, h(a-.0002)), *((q, h(q)) for q in np.linspace(.112, .012, 11)), (0, h(0))]
    lid = K.revolve('lid', line, glass, 112)
    K.paint(lid, steel, lambda c, n: (c.x**2+c.y**2)**.5 > .1168 or c.z < .0002)
    z = h(foot)
    u = [(-1, foot+.0085, z+.0012), (-1, foot, z+.0030), (-1, foot-.0085, z+.0062), (-1, .0370, z+.0180), (-1, .0290, top-.0145), (-1, .0150, top-.0042)]
    path = K.smooth([(0, -y, v) for _, y, v in u]+[(0, 0, top-.0022)]+[(0, y, v) for _, y, v in u[::-1]], 5)
    strap = [(.5*wide*(1 if c > 0 else -1)*abs(c)**.35, .0021*(1 if s > 0 else -1)*abs(s)**.7) for c, s in K.circle(1., 20)]
    lid = K.join(lid, K.sweep('handle', path, strap, bright))
    for s in (1, -1):
        lid = K.join(lid, K.move(K.revolve('foot', [(0, -.006), (.0052, -.006), (.0052, .0052), (.0040, .0066), (0, .0070)], bright, 24), (0, s*foot, z)))
    lid.name = 'lid'
    return [lid]


@K.model
def flat_towel(corners=((.215, .152), (-.215, .152), (-.215, -.152), (.215, -.152)), thick=.0085):
    """Light blue waffle towel, folded and lying flat: its four corners as they lie, counterclockwise, the stitched hem along the first edge, the tag at its start."""
    blue = K.material('towel_blue', rough=.95, image=_waffle(K.TEX/'towel_blue.jpg', [.35, .46, .59], [.50, .61, .74]))
    thread, tag = K.material('towel_thread', (.80, .84, .86), .9), K.material('towel_tag', (.88, .88, .87), .7)
    c = np.array(corners, float)
    line = []
    for i in range(4):                                   # corners rounded by 9 mm, long edges cut up
        p, a, b = c[i], c[i-1], c[(i+1) % 4]
        a, b = (a-p)/np.linalg.norm(a-p), (b-p)/np.linalg.norm(b-p)
        line += [tuple(p+.012*a), tuple(p+.0035*(a+b)), tuple(p+.012*b)]
    towel = K.extrude('towel', K.subdivide(line, .03), 0, thick, blue, .0032, 3)
    K.box_uv(towel, .30)
    e, f = c[0], c[1]
    d = (f-e)/np.linalg.norm(f-e)
    n = np.array([-d[1], d[0]])
    parts = [towel]
    for i, off in enumerate((.034, .041)):
        a, b = e+n*off+d*.012, f+n*off-d*.012
        w = n*.0007
        parts.append(K.extrude(f'stitch_{i}', [tuple(p) for p in (a-w, b-w, b+w, a+w)], thick+.00005, thick+.0005, thread))
    p = e+d*.045
    parts.append(K.extrude('tag', [tuple(q) for q in (p-n*.022, p+d*.030-n*.022, p+d*.030-n*.0005, p-n*.0005)], .001, .0022, tag))
    return parts


@K.model
def towel_roll(r=.074, height=.270):
    """Kitchen roll on a steel stand with a round foot, 325 mm high."""
    paper, steel = K.material('kitchen_paper', (.90, .90, .89), .95), K.material('stand_steel_bright', (.66, .66, .65), .25, .9)
    foot = K.revolve('stand', [(0, 0), (.088, 0), (.090, .002), (.090, .011), (.087, .013), (.0072, .013), (.0072, .294),
                               (.0125, .296), (.0135, .300), (.0135, .321), (.011, .325), (0, .325)], steel, 72)
    roll = K.revolve('roll', [(.0069, .0125), (r-.002, .0125), (r, .0155),
                              *((r, z) for z in np.linspace(.04, height-.01, 8)), (r-.002, .0135+height),
                              (.0069, .0135+height)], paper, 72)
    return [K.join(foot, roll)]


@K.model
def steel_flask(r=.047, height=.262):
    """Dark steel drinking bottle with a black screw cap and a bail."""
    steel, black = K.material('flask_steel', (.155, .150, .145), .33, .8), K.material('flask_black', (.02, .02, .022), .45)
    body = K.revolve('flask', [(0, 0), (r-.003, 0), (r, .003), *((r, z) for z in np.linspace(.02, .175, 7)), (r-.004, .192),
                               (.030, .206), (.030, .2085), (.034, .209), (.034, .234), (.031, .2375), (.016, .238),
                               (.016, .259), (.013, height), (0, height)], steel, 56)
    return [K.paint(body, black, lambda c, n: c.z > .2083)]


@K.model
def white_basket(size=(.200, .135), height=.105, flare=.022, wall=.0032):
    """White plastic basket with rows of square holes, wider at its rim."""
    white = K.material('basket_white', (.90, .90, .88), .4)
    a, b = size[0]/2, size[1]/2

    def ring(g, z):
        return [(x, y, z) for x, y in K.rounded_rect((-a-g, -b-g), (a+g, b+g), .022, 5)]
    out = K.loft('basket', [ring(0, 0), ring(.4*flare, .4*height), ring(flare, height)], white)
    inn = K.loft('hollow', [ring(-wall, .003), ring(flare-wall, height), ring(flare-wall+.001, height+.005)], white)
    ob = K.cut(out, inn)
    ob = K.join(ob, K.cut(K.loft('rim', [ring(flare+.005, height-.004), ring(flare+.005, height)], white),
                          K.loft('rim_hole', [ring(flare-wall+.0005, height-.006), ring(flare-wall+.0005, height+.003)], white)))
    s = .0062
    for z in (.030, .046, .062, .078):
        for k in range(-4, 5):
            K.cut(ob, K.box('hole', (.0195*k-s, -.2, z-s), (.0195*k+s, .2, z+s), white))
        for k in range(-2, 3):
            K.cut(ob, K.box('hole', (-.2, .0195*k-s, z-s), (.2, .0195*k+s, z+s), white))
    ob.name = 'basket'
    return [ob]


def _chair(name, at, yaw, ground=GROUND, back=.09):
    """Black wooden chair with crossed bars in its back; at: middle of the back, which faces +y before turning."""
    black = K.material('chair_wood', (.022, .021, .022), .42)
    w, z = .225, back
    parts = [K.box(f'{name}_post_{i}', (s*w-.017, -.013, ground), (s*w+.017, .013, z), black, .003, 1) for i, s in enumerate((-1, 1))]
    parts += [K.box(f'{name}_rail', (-w+.0172, -.010, z-.065), (w-.0172, .010, z-.004), black, .003, 1),
              K.box(f'{name}_low', (-w+.0172, -.010, z-.350), (w-.0172, .010, z-.310), black, .003, 1),
              K.box(f'{name}_seat', (-w+.002, .0135, ground+.43), (w-.002, .42, ground+.47), black, .006, 2)]
    lo, hi, e = z-.3095, z-.0655, w-.020
    for i, (p, q) in enumerate(((-e, e), (e, -e))):
        y = -.0092+.0095*i
        parts.append(K.sweep(f'{name}_cross_{i}',
                             K.smooth([(p, y+.0045, lo+.01), (.35*p, y+.0045, lo+.09), (.35*q, y+.0045, hi-.09), (q, y+.0045, hi-.01)], 4),
                             [(-.0042, -.010), (.0042, -.010), (.0042, .010), (-.0042, .010)], black, (0, 1, 0)))
    parts += [K.box(f'{name}_leg_{i}', (s*(w-.02)-.016, .37, ground), (s*(w-.02)+.016, .40, ground+.4298), black, .002, 1) for i, s in enumerate((-1, 1))]
    return [K.move(p, (*at, 0), (0, 0, yaw)) for p in parts]


@K.model
def chairs(places=((.085, .775, 180), (1.02, .42, 118), (.86, -.63, 90))):
    """The table's black chairs: (x, y of the back, turned) each."""
    return [p for i, (x, y, a) in enumerate(places) for p in _chair(f'chair_{i}', (x, y), a)]


@K.model
def wide_room(day=0., light=8., bins=2):
    """Beige wall with a wide window and upright blinds, white kitchen counter with cupboards, dark plank floor, white doors, dark living room behind the arm. bins: 0 leaves out the two dustbins, which stand where the arm's cart stood in other recordings. day: how bright the window shines, 0 at night."""
    g, h = GROUND, 1.62
    beige, white = K.material('dining_wall', (.66, .62, .56), .85), K.material('dining_white', (.84, .84, .83), .45)
    dark = K.material('dining_dark', (.045, .042, .042), .6)
    glass = K.material('dining_day', (.93, .96, 1.), .3, emit=.5*day) if day else K.material('dining_night', (.055, .058, .070), .10)
    slat = K.material('dining_blind', (.80, .80, .79), .55, emit=.3*day)
    floor, carpet = K.material('dining_floor', rough=.45, image=_planks(K.TEX/'dining_floor.jpg')), K.material('dining_carpet', (.36, .26, .18), .95)
    stone, black = K.material('dining_counter', (.82, .81, .79), .3), K.material('dining_black', (.020, .020, .023), .25)
    steel = K.material('dining_steel', (.50, .50, .49), .3, .8)
    lamp, grey = K.material('dining_lamp', (1., .93, .82), .5, emit=light), K.material('dining_kitchen', (.44, .41, .37) if day else (.66, .54, .34), .8)
    brass = K.material('dining_brass', (.72, .58, .36), .3, .8)
    x0, x1, y0, y1 = -3.0, 3.6, -1.95, .93
    parts = [K.slab('floor', (-1.05, y0-.1, g-.05), (x1+.1, y1+.1, g), floor, 1.3, 0), K.box('carpet', (x0-.1, y0-.1, g-.05), (-1.0502, y1+2.1, g), carpet),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+2.1, h+.05), white)]
    # The window wall and what is in it.
    a, b, s, top = -.98, 1.02, .055, 1.42
    parts += [K.box('wall_low', (-1.13, y1, g), (x1, y1+.10, s-.03), beige),
              K.box('wall_left', (-1.13, y1, s-.0298), (a, y1+.10, h), beige),
              K.box('wall_right', (b, y1, s-.0298), (x1, y1+.10, h), beige),
              K.box('wall_over', (a+.0002, y1, top), (b-.0002, y1+.10, h), beige),
              K.box('sill', (a-.03, y1-.045, s-.0297), (b+.03, y1+.099, s), white, .004, 2),
              K.box('apron', (a-.02, y1-.018, s-.085), (b+.02, y1-.0002, s-.0300), white, .003, 1),
              K.box('skirting', (-1.13, y1-.014, g+.0002), (1.13, y1-.0002, g+.095), white, .003, 1),
              K.box('pane', (a+.0002, y1+.075, s+.0002), (b-.0002, y1+.085, top-.0002), glass)]
    parts += [K.box(f'mullion_{i}', (x-.022, y1+.055, s+.0002), (x+.022, y1+.0748, top-.0002), white) for i, x in enumerate((a+.024, (a+b)/2, b-.024))]
    n = 25
    for i in range(n):
        x = a+.045+(b-a-.09)*i/(n-1)
        parts.append(K.move(K.box(f'blind_{i}', (-.036, -.0009, s+.025), (.036, .0009, top-.05), slat), (x, y1+.024, 0), (0, 0, 62)))
    parts.append(K.box('blind_rail', (a+.0004, y1+.003, top-.045), (b-.0004, y1+.05, top-.0004), white))
    # Kitchen: a counter with cupboards over it, a dark fridge, a stove, a row of white doors.
    c = 1.17
    parts += [K.box('counter', (c, .06, .105), (x1-.01, .700, .140), stone, .004, 2), K.box('cabinet', (c+.02, .085, g+.10), (x1-.02, .699, .1048), white),
              K.box('plinth', (c+.06, .13, g+.0002), (x1-.03, .69, g+.0998), dark),
              K.box('counter_wall', (c+.02, .7002, g), (x1, y1-.0002, h), grey),
              K.box('splash', (c+.022, .690, .1402), (x1-.02, .7000, .235), stone),
              K.box('cupboards', (c+.04, .370, .62), (x1-.02, .7000, 1.40), white, .003, 1)]
    for i in range(4):
        x = c+.05+.56*i
        parts += [K.box(f'cupboard_door_{i}', (x, .352, .632), (x+.545, .3698, 1.388), white, .004, 2),
                  K.box(f'cabinet_door_{i}', (x, .067, g+.115), (x+.545, .0848, -.08), white, .004, 2),
                  K.box(f'drawer_{i}', (x, .067, -.070), (x+.545, .0848, .090), white, .004, 2)]
    parts += [K.box('end_drawer', (c+.002, .110, -.075), (c+.0198, .675, .085), white, .004, 2),
              K.box('end_door', (c+.002, .110, g+.115), (c+.0198, .675, -.085), white, .004, 2)]
    kettle = [(0, 0), (.075, 0), (.082, .02), (.074, .11), (.060, .165), (.050, .175), (0, .178)]
    parts += [K.move(K.revolve('kettle', kettle, black, 32), (c+.30, .46, .1402)), K.box('tray', (c+.06, .12, .1402), (c+.26, .36, .155), steel, .003, 1),
              K.box('dish_rack', (c+.55, .20, .1402), (c+.95, .52, .245), K.material('rack_grey', (.55, .56, .57), .4), .01, 1)]
    f = -1.72                                            # the fronts of the kitchen across the room: pantry doors, drawers, stove, drawers, fridge
    parts += [K.box('fridge', (3.02, f-.62, g+.0002), (3.80, f+.10, 1.02), black, .008, 2),
              K.box('fridge_door', (3.0, f-.60, g+.03), (3.0198, f+.10, 1.01), steel, .003, 1),
              K.box('stove', (1.86, f-.62, g+.0002), (2.50, f-.001, .15), black, .004, 1),
              K.box('stove_top', (1.87, f-.60, .1502), (2.49, f-.01, .160), black, .003, 1),
              K.box('stove_bar', (1.92, f+.018, .050), (2.44, f+.032, .066), steel, .003, 1),
              K.box('stove_back', (1.87, f-.62, .1604), (2.49, f-.5602, .30), black, .003, 1),
              K.box('microwave', (1.87, f-.62, .60), (2.49, f-.22, .98), steel, .004, 1),
              K.box('wall_kitchen', (x1+.35, f-.73, g), (x1+.45, y1+.1, h), grey),
              K.box('wall_doors', (-1.05, f-.10, g), (1.12, f, h), beige),
              K.box('wall_back', (1.1202, f-.73, g), (x1+.3498, f-.63, h), grey), K.box('floor_back', (x1+.1002, f-.63, g-.05), (x1+.35, y1+.1, g), floor)]
    for i, (p, q) in enumerate(((1.13, 1.85), (2.51, 2.98))):
        parts += [K.box(f'far_cabinet_{i}', (p, f-.62, g+.0002), (q, f, .1048), white),
                  K.box(f'far_top_{i}', (p-.005, f-.62, .105), (q+.005, f+.02, .140), stone, .003, 1),
                  K.box(f'far_cupboard_{i}', (p, f-.62, .62), (q, f-.28, 1.40), white, .003, 1)]
        for j, (z0, z1) in enumerate(((g+.10, -.40), (-.39, -.14), (-.13, .09))):
            parts += [K.box(f'far_drawer_{i}{j}', (p+.02, f+.0002, z0), (q-.02, f+.018, z1), white, .003, 1),
                      K.box(f'far_bar_{i}{j}', ((p+q)/2-.07, f+.0182, (z0+z1)/2-.006), ((p+q)/2+.07, f+.035, (z0+z1)/2+.006), brass, .002, 1)]
    for i, x in enumerate((-.42, .16)):
        parts.append(K.box(f'door_{i}', (x, f+.0002, g+.01), (x+.56, f+.036, 1.30), white, .003, 1))
        for j, (z0, z1) in enumerate(((g+.12, -.10), (0., 1.18))):
            for k in range(2):
                parts.append(K.box(f'door_panel_{i}{j}{k}', (x+.07+.225*k, f+.0362, z0), (x+.265+.225*k, f+.043, z1), white, .003, 1))
        parts.append(K.move(K.revolve(f'door_knob_{i}', [(0, 0), (.010, 0), (.010, .025), (.026, .035), (.026, .055), (0, .062)], steel, 20),
                            (x+(.505 if i == 0 else .055), f+.0362, -.02), (-90, 0, 0)))
    for i, x in enumerate((-.98, -.62)[:bins]):
        parts.append(K.box(f'bin_{i}', (x, f+.06, g+.0002), (x+.27, f+.40, -.14), black, .02, 3))
    # Behind the arm: a dark living room with a screen, and the black posts of the cameras.
    parts += [K.box('wall_far', (x0-.10, y0-.1, g), (x0, y1+2.1, h), beige),
              K.box('wall_side', (x0, y1+2.0, g), (-1.13, y1+2.1, h), beige),
              K.box('wall_corner', (-1.13, y1+.1002, g), (-1.03, y1+2.0, h), beige),
              K.box('sofa', (x0+.15, .3, g+.0002), (x0+1.0, 2.2, -.36), K.material('sofa_blue', (.16, .20, .34), .9), .04, 3),
              K.box('tv_stand', (-2.3, y1+1.55, g+.0002), (-1.35, y1+1.95, -.24), dark, .004, 1),
              K.box('tv', (-2.25, y1+1.75, -.2398), (-1.45, y1+1.79, .26), dark, .004, 1),
              K.box('tv_picture', (-2.22, y1+1.746, -.20), (-1.48, y1+1.7498, .23), K.material('tv_on', (.05, .32, .36), .4, emit=.7))]
    parts += [K.box(f'lamp_{i}', (x-.22, y-.22, h-.03), (x+.22, y+.22, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((0., -.9), (1.9, -.5)))]
    return parts


@K.model
def flat_cloth(size=(.655, .392), thick=.0030):
    """Light blue waffle towel spread out flat, long side along y, its woven bands at both ends, a white tag at the +y end."""
    blue, tag = K.material('towel_blue', rough=.95, image=_waffle(K.TEX/'towel_blue.jpg', [.35, .46, .59], [.50, .61, .74])), K.material('towel_tag', (.88, .88, .87), .7)
    b, a = size[0]/2, size[1]/2
    parts = [K.box_uv(K.extrude('towel', K.subdivide(K.rounded_rect((-a, -b), (a, b), .008, 4), .03), 0, thick, blue, .0012, 2), .30)]
    band = K.material('towel_band', (.40, .51, .64), .9)
    for i, s in enumerate((1, -1)):
        for j, d in enumerate((.035, .050, .065)):
            parts.append(K.box(f'band_{i}{j}', (-a+.004, s*(b-d)-.003, thick+.00005), (a-.004, s*(b-d)+.003, thick+.0005), band))
    return parts+[K.box('tag', (a-.075, b+.0004, .0004), (a-.045, b+.022, .0016), tag)]


@K.model
def copper_mug(r=.0402, belly=.0470, height=.098, lip=.0022):
    """Barrel-shaped mug, copper outside, brushed steel inside, with a brass handle towards +x."""
    copper, inside, brass = K.material('mug_copper', (.80, .47, .34), .20, .95), K.material('mug_steel', (.56, .54, .50), .30, .95), K.material('mug_brass', (.80, .62, .30), .2, .95)
    q = r-lip
    out = [(0, 0), (.026, 0), (.031, .0010)]+[tuple(p) for p in K.smooth([(.0345, .0045), (.0425, .0200), (belly, .0450), (belly-.0008, .0640), (.0433, .0850), (r+.0003, height-.0030)], 5)]+[(r, height-.0012), (r-.0008, height), (q+.0008, height), (q, height-.0012)]
    inn = [(q, z) for z in np.linspace(height-.008, .030, 9)]+[(q-.0010, .018), (q-.0060, .0080), (q-.0140, .0040), (0, .0036)]
    pts = [(p[0], p[1]) for p in out]+inn
    mug = K.revolve('mug', pts, copper, 96)
    K.paint(mug, inside, lambda c, n: (n.x*c.x+n.y*c.y < 0 or n.z > .9) and c.z > .003 and (c.x**2+c.y**2)**.5 < q+.0002)
    path = K.smooth([(belly-.0030, 0, .0675), (.0530, 0, .0680), (.0610, 0, .0708), (.0665, 0, .0685), (.0682, 0, .0570), (.0675, 0, .0455), (.0650, 0, .0325), (.0610, 0, .0195), (.0545, 0, .0125), (.0375, 0, .0135)], 6)
    mug = K.join(mug, K.sweep('handle', path, [(.0039*a, .0026*b) for a, b in K.circle(1., 16)], brass, up=(0, 1, 0)))
    mug.name = 'mug'
    return [mug]


@K.model
def wrapped_sweet(length=.022, width=.0155, height=.0125, tail=.0085):
    """Hard sweet in white and yellow paper, twisted at both ends; lies along x on z = 0."""
    white, yellow = K.material('sweet_white', (.90, .88, .80), .45), K.material('sweet_yellow', (.92, .73, .02), .45)
    a, z = length/2, height/2
    rows = [(-a-tail, .95, .22), (-a-tail*.55, .62, .34), (-a-.0014, .34, .34), (-a+.0006, .74, .74), (-a+.0030, 1., 1.),
            (-a*.35, 1., 1.), (a*.35, 1., 1.), (a-.0030, 1., 1.), (a-.0006, .74, .74), (a+.0014, .34, .34),
            (a+tail*.55, .62, .34), (a+tail, .95, .22)]
    ring = [((1 if cos(t) > 0 else -1)*abs(cos(t))**.55, (1 if sin(t) > 0 else -1)*abs(sin(t))**.55) for t in (2*pi*(k+.5)/20 for k in range(20))]
    ob = K.loft('sweet', [[(x, .5*width*w*u, z+z*h*v) for u, v in ring] for x, w, h in rows], white)
    K.paint(ob, yellow, lambda c, n: abs(c.x) > a-.0012 or abs(c.x) < a*.55 and abs(n.z) > .4)
    ob.name = 'sweet'
    return [ob]


@K.model
def cereal_bowl(r=.081, height=.077, foot=.043, wall=.0030):
    """Plain white bowl, 16 cm wide, steep side, round bottom."""
    white = K.material('bowl_white', (.86, .86, .85), .16)
    out = K.smooth([(foot, .0004), (foot+.006, .0050), (r*.79, .0230), (r*.915, .0470), (r-.0004, height-.0040)], 6)
    inn = K.smooth([(r-wall, height-.0035), (r*.915-wall, .0480), (r*.79-wall*.8, .0255), (foot+.002, .0088), (.020, .0058), (0, .0054)], 6)
    line = [(0, .0014), (foot-.006, .0014), (foot-.005, 0), (foot-.001, 0)]+[tuple(p) for p in out]+[(r, height-.0022),
            (r-.0008, height-.0004), (r-wall/2, height), (r-wall+.0006, height-.0006)]+[tuple(p) for p in inn]
    return [K.revolve('bowl', line, white, 96)]


@K.model
def food_box(clear=(.46, .50, .54), fine=False, see=0.):
    """Square plastic food box, 17 cm wide and 6 cm high, wider at the top, with round corners and a turned-down rim 5 mm thick. see: how clear a wall is (.8, a little cloudy); 0: drawn as pale, solid plastic.
    fine: points every 5 mm along the straight sides too, for jaws that close there (without them they sink 4 mm into the rim unnoticed)."""
    pale = K.material('food_box_clear', (.95, .96, .97), .25, clear=see) if see else K.material('food_box', clear, .22)
    h = .0605

    def ring(w, z, q):                                   # w: width, q: corner radius
        p = [(x, y, z) for x, y in K.rounded_rect((-w/2, -w/2), (w/2, w/2), q, 8)]
        if not fine:
            return p
        n = 12                                           # pieces of a straight side, 5 mm long at the rim
        out = []
        for a, b in zip(p, p[1:]+p[:1]):                 # a straight side is longer than any piece of a round corner
            k = n if (a[0]-b[0])**2+(a[1]-b[1])**2 > (.25*q)**2 else 1
            out += [tuple(u+(v-u)*i/k for u, v in zip(a, b)) for i in range(k)]
        return out
    rows = [ring(.100, .0010, .018), ring(.108, 0, .022), ring(.1125, .0014, .024), ring(.119, .009, .028),
            ring(.1365, .030, .036), ring(.1520, h-.0132, .046), ring(.1570, h-.0098, .050), ring(.1712, h-.0092, .057),
            ring(.1720, h-.0086, .0575), ring(.1717, h-.0012, .0573), ring(.1705, h, .0567), ring(.1634, h, .0531),
            ring(.1622, h-.0012, .0525), ring(.1620, h-.0084, .0524), ring(.1500, h-.0112, .045),
            ring(.1480, h-.0136, .044), ring(.1328, .030, .034), ring(.1140, .009, .0255), ring(.1060, .0040, .021), ring(.0980, .0026, .017)]
    return [K.loft('food_box', rows, pale)]


@K.model
def grey_cup(r=.0425, height=.094, wall=.0035, handle=True):
    """Dark grey matt mug with a handle towards +x."""
    grey = K.material('cup_grey', (.12, .125, .135), .5)
    ob = K.revolve('cup', [(0, .0010), (r-.012, .0010), (r-.010, 0), (r-.005, 0), (r-.001, .003), (r, .010), (r, .05),
                           (r, height-.0012), (r-.0012, height), (r-wall+.0012, height), (r-wall, height-.0012),
                           (r-wall, .05), (r-wall, .012), (r-wall-.005, .0065), (0, .006)], grey, 72)
    if handle:
        path = K.smooth([(r-.0016, 0, .0740), (r+.018, 0, .0750), (r+.031, 0, .0600), (r+.031, 0, .0400), (r+.018, 0, .0250), (r-.0016, 0, .0240)], 6)
        ob = K.join(ob, K.sweep('handle', path, [(.0060*a, .0038*b) for a, b in K.circle(1., 16)], grey, up=(0, 1, 0)))
    ob.name = 'cup'
    return [ob]
