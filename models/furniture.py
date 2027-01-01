"""Desks, dressing tables and what stands around them in a large hall. Floor at z = 0, -y points out of the furniture."""
from math import cos, degrees, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.room import ceiling, lamps


def laminate():
    return K.material('desk_white', (.885, .90, .895), .33)


def flared_knob(name, xyz, d=.0205, length=.0330):
    """Turned brass knob along -y, narrow at the wood and `d` wide at its far end."""
    r = d/2
    prof = [(0, -.004), (.61*r, -.004), (.61*r, .003), (.65*r, .011), (.77*r, .020), (r-.0002, length-.004),
            (r, length-.003), (r, length-.0008), (r-.0008, length), (0, length)]
    return K.move(K.revolve(name, prof, K.material('brass', (.83, .65, .33), .24, 1.), 48), xyz, (90, 0, 0))


def drawer_front(name, x0, x1, z0, z1, mat, side=.050, rim=.024, groove=.011, y=-.018, behind=None):
    """Board of 18 mm with a sunk field inside a groove. The field lies 3 mm below the frame."""
    ob = K.box(name, (x0, y, z0), (x1, 0, z1), mat)
    if behind:
        K.join(ob, behind)
    K.cut(ob, K.box('sunk', (x0+side, y-.02, z0+rim), (x1-side, y+.007, z1-rim), mat))
    a = side+groove, rim+groove
    K.join(ob, K.box('field', (x0+a[0], y+.003, z0+a[1]), (x1-a[0], y+.010, z1-a[1]), mat))
    return K.bevel(ob, .0022, 3)


def screw(xyz, turn):
    """Flat cross-head screw on a wall that faces +-x."""
    steel = K.material('screw_steel', (.42, .43, .44), .35, .9)
    s = K.revolve('screw', [(0, -.002), (.0044, -.002), (.0044, .0004), (.0038, .0010), (0, .0010)], steel, 20)
    for a, b in ((.0025, .0005), (.0005, .0025)):
        K.cut(s, K.box('slot', (-a, -b, .0002), (a, b, .01), K.material('screw_slot', (.05, .05, .05), .6)))
    return K.move(s, xyz, (0, turn, 0))


@K.model
def study_desk(knob=.0205, bay=.221, back=True):
    """White desk, 94 cm wide, with a hutch, three drawers on the left and a wide one over the knee space, which slides out.
    The origin is on the floor under the front edge of the top, in line with the wide drawer's knob, 653 mm up.
    The drawer's face stands 23 mm in front of the edge, the knob 24 mm in front of its field. bay: inner width of the left compartments;
    back=False: the hutch is open to the wall below its cupboards."""
    white, black = laminate(), K.material('slide_black', (.05, .05, .055), .4, .5)
    grain = K.material('desk_back', (.86, .87, .855), .45)
    L, R, D, TOP, PED, EDGE = -.650, .290, .575, .735, -.300, .005
    board = K.box('desk_top', (L, EDGE, TOP-.025), (R, D, TOP), white)
    K.cut(board, K.box('flap', (-.0810, .40, TOP-.004), (-.0795, .70, TOP+.01), white))
    parts = [K.bevel(board, .0016, 3),
             K.box('pedestal', (L+.007, .0005, .045), (PED, D-.02, TOP-.0252), white, .001, 2),
             K.box('plinth', (L+.015, .030, 0), (PED-.008, D-.03, .0448), white, .002, 2),
             K.box('side', (.265, .012, 0), (.283, D-.02, TOP-.0252), white, .001, 2),
             K.box('back', (PED+.0005, .500, .32), (.2645, .515, TOP-.0252), white, .001, 2)]
    for i in range(3):
        z0, z1 = .0480+.2197*i, .2655+.2197*i
        d = drawer_front(f'small_front_{i}', L+.013, PED-.002, z0, z1, white, .045, .040, .012)
        parts.append(K.join(d, flared_knob('small_knob', ((L+PED+.011)/2, -.0148, (z0+z1)/2), knob)))
    for i, (a, b) in enumerate(((PED+.0005, PED+.010), (.255, .2645))):
        parts.append(K.box(f'slide_{i}', (a, .020, .636), (b, .400, .674), black, .0015, 2))
    # Hutch: one carcass with compartments cut into it, a glazed door on the left.
    y0, z0, z1, m, t = .365, TOP+.0003, 1.830, 1.220, .016
    H = K.box('hutch', (L+.002, y0, z0), (R-.002, D, z1), white)
    x1, x4 = L+.002+t, R-.002-t
    x2, x3 = x1+bay, x1+bay+t
    for a, b, c, d in ((x1, x2, .70, .975), (x1, x2, .991, m-t/2), (x3, x4, .70, m-t/2), (x1, x2, m+t/2, z1-t),
                       (x3, -.0185, m+t/2, 1.517), (x3, -.0185, 1.533, z1-t),
                       (-.0005, x4, m+t/2, 1.517), (-.0005, x4, 1.533, z1-t)):
        K.cut(H, K.box('bay', (a, y0-.1, c), (b, D-.010 if back or d > m else D+.1, d), white))
    K.cut(H, K.box('seam', (-.0103, y0-.1, m-t/2-.001), (-.0087, y0+.012, z1+.1), black))
    parts += [K.bevel(H, .001, 2), K.box('brace', (x3+.0005, D-.028, .765), (x4-.0005, D-.0105, .825 if back else .800), grain, .002, 2)]
    dl, dr, dz, y = L+.003, x2+.007, m-.003, y0-.0185
    door = K.box('door', (dl, y, dz), (dr, y0-.0005, z1-.001), white)
    a, b, mid = dl+.038, dr-.038, 1.540
    n = 24
    wave = [(b+(a-b)*k/n, mid+.012+.010*cos(2*pi*3*k/n)) for k in range(n+1)]
    arch = [((a+b)/2+(b-a)/2*cos(pi*k/n), 1.715+(b-a)/2*.98*sin(pi*k/n)) for k in range(n+1)]
    for o in ([(a, dz+.045), (b, dz+.045), *[(x, z-.020) for x, z in wave]], [*[(x, z+.020) for x, z in wave[::-1]], *arch]):
        K.cut(door, K.extrude('pane', o, y-.05, y0+.05, white, axes='xzy'))
    K.cut(door, K.box('rebate', (a-.008, y0-.0085, dz+.037), (b+.008, y0+.01, z1-.030), white))
    parts.append(K.bevel(door, .0018, 2))
    n = 34                                               # reeded glass; it reads as a grey, glossy sheet
    reeds = []
    for k in range(n):
        reeds += [(a-.007+(b-a+.014)*(k+s)/n, y0-.0040-.0016*sin(pi*s)) for s in (0, .25, .5, .75)]
    parts.append(K.extrude('reeded_glass', reeds+[(b+.007, y0-.004), (b+.007, y0-.0012), (a-.007, y0-.0012)], dz+.038,
                           z1-.031, K.material('reeded_glass', (.60, .63, .63), .12)))
    parts.append(K.move(K.revolve('door_knob',
                                  [(0, -.0005), (.0045, -.0005), (.004, .008), (.008, .014), (.008, .017), (.006, .019), (0, .019)],
                                  K.material('brass', (.83, .65, .33), .24, 1.), 24), (dr-.017, y-.0006, 1.57), (90, 0, 0)))
    # The wide drawer, closed at y = 0.
    x0, x1, z0, z1 = -.278, .243, .606, .688
    tray = K.box('tray', (x0, -.004, z0), (x1, .385, z1), white)
    K.cut(tray, K.box('hollow', (x0+.012, 0, z0+.010), (x1-.012, .373, .9), white))
    for a, b in ((-.287, x0+.001), (x1-.001, .252)):
        K.join(tray, K.box('runner', (a, .020, .640), (b, .380, .670), black))
    d = drawer_front('drawer', -.296, .280, .595, .7075, white, .048, .024, .010, behind=tray)
    K.join(d, flared_knob('knob', (0, -.0148, .653), knob))
    for x, turn in ((x0+.012, 90), (x1-.012, -90)):
        for y, z in ((.022, .658), (.044, .658)):
            K.join(d, screw((x, y, z), turn))
    return parts+[d], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .30], q0=0.)}


@K.model
def dressing_table():
    """Cream dressing table on curved legs, with an oval mirror, a vase and a dark cloth; its middle drawer stands open.
    The origin is on the floor under the middle of its back."""
    cream = K.material('cream', (.93, .905, .835), .32)
    W, D, H = .350, .390, .750
    top = K.extrude('dresser_top', K.rounded_rect((-W, -D), (W, 0), .03, 6), H-.022, H, cream, .007, 3)
    parts = [top]
    n = 40

    def apron(name, a, b, at, along, depth):
        """A board whose lower edge is cut in waves."""
        edge = [(a+(b-a)*k/n, H-.150-.028*cos(2*pi*2*k/n)*sin(pi*k/n)-.018*sin(pi*k/n)**8) for k in range(n+1)]
        ob = K.extrude(name, edge+[(b, H-.0225), (a, H-.0225)], at, at+depth, cream, axes=along)
        return K.bevel(ob, .003, 2)
    parts += [apron('apron_side_0', -D+.052, -.052, -W+.032, 'yzx', .018), apron('apron_side_1', -D+.052, -.052, W-.050, 'yzx', .018),
              apron('apron_back', -W+.052, W-.052, -.045, 'xzy', .018)]
    front = apron('apron_front', -W+.052, W-.052, -D+.022, 'xzy', .018)
    K.cut(front, K.box('mouth', (-.105, -D-.05, H-.125), (.105, -D+.1, H-.035), cream))
    parts.append(front)
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        x, y = sx*(W-.040), -D/2+sy*(D/2-.040)-.006*(sy+1)       # the back legs swing out no further than the back
        out = .0, .030, .036, .018, -.004, -.006, .012, .030, .034          # how far the leg swings outwards
        z = H-.0225, .650, .560, .430, .280, .160, .070, .022, .0
        r = .030, .036, .034, .025, .0185, .0160, .0170, .0230, .0200
        s = K.smooth([(x+sx*.30*o, y+sy*.55*o, h) for o, h in zip(out, z)], 4)
        q = [p.x for p in K.smooth([(v, 0, 0) for v in r], 4)]
        parts.append(K.loft(f'leg_{i}', [[(p.x+a, p.y+b, max(p.z, 0)) for a, b in K.circle(w, 16)] for p, w in zip(s, q)], cream))
    # The open drawer and two small carved knobs.
    wood, dark = K.material('drawer_wood', (.74, .58, .42), .6), K.material('dark_metal', (.25, .24, .22), .35, .8)
    tray = K.box('dresser_drawer', (-.097, -D-.150, H-.118), (.097, -D+.11, H-.045), wood)
    K.cut(tray, K.box('hollow', (-.088, -D-.141, H-.110), (.088, -D+.10, H), wood))
    parts += [K.bevel(tray, .001, 2), K.box('dresser_drawer_front', (-.117, -D-.168, H-.133), (.117, -D-.1502, H-.030), cream, .005, 3)]
    for i, (x, y) in enumerate(((0, -D-.1685), (-.205, -D+.0215), (.205, -D+.0215))):
        parts.append(K.move(K.revolve(f'dresser_knob_{i}', [(0, 0), (.004, 0), (.004, .010), (.010, .015), (.009, .021), (0, .023)], dark, 20),
                            (x, y, H-.080), (90, 0, 0)))
    # Low drawers at the back, posts and the mirror between them.
    parts.append(K.box('tier', (-.255, -.150, H+.0003), (.255, -.004, H+.075), cream, .004, 3))
    parts.append(K.extrude('tier_top', K.rounded_rect((-.268, -.162), (.268, -.001), .015, 4), H+.0753, H+.090, cream, .005, 3))
    z = H+.0903
    post = [(0, 0), (.018, 0), (.018, .012), (.010, .020), (.012, .060), (.017, .100), (.010, .140), (.013, .150),
            (.009, .160), (.019, .180), (.019, .195), (.007, .212), (0, .214)]
    for s in (-1, 1):
        parts.append(K.move(K.revolve(f'post_{s}', [(q, h*1.9) for q, h in post], cream, 24), (s*.235, -.060, z)))
    tilt, c = (90-8, 0, 0), (0, -.060, z+.420)
    ring = K.revolve('mirror_frame', [(.158, -.008), (.196, -.010), (.205, -.002), (.200, .010), (.186, .016), (.172, .010), (.158, .008)], cream, 72)
    glass = K.revolve('mirror', [(0, -.006), (.1575, -.006), (.1575, .003), (0, .003)], K.material('mirror', (.86, .88, .88), .03, 1.), 72)
    for ob in (ring, glass):
        ob.data.transform(K.Matrix.Diagonal((1, 1.42, 1, 1)))
        parts.append(K.move(ob, c, tilt))
    crest = K.extrude('crest', [(-.075, 0), (.075, 0), (.050, .028), (.022, .034), (0, .056), (-.022, .034), (-.050, .028)],
                      -.010, .010, cream, .004, 2, 'xzy')
    parts += [K.move(crest, (0, -.020, z+.698)), K.box('stem', (-.045, -.030, z), (.045, -.012, z+.52), cream, .004, 2)]
    # Vase with a sprig, and a cloth thrown over the front.
    vase = [(0, 0), (.026, 0), (.034, .020), (.041, .060), (.036, .100), (.022, .135), (.025, .160), (.021, .160),
            (.018, .135), (.031, .100), (.036, .060), (.028, .012), (0, .010)]
    x, y = -W+.065, -.215
    parts.append(K.move(K.revolve('vase', vase, K.material('vase_white', (.94, .94, .93), .15), 40), (x, y, H+.0002)))
    for k in range(15):
        a, up = 2*pi*k*.382, .055+.055*((k*7) % 5)/4
        r = .055-.20*(up-.055)
        q = [(x+f*r*cos(a), y+f*r*sin(a), H+.118+g*up+.04) for f, g in ((0, -1.), (.25, .2), (.6, .75), (.85, .95), (1.15, .85))]
        w = (.0016, .0018, .0085, .0095, .0008)
        s = [[(p[0]-sin(a)*u*v, p[1]+cos(a)*u*v, p[2]+h*.0009) for u, h in ((-1, 0), (0, 1), (1, 0), (0, -1))] for p, v in zip(q, w)]
        parts.append(K.loft(f'leaf_{k}', s, K.material('leaf', [(.62, .66, .20), (.45, .55, .18)][k % 2], .6)))
    m = 48
    outline = [((.115+.022*sin(3*2*pi*k/m+.6)+.010*sin(7*2*pi*k/m))*cos(2*pi*k/m),
                (.095+.020*sin(4*2*pi*k/m)+.007*sin(9*2*pi*k/m))*sin(2*pi*k/m)) for k in range(m)]
    lift = (0, 1), (.004, 1.02), (.010, .97), (.016, .78), (.013, .52), (.021, .28), (.019, .10)
    parts.append(K.move(K.loft('cloth',
                               [[(u*s, v*s, h*(1+.35*sin(5*2*pi*k/m+9*s))) for k, (u, v) in enumerate(outline)] for h, s in lift],
                               K.material('black_cloth', (.035, .037, .035), .95)), (-.10, -.265, H+.0004)))
    return parts


@K.model
def delivery_robot():
    """Indoor delivery robot: white shell, black belt and base, dark hood, a grip in its front. Origin on the floor, front towards +x."""
    white, black = K.material('robot_white', (.90, .905, .91), .22), K.material('robot_black', (.035, .037, .042), .3)
    hood = K.material('robot_hood', (.13, .14, .15), .18)

    def shell(name, rings, mat):
        return K.loft(name, [[(x, y, z) for x, y in K.oval(c, 0, a, b, b, 5.5, 72)] for z, a, b, c in rings], mat)
    parts = [shell('base', [(.030, .27, .215, 0), (.036, .285, .23, 0), (.150, .290, .235, 0), (.1595, .285, .23, 0)], black),
             shell('lower', [(.160, .286, .231, 0), (.170, .296, .241, 0), (.40, .300, .245, 0), (.5195, .300, .245, 0)], white),
             shell('belt', [(.520, .298, .243, 0), (.5745, .296, .241, 0)], black),
             shell('upper', [(.575, .300, .245, 0), (.70, .296, .243, -.003), (.8295, .280, .236, -.012)], white),
             shell('hood',
                   [(.830, .281, .237, -.012), (.880, .272, .228, -.018), (.925, .245, .205, -.032), (.950, .205, .165, -.045), (.958, .13, .10, -.05)],
                   hood)]
    for i, (x, y) in enumerate(((-.17, -.16), (.17, -.16), (-.17, .16), (.17, .16))):
        parts.append(K.move(K.revolve(f'wheel_{i}', [(0, -.016), (.036, -.016), (.040, -.012), (.040, .012), (.036, .016), (0, .016)], black, 28),
                            (x, y, .040), (90, 0, 0)))
    grip = K.extrude('grip', K.rounded_rect((-.065, .690), (.065, .728), .010, 5), .286, .302, black, .003, 2, 'yzx')
    parts += [grip, K.move(K.revolve('eye', [(0, 0), (.019, 0), (.019, .009), (.016, .011), (0, .011)], black, 32), (.288, 0, .780), (0, 88, 0)),
              K.move(K.revolve('badge', [(0, 0), (.022, 0), (.022, .003), (.019, .004), (.010, .003), (0, .0035)],
                               K.material('badge', (.55, .57, .60), .2, .9), 32), (.195, 0, .9235), (0, 32, 0))]
    for ob in parts:
        ob.data.transform(K.Matrix.Diagonal((1, .94, 1.2, 1)))
    return parts


@K.model
def packed_carton(size=(.055, .44, .73)):
    """Flat carton of the kind furniture is delivered in, standing on its edge."""
    x, y, z = size
    side = K.material('packed_carton', rough=.85, image=T.carton(K.TEX/'packed_carton.jpg', 'STUDY DESK'))
    return [K.fit_uv(K.box('packed_carton', (-x/2, -y/2, 0), (x/2, y/2, z), side, .003, 2), (-y/2, 0), (y/2, z), (1, 2))]


@K.model
def hall(wall=.590, x0=-1.62, x1=1.95, height=2.75):
    """Large white hall with a dark green polished floor. A free-standing wall at y = `wall` from x0 to x1; behind it, on the left, a gallery on pillars."""
    paint = K.material('hall_white', (.90, .905, .90), .8)
    green = K.material('hall_floor', (.235, .290, .285), .22)
    brown = K.material('skirting', (.20, .10, .085), .4)
    X0, X1, Y0, Y1, H = -5.6, 4.6, -3.6, 5.2, 4.3
    parts = [K.box('floor', (X0-.2, Y0-.2, -.1), (X1+.2, Y1+.2, 0), green), K.box('stand_wall', (x0, wall, 0), (x1, wall+.18, height), paint, .004, 2),
             K.box('skirting', (x0+.002, wall-.012, 0), (x1-.002, wall-.0002, .075), brown, .003, 2),
             K.box('hall_back', (X0, Y1, 0), (X1, Y1+.2, H), paint), K.box('hall_front', (X0, Y0-.2, 0), (X1, Y0, H), paint),
             K.box('hall_left', (X0-.2, Y0, 0), (X0, Y1, H), paint),
             K.box('hall_right', (X1, Y0, 0), (X1+.2, Y1, H), K.material('hall_brick_red', (.50, .33, .29), .8)),
             K.box('gallery', (X0+.001, 1.9, 2.25), (-1.0, 4.6, 2.62), paint, .006, 2)]
    for i, x in enumerate((-4.4, -3.1, -1.95)):
        parts.append(K.box(f'pillar_{i}', (x-.10, 1.95, 0), (x+.10, 2.15, 2.2498), paint, .006, 2))
    return parts+[ceiling(X0, X1, Y0, Y1, H)]+lamps(((-3.6, -.9), (-1.2, -1.1), (1.1, -1.1), (3.2, -.9), (-.1, -2.6), (3.0, 2.4)), H)


def t_knob(z, length=.026, reach=.024, d=.0145):
    """Black T-shaped knob: a neck along -y and a crossbar of `length` along x whose middle lies `reach` off the face."""
    black = K.material('iron_black', (.045, .045, .05), .38)
    neck = K.move(K.revolve('neck', [(0, -.004), (.0075, -.004), (.0075, .0015), (.0052, .004), (.0050, reach), (0, reach)], black, 24),
                  (0, 0, z), (90, 0, 0))
    return K.join(neck, K.box('crossbar', (-length/2, -reach-d/2, z-d/2), (length/2, -reach+d/2, z+d/2), black, .0022, 3))


@K.model
def shaker_vanity(knob=.0240):
    """Washbasin cabinet, 85 cm wide, on post legs: two doors on the left, on the right a drawer that slides out and an open bay below it.
    The origin is on the floor under the middle of the drawer's closed face; its T-knob sits 590 mm up."""
    white, grey = K.material('vanity_white', (.93, .93, .91), .30), K.material('drawer_grey', (.70, .71, .71), .45)
    ceramic, chrome = K.material('basin_white', (.95, .955, .95), .08), K.material('chrome', (.80, .81, .82), .10, 1.)
    L, R, F, BACK, TOP = -.605, .175, .0185, .455, .7545
    body = K.box('carcass', (L, F, .185), (R, BACK, TOP), white)
    K.cut(body, K.box('bay', (-.115, -.1, .508), (.115, BACK-.012, .672), grey))
    K.cut(body, K.box('low_bay', (-.115, -.1, .225), (.115, BACK-.012, .492), grey))
    parts = [K.bevel(body, .0015, 2)]
    for i, (x, y) in enumerate(((L, F), (R-.052, F), (L, BACK-.052), (R-.052, BACK-.052))):
        parts.append(K.box(f'leg_{i}', (x+.0005, y+.0005, 0), (x+.0515, y+.0515, .1848), white, .002, 2))
    parts.append(K.box('low_tray', (-.095, F+.060, .2255), (.095, BACK-.03, .330), grey, .002, 2))
    for i, (x0, x1) in enumerate(((L+.012, -.367), (-.364, -.133))):
        parts.append(K.move(drawer_front(f'door_{i}', x0, x1, .196, .675, white, .034, .034, .010), (0, .0183, 0)))
        x = x1-.020 if i == 0 else x0+.020
        pull = K.smooth([(x, .005, .640), (x, -.016, .638), (x, -.026, .624), (x, -.027, .585), (x, -.026, .546), (x, -.016, .532), (x, .005, .530)], 4)
        parts.append(K.sweep(f'pull_{i}', pull, K.circle(.0050, 12), K.material('iron_black', (.045, .045, .05), .38)))
    X0, X1 = L-.030, R+.035
    top = K.box('basin', (X0, -.004, TOP+.0003), (X1, BACK+.008, .800), ceramic, .006, 4)
    xc = (X0+X1)/2
    bowl = K.box('bowl', (xc-.255, .070, .762), (xc+.255, .335, .85), ceramic, .030, 6)
    for v in bowl.data.vertices:                         # sloping sides
        v.co.x = xc+(v.co.x-xc)*(.90+.10*(v.co.z-.762)/.088)
    K.cut(top, bowl)
    parts += [top, K.move(K.revolve('drain', [(0, 0), (.021, 0), (.022, .0015), (.018, .003), (.006, .0022), (0, .0022)], chrome, 32), (xc, .20, .7621))]
    tap = [(xc, .392, .8003), (xc, .392, .885), (xc, .392, .960), (xc, .378, 1.002), (xc, .340, 1.018), (xc, .302, 1.006), (xc, .286, .970)]
    parts += [K.sweep('tap', K.smooth(tap, 6), K.circle(.0095, 16), chrome),
              K.move(K.revolve('tap_base', [(.0096, 0), (.022, 0), (.022, .060), (.019, .064), (.0096, .064)], chrome, 32), (xc, .392, .8001))]
    # The drawer, closed at y = 0.
    tray = K.box('tray', (-.106, .010, .520), (.106, .410, .640), grey)
    K.cut(tray, K.box('hollow', (-.095, .0185, .530), (.095, .399, .70), grey))
    d = K.move(drawer_front('drawer', -.127, .127, .505, .675, white, .030, .022, .009), (0, .018, 0))
    K.join(d, tray)
    K.join(d, t_knob(.590, knob))
    return parts+[d], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .30], q0=0.)}


@K.model
def drawer_organizer(shell=(.90, .90, .875), tray=(.43, .45, .50), knob=.0190):
    """Desk organizer of thin plastic, 246 x 150 x 74 mm: a drawer under a tray top with two cup rings. It slides out along -y.
    The origin is on the table under the middle of the drawer's closed face; the crystal knob is `knob` wide and sits 36 mm up."""
    white, grey = K.material('organizer_shell', shell, .38), K.material('organizer_tray', tray, .42)
    W, D, t = .123, .150, .0026
    body = K.box('organizer', (-W, .0002, 0), (W, D, .0650), white)
    K.cut(body, K.box('inside', (-W+t, -.01, .0030), (W-t, D-t, .0612), white))
    K.cut(body, K.box('front', (-W-.01, -.01, .0030), (W+.01, .0032, .0612), white))
    for s in (-1, 1):                                    # side walls that rise above the top, round at the front
        wall = [(.0032, .001), (D, .001), (D, .0742), (.014, .0742), (.0075, .0725), (.0040, .0690), (.0032, .0640)]
        K.join(body, K.extrude('wall', wall, s*W-t/2-s*t/2, s*W+t/2-s*t/2, white, axes='yzx'))
        K.cut(body, K.move(K.revolve('ring', [(.0350, -.0007), (.0362, -.0007), (.0362, .003), (.0350, .003)], white, 64), (s*.054, .078, .0650)))
    K.join(body, K.box('back_lip', (-W, D-t, .060), (W, D, .0742), white))
    d = K.box('drawer', (-W+.0002, 0, .0036), (W-.0002, .0029, .0606), grey, .0006, 2)
    box = K.box('tray', (-W+t+.0006, .0005, .0036), (W-t-.0006, D-.006, .0588), grey)
    K.cut(box, K.box('hollow', (-W+2*t+.0006, .0029, .0060), (W-2*t-.0006, D-.006-t, .1), grey))
    K.join(d, box)
    r = knob/2
    prof = [(0, -.0004), (.0070, -.0004), (.0070, .0018), (.0052, .0030), (.0048, .0062), (r*.80, .0086), (r, .0102),
            (r, .0172), (r*.80, .0202), (r*.42, .0214), (0, .0214)]
    glass = K.material('crystal', (.80, .84, .84), .04, .35)
    K.join(d, K.move(K.revolve('knob', prof, glass, 16), (0, 0, .036), (90, 0, 0)))
    return [body, d], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .128], q0=0.)}


def _staves(path):
    """Butcher block: short light staves glued side by side, grain along u."""
    import numpy as np
    n, rows = 2048, 14
    g = np.random.default_rng(5)
    y, x = np.mgrid[0:n, 0:n]/n
    row = (y*rows).astype(int)
    u = (x+g.random(rows)[row]) % 1*3
    tone = g.random((rows, 3))[row, u.astype(int)]
    fine, streak = T._noise(n, n, (260, 5), 3), T._noise(n, n, (60, 3), 4)
    rgb = T._mix([.80, .66, .50], [.66, .50, .36], np.clip(.75*tone+.5*(streak-.5)+.35*(fine-.5), 0, 1))
    joint = np.minimum(np.clip(np.minimum(y*rows % 1, 1-y*rows % 1)*60, 0, 1), np.clip(np.minimum(u % 1, 1-u % 1)*200, 0, 1))
    return T._save(path, rgb*(.86+.14*joint)[..., None])


@K.model
def block_table(height=.74):
    """Table with a butcher-block top, 1.18 x .66 m, wavy long edges and a slot to carry it in each. The origin is on the top."""
    wood, steel = K.material('staves', rough=.42, image=_staves(K.TEX/'staves.jpg')), K.material('table_leg_white', (.86, .87, .87), .4)
    w, d = .59, .33
    edge = [(-w+.05, -d-.010), (-w+.20, -d+.035), (-.02, -d+.005), (.12, -d+.030), (.30, -d+.045), (w-.06, -d+.010),
            (w-.012, -d+.035), (w+.004, -d+.09), (w-.02, .05),
            (w-.045, d-.07), (w-.09, d-.012), (w-.17, d), (.15, d-.020), (-.04, d+.004), (-.20, d-.030), (-.34, d-.075),
            (w*-1+.10, d-.085), (-w+.03, d-.11), (-w+.008, d-.16), (-w, 0), (-w-.006, -d+.06)]
    top = K.extrude('block_top', [(p.x, p.y) for p in K.smooth([(x, y, 0) for x, y in edge], 5, True)], -.025, 0, wood)
    for x, y in ((-.05, d-.045), (-.02, -d+.055)):
        K.cut(top, K.extrude('slot', K.rounded_rect((x-.055, y-.012), (x+.055, y+.012), .0115, 6), -.1, .1, wood))
    K.bevel(top, .003, 3)
    parts = [K.box_uv(top, 1.1)]
    for s in (-1, 1):
        parts += [K.box(f'foot_{s}', (s*.42-.03, -.28, -height), (s*.42+.03, .26, -height+.03), steel, .006, 3),
                  K.box(f'post_{s}', (s*.42-.025, -.045, -height+.0302), (s*.42+.025, .035, -.0252), steel, .006, 3)]
    return parts


@K.model
def screen_desk(height=.74):
    """Long white office desk, 2.4 x 1.1 m, with two grey felt screens clamped along its middle. The origin is on the top, .34 m in front of the screens."""
    white, felt = K.material('desk_white', (.90, .91, .92), .38), K.material('felt_grey', (.20, .22, .235), .9)
    cap, dark = K.material('clip_white', (.88, .89, .89), .35), K.material('grommet', (.24, .25, .26), .5)
    top = K.box('desk_top', (-1.15, -.36, -.025), (1.25, .80, 0), white, .003, 3)
    parts = [top]
    for i, (a, b) in enumerate(((-.95, -.17), (.13, .92))):
        parts.append(K.extrude(f'screen_{i}', K.rounded_rect((a, .030), (b, .330), .022, 6), .340, .362, felt, .006, 3, 'xzy'))
        for j, x in enumerate((a+.14, b-.14)):
            parts.append(K.box(f'clip_{i}_{j}', (x-.014, .3205, .0002), (x+.014, .3395, .060), cap, .005, 3))
            parts.append(K.box(f'shoe_{i}_{j}', (x-.012, .3400, .0002), (x+.012, .362, .0295), cap, .003, 2))
    parts.append(K.revolve('grommet', [(.022, .0003), (.030, .0003), (.030, .0022), (.028, .003), (.022, .003)], dark, 40))
    K.move(parts[-1], (-.02, .27, 0))
    for i, (x, y) in enumerate(((-1.05, -.30), (1.15, -.30), (-1.05, .74), (1.15, .74))):
        parts.append(K.box(f'desk_leg_{i}', (x-.025, y-.025, -height), (x+.025, y+.025, -.0252), white, .003, 2))
    parts.append(K.box('beam', (-1.02, .20, -.10), (1.12, .24, -.0252), white, .003, 2))
    return parts


def _petals(name, r, height, mat, n=6, twist=.5, depth=.10):
    """A rosebud along +z, `r` wide on either side in x and y, with folds that turn in towards the tip."""
    rings = [(0, .62, 0), (.18, .86, 0), (.40, 1., 0), (.62, 1., 0), (.78, .84, .35), (.88, .62, .7), (.90, .50, .9), (.80, .40, 1.), (.84, .22, 1.2)]
    m = 8*n
    return K.loft(name, [[(r*s*(1-depth*(1-cos(n*2*pi*k/m))/2)*cos(2*pi*k/m+twist*t),
                           r*s*(1-depth*(1-cos(n*2*pi*k/m))/2)*sin(2*pi*k/m+twist*t), height*h) for k in range(m)]
                         for h, s, t in rings], mat)


def _cabriole(name, x, y, sx, sy, top, mat, r=1.):
    """Curved furniture leg from the floor up to z = top; it swings outwards along sx, sy."""
    out = .0, .030, .036, .018, -.004, -.006, .012, .030, .034
    z = [top*f for f in (1, .894, .770, .592, .385, .220, .096, .030, 0)]
    w = [r*v for v in (.030, .036, .034, .025, .0185, .0160, .0170, .0230, .0200)]
    s = K.smooth([(x+sx*.55*o, y+sy*.75*o, h) for o, h in zip(out, z)], 4)
    q = [p.x for p in K.smooth([(v, 0, 0) for v in w], 4)]
    return K.loft(name, [[(p.x+a, p.y+b, max(p.z, 0)) for a, b in K.circle(v, 16)] for p, v in zip(s, q)], mat)


@K.model
def rococo_dresser(knob=.0235, filled=False, over=.020, spread=.186, half=.385, bay=.089, deep=.190, wave=.0375, oval=1.30):
    """Cream dresser on curved legs, 77 cm wide. On its top stands a tier with a small bow-fronted drawer at either end and a carved oval mirror.
    Both small drawers slide out. The origin is on the floor under the middle of the right small drawer's closed face; its rose knob sits 806 mm up.
    `spread` is from the middle to a small drawer's middle, `half` half the dresser's width, `bay` half a small drawer's, `deep` from its face to the back."""
    cream, gold = K.material('cream_lacquer', (.93, .92, .865), .30), K.material('rose_gold', (.80, .74, .60), .28, 1.)
    C, HALF, BACK, T, KZ = -spread, half, deep, .760, .806      # the dresser's middle, half its width, its back, table height, knob height
    k0, w0, b0, n = spread/.186, half/.385, bay/.089, 48
    side = [(C-HALF+.020, BACK), (C-HALF, BACK-.02)]
    front = [(C+HALF*u, -.262-.018*cos(2*pi*u)-(0 if abs(u) < .97 else -.012)) for u in (-1+2*k/n for k in range(n+1))]
    top = K.extrude('dresser_top', side+front+[(C+HALF, BACK-.02), (C+HALF-.020, BACK)], T-.024, T, cream, .008, 4)
    parts = [top, K.box('case', (C-.330*w0, -.215, .585), (C+.330*w0, BACK-.015, T-.0243), cream, .004, 2)]
    # Two wide drawers over a carved apron.
    split = C-.120*w0
    for i, (a, b) in enumerate(((C-.322*w0, split-.002), (split+.002, C+.322*w0))):
        m = 24
        low = [(a+(b-a)*k/m, .592-.030*sin(pi*(k/m if i else k/m*.8))*(.6+.4*i)) for k in range(m+1)]
        f = K.bevel(K.extrude(f'wide_front_{i}', low+[(b, T-.030), (a, T-.030)], -.232, -.2152, cream, axes='xzy'), .003, 2)
        c, w = (a+b)/2, (b-a)/2-.040
        frame = [(c+w*x, -.2322, .662+.040*z) for x, z in ((-.8, 1), (0, .86), (.8, 1), (1, .5), (.92, 0), (1, -.5),
                  (.8, -1), (0, -.86), (-.8, -1), (-1, -.5), (-.92, 0), (-1, .5), (-.8, 1))]
        parts += [f, K.sweep(f'moulding_{i}', K.smooth(frame, 5)[:-2], K.circle(.0032, 8), cream, (0, 1, 0)),
                  K.move(_petals(f'rose_{i}', .0125, .020, gold), (c, -.2322, .662), (90, 0, 0))]
    m = 60
    edge = [(C-.322*w0+.644*w0*k/m, .560-.030*sin(2*pi*1.5*k/m)**2-.055*max(0, 1-abs(2*k/m-1.05)/.22)) for k in range(m+1)]
    parts.append(K.bevel(K.extrude('apron', edge+[(C+.322*w0, .5845), (C-.322*w0, .5845)], -.222, -.200, cream, axes='xzy'), .003, 2))
    parts.append(K.sweep('apron_scroll', [(x, -.2225, z+.010+.003*sin(40*x)) for x, z in edge], K.circle(.0045, 8), cream, (0, 1, 0)))
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(_cabriole(f'leg_{i}', C+sx*.332*w0, -.012+sy*.170-.006*(sy+1)+(deep-.190)*(sy+1)/2, sx, sy, .5847, cream, 1.05))
    # The tier: sides, floors and back around two bays, and a wavy top which overhangs the drawers.
    z0, z1 = T+.0003, KZ+.043
    end = spread+bay+.015

    def lip(x):
        s = abs(x-C)
        return -over+(wave*(1+cos(pi*s/spread)) if s < spread else .016*((s-spread)/(bay+.015))**2)
    edge = [(x, lip(x)) for x in (C-end+2*end*k/80 for k in range(81))]
    parts += [K.extrude('tier_top', [(C-end, BACK), *edge, (C+end, BACK)], z1+.0003, z1+.0225, cream, .008, 4),
              K.box('tier_back', (C-end+.004, BACK-.016, z0), (C+end-.004, BACK-.002, z1), cream, .001, 2)]
    for i, c in enumerate((0, 2*C)):
        for j, s in enumerate((-1, 1)):
            parts.append(K.box(f'tier_side_{i}{j}', (min(c+s*(bay+.0015), c+s*(bay+.0105)), .0165, z0),
                               (max(c+s*(bay+.0015), c+s*(bay+.0105)), BACK-.0163, z1), cream, .001, 2))
        parts.append(K.box(f'tier_floor_{i}', (c-bay-.0013, .0165, z0), (c+bay+.0013, BACK-.0163, z0+.0060), cream, .001, 2))
    drawers = []
    for name, c in (('drawer', 0), ('left_drawer', 2*C)):
        bow = [(c+x, .012*(x/bay)**2) for x in (-bay+2*bay*k/24 for k in range(25))]
        d = K.extrude(name, bow+[(p, q+.0125) for p, q in bow[::-1]], KZ-.0375, KZ+.0385, cream, .0018, 2)
        tray = K.box('tray', (c-bay+.007, .0085, KZ-.0365), (c+bay-.007, BACK-.032, KZ+.026), cream)
        K.cut(tray, K.box('hollow', (c-bay+.014, .016, KZ-.0300), (c+bay-.014, BACK-.039, KZ+.1), cream))
        K.join(d, tray)
        for s in (-1, 1):
            arc = [(x, s*(.0230-.006*(abs(x)/(.056*b0))**2)) for x in (b0*(-.056+.112*k/16) for k in range(17))]
            K.join(d, K.sweep('moulding', [(c+x, .012*(x/bay)**2, KZ+z) for x, z in arc], K.circle(.0024, 8), cream, (0, 1, 0)))
            K.join(d, K.move(_petals('rosette', .0085, .0085, gold), (c+s*.0635*b0, .0050, KZ), (90, 0, 0)))
        if filled and not drawers:                       # a make-up sponge and a powder compact lie in it
            K.join(d, K.move(K.revolve('sponge',
                                       [(0, 0), (.012, 0), (.0195, .008), (.021, .019), (.017, .032), (.008, .041), (0, .043)],
                                       K.material('sponge', (.86, .68, .60), .9), 32), (c-.038, .062, KZ-.0305)))
            K.join(d, K.move(K.extrude('compact', K.rounded_rect((-.031, -.031), (.031, .031), .006, 5), 0, .018,
                                       K.material('compact', (.035, .035, .04), .15), .002, 2), (c+.032, .075,
                                       KZ-.0305), (0, 0, 12)))
        K.join(d, K.move(K.revolve('neck', [(0, -.004), (.0085, -.004), (.0085, .001), (.0050, .006), (.0060, .011), (0, .011)], gold, 24),
                         (c, 0, KZ), (90, 0, 0)))
        K.join(d, K.move(_petals('rose', knob/2, .0195, gold), (c, -.0080, KZ), (90, 0, 0)))
        drawers.append(d)
    # Carved back panel and mirror.
    Z = z1+.0228
    outline = [(.262, 0), (.262, .030), (.235, .048), (.232, .085), (.245, .130), (.236, .180), (.205, .200), (.212, .240),
               (.200, .290), (.168, .300), (.150, .260), (.150, .100)]
    for s in (-1, 1):
        wing = [(C+s*x*k0, Z+h) for x, h in outline]+[(C+s*.001, Z+.100), (C+s*.001, Z)]
        parts.append(K.bevel(K.extrude(f'wing_{s}', wing if s < 0 else wing[::-1], BACK-.024, BACK-.006, cream, axes='xzy'), .003, 2))
        for j, (cx, cz, r, turn) in enumerate(((.192, .125, .052, 1.4), (.190, .250, .030, 1.2))):
            spiral = [(C+s*(cx*k0+r*(1-.62*k/36)*cos(2*pi*turn*k/36-.6)), BACK-.0245, Z+cz+r*(1-.62*k/36)*sin(2*pi*turn*k/36-.6)) for k in range(37)]
            parts.append(K.sweep(f'scroll_{s}_{j}', spiral, [(p*.7, q) for p, q in K.circle(.0058, 8)], cream, (0, 1, 0)))
        parts.append(K.move(_petals(f'carved_rose_{s}', .023, .016, cream, 5), (C+s*.190*k0, BACK-.0245, Z+.122), (90, 0, 0)))
        for k, (x, h, a) in enumerate(((.150, .070, 30), (.128, .052, 60), (.165, .045, -10))):
            leaf = K.loft(f'leaf_{s}_{k}', [[(w*p, q*.6-.004, L) for p, q in K.circle(1, 10)] for L, w in ((-.022, .001),
                    (-.010, .008), (.004, .010), (.016, .006), (.024, .001))], cream)
            leaf.data.transform(K.Matrix.Diagonal((1, .006, 1, 1)))
            parts.append(K.move(leaf, (C+s*x*k0, BACK-.0245, Z+h), (0, s*a, 0)))
    c = (C, BACK-.030, Z+.315+.190*(oval-1.30))
    ring = K.revolve('mirror_frame', [(.157, -.004), (.186, -.006), (.190, .004), (.184, .016), (.172, .020), (.162, .013), (.157, .006)], cream, 80)
    glass = K.revolve('mirror', [(0, -.003), (.1565, -.003), (.1565, .004), (0, .004)], K.material('mirror', (.86, .88, .88), .03, 1.), 80)
    for ob in (ring, glass):
        ob.data.transform(K.Matrix.Diagonal((k0, oval, 1, 1)))
        parts.append(K.move(ob, c, (90, 0, 0)))
    for k in range(7):
        x = (k-3)*.026*k0
        parts.append(K.move(_petals(f'crest_{k}', .019-.0012*abs(k-3), .020, cream, 5),
                            (C+x, BACK-.034, Z+.315+.262+.380*(oval-1.30)-.0045*(k-3)**2+.006*(k % 2)), (90, 0, 0)))
    slide = dict(joint='slide', axis=[0., -1., 0.], limits=[0., .11], q0=0.)
    return parts+drawers, {'drawer': slide, 'left_drawer': slide}


@K.model
def old_book(size=(.155, .215, .034), cover=(.24, .12, .075)):
    """Hardback lying flat, its spine towards -x, gilt lines on the cover."""
    (w, d, h), t = size, .003
    hide, gilt = K.material(f'cover_{int(cover[0]*99)}', cover, .45), K.material('gilt', (.72, .56, .25), .35, .8)
    paper = K.material('book_paper', (.88, .86, .78), .8)
    shell = K.box('cover', (-w/2, -d/2, 0), (w/2, d/2, h), hide, .0015, 2)
    K.cut(shell, K.box('gap', (-w/2+.006, -d, t), (w, d, h-t), hide))
    parts = [shell, K.box('pages', (-w/2+.0065, -d/2+.004, t+.0003), (w/2-.004, d/2-.004, h-t-.0003), paper)]
    a, b, e = w/2-.012, d/2-.012, .0012
    for i, (lo, hi) in enumerate((((-a, -b), (a, -b+e)), ((-a, b-e), (a, b)), ((-a, -b+e+.0002), (-a+e, b-e-.0002)),
                                  ((a-e, -b+e+.0002), (a, b-e-.0002)), ((-.032, .03), (.032, .0345)),
                                  ((-.022, .018), (.022, .0225)))):
        parts.append(K.box(f'line_{i}', (*lo, h+.0001), (*hi, h+.0005), gilt))
    return parts


@K.model
def spectacles():
    """Folded-out glasses with a dark wire frame, lying on their rims and temple ends."""
    wire = K.material('spectacle_wire', (.10, .09, .085), .35, .6)
    parts = []
    for s in (-1, 1):
        ring = [(s*.034+.023*cos(2*pi*k/40), 0, .0202+.019*sin(2*pi*k/40)) for k in range(40)]
        parts.append(K.sweep(f'rim_{s}', ring, K.circle(.0011, 6), wire, (0, 1, 0)))
        parts.append(K.sweep(f'temple_{s}',
                             K.smooth([(s*.0595, .0012, .026), (s*.062, .012, .026), (s*.062, .090, .022), (s*.060, .125, .010), (s*.058, .138, .0012)], 5),
                             K.circle(.0011, 6), wire))
    parts.append(K.sweep('bridge', K.smooth([(-.0098, 0, .022), (0, -.002, .026), (.0098, 0, .022)], 5), K.circle(.0010, 6), wire))
    return parts


@K.model
def side_chair():
    """Brown wooden chair with a red-brown leather seat, facing +x; origin on the floor."""
    wood, hide = K.material('chair_beech', (.55, .36, .22), .4), K.material('chair_leather', (.23, .075, .055), .35)
    parts = [K.extrude('seat', K.rounded_rect((-.21, -.21), (.21, .21), .04, 6), .440, .485, hide, .012, 3),
             K.box('seat_frame', (-.20, -.20, .395), (.20, .20, .4397), wood, .004, 2)]
    for i, (x, y) in enumerate(((.18, -.18), (.18, .18))):
        parts.append(K.box(f'leg_{i}', (x-.016, y-.016, 0), (x+.016, y+.016, .3947), wood, .003, 2))
    for i, y in enumerate((-.18, .18)):
        parts.append(K.sweep(f'post_{i}',
                             K.smooth([(-.250, y, .0015), (-.222, y, .30), (-.2175, y, .46), (-.235, y, .70), (-.275, y, .90)], 5),
                             [(-.015, -.015), (.015, -.015), (.015, .015), (-.015, .015)], wood, (0, 1, 0)))
    for i, z in enumerate((.86, .74, .62)):
        x = -.265+(.86-z)*.14
        parts.append(K.box(f'rail_{i}', (x-.009, -.1645, z-.025), (x+.009, .1645, z+.025), wood, .003, 2))
    return parts


@K.model
def open_shelf(width=.62, depth=.32, height=1.95, rows=5, cols=2):
    """White open shelf against a wall at y = 0, its front towards -y."""
    white, t = laminate(), .018
    body = K.box('shelf', (-width/2, -depth, 0), (width/2, 0, height), white)
    w, h = (width-t)/cols, (height-t-.06)/rows
    for i in range(cols):
        for j in range(rows):
            x, z = -width/2+t+i*w, .06+t+j*h
            K.cut(body, K.box('bay', (x, -depth-.1, z), (x+w-t, -.012, z+h-t), white))
    return [K.bevel(body, .001, 2)]


def _ash(path):
    """Pale ash veneer with a calm straight grain along u."""
    import numpy as np
    n = 2048
    v = np.linspace(0, 1, n, endpoint=False)[:, None]+.02*T._noise(n, n, (5, 2), 4)
    t = .5*(.5+.5*np.sin(2*np.pi*17*v+6*T._noise(n, n, (6, 1), 3)))+.5*T._noise(n, n, (150, 4), 3)
    pores = np.clip((T._noise(n, n, (512, 14), 2)-.6)*5, 0, 1)
    return T._save(path, (T._mix([.80, .655, .475], [.70, .545, .37], np.clip(t, 0, 1))*(1-.12*pores)[..., None]))


@K.model
def oval_coffee_table():
    """Low ash table, 116 x 56 cm, with rounded ends on four splayed round legs. Two wide drawers without knobs fill its front; their front boards
    hang 13 mm below the boxes. The origin is on the floor under the middle of the right drawer's closed front, whose lower edge is 278 mm up."""
    ash, inner = K.material('ash', rough=.42, image=_ash(K.TEX/'ash.jpg')), K.material('ash_inside', (.62, .45, .28), .55)
    C, HALF, DEEP, Z0, Z1, TOP = -.260, .580, .560, .278, .396, .420      # middle of the table, half its length, depth; the front's edges, height
    r, m = .120, 10

    def outline(e):
        """The rim, `e` inside the table top, from the front left corner round to the back."""
        return [(x+C, y) for x, y in K.rounded_rect((-HALF+e, e), (HALF-e, DEEP-e), r-e, m)]
    top = K.box_uv(K.extrude('table_top', [(x, y-.006) for x, y in outline(0)], Z1+.0015, TOP, ash, .005, 3), .8)
    body = K.extrude('carcass', outline(.004), Z0+.006, Z1, ash)
    for s in (-1, 1):                                   # everything in front of the bays gives way to the drawers' front boards
        a = C+.012 if s > 0 else C-.470
        K.cut(body, K.box('bay', (a, -.1, Z0-.1), (a+.458, .470, Z1-.010), inner))
    K.cut(body, K.box('front_zone', (C-.508, -.1, 0), (C+.508, .0212, 1), ash))
    parts = [top, K.box_uv(body, .8)]
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        x, y = C+sx*.445, .280+sy*.195
        leg = [(x+sx*.045*f, y+sy*.028*f, Z0+.0055-(Z0+.0055)*f) for f in (0, .5, 1)]
        parts.append(K.loft(f'leg_{i}', [[(p[0]+a, p[1]+b, p[2]) for a, b in K.circle(w, 20)] for p, w in zip(leg, (.021, .018, .0135))], ash))
    drawers = []
    for name, s in (('drawer', 1), ('left_drawer', -1)):
        x0, x1 = sorted((C+s*.0015, C+s*.505))
        d = K.box(name, (x0, 0, Z0), (x1, .020, Z1-.0015), ash, .0015, 2)
        a, b = sorted((C+s*.022, C+s*.460))
        box = K.box('box', (a, .015, Z0+.013), (b, .440, Z1-.022), inner)
        K.cut(box, K.box('hollow', (a+.012, .020, Z0+.022), (b-.012, .428, Z1), inner))
        K.join(d, box)
        drawers.append(K.box_uv(d, .8))
    slide = dict(joint='slide', axis=[0., -1., 0.], limits=[0., .30], q0=0.)
    return parts+drawers, {'drawer': slide, 'left_drawer': slide}


@K.model
def hoop_chair(r=.303, tube=.0090, tilt=36., middle=.603):
    """Golden wire lounge chair: a tilted hoop, high at the back (-y), round a square seat of wire mesh; curved slats for a back; every foot hangs on one
    straight and one bowed rod. Origin on the floor under the middle of the hoop."""
    gold = K.material('hoop_gold', (.72, .56, .26), .30, .9)
    rod, wire, thin = K.circle(.0050, 12), K.circle(.0021, 8), K.circle(.0026, 8)
    s, c = sin(radians(tilt)), cos(radians(tilt))
    rim = K.move(K.revolve('rim', [(r+tube*cos(2*pi*k/20), tube*sin(2*pi*k/20)) for k in range(20)], gold, 120), (0, 0, middle), (-tilt, 0, 0))
    on_rim = lambda x: (x, -c*(r*r-x*x)**.5, middle+s*(r*r-x*x)**.5)
    parts, z, w, y0, y1 = [rim], .425, .175, -.125, .228

    def bar(name, pts, sec=rod, up=(0, 0, 1)):
        parts.append(K.sweep(name, pts, sec, gold, up))
    for k in range(9):                                   # mesh of the seat
        x, y = -w+2*w*k/8, y0+(y1-y0)*k/8
        bar(f'along_{k}', [(x, y0-.002, z), (x, y1+.002, z)], wire)
        bar(f'across_{k}', [(-w-.002, y, z+.0040), (w+.002, y, z+.0040)], wire)
    f, b0, b1 = .125, -.090, .185                         # frame under it
    for i in (-1, 1):
        bar(f'frame_{i}', [(i*f, b0-.005, z-.0072), (i*f, b1+.005, z-.0072)])
        bar(f'post_{i}', K.smooth([(i*f, b0, z-.0072), (i*.140, b0-.055, z+.035), (i*.160, -.178, .56), on_rim(i*.165)], 6), up=(1, 0, 0))
    for n, y in (('back', b0), ('front', b1)):
        bar(f'frame_{n}', [(-f-.005, y, z-.0072), (f+.005, y, z-.0072)])
    for k in range(8):                                   # slats
        u = (k+.6)/8.9
        zz, y, half = z+.012+u*(.745-z), y0-.020-.118*u**.85, .170+.045*u
        bar(f'slat_{k}', [(half*q/8, y+.075*(q/8)**2*(.35+.65*u), zz) for q in range(-8, 9)], thin)
    for i in (-1, 1):
        for n, y, foot in (('back', b0, -.215), ('front', b1, .225)):
            e = (i*.215, foot, .0062)
            bar(f'leg_{n}_{i}', [(i*f, y, z-.0072), e], up=(1, 0, 0))
            bar(f'bow_{n}_{i}', K.smooth([(i*f, y*.25+.03, z-.0072), (i*.205, y*.62, .33), (i*.246, foot*.88, .15), e], 7), up=(0, 1, 0))
            parts.append(K.move(K.revolve(f'foot_{n}_{i}', [(0, 0), (.0062, 0), (.0078, .0015), (.0078, .0100), (.0060, .0120), (0, .0120)], gold, 20),
                                (e[0], e[1], 0)))
    return parts


@K.model
def padded_chair(rgb=(.27, .275, .30)):
    """Upholstered dining chair with a back that wraps round the seat, on four black splayed legs; origin on the floor, facing -y."""
    felt, black = K.material('chair_felt', rgb, .85), K.material('leg_black', (.035, .045, .05), .4)
    parts = [K.extrude('seat', K.rounded_rect((-.215, -.235), (.215, .175), .06, 6), .400, .480, felt, .022, 4)]
    loops = []
    for z, w, y, lean in K.smooth([(.385, .205, .200, .0), (.395, .222, .212, .0), (.55, .250, .232, .0),
                                   (.72, .268, .262, .0), (.800, .270, .280, .0), (.812, .262, .283, 0)], 4):
        u = [-1+k/10 for k in range(21)]
        t = .016 if .39 < z < .806 else .010
        loops.append([(w*a, y-.105*abs(a)**2.6-t, z) for a in u]+[((w+t)*a, y-.105*abs(a)**2.6+t, z) for a in u[::-1]])
    parts.append(K.loft('back', loops, felt))
    for i in (-1, 1):
        for j, y in ((0, -.17), (1, .15)):
            parts.append(K.loft(f'leg_{i}_{j}', [[(i*.165+i*.050*(1-h/.3995)+q*cos(2*pi*k/16),
                    y+(.045 if j else -.035)*(1-h/.3995)+q*sin(2*pi*k/16), h) for k in range(16)] for h, q in ((0,
                    .0085), (.3995, .0150))], black))
    return parts


@K.model
def folded_cloth(size=(.20, .24), layers=3):
    """Checked blue-white dish cloth, folded flat."""
    from models.storage import _checks
    mat = K.material('dish_cloth', rough=.95, image=_checks(K.TEX/'dish_cloth.jpg', (.4, .4), .022, (.01, .01)))
    a, b = size
    ob = K.box('cloth', (-a/2, -b/2, 0), (a/2, b/2, .004*layers), mat, .0019, 3)
    return [K.box_uv(ob, .4)]


@K.model
def collar_driver(collar=.0077, rear=.100, front=.0195, tip=.068):
    """Screwdriver along y with a yellow handle towards +y, a black collar and a flat steel tip towards -y. The origin is on the axis, in the collar."""
    yellow, black, steel = K.material('driver_yellow', (.93, .68, .03), .4), K.material('driver_collar', (.05, .052, .058), .45), K.material('driver_steel', (.60, .61, .62), .3, .9)
    r = collar
    prof = [(0, -tip), (.0012, -tip), (.0016, -tip+.001), (.0029, -tip+.010), (.0029, -.0075), (r-.0012, -.0073), (r, -.0060), (r, .0140), (r-.0010, .0150), (r-.0010, front+.001), (0, front+.001)]
    shaft = K.revolve('shaft', prof, black, 48)
    K.paint(shaft, steel, lambda c, n: c.z < -.0074)
    n, loops = 96, []
    for z, q in [(front, .0100), (front+.0006, .0112), (front+.0040, .0112), (front+.0052, .0104)]+K.smooth([(front+.012, .0102), (front+.030, .0106), (rear-.030, .0103), (rear-.010, .0096), (rear-.004, .0083), (rear, .0050)], 4):
        flute = .0006 if front+.006 < z < rear-.008 else 0
        loops.append([((q-flute*(k % 12 in (0, 1, 11)))*cos(2*pi*k/n), (q-flute*(k % 12 in (0, 1, 11)))*sin(2*pi*k/n), z) for k in range(n)])
    ob = K.join(K.loft('handle', loops, yellow), shaft)
    return [K.move(ob, (0, 0, 0), (-90, 0, 0))]


def _art(path, kind):
    """Prints of the photo frames, upright: bare trees, 'LOVE OF NATURE' over a leaf, a dark flower, a sprig."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    w, h = 800, 1140
    im = Image.new('RGB', (w, h), (236, 238, 238))
    d, ink, rng = ImageDraw.Draw(im), (38, 40, 42), np.random.default_rng(4)

    def branch(p, a, l, t, n):
        for _ in range(5):                               # a bough in five bent pieces
            q = p[0]+l/5*cos(a), p[1]-l/5*sin(a)
            d.line([p, q], fill=ink, width=max(1, round(t)))
            d.ellipse([q[0]-t/2, q[1]-t/2, q[0]+t/2, q[1]+t/2], fill=ink)
            p, a, t = q, a+rng.normal(0, .10), t*.955
        if n:
            for s in (-1, 1):
                branch(p, a+s*rng.uniform(.25, .60), l*rng.uniform(.62, .85), t*rng.uniform(.45, .75), n-1)
    if kind == 'trees':
        for x, a, t, l in ((250, 1.70, 92, 430), (610, 1.45, 78, 400), (60, 1.35, 30, 380)):
            branch((x, h+20), a, l, t, 5)
    elif kind == 'nature':
        cx, cy, r = 400, 860, 165
        for k in range(-9, 10):                          # ribs of the leaf, inside its round outline
            y = k*r/9
            for s in (-1, 1):
                pts = [(cx+s*u, cy+y+.55*u-u*u/420) for u in np.linspace(3, 200, 40)]
                pts = [p for p in pts if ((p[0]-cx)/r)**2+((p[1]-cy)/r)**2 < 1]
                if len(pts) > 1:
                    d.line(pts, fill=(70, 73, 75), width=9)
        d.line([(cx, cy-r-15), (cx, cy+r+30)], fill=(236, 238, 238), width=7)
        font = lambda s, f='DejaVuSans.ttf': ImageFont.truetype(f, s)
        d.text((400, 610), 'NATURE', font=font(120), fill=(75, 78, 80), anchor='mm')
        d.text((400, 480), 'OF', font=font(72), fill=(75, 78, 80), anchor='mm')
        d.text((400, 350), 'LOVE', font=font(78), fill=(130, 133, 135), anchor='mm')
        for s in (-1, 1):
            d.line([(400+s*80, 480), (400+s*230, 480)], fill=(110, 112, 114), width=6)
    elif kind == 'flower':                               # out of focus petals round a dark heart
        y, x = np.mgrid[0:h, 0:w]
        x, y = (x-400)/420, (y-560)/420
        a, r = np.arctan2(y, x), np.hypot(x, y)
        v = np.clip(.90-.62*np.exp(-((r-.42)/.30)**2)*(.5+.5*np.cos(5*a+1.2+.8*r))**1.5-.55*np.exp(-(r/.16)**2), .08, .95)
        im = Image.fromarray(np.uint8(np.stack([v*238, v*240, v*242], -1)))
    else:
        for k in range(7):                               # a small sprig in the middle of white paper
            a = pi/2+(k-3)*.30
            tip = 400+260*cos(a), 760-330*sin(a)
            d.line([(400, 780), ((400+tip[0])/2+rng.normal(0, 12), (780+tip[1])/2), tip], fill=ink, width=7, joint='curve')
            for m in range(5):
                f = .45+.13*m
                x, y = 400+(tip[0]-400)*f, 780+(tip[1]-780)*f
                for s in (-1, 1):
                    q = x+46*cos(a+s*.7), y-46*sin(a+s*.7)
                    d.line([(x, y), q], fill=ink, width=5)
                    d.ellipse([q[0]-9, q[1]-9, q[0]+9, q[1]+9], fill=ink)
    im.save(path)
    return path



@K.model
def picture_frame(size=(.115, .153), depth=.0175, bar=.013, art='trees', lip=.0020, sheet=.0060, mat=0., strut=0., fine=0.):
    """Black picture frame on its back at z = 0, the upper end towards +y. In front the glass lies `lip` below the border; behind it the backing board
    lies in an open recess, `sheet` under the glass. mat: width of a white mount round the print. strut: degrees by which a leg at the back is swung out.
    fine: distance between extra mesh points along the sides, for a frame that is held or slides over an edge there."""
    black, kraft = K.material('frame_black', (.030, .030, .032), .32), K.material('frame_kraft', (.64, .50, .36), .8)
    x, y = size[0]/2, size[1]/2
    ob = K.box('picture_frame', (-x, -y, 0), (x, y, depth), black, .0012, 2)
    face, back = depth-lip, depth-lip-sheet
    K.cut(ob, K.box('front', (-x+bar, -y+bar, face), (x-bar, y-bar, .1), black))
    K.cut(ob, K.box('recess', (-x+bar*.8, -y+bar*.8, -.1), (x-bar*.8, y-bar*.8, back), black))
    if strut:
        leg = K.box('strut', (-.016, -size[1]*.60, -.0030), (.016, 0, 0), black, .0008, 2)
        K.join(ob, K.move(leg, (0, size[1]*.18, back+.0010), (strut, 0, 0)))
    K.paint(ob, kraft, lambda c, n: n.z < -.95 and abs(c.z-back) < 1e-4)
    K.paint(ob, K.material(f'art_{art}', rough=.10, image=_art(K.TEX/f'art_{art}.png', art)), lambda c, n: n.z > .95 and abs(c.z-face) < 1e-4)
    K.fit_uv(ob, (-x+bar+mat, -y+bar+mat), (x-bar-mat, y-bar-mat))
    if fine:
        K.bisect(ob, (-x, -y, 0), (x, y, depth), fine)
    return [ob]


@K.model
def rim_table(half=(.470, .247), power=3.4, height=.420):
    """The low ash table of oval_coffee_table with its true rim: 94 x 49 cm with very round corners, on splayed legs. Its drawers are shut and part of
    the body. The origin is the middle of the top."""
    ash, gap = K.material('ash', rough=.42, image=_ash(K.TEX/'ash.jpg')), K.material('ash_gap', (.16, .11, .07), .8)
    a, b = half
    line = lambda e: K.oval(0, 0, a-e, b-e, b-e, power, 128)
    top = K.box_uv(K.extrude('table_top', line(0), -.022, 0, ash, .004, 3), .8)
    body = K.extrude('carcass', line(.004), -.125, -.0225, ash)
    for i, x in enumerate((-.0015, -a*.86, a*.86)):      # joints between the drawer fronts
        K.cut(body, K.box('joint', (x, -b-.01, -.2), (x+.003, -b*.90, -.03), gap))
    parts = [top, K.box_uv(body, .8)]
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        x, y = sx*(a-.105), sy*(b-.130)
        leg = [(x+sx*.045*f, y+sy*.028*f, -.1255-(height-.1255)*f) for f in (0, .5, 1)]
        parts.append(K.loft(f'leg_{i}', [[(p[0]+u, p[1]+v, p[2]) for u, v in K.circle(w, 20)] for p, w in zip(leg, (.021, .018, .0135))][::-1], ash))
    return parts


@K.model
def tissue_drum(r=.098, height=.062):
    """Round cream tissue box with a lid that overhangs it and a crumpled tissue in its slot."""
    cream, paper = K.material('tissue_cream', (.80, .72, .53), .55), K.material('tissue_paper', (.93, .94, .94), .9)
    base = K.revolve('tissue_box', [(0, 0), (r-.007, 0), (r-.004, .003), (r-.004, height*.52), (0, height*.52)], cream, 72)
    lid = K.revolve('tissue_lid', [(0, height*.52+.0002), (r-.002, height*.52+.0002), (r, height*.52+.003),
                                   (r, height-.006), (r-.006, height), (.034, height), (.030, height-.004),
                                   (0, height-.004)], cream, 72)
    loops = []
    for k, (s, z) in enumerate(((.024, 0), (.020, .010), (.027, .022), (.021, .034), (.010, .043))):
        loops.append([(s*(1+.28*sin(5*t+k)+.16*sin(3*t+2.1*k))*cos(t)+.004*k, s*(1+.28*sin(5*t+k))*sin(t),
                       height-.0038+z+.004*sin(4*t+k)*(k > 0)) for t in [2*pi*i/40 for i in range(40)]])
    return [base, lid, K.loft('tissue', loops, paper)]


@K.model
def blind_room(x0=-2.6, x1=1.35, y0=-2.6, y1=1.0, h=2.45, window=(-2.0, .30), sill=.33):
    """White room with grey marble floor (at z = 0), a wide window with a pale roller blind let down almost to its sill, a black skirting and a ceiling of profiled steel."""
    paint, trim = K.material('loft_paint', (.87, .885, .89), .85), K.material('loft_trim', (.90, .91, .91), .45)
    dark = K.material('blind_frame', (.05, .055, .06), .4)
    floor = K.box_uv(K.box('floor', (x0-.2, y0-.2, -.1), (x1+.2, y1+.3, 0),
                           K.material('loft_marble', (.38, .47, .45), .2, image=T.marble(K.TEX/'marble.jpg'))), 2.4)
    a, b, top = *window, 2.0
    back = K.box('wall_back', (x0-.15, y1, 0), (x1+.15, y1+.25, h+.06), paint)
    K.cut(back, K.box('hole', (a, y1-.1, sill), (b, y1+.18, top), paint))
    parts = [floor, back, K.box('wall_left', (x0-.15, y0, 0), (x0, y1-.0002, h+.06), paint),
             K.box('wall_right', (x1, y0, 0), (x1+.15, y1-.0002, h+.06), paint),
             K.box('wall_front', (x0-.15, y0-.15, 0), (x1+.15, y0-.0002, h+.06), paint)]
    frame = K.box('window_frame', (a+.0003, y1+.12, sill+.0003), (b-.0003, y1+.16, top-.0003), dark, .002, 2)
    K.cut(frame, K.box('light', (a+.05, y1, sill+.05), (b-.05, y1+.3, top-.05), dark))
    day = K.box('window_day', (a+.0003, y1+.1605, sill+.0003), (b-.0003, y1+.1795, top-.0003), K.material('loft_day', (.86, .93, .92), .3, emit=1.5))
    blind = K.box('blind', (a+.02, y1+.100, sill+.12), (b-.02, y1+.103, top-.0600), K.material('blind_cloth', (.66, .75, .71), .8))
    case = K.box('blind_case', (a+.01, y1+.055, top-.0598), (b-.01, y1+.115, top-.0004), trim, .006, 3)
    board = K.box('window_board', (a-.05, y1-.035, sill-.030), (b+.05, y1-.0003, sill-.0003), trim, .004, 2)
    skirt = [K.box('skirting_back', (x0+.02, y1-.012, .0002), (x1-.02, y1-.0003, .075), dark, .002, 2),
             K.box('skirting_right', (x1-.012, y0+.02, .0002), (x1-.0003, y1-.02, .075), dark, .002, 2)]
    cx, cy = (x0+x1)/2, (y0+y1)/2
    return parts+[frame, day, blind, case, board]+skirt+[ceiling(x0, x1, y0, y1, h)]+lamps(((cx-1.0, cy-.2), (cx+.6, cy-.3), (cx-.2, cy-1.4)), h)


@K.model
def corner_cushion():
    """A big grey floor cushion leaning back and a small orange one standing at its left; their lower edges on z = 0, the back towards +y."""
    from models.doors import _cushion
    grey, cloth = K.material('cushion_grey', (.60, .63, .64), .9), K.material('sofa_cloth', (.83, .50, .17), .8)
    return [_cushion('grey_cushion', (.66, .66, .18), grey, (0, 0, .342), (80, 0, 0)),
            _cushion('orange_cushion', (.22, .44, .09), cloth, (-.46, .03, .225), (80, 0, 0))]


@K.model
def wicker_chair(r=.27):
    """Brown wicker tub chair on black tube legs, an orange cushion standing in it. Origin on the floor, open towards -y."""
    from models.doors import _cushion
    cane, black = K.material('wicker', (.33, .27, .22), .75), K.material('chair_tube', (.05, .05, .055), .4)
    cloth = K.material('sofa_cloth', (.83, .50, .17), .8)
    parts = [K.revolve('wicker_seat', [(0, .345), (r-.02, .345), (r, .365), (r, .395), (r-.02, .410), (0, .410)], cane, 64)]
    for k in range(9):                                   # the woven back: rings one over the other, higher behind
        z, q = .425+.034*k, r+.004+.004*k
        half = 1.95-.13*k
        parts.append(K.sweep(f'wicker_ring_{k}', [(q*sin(t), q*cos(t), z) for t in [half*(-1+2*i/28) for i in range(29)]],
                             K.circle(.0162, 10), cane, up=(0, 0, 1)))
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.sweep(f'chair_leg_{i}', [(sx*.17, sy*.17, .3445), (sx*.20, sy*.20, .18), (sx*.235, sy*.235, .0035)],
                             K.circle(.011, 12), black, up=(1, 0, 0)))
    parts.append(_cushion('chair_cushion', (.44, .44, .13), cloth, (0, .075, .615), (72, 0, 0)))
    return parts


@K.model
def slat_bench(length=.62, depth=.40, height=.40):
    """Low wooden shelf bench: a slatted seat on two side frames, a board below; a pair of white slippers on top."""
    wood, white = K.material('bench_wood', rough=.5, image=_ash(K.TEX/'ash.jpg')), K.material('slipper', (.93, .93, .92), .8)
    inner = K.material('bench_dark', (.42, .25, .16), .6)
    a, b = length/2, depth/2
    parts = []
    for s in (-1, 1):
        x = s*(a-.02)
        for i, y in enumerate((-b+.02, b-.02)):
            parts.append(K.box(f'post_{s}{i}', (x-.018, y-.018, 0), (x+.018, y+.018, height-.0302), inner, .004, 2))
        parts.append(K.box(f'rail_{s}', (x-.014, -b+.0385, .10), (x+.014, b-.0385, .13), inner, .003, 2))
    for i in range(6):
        y = -b+.035+(depth-.07)*i/5
        parts.append(K.box_uv(K.box(f'slat_{i}', (-a, y-.030, height-.030), (a, y+.030, height), wood, .004, 2), .8))
    parts.append(K.box_uv(K.box('low_board', (-a+.045, -b+.03, .1302), (a-.045, b-.03, .148), wood, .003, 2), .8))
    for i, x in enumerate((-.05, .06)):
        parts.append(K.move(K.extrude(f'slipper_{i}', K.oval(0, 0, .047, .135, .125, 2.3, 40), 0, .034, white, .012, 3), (x, 0, height+.0003), (0, 0, 4)))
    return parts


def _grey_oak(path):
    """Greyed oak laminate with long wavy grain along u."""
    import numpy as np
    n = 2048
    v = np.linspace(0, 1, n, endpoint=False)[:, None]+.035*T._noise(n, n, (4, 2), 4)
    t = .55*(.5+.5*np.sin(2*np.pi*26*v+7*T._noise(n, n, (7, 2), 3)))+.45*T._noise(n, n, (190, 5), 3)
    return T._save(path, T._mix([.60, .585, .56], [.41, .395, .375], np.clip(t, 0, 1)))


@K.model
def ledge_hutch(depth=.135, widths=(.330, .300, .300), ledge=.042, tall=.480, shelves=(-.240, -.240, -.240), lined=False):
    """Grey oak computer desk with a low open hutch. On the hutch's top a ledge runs along the back, with a rounded cheek at either end; its shelves are red.
    The origin is on that top, in line with the right face of the partition left of the middle bay, at the hutch's front; y = `depth` is the wall.
    `lined`: every shelf and the roof of the bays carry a red sheet."""
    oak, red = K.material('grey_oak', rough=.5, image=_grey_oak(K.TEX/'grey_oak.jpg')), K.material('shelf_red', (.46, .10, .055), .55)
    hole = K.material('cable_hole', (.88, .88, .86), .5)
    t = .016
    a, b, c = widths
    x = [-t-a-t, -t, b, b+t+c]                           # left faces of the four uprights
    parts = [K.box('hutch_top', (x[0], 0, -t), (x[3]+t, depth-.0005, 0), oak, .0008, 2)]
    parts.append(K.box('ledge', (x[0]+t+.0002, depth-t, .0002), (x[3]-.0002, depth-.0005, ledge), oak, .0010, 2))
    for i, u in enumerate((x[0], x[3])):
        cheek = [(.004, .0002), (depth-.0005, .0002),
                 (depth-.0005, ledge+.010)]+[(.030-.026*sin(q), ledge+.010-.026*(1-cos(q))) for q in [pi/2*k/8 for k in range(9)]]
        parts.append(K.extrude(f'cheek_{i}', cheek, u, u+t, oak, .0010, 2, axes='yzx'))
    for i, u in enumerate(x):
        parts.append(K.box(f'upright_{i}', (u, .001, -tall), (u+t, depth-.0005, -t-.0002), oak, .0008, 2))
    for i in range(3):
        u, v = x[i]+t+.0002, x[i+1]-.0002
        z = shelves[i]
        if lined:
            parts.append(K.box(f'shelf_{i}', (u, .004, z-.015), (v, depth-.0105, z-.0012), oak, .0008, 2))
            parts.append(K.box(f'sheet_{i}', (u+.0005, .0052, z-.0010), (v-.0005, depth-.0110, z), red))
            parts.append(K.box(f'roof_{i}', (u+.0005, .0052, -t-.0014), (v-.0005, depth-.0110, -t-.0002), red))
        else:
            parts.append(K.box(f'shelf_{i}', (u, .004, z-.015), (v, depth-.0105, z), oak if i == 1 else red, .0008, 2))
        parts.append(K.box(f'hutch_back_{i}', (u, depth-.0100, -tall+.0002), (v, depth-.0006, -t-.0002), oak))
    parts.append(K.move(K.revolve('grommet', [(0, 0), (.026, 0), (.024, .004), (0, .004)], hole, 32), (b*.45, depth-.0102, -.36*tall/.48), (90, 0, 0)))
    z = -tall-.0002
    parts.append(K.box('desk_top', (x[0]-.02, depth-.52, z-.022), (x[3]+t+.02, depth-.0005, z), oak, .0010, 2))
    for i, u in enumerate((x[0], x[3]-.02)):
        parts.append(K.box(f'desk_side_{i}', (u, depth-.49, z-.72), (u+.018, depth-.01, z-.0222), oak, .0010, 2))
    parts.append(K.box('desk_back', (x[0]+.0182, depth-.06, z-.40), (x[3]-.0202, depth-.044, z-.0222), oak, .0010, 2))
    for p in parts:
        if p.name.startswith(('upright', 'cheek', 'desk_side')):
            K.move(K.box_uv(K.move(p, rot=(0, 90, 0)), .7), rot=(0, -90, 0))      # the grain runs upwards
        elif not p.name.startswith('grommet'):
            K.box_uv(p, .7)
    return parts


@K.model
def tea_mug(r=.045, height=.105, wall=.0035):
    """White straight mug with a round handle towards +x."""
    white = K.material('mug_white', (.88, .88, .87), .25)
    mug = K.revolve('tea_mug', [(0, 0), (r-.004, 0), (r, .004), (r, height-.001), (r-.001, height), (r-wall+.001, height),
                                (r-wall, height-.001), (r-wall, .008), (r-wall-.004, .005), (0, .005)], white, 64)
    grip = K.sweep('grip',
                   [(r-.0015, 0, .026), (r+.016, 0, .024), (r+.029, 0, .038), (r+.032, 0, .055), (r+.027, 0, .072), (r+.014, 0, .083), (r-.0015, 0, .082)],
                   K.circle(.0058, 14), white, up=(0, 1, 0))
    return [K.join(mug, grip)]


@K.model
def swan_lamp():
    """Brass table lamp: a mirror-bright disc, a tube that rises from the disc's rear edge in a wide C to the right and a patterned glass globe that hangs
    from the C's end. Its cord is wound around the foot. The origin is on the desk under the middle of the disc; the C lies in the plane y = .045."""
    brass, glass, line = K.material('swan_brass', (.86, .70, .42), .12, 1.), K.material('swan_glass', (.90, .92, .92), .22), K.material('swan_line', (.05, .06, .07), .5)
    cord = K.material('cord', (.03, .03, .032), .5)
    foot = K.revolve('foot', [(0, 0), (.068, 0), (.070, .002), (.070, .010), (.068, .012), (.064, .0115), (0, .0105)], brass, 96)
    C = [(-.012, .006), (0, .0225), (.0400, .0480), (.0700, .0874), (.0837, .1357), (.0767, .1876), (.0442, .2320), (-.0002, .2640), (-.0500, .2763), (-.0980, .2770)]
    neck = K.sweep('neck', [tuple(p) for p in K.smooth([(x, .045, z) for x, z in C], 8)], K.circle(.0040, 18), brass, (0, 1, 0))
    x, y, z, r, t = -.0840, .045, .1430, .0740, .0022
    a = np.linspace(.42, pi, 44)                         # a real shell, open at the top under the cap
    ball = K.revolve('globe', [(r*sin(b), r*cos(b)) for b in a[:-1]]+[(0, -r), (0, -r+t)]+[((r-t)*sin(b), (r-t)*cos(b)) for b in a[-2::-1]], glass, 72)
    rng, done = np.random.default_rng(4), []
    for k in range(400):                                 # loops drawn on the glass
        n, g, e = rng.normal(size=3), rng.uniform(.20, .46), rng.uniform(.6, 1.)
        n /= np.linalg.norm(n)
        if n[2] > .70 or n[2] < -.93 or any(np.arccos(np.clip(n @ m, -1, 1)) < g+h+.06 for m, h in done):
            continue
        done.append((n, g))
        u = np.cross(n, (0, 0, 1)); u /= np.linalg.norm(u); v = np.cross(n, u)
        q = [n*cos(g)+(u*cos(s)*e+v*sin(s))*sin(g) for s in np.linspace(0, 2*pi*.97, 28)]
        K.join(ball, K.sweep('loop', [tuple(p/np.linalg.norm(p)*(r-.0002)) for p in q], K.circle(.0007, 6), line, tuple(n)))
    cap = K.revolve('cap', [(0, .2100), (.034, .2100), (.0375, .2110), (.0370, .2140), (.0240, .2220), (.0150, .2360), (.0095, .2540), (.0085, .2560), (.0085, .2720), (.0070, .2738), (0, .2738)], brass, 56)
    parts = [foot, neck, K.move(ball, (x, y, z)), K.move(cap, (x, y, 0))]
    turns = [((.078+.0025*q/2/pi)*cos(q)-.004*q/2/pi, .074*sin(q), .0030+.0052*q/2/pi) for q in np.linspace(.3, 6*pi+2.6, 130)]        # the cord, loose turns round the foot
    parts.append(K.sweep('cord', turns, K.circle(.0023, 10), cord, (0, 0, 1)))
    return parts


@K.model
def white_caddy(size=(.150, .085, .085)):
    """Rounded white box with four deep slots for pens."""
    w, d, h = size
    white = K.material('caddy_white', (.90, .90, .89), .35)
    box = K.extrude('caddy', K.rounded_rect((-w/2, -d/2), (w/2, d/2), .022, 10), 0, h, white, .003, 3)
    p = (w-.012)/4
    for i in range(4):
        K.cut(box, K.extrude('slot', K.rounded_rect((-w/2+.006+i*p+.0015, -d/2+.007), (-w/2+.006+(i+1)*p-.0015, d/2-.007), .010, 6), .006, h+.02, white))
    return [box]


@K.model
def visor_lamp(lean=.008):
    """Black desk lamp: a flat drop-shaped foot with a round hole, a slim stem and a long tubular head that widens to a cone and looks down to +x. Its cord hangs
    in tied loops on the stem. The origin is on the desk under the foot of the stem, which reaches `lean` to the front at its top, .27 m up."""
    black, inner = K.material('visor_black', (.030, .032, .035), .42), K.material('visor_white', (.86, .86, .84), .5)
    cord = K.material('cord', (.03, .03, .032), .5)
    r, cx, tip = .048, .089, -.020
    q = np.arccos(r/(cx-tip-.012))                       # a circle at the front, a small round tip behind the stem
    drop = [(cx+r*cos(a), r*sin(a)) for a in np.linspace(-(pi-q), pi-q, 60)]+[(tip+.012+.012*cos(a), .012*sin(a)) for a in np.linspace(pi-q, pi+q, 14)]
    foot = K.extrude('foot', drop, 0, .012, black, .002, 3)
    K.cut(foot, K.move(K.revolve('hole', [(0, -.01), (.039, -.01), (.039, .03), (0, .03)], black, 64), (cx+.001, 0, 0)))
    stem = K.sweep('stem', [(0, 0, .008), (lean*.5, 0, .135), (lean, 0, .262)], K.circle(.00525, 24), black, (0, 1, 0))
    t = .0015                                            # the head, along +z: closed behind, a shell in front
    head = K.revolve('head', [(0, 0), (.0225, 0), (.0240, .0015), (.0240, .1260), (.0232, .1266), (.0232, .1282),
                              (.0240, .1288), (.0300, .150), (.0550, .252), (.0550-t, .252), (.0300-t, .1505),
                              (.0225, .131), (.0225, .010), (0, .010)], black, 72)
    bulb = K.revolve('bulb', [(0, .0102), (.013, .0102), (.013, .060), (.020, .085), (.0215, .105), (.018, .125), (.009, .136), (0, .138)], inner, 32)
    parts = [foot, stem]
    for b in (head, bulb):
        parts.append(K.move(K.move(b, rot=(0, 132, 0)), (-.022, 0, .327)))
    collar = K.revolve('collar', [(0, .246), (.0085, .246), (.0090, .2465), (.0090, .272), (0, .272)], black, 28)
    parts.append(K.move(collar, (lean, 0, 0)))
    turns = []                                           # the cord: long loops beside the stem, tied at the top
    for k, s in enumerate(np.linspace(0, 6*pi, 150)):
        w = .5-.5*cos(s)
        turns.append((.0040*cos(s*.5)+.0075*sin(s)*w, .0100+.0014*s/pi+.018*w, .130-.095*w-.004*s/pi))
    parts.append(K.sweep('cord', turns, K.circle(.0024, 8), cord, (0, 1, 0)))
    for k, z in enumerate((.112, .121)):
        parts.append(K.sweep(f'tie_{k}',
                             [(.0095*cos(a), .0045+.0140*sin(a), z+.0012*a) for a in np.linspace(0, 1.9*pi, 30)],
                             K.circle(.0021, 8), cord, (0, 0, 1)))
    return parts


@K.model
def folded_umbrella(length=.264, waist=.0262, belly=.036, knob=.0195, grip=.114):
    """Compact black umbrella, folded and strapped, as one stiff body along +x: its round handle starts at the origin, then come the bulging folds, the strap and the
    cloth wrapped around the shaft, and the tip of its shaft. waist: radius of the wrapped cloth beside the strap, at x = grip."""
    cloth, shiny = K.material('umbrella_cloth', (.022, .024, .027), .42), K.material('umbrella_strap', (.035, .037, .040), .55)
    dark = K.material('umbrella_plastic', (.018, .018, .019), .35)
    g, L, n = grip, length, 96
    shape = [(.034, .011, .0), (.036, .017, .0), (.042, .026, .06), (.052, .032, .10), (g-.050, belly, .11),
             (g-.038, belly*.98, .10), (g-.030, belly*.90, .07), (g-.025, waist+.0010, .02), (g-.024, waist, 0),
             (g-.006, waist, 0), (g-.004, waist, .012), (g+.020, waist, .012), (g+.040, waist*.98, .02),
             (g+.070, waist*.90, .035), (L-.070, waist*.72, .05), (L-.056, waist*.52, .05), (L-.047, waist*.36, .03),
             (L-.045, .0055, 0)]
    t = np.arange(n)*2*pi/n
    loops = []
    for (a, r, p), (b, s, q) in zip(shape, shape[1:]):
        for k in range(4 if b-a > .008 else 1):
            f = k/(4 if b-a > .008 else 1)
            x, R, P = a+(b-a)*f, r+(s-r)*f, p+(q-p)*f
            w = R*(1-P+P*np.cos(8*t+38*x)+.35*P*np.cos(3*t+1))
            m = .22*min(1, max(0, (g-.026-x)/.012, (x-g-.020)/.030))        # flat on both sides of the strapped part, so it does not roll
            loops.append([(x, w[i]*cos(t[i])*(1+m), w[i]*sin(t[i])*(1-m)) for i in range(n)])
    x, R, _ = shape[-1]
    loops.append([(x, R*cos(a), R*sin(a)) for a in t])
    parts = [K.loft('folds', loops, cloth)]
    strap = K.revolve('strap', [(waist-.001, g-.0235), (waist+.0011, g-.0235), (waist+.0011, g-.0070), (waist-.001, g-.0070)], shiny, 72)
    handle = K.revolve('handle',
                       [(0, 0), (knob*.55, .0005), (knob*.85, .004), (knob, .012), (knob, .022), (knob*.86, .030), (.0125, .0355), (0, .0355)],
                       dark, 56)
    tip = K.revolve('tip', [(0, L-.049), (.0065, L-.049), (.0065, L-.0015), (.0050, L), (0, L)], dark, 24)
    loop = K.sweep('loop', [(.002-.013*sin(a), .0050*cos(a), .010*sin(a)*.6) for a in np.linspace(0, pi, 20)], K.circle(.0011, 8), dark, (0, 0, 1))
    return parts+[K.move(o, rot=(0, 90, 0)) for o in (strap, handle, tip)]+[loop]


@K.model
def open_drawer_desk(width=.405, side=-.215, floor=-.304, back=.42, top=.133, lip=.012, pale=True):
    """White desk with a rounded top at z = 0 and, below a closed drawer on its left, a deep one standing open: white front with a bow handle, red-brown sides, pale floor (or a white one).
    The origin is the left upper corner of the open drawer's face, `-z`: .169 below the top. top: how far the desk's front edge stands behind that face; lip: how far
    the edge reaches over the closed drawer."""
    white, red = laminate(), K.material('drawer_mahogany', (.27, .070, .030), .45)
    base = K.material('drawer_floor', (.80, .69, .47), .55) if pale else K.material('drawer_white', (.84, .84, .83), .45)
    black, steel = K.material('bow_black', (.03, .03, .032), .4), K.material('plate_steel', (.62, .61, .58), .3, .9)
    wall = K.material('desk_inside', (.62, .62, .60), .6)
    F, G, W = -.169, -.735, width
    a, b, c, r = -.037, 1.13, top+.62, .035
    parts = [K.bevel(K.extrude('desk_top', K.rounded_rect((a, top), (b, c), r, 12), -.030, 0, white), .008, 4)]
    y = top+lip
    parts += [K.box('left_panel', (-.022, y, G), (-.004, c-.01, -.0303), white, .001, 2),
              K.box('right_panel', (W+.004, y, G), (W+.022, c-.01, -.0303), white, .001, 2),
              K.box('far_panel', (b-.05, y, G), (b-.032, c-.01, -.0303), white, .001, 2),
              K.box('rear_panel', (W+.0223, c-.05, G+.25), (b-.0503, c-.032, -.0303), white, .001, 2),
              K.box('pedestal_back', (-.0037, c-.028, G), (W+.0037, c-.012, -.0303), wall),
              K.box('upper_front', (0, y, F+.004), (W, y+.018, -.034), white, .002, 3),
              K.box('lower_front', (0, y, G+.05), (W, y+.018, floor-.030), white, .002, 3)]
    front = K.bevel(K.box('drawer_front', (0, 0, floor-.026), (W, .018, F), white), .0018, 3)
    parts.append(front)
    t, d = .013, .0183
    parts += [K.box('side_left', (.010, d, floor-.012), (.010+t, back, side), red, .001, 2),
              K.box('side_right', (W-.010-t, d, floor-.012), (W-.010, back, side), red, .001, 2),
              K.box('drawer_back', (.0103+t, back-t, floor-.012), (W-.0103-t, back-.0002, side), red, .001, 2),
              K.box('drawer_floor', (.0103+t, d, floor-.008), (W-.0103-t, back-t-.0003, floor), base)]
    m = .060
    plate = K.bevel(K.box('plate', (m-.018, .0178, -.226), (m+.018, .0205, -.186), steel), .001, 2)
    parts.append(plate)
    for z in (F-.045, -.034-.055):
        x0, x1, yy = W/2-.055, W/2+.055, 0 if z < F else y
        parts.append(K.sweep('bow', K.smooth([(x0, yy+.001, z), (x0, yy-.014, z), (x0+.014, yy-.026, z), (W/2, yy-.030, z),
                (x1-.014, yy-.026, z), (x1, yy-.014, z), (x1, yy+.001, z)], 5), K.circle(.0048, 12), black, (0, 0, 1)))
    return parts


def _faces(path):
    """Cover of a small notebook: three pale faces scattered on black."""
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (400, 600), (26, 27, 29))
    d = ImageDraw.Draw(im)
    for x, y, rgb in ((130, 330, (222, 176, 178)), (290, 380, (222, 176, 178)), (215, 150, (212, 212, 208))):
        d.ellipse([x-44, y-52, x+44, y+52], fill=rgb)
        d.polygon([(x-40, y-30), (x-34, y-88), (x-8, y-46)], fill=rgb)
        d.polygon([(x+40, y-30), (x+34, y-88), (x+8, y-46)], fill=rgb)
    for k in range(3):
        d.arc([180, 230+42*k, 230, 268+42*k], 20, 300, fill=(212, 212, 208), width=7)
    d.text((170, 520), 'memo', fill=(170, 170, 168))
    im.save(path)
    return path


@K.model
def ring_pad(size=(.082, .122), thick=.012):
    """Small black notebook with a wire binding along its left side, lying on its back; origin under its middle."""
    w, h = size[0]/2, size[1]/2
    black, paper = K.material('pad_cover', rough=.45, image=_faces(K.TEX/'pad_faces.png')), K.material('pad_paper', (.90, .89, .85), .8)
    card, wire = K.material('pad_card', (.05, .05, .055), .6), K.material('pad_wire', (.80, .80, .80), .3, .9)
    cover = K.extrude('cover', K.rounded_rect((-w, -h), (w, h), .004, 5), thick-.0011, thick, card)
    K.paint(cover, black, lambda c, n: n.z > .9)
    K.fit_uv(cover, (-w, -h), (w, h))
    parts = [cover, K.extrude('pages', K.rounded_rect((-w+.001, -h+.001), (w-.001, h-.001), .003, 4), .0013, thick-.0012, paper), K.extrude('back', K.rounded_rect((-w, -h), (w, h), .004, 5), 0, .0012, card)]
    for k in range(13):
        y = -h+.010+(2*h-.020)*k/12
        ring = [(-w-.0048+.0068*cos(a), y, thick/2+.0008+.0068*sin(a)) for a in np.linspace(radians(62), radians(298), 15)]
        parts.append(K.sweep(f'wire_{k}', ring, K.circle(.0007, 6), wire, (0, 1, 0)))
    return parts


def _heart(a, n=48):
    """Outline of a heart, 2a wide, its tip towards -y."""
    pts = []
    for k in range(n):
        t = 2*pi*k/n
        pts.append((a*sin(t)**3*.995+a*.10*sin(t), a*(.85*cos(t)-.33*cos(2*t)-.13*cos(3*t)-.03*cos(4*t))+.06*a))
    return pts[::-1]


@K.model
def heart_compact(width=.054, height=.0195):
    """Round-cornered compact with a pink heart of blusher under its lid. The clear rim of the real one is a pale solid here."""
    r = width/2
    rim, pink = K.material('compact_rim', (.86, .80, .82), .12), K.material('blusher', (.80, .42, .44), .22)
    foil = K.material('compact_foil', (.93, .90, .92), .15, .4)
    outline = [(r*sin(t)*(1-.05*cos(t)), r*.97*(cos(t)-(.10*max(0, 1-abs(sin(t))/.45)**2 if cos(t) > 0 else 0))) for t in (-2*pi*k/64 for k in range(64))]
    parts = [K.extrude('case', outline, 0, height, rim, .004, 4), K.extrude('heart', _heart(r*.80), height+.0002, height+.0010, pink, .0003, 2)]
    for i, (x, y, a, turn) in enumerate(((-.011, .0085, .0042, 10), (-.0035, .0105, .0052, -8), (.0085, -.0065, .0052, 12))):
        parts.append(K.move(K.extrude(f'foil_{i}', _heart(a, 24), height+.0012, height+.0016, foil), (0, 0, 0)))
        parts[-1].data.transform(K.Matrix.Translation((x, y, 0)) @ K.Matrix.Rotation(radians(turn), 4, 'Z'))
    return parts


@K.model
def velvet_puff(r=.034, thick=.010):
    """Dark green powder puff, a soft drop-shaped pad with a ribbon across it."""
    green, band = K.material('velvet_green', (.035, .13, .10), .85), K.material('puff_ribbon', (.05, .17, .13), .5)
    ring = lambda s, z: [(s*r*cos(t)*(1+.22*max(0, cos(t))**3), s*r*sin(t)*.92, z) for t in (2*pi*k/48 for k in range(48))]
    pad = K.loft('pad', [ring(.75, 0), ring(.93, .0012), ring(1, thick*.45), ring(.95, thick*.80), ring(.72, thick*.98), ring(.3, thick)], green)
    return [pad, K.sweep('ribbon', K.smooth([(-.012, -.036, .0025), (-.011, -.030, thick*1.02), (-.008, 0, thick+.0024),
            (-.011, .030, thick*1.02), (-.012, .036, .0025)], 5), [(-.0085, -.0009), (.0085, -.0009), (.0085,
            .0009), (-.0085, .0009)], band, (1, 0, 0))]


@K.model
def beauty_egg(r=.020, height=.045, rgb=(.90, .70, .62)):
    """Make-up sponge, an egg standing on its blunt end."""
    return [K.revolve('egg',
                      [(0, 0), (r*.55, 0), (r*.88, height*.12), (r, height*.32), (r*.92, height*.55), (r*.66, height*.78), (r*.36, height*.94), (0, height)],
                      K.material('egg_sponge', rgb, .9), 40)]


@K.model
def flower_column(height=.80, r=.105, blooms=44, spread=.145):
    """Fluted white column on the floor, slimmer at the waist, with a large bunch of small white flowers and long leaves on top."""
    g = np.random.default_rng(4)
    white = K.material('column_white', (.88, .88, .87), .4)
    petal, eye = K.material('white_petal', (.93, .94, .92), .6), K.material('petal_heart', (.80, .84, .62), .7)
    green = [K.material(f'column_leaf_{i}', c, .55) for i, c in enumerate(((.24, .42, .17), (.36, .55, .25), (.16, .33, .13)))]
    rows = ((1.12, 0), (1.12, .02), (1.0, .035), (.86, height*.5), (1.0, height-.03), (1.10, height-.015), (1.10, height),
            (.80, height), (.78, height-.04), (.1, height-.045))
    ring = lambda s, z, f: [(r*s*(1-f*.07*(1+cos(20*t))/2)*cos(t), r*s*(1-f*.07*(1+cos(20*t))/2)*sin(t), z) for t in (2*pi*k/160 for k in range(160))]
    parts = [K.loft('column', [ring(s, z, 1 if .03 < z < height-.02 and s > .8 else 0) for s, z in rows], white)]
    for k in range(blooms):
        up, a = 1-1.15*(k+.5)/blooms, 2.4*k
        q = spread*(1-up*up)**.5*(.9+.15*g.random())
        c = (q*cos(a), q*sin(a), height+.11+.14*up)
        tip = _petals(f'bloom_{k}', .019+.006*g.random(), .016, petal, 5, .2, .55)
        parts.append(K.move(tip, c, (0, degrees(np.arccos(np.clip(up, -1, 1))), degrees(a))))
        parts.append(K.sweep(f'stem_{k}', K.smooth([(.25*r*cos(a), .25*r*sin(a), height-.044),
                (.5*c[0], .5*c[1], height+.5*(c[2]-height)),
                (c[0]*.99, c[1]*.99, c[2]-.001)], 3), K.circle(.0016, 5), green[k % 3]))
    for k in range(26):
        a, out, up = 2.4*k+.7, spread*(.45+.45*g.random()), .04+.10*g.random()
        l = [(out*t, height-.03+up*(1.7*t-.7*t*t)) for t in (.12, .4, .65, .85, 1.)]
        parts.append(K.loft(f'leaf_{k}', [[(p*cos(a)-sin(a)*u*v, p*sin(a)+cos(a)*u*v, z+q*.001) for u, q in ((-1, 0),
                (0, 1), (1, 0), (0, -1))] for (p, z), v in zip(l, (.003, .013, .019, .013, .002))], green[k % 3]))
    return parts


@K.model
def white_leg_table(width=.70, depth=1.40, height=.74):
    """Work table with a pale oak top and white steel legs. Its top is at z = 0; the origin is on the middle of the near edge, the table reaches towards +y."""
    top, edge = K.material('oak', rough=.42, image=_oak_boards()), K.material('oak_edge', (.70, .50, .31), .5)
    white = K.material('table_steel_white', (.88, .88, .87), .4)
    w = width/2
    slab = K.extrude('table_top', K.subdivide(K.rounded_rect((-w, 0), (w, depth), .006, 3), .03), -.025, 0, edge, .0012, 2)
    K.paint(slab, top, lambda c, n: n.z > .9)
    parts = [K.box_uv(slab, .9)]
    for i, (x, y) in enumerate(((-w+.050, .050), (w-.050, .050), (-w+.050, depth-.050), (w-.050, depth-.050))):
        parts.append(K.box(f'leg_{i}', (x-.025, y-.025, -height), (x+.025, y+.025, -.0253), white, .004, 2))
    for i, y in enumerate((.050, depth-.050)):
        parts.append(K.box(f'rail_{i}', (-w+.0755, y-.012, -.075), (w-.0755, y+.012, -.0253), white, .002, 2))
    for i, x in enumerate((-w+.050, w-.050)):
        parts.append(K.box(f'side_{i}', (x-.012, .0755, -.075), (x+.012, depth-.0755, -.0253), white, .002, 2))
    return parts


def _oak_boards():
    from models.office import _oak
    return _oak(K.TEX/'oak.jpg')


def _smoked_oak(path):
    """Brown wood with a fine lengthwise grain."""
    n = 1024
    t = .55*T._noise(n, n, (70, 3), 4)+.45*T._noise(n, n, (14, 2), 3)
    return T._save(path, T._mix([.21, .15, .105], [.40, .30, .215], t))


@K.model
def hung_vanity(door=.345, tall=.375, top=.720, counter=.795, ends=(-.390, .412), depth=.46):
    """Washbasin cabinet that hangs on the wall: a dark grey counter with a sunk white bowl, a wooden front with two plain doors without handles.
    The right door turns about its right end. The origin is on the floor under the gap between the doors, y = 0 is the face of the closed doors, whose
    upper edge is at z = `top`."""
    wood = K.material('smoked_oak', rough=.42, image=_smoked_oak(K.TEX/'smoked_oak.jpg'))
    stone, white, black = K.material('counter_grey', (.085, .095, .10), .38), K.material('hung_white', (.80, .82, .83), .45), K.material('channel_black', (.03, .03, .034), .35)
    glaze, tap = K.material('basin_white', (.95, .955, .95), .08), K.material('tap_black', (.028, .03, .033), .28)
    t, low, W = .018, top-tall, door+.0045
    side, z0, z1 = W+.0125, low-.040, counter-.0202
    sink = lambda d, z: [(x+.01, y, z) for x, y in K.rounded_rect((-.250+d, .105+d), (.250-d, .385-d), .080, 9)]
    slab = K.box('counter', (ends[0], .008, counter-.020), (ends[1], depth, counter), stone, .002, 2)
    K.cut(slab, K.loft('hole', [sink(-.0004, counter-.05), sink(-.0004, counter+.02)], stone))
    shell = [sink(d, counter+z) for d, z in ((-.0002, -.0060), (0, -.0010), (.006, -.0010), (.010, -.008), (.016, -.065), (.034, -.098), (.070, -.106), (.110, -.108))]
    parts = [slab, K.loft('bowl', [sink(d, counter+z) for d, z in ((.105, -.130), (.060, -.126), (.020, -.103), (.0006, -.040))]+shell, glaze)]
    parts += [K.box_uv(K.box('apron', (-side+.0002, .010, top+.013), (side-.0002, .028, z1), wood, .0012, 2), .7), K.box('channel', (-side+.0002, .032, top+.004), (side-.0002, .050, top+.040), black, .001, 1),
              K.box_uv(K.box('sill', (-side+.0002, .0, z0), (side-.0002, .018, low-.004), wood, .0012, 2), .7), K.box('bottom', (-side+.0002, .0184, z0), (side-.0002, depth-.0165, low-.006), white, .001, 1),
              K.box('back', (-side+.0002, depth-.016, z0), (side-.0002, depth, z1), white, .001, 1), K.box('divider', (-.009, .060, low-.0056), (.009, depth-.0165, top-.13), white, .001, 1)]
    for i, s in enumerate((-1, 1)):
        p = K.box(f'side_{i}', (min(s*side, s*(side+t)), 0, z0), (max(s*side, s*(side+t)), depth, z1), wood, .0012, 2)
        parts.append(K.paint(K.box_uv(p, .7), white, lambda c, n, s=s: n.x*s < -.9))
    parts.append(K.box('crate', (.050, .090, low-.0055), (.300, .360, low+.17), K.material('crate_white', (.70, .73, .75), .5), .006, 2))
    parts += [K.box('tap', (-.012, .400, counter+.0002), (.032, .440, counter+.150), tap, .004, 2), K.box('spout', (-.008, .300, counter+.105), (.028, .3998, counter+.123), tap, .003, 2), K.box('lever', (-.010, .370, counter+.1502), (.030, .445, counter+.160), tap, .003, 2)]
    parts.append(K.box_uv(K.box('left_door', (-W+.0015, 0, low), (-.0015, t, top), wood, .0012, 2), .7))
    h = W-.0045+.0015                                   # the hinge, 3 mm inside the right door's end and in the middle of its thickness
    leaf = K.box('door', (.0015-h, -t/2, low), (.0030, t/2, top), wood, .0012, 2)
    K.bisect(leaf, (.0015-h, -t/2, low), (.0030, t/2, top), (.012, .009, .045))
    leaf.location = (h, t/2, 0)
    return parts+[K.box_uv(leaf, .7)], {'door': dict(joint='hinge', axis=[0., 0., 1.], limits=[0., 1.9], q0=0.)}


@K.model
def kidney_vanity(outline=((0, 0), (.1, 0), (.1, .1)), pedestal=(.62, 0), wide=.230, sag=.028,
                  heights=(.180, .476, .480, .679), knobs=(.335, .570), top=.760, deep=.345):
    """White dressing table with a curved top: under its round end two drawers with a bowed, fluted front and gold knobs, under its tail a fluted column.
    The upper drawer slides out; it is a box of pale wood. The origin is on the floor under the foremost line of the closed fronts, where the knobs sit;
    `outline` is the edge of the top, `heights` the lower and upper edges of both fronts."""
    white, flute = K.material('kidney_white', (.90, .90, .895), .18), K.material('kidney_flute', (.88, .885, .86), .35)
    gold, birch = K.material('kidney_gold', (.78, .60, .30), .25, 1.), K.material('birch', rough=.45, image=T.wood(K.TEX/'wood.jpg'))
    dark = K.material('kidney_inside', (.30, .28, .26), .7)
    h, n = wide/2, 13
    bow = lambda x: sag*(x/h)**2
    xs = [-h+wide*k/(8*n) for k in range(8*n+1)]
    ripple = [(x, bow(x)+.0026*(1-abs(sin(pi*n*(x+h)/wide))**.6)) for x in xs]

    def front(name, lo, hi, z):
        ob = K.extrude(name, ripple+[(x, bow(x)+.018) for x in xs[::-4]], lo, hi, flute)
        K.bisect(ob, (-1, -1, lo), (1, 1, hi), (3, 3, .02))
        turn = lambda ob: K.move(ob, (0, .001, z), (90, 0, 0))
        parts = [turn(K.revolve('knob', [(0, 0), (.0085, 0), (.0085, .0025), (.0045, .0055), (.0042, .0115), (.0080, .0140),
                (.0125, .0170), (.0130, .0200), (.0105, .0232), (0, .0245)], gold, 32))]
        return ob, parts
    line = K.smooth([(x, y, 0) for x, y in outline], 6, closed=True)
    line = [(p.x, p.y) for p in line]
    cx, cy = np.mean(line, 0)
    parts = [K.extrude('table_top', line, top-.020, top, white, .006, 3),
             K.extrude('under_top', [(x+(cx-x)*.11, y+(cy-y)*.17) for x, y in line], top-.045, top-.0202, white, .003, 2)]
    z0, z1, z2, z3 = heights
    # The case: two sides, back, three shelves; a gold band over the fronts.
    s, high = h-.005, top-.0453
    parts += [K.box(f'case_side_{i}', (min(a*s, a*(s-.012)), .050, z0), (max(a*s, a*(s-.012)), deep, high), white, .001, 1) for i, a in enumerate((-1, 1))]
    parts += [K.box('case_back', (-s+.0122, deep-.012, z0), (s-.0122, deep, high), dark, .001, 1),
              K.box('case_top', (-s+.0122, .050, z3+.004), (s-.0122, deep-.0122, high), white, .001, 1),
              K.box('case_shelf', (-s+.0122, .050, z2-.012), (s-.0122, deep-.0122, z2-.002), dark, .001, 1),
              K.box('case_floor', (-s+.0122, .050, z0), (s-.0122, deep-.0122, z0+.012), dark, .001, 1),
              K.box('case_foot', (-s+.010, .070, 0), (s-.010, deep, z0-.0003), white, .002, 2)]
    band = [(x*.985, bow(x)+.004) for x in xs[::4]]
    parts.append(K.extrude('gold_band', band+[(x, y+.040) for x, y in band[::-1]], z3+.004, high, gold, .001, 1))
    low, more = front('low_front', z0, z1, knobs[0])
    parts += [low]+more
    drawer, more = front('drawer', z2, z3, knobs[1])
    t, a = .009, s-.016
    tray = K.box('tray', (-a, .0215, z2+.004), (a, deep-.030, z3-.045), birch)
    K.cut(tray, K.box('hollow', (-a+t, .036, z2+.012), (a-t, deep-.030-t, z3), birch))
    K.join(drawer, tray)
    for ob in more:
        K.join(drawer, ob)
    px, py = pedestal
    ring = lambda r, z, f: [(px+r*(1-f*.045*(1-abs(cos(20*t))))*cos(t), py+r*(1-f*.045*(1-abs(cos(20*t))))*sin(t),
                             z) for t in (2*pi*k/240 for k in range(240))]
    parts.append(K.loft('column', [ring(.088, 0, 1), ring(.092, .10, 1), ring(.110, top-.0752, 1)], flute))
    parts.append(K.revolve('column_band', [(.0, 0), (.113, 0), (.113, .0295), (0, .0295)], gold, 80))
    K.move(parts[-1], (px, py, top-.0750))
    return parts+[drawer], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .26], q0=0.)}
