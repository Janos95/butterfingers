"""Things of the lab kitchen in the DROID recordings of (PennPAL): the sink's tap with the lever as it stood in June 2023, drawers, a gingham basket."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models import textures as T
from models.motions import _speck_stone, lab_sink


def _aim(up, turn):
    """The way a lever points that rises `up` degrees and stands `turn` degrees about z."""
    return np.array([cos(radians(up))*cos(radians(turn)), cos(radians(up))*sin(radians(turn)), sin(radians(up))])


@K.model
def sink(shut=184., low=38., turn=170., rise=72.7, spout=None):
    """lab_sink (its counter, basin and tap) with the lever as measured on 16 June 2023: shut it points straight out over the basin, `low` degrees up; lifted it stands `rise` degrees up
    and has gone round to `turn`. The real one is a ball that lifts and turns freely; here one turn leads from shut to open the short way.
    With `spout` (degrees) it is a tap that nobody touches, without joints."""
    parts, joints = lab_sink(left=.455)
    lever = next(p for p in parts if p.name == 'lever')
    K.move(lever, rot=(0, 0, -195.5))
    K.move(lever, rot=(0, 42.6-low, 0))
    K.move(lever, rot=(0, 0, shut))
    a, b = _aim(low, shut), _aim(rise, turn)
    n = np.cross(a, b)
    if spout is not None:                                # the tap is not used: all one piece
        K.move(next(p for p in parts if p.name == 'spout'), rot=(0, 0, spout))
        return parts
    joints['lever'] = dict(joint='hinge', axis=[round(float(x), 5) for x in n/np.linalg.norm(n)], limits=[0., .80], q0=0.)
    return parts, joints


def _gingham(path):
    n = 512
    y, x = np.mgrid[0:n, 0:n]
    a, b = (x//32) % 2, (y//32) % 2
    return T._save(path, np.where(((a+b) == 2)[..., None], [.80, .20, .08], np.where(((a+b) == 1)[..., None], [.90, .50, .36], [.95, .92, .87])))


def _ball(name, r, at, mat, squash=(1, 1, 1), rot=(0, 0, 0)):
    o = K.revolve(name, [(r*sin(pi*k/16), -r*cos(pi*k/16)) for k in range(17)], mat, 24)
    o.data.transform(K.Matrix.Diagonal((*squash, 1)))
    return K.move(o, at, rot)


@K.model
def red_basket(rim=(.272, .189), floor=(.206, .125), height=.083, wall=.0022, fruit=True, aside=0., bow=0.):
    """Picnic basket of thin cardboard, red and white gingham inside and round the rim, plain below, sloping walls, a lemon-slice flap on each short side; in it cloth fruit that stays where it is.
    z = 0 is its underside, x its long side; the banana lies at +x.
    `aside`: the fruit lies so much further to -y, off the wall that a hand takes; this one has mesh points every 5 mm.
    `bow`: the middle of the +y wall's rim is bent in by this much, as thin cardboard is between two flat jaws."""
    cloth = K.material('sink_basket_gingham', rough=.8, image=_gingham(K.TEX/'sink_basket_gingham.png'))
    kraft = K.material('sink_basket_kraft', (.74, .58, .36), .8)
    yellow, white = K.material('sink_basket_banana', (.93, .80, .28), .9), K.material('sink_basket_cream', (.92, .89, .76), .9)
    red, orange = K.material('sink_basket_red', (.86, .20, .13), .9), K.material('sink_basket_orange', (.95, .45, .05), .9)
    leaf = K.material('sink_basket_leaf', (.10, .42, .25), .9)

    def ring(t, d, z):                                   # t: 0 floor, 1 rim; d: inwards
        x, y = [(f+(r-f)*t)/2-d for f, r in zip(floor, rim)]
        loop = K.rounded_rect((-x, -y), (x, y), .004, 3)
        if aside:                                        # the same number of points on every ring
            n = lambda p, q: 1 if np.hypot(p[0]-q[0], p[1]-q[1]) < .01 else 52 if abs(p[0]-q[0]) > abs(p[1]-q[1]) else 36
            loop = [(p[0]+(q[0]-p[0])*k/n(p, q), p[1]+(q[1]-p[1])*k/n(p, q)) for p, q in zip(loop, [*loop[1:], loop[0]]) for k in range(n(p, q))]
        return [(a, b-(bow*t*cos(pi*a/2/x)**2 if b > y/2 else 0), z) for a, b in loop]
    band = .50                                           # the gingham reaches down to here outside
    up, down = ([k/18 for k in range(1, 18)], [k/18 for k in range(17, 1, -1)]) if aside else ([band], [])
    b = K.loft('red_basket', [ring(0, 0, 0)]+[ring(t, 0, t*height) for t in up]+[ring(1, 0, height),
            ring(1, wall, height)]+[ring(t, wall, t*height) for t in down]+[ring(wall/height, wall, wall)], cloth)
    K.box_uv(b, .083)
    K.paint(b, kraft, lambda c, n: c.z < band*height and (n.z < -.5 or c.x*n.x+c.y*n.y > 0) and not (n.z > .5))
    parts = [b]
    for s in (1, -1):                                    # flaps, folded up at the short walls
        arc = [(.055*cos(pi*k/20), .034*sin(pi*k/20)) for k in range(21)]
        f = K.extrude(f'sink_basket_flap_{s}', arc, -.0010, .0010, yellow)
        K.cut(f, K.extrude('sink_basket_slot', K.rounded_rect((-.022, .008), (.022, .018), .0045, 4), -.01, .01, yellow))
        f.data.transform(K.Matrix(((0, 0, 1, s*(rim[0]/2-wall-.0014)), (1, 0, 0, 0), (0, 1, 0, height-.010), (0, 0, 0, 1))))
        parts.append(f)
    if fruit:
        up = wall+.0004
        parts += [_ball('sink_basket_banana', .024, (.058, .004, up+.044), yellow, (1., 2.2, 1.), (0, 0, -20 if aside else 25)),
                  _ball('sink_basket_peeled', .021, (.040, -.036, up+.046), white, (1., 1.3, 1.), (0, 0, 40)),
                  _ball('sink_basket_melon', .020, (.008, .003, up+.0202), red, (1.15, 2.1, 1.), (0, 0, 20)),
                  _ball('sink_basket_slice', .0205, (-.036, -.022, up+.0207), orange),
                  _ball('sink_basket_berry', .0205, (-.077, -.021, up+.0207), red),
                  _ball('sink_basket_tangerine', .0215, (-.074, .022, up+.0217), orange),
                  _ball('sink_basket_berry_2', .0200, (-.031, .021, up+.0202), red),
                  _ball('sink_basket_berry_3', .0190, (.080, .020, up+.0192), red)]
        for o in parts[3:]:
            K.move(o, (0, -aside, 0))
    return parts


@K.model
def pineapple():
    """Cloth pineapple lying on its side along x, its leaves at +x; z = 0 is its underside."""
    skin, leaf = K.material('sink_basket_pine_skin', (.93, .58, .16), .9), K.material('sink_basket_leaf', (.10, .42, .25), .9)
    body = _ball('sink_basket_pine', .035, (0, 0, .0352), skin, (1.65, 1.05, 1.))
    tuft = [_ball(f'sink_basket_tuft_{i}', .012, (.066+.010*(i % 2), dy, .030+dz), leaf, (2., .8, .5),
                  (0, -up, yaw)) for i, (dy, dz, up, yaw) in enumerate(((0, 0, 0, 0), (.013, .004, 20, 28), (-.013, .004, 20, -28), (0, .014, 38, 0)))]
    return [body]+tuft


@K.model
def flat_tomato(r=.040, height=.064):
    """Cloth tomato, a little flat and faceted."""
    return [_ball('flat_tomato', r, (0, 0, height/2), K.material('flat_tomato', (.80, .06, .02), .9), (1, 1, height/2/r))]


def _sink_basket_oak(path):
    """Warm maple laminate, the grain along u."""
    n = 1024
    y = np.linspace(0, 1, n, endpoint=False)[:, None]
    t = .5+.5*np.sin(2*pi*9*(y+.10*T._noise(n, n, (5, 2), 3))+4*T._noise(n, n, (4, 1), 3))
    rgb = T._mix([.70, .49, .29], [.60, .40, .22], np.clip(.35*t+.65*T._noise(n, n, (90, 3), 4), 0, 1))
    return T._save(path, rgb)


def _vinyl(path):
    n = 1024
    return T._save(path, T._mix([.30, .31, .31], [.47, .48, .47], np.clip(1.8*(T._noise(n, n, (60, 60), 4)-.22), 0, 1)))


def _slab(name, lo, hi, mat, near, step=.0048, r=.0015):
    """A box with mesh points every 5 mm; along y only between the two values `near`, where fingers come."""
    a, b = near
    ys = [lo[1], *np.linspace(a, b, round((b-a)/step)+1), hi[1]]
    line = K.subdivide([(x, z) for x, z in K.rounded_rect((lo[0], lo[2]), (hi[0], hi[2]), r, 2)], step)
    return K.loft(name, [[(x, y, z) for x, z in line] for y in ys], mat)


def _pull(name, ends, out, mat, r=.004):
    """A handle: a round bar bent at both ends, from one foot to the other, standing `out` (3-vector) off the front."""
    a, b, o = (np.array(p, float) for p in (*ends, out))
    d, k = (b-a)/np.linalg.norm(b-a), .012
    pts = [a, a+o*.5, a+o*(1-k/np.linalg.norm(o))]+[a+o*(1-k/np.linalg.norm(o))+o/np.linalg.norm(o)*k*sin(t)+d*k*(1-cos(t)) for t in np.radians([30, 60, 90])]
    m = max(2, round((np.linalg.norm(b-a)-2*k)/.0048))
    pts += [a+o+d*(k+(np.linalg.norm(b-a)-2*k)*j/m) for j in range(1, m)]
    pts += [b+o*(1-k/np.linalg.norm(o))+o/np.linalg.norm(o)*k*sin(t)-d*k*(1-cos(t)) for t in np.radians([90, 60, 30])]+[b+o*(1-k/np.linalg.norm(o)),
            b+o*.5, b]
    return K.sweep(name, [tuple(p) for p in pts], K.circle(r, 12), mat, tuple(np.cross(d, o/np.linalg.norm(o))))


@K.model
def sink_basket_kitchen(ground=-.905, h=1.60, door=False):
    """The kitchen row of the PennPAL lab in October 2023: speckled counter (its top is z = 0) with a sink, below it from +y to -y an open place with a bin, a dishwasher, a cabinet whose top
    drawer moves (`drawer`, 0 shut), an oven, another cabinet, the fridge; wall cabinets, the room. door: the right door over the counter turns too (`door`, 0 shut). x points to the wall. Origin: the foot of the robot's arm, as it stood on 19 October 2023."""
    stone = K.material('speck_stone', rough=.35, image=_speck_stone(K.TEX/'speck_stone.jpg'))
    oak = K.material('sink_basket_oak', rough=.5, image=_sink_basket_oak(K.TEX/'sink_basket_oak.jpg'))
    steel, dark = K.material('sink_basket_steel', (.42, .42, .42), .35, .8), K.material('sink_basket_dark', (.05, .05, .055), .4)
    black = K.material('sink_basket_glass', (.03, .03, .035), .12)
    white, wall = K.material('sink_basket_white', (.88, .88, .86), .45), K.material('lab_wall', (.80, .81, .83), .9)
    chrome = K.material('sink_basket_chrome', (.72, .72, .72), .25, .9)
    left, right, front, back, face = 1.50, -1.985, .620, 1.262, .644    # front: 6 mm behind the clicked edge; in 00h-55m-42s the finger goes down there without bending (wrist camera)
    oakbox = lambda name, lo, hi, r=.0015: K.box_uv(K.box(name, lo, hi, oak, r, 1), .7)
    parts = []
    # Counter with the sink's hole (points every 4 mm on its edge over the drawer, where fingers press), the splash, a sink and its tap.
    top = K.extrude('counter',
                    [(front, right), (back, right), (back, left), (front, left), *((front, y) for y in np.linspace(-.16, -.44, 71))],
                    -.026, 0, stone, .003, 2)
    x0, x1, y0, y1 = .770, 1.060, .74, 1.12
    K.cut(top, K.extrude('hole', K.rounded_rect((x0, y0), (x1, y1), .045, 8), -.1, .1, stone))
    K.box_uv(top, .35)
    ring = lambda d, z, r=.047: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.012, r), 8)]
    parts += [top, K.loft('sink', [ring(.028, -.1716, .030), ring(-.0038, -.150), ring(-.0058, -.0275), ring(-.020, -.0275),
                                   ring(-.020, -.0265), ring(-.004, -.0265), ring(-.002, -.15, .045),
                                   ring(.030, -.170, .030)], steel)]
    s = K.box('splash', (back-.0133, right, .0002), (back, left-.0002, .105), stone, .002, 1)
    K.box_uv(s, .35)
    parts.append(s)
    ym = (y0+y1)/2
    parts += [K.box('tap_plate', (1.13, ym-.13, .0003), (1.19, ym+.13, .012), chrome, .005, 2),
              K.move(K.revolve('tap_column', [(0, .0123), (.023, .0123), (.023, .09), (0, .105)], chrome, 32), (1.16, ym, 0)),
              K.sweep('tap_spout', K.smooth([(1.134, ym, .05), (1.09, ym, .08), (1.03, ym, .125), (.96, ym, .135)], 5),
                      K.circle(.009, 16), chrome, (0, 1, 0))]
    # Below the counter: walls between the cabinets, fronts, toe board.
    z0, zt = ground+.10, -.0265
    side = lambda i, y: K.box(f'side_{i}', (face+.020, y-.008, ground+.0003), (back-.002, y+.008, zt), oak)
    parts += [side(i, y) for i, y in enumerate((left-.010, .930, .560, -.058, -.527, -1.185, right+.010))]
    parts += [oakbox('apron', (face, .572, -.215), (face+.018, left-.004, zt-.002)),
              K.box('under_sink', (face+.35, .9385, ground+.0003), (face+.37, left-.0185, zt), dark)]
    b = K.extrude('waste_bin', K.rounded_rect((.70, .62), (.98, .88), .05, 6), ground+.0003, ground+.60, dark, .01, 2)
    parts.append(b)
    parts += [K.box('dishwasher', (face-.002, -.045, z0), (1.20, .548, -.075), steel, .004, 2),
              K.box('dishwasher_top', (face+.010, -.045, -.0745), (1.20, .548, -.048), dark, .002, 1),
              K.box('dishwasher_grip', (face-.0045, -.040, -.150), (face-.0022, .543, -.144), chrome)]
    # The cabinet with the drawer that moves. A shelf under the drawer, doors below.
    y0, y1 = -.516, -.068
    parts += [oakbox('door_a', (face, y0, z0), (face+.018, y1, -.191)),
              _pull('door_a_pull', ((face-.0002, y0+.040, -.259), (face-.0002, y0+.040, -.359)), (-.028, 0, 0), chrome),
              K.box('shelf_a', (face+.022, -.5185, -.209), (back-.004, -.0665, -.194), white)]
    d = [K.box_uv(_slab('drawer', (face, y0, -.187), (face+.018, y1, -.034), oak, (-.42, -.18)), .7)]
    bx0, bx1, by0, by1, bz0, bz1 = face+.0170, face+.500, y0+.018, y1-.018, -.179, -.060
    ring = lambda q, z: [(bx0+q, by0+q, z), (bx1-q, by0+q, z), (bx1-q, by1-q, z), (bx0+q, by1-q, z)]
    d.append(K.loft('drawer_box', [ring(0, bz0), ring(0, bz1), ring(.013, bz1), ring(.013, bz0+.034)], white))
    d += [K.box(f'runner_{i}', (bx0+.01, y, -.171), (bx1-.01, y+.0085, -.143), chrome) for i, y in enumerate((by0-.0080, by1-.0005))]
    d.append(_pull('drawer_pull', ((face+.004, -.337, -.108), (face+.004, -.237, -.108)), (-.0344, 0, 0), chrome))
    # Oven, cooktop, the second cabinet, fridge.
    parts += [K.box('oven', (face-.002, -1.176, z0), (1.20, -.537, -.150), black, .004, 2),
              oakbox('oven_strip', (face, -1.176, -.146), (face+.018, -.537, zt-.002)),
              _pull('oven_pull', ((face-.0022, -1.12, -.215), (face-.0022, -.60, -.215)), (-.055, 0, 0), chrome, .009)]
    parts += [K.move(K.revolve(f'oven_knob_{i}', [(0, 0), (.020, 0), (.018, .028), (0, .030)], chrome, 24),
                     (face-.0022, y, -.175), (0, -90, 0)) for i, y in enumerate((-.62, -1.10))]
    c = K.box('cooktop', (.690, -1.160, .0003), (1.190, -.750, .0055), black, .002, 1)
    parts.append(c)
    for i, (a, b) in enumerate(((-1.580, -1.180), (right+.004, -1.584))):
        parts += [oakbox(f'front_b{i}', (face, a, -.212), (face+.018, b, zt-.002)), oakbox(f'door_b{i}', (face, a, z0), (face+.018, b, -.217)),
                  _pull(f'pull_b{i}', ((face-.0002, (a+b)/2-.05, -.106), (face-.0002, (a+b)/2+.05, -.106)), (-.028, 0, 0), chrome)]
    parts.append(K.box('fridge', (.52, right-.72, ground+.0003), (back-.004, right-.012, .95), white, .012, 3))
    parts.append(K.box('toe', (face+.07, right+.02, ground+.0003), (face+.09, .55, z0-.002), dark))
    # Wall cabinets, measured in the wrist camera's pictures of 00h-42m-50s and 00h-43m-09s: two doors, then a hood with a short cabinet above it, then another one.
    up, z1, r0, seam, l1 = .9047, 1.25, -.5004, -.0380, .4244
    bar = lambda name, y, x: _pull(name, ((x, y, up_z+.0363), (x, y, up_z+.1363)), (up-.0304-x, 0, 0), chrome)
    up_z = .5007
    leaf = lambda name, u, v: oakbox(name, (up, u+.0011, up_z), (up+.019, v-.0011, z1))
    parts += [oakbox('upper_left', (up+.0195, seam+.0003, up_z+.0003), (back-.0002, l1, z1)),
              leaf('upper_door_left', seam, l1), bar('upper_pull_left', seam+.0389, up-.0002),
              oakbox('upper_hood', (up, -1.2680, .6320), (back-.0002, r0-.0080, z1)),
              K.box('hood', (.740, -1.2660, .5750), (back-.0003, r0-.0090, .6315), steel, .004, 2),
              oakbox('upper_far', (up, right+.004, up_z), (back-.0002, -1.2700, z1))]
    if not door:
        parts += [oakbox('upper_right', (up+.0195, r0, up_z+.0003), (back-.0002, seam-.0003, z1)),
                  leaf('upper_door_right', r0, seam), bar('upper_pull_right', seam-.0389, up-.0002)]
    else:
        x0, x1, t = up+.0220, back-.0003, .018
        parts += [oakbox('case_bottom', (x0, r0, up_z+.0003), (x1, seam-.0003, up_z+t)),
                  K.box('case_top', (x0, r0, z1-t), (x1, seam-.0003, z1), white),
                  K.box('case_back', (x1-.012, r0+t+.0003, up_z+t+.0003), (x1, seam-t-.0006, z1-t-.0003), white),
                  oakbox('case_right', (x0, r0, up_z+t+.0003), (x1, r0+t, z1-t-.0003)),
                  K.box('case_left', (x0, seam-t-.0003, up_z+t+.0003), (x1, seam-.0003, z1-t-.0003), white),
                  K.box('case_shelf', (x0+.02, r0+t+.0003, .860), (x1-.0125, seam-t-.0006, .878), white)]
        tub = K.move(K.revolve('tub', [(0, 0), (.068, 0), (.072, .004), (.078, .160), (.081, .162), (.081, .180), (0, .183)], white, 40),
                     (.985, -.315, up_z+t+.0004))
        K.paint(tub, K.material('sink_basket_tub_blue', (.10, .28, .62), .45), lambda c, n: up_z+t+.035 < c.z < up_z+t+.13 and c.x < 1.03)
        K.paint(tub, K.material('sink_basket_tub_lid', (.05, .12, .55), .45), lambda c, n: c.z > up_z+t+.159)
        parts += [tub, K.move(K.revolve('jar', [(0, 0), (.029, 0), (.030, .003), (.030, .15), (.014, .185), (.014, .21), (0, .211)], dark, 32),
                              (.975, -.110, up_z+t+.0004))]
    # The room.
    X, Y0, Y1 = -2.3, -3.6, 1.90
    floor = K.box('floor', (X-.1, Y0-.1, ground-.08), (back+.1, Y1+.1, ground),
                  K.material('sink_basket_vinyl', rough=.6, image=_vinyl(K.TEX/'sink_basket_vinyl.jpg')))
    K.box_uv(floor,
                  .8)
    parts += [floor, K.box('wall_back', (back+.0003, Y0-.1, ground), (back+.1, Y1+.1, h), wall),
              K.box('wall_side', (X, Y1, ground), (back, Y1+.1, h), wall),
              K.box('wall_front', (X-.1, Y0-.1, ground), (X-.0003, Y1+.1, h), wall),
              K.box('wall_far', (X, Y0-.1, ground), (back, Y0, h), wall),
              K.box('ceiling', (X-.1, Y0-.1, h), (back+.1, Y1+.1, h+.08), K.material('lab_ceiling', (.85, .85, .85), .9))]
    parts.append(K.move(K.revolve('blue_bin',
                                  [(0, ground+.0005), (.20, ground+.0005), (.25, ground+.78), (.235, ground+.78), (.19, ground+.02), (0, ground+.02)],
                                  K.material('sink_basket_blue_bin', (.03, .05, .30), .5), 48), (.36, 1.62, 0)))
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((((-.55, -.45, h-.04), (.05, .15, h-.0005)),
            ((-.55, -1.95, h-.04), (.05, -1.35, h-.0005)), ((-1.6, -.75, h-.04), (-1.0, -.15, h-.0005))))]
    drawer = d[0]
    for o in d[1:]:
        drawer = K.join(drawer, o)
    joints = dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .45], q0=0.))
    if door:
        # The hinge is a hidden one: it turns the door about a line inside of it, found from where the door's free corner is, shut and open.
        leaf_ = K.move(K.join(leaf('door', r0, seam),
                              _pull('door_pull', ((up+.004, seam-.0389, up_z+.0363), (up+.004, seam-.0389, up_z+.1363)), (-.0344, 0, 0), chrome)), (-up-.0108,
                              -r0-.0065, 0))
        joints['door'] = K.hinged(leaf_, (up+.0108, r0+.0065, 0), (0., 1.75))
        parts.append(leaf_)
    return parts+[drawer], joints


@K.model
def white_mug():
    """White travel mug, wider at the top, with a brown foot, a steel rim and a clear lid that is drawn grey."""
    white, brown = K.material('sink_basket_mug_white', (.88, .88, .87), .4), K.material('sink_basket_mug_foot', (.28, .13, .07), .6)
    steel = K.material('sink_basket_steel', (.42, .42, .42), .35, .8)
    b = K.revolve('white_mug',
                  [(0, 0), (.0305, 0), (.032, .002), (.0325, .018), (.0405, .140), (.0430, .155), (.0425, .163), (.036, .165), (0, .163)],
                  white, 48)
    K.paint(b, brown, lambda c, n: c.z < .0179)
    K.paint(b, steel, lambda c, n: c.z > .1395)
    return [b]


@K.model
def clutter():
    """What stands on the counter of sink_basket_kitchen (same frame) and stays there: a box of play food, a grey pan, two white plates with a cup, a dark blue bottle, a white cap, cloths, a box by the fridge."""
    m = lambda name, rgb, rough=.6: K.material('sink_basket_'+name, rgb, rough)
    blue, white, navy = m('play_blue', (.10, .22, .50)), m('plate', (.86, .86, .84), .4), m('navy', (.035, .04, .12), .5)
    slate = m('slate', (.14, .15, .15), .5)
    print_ = m('play_print', (.80, .62, .42))
    up = .0003
    b = K.box('play_box', (1.086, -.276, up), (1.225, .001, .155), blue, .001, 1)
    K.paint(b, print_, lambda c, n: n.x < -.5)
    parts = [b, K.box('play_flap', (1.215, -.276, .1552), (1.2175, .001, .222), white)]
    parts.append(K.move(K.revolve('pan', [(0, up), (.095, up), (.122, .032), (.1195, .032), (.094, .004), (0, .004)], slate, 64), (1.120, -.412, 0)))
    plate = [(0, up), (.075, up), (.118, .014), (.117, .016), (.075, .003), (0, .003)]
    parts += [K.move(K.revolve('plate_1', plate, white, 64), (1.040, .140, 0)), K.move(K.revolve('plate_2', plate, white, 64), (.960, .382, 0))]
    cup = K.revolve('cup', [(0, .0033), (.026, .0033), (.036, .072), (.034, .072), (.024, .006), (0, .006)], navy, 40)
    K.paint(cup, m('cup_green', (.03, .42, .14), .35), lambda c, n: c.z > .058 or c.x*n.x+c.y*n.y < 0)
    parts.append(K.move(cup, (.951, .372, 0)))
    parts.append(K.move(K.revolve('bottle', [(0, up), (.035, up), (.036, .004), (.036, .165), (.030, .190), (.018, .205), (.018, .235), (0, .236)], navy, 40),
                        (.746, .600, 0)))
    parts.append(K.move(K.extrude('cap', [(.014*cos(2*pi*k/24), .010+.0097*sin(2*pi*k/24)) for k in range(24)], -.030, .030, white, axes='xzy'),
                        (.684, .247, .0002)))
    parts.append(K.move(K.revolve('black_cup', [(0, up), (.033, up), (.036, .075), (0, .075)], slate, 40), (1.000, .681, 0)))
    parts.append(K.move(_ball('cloth', .05, (0, 0, .0355), m('cloth', (.82, .36, .22), .9), (1.4, 1.8, .7)), (1.080, .560, 0)))
    parts.append(K.box('box_far', (1.08, -1.93, up), (1.16, -1.70, .27), m('teal', (.16, .42, .45))))
    parts.append(K.box('paper', (.680, -.735, up), (.780, -.600, .0008), white))
    return parts


@K.model
def red_can():
    """Red cola can with a pale rim and top."""
    red, tin = K.material('sink_basket_can_red', (.62, .035, .02), .3, .4), K.material('can_tin', (.70, .70, .71), .28, .9)
    c = K.revolve('red_can', [(0, .004), (.020, .004), (.0245, 0), (.0262, .0008), (.030, .007),
                              (.033, .0135)]+[(.033, z) for z in np.linspace(.018, .098, 17)]+[(.0322, .103), (.030, .109),
                              (.0268, .116), (.0272, .121), (.0255, .121), (.0245, .1165), (0, .1165)], red, 48)
    K.paint(c, tin, lambda p, n: p.z > .1125 or p.z < .006)
    k = K.box('sink_basket_can_print', (.0326, -.011, .030), (.0334, .011, .088), K.material('sink_basket_can_print', (.85, .82, .80), .4), .0002, 1)
    return [c, k]
