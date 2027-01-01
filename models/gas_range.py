"""The wide white gas range in the tiled kitchen of DROID's TRI recordings of 23 October 2023 (52ca9b6a, 13h), the pans on it and the room. x, y and z are the arm's: z = 0 is where the arm stands."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.kitchen_robot_stand import _oak_floor

HOB, RAIL, WIRE = .0645, .0795, .0950                    # the white top; the frame of the grates; the top of their fingers
XS, YS = ((.363, .5835), (.5905, .817)), ((.003, .248), (-.430, -.185))
MID = (-.0895, .387)                                     # middle and half width of the range


def _tiles(path, n=512, seams=4, tone=(.93, .90, .80)):
    """Glazed cream tiles with darker joints: `seams` tiles across."""
    from PIL import Image
    r = np.random.default_rng(3)
    im = np.ones((n, n, 3))*np.array(tone)
    s = n//seams
    for i in range(seams):
        for j in range(seams):
            im[i*s:(i+1)*s, j*s:(j+1)*s] *= .97+.05*r.random()
    k = np.arange(n) % s < 5
    im[k] = np.array(tone)*.80
    im[:, k] = np.array(tone)*.80
    Image.fromarray((np.clip(im, 0, 1)*255).astype(np.uint8)).save(path, quality=90)
    return path


def _grate(name, x0, x1, y0, y1, mat):
    """Cast frame that lies on the hob; eight fingers stand up on it and run in towards the burner."""
    cx, cy, t = .5*(x0+x1), .5*(y0+y1), .013
    ring = K.extrude(name, K.rounded_rect((x0, y0), (x1, y1), .012, 5), HOB+.0002, RAIL, mat, .0025, 2)
    K.cut(ring, K.extrude('in', K.rounded_rect((x0+t, y0+t), (x1-t, y1-t), .010, 5), HOB-.01, RAIL+.01, mat))
    r = .0036
    a, b = .5*(x1-x0)-.0062, .5*(y1-y0)-.0062
    ways = [((sx*(a-.004), sy*(b-.004)), (sx*.036, sy*.040)) for sx in (-1, 1) for sy in (-1, 1)]+[((s*a, 0),
             (s*.033, 0)) for s in (-1, 1)]+[((0, s*b), (0, s*.032)) for s in (-1, 1)]
    for p, q in ways:
        p, q = np.array(p), np.array(q)
        d = (q-p)/np.linalg.norm(q-p)
        at = lambda s, z: (cx+p[0]+d[0]*s, cy+p[1]+d[1]*s, z)
        L = np.linalg.norm(q-p)
        way = K.smooth([at(-.0015, RAIL-.006), at(.0005, RAIL+.004), at(.0060, WIRE-r-.0008), at(.016, WIRE-r), at(L-.004, WIRE-r), at(L, WIRE-r-.0006)], 3)
        K.join(ring, K.sweep('finger', way, [(1.05*r*u, r*v) for u, v in K.circle(1., 10)], mat, (-d[1], d[0], 0)))
    ring.name = name
    return ring


@K.model
def gas_range(floor=-.850, wall=.925):
    """White range with four burners under four cast grates, a curved deck and a back panel with clock and oven knob, between tiled counters; tiled wall, wall cupboards with a lamp under them; the kitchen behind the arm."""
    M = K.material
    white, cream = M('range_white', (.90, .89, .84), .22), M('knob_cream', (.88, .82, .68), .35)
    iron, black, grey = M('grate_cast', (.21, .21, .225), .45), M('burner_black', (.035, .035, .037), .6), M('panel_grey', (.62, .62, .60), .5)
    tile = M('range_tiles', (1, 1, 1), .22, image=_tiles(K.TEX/'counter_range_tiles.jpg'))
    top = M('counter_tiles', (1, 1, 1), .25, image=_tiles(K.TEX/'counter_counter_tiles.jpg', 512, 3, (.88, .85, .75)))
    y0, y1 = MID[0]-MID[1], MID[0]+MID[1]
    f, b = .300, .884
    parts = []
    # top with a soft front edge, rising in a curve to the panel; the body under it
    deck = [(f, HOB-.030), (f, HOB-.008), (f+.003, HOB-.002),
            (f+.010, HOB)]+[(.838+.044*sin(a), HOB+.050-.050*cos(a)) for a in np.linspace(0, pi/2, 9)]+[(b-.001, .168),
            (b, .168), (b, HOB-.030)]
    parts.append(K.extrude('deck', deck, y0, y1, white, axes='xzy'))
    parts += [K.box('range', (f+.012, y0+.002, floor+.08), (b, y1-.002, HOB-.0302), white, .004, 2),
              K.box('range_foot', (f+.06, y0+.02, floor+.0002), (b-.02, y1-.02, floor+.0798), black),
              K.box('oven_door', (f-.018, y0+.01, floor+.24), (f+.0118, y1-.01, -.045), white, .008, 3)]
    for i, y in enumerate((.215, .130, -.310, -.395)):
        k = K.revolve(f'tap_{i}', [(0, 0), (.020, 0), (.018, .014), (0, .015)], M('tap_white', (.90, .90, .88), .3), 28)
        K.join(k, K.box('grip', (-.018, -.005, .010), (.018, .005, .028), M('tap_white', (.90, .90, .88), .3), .003, 2))
        parts.append(K.move(k, (f+.0118, y, -.004), (0, -90, 0)))
    parts += [K.box('oven_bar', (f-.060, y0+.06, -.115), (f-.044, y1-.06, -.093), white, .006, 3)]+[K.box('bar_foot',
                    (f-.0438, y, -.112), (f-.0182, y+.03, -.096), white) for y in (y0+.08, y1-.11)]
    # panel: a lip over the deck, a ridge, the leaning face
    face = [(.868, .172), (.846, .180), (.832, .192), (.828, .206), (.835, .213), (.870, .338), (.878, .348), (.900, .350), (.900, .1722)]
    parts.append(K.extrude('panel', face, y0+.002, y1-.002, white, .002, 1, axes='xzy'))
    lean = np.degrees(np.arctan2(.035, .125))
    at = lambda z: .835+(z-.213)*.28
    on = lambda ob, y, z: K.move(ob, (at(z)-.0002, y, z), (0, lean, 0))
    parts += [on(K.box('clock', (-.0014, -.036, -.011), (0, .036, .011), M('clock_dark', (.05, .05, .055), .2)), -.060, .292)]
    for i, (y, z) in enumerate(((-.012, .296), (-.012, .276), (-.110, .296), (-.110, .276), (-.045, .266), (-.075, .266))):
        parts.append(on(K.box(f'key_{i}', (-.0012, -.010, -.006), (0, .010, .006), grey), y, z))
    parts += [on(K.box('switch', (-.004, -.006, -.011), (0, .006, .011), cream, .001, 1), .050, .268),
              on(K.box('hole', (-.0010, -.0025, -.0025), (0, .0025, .0025), black), -.060, .230),
              on(K.box('sign', (-.0008, -.022, -.004), (0, .022, .004), grey), .175, .272)]
    k = K.revolve('oven_knob', [(0, 0), (.027, 0), (.026, .010), (.020, .018), (0, .019)], cream, 36)
    K.join(k, K.box('grip', (-.024, -.0055, .012), (.024, .0055, .030), cream, .004, 2))
    parts.append(K.move(k, (at(.270)-.0004, -.2000, .270), (0, lean-90, 0)))
    # burners and grates
    for i, x in enumerate(XS):
        for j, y in enumerate(YS):
            cx, cy = .5*(x[0]+x[1]), .5*(y[0]+y[1])
            parts.append(K.move(K.revolve(f'burner_{i}{j}', [(0, HOB+.0002), (.038, HOB+.0002), (.036, HOB+.0035),
                    (.029, HOB+.0040), (.029, HOB+.0065), (.034, HOB+.0070), (.034, HOB+.0110), (.031, HOB+.0125),
                    (0, HOB+.0130)], black, 40), (cx, cy, 0)))
            parts.append(_grate(f'grate_{i}{j}', *x, *y, iron))
    # counters on both sides, the wall
    parts += [K.box_uv(K.box('counter_left', (.275, y1+.004, .020), (wall-.0002, 1.30, .058), top, .004, 2), .46),
              K.box_uv(K.box('counter_right', (.275, -1.45, .020), (wall-.0002, y0-.004, .058), top, .004, 2), .46),
              K.box('base_left', (.300, y1+.004, floor+.0002), (wall-.0002, 1.30, .0198), white),
              K.box('base_right', (.300, -1.45, floor+.0002), (wall-.0002, y0-.004, .0198), white),
              K.box_uv(K.box('tiled_wall', (wall, -1.9, floor), (wall+.08, 1.6, 1.55), tile), .61)]
    # cupboards on the wall and the lamp under them
    warm = M('warm_tube', (1., .93, .78), .5, emit=9.)
    parts += [K.box('cupboard', (.600, -1.45, .560), (wall-.0002, -.500, 1.5498), white, .006, 2),
              K.box('hood', (.520, -.4995, .760), (wall-.0002, .320, 1.5498), white, .006, 2),
              K.box('cupboard_l', (.600, .3205, .560), (wall-.0002, 1.30, 1.5498), white, .006, 2),
              K.box('hood_lamp', (.720, -.380, .7450), (.860, .200, .7598), warm), K.box('counter_lamp', (.70, -1.20, .5450), (.80, -.70, .5598), warm)]
    # the room
    r0, r1, x0 = -1.9, 1.6, -1.95
    wallc, blue = M('kitchen_cream', (.80, .80, .78), .8), M('kitchen_blue', (.60, .68, .78), .7)
    parts += [K.slab('floor', (x0-.1, r0-.1, floor-.08), (wall+.1, r1+1.0, floor), M('kitchen_floor', (.42, .40, .38), .5), 1.15, 0),
              K.box('ceiling', (x0-.1, r0-.1, 1.5502), (wall+.1, r1+1.0, 1.60), wallc),
              K.box('wall_back', (x0-.1, r0, floor), (x0, r1+1.0, 1.55), wallc),
              K.box('wall_right', (x0-.1, r0-.1, floor), (wall+.08, r0-.0002, 1.55), blue),
              K.box('wall_left_a', (x0+.0002, r1+.0002, floor), (-.35, r1+.1, 1.55), blue),
              K.box('wall_left_b', (.25, r1+.0002, floor), (wall+.08, r1+.1, 1.55), wallc),
              K.box('wall_far', (x0+.0002, r1+.92, floor), (wall+.1, r1+1.0, 1.55), wallc),
              K.box('far_window', (-.30, r1+.900, .10), (.22, r1+.9198, 1.0), M('far_window', (.85, .93, 1.), .4, emit=2.2)),
              K.box('cupboards', (-1.90, r1-.36, .55), (-.40, r1-.0002, 1.5498), M('cupboard_blue', (.66, .73, .82), .5), .006, 2),
              K.box('bench', (-1.90, r1-.62, floor+.0002), (-.40, r1-.0002, .02), M('cupboard_blue', (.66, .73, .82), .5), .006, 2),
              K.box('fridge', (-.20, -1.85, floor+.0002), (.62, -1.50, .95), blue, .012, 3),
              K.box('room_lamp', (-1.1, -.4, 1.505), (-.6, .4, 1.5498), M('tube', (1., .985, .95), .5, emit=6.), .008, 2)]
    return parts


@K.model
def range_pots():
    """What stands on that range and beside it and stays there: the saucepan's lid, a black pot, a knife block on the left, a second block, a kettle and a jug on the right, a wooden spoon."""
    M = K.material
    alu, black, wood = M('lid_alu', (.72, .70, .64), .38, .6), M('pot_black', (.045, .045, .05), .35), M('block_wood', (.60, .36, .18), .5)
    parts = [K.move(K.revolve('lid', [(0, HOB+.0002), (.080, HOB+.0002), (.0815, HOB+.0014), (.0815, HOB+.0110),
            (.0790, HOB+.0125), (.072, HOB+.0170), (.050, HOB+.0240), (.025, HOB+.0280),
            (0, HOB+.0290)], alu, 64), (.657, -.0835, 0)),
             K.move(K.extrude('lid_knob',
                              [(-.0075, HOB+.0292), (.0075, HOB+.0292), (.0125, HOB+.0650), (-.0125, HOB+.0650)], -.007,
                              .007, black, .002, 2, axes='xzy'), (.657, -.0835, 0), (0, 0, 25))]
    z = WIRE+.0003
    pot = K.revolve('pot',
                    [(0, 0), (.092, 0), (.101, .008), (.1035, .088), (.1055, .0895), (.1035, .0910), (.1010, .0890), (.0985, .010), (.090, .003), (0, .003)],
                    black, 64)
    K.join(pot, K.sweep('pot_handle', K.smooth([(.1030, 0, .074), (.135, 0, .080), (.200, 0, .086), (.268, 0, .078)], 5),
                        K.rounded_rect((-.0075, -.011), (.0075, .011), .005, 3), black, (0, 0, 1)))
    parts.append(K.move(pot, (.473, -.3075, z), (0, 0, -112)))
    # left counter
    c = .0582
    block = lambda x, y, a, n: [K.move(o, (x, y, c), (0, 0, a)) for o in [K.extrude(n, [(-.055, 0), (.070, 0), (.045, .125),
            (-.030, .215), (-.085, .155)], -.055, .055, wood, .004, 2, axes='xzy')]+[K.move(K.box('knife',
            (-.010, -.009, 0), (.010, .009, .105),
            M('knife_grip', (.24, .15, .09) if n == 'block' else (.05, .05, .055), .5), .004, 2), (-.052+.022*i,
            -.030+.030*j, .1870+.0245*i), (0, -42, 0)) for i in range(2) for j in range(3)]]
    parts += block(.800, .440, 90, 'block')+block(.830, -.590, 0, 'block_2')
    parts.append(K.sweep('spoon', [(.545, .372, c+.008), (.660, .400, c+.008), (.700, .412, c+.008)],
                         K.rounded_rect((-.0075, -.0045), (.0075, .0045), .003, 2), M('spoon_beech', (.66, .40, .17), .45),
                         (0, 1, 0)))
    parts.append(K.move(K.loft('spoon_bowl', [[(x*q, y*q, h) for x, y in K.oval(0, 0, .026, .038, .038, 2., 28)] for h, q in ((c+.0002, .55),
            (c+.004, .92), (c+.009, 1.), (c+.012, .9))], M('spoon_beech', (.66, .40,
            .17), .45)), (.7410, .4240, 0), (0, 0, -73)))
    # right counter
    kettle = K.revolve('kettle',
                       [(0, c), (.085, c), (.095, c+.012), (.092, c+.060), (.070, c+.105), (.035, c+.120), (0, c+.122)],
                       M('kettle_green', (.05, .16, .13), .3), 48)
    K.join(kettle, K.sweep('kettle_bar',
                           K.smooth([(-.070, 0, c+.085), (-.075, 0, c+.170), (0, 0, c+.215), (.075, 0, c+.170), (.070, 0, c+.085)], 6),
                           K.rounded_rect((-.007, -.010), (.007, .010), .004, 2), black, (0, 1, 0)))
    parts.append(K.move(kettle, (.670, -.640, 0), (0, 0, 20)))
    jug = M('jug_pale', (.74, .78, .82), .35)
    parts += [K.move(K.revolve('jug', [(0, c), (.055, c), (.066, c+.185), (.063, c+.185), (.052, c+.004), (0, c+.004)], jug, 40), (.500, -.640, 0)),
              K.box('jug_label', (.483, -.5790, c+.090), (.517, -.5745, c+.140), M('label_red', (.80, .25, .20), .5))]
    return parts


@K.model
def small_saucepan(R=.0823, H=.058):
    """Small old aluminium saucepan, 16.5 cm wide, 6 high, with a flat black handle towards -x that ends 18.8 cm from the middle; stands on z = 0. Mesh points every 4 mm where the jaws hold the handle."""
    alu, stain = K.material('pan_alu', (.60, .55, .46), .42, .55), K.material('pan_floor', (.80, .74, .58), .5, .2)
    black = K.material('pan_black', (.055, .055, .055), .42)
    out = [(0, 0), (.025, 0), (.049, .0001), (.057, .0016), (.0645, .0055), (.0705, .0120), (.0745, .0200), (.0772, .0300),
           (.0788, .0420), (.0795, H-.0045), (R-.0006, H-.0036), (R, H-.0022), (R-.0004, H-.0006), (R-.0014, H)]
    ins = [(.0786, H-.0010), (.0772, H-.0050), (.0766, .0420), (.0750, .0305), (.0724, .0212), (.0684, .0138),
           (.0630, .0078), (.0562, .0040), (.049, .0026), (.025, .0025), (0, .0025)]
    pan = K.revolve('pan', out+ins, alu, 72)
    K.paint(pan, stain, lambda c, n: n.z > .7 and c.z < .006 and np.hypot(c.x, c.y) < .056)
    #        r      half width  low    high
    line = np.array([(.0640, .0150, .0180, .0490), (.0860, .0148, .0184, .0512), (.0920, .0138, .0215, .0525),
                     (.0985, .0122, .0300, .0538), (.1050, .0113, .0385, .0547), (.1120, .0110, .0435, .0555),
                     (.1300, .0110, .0455, .0572), (.1550, .0110, .0460, .0578), (.1750, .0110, .0450, .0565),
                     (.1850, .0104, .0445, .0555), (.1880, .0085, .0455, .0545)])
    r = np.unique(np.round(np.r_[line[:, 0], np.arange(.098, .165, .004)], 4))
    r = r[np.r_[True, np.diff(r) > .0015]]
    loops = []
    for q in r:
        w, lo, hi = (float(np.interp(q, line[:, 0], line[:, k])) for k in (1, 2, 3))
        s = K.rounded_rect((-w, lo), (w, hi), .0028, 3)
        loops.append([(-q, y, z) for y, z in s])
    ref = np.array(loops[len(loops)//2])                    # the same number of steps on every side in all sections
    steps = [max(1, round(np.linalg.norm(ref[(i+1) % len(ref)]-ref[i])/.0045)) for i in range(len(ref))]
    fine = lambda l: [tuple(np.array(l[i])+(np.array(l[(i+1) % len(l)])-l[i])*k/n) for i, n in enumerate(steps) for k in range(n)]
    grip = K.loft('handle', [fine(l) for l in loops], black)
    K.cut(grip, K.move(K.revolve('hole', [(0, 0), (.0045, 0), (.0045, .1), (0, .1)], black, 20), (-.1745, 0, 0)))
    K.cut(grip, K.revolve('bowl', [(0, -.01), (.0480, -.01), (.0480, .0012), (.0565, .0026), (.0637, .0065), (.0695, .0127),
                                   (.0734, .0204), (.0761, .0302), (.0777, .0420), (.0780, .07), (0, .07)], black, 72))
    pan = K.join(pan, grip)
    pan.name = 'pan'
    return [pan]
