"""Meeting room of DROID's lab IRIS with a round table, a hand brush and white foam (30 May 2023)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.birch_table_objects import birch_round_table


def _chair(name, at, yaw, ground):
    """Black visitor's chair: mesh back, padded seat, black arm loops, bent chrome legs. Looks along -y before it is turned."""
    frame, net = K.material('visitor_frame', (.030, .031, .034), .5), K.material('visitor_net', (.085, .088, .092), .8)
    pad, chrome = K.material('visitor_seat', (.022, .023, .026), .9), K.material('visitor_chrome', (.70, .70, .72), .2, .9)
    w = .222
    row = [(.215, .47), (.235, .56), (.240, .70), (.246, .85), (.262, .995)]
    u = np.linspace(-1, 1, 11)
    back = K.loft('net', [[((w-.016)*a, y+.030*(1-a*a)-.003, z) for a in u]+[((w-.016)*a, y+.030*(1-a*a)+.003, z) for a in u[::-1]] for y, z in row], net)
    parts = [back] + [K.sweep(f'post_{i}', [(i*(w-.007), y, z) for y, z in row],
                              K.rounded_rect((-.0085, -.011), (.0085, .011), .003, 2), frame) for i in (-1, 1)]
    parts += [K.loft(n,
                     [[((w-.0156)*a, y+.030*(1-a*a)+dy, z+dz) for dy, dz in ((-.010, -.012), (.010, -.012), (.010, .012), (-.010, .012))] for a in u],
                     frame) for n, y, z in (('top_bar', .262, .984), ('low_bar', .215, .482))]
    parts += [K.extrude('seat', K.rounded_rect((-.225, -.25), (.225, .205), .05, 5), .415, .465, pad, .016, 3)]
    for i in (-1, 1):
        parts.append(K.sweep(f'arm_{i}', K.smooth([(i*.262, .19, .50), (i*.275, .19, .60), (i*.278, .13, .645),
                (i*.278, -.10, .650), (i*.278, -.19, .625), (i*.270, -.21, .55),
                (i*.250, -.17, .4400)], 5), K.rounded_rect((-.016, -.011), (.016, .011), .004, 2), frame))
        parts.append(K.sweep(f'leg_{i}', K.smooth([(i*.215, .16, .402), (i*.215, -.14, .402), (i*.215, -.23, .375),
                (i*.215, -.245, .30), (i*.215, -.235, .10), (i*.215, -.225, .032), (i*.215, -.17, .0125),
                (i*.215, .22, .0125)], 5), K.circle(.0120, 12), chrome))
    parts.append(K.sweep('foot_bar', [(-.202, .215, .0125), (.202, .215, .0125)], K.circle(.0115, 12), chrome, (0, 0, 1)))
    for p in parts:
        p.name = f'{name}_{p.name}'
        K.move(p, (*at, ground), (0, 0, yaw))
    return parts


@K.model
def small_meeting_room(ground=-.836, light=8.):
    """Small meeting room: grey walls, a black TV, a whiteboard, dark carpet, three visitor's chairs, a red coat over one of them. x, y and z are the arm's of 11h-40m."""
    wall, white = K.material('meet_wall', (.66, .67, .66), .85), K.material('meet_white', (.86, .87, .87), .5)
    carpet, black = K.material('meet_carpet', (.120, .122, .130), .97), K.material('meet_tv', (.010, .010, .012), .12)
    base, plate = K.material('meet_base', (.045, .045, .05), .7), K.material('meet_plate', (.88, .88, .86), .4)
    dark, lamp = K.material('meet_dark', (.05, .05, .05), .6), K.material('meet_lamp', (1., .98, .95), .5, emit=light)
    g, h = ground, 1.75
    parts = [K.box('floor', (-3.6, -3.2, g-.05), (4.2, 5.2, g), carpet), K.box('ceiling', (-3.6, -3.2, h), (4.2, 5.2, h+.05), white)]
    parts += [K.box(f'lamp_{i}', (x-.30, y-.60, h-.012), (x+.30, y+.60, h-.0004),
                    lamp) for i, (x, y) in enumerate(((.55, .0), (-1.2, .0), (.55, 2.4), (-1.2, 2.4), (2.6, 3.6)))]
    # The wall with the TV: its foot runs through (1.910, 0), turned by 4.4 degrees.
    a = -4.4
    tv = [K.box('wall_tv', (0, -1.335, g+.0002), (.10, 1.37, h-.0002), wall),
          K.box('base_tv', (-.012, -1.3216, g+.0002), (-.0002, 1.37, g+.100), base, .002, 1),
          K.box('tv', (-.085, -.905, .240), (-.040, .322, .945), black, .004, 2), K.box('tv_mount', (-.0398, -.5, .40), (-.0002, 0, .80), dark),
          K.box('plate_a', (-.007, -.034, -.355), (-.0002, .038, -.240), plate, .002, 1),
          K.box('plate_b', (-.007, -.172, -.367), (-.0002, -.100, -.252), plate, .002, 1)]
    tv += [K.box(f'socket_{i}', (-.0085, -.013, z), (-.0071, .017, z+.030), K.material('meet_socket', (.70, .70, .68), .4),
                 .0004, 1) for i, z in enumerate((-.342, -.285))]
    tv.append(K.box('jack', (-.0085, -.146, -.318), (-.0071, -.126, -.298), dark, .0004, 1))
    parts += [K.move(p, (1.910, 0, 0), (0, 0, a)) for p in tv]
    # The wall with the whiteboard, square to it.
    board = [K.box('wall_board', (-4.6, -.10, g+.0002), (.10, -.0002, h-.0002), wall),
             K.box('base_board', (-4.6, 0, g+.0002), (-.0126, .012, g+.100), base, .002, 1),
             K.box('board', (-3.0, 0, .105), (-1.045, .020, 1.30), K.material('meet_board', (.82, .84, .87), .12), .003, 1),
             K.box('board_tray', (-2.7, .0202, .085), (-1.35, .070, .100), K.material('meet_alu', (.62, .63, .65), .35, .7), .003, 1),
             K.box('plate_c', (-1.815, 0, -.295), (-1.745, .007, -.180), plate, .002, 1),
             K.box('plate_d', (-1.93, 0, -.305), (-1.86, .007, -.190), plate, .002, 1)]
    parts += [K.move(p, (1.808, -1.335, 0), (0, 0, a)) for p in board]
    # Beyond the end of the TV wall: a row of white cupboards in bright light, and a passage.
    far = [K.box('cupboards', (0, 0, g+.0002), (3.2, .08, h-.0002), white), K.box('cup_base', (0, -.010, g+.0002), (3.2, -.0002, g+.10), base)]
    far += [K.box(f'gap_{i}', (x, -.0012, g+.1002), (x+.005, -.0001, h-.0004), dark) for i, x in enumerate((.55, 1.15, 1.75, 2.35))]
    parts += [K.move(p, (1.02, 3.80, 0), (0, 0, -51.6)) for p in far]
    parts += [K.box('passage', (-3.6, 5.1, g+.0002), (1.0, 5.1999, h-.0002), K.material('meet_passage', (.36, .36, .34), .9)),
              K.box('behind', (-3.7, -3.2, g+.0002), (-3.6002, 5.2, h-.0002), wall),
              K.box('right', (3.1, -.4, g+.0002), (3.2, 5.2, h-.0002), wall)]
    # Chairs, and the coat.
    parts += _chair('chair_a', (.750, .530), -69, g)+_chair('chair_b', (1.145, -.560), 174, g)+_chair('chair_c', (.470, -.450), 159, g)
    red = K.material('meet_coat', (.56, .085, .03), .95)
    loops = []
    for k, z in enumerate(np.linspace(-.42, .185, 15)):
        half = .205+.035*(1-k/14)+.008*sin(1.7*k)
        t = .030+.022*(1-k/14)
        e = .012 if k == 14 else 0
        us = np.linspace(-1, 1, 25)
        y = lambda u, s: .243+.03*(1-u*u)+.055*(z+.42-.605)*.35+s*(t-e+.012*sin(9*u+.35*k)+.006*sin(23*u-.5*k))
        loops.append([(half*u-.02, y(u, -1), z) for u in us]+[(half*u-.02, y(u, 1), z) for u in us[::-1]])
    parts.append(K.move(K.loft('coat', loops, red), (.470, -.450, 0), (0, 0, 159)))
    return parts


def _pale_birch(path):
    n = 1024
    return T._save(path, T._mix([.70, .575, .37], [.84, .735, .52], np.clip(.5*T._noise(n, n, (70, 3), 26)+.5*T._noise(n, n, (260, 7), 27), 0, 1)))


@K.model
def pale_birch_table(r=.4525, ground=-.774):
    """Round table with a pale birch top, 0.9 m wide. z = 0 is its top, the origin its middle."""
    parts = birch_round_table(r, ground)
    parts[0].data.materials[0] = K.material('meet_birch', rough=.36, image=_pale_birch(K.TEX/'meet_birch.jpg'))
    return parts


@K.model
def hand_brush(length=.290, handle=.106, grip=.0165):
    """Hand brush lying flat: a black rubber handle with an orange-lined hole, a white body that widens like a fan, stiff black bristles 146 mm wide. From the end of the handle at the origin along +x.
    grip: half the handle's width where hands take it, 71 to 99 mm from its end; its sides are flat there, as the soft rubber is between the jaws. The bristles are one stiff block."""
    rubber, white = K.material('brush_rubber', (.035, .034, .036), .75), K.material('brush_white', (.86, .87, .87), .25)
    bristle, orange = K.material('brush_bristle', (.012, .012, .014), .95), K.material('brush_orange', (.86, .27, .06), .55)

    def section(x, half, lo, hi, n=28, power=2.6):
        c, r = (lo+hi)/2, (hi-lo)/2
        return [(x, half*abs(cos(t))**(2/power)*(1 if cos(t) > 0 else -1),
                 c+r*abs(sin(t))**(2/power)*(1 if sin(t) > 0 else -1)) for t in (2*pi*(k+.5)/n for k in range(n))]
    xs = [0, .0015, .005, .010, .016]+list(np.arange(.021, handle-.002, .005))+[handle]
    width = lambda x: float(np.interp(x, [0, .0015, .005, .010, .016, .025, .040, .058, .071, .099, handle],
            [.008, .0125, .0160, .0180, .0190, .0192, .0190, .0176, grip, grip, .0178]))
    thick = lambda x: float(np.interp(x, [0, .0015, .005, .010, .020], [.004, .0065, .0088, .0100, .0108]))
    ob = K.loft('handle', [section(x, width(x), .0128-thick(x), .0128+thick(x), power=float(np.interp(x, [.045, .071], [2.6, 7.]))) for x in xs], rubber)
    egg = lambda a, b: [(.0345+x, y) for x, y in K.oval(0, 0, a, b, b, 2.8, 28)]
    K.cut(ob, K.extrude('hole', egg(.0200, .0120), -.01, .04, orange))
    ring = K.extrude('ring', egg(.0199, .0119), .0032, .0236, orange, .0006, 1)
    K.cut(ring, K.extrude('ring_hole', egg(.0165, .0085), -.01, .04, orange))
    body = [(handle+.0002, .0172, .0024, .0232), (handle+.006, .0190, .0022, .0236), (handle+.020, .0260, .0016, .0240),
            (handle+.040, .0400, .0010, .0236), (handle+.062, .0560, .0006, .0226), (handle+.085, .0690, .0003, .0214),
            (handle+.103, .0750, .0002, .0204), (handle+.116, .0755, .0002, .0196), (handle+.124, .0735, .0010, .0186)]
    fan = K.loft('fan', [section(x, w, lo, hi, 40, 3.2) for x, w, lo, hi in body], white)
    x0 = handle+.1242
    tuft = K.loft('bristles', [[(x, y, lo) for y in np.linspace(-half, half, 13)]+[(x, y, hi) for y in np.linspace(half,
                                 -half, 13)] for x, half, lo, hi in ((x0, .0700, .0022, .0172), (x0+.02, .0712, .0012,
                                 .0160), (length-.004, .0726, .0004, .0130), (length, .0728, .0004, .0115))], bristle)
    return [ob, ring, fan, tuft]


@K.model
def foam_clump(seed=0, n=9, wide=.034):
    """Pieces of white packing foam that stick together in a flat clump, each 15 to 27 mm long. The clump's middle is the origin, it stands on z = 0."""
    q, foam = np.random.default_rng(seed), K.material('foam_white', (.95, .95, .94), .9)
    parts, at = [], []
    for i in range(n):
        for _ in range(400):
            top = i >= n-2
            p = q.uniform(-wide, wide, 2)*(.35 if top else 1)
            if np.hypot(*p) < wide and (top or all(.0125 < np.hypot(*(p-o)) for o in at)) and (top or i == 0 or min(np.hypot(*(p-o)) for o in at) < .0185):
                break
        a, b, c = q.uniform(.0075, .0125), q.uniform(.0060, .0085), q.uniform(.0055, .0075)
        z = 1.75*c+.0055 if top else c
        at.append(p)
        e = K.circle(1., 10)
        loops = []
        for x, s in ((-1, .72), (-.82, .95), (-.3, 1.), (.3, .97), (.82, .95), (1, .70)):
            w = q.uniform(.92, 1.06)
            loops.append([(a*x, b*s*w*np.sign(u)*abs(u)**.8, max(-c, c*s*np.sign(v)*abs(v)**.7)) for u, v in e])
        parts.append(K.move(K.loft(f'foam_{i}', loops, foam), (*p, z+.0001*i if top else z), (0, q.uniform(-25, 25) if top else 0, q.uniform(0, 180))))
    return parts


@K.model
def blue_pen(length=.142):
    """Blue ballpoint pen with a grey grip and a clip, lying along x, its tip towards -x, on z = 0."""
    blue, dark = K.material('pen_blue_birch', (.03, .17, .50), .35), K.material('pen_grip_birch', (.05, .07, .12), .6)
    steel = K.material('pen_steel', (.6, .6, .6), .3, .8)
    a, r = -length/2, .0054
    ob = K.revolve('pen', [(0, a), (.0010, a), (.0022, a+.010),
                           (r, a+.022)]+[(r, a+z) for z in (.035, .050, .056, .080, .110)]+[(r-.0004, -a-.012),
                           (.0032, -a-.011), (.0030, -a), (0, -a)], blue, 24)
    K.paint(ob, dark, lambda c, n: a+.022 < c.z < a+.056)
    K.paint(ob, steel, lambda c, n: c.z < a+.010)
    return [K.move(ob, (0, 0, r), (0, 90, 0)), K.box('clip', (length/2-.050, -.002, 2*r+.0004), (length/2-.012, .002, 2*r+.0018), blue, .0005, 1)]
