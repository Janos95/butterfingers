"""The white kitchen of DROID's IPRL recordings w026bb9b (2023-09-22): counter run, dishwasher, stove, the bin beside it. Sizes from both room cameras; the sims say which frame."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.doors import _maple as _grain


def _shaker(name, y0, y1, z0, z1, mat, x=.020, frame=.055):
    """A shaker front: a board with a frame on it. It looks towards -x, x is the face of the frame."""
    parts = [K.box(name, (x+.007, y0, z0), (x+.020, y1, z1), mat, .001, 1)]
    if z1-z0 > .25:
        q = x+.0068
        parts += [K.box(f'{name}_a', (x, y0, z0), (q, y0+frame, z1), mat, .001, 1), K.box(f'{name}_b', (x, y1-frame, z0), (q, y1, z1), mat, .001, 1),
                  K.box(f'{name}_c', (x, y0+frame+.0003, z0), (q, y1-frame-.0003, z0+frame), mat, .001, 1),
                  K.box(f'{name}_d', (x, y0+frame+.0003, z1-frame), (q, y1-frame-.0003, z1), mat, .001, 1)]
    else:
        parts += [K.box(f'{name}_a', (x, y0, z0), (x+.0068, y1, z1), mat, .001, 1)]
    return parts


def _pull(name, x, a, b, c, mat, up=False, out=.030, r=.0060):
    """Steel bar handle on two posts, 10 mm between its points."""
    p = (lambda t: (x-out, c, t)) if up else (lambda t: (x-out, t, c))
    parts = [K.sweep(name, [p(t) for t in np.linspace(a, b, max(2, round((b-a)/.010)+1))], K.circle(r, 14), mat, (1, 0, 0))]
    for i, t in enumerate((a+.17*(b-a), b-.17*(b-a))):
        q = p(t)
        parts.append(K.sweep(f'{name}_post{i}', [(x-out+r+.0003, *q[1:]), (x-.0003, *q[1:])], K.circle(.0040, 10), mat, (0, 0, 1)))
    return parts


@K.model
def brown_white_kitchen(ground=-.905, h=1.60, sink=(.146, .520, -.985, -1.740), washer='shut', behind=.640, splash=.100, things=True, leg=None):
    """Brown quartz counter on white shaker cabinets, steel dishwasher, black stove on the left, sink, wall cabinets; wooden floor, a wall with a window behind the stove.
    x points into the counter, its front edge is x = 0; y = 0 its end at the stove, the run goes on towards -y; z = 0 is its top. sink: x from, to, y from, to.
    behind: x of the wall behind it, splash: height of the stone on it. things=False: none of the things at the sink.
    leg: y of the inner corner where the counter turns towards -x.
    washer 'open': its door lies open, a hollow behind it; the pulled-out basket is a thing of its own (washer_rack)."""
    stone = K.material('brown_quartz', (.235, .185, .140), .28)
    white, steel = K.material('shaker_white', (.80, .80, .79), .45), K.material('bar_steel', (.62, .62, .60), .30, .85)
    door, dark = K.material('dishwasher_steel', (.36, .34, .33), .34, .80), K.material('toe_dark', (.05, .045, .04), .8)
    black, glass = K.material('stove_black', (.020, .020, .022), .22), K.material('oven_glass', (.05, .05, .055), .10)
    wall, coil = K.material('white_wall_flat', (.64, .62, .57), .9), K.material('coil_black', (.05, .05, .05), .55)
    wood = K.material('floor_walnut', rough=.45, image=_grain(K.TEX/'floor_walnut_flat.jpg', (108, 76, 48), (13, 11, 8)))
    lamp, clear = K.material('kitchen_lamp', (1., .95, .86), .5, emit=11.), K.material('jug_grey', (.16, .17, .18), .2)
    wx, end, under, far = behind, -3.30, -.0385, 2.20
    u0, u1, w0, w1 = sink
    parts = [K.box('top_front', (0, end, under), (u0-.006, 0, 0), stone, .003, 2),
             K.box('top_back', (u1+.005, end, under), (wx-.0005, 0, 0), stone),
             K.box('top_left', (u0-.0057, w0+.005, under), (u1+.0047, 0, 0), stone),
             K.box('top_right', (u0-.0057, end, under), (u1+.0047, w1-.005, 0), stone),
             K.box('splash', (wx-.020, end, .0003), (wx-.0005, 0, splash), stone, .002, 1)]
    parts += [K.box('basin_floor', (u0, w1, -.200), (u1, w0, -.195), steel),
              K.box('basin_a', (u0-.0055, w1-.0047, -.200), (u0-.0003, w0+.0047, -.002), steel),
              K.box('basin_b', (u1+.0003, w1-.0047, -.200), (u1+.0045, w0+.0047, -.002), steel),
              K.box('basin_c', (u0, w0+.0003, -.1947), (u1, w0+.0047, -.002), steel), K.box('basin_d', (u0, w1-.0047, -.1947), (u1, w1-.0003, -.002), steel)]
    foot = ground+.105
    parts += [K.box('body_1', (.0405, -.3075, foot), (wx-.001, -.002, under-.0003), white),
              K.box('body_2', (.0405, end, foot), (wx-.001, -.931, -.2005), white),
              K.box('body_front', (.0405, end, -.2002), (u0-.006, -.931, under-.0003), white),
              K.box('toe', (.090, end, ground), (wx-.001, -.002, foot-.0003), dark)]
    parts += _shaker('front_1', -.3055, -.004, -.205, -.043, white)+_shaker('door_1', -.3055, -.004, foot+.004, -.209,
                     white)+_shaker('false', -1.757, -.933, -.205, -.043, white)
    parts += _shaker('door_2', -1.3435, -.933, foot+.004, -.209, white)+_shaker('door_3', -1.757, -1.3465, foot+.004, -.209, white)
    for i, (a, b) in enumerate(((-.205, -.043), (-.500, -.209), (foot+.004, -.504))):
        for k, (u, w) in enumerate(((-2.21, -1.760), (-2.66, -2.214), (end+.01, -2.664))):
            parts += _shaker(f'drawer_{i}{k}', u, w, a, b, white)+_pull(f'bar_{i}{k}', .020, (u+w)/2-.07, (u+w)/2+.07, b-.080, steel)
    parts += _pull('bar_1', .020, -.220, -.0930, -.1225, steel)+_pull('bar_d1', .020, -.420, -.265, -.040, steel,
                   True)+_pull('bar_d2', .020, -.420, -.265, -1.315, steel, True)+_pull('bar_d3', .020, -.420, -.265,
                   -1.375, steel, True)
    # Dishwasher, shut: steel door with a bowed bar.
    if washer == 'shut':
        parts += [K.box('washer', (.0305, -.924, foot), (wx-.001, -.314, under-.0006), dark),
                  K.box('washer_door', (.004, -.922, foot+.010), (.0300, -.316, under-.012), door, .004, 2),
                  K.sweep('washer_bar', [(.0037, -.880, -.110), (-.022, -.862, -.108)]+[(-.030-.012*(1-u*u), -.619+.215*u,
                                          -.108) for u in np.linspace(-1, 1, 11)]+[(-.022, -.376, -.108), (.0037, -.358,
                                          -.110)], K.circle(.0105, 12), steel, (0, 0, 1))]
    else:
        inner, y0, y1, low = K.material('washer_inner', (.42, .43, .42), .35, .6), -.924, -.314, foot+.012
        parts += [K.box('tub_top', (.0305, y0, under-.024), (wx-.001, y1, under-.0006), dark),
                  K.box('tub_back', (wx-.020, y0, low+.0203), (wx-.001, y1, under-.0243), dark),
                  K.box('tub_floor', (.0305, y0, foot), (wx-.001, y1, low+.020), dark),
                  K.box('tub_a', (.0305, y0, low+.0203), (wx-.0203, y0+.024, under-.0243), inner, .002, 1),
                  K.box('tub_b', (.0305, y1-.024, low+.0203), (wx-.0203, y1, under-.0243), inner, .002, 1)]
        parts += [K.box('open_door', (-.620, y0+.004, low-.030), (.020, y1-.004, low), door, .004, 2),
                  K.box('open_door_in', (-.600, y0+.030, low+.0003), (.010, y1-.030, low+.018), inner, .006, 2)]
    # Stove.
    s0, s1 = .006, .766
    parts += [K.box('stove', (.012, s0, ground+.03), (wx-.004, s1, -.006), black, .004, 2),
              K.box('stove_top', (-.012, s0, -.0055), (wx-.004, s1, .006), black, .003, 2),
              K.box('stove_back', (wx-.095, s0, .0063), (wx-.004, s1, .215), black, .010, 2),
              K.box('oven_door', (-.018, s0+.004, ground+.24), (.0117, s1-.004, -.085), black, .006, 2),
              K.box('oven_window', (-.0215, s0+.12, ground+.34), (-.0183, s1-.12, -.24), glass),
              K.box('oven_drawer', (-.018, s0+.004, ground+.045), (.0117, s1-.004, ground+.232), black, .006, 2),
              K.sweep('oven_bar', [(-.0183, s0+.05, -.130), (-.050, s0+.06, -.128), (-.055, s0+.10, -.128),
                                   (-.055, s1-.10, -.128), (-.050, s1-.06, -.128), (-.0183, s1-.05, -.130)], K.circle(.011,
                                   12), steel, (0, 0, 1)),
              K.box('clock', (wx-.0965, s0+.30, .095), (wx-.0953, s1-.30, .165), glass)]
    for i, (x, y, q) in enumerate(((.17, s0+.18, .100), (.17, s1-.19, .075), (.42, s0+.18, .075), (.42, s1-.19, .100))):
        for k in range(4):
            u = q*(1-.24*k)
            ring = K.cut(K.revolve(f'coil_{i}{k}', [(0, 0), (u, 0), (u, .008), (0, .008)], coil, 40),
                         K.revolve(f'coil_h{i}{k}', [(0, -.01), (u-.011, -.01), (u-.011, .02), (0, .02)], coil, 40))
            parts.append(K.move(ring, (x, y, .0063)))
    parts += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.022, 0), (.018, .020), (0, .020)], black, 20), (wx-.0953, y, .130),
                     (0, -90, 0)) for i, y in enumerate((s0+.07, s0+.17, s1-.17, s1-.07))]
    # What stands on the counter: garlic, a black pan, two water jugs, soap, tap, a dish rack, a toaster oven.
    garlic = K.revolve('garlic', [(0, 0), (.012, .001), (.021, .010), (.019, .020), (.008, .028), (.004, .038), (0, .038)],
                       K.material('garlic', (.84, .76, .66), .7), 20)
    parts += [K.move(garlic, (.172, -.132, .0003))]*(washer == 'shut')+[K.move(K.revolve('pan',
                              [(0, 0), (.085, 0), (.110, .040), (.106, .040), (.083, .004), (0, .004)], black, 32), (.480,
                              -.120, .0003))]
    if things:
        parts += [K.box(f'jug_{i}', (.455, y-.055, .0003), (.605, y+.055, .245), clear, .020, 3) for i, y in enumerate((-.600, -.760))]
        parts += [K.move(K.revolve(f'soap_{i}', [(0, 0), (.028, 0), (.028, .10), (.010, .12), (.010, .15), (0, .15)], clear, 20),
                         (.575, y, .0003)) for i, y in enumerate((-.95, -1.03))]
        parts += [K.sweep('tap',
                          K.smooth([(.575, -1.342, .0003), (.575, -1.342, .10), (.545, -1.342, .165), (.470, -1.342, .180), (.420, -1.342, .150)], 4),
                          K.circle(.013, 12), steel, (0, 1, 0)),
                  K.box('dish_tray', (.250, -2.200, .0003), (.560, -1.850, .040), black, .008, 2),
                  K.box('toaster', (.200, -3.150, .0003), (.590, -2.750, .250), door, .010, 2),
                  K.box('toaster_glass', (.1965, -3.100, .050), (.1997, -2.860, .200), glass)]
    if leg:
        parts += [K.box('leg_top', (-1.75, end, under), (-.0003, leg, 0), stone, .003, 2),
                  K.box('leg_splash', (-1.75, end, .0003), (wx-.0205, end+.020, splash), stone, .002, 1),
                  K.box('leg_body', (-1.74, end, foot), (-.0003, leg-.040, under-.0003), white),
                  K.box('leg_oven', (-1.10, leg-.0397, foot+.02), (-.42, leg-.012, under-.010), black, .004, 2)]
        parts += [K.move(q, (-.0003, leg, 0), (0, 0, -90)) for q in _shaker('leg_door', -.400, -.012, foot+.004, -.043, white)]
    # Wall cabinets, walls, window, floor, lamps.
    up = .425
    for i, (a, b) in enumerate(((-.42, -.042), (-.80, -.424), (-2.18, -1.80), (-2.56, -2.184), (-2.94, -2.564), (-3.29, -2.944))):
        parts += [K.box(f'wall_cab_{i}', (.3105, a, up), (wx-.0005, b, h-.0005), white)]+[K.move(q,
                        (.270, 0, 0)) for q in _shaker(f'wall_door_{i}', a+.002, b-.002, up+.003, h-.006, white)]
    back = -2.6
    parts += [K.box('hood', (.180, s0, up+.02), (wx-.0005, s1, up+.13), black, .006, 2),
              K.box('hood_cab', (.3105, s0, up+.1303), (wx-.0005, s1, h-.0005), white),
              K.box('wall_x', (wx, end-.4, ground), (wx+.10, far, h), wall),
              K.box('wall_y', (back, far, ground), (wx, far+.10, h), wall),
              K.box('wall_end', (back, end-.5, ground), (wx, end-.4005, h), wall),
              K.box('wall_back', (back-.1, end-.4, ground), (back, far, h), wall),
              K.slab('floor', (back-.1, end-.5, ground-.06), (wx+.1, far+.1, ground-.0005), wood, 1.1, 0),
              K.box('ceiling', (back-.1, end-.5, h), (wx+.1, far+.1, h+.06), wall),
              K.box('skirting', (back+.001, far-.014, ground), (wx-.001, far-.0005, ground+.10), white, .002, 1),
              K.box('blinds', (-1.75, far-.030, .02), (-.62, far-.0147, 1.10), white, .002, 1),
              K.box('chest', (-1.10, far-.50, ground), (-.66, far-.04, -.18), white, .003, 1)]
    parts += [K.box(f'chest_gap_{i}', (-1.08, far-.5030, ground+.02+.138*i), (-.68, far-.5003, ground+.024+.138*i), dark) for i in range(1, 5)]
    parts += [K.box(f'lamp_{i}', (x-.28, y-.28, h-.030), (x+.28, y+.28, h-.0008), lamp) for i, (x, y) in enumerate(((-.55, .35), (-.55, -1.1), (-1.7, -.2)))]
    return K.cut_up(parts)


def _loop(x0, x1, b, r, z, n=9):
    """Points of a rounded rectangle at one height."""
    p = []
    for cx, cy, s in ((x1-r, b-r, 0), (x0+r, b-r, 90), (x0+r, -b+r, 180), (x1-r, -b+r, 270)):
        p += [(cx+r*cos(t), cy+r*sin(t), z) for t in np.radians(np.linspace(s, s+90, n))]
    return p


@K.model
def open_kitchen():
    """brown_white_kitchen as in the recordings of 17h40 to 18h32: the dishwasher stands open."""
    return brown_white_kitchen(sink=(.100, .444, -1.015, -1.700), washer='open')


RACK = dict(pitch=.0415, first=.0146, floor=-.318, rim=-.142, back=.060, front=-.432, left=-.380, right=-.888)
_WAVE = [(-.403, -.326), (-.430, -.326), (-.442, -.3165), (-.471, -.3100), (-.487, -.3075), (-.4965, -.3230),
         (-.527, -.3240), (-.5555, -.3155), (-.5795, -.3095), (-.5895, -.3165), (-.598, -.3120), (-.639, -.2985),
         (-.660, -.2930),
         (-.677, -.3190), (-.694, -.3180), (-.7527, -.3175), (-.7675, -.3170), (-.777, -.3165), (-.785, -.3020),
         (-.802, -.3045), (-.837, -.3110), (-.850, -.3180), (-.866, -.3180)]


def _line(points, step=.010):
    """The same line with a point every ~10 mm: long wires need them, or things sink in between their ends."""
    out = [np.array(points[0], float)]
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.array(a, float), np.array(b, float)
        n = max(1, round(np.linalg.norm(b-a)/step))
        out += [a+(b-a)*k/n for k in range(1, n+1)]
    return [tuple(p) for p in out]


def _bend(points, r=.010):
    """Cut the corners of a line: a wire is bent, not broken."""
    P = [np.array(p, float) for p in points]
    out = [P[0]]
    for a, b, c in zip(P[:-2], P[1:-1], P[2:]):
        u, v = a-b, c-b
        q = min(r, .4*np.linalg.norm(u), .4*np.linalg.norm(v))
        out += [b+u/np.linalg.norm(u)*q, b+.25*(u/np.linalg.norm(u)+v/np.linalg.norm(v))*q, b+v/np.linalg.norm(v)*q]
    return [tuple(p) for p in out+[P[-1]]]


@K.model
def washer_rack(deep=0., shelf=0., lean=0.):
    """Upper basket of a dishwasher, pulled out: wires every 41 mm, four rows of tines, sloping shelves for cups between them. In the frame of brown_white_kitchen (x into the counter, z = 0 its top).
    Wires measured to 3 mm from resting frames of the wrist camera and room camera 1; the height of the floor only to 10 mm. deep: how much lower the lane of the plates and the foot of the shelf beside it lie; shelf: how much higher the sloping shelf before it; lean: degrees that the tines beside the plates lean to the front, as the plates do."""
    q = RACK
    wire = K.material('rack_steel', (.60, .61, .60), .32, .75)
    grey, black = K.material('rack_grey', (.30, .31, .31), .5), K.material('rack_wheel', (.035, .035, .04), .5)
    ring, thick, thin = K.circle(.0017, 8), K.circle(.0026, 10), K.circle(.0019, 8)
    x0, x1, y0, y1, top, low = q['front'], q['back'], q['left'], q['right'], q['rim'], q['floor']
    # Wires across, up the sides to the rim.
    wavy = [(y, z-deep*(-.770 < y < -.630)+shelf*(-.661 < y < -.597)) for y, z in _WAVE]
    parts, xs = [], [q['first']-q['pitch']*k for k in range(11)]
    for i, x in enumerate(xs):
        side = [(x, y0, top-.0044), (x, y0+.0005, -.262)], [(x, y1-.0005, -.262), (x, y1, top-.0044)]
        parts.append(K.sweep(f'across_{i}', _line(_bend(side[0]+[(x, y, z) for y, z in wavy]+side[1], .006), .012), ring, wire, (1, 0, 0)))
    # Wires along, under them, up the front and the back.
    along = [-.420, -.471, -.5005, -.527, -.5555, -.5795, -.5885, -.639, -.6775, -.694, -.7527, -.7675, -.8023, -.8532]
    wave = np.array(wavy)[::-1]
    for i, y in enumerate(along):
        z = float(np.interp(y, wave[:, 0], wave[:, 1]))-.0033
        parts.append(K.sweep(f'along_{i}', _line(_bend([(x1+.0044, y, top-.020), (x1+.0044, y, z), (x0+.030, y, z),
                (x0-.0044, y, z+.055), (x0-.0044, y, top-.020)], .012), .012), ring, wire, (0, 1, 0)))
    # Rim and two more rings outside.
    for i, (z, r, d) in enumerate(((top, thick, 0.), (top-.034, thin, .0040), (top-.072, thin, .0040))):
        c = .030
        loop = [(x1+d, y0-c, z), (x1+d, y1+c, z), (x1-c, y1-d, z), (x0+c, y1-d, z), (x0-d, y1+c, z), (x0-d, y0-c, z), (x0+c, y0+d, z), (x1-c, y0+d, z)]
        if i:
            loop = [(x+(np.sign(x-(x0+x1)/2)*.0045), y+(np.sign(y-(y0+y1)/2)*.0005), z) for x, y, z in loop]
        parts.append(K.sweep(f'ring_{i}', _line(loop+[tuple(np.array(loop[0])+(np.array(loop[-1])-np.array(loop[0]))*.02)], .015), r, wire, (0, 0, 1)))
    # Tines stand on the long wires, in the middle between the wires across; a round tip.
    for n, y, dx in (('a', -.5005, 0.), ('b', -.5885, 0.), ('c', -.6775, 0.), ('d', -.7675, 0.)):
        z = float(np.interp(y, wave[:, 0], wave[:, 1]))-.0033
        long = .0838+deep*(n in 'cd')+.026*(n == 'b')                                       # the tips of row b: z = -.210, seen by the wrist camera of 18h32 in four frames
        for k in range(10):
            x = q['first']-q['pitch']*(k+.5)+dx
            parts.append(K.move(K.revolve(f'tine_{n}{k}',
                                          [(0, 0)]+[(.00185, .0001+t) for t in np.linspace(0, long-.0023, 9)]+[(.0013, long-.0006), (0, long)],
                                          wire, 8), (x, y, z), (0, -lean*(n in 'cd'), 0)))
    # Slides on both sides with their wheels.
    for i, (y, s) in enumerate(((y0, 1), (y1, -1))):
        parts += [K.box(f'slide_{i}', (-.150, y+s*.0025-(s < 0)*.008, -.225), (.300, y+s*.0025+(s > 0)*.008, -.195), wire, .002, 1),
                  K.box(f'carrier_{i}', (-.202, y-(s < 0)*.036+(s > 0)*.008, -.262), (-.1505, y+(s > 0)*.036-(s < 0)*.008, -.160), black, .006, 2)]
    # Lower basket, plain: only to be seen through the upper one.
    z = -.735
    for i, y in enumerate(np.linspace(-.870, -.370, 11)):
        parts.append(K.sweep(f'low_along_{i}', _line([(-.300, y, z), (.330, y, z)], .09), K.circle(.0022, 6), wire, (0, 0, 1)))
    for i, x in enumerate(np.linspace(-.300, .330, 13)):
        parts.append(K.sweep(f'low_across_{i}',
                             _line([(x, -.375, z+.110), (x, -.365, z+.005), (x, -.875, z+.005), (x, -.865, z+.110)], .09),
                             K.circle(.0022, 6), wire, (1, 0, 0)))
    parts += [K.box('cutlery', (-.220, -.862, z+.0085), (-.060, -.790, z+.130), grey, .006, 2)]
    pot = K.revolve('pot', [(0, .002), (.110, .002), (.112, .100), (.109, .100), (.107, .005), (0, .005)],
                    K.material('pot_steel', (.62, .60, .55), .22, .85), 40)
    return K.cut_up(parts+[K.move(pot, (.040, -.560, z+.008))])


@K.model
def white_kitchen_mug(r=.041, height=.096, wall=.0038, reach=.037, strap=.0150, thick=.0085, high=.078, low=.022):
    """White straight mug, upside down as it stands in a dishwasher: its rim on z = 0, the handle towards +x."""
    white = K.material('mug_white_flat', (.86, .86, .85), .22)
    mug = K.revolve('white_mug', [(0, .0030), (r-.011, .0030), (r-.009, 0), (r-.0045, 0), (r-.0010, .0030),
                                  (r, .0075)]+[(r, z) for z in np.linspace(.018, height-.0095, 8)]+[(r, height-.0016),
                                  (r-.0012, height), (r-wall+.0012, height), (r-wall, height-.0016), (r-wall, .012),
                                  (r-wall-.005, .0070), (0, .0066)], white, 72)
    m, e = (high+low)/2, r+reach-thick/2
    line = K.smooth([(r-.0020, 0, high), (r+.012, 0, high+.0010), (e-.006, 0, high-.007), (e, 0, high-.021),
                     (e-.0005, 0, m), (e-.005, 0, low+.015), (e-.016, 0, low+.0035), (r+.008, 0, low-.001),
                     (r-.0020, 0, low-.002)], 4)
    ring = [(strap/2*abs(cos(a))**.7*(1 if cos(a) > 0 else -1), thick/2*abs(sin(a))**.9*(1 if sin(a) > 0 else -1)) for a in (2*pi*k/16 for k in range(16))]
    ob = K.join(mug, K.sweep('strap', line, ring, white, up=(0, 1, 0)))
    return [K.move(ob, (0, 0, height), (180, 0, 0))]


@K.model
def white_rim_plate(r=.102, height=.0185, flat=.069, foot=.067, t=.0055):
    """White plate with a flat middle and a wide rim. Its height is from the outline of the plate hanging in the hand, seen edge-on (17 to 19 mm; standing in the basket the same); steep at first, then 17 degrees, as the jaws hold the rim; its edge 5 mm (three pixels
    in room camera 2); 10.6 mm thick where the jaws reach over the step onto the flat middle. Below, it stands on a ring as wide as the flat middle (seen from below by room camera 1)."""
    white = K.material('plate_white_flat', (.86, .86, .85), .20)
    m = height-.0075                                                                         # where the rim begins
    top = [(0, .0050), (flat-.001, .0050), (flat+.0010, .0060), (flat+.0035, m-.0022), (flat+.0060, m-.0008),
           (flat+.0095, m), (r-.0035, height-.0010), (r-.0018, height)]
    low = [(r-.0004, height-.0010), (r, height-.0026), (r-.0030, height-.0060), (flat+.0110, m-.0048),
           (flat+.0080, m-.0060), (flat+.0050, .0030), (flat+.0010, .0012), (foot+.0015, 0), (foot-.003, 0),
           (foot-.0045, .0010), (0, .0012)]
    line = _line([(q[0], 0, q[1]) for q in top[6:]+low[:5]], .0045)                          # points every 4.5 mm where the jaws hold it
    line = top[:6]+[(q[0], q[2]) for q in line]+low[5:]
    return [K.revolve('rim_plate', line, white, 144)]


@K.model
def clear_jar(r=.040, neck=.030, height=.130):
    """Preserving jar of clear glass, upside down on its mouth."""
    glass = K.material('jar_glass', (.50, .53, .51), .05)
    return [K.revolve('jar', [(0, height-.030), (r-.010, height-.032), (r-.0055, height-.040), (r-.0055, .044),
                              (neck-.0040, .024), (neck-.0040, .001), (neck-.003, 0), (neck-.001, 0), (neck, .001),
                              (neck, .022), (r-.002, .040), (r, .048), (r, height-.008), (r-.005, height-.001),
                              (r-.010, height), (0, height-.004)], glass, 40)]


def _oval(c, a, b, n=40):
    """A level ellipse around c: half axes a along x, b along y."""
    return [(c[0]+a*cos(t), c[1]+b*sin(t), c[2]) for t in (2*pi*k/n for k in range(n))]


def _hose(name, line, sizes, mat, n=32):
    """An oval tube along points in the plane y = const: half width sizes[i][0] along y, half thickness sizes[i][1] across it."""
    p, loops = np.array(line, float), []
    for i, (c, (a, b)) in enumerate(zip(p, sizes)):
        d = p[min(i+1, len(p)-1)]-p[max(i-1, 0)]
        side = np.cross([0, 1., 0], d/np.linalg.norm(d))
        side /= np.linalg.norm(side)
        loops.append([tuple(c+np.array([0, a*cos(t), 0])+side*b*sin(t)) for t in (2*pi*k/n for k in range(n))])
    return K.loft(name, loops, mat)


@K.model
def white_lever_tap(open_=18.9, stop=39.5):
    """Brushed steel sink tap: a foot with a flat arched spout towards -x and a lever like a skittle on top that turns about y. z = 0 is the counter, the origin under the lever's axis, which is 140 mm up.
    lever: degrees from upright towards the spout; it starts `open_` (water on), its end stop at `stop` is shut."""
    steel, dark = K.material('tap_steel_flat', (.44, .41, .37), .30, .85), K.material('tap_dark_flat', (.05, .05, .05), .5)
    pin = .1400
    # Foot: round below, slimmer in the middle, a socket for the lever on top.
    foot = K.loft('foot', [_oval((x, 0, z), a, b) for z, x, a, b in ((0, -.004, .029, .030), (.010, -.004, .029, .030),
                                 (.012, -.004, .0275, .0285), (.040, -.004, .0265, .0265), (.080, -.002, .0275, .0270),
                                 (.120, 0, .0300, .0295),
                                                                   (pin-.0070, 0, .0312, .0312))], steel)
    foot = K.cut(foot, K.revolve('socket',
                                 [(0, pin-.0300)]+[(.0300*sin(t), pin-.0300*cos(t)) for t in np.linspace(.12, pi/2, 12)]+[(.0300, pin+.02), (0, pin+.02)],
                                 steel, 40))
    spout = K.smooth([(-.012, 0, .030), (-.024, 0, .075), (-.046, 0, .113), (-.078, 0, .148), (-.110, 0, .168),
                      (-.145, 0, .177), (-.180, 0, .171), (-.208, 0, .155), (-.219, 0, .138)], 4)
    u = np.linspace(0, 1, len(spout))
    spout = _hose('spout', spout,
                  [(np.interp(w, (0, .35, .6, 1), (.020, .021, .023, .0275)), np.interp(w, (0, .35, .6, 1), (.014, .0145, .0145, .0165))) for w in u],
                  steel)
    parts = [foot, spout, K.move(K.revolve('strainer', [(0, 0), (.0105, 0), (.0105, .008), (0, .008)], dark, 20), (-.2195, 0, .1285), (0, 14, 0))]
    # Lever, upright, its axis at the origin: a ball in the socket, a belly, a neck, a knob; rows of points every 4 mm.
    shape = ((-.0285, .0040), (-.0275, .0085), (-.0240, .0155), (-.0180, .0222), (-.0100, .0267), (0, .0285),
             (.0090, .0295), (.0200, .0290), (.0320, .0250), (.0440, .0190), (.0560, .0135), (.0660, .0108), (.0750, .0108),
             (.0870, .0124),
             (.0980, .0142), (.1070, .0150), (.1140, .0146), (.1185, .0122), (.1210, .0080), (.1218, .0030))
    z = np.r_[np.linspace(-.0285, 0, 9), np.arange(.004, .1185, .004), .1185, .1200, .1210, .1218]
    r = np.interp(z, *np.array(shape).T)
    lever = K.loft('lever', [_oval((0, 0, a), b, b*np.interp(a, (0, .01, .05, .07), (1, 1.12, 1.12, 1)), 36) for a, b in zip(z, r)], steel)
    lever = K.gather('lever', [lever])
    lever.location = (0, 0, pin)
    return parts+[lever], dict(lever=dict(joint='hinge', axis=[0., -1., 0.], limits=[radians(10), radians(stop)], q0=radians(open_)))


@K.model
def tap_kitchen():
    """brown_white_kitchen as in the recordings of 19h: what stands around the tap (white_lever_tap, a thing of its own) and in the sink."""
    parts = brown_white_kitchen(sink=(.097, .470, -.925, -1.635), behind=.620, splash=.115, things=False)
    white, glass = K.material('sink_white', (.84, .84, .82), .3), K.material('pump_glass', (.20, .20, .22), .1)
    green = K.material('pump_green', (.02, .16, .11), .15)
    black, steel = K.material('lid_black', (.02, .02, .02), .4), K.material('shaker_steel', (.55, .53, .50), .3, .8)
    beige = K.material('bowl_beige', (.60, .55, .44), .4)
    blue, straw = K.material('sponge_blue', (.10, .17, .42), .9), K.material('brush_straw', (.72, .64, .42), .9)
    plastic = K.material('shaker_clear', (.42, .42, .40), .15)
    low = -.1947
    for i, (x, y, m) in enumerate(((.566, -1.167, green), (.560, -1.045, glass))):
        parts += [K.move(K.revolve(f'pump_{i}', [(0, 0), (.027, 0), (.028, .003), (.028, .085), (.024, .0935), (0, .0935)], m, 28), (x, y, .0003)),
                  K.move(K.revolve(f'pump_lid_{i}',
                                   [(0, 0), (.027, 0), (.028, .002), (.028, .012), (.009, .014), (.009, .034), (.011, .035), (.011, .046), (0, .046)],
                                   white, 28), (x, y, .0942)),
                  K.box(f'pump_tip_{i}', (x-.005, y+.0113, .1300), (x+.005, y+.036, .1390), white, .002, 1)]
    parts += [K.move(K.revolve('salt', [(0, 0), (.020, 0), (.020, .058), (0, .058)], steel, 24), (.562, -1.106, .0003)),
              K.move(K.revolve('salt_top', [(0, 0), (.0205, 0), (.0205, .009), (.018, .012), (0, .012)], white, 24), (.562, -1.106, .0587))]
    # A beige bowl with a sponge and a dish brush.
    bowl = lambda n, r, h, foot, m: K.revolve(n,
            [(0, 0), (foot, 0), (r*.80, h*.42), (r, h), (r-.004, h), (r*.80-.004, h*.42+.003), (foot-.002, .005), (0, .005)],
            m, 40)
    parts += [K.move(bowl('brush_bowl', .073, .056, .036, beige), (.520, -1.585, .0003)),
              K.move(K.box('sponge', (-.045, -.030, 0), (.045, .030, .028), blue, .006, 2), (.525, -1.612, .0360), (18, 8, 12)),
              K.move(K.revolve('bristles', [(0, 0), (.020, 0), (.027, .022), (0, .022)], straw, 24), (.500, -1.560, .046), (0, 165, 0)),
              K.move(K.revolve('brush_head', [(0, 0), (.026, 0), (.022, .012), (0, .014)], white, 24), (.500, -1.560, .0465)),
              K.sweep('brush_grip',
                      K.smooth([(.508, -1.548, .057), (.530, -1.515, .070), (.548, -1.485, .066), (.560, -1.462, .058)], 4),
                      [(.009*cos(t), .005*sin(t)) for t in (2*pi*k/12 for k in range(12))], white, (0, 0, 1))]
    # In the sink: a bowl, a mug, two mixing cups with black lids.
    parts += [K.move(bowl('sink_bowl', .076, .070, .034, white), (.376, -1.188,
                          low)), K.move(K.cut(K.revolve('sink_mug', [(0, 0), (.036, 0), (.041, .006), (.041, .095), (0, .095)], white, 32),
                          K.revolve('sink_mug_h', [(0, .006), (.037, .006), (.037, .12), (0, .12)], white, 32)), (.300,
                          -1.370, low))]
    for i, (x, y) in enumerate(((.265, -1.492), (.378, -1.502))):
        parts += [K.move(K.revolve(f'mixer_{i}', [(0, 0), (.034, 0), (.042, .175), (0, .175)], plastic, 32), (x, y, low)),
                  K.move(K.revolve(f'mixer_lid_{i}', [(0, 0), (.046, 0), (.046, .022), (.040, .028), (0, .028)], black, 32), (x, y, low+.1753)),
                  K.box(f'mixer_tab_{i}', (x+.020, y+.030, low+.2036), (x+.036, y+.060, low+.215), black, .003, 1)]
    # The dish rack.
    x0, x1, y0, y1 = .261, .590, -2.080, -1.709
    parts += [K.box('rack_tray', (x0, y0, .0003), (x1, y1, .022), black, .008, 2)]
    for z, r in ((.045, .002), (.070, .002), (.100, .005)):
        ring = [(x0+.015, y0+.015, z), (x1-.015, y0+.015, z), (x1-.015, y1-.015, z), (x0+.015, y1-.015, z)]
        parts += [K.sweep(f'rack_{round(z*1e3)}_{k}', [a, b], K.circle(r, 8), black, (0, 0, 1)) for k, (a, b) in enumerate(zip(ring, ring[1:]+ring[:1]))]
    parts += [K.sweep(f'rack_post_{i}', [(x, y, .0223), (x, y, .100)], K.circle(.002, 8), black, (1, 0,
            0)) for i, (x, y) in enumerate([(x0+.015, y) for y in np.linspace(y0+.04, y1-.04, 7)]+[(x, y1-.015) for x in np.linspace(x0+.04, x1-.04, 6)])]
    parts += [K.move(K.revolve(f'rack_cup_{i}', [(0, 0), (.040, 0), (.031, .110), (0, .110)], K.material('cup_mint', (.50, .72, .72), .4), 28),
                     (x, y, .0225)) for i, (x, y) in enumerate(((.330, -1.790), (.330, -1.885)))]
    return parts
