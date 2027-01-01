"""The two office kitchens of DROID's WEIRD lab: one with a gas stove, a sink and two taps (measured in 417ecf07 and d5edb57c), one with a steel toaster beside the sink (5a211037)."""
from math import cos, pi, radians, sin

from mathutils import Matrix, Vector

from models import kit as K

SLOPE = 16.1                                             # degrees the stove's panel rises towards the wall


def rect(x0, x1, y0, y1, r, n=5):
    return K.rounded_rect((x0, y0), (x1, y1), r, n)


def tilted(ob, d):
    """What stands along +z is laid along the unit vector d."""
    ob.data.transform(Vector((0, 0, 1)).rotation_difference(Vector(d)).to_matrix().to_4x4())
    return ob


def stove_knob(name, mat, mark, width=.0170, height=.036):
    """A round foot with a ridge across it that points along +y, axis z."""
    foot = K.revolve(name, [(0, .0005), (.0235, .0005), (.0245, .003), (.0245, .0105), (.0215, .0145), (0, .0145)], mat, 40)
    ridge = K.box(name+'_ridge', (-width/2, -.0235, .010), (width/2, .0290, height), mat, .0018, 2)
    return K.join(K.join(foot, ridge), K.box(name+'_mark', (-.0016, .0280, height-.012), (.0016, .0296, height-.003), mark))


@K.model
def sponge_stove_kitchen(moves='knob'):
    """Kitchen front with, from left to right, a counter with a steel sink and two taps, a slide-in gas stove, a counter with a microwave, the side of a fridge.
    Origin at counter height below the front left corner of the stove's panel, x to the right along the front, y to the wall, z up.
    moves: which one is a joint: 'knob' (third stove knob from the right, + clockwise, 0 where it stood), 'spout' (small tap, + counterclockwise), 'lever' (big tap, + up), 'knobs'
    ('knob', and 'middle', the one to the right of it, which then stands like it)."""
    stone = K.material('sponge_stone', (.10, .10, .105), .42)
    tile = K.material('sponge_tile', (.085, .085, .09), .55)
    grout = K.material('sponge_grout', (.13, .13, .135), .8)
    wood = K.material('sponge_wood', (.36, .225, .050), .5)
    steel = K.material('sponge_steel', (.50, .49, .47), .28, .85)
    chrome = K.material('sponge_chrome', (.78, .78, .77), .14, .95)
    black = K.material('sponge_black', (.045, .045, .05), .38)
    iron = K.material('sponge_iron', (.07, .07, .075), .6)
    floor_m = K.material('sponge_floor', (.40, .40, .39), .7)
    wall = K.material('sponge_wall', (.45, .45, .44), .9)
    lamp = K.material('sponge_lamp', (1., .98, .94), .5, emit=16.)
    W, front, back, g = .757, .0915, .700, -.914         # stove, front edge of the counters, wall, floor
    left, right = -1.55, 1.437

    # sink: rim 1.5 mm over the stone, one deep basin, a deck behind it for the taps
    sx0, sx1, sy0, sy1, deep = -.722, -.246, .200, .540, -.140
    top = K.box('counter_l', (left, front, -.038), (-.004, back, 0.), stone, .002, 1)
    K.cut(top, K.extrude('hole', rect(sx0-.004, sx1+.004, sy0-.004, sy1+.004, .045), -.1, .1, stone))
    rim = K.extrude('sink', rect(-.765, -.203, .158, .645, .012), .0002, .0025, steel)
    tub = K.extrude('tub', rect(sx0-.002, sx1+.002, sy0-.002, sy1+.002, .045), deep-.003, .0010, steel)
    rim = K.join(rim, tub)
    K.cut(rim, K.extrude('tub_in', rect(sx0, sx1, sy0, sy1, .043), deep, .05, steel))
    drain = K.move(K.revolve('drain', [(0, .0004), (.044, .0004), (.044, .0024), (.036, .0024), (.034, .0010), (0, .0010)], black, 32), (-.458, .420, deep))
    below = K.box('cab_l', (left+.01, front+.020, g+.10), (-.006, back-.001, -.0385), wood)
    K.cut(below, K.box('room_for_sink', (-.80, .150, deep-.02), (-.17, .660, .1), wood))
    parts = [top, rim, drain, below, K.box('counter_r', (W+.004, front, -.038), (right, back, 0.), stone, .002, 1),
             K.box('cab_r', (W+.006, front+.020, g+.10), (right-.002, back-.001, -.0385), wood)]
    for i, (a, b, lo, hi) in enumerate(((-1.52, -1.06, -.74, -.05), (-1.05, -.53, -.74, -.05), (-.52, -.012, -.74, -.05),
                                        (W+.012, 1.090, -.185, -.045), (1.096, 1.430, -.185, -.045),
                                        (W+.012, 1.090, -.80, -.192), (1.096, 1.430, -.80, -.192))):
        parts.append(K.box(f'front_{i}', (a, front+.001, lo), (b, front+.0195, hi), wood, .0015, 1))
        x, z = (a+b)/2, (lo+hi)/2
        p = [(x-.045, front+.001, z), (x-.045, front-.028, z), (x+.045, front-.028, z), (x+.045, front+.001, z)] if hi-lo < .2 else \
            [(b-.04, front+.001, hi-.05), (b-.04, front-.028, hi-.05), (b-.04, front-.028, hi-.14), (b-.04, front+.001, hi-.14)]
        parts.append(K.sweep(f'pull_{i}', p, K.circle(.0045, 10), steel, up=(0, 0, 1) if hi-lo < .2 else (1, 0, 0)))

    # stove: sloping steel panel in front, black top with grates, oven door and its bar
    rise = sin(radians(SLOPE))/cos(radians(SLOPE))
    zp = lambda y: .043+rise*y
    parts.append(K.extrude('panel', [(0., .018), (.129, .018), (.129, zp(.129)), (0., .043)], .002, W, steel, .0015, 1, axes='yzx'))
    parts.append(K.extrude('display',
                           [(.030, zp(.030)-.004), (.105, zp(.105)-.004), (.105, zp(.105)+.0007), (.030, zp(.030)+.0007)],
                           .245, .515, black, axes='yzx'))
    parts += [K.box('stove_body', (.004, .050, g+.02), (W-.002, .690, .0175), black, .002, 1),
              K.box('cooktop', (.004, .1300, .0180), (W-.002, .690, .036), black, .003, 1),
              K.box('oven_door', (.006, .024, -.70), (W-.004, .049, -.030), black, .003, 1),
              K.box('oven_top', (.006, .012, -.085), (W-.004, .0235, -.040), steel, .003, 1),
              K.box('bar', (.02, -.030, -.082), (W-.02, -.012, -.060), steel, .006, 2)]
    for x in (.05, W-.07):
        parts.append(K.box(f'bar_foot_{x:.2f}', (x, -.0125, -.080), (x+.02, .0125, -.062), steel))
    for i in range(3):                                   # three grates, the middle one with a plate
        a, b = .012+i*.246, .012+i*.246+.240
        if i == 1:
            parts.append(K.box('griddle', (a, .150, .0365), (b, .640, .068), iron, .004, 1))
            continue
        for k, y in enumerate((.148, .268, .388, .508, .628)):
            parts.append(K.box(f'grate_{i}_{k}', (a, y, .052), (b, y+.012, .066), iron, .002, 1))
        for k, x in enumerate((a, (a+b)/2-.006, b-.012)):
            parts.append(K.box(f'rod_{i}_{k}', (x, .148, .0365), (x+.012, .640, .064), iron, .002, 1))
    mark = K.material('sponge_mark', (.03, .03, .03), .5)
    moving, n = [], (0., -sin(radians(SLOPE)), cos(radians(SLOPE)))
    for i, x in enumerate((.046, .116, .571, .641, .711)):
        own = 'knob' if i == 2 else 'middle' if i == 3 and moves == 'knobs' else ''
        turned = 60. if own else 1.6
        k = K.move(K.move(stove_knob(own or f'knob_{i}', steel, mark), rot=(0, 0, turned)), rot=(SLOPE, 0, 0))
        k.location = (x, .0715, zp(.0715)+.0003)
        (moving if own and moves in ('knob', 'knobs') else parts).append(k)

    # small tap: foot, ball, black valve lever; its thin bent tube is the spout
    ax, ay, az = -.2523, .583, 253.9
    parts += [K.move(K.revolve('foot_s', [(0, .0027), (.0225, .0027), (.0225, .006), (.0170, .009), (.0135, .050),
            (.0085, .053), (.0095, .058), (.0085, .063), (0, .0645)], chrome, 32), (ax, ay, 0)),
              K.move(K.box('valve', (.007, -.0065, .0555), (.052, .0065, .0615), black, .002, 1), (ax, ay, 0), (0, 0, 205))]
    tube = K.smooth([(0, 0, .0655), (-.004, 0, .088), (-.0065, 0, .108), (.004, 0, .127), (.0365, 0, .172),
                     (.066, 0, .2150), (.0855, 0, .2285), (.1055, 0, .2225), (.128, 0, .199)], 5)
    spout = K.join(K.loft('spout', [[(q[0]-r*sin(a)*t[2], r*cos(a), q[2]+r*sin(a)*t[0]) for a in [2*pi*k/14 for k in range(14)]]
                                    for q, t, r in _ribs(tube, (.0038, .0041, .0045, .0047, .0050, .0053, .0056))], chrome),
                   tilted(K.revolve('nozzle', [(0, 0), (.0068, 0), (.0068, .026), (.0050, .030), (0, .030)], chrome, 18),
                          Vector((-.70, 0, .72)).normalized()))
    spout.data.transform(Matrix.Rotation(radians(az), 4, 'Z'))
    spout.location = (ax, ay, 0)
    (moving if moves == 'spout' else parts).append(spout)
    return _more(parts, moving, moves, chrome, tile, grout, wood, steel, black, floor_m, wall, lamp, left, right, back, g, n)


def _more(parts, moving, moves, chrome, tile, grout, wood, steel, black, floor_m, wall, lamp, left, right, back, g, n):
    # big tap: foot, stout body, arched spout with a bell, a ball with an egg-shaped lever on top
    bx, by, pz = -.4575, .590, .176
    parts.append(K.move(K.revolve('tap_body',
                                  [(0, .0027), (.034, .0027), (.034, .010), (.0270, .016), (.0245, .080), (.0235, .148), (.012, .1495), (0, .1495)],
                                  chrome, 36), (bx, by, 0)))
    bow = K.smooth([(bx, .572, .070), (bx, .546, .128), (bx, .512, .163), (bx, .462, .181), (bx, .405, .182), (bx, .362, .176), (bx, .330, .165)], 5)
    parts.append(K.loft('bow', [[(p[0]+r*cos(a), p[1]+r*sin(a)*t[2], p[2]-r*sin(a)*t[1]) for a in [2*pi*k/18 for k in range(18)]]
                                for p, t, r in _ribs(bow, (.017, .012, .0125, .022))], chrome))
    # a thin neck to the front, then an egg that stands almost upright (its ends seen by both room cameras), 26 mm thick where the jaws hold it
    egg = K.smooth([(.0004, -.010, .017), (.0012, -.018, .026), (.0025, -.034, .037), (.0040, -.050, .0445),
                    (.0050, -.0615, .053), (.0056, -.0685, .064), (.0060, -.0733, .076), (.0062, -.0770, .087),
                    (.0063, -.0785, .0925)], 5)
    wide = [r for _, _, r in _ribs(egg, (.0085, .0078, .0070, .0075, .0105, .0122, .0122, .0095, .0035))]
    lever = K.join(K.loft('lever', [[(q[0]+w*cos(a), q[1]+r*sin(a)*t[2], q[2]-r*sin(a)*t[1]) for a in [2*pi*k/28 for k in range(28)]]
                                    for w, (q, t, r) in zip(wide, _ribs(egg, (.0085, .0075, .0065, .0065, .0078, .0083, .0083, .0065, .0025)))], chrome),
                   K.revolve('cap',
                             [(0, -.0240), (.010, -.0225), (.0185, -.0155), (.0235, 0), (.0217, .0100), (.0155, .0185), (.0080, .0228), (0, .0240)],
                             chrome, 32))
    lever.location = (bx, by, pz)
    (moving if moves == 'lever' else parts).append(lever)

    # wall with rows of tiles, cupboards above, microwave, the fridge's side, room
    parts.append(K.box('wall_back', (-2.6, back+.0005, g), (2.0, back+.08, 1.75), tile))
    for i, z in enumerate((.076, .152, .228, .304, .380, .456)):
        parts.append(K.box(f'joint_{i}', (left, back-.0008, z), (right, back+.0002, z+.0025), grout))
    parts.append(K.box('note', (-.70, back-.0016, .355), (-.56, back-.0009, .450), wall))
    seams = -1.82, -1.42, -1.03, -.52, -.024, .375, .77, 1.105, 1.437
    for i, (a, b) in enumerate(zip(seams, seams[1:])):
        parts.append(K.box(f'upper_{i}', (a+.0015, .404, .507), (b-.0015, back-.002, 1.28), wood, .002, 1))
        x = a+.04 if i % 2 else b-.04                    # handles in pairs
        parts.append(K.sweep(f'pull_u{i}', [(x, .4042, .544), (x, .375, .544), (x, .375, .654), (x, .4042, .654)], K.circle(.0045, 10), steel))
    parts += [K.box('microwave', (.866, .305, .008), (1.425, .690, .330), black, .004, 1),
              K.box('mw_front', (.864, .290, .006), (1.427, .3045, .332), steel, .003, 1),
              K.box('mw_glass', (.905, .2875, .050), (1.245, .2899, .290), black, .001, 1),
              K.box('mw_keys', (1.300, .2875, .030), (1.405, .2899, .310), black, .001, 1),
              K.box('mw_bar', (1.262, .262, .040), (1.278, .278, .300), steel, .005, 2), K.box('mw_bar_a', (1.264, .2775, .060), (1.276, .2902, .075), steel),
              K.box('mw_bar_b', (1.264, .2775, .265), (1.276, .2902, .280), steel),
              K.box('panel_side', (right+.003, .02, g), (right+.022, back-.002, 1.28), black),
              K.box('fridge', (right+.03, -.06, g+.02), (1.99, back-.002, .95), steel, .01, 2),
              K.box('floor', (-2.6, -2.7, g-.05), (2.0, back+.08, g-.0005), floor_m), K.box('ceiling', (-2.6, -2.7, 1.7505), (2.0, back+.08, 1.80), wall),
              K.box('wall_l', (-2.68, -2.7, g), (-2.601, back+.08, 1.75), wall), K.box('wall_r', (2.001, -2.7, g), (2.08, back+.08, 1.75), wall),
              K.box('wall_f', (-2.6, -2.78, g), (2.0, -2.701, 1.75), wall)]
    for i, (x, y) in enumerate(((-1.4, -.5), (.1, -.5), (1.3, -.5), (-1.4, -1.8), (.1, -1.8), (1.3, -1.8))):
        parts.append(K.box(f'lamp_{i}', (x-.3, y-.3, 1.715), (x+.3, y+.3, 1.749), lamp))
    joints = dict(knob=dict(joint='hinge', axis=[-c for c in n], limits=[radians(-60), radians(75)], q0=0.),
                  spout=dict(joint='hinge', axis=[0., 0., 1.], limits=[radians(-70), radians(110)], q0=0.),
                  lever=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., radians(38)], q0=0.))
    joints['middle'] = joints['knob']
    return K.cut_up(parts)+moving, {m: joints[m] for m in (('knob', 'middle') if moves == 'knobs' else (moves,))}


def _ribs(path, radii):
    """Points, unit directions in the y-z plane and radii along a path; the radii are spread evenly."""
    out, m = [], len(path)
    for i, p in enumerate(path):
        t = (Vector(path[min(i+1, m-1)])-Vector(path[max(i-1, 0)])).normalized()
        f = i/(m-1)*(len(radii)-1)
        k = min(int(f), len(radii)-2)
        out.append((p, t, radii[k]+(radii[k+1]-radii[k])*(f-k)))
    return out


@K.model
def clear_bottle(kind='soap'):
    """soap: clear flask with a green cap. pump: round milky bottle with a pump. purple: slim purple bottle with a white pump, lying along x, its foot at x = 0."""
    white, clear = K.material('sponge_white', (.88, .88, .87), .4), K.material('sponge_clear', (.60, .64, .68), .15)
    if kind == 'soap':
        green, label = K.material('sponge_green', (.05, .55, .36), .4), K.material('sponge_label', (.80, .82, .84), .5)
        body = K.revolve('soap', [(0, 0), (.029, 0), (.032, .004), (.032, .120), (.027, .143), (.014, .163), (.013, .172), (0, .172)], clear, 32)
        return [body, K.revolve('paper', [(.0322, .030), (.0326, .030), (.0326, .108), (.0322, .108)], label, 32),
                K.revolve('cap', [(0, .1723), (.016, .1723), (.016, .190), (.007, .194), (.006, .204), (0, .204)], green, 24)]
    if kind == 'pump':
        body = K.revolve('pump', [(0, 0), (.036, 0), (.042, .006), (.043, .055), (.036, .090), (.018, .108), (.014, .112), (.014, .126), (.005, .127), (.005, .150), (0, .150)], white, 32)
        return [K.join(body, K.box('beak', (-.010, -.008, .146), (.040, .008, .157), white, .003, 2))]
    purple = K.material('sponge_purple', (.20, .07, .48), .25)
    body = K.move(K.revolve('purple', [(0, 0), (.0215, 0), (.0225, .002), (.0225, .115), (.012, .126), (0, .126)], purple, 32), rot=(0, 90, 0))
    pump = K.move(K.revolve('neck', [(0, .1262), (.013, .1262), (.013, .143), (.005, .144), (.005, .160), (0, .160)], white, 24), rot=(0, 90, 0))
    return [body, K.join(pump, K.box('beak', (.1545, -.0063, -.018), (.1665, .0063, .0062), white, .002, 1))]


@K.model
def round_bowl(r=.115, height=.075, rgb=(.47, .72, .10), foot=.055, spout=True):
    """Round plastic bowl with a pouring lip."""
    m = K.material('sponge_bowl_%02d%02d%02d' % tuple(int(99*c) for c in rgb), rgb, .35)
    w = .0028
    bowl = K.revolve('bowl', [(0, 0), (foot, 0), (r*.86, height*.45), (r, height), (r-w, height), (r*.86-w, height*.45+.001), (foot-w, w), (0, w)], m, 48)
    return [K.join(bowl, K.box('ear', (r-.004, -.022, height-.007), (r+.045, .022, height-.001), m, .002, 1))] if spout else [bowl]


@K.model
def sponge(size=(.105, .068, .028)):
    """Kitchen sponge, yellow with a dark green scouring side on top."""
    a, b, c = size
    return [K.box('sponge', (-a/2, -b/2, 0), (a/2, b/2, c*.7), K.material('sponge_yellow', (.86, .78, .16), .9), .003, 1),
            K.box('scour', (-a/2, -b/2, c*.7+.0002), (a/2, b/2, c), K.material('sponge_scour', (.13, .22, .18), .95), .002, 1)]


@K.model
def sponge_sink_kitchen(moves='', azimuth=228.):
    """Kitchen front with, from left to right, a counter with a steel sink and two taps, a dishwasher below it, a shelf unit with two microwaves, a fridge.
    Origin on the counter's front edge at the height of its top, x to the right along the front, y to the wall, z up. moves: 'tap' makes the big tap's spout a hinge
    (+ counterclockwise from above) and its handle another (+ up)."""
    stone, tile = K.material('sponge_stone_b', (.060, .060, .066), .25), K.material('sponge_tile_b', (.060, .068, .105), .45)
    grout, wood = K.material('sponge_grout_b', (.085, .09, .12), .8), K.material('sponge_bamboo', (.44, .285, .045), .45)
    inner = K.material('sponge_panel_wood', (.35, .205, .040), .5)
    steel, brushed = K.material('sponge_steel', (.50, .49, .47), .28, .85), K.material('sponge_brushed', (.46, .44, .41), .33, .9)
    black, white = K.material('sponge_black', (.045, .045, .05), .38), K.material('sponge_white', (.88, .88, .87), .4)
    floor_m, wall, lamp = K.material('sponge_floor', (.16, .16, .16), .7), K.material('sponge_wall', (.45, .45, .44), .9), K.material('sponge_lamp', (1., .98, .94), .5, emit=16.)
    back, g, left, right = .635, -.914, -2.05, .800

    top = K.box('counter', (left, 0, -.036), (right, back, 0.), stone, .003, 2)
    sx0, sx1, sy0, sy1, deep = -.957, -.507, .115, .440, -.170
    K.cut(top, K.extrude('hole', rect(sx0-.004, sx1+.004, sy0-.004, sy1+.004, .055), -.1, .1, stone))
    rim = K.join(K.extrude('sink', rect(-.998, -.467, .075, .560, .020), .0002, .0030, brushed),
                 K.extrude('tub', rect(sx0-.002, sx1+.002, sy0-.002, sy1+.002, .055), deep-.003, .0010, brushed))
    K.cut(rim, K.extrude('tub_in', rect(sx0, sx1, sy0, sy1, .053), deep, .05, brushed))
    below = K.box('cabinet', (left+.01, .045, g+.10), (right-.002, back-.001, -.0365), wood)
    K.cut(below, K.box('room_for_sink', (-1.03, .06, deep-.02), (-.44, .59, .1), wood))
    parts = [top, rim, below, K.move(K.revolve('drain', [(0, .0004), (.044, .0004), (.044, .0024), (.036, .0024), (.034, .0010), (0, .0010)], black, 32), ((sx0+sx1)/2, .285, deep))]
    for i, (a, b, lo, hi) in enumerate(((-2.02, -1.54, -.80, -.045), (-1.53, -1.06, -.80, -.045), (-1.05, -.66, -.80, -.19), (-.65, -.262, -.80, -.19), (-1.05, -.262, -.18, -.045),
                                        (.343, .795, -.17, -.045), (.343, .565, -.80, -.18), (.572, .795, -.80, -.18))):
        parts.append(K.box(f'front_{i}', (a, .026, lo), (b, .0445, hi), wood, .0015, 1))
        x, z = (a+b)/2, (lo+hi)/2
        p = [(x-.045, .026, z), (x-.045, -.003, z), (x+.045, -.003, z), (x+.045, .026, z)] if hi-lo < .2 else \
            [(b-.04, .026, hi-.05), (b-.04, -.003, hi-.05), (b-.04, -.003, hi-.14), (b-.04, .026, hi-.14)]
        parts.append(K.sweep(f'pull_{i}', p, K.circle(.0045, 10), steel, up=(0, 0, 1) if hi-lo < .2 else (1, 0, 0)))
    parts += [K.box('dishwasher', (-.255, .022, -.80), (.336, .0445, -.042), brushed, .004, 2),
              K.sweep('dw_bar', [(-.20, .0225, -.115), (-.185, -.020, -.115), (.265, -.020, -.115), (.280, .0225, -.115)], K.circle(.010, 14), brushed, up=(0, 0, 1))]

    # wall with tiles and a socket, cupboards above, the shelf unit with two microwaves, the fridge, the room
    parts.append(K.box('wall_back', (-3.0, back+.0005, g), (2.2, back+.08, 1.75), tile))
    for i in range(6):
        z = .076*(i+1)
        parts.append(K.box(f'joint_{i}', (left, back-.0008, z), (.342, back+.0002, z+.0025), grout))
    parts += [K.box('socket', (-.065, back-.005, .180), (.050, back-.0010, .262), white, .001, 1),
              K.box('socket_a', (.004, back-.0068, .188), (.036, back-.0052, .254), K.material('sponge_grey', (.55, .55, .56), .5), .0005, 1)]
    for i, (a, b) in enumerate(((-2.05, -1.37), (-1.36, -.68), (-.67, -.33), (-.32, .030), (.035, .341))):
        parts.append(K.box(f'upper_{i}', (a, .325, .465), (b, back-.002, 1.24), wood, .002, 1))
        x = b-.03 if i != 4 else a+.03
        parts.append(K.sweep(f'pull_u{i}', [(x, .3252, .50), (x, .296, .50), (x, .296, .61), (x, .3252, .61)], K.circle(.0045, 10), steel))
    parts += [K.box('panel_a', (.343, .161, .0003), (.363, back-.002, 1.24), inner, .001, 1), K.box('panel_b', (right, .02, g), (right+.02, back-.002, 1.24), black, .001, 1),
              K.box('shelf_back', (.364, back-.012, .0003), (right-.001, back-.002, 1.24), inner), K.box('shelf', (.3635, .161, .523), (right-.0005, back-.013, .543), wood, .001, 1)]
    for n, x0, x1, y0, z0, z1 in (('mw', .406, .752, .181, .012, .286), ('mw2', .385, .790, .175, .555, .840)):
        w = x1-x0
        parts += [K.box(n, (x0, y0+.0205, z0), (x1, back-.03, z1), black, .004, 1), K.box(n+'_front', (x0, y0, z0), (x1, y0+.020, z1), steel, .003, 1),
                  K.box(n+'_glass', (x0+.04, y0-.0022, z0+.045), (x0+.74*w, y0-.0002, z1-.045), black, .001, 1), K.box(n+'_keys', (x0+.82*w, y0-.0022, z0+.02), (x1-.012, y0-.0002, z1-.02), black, .001, 1)]
        parts += [K.box(f'{n}_foot_{i}', (x, y, .0003 if n == 'mw' else .5432), (x+.03, y+.03, z0+.002), black) for i, (x, y) in enumerate(((x0+.02, y0+.05), (x1-.05, y0+.05), (x0+.02, back-.1), (x1-.05, back-.1)))]
    parts += [K.box('fridge', (right+.03, -.06, g+.02), (1.75, back-.002, .95), steel, .01, 2), K.box('floor', (-3.0, -2.7, g-.05), (2.2, back+.08, g-.0005), floor_m),
              K.box('ceiling', (-3.0, -2.7, 1.7505), (2.2, back+.08, 1.80), wall), K.box('wall_l', (-3.08, -2.7, g), (-3.001, back+.08, 1.75), wall),
              K.box('wall_r', (2.201, -2.7, g), (2.28, back+.08, 1.75), wall), K.box('wall_f', (-3.0, -2.78, g), (2.2, -2.701, 1.75), wall)]
    for i, (x, y) in enumerate(((-1.8, -.6), (-.3, -.6), (1.2, -.6), (-1.8, -1.9), (-.3, -1.9), (1.2, -1.9))):
        parts.append(K.box(f'lamp_{i}', (x-.3, y-.3, 1.715), (x+.3, y+.3, 1.749), lamp))
    # two steel coffee pots on the left
    for i, x in enumerate((-1.62, -1.38)):
        parts += [K.move(K.revolve(f'pot_{i}', [(0, .0302), (.075, .0302), (.078, .036), (.078, .250), (.070, .270), (0, .270)], steel, 40), (x, .42, 0)),
                  K.move(K.revolve(f'pot_top_{i}', [(0, .2705), (.074, .2705), (.070, .320), (.030, .345), (0, .345)], black, 32), (x, .42, 0))]
    parts.append(K.box('pot_tray', (-1.74, .30, .0003), (-1.26, .56, .030), black, .004, 1))

    # small tap with its valve knob, big tap
    parts += [K.move(K.revolve('foot_s', [(0, .0033), (.019, .0033), (.019, .012), (.0135, .016), (.0125, .045), (.0075, .049), (0, .049)], steel, 28), (-.529, .505, 0)),
              K.move(K.revolve('valve', [(0, .0033), (.024, .0033), (.0235, .046), (.021, .049), (0, .049)], steel, 32), (-.630, .495, 0))]
    a = radians(245)
    parts.append(K.sweep('tube_s', K.smooth([(-.529+r*cos(a), .505+r*sin(a), z) for r, z in ((0, .0495), (.002, .10), (.012, .150), (.040, .190), (.070, .205), (.098, .195), (.110, .170))], 5), K.circle(.0045, 12), steel))
    moving, joints = big_tap(azimuth, brushed, black)
    return (K.cut_up(parts+[moving[0]])+moving[1:], joints) if moves else (K.cut_up(parts+moving), {})


def big_tap(azimuth, m, black, at=(-.733, .500)):
    """Single-handle tap: a foot, a body that turns with its slanting spout, a domed handle on top with a flat blade towards the user. Returns its parts and joints."""
    foot = K.revolve('tap_foot', [(0, .0033), (.027, .0033), (.027, .007), (.021, .010), (.021, .0155), (0, .0155)], m, 40)
    d = Vector((.205, 0, .137)).normalized()
    arm = tilted(K.revolve('arm', [(0, 0), (.0140, 0), (.0140, .105), (.0130, .106), (.0130, .110), (.0140, .111), (.0125, .236), (0, .236)], m, 28), d)
    arm.location = (0, 0, .032)
    head = K.revolve('head', [(0, .143), (.0175, .143), (.0205, .150), (.0215, .172), (.0185, .188), (.0100, .1965), (0, .1985)], m, 32)
    head.location = (.205, 0, 0)
    spout = K.move(K.join(K.join(K.revolve('spout', [(0, .0158), (.0225, .0158), (.0225, .0960), (0, .0960)], m, 40), arm), head), rot=(0, 0, azimuth))
    # side view of the handle: how far to the front, height
    dome = [(-.0205, .1070), (-.004, .0990), (.0205, .0990), (.0225, .130), (.040, .1455), (.030, .1700), (.010, .1610), (-.012, .1470), (-.0225, .126)]
    blade = [(.018, .134), (.045, .1500), (.078, .1835), (.1125, .1955), (.1125, .2005), (.075, .1950), (.045, .1790), (.018, .1640)]
    flip = lambda o: [(-u, z) for u, z in o][::-1]
    lever = K.join(K.extrude('lever', flip(dome), -.0205, .0205, m, .006, 3, axes='yzx'),
                   K.extrude('blade', K.subdivide(flip(blade), .006), -.0150, .0150, m, .0015, 2, axes='yzx'))
    lever.data.transform(Matrix.Translation((0, 0, -.059)))
    foot.location, spout.location, lever.location = (*at, 0), (*at, 0), (*at, .059)          # where they turn
    return [foot, spout, lever], dict(spout=dict(joint='hinge', axis=[0., 0., 1.], limits=[radians(-80), radians(60)], q0=0.),
                                      lever=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., radians(22)], q0=0.))


@K.model
def sponge_toaster():
    """Long steel toaster for four slices. Origin on the counter below the middle of its front's lower edge, x to the right, y to the wall."""
    black, steel, chrome = K.material('sponge_black', (.045, .045, .05), .38), K.material('sponge_steel', (.50, .49, .47), .28, .85), K.material('sponge_chrome', (.78, .78, .77), .14, .95)
    side = [(0, .009), (.004, .040), (.030, .165), (.040, .182), (.058, .189), (.235, .189), (.250, .178), (.256, .009)]
    body = K.extrude('toaster', side, -.137, .137, black, .010, 3, axes='yzx')
    for i, x in enumerate((-.099, -.033, .033, .099)):
        K.cut(body, K.box(f'slot_{i}', (x-.015, .075, .080), (x+.015, .225, .25), black))
    def on(z):
        return .004+(z-.040)*.026/.125
    front = K.extrude('front', [(on(.020)-.0040, .020), (on(.160)-.0040, .160), (on(.160)-.0004, .160), (on(.020)-.0004, .020)], -.126, .126, steel, .001, 1, axes='yzx')
    parts = [body, front]
    for i, x in enumerate((-.085, .085)):
        k = K.join(K.revolve(f'dial_{i}', [(0, 0), (.0200, 0), (.0200, .003), (.0180, .004), (.0178, .018), (.0150, .0225), (0, .0235)], chrome, 36), K.box('line', (-.001, .004, .0215), (.001, .017, .0240), black))
        parts.append(K.move(k, (x, on(.104)-.0043, .104), (90-11.8, 0, 0)))
    for i, x in enumerate((-.0165, .0165)):
        parts += [K.box(f'track_{i}', (x-.002, on(.09)-.0058, .050), (x+.002, on(.09)-.0045, .150), black), K.box(f'push_{i}', (x-.0035, on(.148)-.0230, .142), (x+.0035, on(.148)-.0043, .153), black, .001, 1)]
    return parts+[K.box(f'foot_{i}', (x, y, .0003), (x+.02, y+.02, .0125), black) for i, (x, y) in enumerate(((-.12, .02), (.10, .02), (-.12, .22), (.10, .22)))]


@K.model
def wooden_rack():
    """Low wooden box with three rows for shakers and jars, wider at the back. Origin at the lower front left corner, x to the right along the front, y to the back."""
    wood, label = K.material('sponge_ash', (.60, .42, .22), .6), K.material('sponge_label', (.80, .82, .84), .5)
    W, D, H, t, flare = .270, .290, .087, .008, .045
    e = flare/D
    parts = [K.extrude('rack', [(0, 0), (W, 0), (W, D), (-flare, D)], .0003, .006, wood)]
    def wall(n, p, q, z1=H, w=t):
        d = Vector((q[0]-p[0], q[1]-p[1])).normalized()*w
        return K.extrude(n, [p, q, (q[0]-d.y, q[1]+d.x), (p[0]-d.y, p[1]+d.x)], .0061, z1, wood, .0008, 1)
    parts += [wall('front', (0, 0), (W, 0)), wall('right', (W, t+.0003), (W, D)), wall('back', (W, D+.0003+t), (-flare, D+.0003+t)), wall('left', (-e*D, D), (-e*(t+.0003), t+.0003))]
    parts += [wall('row_a', (.086, t+.0003), (.086, D-t-.0003), .075, .005), wall('row_b', (.179, t+.0003), (.179, D-t-.0003), .075, .005), wall('cross', (.1795, .205), (W-t-.0003, .205), .070, .005)]
    return parts+[K.box('labels', (.004, -.0012, .012), (W-.004, -.0002, .080), label)]


@K.model
def glass_grinder(kind='pepper'):
    """Glass grinder standing on its white ceramic mill, a wide black cap on top. salt: with a dark foot."""
    black, clear = K.material('sponge_cap', (.020, .020, .022), .45), K.material('sponge_glass_grey', (.34, .33, .32), .2)
    foot = K.material('sponge_mill', (.80, .79, .76), .5) if kind == 'pepper' else black
    up = [.0920+.0045*i for i in range(12)]
    return [K.revolve('grinder', [(0, 0), (.0275, 0), (.0290, .002), (.0290, .012), (.0270, .020), (.0195, .031), (0, .031)], foot, 40), K.revolve('glass', [(0, .0312), (.0180, .0312), (.0180, .0905), (0, .0905)], clear, 32),
            K.revolve('cap', [(0, .0907), (.0265, .0907)]+[(.0275 if i < 2 else .0288, z) for i, z in enumerate(up)]+[(.0270, .1455), (.0225, .1455), (.0215, .1430), (0, .1430)], black, 40)]


@K.model
def round_shaker(kind='red'):
    """Round cardboard shaker of sugar or creamer with a white lid."""
    white = K.material('sponge_white', (.88, .88, .87), .4)
    c = K.material('sponge_red', (.55, .07, .03), .5) if kind == 'red' else K.material('sponge_blue', (.10, .16, .55), .5)
    return [K.revolve('shaker', [(0, 0), (.0350, 0), (.0350, .085), (0, .085)], c, 40), K.revolve('paper', [(0, .0852), (.0350, .0852), (.0350, .158), (0, .158)], white, 40),
            K.revolve('lid', [(0, .1582), (.0362, .1582), (.0362, .172), (.0335, .176), (0, .176)], white, 40)]


@K.model
def sponge_tumbler():
    """Slim purple steel tumbler, open at the top."""
    purple, steel = K.material('sponge_purple', (.090, .012, .20), .2), K.material('sponge_steel', (.50, .49, .47), .28, .85)
    w = .002
    return [K.revolve('tumbler', [(0, 0), (.0290, 0), (.0305, .002), (.0350, .140), (.0350-w, .140), (.0305-w, .004), (0, .004)], purple, 40),
            K.revolve('rim', [(.0350-w, .1402), (.0352, .1402), (.0362, .160), (.0362-w, .160)], steel, 40)]


@K.model
def sponge_cup():
    """Lime green plastic cup, open at the top."""
    return [K.revolve('cup', [(0, 0), (.0315, 0), (.0330, .002), (.0435, .105), (.0415, .105), (.0312, .004), (0, .004)], K.material('sponge_lime', (.33, .62, .01), .35), 16)]
