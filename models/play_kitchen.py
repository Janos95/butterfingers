"""(pegs, hooks, tools): PennPAL's play kitchen things, and props from related recordings."""
from math import cos, pi, sin

import numpy as np

from . import kit as K, textures as T
from .kitchen_island import spoon
from .dining_corner import _cherry
from .checkerboard_lab import _beans, kalas_bowl


@K.model
def play_bowl(r=.041, foot=.022, height=.027, rgb=(.86, .82, .52), tag='cream'):
    """Small thin plastic play bowl on z = 0."""
    mat = K.material(f'play_kitchen_bowl_{tag}', rgb, .35)
    mid = foot+.72*(r-foot)
    return [K.revolve('play_bowl', [(0, 0), (foot, 0), (mid, height*.38), (r, height-.001), (r-.0006, height),
                                    (r-.0020, height), (r-.0026, height-.001), (mid-.0028, height*.38+.0014),
                                    (foot-.002, .0026), (0, .0026)], mat, 56)]


@K.model
def play_teal_kettle(r=.055, body=.052, top=.108):
    """Teal play kettle: a dome with an open top, a grey bow for a handle over it and a short spout towards +x. z = 0 is its foot."""
    teal, grey = K.material('toy_teal', (.02, .34, .42), .22), K.material('toy_grey', (.50, .51, .54), .45)
    pot = K.revolve('play_teal_kettle', [(0, 0), (r-.002, 0), (r, .003), (r-.001, .015), (r-.007, .032),
            (r-.018, body-.004), (r-.024, body), (r-.027, body-.001), (r-.021, body-.007), (r-.010, .031), (r-.005, .015),
            (r-.005, .005), (0, .004)], teal, 56)
    K.join(pot, K.sweep('spout', [(r-.010, 0, .026), (r+.006, 0, .034), (r+.018, 0, .046), (r+.024, 0, .054)], K.circle(.0075, 12), teal, (0, 1, 0)))
    bow = [(-(r-.012), 0, .036), (-(r-.004), 0, .062), (-(r-.016), 0, .088), (-.012, 0, top-.004), (.014, 0, top-.002), (.040, 0, top-.010)]
    K.join(pot, K.sweep('bow', K.smooth(bow, 5), K.rounded_rect((-.004, -.0065), (.004, .0065), .002, 2), grey, (0, 1, 0)))
    return [pot]


@K.model
def play_can(r=.020, height=.047):
    """Small play food tin with a green and cream label, on z = 0."""
    steel = K.material('play_kitchen_can_steel', (.55, .55, .53), .35, .6)
    cream, green = K.material('play_kitchen_can_cream', (.72, .70, .52), .6), K.material('play_kitchen_can_green', (.22, .32, .16), .6)
    can = K.revolve('play_can', [(0, 0), (r, 0), (r, .003), (r-.0004, .004), (r-.0004, height*.5), (r-.0004, height-.004),
                                 (r, height-.003), (r, height), (r-.0015, height), (r-.0020, height-.0015),
                                 (0, height-.0015)], steel, 40)
    K.paint(can, green, lambda c, n: c.z < height*.5 and .0035 < c.z)
    return [K.paint(can, cream, lambda c, n: height*.5 < c.z < height-.0035 and abs(n.z) < .5)]


@K.model
def play_white_oven(q0=1.5708):
    """White toaster oven, 349 x 205 x 203 mm, with a wire shelf. The origin is on the table under the lower left corner of its front, x along the front, y into it.
    The glass door turns down about an axis 30 mm above the table and lies level when open. On its outer side a half-moon plate stands on two pegs: the handle, under the door when that is open."""
    white, rim = K.material('play_kitchen_oven_white', (.88, .88, .86), .30), K.material('play_kitchen_oven_rim', (.80, .79, .74), .40)
    liner, wire = K.material('play_kitchen_oven_liner', (.045, .045, .045), .45, .3), K.material('oven_wire', (.66, .68, .68), .22, .9)
    W, D, B, T = .349, .205, .021, .2025
    body = K.extrude('oven_body', K.rounded_rect((0, B), (W, T), .012, 5), .0355, D, white, .003, 2, 'xzy')
    front = K.extrude('oven_front', K.rounded_rect((0, B), (W, T), .012, 5), 0, .0350, white, .005, 3, 'xzy')
    K.cut(front, K.box('opening', (.0260, -.01, .0450), (.2890, .05, .1770), rim, .004, 2))
    K.cut(front, K.box('rebate', (.0190, -.01, .1600), (.2960, .0070, .1990), rim))
    K.cut(body, K.box('cavity', (.0225, .02, .0415), (.2925, .1870, .1810), liner, .005, 2))
    parts = [body, front]
    z = .0700                                            # the shelf's rods carry what is put in: their tops are 1.5 mm higher
    rods = [((.0230, y), (.2920, y), .0022) for y in (.1780, )]+[((.0275, .0180), (.2875, .0180), .0022)]+[((x, .0190),
             (x, .1770), .0015) for x in np.linspace(.0375, .2775, 17)]
    for i, (a, b, r) in enumerate(rods):
        parts.append(K.sweep(f'shelf_{i}', [(*a, z), (*b, z)], K.circle(r, 8), wire, (0, 0, 1)))
    for i, x in enumerate((.040, .275)):
        parts.append(K.box(f'heater_{i}', (x-.004, .045, .0475), (x+.004, .175, .0555), K.material('oven_heater', (.42, .40, .38), .5), .002, 1))
    knob = [(0, -.0005), (.0165, -.0005), (.0165, .004), (.0150, .012), (0, .012)]
    for i, h in enumerate((.1290, .0790)):
        k = K.revolve(f'oven_knob_{i}', knob, white, 40)
        K.join(k, K.box('grip', (-.0045, -.0160, .008), (.0045, .0160, .0230), white, .0018, 3))
        parts.append(K.move(K.move(k, rot=(0, 0, (35, -40)[i])), (.3200, -.0008, h), (90, 0, 0)))
    parts.append(K.move(K.revolve('oven_light', [(0, -.0004), (.0055, -.0004), (.0055, .0015), (.0040, .0030), (0, .0035)],
                                  K.material('oven_red', (.62, .08, .07), .15), 24), (.3200, 0, .1690), (90, 0, 0)))
    for i, (x, y) in enumerate(((.035, .030), (W-.035, .030), (.035, D-.030), (W-.035, D-.030))):
        parts.append(K.move(K.revolve(f'oven_foot_{i}', [(0, 0), (.011, 0), (.0125, .002), (.0130, B-.0002), (0, B-.0002)],
                                      K.material('rubber', (.07, .07, .075), .8), 24), (x, y, 0)))
    # The door in its own frame around the hinge, closed: the glass from y = -2 to 2 mm, 168 mm high.
    hy, hz = -.0035, .0300
    glass = K.material('play_kitchen_oven_glass', (.16, .135, .115), .05)
    pane = [(x, h) for x in np.linspace(.0220, .2930, 28) for h in (0, )]+[(.2930, h) for h in np.linspace(.0120, .1680,
             14)]+[(x, .1680) for x in np.linspace(.2830, .0220, 27)]+[(.0220, h) for h in np.linspace(.1560, .0120, 13)]
    door = K.extrude('door', pane, -.0020, .0020, glass, .0006, 1, 'xzy')
    K.join(door, K.box('strip', (.0350, .0018, .1490), (.2450, .0075, .1660), white, .0015, 2))
    for x in (.0720, .2130):
        K.join(door, K.move(K.revolve('peg', [(0, 0), (.0045, 0), (.0045, .0125), (0, .0125)], white, 20), (x, -.0015, .1575), (90, 0, 0)))
    s = np.linspace(-1, 1, 25)
    moon = [(.1425+.0900*t, -.0165-.0120*(1-t*t)**.8) for t in s]+[(.1425+.0900*t, -.0125) for t in s[::-1]]
    K.join(door, K.extrude('moon', moon, .1510, .1630, white, .0040, 3))
    return parts+[door], {'door': K.hinged(door, (0, hy, hz), (0., 1.5708), q0, (1., 0., 0.))}


@K.model
def blue_tape(r=.0525, hole=.0393, height=.024):
    """Roll of blue painter's tape on a cardboard core, lying on z = 0."""
    blue, card = K.material('play_kitchen_tape_blue', (.035, .115, .50), .55), K.material('play_kitchen_tape_card', (.60, .50, .38), .85)
    c = .0008
    rise = [height*k/5 for k in range(1, 5)]
    ob = K.revolve('blue_tape', [(hole, c), (hole+c, 0), (hole+.0022, 0), (r-c, 0), (r, c), *[(r, z) for z in rise],
                                 (r, height-c), (r-c, height), (hole+.0022, height), (hole+c, height), (hole, height-c),
                                 *[(hole, z) for z in rise[::-1]], (hole, c)], blue, 72)
    return [K.paint(ob, card, lambda q, n: (q.x**2+q.y**2)**.5 < hole+.0021)]


def _runner(path):
    n = 768
    return T._save(path, T._mix([.40, .24, .10], [.62, .42, .21], np.clip(.65*T._noise(n, n, (150, 150), 5)+.35*T._noise(n, n, (7, 7), 6), 0, 1)))


@K.model
def dark_dining(ground=-.745):
    """Dining room of a TRI house: a dark red table with rounded corners and a tan runner, crowded with things; a grey wall behind it, a doorway to a white kitchen, a white buffet under a window, dark rooms behind the arm.
    z = 0 is the table top; x and y are the arm's, turned by -23.2 degrees."""
    top = K.material('counter_cherry', rough=.30, image=_cherry(K.TEX/'counter_cherry.jpg'))
    paint, white = K.material('play_kitchen_wall', (.66, .67, .65), .9), K.material('counter_white', (.86, .86, .85), .5)
    wood = K.material('counter_chair', (.115, .042, .028), .35)
    carpet, dark = K.material('play_kitchen_carpet', (.36, .34, .32), .98), K.material('play_kitchen_dark', (.10, .13, .19), .8)
    day, lamp = K.material('play_kitchen_day', (.86, .94, 1.), .4, emit=7.), K.material('play_kitchen_lamp', (1., .98, .95), .5, emit=5.)
    black = K.material('counter_black', (.03, .03, .035), .6)
    g, h = ground, 1.65
    x0, x1, y0, y1 = -2.6, 2.05, -3.2, 2.05
    parts = [K.box('floor', (x0, y0, g-.05), (x1, 4.3, g), carpet), K.box('ceiling', (x0, y0, h), (x1, 4.3, h+.05), white),
             K.box('wall_back', (.05, y1, g+.0002), (x1, y1+.10, h-.0002), paint),
             K.box('rail_back', (.05, y1-.018, g+.0002), (x1-.02, y1-.0002, g+.14), white),
             K.box('post', (-.10, y1-.02, g+.0002), (.0498, y1+.12, h-.0002), white),
             K.box('door_leaf', (-.98, y1-.35, g+.02), (-.94, y1+.45, 1.30), white),
             K.box('wall_left', (x0+.1, y1+.02, g+.0002), (-1.02, y1+.12, h-.0002), paint),
             K.box('kitchen_wall', (x0, 4.2, g+.0002), (x1, 4.2998, h-.0002), white),
             K.box('kitchen_units', (-.75, 3.55, g+.0002), (.6, 4.1998, .12), white),
             K.box('kitchen_top', (-.75, 3.52, .1202), (.6, 4.1998, .15), black),
             K.box('wall_side', (x1+.0002, y0, g+.0002), (x1+.10, 4.3, h-.0002), paint),
             K.box('wall_dark', (x0-.1, y0, g+.0002), (x0-.0002, 4.3, h-.0002), dark),
             K.box('wall_behind', (x0, y0-.1, g+.0002), (x1, y0-.0002, h-.0002), dark),
             K.box('window_far', (-2.0, y0+.0002, .1), (-1.0, y0+.02, 1.2), K.material('play_kitchen_dusk', (.12, .30, .48), .4, emit=1.5)),
             K.box('corner_wall', (1.40, -1.55, g+.0002), (x1-.0002, -1.45, h-.0002), paint),
             K.box('buffet', (1.62, -1.44, g+.0002), (x1-.0002, 1.75, .16), white, .004, 1),
             K.box('buffet_top', (1.58, -1.4485, .1602), (x1-.0002, 1.79, .19), white, .004, 1),
             K.box('window', (x1-.03, -1.0, .42), (x1-.0002, 1.4, 1.35), day)]
    for i, y in enumerate((-1.40, -.75, -.10, .55, 1.12)):
        parts.append(K.box(f'buffet_door_{i}', (1.605, y, -.50), (1.6198, y+.58, -.06), white, .003, 1))
        parts.append(K.box(f'buffet_drawer_{i}', (1.605, y, -.03), (1.6198, y+.58, .13), white, .003, 1))
        parts.append(K.box(f'buffet_knob_{i}', (1.585, y+.275, .04), (1.6048, y+.305, .06), black, .004, 1))
    parts += [K.box(f'lamp_{i}', (x-.6, y-.6, h-.012), (x+.6, y+.6, h-.0004), lamp) for i, (x, y) in enumerate(((.7, -.9), (-1.4, -.6), (-.5, 3.2)))]
    line = [(.205, -.10), (.215, -.30), (.27, -.48), (.42, -.60), (1.02, -.62), (1.19, -.45), (1.25, .20), (1.23, .72),
            (1.13, .93), (.90, .985), (.34, .985), (.18, .93), (.135, .75), (.128, .50), (.145, .37), (.192, .10)]
    table = K.extrude('table', [(p.x, p.y) for p in K.smooth([(a, b, 0) for a, b in line], 4, True)], -.030, 0, top, .004, 2)
    K.box_uv(table, .55)
    parts += [table, K.box('apron', (.30, -.45, -.115), (1.10, .85, -.0304), wood, .002, 1)]
    parts += [K.box(f'table_leg_{i}', (x-.035, y-.035, g+.0002), (x+.035, y+.035, -.1153), wood, .004,
                    1) for i, (x, y) in enumerate(((.36, -.40), (1.04, -.40), (.36, .80), (1.04, .80)))]
    # What lies about, all fixed.
    run = K.extrude('runner', K.subdivide([(.2125, -.0450), (.60, -.0420), (1.20, -.0600), (1.185, -.44), (1.02, -.612),
            (.42, -.592), (.275, -.475), (.2200, -.30),
            (.2140, -.12)], .10), .0002, .0026, K.material('play_kitchen_runner', rough=.95, image=_runner(K.TEX/'play_kitchen_runner.jpg')))
    parts.append(K.box_uv(run, .30))
    straw, band = K.material('play_kitchen_straw', (.60, .40, .14), .85), K.material('play_kitchen_hat_band', (.20, .12, .06), .8)
    hat = K.revolve('hat',
                    [(0, .0028), (.155, .0028), (.170, .012), (.172, .015), (.150, .010), (.092, .012), (.084, .030), (.078, .075), (.060, .095), (0, .098)],
                    straw, 56)
    parts.append(K.move(K.paint(hat, band, lambda c, n: .013 < c.z < .030 and n.z < .6), (.770, -.260, 0)))
    parts.append(K.box('headset', (.55, -.50, .0028), (.72, -.40, .085), white, .030, 4))
    for i, (x, y) in enumerate(((.44, -.40), (.47, -.47))):
        parts.append(K.move(K.box(f'controller_{i}', (-.05, -.018, .0028), (.05, .018, .045), white, .015, 3), (x, y, 0), (0, 0, 40-70*i)))
    parts.append(K.move(K.box('yellow', (-.030, -.012, .0028), (.030, .012, .016), K.material('play_kitchen_yellow', (.85, .65, .02), .5), .003, 2),
                        (.560, -.200, 0), (0, 0, 215)))
    parts.append(K.move(K.sweep('hook', [(.031, 0, .009), (.055, 0, .009), (.062, .014, .009), (.055, .028, .009)], K.circle(.004, 10), black, (0, 0, 1)),
                        (.560, -.200, 0), (0, 0, 215)))
    parts += [K.move(o, (.590, .0190, .0002), (0, 0, 172)) for o in spoon('spoon_a', L=.176)]
    parts += [K.move(o, (.520, -.0080, .0150), (0, 0, 126)) for o in spoon('spoon_b', L=.150)]
    gem = K.material('play_kitchen_gem', (.62, .66, .66), .08)
    for i, (x, y) in enumerate(((.650, .010), (.668, -.012), (.686, .014), (.700, -.018), (.712, .010), (.680, .038),
                                (.704, .042), (.728, -.006), (.738, .030))):
        parts.append(K.move(K.revolve(f'gem_{i}', [(0, 0), (.0060, 0), (.0085, .0025), (.0060, .0055), (0, .0065)], gem, 14), (x, y, .0003)))
    parts.append(K.move(K.revolve('jar',
                                  [(0, 0), (.026, 0), (.028, .003), (.028, .062), (.022, .072), (.024, .073), (.024, .088), (0, .088)],
                                  K.material('jar_glass_counter', (.60, .64, .62), .10), 40), (.795, .085, .0003)))
    parts.append(K.move(K.revolve('mouse', [(0, 0), (.030, 0), (.032, .008), (.026, .024), (.014, .031), (0, .033)], black, 32),
                        (.735, .185, .0003), (0, 0, 0)))
    parts.append(K.sweep('tripod', [(.760, .455, .014), (.860, .330, .014), (.960, .212, .014)], K.circle(.0125, 14), black, (0, 0, 1)))
    parts.append(K.box('tripod_pad', (.955, .130, .0003), (1.02, .200, .012), K.material('play_kitchen_green', (.10, .30, .12), .6), .003, 2))
    parts.append(K.move(K.revolve('cup', [(0, 0), (.030, 0), (.043, .020), (.045, .055), (.042, .055), (.038, .022), (0, .010)], black, 40),
                        (1.075, .310, .0003)))
    parts.append(K.move(K.revolve('plate', [(0, 0), (.055, 0), (.090, .016), (.125, .026), (.125, .029), (.088, .020), (.050, .005), (0, .005)], white, 56),
                        (1.075, .520, .0003)))
    parts.append(K.move(K.revolve('dish', [(0, 0), (.050, 0), (.085, .014), (.110, .020), (.110, .023), (.080, .017), (.045, .005), (0, .005)], black, 48),
                        (1.045, .820, .0003)))
    for i, w in enumerate((((.720, .420), (.680, .330), (.600, .300), (.560, .240), (.480, .235)),
                           ((.770, .470), (.720, .500), (.700, .440), (.690, .400), (.700, .350)),
                           ((.750, .215), (.800, .290), (.770, .380), (.725, .440)))):
        parts.append(K.sweep(f'cable_{i}', K.smooth([(x, y, .0030+.0052*i) for x, y in w], 5), K.circle(.0024, 8), black, (0, 0, 1)))
    return K.cut_up(parts)


@K.model
def yellow_pepper(height=.062, r=.0216, end=.82):
    """Toy sweet pepper that is widest at its stalk's end, where it is nearly flat and the stalk is sunk in. r: half its width there. Stands on z = 0 on the narrow end, `end` times as wide. (Measured in wrist pictures of recording 2419.)"""
    skin, green = K.material('pepper_skin', (.86, .70, .03), .32), K.material('pepper_stalk', (.12, .36, .05), .5)
    q = np.linspace(0, 2*np.pi, 64, endpoint=False)
    def ring(u, w):                                     # four flat sides with a shallow valley down each: the jaws hold it above its middle, a round one slips out below them
        p = q-np.pi/4
        away = np.abs((p+np.pi/4) % (np.pi/2)-np.pi/4)
        d = r*w*(1-.045*w*np.exp(-(away/.16)**2))/(np.abs(np.cos(p))**3.6+np.abs(np.sin(p))**3.6)**(1/3.6)
        return [(d_*np.cos(a), d_*np.sin(a), height*u) for a, d_ in zip(q, d)]
    shape = [(0, end*.45), (.012, end*.70), (.045, end*.88), (.11, end*.98), (.20, end*1.03), (.42, end+(1-end)*.40),
             (.66, end+(1-end)*.84), (.80, 1.), (.89, 1.), (.945, .93), (.98, .78), (.996, .56), (.985, .32), (.965, .18)]
    loops = []
    for i, (u, w) in enumerate(shape):
        n = max(1, int(np.ceil(height*abs(u-shape[i-1][0])/.004))) if i else 1
        loops += [ring(shape[i-1][0]+(u-shape[i-1][0])*k/n, shape[i-1][1]+(w-shape[i-1][1])*k/n) for k in range(1, n+1)] if i else [ring(u, w)]
    body = K.loft('pepper', loops, skin)
    return [K.join(body, K.sweep('stalk', [(0, 0, height*.95), (.0005, 0, height+.004), (.0020, 0, height+.010)], K.circle(.0036, 12), green, (0, 1, 0)))]


@K.model
def steel_mug(r=.0480, height=.105, wall=.0048, reach=.0300):
    """Steel camping mug, navy outside, bare steel inside and at the rim, with a broad flat strap handle towards +x that leaves a hole of 47 x 24 mm. Stands on z = 0."""
    navy, steel = K.material('play_kitchen_navy', (.030, .045, .125), .45), K.material('play_kitchen_mug_steel', (.60, .58, .52), .28, .85)
    b = r-.0025
    side = [(b+(r-b)*min(1, z/.05), z) for z in (.009, .030, .050, .070)]
    out = [(0, .0015), (b-.014, .0015), (b-.012, 0), (b-.006, 0), (b-.0015, .003), *side, (r, height-.0100), (r, height-.0062)]
    rim = [(r-.0006, height-.0058), (r-.0006, height-.0012), (r-.0016, height), (r-wall+.0012, height), (r-wall, height-.0012)]
    inside = [(r-wall, z) for z in (height-.006, height-.012, .070, .040)]+[(b-wall, .020), (b-wall-.006, .0095), (b-wall-.012, .0080), (0, .0080)]
    mug = K.revolve('steel_mug', out+rim+inside, steel, 72)
    K.paint(mug, navy, lambda c, n: c.z < height-.0061 and (c.x**2+c.y**2)**.5 > r-.0046 or c.z < .004)
    e, high, low = r+reach-.0035, height-.0225, .0285
    line = K.smooth([(r-.0015, 0, high), (r+.010, 0, high+.0008), (e-.007, 0, high-.0006), (e, 0, high-.0080),
                     (e, 0, (high+low)/2), (e, 0, low+.0080), (e-.007, 0, low+.0006), (r+.010, 0, low-.0005),
                     (r-.0025, 0, low-.0005)], 4)
    return [K.join(mug, K.sweep('handle', line, K.rounded_rect((-.0075, -.0032), (.0075, .0032), .0018, 3), navy, (0, 1, 0)))]


@K.model
def hook_rack(rod=.3515, tray=.166, r=.0021):
    """Wire dish rack in a black tray with two posts that carry a pair of rods: hooks for mugs at both ends. The origin is on the counter under the middle of the rods; x runs along them to the wall, the side with the posts is +y.
    rod: height of the rods' middle. Full of things, as filmed: a plate, a red cup, a tumbler with a lid, black pans and lids."""
    black, wire = K.material('play_kitchen_rack_black', (.030, .031, .034), .40), K.material('oven_wire', (.66, .68, .68), .22, .9)
    white, red = K.material('rack_plate', (.92, .92, .90), .18), K.material('rack_red', (.72, .12, .14), .30)
    navy, grey = K.material('play_kitchen_navy', (.030, .045, .125), .45), K.material('play_kitchen_smoke', (.17, .18, .19), .12)
    purple = K.material('play_kitchen_purple', (.10, .07, .35), .4)
    x0, x1, y0, y1 = -.190, .200, -.232, .035
    box = K.box('tray', (x0, y0, .0003), (x1, y1, tray), black, .006, 3)
    K.cut(box, K.box('inside', (x0+.0035, y0+.0035, .010), (-.1220, y1-.0035, tray+.05), black, .003, 2))
    K.cut(box, K.box('inside', (-.1180, y0+.0035, .010), (x1-.0035, y1-.0035, tray+.05), black, .003, 2))
    parts = [box]
    h = rod
    def bar(name, pts, n=5, rad=r, up=(0, 0, 1)):
        parts.append(K.sweep(name, K.smooth(pts, n), K.circle(rad, 10), wire, up))
    for s, a in ((-1, 'near'), (1, 'far')):              # a hairpin each: hook, rod, the round end in the middle, rod, hook
        bar(f'hooks_{a}', [(s*.1130, .0148, h+.0085), (s*.1070, .0155, h+.0045), (s*.1010, .0160, h+.0005),
                           (s*.0940, .0160, h), (s*.0500, .0155, h), (s*.0220-.015, .0140, h), (s*.0085-.015, .0080, h),
                           (s*.0040-.015, 0, h),
                           (s*.0085-.015, -.0080, h), (s*.0220-.015, -.0140, h), (s*.0500, -.0155, h), (s*.0960, -.0150, h),
                           (s*.1035, -.0150, h+.0005), (s*.1095, -.0142, h+.0045), (s*.1150, -.0130, h+.0085)])
        bar(f'post_{a}', [(s*.0850, .0440, .1705), (s*.0850, .0440, .21), (s*.0850, .0440, h-.030),
                          (s*.0850, .0430, h-.010), (s*.0850, .0370, h-.0010), (s*.0850, .0260, h+.0002),
                          (s*.0850, .0172, h)], up=(1, 0, 0))
    parts.append(K.box('weld', (-.0195, -.0040, h-.0021), (-.0105, .0040, h+.0021), wire, .0015, 2))
    t = tray+.0050
    bar('rail', [(-.150, .0440, t), (-.100, .0440, t), (.100, .0440, t), (.180, .0440, t)], 3, .0024)
    bar('rail_low', [(-.150, .0440, .040), (-.100, .0440, .040), (.100, .0440, .040), (.180, .0440, .040)], 3, .0024)
    for i, x in enumerate((-.150, .180)):
        bar(f'end_{i}', [(x, .0440, t), (x, .0440, .11), (x, .0440, .040)], 2, .0024, (1, 0, 0))
    for i, x in enumerate(np.linspace(-.085, .10, 9)):   # the wires that hold plates
        bar(f'tine_{i}', [(x, .020, .030), (x, .012, .110), (x, -.004, .140), (x, -.040, .143), (x, -.070, .130), (x, -.078, .030)], 4, .0018, (1, 0, 0))
    # What stands in it.
    plate = K.box('plate', (-.040, -.0055, .011), (.110, .0055, .255), white, .004, 2)
    parts.append(K.move(K.join(plate, K.box('plate_foot', (-.005, -.013, .055), (.075, -.004, .205), white, .003, 1)), (.045, -.205, 0), (0, 0, 0)))
    parts.append(K.move(K.revolve('red_cup', [(0, .011), (.030, .011), (.044, .200), (.041, .200), (.028, .016), (0, .016)], red, 32), (.080, -.140, 0)))
    parts.append(K.move(K.revolve('tumbler',
                                  [(0, .011), (.030, .011), (.036, .060), (.041, .180), (.0445, .182), (.0445, .192), (.040, .193), (.038, .188), (0, .188)],
                                  navy, 40), (-.070, -.178, 0)))
    parts.append(K.move(K.box('tumbler_lid', (-.030, -.010, .1885), (.030, .010, .1960), purple, .003, 2), (-.070, -.178, 0), (0, 0, 30)))
    parts.append(K.move(K.revolve('black_mug', [(0, .011), (.034, .011), (.040, .150), (.036, .150), (.030, .018), (0, .018)], black, 36), (-.156, -.165, 0)))
    parts.append(K.move(K.box('white_stick', (-.003, -.030, .1500), (.003, .034, .1560), white, .002, 2), (-.156, -.165, 0), (0, 0, -20)))
    parts.append(K.move(K.revolve('grey_box', [(0, .011), (.030, .011), (.034, .120), (.031, .120), (.027, .016), (0, .016)], grey, 24), (-.156, -.080, 0)))
    parts.append(K.move(K.revolve('press', [(0, .011), (.045, .011), (.048, .150), (.048, .176), (.030, .182), (0, .184)], grey, 36), (.150, -.040, 0)))
    parts.append(K.move(K.revolve('bottle', [(0, .011), (.034, .011), (.036, .230), (.030, .236), (0, .238)], black, 32), (.150, -.130, 0)))
    return parts


@K.model
def purple_bowl(r=.0575, height=.0440, foot=.0370, low=.0462, wall=.0019):
    """Small bowl of thin purple plastic with a steep side (radius `low` just above the rounded foot), standing on z = 0."""
    purple = K.material('play_kitchen_purple', (.66, .14, .76), .30)
    n, z0 = 8, .0075
    side = lambda s, off: (low+(r-low)*s+off, z0+(height-wall/2-z0)*s)
    out = [(foot-.003, 0), (foot, .0004), (low-.0042, .0024), (low-.0012, .0048)]+[side(k/n, 0) for k in range(n+1)]
    inn = [side(k/n, -wall) for k in range(n, -1, -1)]
    return [K.revolve('purple_bowl',
                      [(0, .0010), (foot-.006, .0010)]+out+[(r-wall/2, height)]+inn+[(low-.0062, .0046), (foot-.004, .0032), (0, .0030)],
                      purple, 96)]


@K.model
def yellow_dish(r=.0940, height=.0190, foot=.0520, floor=.0060, wall=.0022):
    """Shallow yellow plastic dish on a low foot ring, standing on z = 0."""
    yellow = K.material('play_kitchen_dish_yellow', (.80, .84, .12), .30)
    out = K.smooth([(foot+.002, .0030), (foot+.016, .0062), (r-.010, height-.0066), (r-.0004, height-.0014)], 5)
    inn = K.smooth([(r-wall, height-.0010), (r-.0115, height-.0045), (foot+.015, .0084), (foot-.004, floor), (.020, floor)], 5)
    return [K.revolve('yellow_dish', [(0, floor-.0024), (foot-.0040, floor-.0026), (foot-.0030, 0),
            (foot, 0)]+[tuple(p) for p in out]+[(r-wall/2, height)]+[tuple(p) for p in inn]+[(0, floor)], yellow, 112)]


@K.model
def play_sink_things(sill=.3370):
    """What stands about at the old sink under the window (wall_tap_sink, same origin) and stays there: hand soap on the sill, lotion in the corner, a kettle, a sponge and cutlery in the sink, a grey dish rack, papers and yellow gloves, a small white oven."""
    m = lambda name, rgb, rough=.5, metal=0.: K.material('play_kitchen_'+name, rgb, rough, metal)
    z, w = .0553, sill+.0014
    white, black, steel = m('cream', (.86, .86, .80), .4), m('black', (.03, .03, .035), .45), m('steel', (.50, .50, .50), .28, .9)
    yellow, grey = m('glove', (.85, .66, .06), .6), m('rack', (.24, .25, .29), .5)
    x, y = .035, -.062
    parts = [K.move(K.revolve('soap', [(0, 0), (.030, 0), (.0315, .002), (.0315, .012), (0, .012)], white, 40), (x, y, w)),
             K.move(K.revolve('label', [(0, .0122), (.0316, .0122), (.0316, .085), (0, .085)], m('label', (.62, .27, .13), .6), 40), (x, y, w)),
             K.move(K.revolve('soap_top', [(0, .0852), (.0315, .0852), (.0315, .098), (.025, .112), (.012, .116), (0, .116)], white, 32), (x, y, w)),
             K.move(K.join(K.revolve('pump', [(0, .1162), (.010, .1162), (.010, .130), (.004, .131), (.004, .152), (0, .152)], black, 20),
                           K.box('nose', (-.030, -.006, .147), (.008, .006, .156), black, .003, 2)), (x, y, w)),
             K.move(K.revolve('lotion', [(0, 0), (.034, 0), (.036, .004), (.036, .120), (.026, .142), (.010, .147), (0, .147)], white, 32),
                    (-.050, -.500, z)),
             K.move(K.join(K.revolve('lotion_pump', [(0, .1472), (.013, .1472), (.013, .168), (.005, .170), (.005, .192), (0, .192)], steel, 20),
                           K.box('nose_2', (-.050, -.007, .187), (.010, .007, .197), steel, .003, 2)), (-.050, -.500, z))]
    b = -.1150                                             # the floor of the sink
    k = K.revolve('kettle', [(0, 0), (.070, 0), (.080, .010), (.083, .035), (.074, .080), (.050, .112), (.034, .118), (0, .118)], steel, 56)
    K.join(k, K.sweep('spout', [(.055, 0, .075), (.078, 0, .098), (.092, 0, .116)], K.circle(.013, 16), steel, (0, 1, 0)))
    h = K.sweep('handle',
                K.smooth([(-.050, 0, .110), (-.055, 0, .150), (-.030, 0, .190), (.012, 0, .196), (.040, 0, .165), (.044, 0, .120)], 5),
                K.circle(.0085, 14), black, (0, 1, 0))
    parts += [K.move(k, (-.250, .060, b), (0, 0, -60)), K.move(h, (-.250, .060, b), (0, 0, -60))]
    parts += [K.move(K.box('sponge', (-.045, -.030, 0), (.045, .030, .018), m('sponge', (.76, .74, .10), .9), .004, 2),
                     (-.290, -.110, b),
                     (0, 0, 35)), K.move(K.box('blue_knife', (-.060, -.007, 0), (.060, .007, .004), m('blue', (.05, .32, .62), .4), .0015, 1),
                     (-.250, -.300, b+.004), (0, 0, 70)),
              K.move(K.revolve('green_cup', [(0, 0), (.026, 0), (.036, .085), (0, .085)], m('green', (.08, .42, .20), .4), 32),
                     (-.330, -.300, b+.050), (90, 0, 20))]
    parts += [K.box('oven', (-.330, .520, z), (-.030, .940, z+.240), white, .010, 2),
              K.box('oven_door', (-.342, .540, z+.030), (-.3302, .820, z+.215), m('oven_door', (.70, .70, .66), .25), .002, 1),
              K.box('paper', (-.330, .240, z), (-.060, .500, z+.012), white, .002, 1),
              K.move(K.extrude('glove', K.rounded_rect((-.07, -.045), (.07, .045), .03, 6), 0, .030, yellow, .012, 3), (-.250, .290, z+.0122), (0, 0, 40))]
    tray = K.box('rack', (-.470, -.900, z), (-.100, -.560, z+.105), grey, .010, 2)
    K.cut(tray, K.box('in', (-.458, -.888, z+.012), (-.112, -.572, z+.3), grey))
    return parts+[tray]+[K.box(f'wire_{i}', (-.4575, y, z+.0122), (-.1125, y+.004, z+.090), steel) for i, y in enumerate(np.linspace(-.86, -.60, 7))]


@K.model
def tall_kettle(low=.0760, top=.0595, height=.2060, reach=.142):
    """Tall electric kettle of brushed steel: a leaning body on a black foot, a flat lid with a dark knob, a big black handle towards +x with a water window under it. Standing on z = 0."""
    steel, dark, black = K.material('play_kitchen_kettle_steel', (.60, .60, .60), .26, .9), K.material('play_kitchen_kettle_foot', (.03, .03, .035), .5), K.material('play_kitchen_kettle_black', (.025, .025, .028), .32)
    f = lambda z: low+(top-low)*(z-.010)/(height-.010)
    z = np.linspace(.0110, height-.0015, 36)
    body = K.revolve('kettle', [(0, 0), (low-.0040, 0), (low+.0012, .0012), (low+.0012, .0085), (low, .0095)]+[(f(q), q) for q in z]+[(top-.0015, height), (top-.004, height+.0010), (.024, height+.0120), (0, height+.0125)], steel, 72)
    K.paint(body, dark, lambda c, n: c.z < .0092 or (c.x**2+c.y**2 < .022**2 and c.z > height))
    line = K.smooth([(f(height-.022)-.004, 0, height-.022), (f(height-.022)+.030, 0, height-.026), (reach-.026, 0, height-.055), (reach-.010, 0, height-.100), (reach-.026, 0, .058), (f(.030)+.012, 0, .026), (f(.024)-.004, 0, .022)], 5)
    ring = [(.0125*abs(cos(a))**.7*(1 if cos(a) > 0 else -1), .0085*abs(sin(a))**.7*(1 if sin(a) > 0 else -1)) for a in (2*pi*k/20 for k in range(20))]
    handle = K.sweep('handle', line, ring, black, up=(0, 1, 0))
    spout = K.loft('spout', [[(f(q)-.004+d, s*w, q) for d, s in ((0, -1), (r, -.25), (r, .25), (0, 1))] for q, r, w in ((height-.034, .002, .010), (height-.012, .014, .018), (height-.001, .020, .020))], steel)
    K.join(body, handle)
    K.join(body, K.move(spout, rot=(0, 0, 180)))
    return [body]


@K.model
def bean_bowl(rgb=(.85, .36, .0), level=.0100, r=.0570, h=.0440, low=.0395):
    """The child's bowl of checkerboard_lab.py with a thin layer of lentils and coffee beans on its floor, of one piece."""
    food = K.material('checkerboard_beans', rough=.6, image=_beans(K.TEX/'checkerboard_beans.jpg'))
    beans = K.revolve('beans', [(0, .0078), (low-.0030, .0078), (low-.0022, level-.0008), (low-.0030, level), (0, level)], food, 48)
    K.fit_uv(beans, (-.055, -.055), (.055, .055))
    return [kalas_bowl(rgb, r, h, low)[0], beans]


@K.model
def lab_things():
    """What else stands on the workshop table with the kettle and is not moved, in the arm's frame with z = 0 on the table: two paper cups, the stacked bowls, a jar, a plush pumpkin on a red plate, a purple bottle, a beige cup, a coffee filter box, a bag of toy bricks, speakers, a red marker."""
    m = lambda name, rgb, rough=.5, metal=0.: K.material('play_kitchen_l_'+name, rgb, rough, metal)
    white, purple, black, beige, clear = m('white', (.90, .90, .88)), m('soap', (.10, .03, .22), .15), m('black', (.02, .02, .022), .4), m('beige', (.66, .62, .55)), m('clear', (.74, .72, .78), .15)
    cup = lambda name, x, y, r=.0405, foot=.0280, h=.0970, mat=white: K.move(K.revolve(name, [(0, .003), (foot-.003, .003), (foot-.002, 0), (foot, 0), (r-.0012, h-.003), (r, h-.0015), (r-.0004, h), (r-.0022, h-.0005), (foot-.0015, .0055), (0, .0055)], mat, 48), (x, y, .0001))
    dish = lambda name, z, rgb: K.move(K.revolve(name, [(0, .001), (.036, .001), (.037, 0), (.041, 0), (.0578, .0425), (.0575, .0432), (.0565, .0428), (.0400, .006), (0, .006)], m(name, rgb, .25), 64), (.5772, -.0399, z))
    parts = [cup('cup_a', .3710, -.0472), cup('cup_b', .3702, -.1242), dish('green_bowl', .0001, (.13, .33, .09)), dish('plum_bowl', .0105, (.30, .06, .20)), cup('jar', .4616, -.1139, .0406, .0380, .0650), cup('beige', .605, -.262, .0460, .0330, .1200, beige),
             K.move(K.revolve('soil', [(0, .030), (.0355, .030), (.0358, .044), (0, .046)], m('soil', (.05, .035, .025), .95), 40), (.4616, -.1139, .005))]
    red = K.revolve('red_plate', [(0, 0), (.080, 0), (.084, .003), (.120, .013), (.1205, .016), (.112, .016), (.080, .006), (0, .006)], m('red', (.50, .018, .014), .25), 72)
    orange = m('plush', (.78, .34, .0), .95)
    parts += [K.move(red, (.7300, -.0350, .0001)), K.move(K.revolve('pumpkin', [(.068*max(np.cos(a), 0)**.75, .052+.0455*np.sin(a)) for a in np.linspace(-pi/2, pi/2, 21)], orange, 56), (.7300, -.0350, 0))]
    parts += [K.move(K.revolve('soap', [(0, 0), (.0250, 0), (.0270, .002), (.0270, .1080), (0, .1080)], purple, 40), (.4387, -.1969, .0001)), K.move(K.revolve('soap_top', [(0, .1082), (.0270, .1082), (.0265, .116), (.014, .132), (.013, .150), (.0045, .151), (.0045, .170), (0, .170)], clear, 32), (.4387, -.1969, .0001)),
              K.move(K.box('nose', (-.034, -.005, .1605), (.006, .005, .1695), white, .002, 1), (.4387, -.1969, .0101))]
    box = K.box('filter_box', (0, 0, 0), (.112, .113, .160), m('carton', (.86, .85, .80), .7), .002, 1)
    K.paint(box, m('carton_top', (.55, .60, .36), .7), lambda c, n: c.z > .156 or n.z > .5)
    parts.append(K.move(box, (.5663, .3649, .0001), (0, 0, -23)))
    toys = K.loft('toys', [[(x*a+.0, y*b, q) for x, y in K.rounded_rect((-1, -1), (1, 1), .45, 6)] for q, a, b in ((0, .110, .125), (.012, .120, .135), (.030, .118, .133), (.20, .090, .125), (.245, .050, .120), (.255, .045, .118))], m('toy_red', (.62, .08, .05), .3))
    K.paint(toys, m('toy_orange', (.80, .30, .02), .3), lambda c, n: c.z < .03)
    K.paint(toys, m('toy_green', (.10, .50, .14), .3), lambda c, n: c.z > .20)
    K.paint(toys, m('toy_blue', (.05, .22, .62), .3), lambda c, n: .03 < c.z < .20 and int(np.floor(c.x/.04)+np.floor(c.y/.045)+np.floor(c.z/.045)) % 3 == 0)
    K.paint(toys, m('toy_yellow', (.80, .62, .08), .3), lambda c, n: .03 < c.z < .20 and int(np.floor(c.x/.04)+np.floor(c.y/.045)+np.floor(c.z/.045)) % 3 == 1)
    parts.append(K.move(toys, (.8000, .6200, .0001), (0, 0, 8)))
    for i, (x, y) in enumerate(((.4180, -.3700), (.5100, -.3300))):
        parts.append(K.move(K.box(f'speaker_{i}', (-.022, -.045, 0), (.022, .045, .180), black, .008, 2), (x, y, .0001), (0, 0, -24)))
    return parts+[K.move(K.sweep('marker', [(0, 0, .0085), (.135, 0, .0085)], K.circle(.0083, 16), m('marker', (.70, .05, .04), .3), (0, 0, 1)), (.5072, .5661, .0001), (0, 0, -31))]
