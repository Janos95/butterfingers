"""Furniture and rooms of DROID's IPRL recordings in a small flat (89b42cd2) and in a white kitchen (w026bb9b). Sizes from both room cameras, fitted together; the sims say which frame."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.doors import _maple as _grain
from models.lab_tableware import _weave


def _face(name, half, top, bottom, mat, x=0., thick=.020):
    """Drawer front of the oak chest: under the top edge a routed groove for the fingers. x = 0 is its face, it looks towards -x."""
    line = [(x, bottom), (x+thick, bottom), (x+thick, top), (x+.001, top), (x+.001, top-.012), (x+.011, top-.014), (x+.011, top-.034), (x, top-.043)]
    ob = K.extrude(name, line[::-1], -half, half, mat, .0008, 1, 'xzy')
    K.box_uv(ob, .9)
    for d in ob.data.uv_layers['UVMap'].data:
        d.uv = d.uv[1], d.uv[0]
    return ob


@K.model
def closet_room(ground=-.800, h=1.55, day=9.):
    """The room around the oak chest, in its frame: sliding door on the left, white pillar on the right, bookshelf, carpet, a chair and the end of a kitchen counter."""
    wall, door = K.material('room_wall', (.78, .80, .62), .85), K.material('closet_door', (.84, .86, .66), .6)
    carpet = K.material('dot_carpet_flat', rough=.98, image=_weave(K.TEX/'carpet_flat.jpg', [.27, .27, .21], [.13, .14, .105], 12))
    oak = K.material('oak_shelf', rough=.45, image=_grain(K.TEX/'oak_front_flat.jpg', (206, 156, 98), (11, 12, 11)))
    dark = K.material('skirting_flat', (.16, .14, .09), .7)
    black, lamp = K.material('chair_seat_flat', (.12, .12, .11), .9), K.material('room_lamp', (1., .95, .80), .5, emit=day)
    x0, x1, y0, y1 = -2.6, .75, -2.4, 1.9
    parts = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground-.0005), carpet, .8, 0),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), wall),
             K.box('wall_far', (.62, y0, ground), (.72, y1, h-.0005), wall),
             K.box('wall_l', (x0, y1, ground), (x1, y1+.1, h-.0005), wall),
             K.box('wall_r', (x0, y0-.1, ground), (x1, y0, h-.0005), wall),
             K.box('wall_back', (x0-.1, y0, ground), (x0, y1, h-.0005), wall),
             K.box('door', (-.160, .395, ground+.012), (-.125, 1.30, h-.05), door, .002, 1),
             K.box('door_frame', (-.175, 1.302, ground), (-.07, 1.895, h-.001), door, .002, 1),
             K.box('pillar', (-.172, -.48, ground+.0805), (.60, -.348, h-.001), door, .002, 1),
             K.box('pillar_foot', (-.178, -.486, ground), (.60, -.3425, ground+.080), dark, .001, 1)]
    ring = K.revolve('door_cup', [(0, 0), (.020, 0), (.022, .003), (.027, .003), (.027, .001), (.027, -.001), (0, -.001)],
                     K.material('door_cup', (.25, .25, .26), .3, .7), 24)
    parts.append(K.move(ring, (-.1616, .4747, .2243), (0, -90, 0)))
    # Bookshelf left behind the arm, clothes in the closet.
    bx, by = -.75, 1.55
    parts += [K.box(f'shelf_{i}', (bx-.45, by, z), (bx+.45, by+.30, z+.018), oak, .001,
                    1) for i, z in enumerate((ground+.05, ground+.36, ground+.68, ground+1.0))]
    parts += [K.box(f'shelf_side_{i}', (x, by, ground), (x+.018, by+.30, ground+1.02), oak, .001, 1) for i, x in enumerate((bx-.469, bx+.4505))]
    r = np.random.default_rng(5)
    for i, z in enumerate((ground+.0685, ground+.3785, ground+.6985)):
        x = bx-.43
        for k in range(9):
            t = r.uniform(.02, .05)
            c = [(.10, .12, .18), (.45, .10, .08), (.70, .68, .60), (.12, .25, .16), (.2, .2, .2)][int(r.integers(5))]
            parts.append(K.box(f'book_{i}_{k}', (x, by+.03, z), (x+t, by+.24, z+r.uniform(.17, .25)), K.material(f'book_{c[0]}', c, .6), .001, 1))
            x += t+.002+(.04 if k == 4 else 0)
    parts += [K.box(f'coat_{i}', (.12+.0*i, .42+.07*i, -.35), (.55, .47+.07*i, .45),
                    K.material(f'coat_{i % 3}', ((.10, .11, .13), (.17, .19, .23), (.07, .07, .08))[i % 3], .95), .02,
                    2) for i in range(7)]
    # Counter and chair at the kitchen end, right behind the arm.
    parts += [K.slab('counter', (-.35, -2.3, .03), (.45, -1.55, .065), oak, .9, .003),
              K.box('counter_body', (-.30, -2.3, ground), (.40, -1.60, .0298), oak, .002, 1),
              K.box('oven', (-.05, -2.1, .0652), (.35, -1.75, .30), black, .01, 2),
              K.box('seat', (-.95, -1.75, -.36), (-.52, -1.32, -.30), black, .015, 2)]
    parts += [K.box(f'chair_leg_{i}', (x, y, ground), (x+.035, y+.035, -.3602), oak, .002,
                    1) for i, (x, y) in enumerate(((-.94, -1.74), (-.565, -1.74), (-.94, -1.365), (-.565, -1.365)))]
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, h-.035), (x+.25, y+.25, h-.0008), lamp) for i, (x, y) in enumerate(((-.9, -.9), (-.9, .75), (-2.0, 0.)))]
    return parts


def _floor_tiles(path):
    """Beige floor tiles, 2 by 2 in one picture, with pale joints."""
    n = 1024
    a = T._mix([.50, .40, .29], [.62, .51, .38], np.clip(.6*T._noise(n, n, (7, 7), 51)+.4*T._noise(n, n, (40, 40), 52), 0, 1))
    for r in range(2):
        for c in range(2):
            a[r*n//2:(r+1)*n//2, c*n//2:(c+1)*n//2] *= .95+.05*((r+2*c) % 3)
        for k in range(-3, 4):
            a[(r*n//2+k) % n] = a[:, (r*n//2+k) % n] = [.40, .33, .25]
    return T._save(path, a)


def _bar(name, x, y0, y1, z, mat, out=.030, r=.0060, up=False):
    """Steel bar handle on two posts, on a front at x, along y (or along z from y0 to y1 at the place z)."""
    p = (lambda t: (x-out, z, t)) if up else (lambda t: (x-out, t, z))
    parts = [K.sweep(name, [p(t) for t in np.linspace(y0, y1, max(2, round((y1-y0)/.010)+1))], K.circle(r, 14), mat, (1, 0, 0))]
    for i, t in enumerate((y0+.17*(y1-y0), y1-.17*(y1-y0))):
        a = p(t)
        parts.append(K.sweep(f'{name}_post{i}', [(x-out+r+.0003, *a[1:]), (x-.0003, *a[1:])], K.circle(.0040, 10), mat, (0, 0, 1)))
    return parts


def _cutlery(corner, top, under, wx, ground, beech, stone, steel, shell, dark, coil, glass, white, wall):
    """The counter round the corner of kitchen_drawers: a front 505 mm wide with a 205 mm steel bar and a deep drawer behind it, wooden cutlery tray in it; a door below; on top microwave, toaster, chopper, paper roll.
    The front's plane is y = corner-.025. Measured: fronts, gaps, bars, the counter's corners and the drawer's ends in both room cameras (5 to 15 mm), checked by where the finger tips meet the front."""
    f, foot, x0, x1 = corner-.025, ground+.105, -.5875, -.0830                                          # plane of the fronts, their ends
    tray = K.material('tray_pine', rough=.5, image=_grain(K.TEX/'beech_front_flat.jpg', (222, 176, 120), (7, 8, 9)))
    in0, in1 = x0+.018, x1-.012                                                                         # the opening
    back = f-.560
    k = [K.box('ret_right', (-.612, back, foot), (in0-.0003, f-.0185, under-.0003), beech, .001, 1),
         K.box('ret_mid', (in0, back, foot), (in1, f-.0185, -.0990), dark),
         K.box('ret_behind', (in0, back, -.0987), (in1, back+.05, under-.0003), dark),
         K.box('ret_left', (in1+.0003, back, foot), (wx-.001, f-.0185, under-.0003), beech),
         K.box('ret_toe', (-.600, back+.01, ground), (wx-.001, f-.065, foot-.0003), dark),
         K.slab('ret_door', (x0+.0015, f-.018, foot+.004), (x1-.0015, f, -.0872), beech, .9, .001, 1),
         K.slab('ret_filler', (x1+.0015, f-.018, foot+.004), (-.0005, f, .0414), beech, .9, .001, 1)]
    k += [K.sweep('ret_bar', [(-.5415, f+.030, z) for z in np.linspace(-.325, -.120, 21)], K.circle(.0060, 14), steel, (1, 0, 0))]
    k += [K.sweep(f'ret_post_{i}', [(-.5415, f+.0003, z), (-.5415, f+.0237, z)], K.circle(.0040, 10), steel, (0, 0, 1)) for i, z in enumerate((-.290, -.155))]

    # On the counter, from left to right as the person at it sees them.
    z, turn = top+.0003, lambda ob, x, y, a: K.move(ob, (x, y, z), (0, 0, a))
    k += [turn(K.revolve('chopper', [(0, 0), (.072, 0), (.075, .020), (.066, .080), (.062, .085), (.062, .150), (.050, .160), (0, .160)], coil, 32),
               .520, -1.000, 0),
          turn(K.box('toaster', (-.085, -.140, .012), (.085, .140, .190), steel, .025, 4), .500, -1.270, 10),
          turn(K.box('toaster_foot', (-.075, -.130, 0), (.075, .130, .0117), coil), .500, -1.270, 10),
          turn(K.revolve('paper_roll', [(0, 0), (.055, 0), (.055, .280), (.020, .280), (.020, .278), (0, .278)], white, 32), .565, -1.500, 0)]
    m = [K.box('mw', (0, -.260, .010), (.330, .260, .290), coil, .004, 2),
         K.box('mw_door', (-.0150, -.130, .014), (-.0003, .258, .286), steel, .002, 1),
         K.box('mw_glass', (-.0165, -.085, .055), (-.0152, .220, .245), glass),
         K.box('mw_side', (-.0150, -.258, .014), (-.0003, -.1305, .286), glass, .002, 1),
         K.box('mw_grip', (-.0420, -.120, .040), (-.0300, -.106, .260), steel, .002, 1),
         K.box('mw_foot', (.02, -.24, 0), (.31, .24, .0097), coil)]
    k += [turn(ob, .240, -1.660, -60.) for ob in m]
    k += [turn(K.box('coffee', (-.060, -.110, 0), (.060, .110, .240), coil, .015, 3), -.110, -1.900, 0),
          turn(K.revolve('jug', [(0, 0), (.060, 0), (.075, .200), (.071, .200), (.056, .006), (0, .006)], glass, 32), -.320, -1.900, 0)]

    # The drawer, drawn shut: front, bar, white sides, dark bottom, tray with five long rooms and spoons, forks and knives.
    s0, s1, y1, y0 = in0+.010, in1-.010, f-.0163, f-.470
    d = [K.slab('wide_front', (x0+.0015, f-.016, -.0838), (x1-.0015, f, .0414), beech, .9, .001, 1),
         K.sweep('cut_bar', [(x, f+.030, 0.) for x in np.linspace(-.4375, -.2330, 42)], K.circle(.0060, 14), steel, (0, 1, 0))]
    d += [K.sweep(f'cut_post_{i}', [(x, f-.0003, 0.), (x, f+.0243, 0.)], K.circle(.0040, 10), steel, (0, 0, 1)) for i, x in enumerate((-.4030, -.2680))]
    d += [K.box('cut_l', (s1-.013, y0, -.074), (s1, y1, .022), shell, .002, 2),
          K.box('cut_r', (s0, y0, -.074), (s0+.013, y1, .022), shell, .002, 2),
          K.box('cut_back', (s0+.0133, y0, -.074), (s1-.0133, y0+.013, .022), shell),
          K.box('cut_floor', (s0+.0133, y0+.0133, -.074), (s1-.0133, y1, -.062), coil)]
    a, b, c, e, t, lo, hi = s1-.016-.330, s1-.016, y0+.080, y1-.006, .007, -.0617, -.012                # the tray: ends across and along, wall, bottom, rim
    d += [K.box('tray_floor', (a, c, lo), (b, e, lo+.006), tray)]+[K.box(f'tray_{i}', (x, c, lo+.0063), (x+t, e, hi), tray,
                .001, 1) for i, x in enumerate(np.linspace(a, b-t, 6))]
    d += [K.box(f'tray_end_{i}_{j}', (x+t+.0003, y, lo+.0063), (x+(b-a-t)/5-.0003, y+t, hi),
                tray) for i, y in enumerate((c, e-t)) for j, x in enumerate(np.linspace(a, b-t, 6)[:5])]
    w = (b-a-t)/5
    for i, (mat, wide, n) in enumerate(((coil, .012, 2), (steel, .016, 3), (steel, .012, 3), (steel, .020, 2), (coil, .010, 2))):
        for j in range(n):
            x, y, zz = a+w*(i+.5)+t/2+.013*(j-(n-1)/2), c+.05+.012*j, lo+.0066
            d.append(K.box(f'piece_{i}_{j}', (x-wide*.25, y, zz), (x+wide*.25, y+.150, zz+.004), mat, .001, 1))
            d.append(K.move(K.revolve(f'head_{i}_{j}', [(0, 0), (wide*.6, 0), (wide*.7, .003), (0, .005)], mat, 20), (x, y+.150+wide*.9, zz)))
    return k, K.gather('wide_drawer', d)


@K.model
def kitchen_drawers(ground=-.822, towel=False, cutlery=False):
    """Kitchen run of a small flat: brown granite counter, beech fronts with steel bar handles, the top drawer of the left column slides out; stove, sink, dish rack, wall cabinets.
    x points into the counter, x = 0 is the plane of the fronts; y = 0 the stove-side end and z = 0 the middle of the top drawer's handle; the run goes on towards -y.
    cutlery: instead of it the wide cutlery drawer round the corner slides out, towards +y (DROID IPRL+89b42cd2+2023-11-27-18h-26m-22s, measured there: _cutlery)."""
    from models.motions import _gold_granite
    beech = K.material('beech_front', rough=.42, image=_grain(K.TEX/'beech_front_flat.jpg', (222, 176, 120), (7, 8, 9)))
    stone = K.material('gold_granite', rough=.30, image=_gold_granite(K.TEX/'gold_granite.jpg'))
    steel, sink = K.material('bar_steel', (.62, .62, .60), .30, .85), K.material('sink_steel', (.55, .54, .52), .32, .85)
    white, shell = K.material('stove_white', (.86, .87, .84), .25), K.material('drawer_white', (.80, .80, .78), .45)
    black, coil = K.material('rack_black', (.025, .025, .028), .30), K.material('coil_black', (.05, .05, .05), .55)
    wall, dark = K.material('kitchen_wall_flat', (.62, .55, .43), .9), K.material('toe_dark', (.09, .07, .05), .8)
    glass = K.material('oven_glass', (.13, .14, .13), .12)
    orange = K.material('scissors_orange', (.90, .20, .04), .45)
    liner = K.material('drawer_liner', rough=.95, image=_weave(K.TEX/'liner_flat.jpg', [.50, .50, .50], [.36, .36, .37], 21))
    floor, mat = K.material('floor_tiles_flat', rough=.45, image=_floor_tiles(K.TEX/'floor_tiles_flat.jpg')), K.material('door_mat', (.075, .078, .08), .95)
    cloth, lamp = K.material('towel_blue', (.44, .60, .74), .95), K.material('kitchen_lamp', (1., .90, .72), .5, emit=11.)
    plate = K.material('plate_white', (.88, .89, .87), .2)
    top, under, wx, corner = .0779, .0452, .655, -1.222 if cutlery else -1.240
    y0, y1 = -.2495, .0445                               # the drawer column
    foot = ground+.105
    parts = [K.slab('top_front', (-.028, corner, under), (.105, y1, top), stone, 1.6, .003),
             K.slab('top_back', (.505, corner, under), (wx-.0005, y1, top), stone, 1.6, 0),
             K.slab('top_left', (.1055, -.415, under), (.5045, y1, top), stone, 1.6, 0),
             K.slab('top_right', (.1055, corner, under), (.5045, -1.020, top), stone, 1.6, 0),
             K.slab('top_return', (-.638 if cutlery else -1.10, corner-(.888 if cutlery else .68), under), (wx-.0005, corner-.0005, top), stone, 1.6, .003),
             K.slab('splash', (wx-.022, corner, top+.0003), (wx-.0005, y1, top+.10), stone, 1.6, .002)]
    # Sink: a basin of steel sheet in the opening.
    parts += [K.box('basin_floor', (.110, -1.015, -.105), (.500, -.420, -.100), sink),
              K.box('basin_a', (.1057, -1.0195, -.105), (.1097, -.4155, top+.002), sink),
              K.box('basin_b', (.5003, -1.0195, -.105), (.5043, -.4155, top+.002), sink),
              K.box('basin_c', (.1100, -.4197, -.105), (.5000, -.4157, top+.002), sink),
              K.box('basin_d', (.1100, -1.0193, -.105), (.5000, -1.0153, top+.002), sink)]
    # Carcass round the drawer that opens, the rest solid.
    parts += [K.box('side_a', (.0185, y1-.0165, foot), (wx-.001, y1, under-.0003), beech),
              K.box('side_b', (.0185, y0, foot), (wx-.001, y0+.0165, under-.0003), beech),
              K.box('below', (.0185, y0+.0168, foot), (wx-.001, y1-.0168, -.0980), dark),
              K.box('behind', (.560, y0+.0168, -.0975), (wx-.001, y1-.0168, under-.0003), dark),
              K.box('body', (.0185, corner-.0003, foot), (wx-.001, y0-.0003, -.110), beech),
              K.box('body_top', (.0185, corner-.0003, -.1097), (.1050, y0-.0003, under-.0003), beech),
              K.box('toe', (.065, corner+.05, ground), (wx-.001, y1, foot-.0003), dark),
              K.box('return', (-1.06, corner-.66, foot), (wx-.001, corner-.0195, under-.0003), beech),
              K.box('return_toe', (-1.05, corner-.65, ground), (wx-.001, corner-.075, foot-.0003), dark)][:7 if cutlery else 9]
    g = .0015
    parts += [K.slab('front_2', (0, y0+g, -.3745), (.018, y1-g, -.0872), beech, .9, .001, 1),
              K.slab('front_3', (0, y0+g, foot+.004), (.018, y1-g, -.3777), beech, .9, .001, 1),
              K.slab('false', (0, corner+.02, -.0425), (.018, y0-g, .0414), beech, .9, .001, 1),
              K.slab('door_a', (0, -.6785, foot+.004), (.018, y0-g, -.0455), beech, .9, .001, 1),
              K.slab('door_b', (0, -1.105, foot+.004), (.018, -.6815, -.0455), beech, .9, .001, 1),
              K.slab('filler', (0, corner+.02, foot+.004), (.018, -1.108, -.0455), beech, .9, .001, 1)]
    parts += _bar('bar_2', 0, -.2045, 0., -.1265, steel)+_bar('bar_3', 0, -.2045, 0., -.4169, steel)+_bar('bar_a', 0, -.288,
                  -.081, -.620, steel, up=True)+_bar('bar_b', 0, -.288, -.081, -.708, steel, up=True)
    parts += [K.slab(f'return_door_{i}', (-.46*i-.45, corner-.0190, foot+.004), (-.46*i, corner-.001, .0414), beech, .9,
                     .001, 0) for i in range(0 if cutlery else 2)]

    # The drawer: front, steel bar, white metal sides, grey liner, two pairs of orange scissors, black clips and a tin.
    a, b, s = .0163, .478, y1-.0290
    r = y0+.0290
    d = [K.slab('drawer', (0, y0+g, -.0838), (.016, y1-g, .0414), beech, .9, .001, 1)]+_bar('bar_1', 0, -.2045, 0., 0., steel)
    d += [K.box('box_l', (a, s-.013, -.074), (b, s, .012), shell, .002, 2),
          K.box('box_r', (a, r, -.074), (b, r+.013, .012), shell, .002, 2),
          K.box('box_back', (b-.013, r+.0133, -.074), (b, s-.0133, .030), shell),
          K.box('box_floor', (a, r+.0133, -.074), (b-.0133, s-.0133, -.062), shell),
          K.slab('liner', (a+.002, r+.015, -.0618), (b-.016, s-.015, -.0588), liner, 6., 0)]

    def ring(name, x, y, rx, ry, turn, mat, w=.0065, h=.012, z=-.0585):
        c, q = cos(radians(turn)), sin(radians(turn))
        p = [(x+c*rx*cos(t)-q*ry*sin(t), y+q*rx*cos(t)+c*ry*sin(t), z+h/2) for t in np.linspace(0, 2*pi, 25)[:-1]]
        outer = [(x+c*(rx+w)*cos(t)-q*(ry+w)*sin(t), y+q*(rx+w)*cos(t)+c*(ry+w)*sin(t)) for t in np.linspace(0, 2*pi, 25)[:-1]]
        return K.cut(K.extrude(name+'_o', outer, z, z+h, mat), K.extrude(name+'_i', [(u[0], u[1]) for u in p], z-.01, z+h+.01, mat))

    def stick(name, x, y, length, wide, turn, mat, h=.008, z=-.0585):
        c, q = cos(radians(turn)), sin(radians(turn))
        put = lambda u, v: (x+c*u-q*v, y+q*u+c*v)
        return K.extrude(name, [put(0, -wide/2), put(length, -wide/2*.55), put(length, wide/2*.55), put(0, wide/2)], z, z+h, mat)
    d += [ring('grip_a', .060, -.085, .030, .016, 12, orange),
          ring('grip_b', .075, -.045, .030, .016, -10, orange, z=-.0585),
          stick('arm_a', .108, -.075, .115, .020, 14, orange),
          stick('arm_b', .118, -.052, .150, .016, -4, orange, z=-.0502),
          stick('blade_a', .222, -.047, .110, .018, 14, steel, .003), ring('grip_c', .205, -.130, .022, .014, 40, coil),
          stick('clip', .150, -.185, .070, .030, 60, coil, .014), stick('clip_b', .270, -.120, .050, .034, 100, coil, .016),
          K.move(K.revolve('tin', [(0, 0), (.022, 0), (.022, .022), (0, .022)], coil, 24), (.300, -.030, -.0585))]
    drawer = K.gather('drawer', d)

    # Stove.
    sy0, sy1, sx = .049, .809, -.030
    parts += [K.box('stove_body', (.012, sy0, ground+.02), (wx-.004, sy1, top-.0203), white, .003, 2),
              K.box('stove_top', (sx+.005, sy0, top-.020), (wx-.004, sy1, top+.012), white, .006, 3),
              K.box('stove_back', (wx-.090, sy0, top+.0123), (wx-.004, sy1, top+.190), white, .012, 3),
              K.box('oven_door', (sx+.004, sy0+.004, ground+.245), (.0115, sy1-.004, top-.066), white, .006, 3),
              K.box('oven_window', (sx+.0015, sy0+.13, ground+.36), (sx+.0037, sy1-.13, top-.215), glass),
              K.box('oven_drawer', (sx+.004, sy0+.004, ground+.045), (.0115, sy1-.004, ground+.238), white, .006, 3)]
    parts.append(K.sweep('oven_bar', [(sx+.0036, sy0+.03, top-.105), (sx-.034, sy0+.055, top-.103),
            (sx-.040, sy0+.20, top-.103), (sx-.042, (sy0+sy1)/2, top-.103), (sx-.040, sy1-.20, top-.103),
            (sx-.034, sy1-.055, top-.103), (sx+.0036, sy1-.03, top-.105)],
                         [(.012*u, .016*v) for u, v in ((-1, -.6), (-.6, -1), (.6, -1), (1, -.6), (1, .6), (.6, 1), (-.6, 1), (-1, .6))], white, (0, 0, 1)))
    parts += [K.box(f'vent_{i}', (sx+.0030, y, top-.052+.010*k), (sx+.0046, y+.10, top-.047+.010*k),
                    dark) for i, y in enumerate((sy0+.13, sy0+.29, sy0+.45)) for k in (0, 1)]
    for i, (x, y, q) in enumerate(((.16, sy0+.18, .075), (.16, sy1-.20, .100), (.42, sy0+.20, .100), (.42, sy1-.18, .075))):
        parts.append(K.move(K.revolve(f'pan_{i}', [(0, 0), (q+.012, 0), (q+.012, .002), (0, .002)], steel, 40), (x, y, top+.0123)))
        for k in range(4):
            u = q*(1-.24*k)
            parts.append(K.move(K.cut(K.revolve(f'coil_{i}_{k}', [(0, 0), (u, 0), (u, .008), (0, .008)], coil, 40),
                                      K.revolve(f'coil_h_{i}_{k}', [(0, -.01), (u-.011, -.01), (u-.011, .02), (0, .02)], coil, 40)), (x,
                                      y, top+.0146)))
    parts += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.022, 0), (.018, .020), (0, .020)], white, 20),
                     (wx-.0903, y, top+.120), (0, -90, 0)) for i, y in enumerate((sy0+.06, sy0+.13, sy1-.13, sy1-.06))]
    parts.append(K.box('clock', (wx-.0915, sy0+.31, top+.100), (wx-.0903, sy1-.31, top+.145), glass))

    # Dish rack with plates, pan and glass boxes.
    z = top+.0003
    parts += [K.box('tray', (.105, -.400, z), (.520, -.105, z+.075), black, .012, 3)]
    for i, (x, y) in enumerate(((.115, -.385), (.115, -.120), (.505, -.385), (.505, -.120))):
        parts.append(K.box(f'rack_post_{i}', (x-.006, y-.006, z+.0753), (x+.006, y+.006, z+.270), black))
    parts += [K.box('rack_a', (.109, -.391, z+.2703), (.511, -.379, z+.280), black), K.box('rack_b', (.109, -.126, z+.2703), (.511, -.114, z+.280), black)]
    parts += [K.box(f'rack_{i}', (x-.003, -.3787, z+.2705), (x+.003, -.1263, z+.2765), black) for i, x in enumerate(np.linspace(.115, .505, 9))]
    parts += [K.box(f'rack_wire_{i}', (.1125, y-.002, z+.0753), (.1165, y+.002, z+.2700), black) for i, y in enumerate(np.linspace(-.355, -.150, 7))]
    parts += [K.box('cutlery', (.060, -.375, z+.120), (.1085, -.270, z+.262), black, .006, 2)]
    parts += [K.sweep(f'fork_{i}', [(.085, -.355+.014*i, z+.2625), (.080+.004*(i % 3), -.360+.016*i, z+.350+.012*(i % 2))],
                      K.circle(.0045, 8), (steel, coil)[i % 2], (1, 0, 0)) for i in range(6)]
    sheet = lambda name, w, h, t: K.box(name, (-t/2, -w/2, 0), (t/2, w/2, h), plate, .003, 2)
    parts += [K.move(sheet('plate_a', .235, .235, .012), (.170, -.235, z+.310), (28, 0, 0)),
              K.move(sheet('plate_b', .27, .27, .012), (.300, -.250, z+.320), (-32, 0, 0))]
    pan = K.revolve('pan', [(0, 0), (.100, 0), (.135, .045), (.131, .045), (.098, .004), (0, .004)], coil, 40)
    parts += [K.move(pan, (.430, -.235, z+.345), (0, -62, 0)), K.box('pan_grip', (.395, -.500, z+.305), (.420, -.395, z+.330), orange, .006, 2)]
    parts += [K.box('glass_box', (.150, -.370, z+.0755), (.330, -.200, z+.165), K.material('glass_blue', (.42, .52, .56), .15), .012, 2)]

    # Towel over the edge of the sink and the counter.
    outer = [(.200, top-.060), (.165, top+.010), (.125, top+.024), (.060, top+.022), (-.010, top+.020), (-.040, top+.010),
             (-.050, top-.030), (-.048, -.060), (-.050, -.130)]
    inner = [(-.036, -.130), (-.035, -.060), (-.0345, top-.030), (-.031, top+.0010), (-.026, top+.0040), (.060, top+.0045),
             (.120, top+.0045), (.150, top-.010), (.186, top-.062)]
    if towel:
        parts.append(K.extrude('towel', outer+inner, -.600, -.395, cloth, .002, 1, 'xzy'))
    else:
        parts += [K.box(f'towel_{i}', (.52, y, top+.0003), (.628, y+.16, top+.03), cloth, .010, 2) for i, y in enumerate((-.95, -.76))]
    # Wall, wall cabinets, hood, toaster on the return, air fryer left of the stove, fridge, far door, mat.
    h, far, back = 1.62, 2.15, -2.60
    near = 2.4 if cutlery else .68                       # how far behind the corner the room ends
    parts += [K.box('wall_x', (wx, corner-near-.02, ground), (wx+.10, far, h), wall),
              K.box('wall_y', (back, corner-near-.12, ground), (wx-.0005, corner-near-.0005, h), wall),
              K.box('wall_far', (back, far, ground), (wx, far+.10, h), K.material('far_wall', (.80, .77, .68), .9)),
              K.box('wall_back', (back-.1, corner-near-.02, ground), (back, far, h), wall),
              K.slab('floor', (back-.1, corner-near-.12, ground-.06), (wx+.1, far+.1, ground-.0005), floor, 1.15, 0),
              K.box('ceiling', (back-.1, corner-near-.12, h), (wx+.1, far+.1, h+.06), wall),
              K.slab('upper_r', (.320, corner-.67, top+.52), (wx-.0005, y1-.003, h-.0005), beech, .9, .002, 1),
              K.slab('upper_l', (.320, sy1+.003, top+.52), (wx-.0005, 1.21, h-.0005), beech, .9, .002, 1),
              K.slab('upper_m', (.320, sy0, top+.72), (wx-.0005, sy1, h-.0005), beech, .9, .002, 1),
              K.box('hood', (.150, sy0, top+.565), (wx-.0005, sy1, top+.7195), white, .010, 2),
              K.slab('counter_l', (-.028, sy1+.005, under), (wx-.0005, 1.21, top), stone, 1.6, .003),
              K.slab('front_l', (0, sy1+.008, foot), (wx-.001, 1.21, under-.0003), beech, .9, .001, 1),
              K.slab('tall', (-.02, 1.212, ground), (wx-.0005, 1.30, h-.0005), beech, .9, .002, 0),
              K.box('fryer', (.10, sy1+.05, top+.0003), (.38, sy1+.33, top+.33), coil, .035, 3),
              K.box('fridge', (-.13, 1.303, ground+.03), (.60, 2.02, .95), white, .012, 3),
              K.box('fridge_foot', (-.10, 1.31, ground), (.58, 2.0, ground+.0297), dark),
              K.box('far_door', (-1.95, far-.035, ground), (-1.06, far-.0005, 1.25), K.material('flat_door', (.74, .71, .60), .6), .003, 2),
              K.box('mat', (-1.95, -.2, ground), (-1.02, 1.95, ground+.006), mat, .002, 1),
              *(() if cutlery else (K.box('oven_small', (.02, corner-.60, top+.0003), (.48, corner-.18, top+.27), coil, .008, 2),
                                    K.box('oven_small_glass', (.05, corner-.1797, top+.06), (.36, corner-.1770, top+.23), glass)))]
    parts += [K.box(f'lamp_{i}', (x-.28, y-.28, h-.030), (x+.28, y+.28, h-.0008), lamp) for i, (x, y) in enumerate(((-.60, .45), (-.75, -.55), (-1.6, .2)))]
    if cutlery:
        fixed, out = _cutlery(corner, top, under, wx, ground, beech, stone, steel, shell, dark, coil, glass, white, wall)
        return K.cut_up(parts+[drawer]+fixed)+[out], dict(wide_drawer=dict(joint='slide', axis=[0., 1., 0.], limits=[0., .385]))
    return K.cut_up(parts)+[drawer], dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .322]))
