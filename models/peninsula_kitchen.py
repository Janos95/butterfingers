"""DROID's IPRL kitchen 5085c3ce (October 2023): maple wall cupboards over a granite counter with sink and stove, and its peninsula. Measured in the two room cameras and the wrist's."""
from math import cos, pi, sin

import numpy as np
from mathutils import Matrix, Vector

from models import kit as K, textures as T

COUNTER, FLOOR = -.52, -1.434                       # under the lower edge of the wall cupboards


def _maple(path):
    """Maple veneer, 1 m x 1 m, grain along v: broad pale bands, fine darker lines."""
    n = 1024
    warp = T._noise(n, n, (3, 5), 51)
    y, x = np.mgrid[0:n, 0:n]/n
    lines = .5+.5*np.sin(2*pi*(17*(x+.05*warp)+.8*T._noise(n, n, (2, 9), 52)))
    t = np.clip(.30*lines+.40*T._noise(n, n, (3, 60), 53)+.30*T._noise(n, n, (4, 220), 54), 0, 1)
    return T._save(path, T._mix([.90, .765, .585], [.77, .60, .41], t))


def _granite(path):
    """Yellowish grey granite, 60 cm x 60 cm: pale greenish and grey clouds, fine dark specks, a few brown ones."""
    n = 1536
    a, b = T._noise(n, n, (14, 14), 61), T._noise(n, n, (90, 90), 62)
    rgb = T._mix([.52, .52, .44], [.80, .79, .66], np.clip(.5+2.2*(.5*a+.5*b-.5), 0, 1))
    for size, seed, most, soft, tone in (((130, 130), 63, .56, .10, [.40, .42, .39]),
            ((210, 210), 64, .66, .06, [.13, .13, .12]), ((90, 90), 65, .74, .06, [.40, .30, .20])):
        rgb = rgb+(np.clip((T._noise(n, n, size, seed)-most)/soft, 0, 1)*.85)[..., None]*(np.array(tone)-rgb)
    return T._save(path, rgb*(.92+.16*T._noise(n, n, (400, 400), 66, )[..., None]))


def _stone():
    return K.material('peninsula_granite', rough=.22, image=_granite(K.TEX/'peninsula_granite.jpg'))


def _wood():
    return K.material('peninsula_maple', rough=.48, image=_maple(K.TEX/'peninsula_maple.jpg'))


def _slab(name, lo, hi, mat, scale, r=0., shift=0.):
    ob = K.box_uv(K.box(name, lo, hi, mat, r, 2), scale)
    if shift:
        for d in ob.data.uv_layers['UVMap'].data:
            d.uv = d.uv[0]+shift, d.uv[1]+.37*shift
    return ob


def _bar(name, y, z0, z1, mat, x=-.029, r=.006, span=.128):
    """Steel bar handle standing up in front of a door (at x < 0): 12 mm thick, on two posts. A ring of points every 4 mm, for the engine feels points only."""
    n = round((z1-z0)/.004)
    m = (z0+z1)/2
    rod = K.sweep(name, [(x, y, z0+(z1-z0)*i/n) for i in range(n+1)], K.circle(r, 16), mat)
    for s in (-.5, .5):
        rod = K.join(rod, K.sweep('post', [(x+.001, y, m+s*span), (.0006, y, m+s*span)], K.circle(.0045, 12), mat, (0, 0, 1)))
    rod.name = name
    return rod


def _chair(name, at, yaw, ground, wood):
    """Beech chair with a curved top rail and slats; at: middle of the back, seat towards +y before turning."""
    w, z = .225, .98+ground
    parts = [K.box(f'{name}_post{i}', (s*w-.02, -.015, ground+.0002), (s*w+.02, .015, z), wood, .004, 1) for i, s in enumerate((-1, 1))]
    parts += [K.box(f'{name}_rail', (-w+.0202, -.012, z-.10), (w-.0202, .012, z-.003), wood, .006, 2),
              K.box(f'{name}_low', (-w+.0202, -.010, z-.36), (w-.0202, .010, z-.32), wood),
              K.box(f'{name}_seat', (-w, .0155, ground+.43), (w, .43, ground+.46), wood, .006, 2)]
    parts += [K.box(f'{name}_slat{i}', (x-.014, -.006, z-.3198), (x+.014, .006, z-.1002), wood) for i, x in enumerate(np.linspace(-.155, .155, 6))]
    parts += [K.box(f'{name}_leg{i}', (s*(w-.02)-.018, .385, ground+.0002), (s*(w-.02)+.018, .42, ground+.4298), wood) for i, s in enumerate((-1, 1))]
    return [K.move(p, (*at, 0), (0, 0, yaw)) for p in parts]


@K.model
def maple_kitchen(light=6.):
    """Kitchen wall with maple cupboards, hood, stove, sink and granite. The narrow cupboard beside the hood opens. Origin: the lower front corner of that door at its hinge (right) side; x runs into the wall,
    y to the left along the fronts, z up. `door`: 0 shut; it hangs on cup hinges, which are seen in the recording: open by 90 degrees it stands
    before the cupboard's side, not 2 cm further out as on a pin at its front corner; the axis that does this lies in the door, 9 mm from both faces of that corner."""
    wood, stone = _wood(), _stone()
    steel, white = K.material('peninsula_steel', (.60, .60, .59), .28, .9), K.material('peninsula_inside', (.80, .80, .83), .5)
    black = K.material('peninsula_black', (.012, .012, .014), .16)
    wall, dark = K.material('peninsula_wall', (.72, .72, .68), .85), K.material('peninsula_dark', (.03, .03, .034), .5)
    lamp = K.material('peninsula_lamp', (1., .93, .80), .5, emit=light)
    beech = K.material('peninsula_beech', (.74, .48, .27), .5)
    W, D, TOP, HOOD = .2508, .319, .985, .385
    parts = []
    # the cupboard that opens: sides, bottom with its front rail, shelves, back
    parts += [_slab('side_a', (.0236, .0010, .0002), (D, .0150, TOP), white, 1.), _slab('side_b', (.0216, .2375, .0002), (D, .2505, TOP), wood, .9),
              K.box('side_b_in', (.0400, .2345, .0752), (D-.012, .2373, TOP-.0202), white),
              K.box('back', (D-.0118, .0152, .0752), (D-.0002, .2343, TOP-.0202), white),
              _slab('rail', (.0216, .0152, .0002), (.0396, .2373, .0730), wood, .9),
              K.box('bottom', (.0398, .0152, .0550), (D-.0002, .2343, .0750), white),
              K.box('lid', (.0216, .0152, TOP-.0200), (D, .2373, TOP), white)]
    parts += [K.box(f'shelf_{i}', (.026, .0152, z), (D-.0120, .2343, z+.019), white, .001, 1) for i, z in enumerate((.326, .606))]
    # what stands in it
    glass, lid = K.material('peninsula_spice', (.33, .34, .26), .3), K.material('peninsula_lid', (.20, .36, .33), .4)
    red, paper = K.material('peninsula_red', (.62, .10, .06), .5), K.material('peninsula_paper', (.80, .74, .60), .7)
    blue = K.material('peninsula_blue', (.06, .16, .50), .35)
    for i, y in enumerate((.052, .104)):
        parts.append(K.paint(K.loft(f'jar_{i}', [[(.105+a, y+b, z) for a, b in K.rounded_rect((-.021*s, -.021*s),
                (.021*s, .021*s), .006*s, 3)] for z, s in ((.0752, .97), (.080, 1.), (.150, 1.), (.158, .86), (.1585,
                .90), (.176, .90))], glass), lid, lambda c, n: c.z > .1583))
    parts += [K.move(K.box('bag_red', (-.035, -.030, 0), (.035, .030, .115), red, .014, 3), (.185, .135, .0754), (0, 0, 20)),
              K.box('packet', (.205, .160, .0754), (.225, .228, .150), paper, .003, 1),
              K.move(K.revolve('bottle_blue', [(0, 0), (.024, 0), (.026, .003), (.026, .095), (.012, .118), (.012, .140), (0, .140)], blue, 24),
                     (.150, .200, .0754)),
              K.move(K.box('bag_a', (-.045, -.035, 0), (.045, .035, .165), paper, .016, 3), (.12, .070, .3454), (0, 0, 8)),
              K.move(K.box('bag_b', (-.04, -.035, 0), (.04, .035, .125), K.material('peninsula_yellow', (.55, .36, .05), .5), .016, 3), (.16, .165, .3454)),
              K.box('tin', (.09, .06, .6254), (.18, .17, .74), white, .006, 2)]
    # its door
    door = _slab('door', (.0000, .0015, .0004), (.0196, W-.0015, TOP), wood, .9, .0012)
    inner = K.box('inner', (.0194, .004, .003), (.0200, W-.004, TOP-.003), white)
    door = K.join(door, inner)
    door = K.join(door, _bar('bar', .2055, .0540, .2560, steel))
    K.paint(door, steel, lambda c, n: c.x < -.0003)
    K.paint(door, white, lambda c, n: c.x > .0193 and n.x > .5)
    door.name = 'door'
    # the other doors in the row
    ends = (-.0010, -.3850, -.7700, -.9650, -1.1620)
    for i, (b, a) in enumerate(zip(ends, ends[1:])):
        parts += [_slab(f'door_{i}', (0., a+.0015, .0004), (.0196, b-.0015, TOP), wood, .9, .0012, .31+.23*i)]
        parts.append(_bar(f'bar_{i}', a+.042 if i in (0, 2) else b-.042, .0540, .2560, steel))
    parts += [_slab('row', (.0216, ends[-1], .0002), (D, -.0010, TOP), wood, .9, 0, .5), K.box('row_light', (.10, -1.10, -.010), (.16, -.10, -.0002), lamp)]
    # over the hood and left of it
    parts += [_slab('over', (.0216, .2515, HOOD+.001), (D, 1.018, TOP), wood, .9),
              _slab('over_a', (0., .2530, HOOD+.001), (.0196, .6330, TOP), wood, .9, .0012, .13),
              _bar('over_bar_a', .5950, .440, .642, steel)]
    parts += [_slab('over_b', (0., .6360, HOOD+.001), (.0196, 1.0165, TOP), wood, .9, .0012, .77),
              _bar('over_bar_b', .6760, .440, .642, steel)]
    parts += [_slab('left', (.0216, 1.0200, .0002), (D, 1.60, TOP), wood, .9),
              _slab('left_a', (0., 1.0215, .0004), (.0196, 1.3085, TOP), wood, .9, .0012, .4),
              _slab('left_b', (0., 1.3115, .0004), (.0196, 1.5985, TOP), wood, .9, .0012, .6),
              _bar('left_bar_a', 1.270, .054, .256, steel), _bar('left_bar_b', 1.350, .054, .256, steel),
              _slab('pantry', (-.30, 1.6020, FLOOR+.0002), (D, 2.25, TOP), wood, .9, .003, .2)]
    hood = K.extrude('hood', [(D, .2290), (D, .3838), (.012, .3838), (.012, .3000), (-.004, .2640), (-.004, .2290)], .2530, 1.0165, steel, axes='xzy')
    parts += [hood, K.box('hood_under', (.03, .30, .2270), (.29, .97, .2288), dark),
              K.box('hood_plate', (.0105, .335, .325), (.0119, .480, .352), dark),
              K.box('hood_lamp', (.05, .32, .2255), (.13, .42, .2269), lamp)]
    parts += [K.box(f'vent_{i}{j}', (.0105, .52+.13*j, .322+.009*i), (.0119, .64+.13*j, .326+.009*i), dark) for i in range(5) for j in range(3)]
    # wall and counter
    parts += [_slab('splash', (.300, -1.1620, COUNTER+.0002), (D+.0100, 2.25, .2288), stone, .6),
              K.box('wall', (D+.0102, -3.60, FLOOR), (D+.12, 2.6, 1.10), wall),
              K.box('ceiling', (-3.6, -3.6, TOP+.004), (D+.0100, 2.6, 1.10), white),
              K.box('floor', (-3.6, -3.7, FLOOR-.06), (D+.12, 2.6, FLOOR), dark),
              K.box('wall_end', (-3.6, -3.70, FLOOR+.0002), (D+.0100, -3.6002, 1.10), wall),
              K.box('wall_back', (-3.7, -3.7, FLOOR+.0002), (-3.6002, 2.6, 1.10), wall),
              K.box('wall_left', (-3.6, 2.6002, FLOOR+.0002), (D+.12, 2.7, 1.10), wall)]
    front, sx, sy = -.345, (-.272, .050), (-.570, -.116)
    top = _slab('counter', (front, -1.60, COUNTER-.035), (.2998, .2560, COUNTER), stone, .6)
    top = K.box_uv(K.cut(top, K.box('hole', (sx[0], sy[0], COUNTER-.1), (sx[1], sy[1], COUNTER+.1), stone)), .6)
    parts += [top, _slab('base', (front+.03, -1.55, FLOOR+.10), (.2998, .2540, COUNTER-.24), wood, .9, 0, .15),
              K.box('kick', (front+.09, -1.55, FLOOR+.0002), (.2998, .2540, FLOOR+.0998), dark)]
    parts += [_slab(f'base_door_{i}', (front+.010, a, FLOOR+.12), (front+.0298, a+.395, COUNTER-.05), wood, .9, .0012,
                    .2*i) for i, a in enumerate((-1.54, -1.14, -.74, -.34, .06)[:4])]
    basin = K.box('basin', (sx[0]-.004, sy[0]-.004, COUNTER-.225), (sx[1]+.004, sy[1]+.004, COUNTER-.0352), steel)
    parts += [K.cut(basin, K.box('hollow', (sx[0], sy[0], COUNTER-.220), (sx[1], sy[1], COUNTER+.01), steel)),
              K.move(K.revolve('drain', [(0, 0), (.040, 0), (.040, .003), (0, .001)], dark, 28), (-.10, -.30, COUNTER-.2198))]
    neck = [(.12, -.336, COUNTER+.0002), (.12, -.336, COUNTER+.10), (.12, -.336, COUNTER+.24)]+[(.045+.075*cos(a),
             -.336-.02*(1-cos(a)), COUNTER+.24+.085*sin(a)) for a in np.linspace(.3, 3., 9)]+[(-.034, -.376, COUNTER+.19)]
    parts += [K.sweep('tap', K.smooth(neck, 3), K.circle(.012, 16), steel, (0, 1, 0)),
              K.move(K.revolve('tap_foot', [(.0125, 0), (.026, 0), (.024, .05), (.0125, .052)], steel, 24), (.12, -.336, COUNTER+.0002)),
              K.move(K.revolve('soap',
                               [(0, 0), (.030, 0), (.032, .003), (.032, .135), (.014, .160), (.014, .205), (0, .205)],
                               K.material('peninsula_soap', (.78, .80, .74), .35), 28), (.115, -.233, COUNTER+.0002)),
              K.move(K.box('board', (-.012, -.135, 0), (.012, .135, .40), K.material('peninsula_block', (.74, .62, .48), .6), .008, 2),
                     (.215, -.545, COUNTER+.006), (0, 12, 0)),
              K.box('outlet', (.2955, -.025, -.450), (.2998, .045, -.336), white, .001, 1),
              K.box('outlet_b', (.2955, -.86, -.450), (.2998, -.79, -.336), white, .001, 1)]
    cook = [(0, 0), (.125, 0), (.128, .004), (.128, .195), (.135, .200), (.138, .235), (.115, .262), (.060, .275), (0, .277)]
    parts += [K.move(K.paint(K.revolve('cooker', cook, steel, 48), black, lambda c, n: c.z > .196 or c.z < .03), (-.02, -.86, COUNTER+.0002)),
              K.move(K.box('cooker_grip', (-.10, -.017, .2772), (.10, .017, .320), black, .014, 3), (-.02, -.86, COUNTER+.0002), (0, 0, 35)),
              K.move(K.revolve('roll', [(0, 0), (.055, 0), (.055, .28), (0, .28)], white, 32), (.19, -1.10,
                               COUNTER+.0002)), K.move(K.box('tissues', (-.06, -.115, 0), (.06, .115, .105),
                               K.material('peninsula_tissue', (.06, .42, .45), .5), .002, 1), (-.33, -1.13,
                               COUNTER+.0002), (0, 0, -20)),
              K.move(K.box('tissue', (-.03, -.02, .1052), (.03, .02, .18), white, .012, 2), (-.33, -1.13, COUNTER+.0002))]
    for i, (x, y) in enumerate(((-.10, -1.08), (-.05, -1.15), (-.13, -1.17))):
        parts.append(K.move(K.paint(K.revolve(f'water_{i}',
                [(0, 0), (.030, 0), (.032, .004), (.032, .150), (.016, .178), (.016, .200), (0, .200)],
                K.material('peninsula_water', (.62, .68, .78), .2), 24), K.material('peninsula_cap', (.08, .08, .55),
                .35), lambda c, n: c.z > .182), (x, y, COUNTER+.0002)))
    # stove, with its panel and the two pots
    parts += [K.box('stove', (-.42, .2600, FLOOR+.0002), (.2998, 1.0180, COUNTER+.004), black, .004, 2),
              K.box('oven_bar', (-.475, .30, COUNTER-.085), (-.452, .98, COUNTER-.062), black, .006, 2),
              *(K.box(f'oven_post_{i}', (-.4522, y, COUNTER-.082), (-.4202, y+.02, COUNTER-.066), black) for i, y in enumerate((.32, .94))),
              K.extrude('panel', [(.2996, COUNTER+.0042), (.2996, -.268), (.262, -.268), (.222, COUNTER+.0042)], .2620, 1.0160, black, axes='xzy')]
    for i, (x, y, r) in enumerate(((-.06, .41, .072), (-.285, .40, .092), (-.06, .83, .092), (-.285, .82, .072))):
        parts += [K.move(K.revolve(f'coil_{i}{j}', [(q-.0035, .001), (q+.0035, .001), (q+.0035, .010), (q-.0035, .010)], dark, 32),
                         (x, y, COUNTER+.0042)) for j, q in enumerate(np.arange(.022, r, .014))]
    for i, y in enumerate((.32, .39, .89, .96)):
        parts.append(K.move(K.revolve(f'knob_{i}', [(0, 0), (.020, 0), (.018, .022), (0, .022)], dark, 20), (.2395, y, -.355), (0, -81, 0)))
    pan = K.material('peninsula_pan', (.80, .80, .78), .35)
    for i, (x, y, r, h) in enumerate(((-.285, .82, .125, .062), (-.06, .83, .085, .105))):
        parts.append(K.move(K.revolve(f'pan_{i}',
                                      [(0, 0), (r-.012, 0), (r, .012), (r+.003, h), (r-.001, h), (r-.004, .014), (r-.014, .005), (0, .005)],
                                      pan, 40), (x, y, COUNTER+.0144)))
    # the peninsula with its raised bar, chairs, a dark sliding door behind
    parts += [_slab('low', (-1.35, -1.75, COUNTER-.035), (front-.0002, -1.02, COUNTER), stone, .6),
              _slab('low_base', (-1.30, -1.74, FLOOR+.0002), (front-.0002, -1.06, COUNTER-.0352), wood, .9),
              _slab('riser', (-1.36, -1.80, FLOOR+.0002), (D-.0002, -1.7502, COUNTER+.115), stone, .6),
              _slab('bar_top', (-1.40, -2.12, COUNTER+.1152), (D, -1.72, COUNTER+.150), stone, .6, .004),
              K.box('slider', (-1.7, -3.60, FLOOR+.0002), (-.45, -3.56, .55), dark),
              K.box('slider_glass', (-1.64, -3.5598, FLOOR+.10), (-.51, -3.55, .49), K.material('peninsula_night', (.13, .13, .13), .3)),
              K.box('counter_front', (front, -1.0198, COUNTER-.3), (front+.0002, -1.0196, COUNTER-.29), wood)][:-1]
    for i, (x, y, a) in enumerate(((-.35, -2.20, 180), (-1.0, -2.22, 175))):
        parts += _chair(f'chair_{i}', (x, y), a, FLOOR, beech)
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, TOP-.03), (x+.25, y+.25, TOP+.0038), lamp, .01,
                    2) for i, (x, y) in enumerate(((-1.3, .5), (-1.4, -1.6), (-2.6, -.4)))]
    pin = (.0093, .0108, 0.)
    door.data.transform(Matrix.Translation(-Vector(pin)) @ door.matrix_basis)
    door.matrix_basis = Matrix.Translation(pin)
    return K.cut_up(parts)+[door], {'door': dict(joint='hinge', axis=[0., 0., 1.], limits=[0., 1.92], q0=0.)}


@K.model
def peninsula(light=6., floor=-.914):
    """The same kitchen's peninsula: a low granite counter that sticks out from the wall counter, behind it a raised bar with two chairs. z = 0 is the low counter's top; x and y are the arm's
    (which stands at 0, 0 beyond the counter's near edge at x = .218); the kitchen wall lies at y = 1.13."""
    wood, stone = _wood(), _stone()
    steel, white = K.material('peninsula_steel', (.60, .60, .59), .28, .9), K.material('peninsula_inside', (.80, .80, .83), .5)
    black = K.material('peninsula_black', (.012, .012, .014), .16)
    wall, dark = K.material('peninsula_wall', (.72, .72, .68), .85), K.material('peninsula_carpet', (.10, .10, .105), .9)
    lamp = K.material('peninsula_lamp', (1., .93, .80), .5, emit=light)
    beech, night = K.material('peninsula_beech', (.74, .48, .27), .5), K.material('peninsula_night', (.13, .13, .13), .3)
    X0, X1, Y0, Y1, H = -2.4, 3.5, -2.0, 1.13, 1.55
    top = _slab('low', (.2178, -.1480, -.0350), (.7018, .4998, 0), stone, .6, .004)
    parts = [top, _slab('low_b', (-1.60, .5000, -.0350), (.7018, Y1-.0202, 0), stone, .6),
             _slab('low_base', (.2480, -.1180, floor+.0002), (.7000, .4998, -.0352), wood, .9),
             _slab('base_b', (-1.60, .5300, floor+.0002), (.7000, Y1-.0202, -.0352), wood, .9),
             _slab('riser', (.7020, -.1480, 0), (.7600, Y1-.0202, .0710), stone, .6),
             _slab('bar', (.6820, -.1900, .0712), (1.190, Y1-.0202, .1070), stone, .6, .010),
             _slab('bar_base', (.7020, -.1480, floor+.0002), (1.00, Y1-.0202, -.0002), wood, .9),
             _slab('bar_end', (.7602, -.1480, 0), (1.00, .30, .0710), wood, .9)]
    parts += [_slab(f'low_door_{i}', (.2300, y, floor+.12), (.2478, y+.295, -.05), wood, .9, .0012, .2*i) for i, y in enumerate((-.110, .195))]
    parts += [_slab('splash', (-1.60, Y1-.0200, .0002), (.95, Y1-.0002, .5198), stone, .6),
              _slab('cupboards', (-1.60, .8300, .5200), (.95, Y1-.0002, H-.0002), wood, .9),
              K.box('strip', (-1.2, .90, .5100), (.80, .96, .5196), lamp)]
    for i, (a, b) in enumerate(zip((-1.2, -.80, -.40, 0., .32, .635), (-.80, -.40, 0., .32, .635, .95))):
        parts += [_slab(f'door_{i}', (a+.0015, .8102, .5205), (b-.0015, .8298, H-.02), wood, .9, .0012, .17*i)]
        x = a+.042 if i % 2 else b-.042
        parts += [K.sweep(f'grip_{i}', [(x, .781, .574), (x, .781, .776)], K.circle(.006, 12), steel),
                  *(K.sweep(f'grip_post_{i}{j}', [(x, .7868, z), (x, .8100, z)], K.circle(.0045, 10), steel, (0, 0, 1)) for j, z in enumerate((.611, .739)))]
    parts += [K.box('wall_kitchen', (X0, Y1, floor+.0002), (X1, Y1+.1, H), wall),
              K.box('wall_far', (X1, Y0-.1, floor+.0002), (X1+.1, Y1+.1, H), wall),
              K.box('wall_side', (X0, Y0-.1, floor+.0002), (.95, Y0, H), wall),
              K.box('wall_room', (.95, Y0-1.6, floor+.0002), (X1, Y0-1.5, H), wall),
              K.box('wall_step', (.85, Y0-1.5, floor+.0002), (.95, Y0-.1002, H), wall),
              K.box('wall_back', (X0-.1, Y0-.1, floor+.0002), (X0-.0002, Y1+.1, H), wall),
              K.box('ceiling', (X0-.1, Y0-1.7, H+.0002), (X1+.1, Y1+.1, H+.08), wall),
              K.box('floor', (X0-.1, Y0-1.7, floor-.06), (X1+.1, Y1+.1, floor), dark)]
    parts += [K.box('window', (X1-.03, -1.6, .10), (X1-.0002, .10, 1.25), night, .004, 1),
              K.box('window_b', (1.3, Y0-1.4998, .10), (2.9, Y0-1.47, 1.25), night, .004, 1),
              K.box('cartons', (X1-.45, -.55, floor+.0002), (X1-.05, .10, floor+.62), white, .004, 1),
              K.box('screen', (X1-.30, .35, -.10), (X1-.26, .85, .34), black, .004, 1),
              K.box('screen_stand', (X1-.42, .30, floor+.0002), (X1-.14, .90, -.1002), black, .004, 1),
              K.box('piano', (-1.3, Y0+.0002, floor+.0002), (.60, Y0+.42, -.06), black, .01, 2),
              K.box('piano_lid', (-1.3, Y0+.0002, -.0598), (.60, Y0+.20, .02), black, .004, 1),
              K.box('switch', (.33, Y0+.0002, .22), (.40, Y0+.006, .335), white, .001, 1),
              K.box('bed', (1.5, Y0-1.3, floor+.0002), (2.9, Y0-.2, -.42), K.material('peninsula_bed', (.36, .22, .12), .5), .01, 2),
              K.box('sheet', (1.55, Y0-1.25, -.4198), (2.85, Y0-.25, -.30), white, .04, 3),
              K.move(K.revolve('pail', [(0, 0), (.09, 0), (.115, .28), (.112, .28), (.088, .004), (0, .004)],
                               K.material('peninsula_pail', (.62, .74, .80), .6), 32), (.86, -.42, floor+.0002))]
    parts += [K.move(K.revolve('mat', [(0, 0), (.17, 0), (.17, .004), (0, .004)], K.material('peninsula_mat', (.70, .60, .42), .9), 48), (.985, .86, .1072)),
              K.move(K.revolve('drink', [(0, 0), (.032, 0), (.034, .003), (.034, .150), (.018, .185), (.018, .215), (0, .215)], black, 32),
                     (1.09, .52, .1072))]
    for i, (y, a) in enumerate(((.62, 90), (-.02, 94))):
        parts += _chair(f'chair_{i}', (1.42, y), -a, floor, beech)
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, H-.03), (x+.2, y+.2, H-.0002), lamp, .01, 2) for i, (x, y) in enumerate(((-.7, -.4), (.2, .1)))]
    return K.cut_up(parts)


@K.model
def water_bottle_with_label(s=.0595, height=.1825, cap=.0155):
    """Small square plastic bottle, 59 mm wide, with a round violet cap and a printed blue sleeve, half full of water. Clear plastic is drawn as pale, solid plastic."""
    clear, blue = K.material('peninsula_clear', (.70, .74, .75), .18), K.material('peninsula_sleeve', (.04, .09, .42), .35)
    red, white = K.material('peninsula_flower', (.70, .05, .04), .4), K.material('peninsula_print', (.86, .88, .90), .4)
    lid = K.material('peninsula_lid2', (.10, .08, .60), .35)
    neck = .0125

    def ring(w, z, r):
        """Square with round corners, 24 points a side; at r = w/2 a circle."""
        h, out = w/2-r, []
        for i, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            out += [(h*x+r*cos(a+i*pi/2), h*y+r*sin(a+i*pi/2), z) for a in np.linspace(0, pi/2, 9)]
            j = ((1, 1), (-1, 1), (-1, -1), (1, -1))[(i+1) % 4]
            p, q = out[-1], (h*j[0]+r*cos((i+1)*pi/2), h*j[1]+r*sin((i+1)*pi/2), z)
            if h > 1e-6 or True:
                out += [tuple(p[k]+(q[k]-p[k])*t for k in range(3)) for t in (1/6, 2/6, 3/6, 4/6, 5/6)]
        return out
    rings = [ring(s-.006, 0, .010), ring(s-.0015, .0015, .012), ring(s, .004, .013)]+[ring(s, z, .013) for z in np.arange(.010, .1101, .005)]
    for t in np.linspace(.1, 1, 9):                          # the shoulder: from the square body to the round neck
        w = s+(2*neck-s)*(1-cos(pi*t))/2
        rings.append(ring(w, .1100+.0420*t, min(.013+(neck-.013)*t+.35*(w/2-.013)*t, w/2-1e-5)))
    body = K.loft('bottle', rings+[ring(2*neck, .1600, neck-1e-5)], clear)
    top = K.revolve('cap',
                    [(0, .1602), (cap-.0004, .1602)]+[(cap, z) for z in np.arange(.1610, height-.0012, .002)]+[(cap-.0012, height), (0, height)],
                    lid, 48)
    print_ = lambda c, n: abs(n.z) < .5 and .022 < c.z < .108
    K.paint(body, blue, lambda c, n: print_(c, n) and abs(c.x) < .021 or print_(c, n) and c.y > .0215)
    K.paint(body, white, lambda c, n: print_(c, n) and c.y > .029 and .022 < c.z < .038)
    K.paint(body, red, lambda c, n: print_(c, n) and c.y < -.029 and .024 < c.z < .066 and abs(c.x) < .019)
    K.paint(body, white, lambda c, n: print_(c, n) and c.y < -.029 and .070 < c.z < .088 and (int((c.x+.03)/.006) % 2 == 0) and abs(c.x) < .019)
    body = K.join(body, K.revolve('collar', [(0, .1580), (neck+.0005, .1580), (neck+.0005, .1610), (0, .1610)], lid, 48))
    ob = K.join(body, top)
    ob.name = 'bottle'
    return [ob]
