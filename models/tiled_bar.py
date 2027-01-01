"""The white tiled kitchen bar of a small house, DROID's TRI recordings of the afternoon of 10 January 2024: glass kettle, kitchen roll, laptop, power strip, dark mug and a dish brush with an open handle.

Frame of the bar and the room: z = 0 is the top of the tiles, the origin the joint at the bar's free corner on the sofa's side, x along that front edge to the window wall, y out over the edge to the sofa; the bar lies at y < 0.
Both room cameras (called FINE) see the joints of the front edge at the same points within 2 mm; tiles 155 mm apart (six inches). The walls and what stands along them: 1 to 5 cm."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T

GROUND, PITCH = -.930, .1550
X0, X1, FAR = -.052, 1.078, -.590                 # the bar's free end, the window wall, the bar's kitchen side
WALL, SIDE, NEAR = -2.75, -2.05, 1.85             # picture wall, stove wall, the wall behind the sofa side


def _tiles(path, size, lines, base=(.60, .585, .53), grout=(.40, .39, .35), wide=.0030, seed=5):
    """Glazed tiles over a rectangle of size metres; lines: where the joints run, in metres, along both axes."""
    px = 900.
    n, m = int(size[1]*px), int(size[0]*px)
    x, y = (np.arange(m)+.5)/px, (np.arange(n)+.5)/px
    g = np.zeros((n, m))
    for q in lines[0]:
        g = np.maximum(g, np.clip(1.4-np.abs(x-q)/(wide/2), 0, 1)[None, :])
    for q in lines[1]:
        g = np.maximum(g, np.clip(1.4-np.abs(y-q)/(wide/2), 0, 1)[:, None])
    k = .5+.5*T._noise(n, m, (9, 9), seed)
    a = T._mix([.96*c for c in base], base, np.clip(k, 0, 1))
    return T._save(path, (a*(1-g[..., None])+np.array(grout)*g[..., None])[::-1])


def _floor(path, n=1024):
    """Beige stone tiles in a brick pattern, two by two to the picture."""
    q = np.arange(n)/n*2
    x, y = np.meshgrid(q, q)
    x = x+.5*(np.floor(y) % 2)
    d = np.minimum(np.minimum(x % 1, 1-x % 1), np.minimum(y % 1, 1-y % 1))
    a = T._mix([.29, .25, .205], [.39, .345, .29], np.clip(.5+.5*T._noise(n, n, (13, 13), 11), 0, 1))
    g = np.clip(1.5-d/.010, 0, 1)[..., None]
    return T._save(path, a*(1-g)+np.array([.24, .21, .18])*g)


@K.model
def tiled_bar():
    """The bar: a tiled slab with rounded edges on a white cupboard, round shelves at its free end."""
    white, shade = K.material('bar_white', (.70, .72, .75), .5), K.material('bar_shelf', (.80, .80, .79), .5)
    lx, ly = X1-X0, .008-FAR
    along = [k*PITCH-X0 for k in range(0, 8)]
    across = [ly-.053, ly-.053-PITCH, ly-.053-2*PITCH, ly-.053-3*PITCH, .046]
    top = K.box('slab', (X0, FAR, -.056), (X1, .008, 0),
                K.material('bar_tiles', rough=.16, image=_tiles(K.TEX/'bar_tiles.png', (lx, ly), (along, across))), .011, 4)
    K.fit_uv(top, (X0, FAR), (X1, .008))
    parts = [top, K.box('panel', (.30, -.055, GROUND+.0002), (X1, -.030, -.0562), white),
             K.box('cupboard', (.30, FAR+.03, GROUND+.0002), (X1, -.0552, -.0562), white)]
    c, r = (.2996, -.300), .285
    arc = [(c[0]-r*sin(a), c[1]+r*cos(a)) for a in np.linspace(0, pi, 40)]
    parts += [K.extrude(f'shelf_{i}', arc, z-.020, z, shade, .004,
                        2) for i, z in enumerate((-.375, -.655))]+[K.extrude('shelf_foot', arc, GROUND+.0002, GROUND+.07,
                        shade, .004, 2)]
    dark, lid, green = K.material('bar_jar', (.20, .17, .13), .25), K.material('bar_lid', (.03, .03, .035), .4), K.material('bar_label', (.45, .50, .10), .5)
    for i, (x, y, z, m) in enumerate(((.22, -.085, -.375, green), (.10, -.150, -.375, dark), (.14, -.36, -.375, dark))):
        parts += [K.move(K.revolve(f'jar_{i}', [(0, .0002), (.027, .0002), (.028, .002), (.028, .085), (0, .085)], m, 28), (x, y, z)),
                  K.move(K.revolve(f'lid_{i}', [(0, .0852), (.026, .0852), (.026, .105), (0, .105)], lid, 28), (x, y, z))]
    return parts


def _slats(name, x, y0, y1, z0, z1, mat, step=.046):
    """A blind of slats, let down and half shut."""
    return [K.move(K.box(f'{name}_{i}', (-.004, y0, -.0215), (.0, y1, .0215), mat), (x, 0, z),
                   (0, 24, 0)) for i, z in enumerate(np.arange(z0+.023, z1, step))]


@K.model
def small_house(day=5., light=1.5, dusk=1.):
    """Kitchen of a small house round the bar: the window wall with the tiled counter and a hanging cupboard, the picture wall with a white table, the stove wall with fridge and stove, a dark sofa under a blind."""
    g, h = GROUND, 1.52
    paint = K.material('house_paint', (.42*dusk, .40*dusk, .315*dusk), .9)
    white, trim = K.material('house_white', (.64, .64, .63), .4), K.material('house_trim', (.70, .70, .68), .5)
    black, steel = K.material('house_black', (.03, .03, .033), .45), K.material('house_steel', (.62, .62, .62), .3, .8)
    sun, blind = K.material('house_day', (.95, .98, 1.), .6, emit=day), K.material('house_blind', (.86, .90, .96), .8, emit=day*.12)
    floor = K.box_uv(K.box('floor', (SIDE-.1, WALL-.1, g-.05), (X1+.1, NEAR+.1, g),
                           K.material('house_floor', rough=.4, image=_floor(K.TEX/'house_floor.jpg'))), .66)
    parts = [floor,
             K.box('ceiling', (SIDE-.1, WALL-.1, h), (X1+.1, NEAR+.1, h+.05), K.material('house_ceiling', (.70, .69, .64), .9)),
             K.box('lamp', (-1.3, -1.2, h-.012), (-.1, .0, h-.0004), K.material('house_lamp', (1., .97, .90), .5, emit=light*4))]
    # Window wall: a window over the counter, one with a blind over the sofa.
    a, b, za, zb = -1.380, -.530, .045, 1.05
    zc, zd = -.118, 1.25
    W = lambda n, y0, y1, z0, z1, m=paint: K.box(n, (X1+.0004, y0, z0), (X1+.1, y1, z1), m)
    c, d = .310, 1.45
    parts += [W('wall_a', WALL, a, g+.0002, h-.0002), W('wall_b', a+.0002, b-.0002, g+.0002, za),
              W('wall_c', a+.0002, b-.0002, zb, h-.0002), W('wall_d', b, c, g+.0002, h-.0002),
              W('wall_e', c+.0002, d-.0002, g+.0002, zc), W('wall_f', c+.0002, d-.0002, zd, h-.0002),
              W('wall_g', d, NEAR, g+.0002, h-.0002),
              W('pane_a', a+.0002, b-.0002, za+.0002, zb-.0002, sun), W('pane_b', c+.0002, d-.0002, zc+.0002, zd-.0002, sun)]
    parts[-2].location.x += .06
    parts[-1].location.x += .06
    parts += [K.box('window_bar', (X1+.03, (a+b)/2-.018, za+.0004), (X1+.055, (a+b)/2+.018, zb-.0004), white),
              K.box('window_rail', (X1+.030, a+.0004, .55), (X1+.0545, (a+b)/2-.0184, .585), white)]
    parts += _slats('slat', X1-.004, c-.02, d+.02, zc-.03, zd+.02,
                    blind)+[K.box('blind_head', (X1-.05, c-.03, zd+.022), (X1, d+.03, zd+.07), white, .003, 1),
                    K.box('blind_foot', (X1-.03, c-.02, zc-.058), (X1-.002, d+.02, zc-.034), white, .003, 1)]
    # Other walls and their skirtings.
    parts += [K.box('wall_picture', (SIDE-.1, WALL-.1, g+.0002), (X1+.1, WALL-.0004, h-.0002), paint),
              K.box('wall_stove', (SIDE-.1, WALL, g+.0002), (SIDE-.0004, NEAR, h-.0002), paint),
              K.box('wall_near', (SIDE-.1, NEAR+.0004, g+.0002), (X1+.1, NEAR+.1, h-.0002), paint),
              K.box('skirt_picture', (SIDE+.02, WALL, g+.0002), (.655, WALL+.014, g+.09), white, .003, 1),
              K.box('skirt_stove', (SIDE, -1.30, g+.0002), (SIDE+.014, -1.26, g+.09), white, .003, 1)]
    # Counter along the window wall, with drawers towards the room, tiles behind it.
    ly = -.6204-WALL
    top = K.box('counter', (.640, WALL+.0004, -.056), (X1, FAR-.0304, 0), K.material('counter_tiles', rough=.16,
                            image=_tiles(K.TEX/'counter_tiles.png', (X1-.640, ly), ([.045, .20, .355], [ly-k*PITCH for k in range(1, 14)]), seed=8)), .010, 3)
    parts += [K.fit_uv(top, (.640, WALL), (X1, FAR-.0304)),
              K.box('counter_body', (.690, WALL+.0004, g+.10), (X1, FAR-.0304, -.0562), trim),
              K.box('counter_foot', (.75, WALL+.0004, g+.0002), (X1, FAR-.0304, g+.0998), black)]
    for i, y in enumerate((-2.66, -2.14, -1.62, -1.10)):
        for j, (z0, z1) in enumerate(((-.215, -.080), (-.500, -.235), (g+.13, -.520))):
            parts += [K.box(f'front_{i}_{j}', (.672, y, z0), (.6898, y+.49, z1), white, .004,
                            2), K.move(K.revolve(f'knob_{i}_{j}', [(0, 0), (.006, 0), (.006, .012), (.013, .018), (.013, .026), (0, .028)], steel, 16),
                            (.6718, y+.245, (z0+z1)/2), (0, -90, 0))]
    back = [K.material('splash_tiles', rough=.2, image=_tiles(K.TEX/'splash_tiles.png', (1.55, .413),
            ([k*PITCH for k in range(1, 10)], [.0+k*PITCH for k in range(1, 3)]), base=(.72, .68, .57),
            grout=(.58, .55, .47), seed=9))]
    parts += [K.fit_uv(K.box('splash_a', (X1-.008, WALL+.0004, .0002), (X1, a-.0002, .413), back[0], .002, 1), (WALL, 0), (WALL+1.55, .413), (1, 2)),
              K.fit_uv(K.box('splash_b', (X1-.008, b+.0002, .0002), (X1, .035, .330), back[0], .002, 1), (b, 0), (b+1.55, .413), (1, 2)),
              K.fit_uv(K.box('splash_c', (.70, WALL, .0002), (X1-.0084, WALL+.008, .413), back[0], .002, 1), (0, 0), (1.55, .413), (0, 2))]
    # Hanging cupboard in the corner; its doors stand ajar.
    parts += [K.box('hanging', (.770, WALL+.0004, .415), (X1, -1.500, 1.30), white, .003, 1),
              K.box('hanging_gap', (.7682, -2.135, .43), (.7698, -2.115, 1.29), black),
              K.box('hanging_door', (.752, -2.110, .425), (.7680, -1.505, 1.29), white, .003, 1),
              K.box('hanging_door_b', (.752, WALL+.03, .425), (.7680, -2.140, 1.29), white, .003, 1)]
    # On the counter: dish rack, soap, tap, coffee maker.
    soap = K.material('house_soap', (.25, .55, .66), .3)
    for i, (x, y, s) in enumerate(((.93, -2.40, 1.), (.900, -1.700, .85))):
        parts += [K.move(K.revolve(f'soap_{i}',
                                   [(0, .0004), (.034*s, .0004), (.036*s, .004), (.036*s, .13*s), (.014, .155*s), (.014, .17*s), (0, .17*s)],
                                   soap, 28), (x, y, 0)), K.box(f'pump_{i}', (x-.035, y-.007, .1702*s), (x+.008, y+.007,
                                   .195*s), black, .003, 1)]
    parts += [K.box('rack_tray', (.84, -2.18, .0004), (1.05, -1.80, .035), black, .008, 2)]+[K.move(K.revolve(f'plate_{i}',
                                  [(0, 0), (.050, 0), (.055, .003), (.055, .006), (0, .008)],
                                  K.material('house_plate', (.20, .22, .27), .4), 28), (.945, y, .0925), (90, 0,
                                  0)) for i, y in enumerate((-2.13, -2.05, -1.97, -1.89))]
    path = K.smooth([(1.02, -1.20, .02), (1.02, -1.20, .13), (1.00, -1.20, .185), (.95, -1.20, .195), (.90, -1.20, .17)], 6)
    parts += [K.sweep('tap', path, [(.011*u, .011*w) for u, w in K.circle(1., 14)], steel, up=(0, 1, 0)),
              K.revolve('tap_foot', [(0, .0004), (.028, .0004), (.026, .0196), (0, .0196)], steel, 24)]
    K.move(parts[-1], (1.02, -1.20, 0))
    # Picture, white table with microwave.
    wood = K.material('house_frame', (.17, .115, .07), .5)
    parts += [K.box('frame', (-.915, WALL, .295), (-.425, WALL+.022, .915), wood, .004, 2),
              K.box('mat', (-.795, WALL+.0222, .415), (-.545, WALL+.0236, .815), K.material('house_mat', (.78, .80, .80), .7)),
              K.box('print', (-.770, WALL+.0238, .48), (-.570, WALL+.0246, .79), K.material('house_print', (.33, .45, .60), .7)),
              K.extrude('tower',
                        [(-.735, .485), (-.600, .485), (-.600, .60), (-.635, .62), (-.640, .70), (-.668, .77), (-.695, .70), (-.700, .62), (-.735, .60)],
                        0, .0008, K.material('house_tower', (.28, .23, .16), .8))]
    K.move(parts[-1], (0, WALL+.0256, 0), (90, 0, 0))
    parts += [K.extrude('table', K.rounded_rect((-.880, -2.480), (.300, -1.680), .05, 6), -.222, -.190,
                        K.material('house_table', (.78, .80, .82), .35), .004, 2)]
    for i, x in enumerate((-.72, .15)):
        parts += [K.box(f'leg_{i}', (x-.025, -2.12, g+.045), (x+.025, -2.06, -.2222), black, .003, 1),
                  K.box(f'leg_foot_{i}', (x-.03, -2.42, g+.0002), (x+.03, -1.76, g+.0448), black, .006, 2)]
    m, z = (-.325, -2.460), -.1898
    parts += [K.box('microwave', (m[0], m[1], z+.012), (m[0]+.525, m[1]+.340, z+.302), white, .006, 2),
              K.box('microwave_foot', (m[0]+.03, m[1]+.03, z), (m[0]+.495, m[1]+.31, z+.0118), black),
              K.box('microwave_door', (m[0]+.105, m[1]+.3402, z+.018), (m[0]+.522, m[1]+.362, z+.296), white, .004, 2),
              K.box('microwave_glass', (m[0]+.155, m[1]+.3622, z+.070), (m[0]+.465, m[1]+.3634, z+.235), K.material('house_mwglass', (.33, .34, .34), .25)),
              K.box('microwave_panel', (m[0]+.004, m[1]+.3402, z+.018), (m[0]+.1045, m[1]+.350, z+.296), white, .003, 1),
              K.box('microwave_clock', (m[0]+.018, m[1]+.3502, z+.235), (m[0]+.092, m[1]+.3510, z+.275), black)]
    parts += [K.box('reel', (-.80, -1.98, z), (-.70, -1.88, z+.03), black, .010, 2), K.box('board', (-.690, -2.40, z), (-.665, -2.20, z+.24), white, .003, 1)]
    # Fridge and stove along the third wall.
    parts += [K.box('fridge', (SIDE+.02, -1.985, g+.02), (-1.420, -1.385, .80), white, .006, 2),
              K.box('fridge_door', (-1.4198, -1.985, g+.05), (-1.352, -1.385, .095), white, .012, 3),
              K.box('freezer_door', (-1.4198, -1.985, .107), (-1.352, -1.385, .80), white, .012, 3),
              K.box('fridge_grip', (-1.3518, -1.440, -.45), (-1.325, -1.415, .03), trim, .006, 2),
              K.box('freezer_grip', (-1.3518, -1.440, .17), (-1.325, -1.415, .42), trim, .006, 2)]
    s0, s1, zt = -1.235, -.475, -.015
    parts += [K.box('stove', (SIDE+.02, s0, g+.02), (-1.385, s1, zt), white, .004, 2),
              K.box('stove_door', (-1.3848, s0+.01, -.66), (-1.352, s1-.01, -.195), white, .006, 2),
              K.box('stove_drawer', (-1.3848, s0+.01, g+.05), (-1.352, s1-.01, -.675), white, .006, 2),
              K.box('stove_front', (-1.3848, s0, -.180), (-1.350, s1, zt), white, .006, 2),
              K.box('stove_glass', (-1.3518, s0+.15, -.52), (-1.3506, s1-.15, -.30), K.material('house_mwglass', (.33, .34, .34), .25)),
              K.box('stove_bar', (-1.330, s0+.05, -.232), (-1.312, s1-.05, -.212), white, .007, 2),
              K.box('stove_back', (SIDE+.02, s0, zt+.0002), (SIDE+.09, s1, .270), white, .010, 3),
              K.box('stove_clock', (SIDE+.0902, -.93, .16), (SIDE+.0912, -.78, .20), black)]
    parts += [K.move(K.revolve(f'dial_{i}', [(0, 0), (.021, 0), (.018, .022), (0, .022)], white, 20), (-1.3498, y, -.095),
                     (0, 90, 0)) for i, y in enumerate((-1.15, -1.03, -.70, -.58))]
    for i, (x, y) in enumerate(((-1.55, -1.04), (-1.55, -.67), (-1.83, -1.04), (-1.83, -.67))):
        parts += [K.box(f'grate_{i}_{k}', (x-.10, y+q-.005, zt+.012), (x+.10, y+q+.005, zt+.026),
                        black) for k, q in enumerate((-.08, 0, .08))]+[K.box(f'grate_{i}_{k+3}',
                        (x+q-.005, y-.10, zt+.0004), (x+q+.005, y+.10, zt+.0118), black) for k, q in enumerate((-.08, .08))]
    parts += [K.move(K.revolve('pan', [(0, 0), (.085, 0), (.095, .05), (.091, .05), (.082, .004), (0, .004)], black, 40), (-1.83, -1.04, zt+.0262)),
              K.move(K.revolve('pot', [(0, 0), (.07, 0), (.075, .09), (0, .10)], K.material('house_pot', (.10, .09, .04), .4), 36), (-1.83, -.67, zt+.0262))]
    # Dark sofa under the blind, a striped cushion on it.
    cloth = K.material('house_sofa', (.050, .055, .080), .95)
    parts += [K.box('sofa', (.350, .080, g+.05), (.86, 1.75, -.63), cloth, .03, 3),
              K.box('sofa_seat', (.335, .262, -.6298), (.80, 1.60, -.47), cloth, .05, 4),
              K.box('sofa_back', (.80, .080, -.6296), (1.045, 1.75, -.118), cloth, .07, 4),
              K.box('sofa_arm', (.350, .080, -.6298), (.7996, .2600, -.300), cloth, .055, 4)]
    parts += [K.fit_uv(K.move(K.box('cushion', (-.21, -.055, -.21), (.21, .055, .21),
                                    K.material('house_cushion', rough=.95, image=_stripes(K.TEX/'house_cushion.png')), .050,
                                    4), (0, 0, 0)), (-.21, -.21), (.21, .21), (0, 2))]
    K.move(parts[-1], (.690, .540, -.262), (18, 0, 72))
    return parts


def _stripes(path, n=420):
    a = np.zeros((n, n, 3))
    for x0, x1, c in ((0, .22, (.10, .10, .13)), (.22, .24, (.6, .6, .6)), (.24, .47, (.36, .35, .34)),
                      (.47, .49, (.6, .6, .6)), (.49, .70, (.10, .10, .13)), (.70, .72, (.6, .6, .6)),
                      (.72, 1., (.42, .41, .39))):
        a[:, int(x0*n):int(x1*n)] = c
    return T._save(path, a)


@K.model
def green_mug(rim=.0445, belly=.0506, foot=.0300, high=.1045, wall=.0042):
    """Big-bellied mug, black outside, dark green inside, its handle towards +x."""
    black, green = K.material('mug_black_counter', (.030, .032, .034), .28), K.material('mug_green_counter', (.115, .165, .020), .22)
    out = K.smooth([(foot+.0010, .0016), (.0375, .0070), (.0450, .0200), (.0492, .0370), (belly, .0540), (.0502, .0700),
                    (.0482, .0870), (rim, high-.0020)], 5)
    ins = [(x-wall, z) for x, z in out if z > .012]
    body = K.revolve('mug', [(0, .0060), (.024, .0060)]+[tuple(p) for p in ins]+[(rim-wall+.0006, high-.0005),
                             (rim-wall/2, high), (rim-.0006, high-.0005)]+[tuple(p) for p in out[::-1]]+[(foot, 0),
                             (foot-.004, 0), (foot-.005, .0016), (0, .0018)], green, 88)
    path = K.smooth([(.0460, 0, .0840), (.0600, 0, .0885), (.0745, 0, .0830), (.0835, 0, .0680), (.0820, 0, .0480), (.0700, 0, .0330), (.0490, 0, .0270)], 6)
    ob = K.join(body, K.sweep('handle', path, [(.0065*a, .0048*b) for a, b in K.circle(1., 18)], green, up=(0, 1, 0)))
    ob.name = 'mug'
    r = lambda z: float(np.interp(z, [p[1] for p in out], [p[0] for p in out]))
    return [K.paint(ob, black, lambda c, n: np.hypot(c.x, c.y) > r(c.z)-.0018 or c.z < .0045)]


@K.model
def hook_brush(long=.0995, wide=.0415):
    """Dish brush standing on its bristles: a white plate with a green label, over it a black handle that joins the plate only at one end, 19 mm of air between. x = 0 is the outside of that bend, +x the open end; z = 0 the bristles' tips.
    The bend's sides are flat and parallel, 19 mm apart, with points every 5 mm: there the jaws take it."""
    white, black = K.material('hook_white', (.84, .85, .84), .35), K.material('hook_black', (.030, .030, .034), .7)
    grey, label = K.material('hook_grey', (.10, .10, .105), .6), K.material('hook_label', (.33, .56, .08), .5)
    hair = K.material('hook_hair', (.60, .72, .68), .8)
    e = long
    half = lambda x: float(np.interp(x, [0, .003, .010, .020, .038, .055, e-.020, e-.010, e-.004, e],
            [.0082, .0096, .0115, .0152, .0184, wide/2, wide/2-.0004, .0180, .0135, .0065]))
    xs = [0, .003, .006, .010]+list(np.arange(.015, e-.014, .005))+[e-.010, e-.007, e-.004, e-.0015, e]
    outline = [(x, -half(x)) for x in xs]+[(x, half(x)) for x in xs[::-1]]
    plate = K.extrude('plate', outline, .0205, .0320, white, .0015, 2)
    inner = [.0230, .031, .039, .047, .055, .063, .071, e-.018, e-.012]
    dish = [(x, -half(x)+.0052) for x in inner]+[(x, half(x)-.0052) for x in inner[::-1]]
    K.cut(plate, K.extrude('dish', dish, .0305, .05, label))
    # The bend and the handle, one loft along their middle line: place, height, half its width.
    path = [((.0060, z), .0118, .0095) for z in (.0300, .0345, .0390, .0430)]+[((.0070, .0478), .0124, .0095),
            ((.0100, .0523), .0128, .0095), ((.0145, .0556), .0128, .0095), ((.0195, .0570), .0126, .0095)]
    path += [((x, .0575), .0126, .0095) for x in np.arange(.0245, .0710, .005)]+[((.0745, .0572), .0130, .0095),
            ((.0785, .0560), .0140, .0094), ((.0825, .0545), .0145, .0088), ((.0855, .0535), .0120, .0070),
            ((.0870, .0530), .0070, .0040)]
    P = np.array([p for p, _, _ in path])
    loops = []
    for i, (p, high, w) in enumerate(path):
        t = P[min(i+1, len(P)-1)]-P[max(i-1, 0)]
        t = t/np.hypot(*t)
        u = np.array([-t[1], t[0]])
        h, r = high/2, min(.0024, high/4, w/3)
        side = [(w, -h+r), (w, -h/3), (w, h/3), (w, h-r), (w-.3*r, h-.3*r), (w-r, h), (w/3, h)]
        ring = side+[(-y, q) for y, q in side[::-1]]
        ring += [(-w+.3*r, -h+.3*r), (-w+r, -h), (-w/3, -h), (w/3, -h), (w-r, -h), (w-.3*r, -h+.3*r)]
        loops.append([(p[0]+u[0]*q, y, p[1]+u[1]*q) for y, q in ring])
    bar = K.loft('bar', loops, white)
    K.paint(bar, black, lambda c, n: .0225 < c.x < .0645 and c.z > .045)
    K.paint(bar, grey, lambda c, n: c.x >= .0645 and (c.z > .0545 or c.x > .078))
    body = K.join(plate, bar)
    body.name = 'brush'
    # Bristles: one block with a scalloped edge, as the tufts stand.
    pts = K.subdivide([(x, -half(x)+.0016) for x in xs[2:-1]]+[(x, half(x)-.0016) for x in xs[2:-1][::-1]], .0016)
    edge = []
    s = 0.
    for i, p in enumerate(pts):
        q, r = np.array(pts[i-1]), np.array(pts[(i+1) % len(pts)])
        s += np.hypot(*(np.array(p)-q))
        t = (r-q)/max(1e-9, np.hypot(*(r-q)))
        edge.append(tuple(np.array(p)+np.array([-t[1], t[0]])*.0011*(1-abs(cos(pi*s/.0052)))))
    return [body, K.extrude('bristles', edge, 0, .0203, hair)]


@K.model
def black_glass_kettle(r=.080):
    """Electric kettle on its foot: black below, pale glass, steel collar, the black lid standing open. The handle is at +x."""
    black, glass = K.material('kettle_black_counter', (.030, .031, .034), .3), K.material('kettle_glass_counter', (.36, .37, .34), .08)
    steel, foot = K.material('kettle_steel_counter', (.62, .62, .61), .25, .85), K.material('kettle_foot_counter', (.33, .33, .33), .4)
    water = K.material('kettle_floor_counter', (.45, .38, .22), .3)
    parts = [K.revolve('foot', [(0, 0), (r-.002, 0), (r, .003), (r, .012), (r-.003, .0140), (0, .0140)], foot, 64),
             K.revolve('base', [(0, .0142), (r-.004, .0142), (r-.002, .018), (r-.0005, .050), (r-.004, .058), (0, .058)], black, 64),
             K.revolve('glass', [(0, .0582), (r-.0045, .0582), (r-.001, .085), (r-.0015, .115), (r-.006, .150), (r-.012, .1798), (0, .1798)], glass, 64),
             K.revolve('band', [(r-.0205, .0620)]+[(r+.0002, .0620), (r+.0006, .0640), (r+.0002, .0660), (r-.0205, .0660)]+[(r-.0205, .0620)][:0], water, 64),
             K.revolve('collar', [(0, .1800), (r-.0115, .1800), (r-.016, .2050), (0, .2050)], steel, 64),
             K.revolve('neck', [(0, .2052), (r-.0155, .2052), (r-.022, .2300), (0, .2300)], black, 64)]
    lid = K.revolve('lid', [(0, 0), (.046, 0), (.048, .003), (.048, .013), (.042, .018), (0, .019)], black, 48)
    parts += [K.move(lid, (.044, 0, .2800), (0, -80, 0)), K.box('spout', (-r-.004, -.018, .2060), (-r+.0232, .018, .2296), black, .006, 2)]
    path = K.smooth([(.040, 0, .2240), (.075, 0, .2240), (.108, 0, .2020), (.124, 0, .1600), (.120, 0, .1150), (.100, 0, .0760), (r-.008, 0, .0480)], 6)
    parts += [K.sweep('handle', path, [(.0110*a, .0140*b) for a, b in K.circle(1., 18)], black, up=(0, 1, 0))]
    return parts


@K.model
def leaning_roll(r=.056, high=.275):
    """Kitchen roll on a wire stand with a steel arm beside it."""
    paper, steel = K.material('kitchen_paper', (.90, .90, .89), .95), K.material('roll_steel_counter', (.60, .61, .62), .3, .8)
    arm = K.sweep('arm', K.smooth([(r+.016, 0, .004), (r+.018, 0, .12), (r+.018, 0, .235), (r+.017, 0, .245)], 4),
                  [(.0040*a, .0040*b) for a, b in K.circle(1., 12)], steel, up=(0, 1, 0))
    return [K.revolve('foot', [(0, 0), (r+.026, 0), (r+.026, .0038), (0, .0038)], steel, 56),
            K.revolve('roll', [(.0, .0040), (r-.002, .0040), (r, .007), (r, high-.003), (r-.002, high), (0, high)], paper, 64),
            arm]


@K.model
def black_laptop(lean=22.):
    """Open black laptop, seen from behind: 330 x 230 mm, z = 0 under it, the hinge along x at y = 0, the keys towards -y."""
    black, red = K.material('laptop_black', (.018, .018, .020), .55), K.material('laptop_logo', (.50, .50, .50), .4)
    keys, screen = K.material('laptop_keys', (.05, .05, .055), .6), K.material('laptop_screen', (.30, .36, .45), .3, emit=.4)
    lid = [K.box('lid', (-.165, 0, .0), (.165, .008, .226), black, .003, 2),
           K.box('screen', (-.155, -.0010, .012), (.155, -.0002, .214), screen),
           K.box('logo', (.105, .0082, .196), (.145, .0088, .206), red)]
    return [K.box('base', (-.165, -.232, .0004), (.165, .004, .0200), black, .004, 2),
            K.box('keys', (-.140, -.150, .0202), (.140, -.020, .0214), keys)]+[K.move(p, (0, .0065, .0218), (-lean, 0, 0)) for p in lid]


def _cord(name, points, r, mat, n=10):
    return K.sweep(name, K.smooth(points, 7), [(r*a, r*b) for a, b in K.circle(1., n)], mat, up=(.013, .021, 1))


@K.model
def bar_clutter():
    """What lies on the bar and is not used, in the bar's frame: power strip with two plugs, power brick, clear hose in loops, telephone, spice jar, spoon, knife block, paper sheets with fork and crumpled napkin, black cords."""
    white, black = K.material('clutter_white', (.80, .80, .78), .4), K.material('clutter_black', (.025, .025, .028), .5)
    hose, wood = K.material('clutter_hose', (.62, .62, .56), .25), K.material('clutter_wood', (.44, .30, .15), .5)
    paper, cream = K.material('clutter_paper', (.84, .85, .85), .9), K.material('clutter_cream', (.74, .69, .50), .5)
    brown = K.material('clutter_spice', (.17, .15, .13), .3)
    parts = []
    strip = [K.box('strip', (-.150, -.027, .0004), (.150, .027, .034), white, .005, 2)]+[K.box(f'hole_{i}_{j}',
                   (x-.004+.011*j, -.007, .0342), (x-.001+.011*j, .003, .0350),
                   black) for i, x in enumerate(np.linspace(-.08, .03, 4)) for j in (0, 1)]+[K.box('plug',
                   (.070, -.016, .0346), (.110, .014, .078), black, .006, 2)]
    parts += [K.move(p, (.772, -.172, 0), (0, 0, 233.)) for p in strip]
    parts += [K.box('brick', (.862, -.105, .0004), (.985, -.036, .033), black, .006, 2),
              K.move(K.box('phone', (-.040, -.085, .0004), (.040, .085, .011), black, .006, 2), (.602, -.490, 0), (0, 0, 4))]
    parts += [K.move(K.revolve('spice', [(0, .0004), (.0215, .0004), (.0225, .002), (.0225, .062), (0, .062)], brown, 32), (.7415, -.2000, 0)),
              K.move(K.revolve('spice_lid', [(0, .0622), (.0215, .0622), (.0215, .080), (0, .080)], black, 32), (.7415, -.2000, 0))]
    parts += [K.move(K.box('spoon', (-.080, -.005, .0004), (.040, .005, .0045), cream, .0015, 1), (.665, -.247, 0), (0, 0, 212.)),
              K.move(K.revolve('spoon_bowl', [(0, .0004), (.014, .0004), (.020, .007), (0, .007)], cream, 28), (.615, -.278, 0))]
    # Knife block against the wall.
    parts += [K.move(K.extrude('block', [(0, 0), (.078, 0), (.078, .200), (.050, .215), (0, .150)], -.042, .042, wood, .003, 1),
                     (.990, -.042, .0004), (90, 0, 0))]
    parts += [K.move(K.box(f'knife_{i}', (-.011, -.007, 0), (.011, .007, .085), black, .003, 1),
                     (1.005+.018*(i//3), -.070+.028*(i % 3), .2060+.0120*(i//3)), (0, -34, 0)) for i in range(6)]
    # Hose: two loops one on the other and an end that runs away along the front.
    loops = [(.925+.135*cos(t)*(1+.05*sin(3*t)), -.235+.105*sin(t), .0052+.0106*(t-t0)/(2*pi)*1.02) for t0 in (.4,) for t in np.linspace(t0, t0+4*pi, 26)]
    parts += [_cord('hose', loops, .0048, hose)]
    ring = [(.475+.066*cos(t), -.395+.066*sin(t), .0030+.0062*(t/(2*pi))) for t in np.linspace(0, 3.9*pi, 26)]
    parts += [_cord('hose_small', ring, .0027, hose)]
    # Sheets of kitchen paper; the front one hangs a little over the corner.
    parts += [K.extrude('sheet_a', [(.284, -.206), (.276, -.300), (.268, -.490), (.395, -.490), (.398, -.330), (.306, -.215)], .0002, .0012, paper),
              K.extrude('sheet_b', [(-.040, -.050), (.056, -.024), (.110, -.165), (.040, -.300), (-.030, -.350), (-.048, -.200)], .0002, .0010, paper)]
    parts += [K.move(K.box('fork', (-.075, -.005, .0012), (.045, .005, .0045), cream, .001, 1), (.045, -.160, 0), (0, 0, -100)),
              K.move(K.box('fork_head', (.0452, -.011, .0012), (.085, .011, .0045), cream, .001, 1), (.045, -.160, 0), (0, 0, 80))]
    q = np.random.default_rng(4)
    rings = [[(.002-.0+rr*(1+.22*sin(5*a+z*90)+.12*q.uniform(-1, 1))*cos(a),
               -.232+rr*(1+.22*sin(5*a+z*90)+.12*q.uniform(-1, 1))*sin(a), .0014+z) for a in np.linspace(0, 2*pi, 22,
               endpoint=False)] for z, rr in ((0, .034), (.010, .040), (.022, .034), (.034, .022), (.042, .008))]
    parts += [K.loft('napkin', rings, paper)]
    # Black cords: from the brick and the strip over the front edge.
    parts += [_cord('cord_a', [(.855, -.068, .018), (.790, -.050, .010), (.730, -.018, .006), (.700, .016, -.010),
                               (.690, .024, -.090), (.695, .020, -.300), (.700, .016, -.560)], .0036, black),
              _cord('cord_b',
                    [(.690, -.055, .062), (.668, -.020, .040), (.655, .016, .002), (.648, .026, -.080), (.625, .022, -.280), (.610, .016, -.520)],
                    .0034, black),
              _cord('cord_c',
                    [(.705, -.066, .060), (.672, -.030, .052), (.645, .014, .010), (.636, .024, -.070), (.600, .020, -.260), (.590, .016, -.520)],
                    .0030, black)]
    return parts
