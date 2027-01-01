"""White kitchen of DROID's IPRL recordings edf28ef3 (18 and 20 December 2023): a drawer unit with a marble top beside a stove, a sink counter across the room.

Origin: the near front top corner of the drawer unit's top at the pantry-door side. x out of the drawers into the room, y along the front away from the stove (it stands
at negative y), z up. Measured from clicks in both room cameras of 2023-12-18-18h-43m-01s and 18h-42m-40s, whose cart stands at the same place."""
from math import sin

import numpy as np

from models import kit as K, textures as T

FLOOR, WALL, TOP = -.89, -.66, 1.55                      # floor, the wall behind the counter (x), ceiling


def _marble(path):
    n = 1024
    a, b = T._noise(n, n, (7, 7), 51), T._noise(n, n, (60, 60), 52)
    vein = np.clip(1-np.abs(a+.10*b-.55)*34, 0, 1)*np.clip(2.2*T._noise(n, n, (5, 5), 53)-.9, 0, 1)
    return T._save(path, T._mix([.80, .79, .76], [.46, .45, .42], .75*vein+.05*b))


def _boards(path):
    """Broad brown planks with a long grain along u."""
    n, k = 1536, 6
    y, x = np.mgrid[0:n, 0:n]
    row = y*k//n
    r = np.random.default_rng(21)
    shift = r.integers(0, n, k)[row]
    piece = ((x+shift) % n)*2//n
    tone = r.uniform(.72, 1.2, (k, 2))[row, piece]
    grain = np.clip(.55*T._noise(n, n, (70, 3), 54)+.45*T._noise(n, n, (260, 9), 55), 0, 1)
    rgb = T._mix([.105, .068, .040], [.235, .160, .100], grain)*tone[..., None]
    rgb[(y % (n//k)) < 2] *= .45
    rgb[((x+shift) % (n//2)) < 2] *= .45
    return T._save(path, rgb)


def _checks(path, base=(.86, .84, .78)):
    """Dish towel: a white weave crossed by thin red, blue and yellow lines."""
    n = 1024
    y, x = np.mgrid[0:n, 0:n]/n
    rgb = np.ones((n, n, 3))*np.array(base)*(1-.06*T._noise(n, n, (200, 200), 56)[..., None])
    for u in (x, y):
        for at, w, c in ((.03, .012, (.55, .08, .08)), (.20, .010, (.10, .15, .38)), (.36, .012, (.80, .60, .20)),
                         (.52, .010, (.10, .15, .38)), (.68, .010, (.45, .42, .25)), (.84, .010, (.10, .15, .38)),
                         (.97, .012, (.55, .08, .08))):
            m = (np.abs(u-at) < w/2)[..., None]
            rgb = np.where(m, .35*rgb+.65*np.array(c), rgb)
    return T._save(path, rgb)


def _stuff():
    return dict(white=K.material('dishwasher_white', (.80, .80, .79), .42),
                marble=K.material('dishwasher_marble', rough=.22, image=_marble(K.TEX/'dishwasher_marble.jpg')),
                steel=K.material('dishwasher_steel', (.62, .61, .59), .28, .9),
                black=K.material('dishwasher_black', (.016, .016, .018), .12), dark=K.material('dishwasher_dark', (.030, .030, .032), .5))


def bar(name, x, y0, y1, z, mat, r=.0058, face=-.014, inset=.027):
    """Bar handle along y whose middle lies at x, on two posts from the face."""
    b = K.move(K.extrude(name, K.circle(r, 16), y0, y1, mat, .0008, 1), (x, 0, z), (-90, 0, 0))
    posts = [K.move(K.extrude(f'{name}_post_{i}', K.circle(.0052, 12), face+.0002, x-r+.0004, mat), (0, y, z),
                    (0, 90, 0)) for i, y in enumerate((y0+inset, y1-inset))]
    return [b, *posts]


def shaker(name, y0, y1, z0, z1, mat, face=-.014, thick=.0195, frame=.070, deep=.006):
    """Front with a sunk panel, facing +x."""
    ob = K.box(name, (face-thick, y0, z0), (face, y1, z1), mat, .0015, 1)
    cutter = K.loft(name+'_c',
                    [[(face-deep, y0+frame, z0+frame), (face-deep, y1-frame, z0+frame), (face-deep, y1-frame, z1-frame), (face-deep, y0+frame, z1-frame)],
                                [(face+.004, y0+frame-.007, z0+frame-.007), (face+.004, y1-frame+.007, z0+frame-.007),
                                 (face+.004, y1-frame+.007, z1-frame+.007),
                                 (face+.004, y0+frame-.007, z1-frame+.007)]], mat)
    return K.cut(ob, cutter)


@K.model
def white_drawers(slides=True):
    """White drawer unit, 48 cm wide, with a marble top (z = 0) and splash board. Its flat top drawer slides out along +x: a wooden box with a white cutlery tray; slides=False: it is fast."""
    m = _stuff()
    white, steel = m['white'], m['steel']
    wood, tray, grey = K.material('dishwasher_ply', (.62, .46, .28), .55), K.material('dishwasher_tray', (.80, .80, .78), .4), K.material('dishwasher_cutlery', (.10, .10, .105), .3, .5)
    top = K.slab('top', (WALL+.0002, -.479, -.036), (0, 0, 0), m['marble'], .9, .003)
    parts = [top, K.slab('splash', (WALL+.0002, -.479, .0002), (-.640, 0, .105), m['marble'], .9, .002),
             K.box('side_near', (WALL+.0002, -.0235, FLOOR+.0002), (-.0345, -.004, -.0362), white, .001, 1), K.box('side_far', (WALL+.0002, -.4785, FLOOR+.0002), (-.0345, -.462, -.0362), white, .001, 1),
             K.box('back', (WALL+.0004, -.4618, FLOOR+.0002), (-.640, -.0237, -.0364), white), K.box('shelf', (-.6398, -.4618, -.233), (-.040, -.0237, -.221), white),
             K.box('foot', (-.6398, -.4618, FLOOR+.0002), (-.095, -.0237, -.802), white), K.box('face_strip', (-.0344, -.474, -.0612), (-.0200, -.0238, -.0362), white),
             shaker('front_2', -.474, -.024, -.510, -.225, white), shaker('front_3', -.474, -.024, -.800, -.515, white),
             *bar('handle_2', .020, -.319, -.166, -.390, steel), *bar('handle_3', .020, -.317, -.162, -.692, steel)]
    # The drawer.
    y0, y1, x0, x1, z0, z1 = -.450, -.036, -.540, -.0338, -.205, -.092
    d = [K.box('d_front', (-.0336, -.474, -.217), (-.014, -.024, -.0625), white, .0015, 1), *bar('d_handle', .020, -.323, -.173, -.135, steel),
         K.box('d_left', (x0, y0, z0), (x1, y0+.013, z1), wood), K.box('d_right', (x0, y1-.013, z0), (x1, y1, z1), wood), K.box('d_back', (x0, y0+.0132, z0), (x0+.013, y1-.0132, z1), wood),
         K.box('d_floor', (x0+.0132, y0+.0132, z0), (x1, y1-.0132, z0+.008), wood)]
    a, b, f, e, g = y0+.020, y1-.020, z0+.0082, -.480, -.045
    d += [K.box('d_tray_floor', (e, a, f), (g, b, f+.004), tray)]
    d += [K.box(f'd_wall_{i}', (e, y, f+.0042), (g, y+.004, f+.052), tray, .001, 1) for i, y in enumerate((a, a+.115, a+.230, b-.004))]
    d += [K.box(f'd_end_{i}', (x, a+.0042, f+.0042), (x+.004, b-.0042, f+.051), tray) for i, x in enumerate((e, g-.004))]
    for i in range(3):
        for k in range(4):
            y, x = a+.024+.115*i+.021*k, e+.06+.012*((3*k+i) % 4)
            d.append(K.sweep(f'd_piece_{i}{k}', K.smooth([(x, y, f+.012+.002*k), (x+.10, y+.004*(k % 2), f+.010+.002*k), (x+.21, y, f+.016+.002*k)], 4), [(-.007, -.0011), (.007, -.0011), (.007, .0011), (-.007, .0011)], grey, (0, 0, 1)))
    drawer = d[0]
    for p in d[1:]:
        drawer = K.join(drawer, p)
    drawer.name = 'drawer'
    return parts+[drawer], (dict(drawer=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .45], q0=0.)) if slides else {})


def _hung_towel(name, y0, y1, front, back, mat, x=.034, z=-.085, r=.0135, thick=.005):
    """A towel over the oven's bar, in section an upside-down U."""
    a = [np.pi*(1-k/10) for k in range(11)]
    outer = [(x+(r+thick)*np.cos(t), z+(r+thick)*np.sin(t)) for t in a]
    inner = [(x+r*np.cos(t), z+r*np.sin(t)) for t in a[::-1]]
    line = [(x-r-thick, back), *outer, (x+r+thick, front), (x+r, front), *inner, (x-r, back)]
    return K.extrude(name, line[::-1], y0, y1, mat, axes='xzy')


@K.model
def round_room(crock=True, towels=True, flask=True, light=7.):
    """The kitchen round the drawer unit: black stove with towels on its bar, microwave, cupboards, fridge, white pantry doors, across the room the sink counter under a window."""
    m = _stuff()
    white, steel, black, dark, marble = (m[k] for k in ('white', 'steel', 'black', 'dark', 'marble'))
    paint, trim = K.material('dishwasher_wall', (.40, .345, .275), .9), K.material('dishwasher_trim', (.78, .78, .77), .5)
    cream, floor = K.material('dishwasher_cream', (.66, .56, .38), .9), K.material('dishwasher_floor', rough=.42, image=_boards(K.TEX/'dishwasher_floor.jpg'))
    lamp, clock = K.material('dishwasher_lamp', (1., .93, .80), .5, emit=light), K.material('dishwasher_display', (.03, .05, .05), .2, emit=.4)
    F, x1, y0, y1 = FLOOR, 1.78, -2.60, 2.10
    parts = [K.slab('floor', (WALL-.12, y0-.1, F-.05), (x1+.1, y1+.1, F), floor, 1.15, 1), K.box('ceiling', (WALL-.12, y0-.1, TOP), (x1+.1, y1+.1, TOP+.05), trim),
             K.box('wall_back', (WALL-.10, y0, F+.0002), (WALL, .028, TOP-.0002), paint), K.box('wall_doors', (WALL-.10, .0282, F+.0002), (WALL-.03, y1, TOP-.0002), trim),
             K.box('wall_far', (WALL-.10, y0-.1, F+.0002), (x1, y0-.0002, TOP-.0002), cream), K.box('wall_sink', (x1, y0-.1, F+.0002), (x1+.1, y1, TOP-.0002), cream),
             K.box('wall_near', (WALL-.10, y1+.0002, F+.0002), (x1+.1, y1+.1, TOP-.0002), paint), K.box('skirting', (WALL+.72, y0, F+.0004), (1.10, y0+.014, F+.10), trim, .003, 1)]
    # Pantry doors with their frame, in the wall beside the drawer unit.
    parts += [K.box('jamb_0', (WALL-.0298, .0284, F+.0004), (WALL+.018, .095, 1.17), trim, .004, 2), K.box('jamb_1', (WALL-.0298, 1.075, F+.0004), (WALL+.018, 1.145, 1.17), trim, .004, 2), K.box('lintel', (WALL-.0298, .0284, 1.1702), (WALL+.018, 1.145, 1.24), trim, .004, 2)]
    for i, (a, b) in enumerate(((.099, .583), (.587, 1.071))):
        for j, (p, q) in enumerate(((F+.012, -.12), (-.1198, 1.166))):
            parts.append(shaker(f'door_{i}{j}', a, b, p, q, trim, WALL-.004, .0255, .105, .008))
        y, s = (b-.055, -1) if i == 0 else (a+.055, 1)
        parts += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.028, 0), (.028, .008), (.011, .012), (.011, .045), (0, .045)], steel, 24), (WALL-.0038, y, .02), (0, 90, 0)), K.box(f'lever_{i}', (WALL+.0414, min(y, y+.11*s), .011), (WALL+.054, max(y, y+.11*s), .029), steel, .004, 2)]
    # Stove.
    a, b = -1.243, -.485
    parts += [K.box('stove', (WALL+.02, a, F+.02), (-.034, b, -.0302), dark, .002, 1), K.box('hob', (WALL+.02, a, -.030), (-.002, b, -.004), black, .003, 2), K.box('hob_rim', (-.0018, a, -.034), (.004, b, -.004), steel, .001, 1),
              K.box('oven_strip', (-.0338, a+.004, -.140), (.0, b-.004, -.0362), steel, .003, 1), K.box('oven_door', (-.0338, a+.004, -.640), (.0, b-.004, -.1404), black, .004, 2), K.box('oven_drawer', (-.0338, a+.004, F+.10), (-.004, b-.004, -.6420), black, .004, 2),
              *bar('oven_bar', .034, a+.021, b-.010, -.085, steel, .0095, .0, .030),
              K.move(K.box('stove_back', (0, a, 0), (.060, b, .165), steel, .004, 2), (WALL+.022, 0, .108), (0, -10, 0)), K.box('stove_neck', (WALL+.022, a, -.0038), (WALL+.075, b, .1118), black)]
    for i, y in enumerate((-1.175, -1.105, -.632, -.555)):
        parts.append(K.move(K.revolve(f'stove_knob_{i}', [(0, 0), (.024, 0), (.024, .004), (.019, .007), (.017, .026), (0, .027)], steel, 24), (WALL+.0963, y, .200), (0, 80, 0)))
    parts.append(K.move(K.box('stove_display', (0, -.98, 0), (.003, -.75, .080), clock), (WALL+.0890, 0, .158), (0, -10, 0)))
    if towels:
        parts += [_hung_towel('towel_teal', -1.118, -1.006, -.435, -.300, K.material('dishwasher_teal', (.05, .40, .42), .95)), _hung_towel('towel_blue', -.877, -.644, -.382, -.330, K.material('dishwasher_greyblue', (.20, .25, .31), .95))]
    # Over it and beyond: microwave, cupboards, a second counter, the fridge.
    parts += [K.box('microwave', (WALL+.0002, a, .52), (-.27, b, .93), steel, .004, 2), K.box('microwave_door', (-.2698, a+.01, .535), (-.255, b-.17, .92), black, .003, 1), K.box('microwave_bar', (-.2696, b-.150, .56), (-.235, b-.130, .90), steel, .004, 2),
              K.box('over', (WALL+.0002, a, .9302), (-.33, b, TOP-.0004), white), K.box('cupboard', (WALL+.0002, -.480, .470), (-.350, -.055, 1.42), white, .001, 1), shaker('cupboard_door', -.478, -.057, .473, 1.417, white, -.330, .0195, .062)]
    parts += [K.move(K.extrude('cupboard_pull', K.circle(.0058, 14), .515, .665, steel), (-.296, -.455, 0)), *(K.move(K.extrude(f'cupboard_pull_{i}', K.circle(.005, 10), -.3298, -.3015, steel), (0, -.455, z), (0, 90, 0)) for i, z in enumerate((.54, .64)))]
    c = -1.72
    parts += [K.slab('counter_2', (WALL+.0002, c, -.036), (0, a-.006, 0), marble, .9, .003), K.slab('splash_2', (WALL+.0002, c, .0002), (-.640, a-.006, .105), marble, .9, .002), K.box('cabinet_2', (WALL+.0002, c, FLOOR+.10), (-.0345, a-.007, -.0362), white),
              shaker('cabinet_2_door', c+.004, a-.010, -.800, -.225, white), K.box('cabinet_2_front', (-.0336, c+.004, -.217), (-.014, a-.010, -.0625), white, .0015, 1), *bar('cabinet_2_bar', .020, c+.16, c+.31, -.135, steel),
              K.box('cupboard_2', (WALL+.0002, c, .470), (-.330, a-.006, 1.42), white, .003, 1),
              K.box('fridge', (WALL+.0002, c-.80, F+.02), (.02, c-.006, .90), black, .006, 2), K.box('fridge_door', (.0202, c-.79, F+.05), (.075, c-.012, .895), steel, .008, 2), K.box('fridge_bar', (.0752, c-.10, -.45), (.115, c-.075, .60), steel, .005, 2)]
    if crock:
        parts += [K.move(K.revolve('crock', [(0, 0), (.055, 0), (.058, .003), (.058, .165), (.055, .165), (.055, .006), (0, .006)], steel, 40), (-.517, -1.345, .0002))]
        for i, (dx, dy, h) in enumerate(((.02, .01, .31), (-.02, .02, .29), (0, -.03, .33), (.03, -.02, .27))):
            parts.append(K.sweep(f'utensil_{i}', [(-.517+.4*dx, -1.345+.4*dy, .010), (-.517+1.6*dx, -1.345+1.6*dy, h)], K.circle(.006, 8), dark if i % 2 else K.material('dishwasher_spoon', (.50, .32, .16), .6), (1, 0, 0)))
        parts += [K.move(K.revolve('oil', [(0, 0), (.032, 0), (.034, .004), (.034, .17), (.013, .22), (.013, .27), (0, .27)], K.material('dishwasher_oil', (.25, .20, .04), .15), 32), (-.44, -1.50, .0002)), K.move(K.revolve('mill', [(0, 0), (.026, 0), (.020, .05), (.024, .12), (.018, .15), (.024, .19), (0, .205)], dark, 28), (-.36, -1.42, .0002))]
    if flask:
        parts.append(K.move(K.revolve('black_flask', [(0, 0), (.034, 0), (.036, .003), (.036, .20), (.026, .222), (.026, .228), (.030, .230), (.030, .285), (.027, .290), (0, .290)], dark, 40), (-.568, -.426, .0002)))
    parts += [K.box('outlet', (WALL+.0002, -.292, .235), (WALL+.007, -.214, .352), trim, .002, 1), *(K.box(f'socket_{i}', (WALL+.0072, -.268, z), (WALL+.0085, -.238, z+.034), dark) for i, z in enumerate((.254, .300)))]
    # Across the room: the sink counter, a window with a bamboo blind over it, cupboards at its sides.
    s, e = 1.10, .95
    parts += [K.slab('sink_top_a', (s, y0+.0002, -.036), (x1-.0002, -1.42, 0), marble, .9, .003), K.slab('sink_top_b', (s, -.72, -.036), (x1-.0002, e, 0), marble, .9, .003), K.slab('sink_top_c', (s, -1.4198, -.036), (s+.09, -.7202, 0), marble, .9, 0), K.slab('sink_top_d', (x1-.14, -1.4198, -.036), (x1-.0002, -.7202, 0), marble, .9, 0),
              K.box('sink_floor', (s+.0902, -1.4196, -.21), (x1-.1402, -.7204, -.205), steel), K.box('sink_a', (s+.0902, -1.4196, -.2048), (x1-.1402, -1.4150, -.002), steel), K.box('sink_b', (s+.0902, -.7250, -.2048), (x1-.1402, -.7204, -.002), steel),
              K.box('sink_c', (s+.0902, -1.4148, -.2048), (s+.095, -.7252, -.002), steel), K.box('sink_d', (x1-.145, -1.4148, -.2048), (x1-.1402, -.7252, -.002), steel), K.box('sink_e', (s+.0952, -1.075, -.2048), (x1-.1452, -1.070, -.03), steel),
              K.sweep('faucet', K.smooth([(x1-.07, -1.07, .0002), (x1-.07, -1.07, .22), (x1-.10, -1.07, .31), (x1-.17, -1.07, .33), (x1-.23, -1.07, .28), (x1-.24, -1.07, .20)], 6), K.circle(.013, 16), steel, (0, 1, 0)),
              K.box('sink_cabinet_a', (s+.034, y0+.0002, F+.10), (x1-.0002, -1.44, -.0362), white), K.box('sink_cabinet_b', (s+.034, -.70, F+.10), (x1-.0002, e-.004, -.0362), white), K.box('sink_cabinet_c', (s+.034, -1.4398, F+.10), (x1-.0002, -.7002, -.25), white),
              K.box('sink_foot', (s+.09, y0+.0002, F+.0002), (x1-.0002, e-.004, F+.0998), dark), K.box('sink_lip', (s+.034, -1.4398, -.2498), (s+.080, -.7002, -.0362), white)]
    k = 0
    for p, q in ((-2.59, -2.10), (-1.49, -1.045), (-1.041, -.60), (-.596, -.15), (-.146, .39), (.394, .94)):
        parts += [K.box(f'sink_drawer_{k}', (s+.0145, p+.003, -.217), (s+.0338, q-.003, -.0625), white, .0015, 1), K.move(shaker(f'sink_door_{k}', -q+.003, -p-.003, -.785, -.225, white), (s, 0, 0), (0, 0, 180))]
        parts += [K.box(f'sink_bar_{k}', (s-.026, (p+q)/2-.075, -.141), (s-.014, (p+q)/2+.075, -.129), steel, .004, 2), K.box(f'sink_pull_{k}', (s-.026, q-.045, -.42), (s-.014, q-.033, -.27), steel, .004, 2)]
        k += 1
    parts += [K.box('dishwasher', (s+.008, -2.095, -.785), (s+.0338, -1.495, -.050), steel, .004, 2), K.box('dishwasher_bar', (s-.030, -2.04, -.125), (s-.012, -1.55, -.107), steel, .004, 2)]
    bamboo, day = K.material('dishwasher_bamboo', (.50, .30, .11), .7), K.material('dishwasher_window', (.60, .55, .45), .3)
    parts += [K.box('window', (x1-.02, -1.55, .16), (x1-.0002, -.60, 1.15), trim, .003, 1), K.box('window_pane', (x1-.024, -1.50, .20), (x1-.0202, -.65, 1.10), day), *(K.box(f'blind_{i}', (x1-.036, -1.50, .30+.08*i), (x1-.026, -.65, .377+.08*i), bamboo, .003, 1) for i in range(10)),
              K.box('cupboard_3', (x1-.33, y0+.0004, .45), (x1-.0002, -1.62, 1.42), white, .003, 1), K.box('cupboard_4', (x1-.33, -.52, .45), (x1-.0002, .94, 1.42), white, .003, 1)]
    parts += [K.box(f'lamp_{i}', (x-.20, y-.20, TOP-.03), (x+.20, y+.20, TOP-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((.55, -1.35), (.60, .75)))]
    return K.cut_up(parts)


@K.model
def white_cloth(corners=((-.066, -.375), (-.022, -.107), (-.262, -.076), (-.308, -.340)), thick=.0032):
    """White dish towel with thin red, blue and yellow checks, lying flat: its four corners as they lie, counterclockwise."""
    mat = K.material('dishwasher_checks', rough=.95, image=_checks(K.TEX/'dishwasher_checks.jpg'))
    c = np.array(corners)
    line = [tuple(p) for p in K.subdivide([tuple(p) for p in c], .02)]
    mid, r = c.mean(0), np.random.default_rng(4)
    line = [tuple(np.array(p)+(mid-np.array(p))*.012*(1+sin(17*i)+r.uniform(-.4, .4))) for i, p in enumerate(line)]
    ob = K.extrude('cloth', line, 0, thick, mat, .0010, 2)
    M = np.linalg.lstsq(np.c_[c, np.ones(4)], np.array([(0, 0), (1, 0), (1, 1), (0, 1)]), rcond=None)[0]
    uv = ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')
    for lo in ob.data.loops:
        p = ob.data.vertices[lo.vertex_index].co
        uv.data[lo.index].uv = np.array([p.x, p.y, 1.])@M
    return [ob]


@K.model
def black_toaster(travel=.069, cord=((-.05, .070, .0055), (-.045, .200, .0055), (-.10, .262, .0055), (-.20, .215, .0055),
        (-.27, .130, .030), (-.33, .12, .12), (-.41, .10, .25), (-.455, .115, .306))):
    """Black two-slice toaster, 128 mm wide, its steel front towards +x: a black lever in a sunk channel, a round knob below it, three buttons. The origin lies on the counter below the
    front's middle. The lever slides down; its middle starts 144 mm above the counter. cord: from under the body to the wall."""
    m = _stuff()
    skin, steel, dark = K.material('black_toaster', (.018, .018, .017), .38), m['steel'], K.material('dishwasher_slot', (.006, .006, .006), .7)
    grey, silver = K.material('dishwasher_channel', (.50, .49, .47), .35, .8), K.material('dishwasher_lip', (.80, .79, .77), .18, .9)
    L, w = .207, .064

    def ring(z, d):
        return [(x, y, z) for x, y in K.rounded_rect((-L+d, -w+d), (-d, w-d), .026, 6)]
    body = K.loft('body', [ring(z, d) for z, d in ((.008, .020), (.014, .013), (.024, .006), (.040, .0015), (.056, 0),
                                (.158, 0), (.170, .002), (.180, .008), (.186, .017), (.188, .026))], skin)
    for i, y in enumerate((-.022, .022)):
        K.cut(body, K.extrude(f'bread_{i}', K.rounded_rect((-L+.036, y-.013), (-.036, y+.013), .005, 3), .090, .2, dark))
    K.cut(body, K.box('channel_c', (-.0052, -.0195, .050), (.01, .0195, .164), skin))
    parts = [body]
    plate = K.extrude('plate', K.rounded_rect((-.046, .021), (.046, .179), .008, 4), -.0010, .0022, steel, axes='yzx')
    K.cut(plate, K.box('channel_p', (-.01, -.0193, .0502), (.01, .0193, .1638), steel))
    parts += [plate, K.box('channel', (-.0051, -.0192, .0503), (-.0040, .0192, .1637), grey),
              K.box('slot', (-.0039, -.0025, .064), (-.0034, .0025, .160), dark),
              K.box('lip', (-.0033, -.0190, .0504), (.0075, .0190, .0570), silver, .002, 2)]
    parts += [K.move(K.extrude(f'foot_{i}', K.circle(.008, 14), .0002, .0085, dark),
                     (x, y, 0)) for i, (x, y) in enumerate(((-.045, -.033), (-.045, .033), (-.162, -.033), (-.162, .033)))]
    parts.append(K.move(K.revolve('browning', [(0, 0), (.0165, 0), (.0165, .013), (.0155, .0205), (.0140, .0215), (0, .0215)], skin, 36),
                        (.0024, 0, .0365), (0, 90, 0)))
    parts += [K.move(K.revolve(f'button_{i}', [(0, 0), (.0062, 0), (.0062, .0010), (.0052, .0018), (0, .0018)], grey, 24),
                     (.0024, -.0325, z), (0, 90, 0)) for i, z in enumerate((.036, .055, .074))]
    if cord:
        parts.append(K.sweep('cord', K.smooth([tuple(p) for p in cord], 8), K.circle(.0032, 8), dark, (.3, .2, .9)))
        parts.append(K.box('plug', (cord[-1][0]-.012, cord[-1][1]-.014, cord[-1][2]-.010),
                           (cord[-1][0]+.004, cord[-1][1]+.014, cord[-1][2]+.012), dark, .003, 2))
        K.join(parts[-2], parts.pop())
    # The lever's cap: a half round, hollow from above.
    half = [(-.0028+.0255*sin(a)**.8 if sin(a) > 0 else -.0028, -.0185*np.cos(a)) for a in np.linspace(0, np.pi, 23)]
    cap = K.extrude('lever', half, .137, .151, skin, .0012, 2)
    K.cut(cap, K.extrude('hollow', [(max(x*.82+.0005, .0008), y*.84) for x, y in half], .1465, .16, skin))
    return parts+[cap], dict(lever=dict(joint='slide', axis=[0., 0., -1.], limits=[0., travel], q0=0.))


WIRE = (.62, .63, .63)


def _wire(name, points, mat, r=.0021, step=.06, up=(0, 0, 1), sides=6):
    """Round wire along a polyline, its long stretches in short pieces (the search for contacts looks at upright boxes round a few triangles)."""
    P = [np.array(points[0], float)]
    for p in points[1:]:
        p = np.array(p, float)
        n = max(1, int(np.ceil(np.linalg.norm(p-P[-1])/step)))
        P += [P[-1]+(p-P[-1])*k/n for k in range(1, n+1)]
    if np.allclose(P[0], P[-1]):
        P[-1] = P[-1]+(P[-2]-P[-1])*.0004/np.linalg.norm(P[-2]-P[-1])            # a ring: its ends do not quite touch
    return K.sweep(name, [tuple(p) for p in P], K.circle(r, sides), mat, up)


def _tub(name, a, b, deep, mat, wall=.0022):
    """Food box of thin plastic, open upwards, its rim a x b, standing on z = 0."""
    ring = lambda z, d, r: [(x, y, z) for x, y in K.rounded_rect((-a/2+d, -b/2+d), (a/2-d, b/2-d), r, 5)]
    out = K.loft(name, [ring(0, .020, .022), ring(.004, .014, .026), ring(deep-.010, .005, .034), ring(deep-.008, 0, .038), ring(deep, 0, .038)], mat)
    return K.cut(out, K.loft(name+'_c', [ring(wall, .021, .021), ring(.007, .0165, .024), ring(deep+.004, .005+wall, .032)], mat))


@K.model
def dishwasher(out=.45):
    """Built-in dishwasher with its door lying open, the lower rack drawn out on it. Origin: the counter's front top corner at the side wall; x out into the room, y towards the wall
    (which is y = 0), z up from the counter's top. Joint `rack`: the upper rack rolls out along +x, 0 is shut; what lies in it is part of it."""
    m = _stuff()
    wire, tub = K.material('dishwasher_wire', WIRE, .35, .5), K.material('dishwasher_tubwall', (.055, .055, .060), .35, .5)
    frame = K.material('dishwasher_frame', (.125, .125, .120), .5)
    door, dark, lid = K.material('dishwasher_door', (.36, .36, .345), .45), m['dark'], K.material('dishwasher_grid', (.52, .52, .50), .5)
    clear, clear2 = K.material('dishwasher_clear', (.50, .56, .55), .25), K.material('dishwasher_clear2', (.36, .38, .36), .3)
    blue, plum = K.material('dishwasher_blue', (.040, .035, .20), .3), K.material('dishwasher_plum', (.10, .045, .12), .3)
    red, wood = K.material('dishwasher_red', (.62, .04, .04), .4), K.material('dishwasher_spoon', (.62, .46, .24), .7)
    orange = K.material('dishwasher_orange', (.66, .17, .05), .4)
    y0, y1 = -.673, -.0965
    shell = K.box('shell', (-.62, y0, -.86), (-.0005, y1, -.0480), tub)
    K.cut(shell, K.extrude('inner', K.rounded_rect((y0+.022, -.800), (y1-.016, -.086), .045, 6), -.600, .05, tub, axes='yzx'))
    K.paint(shell, frame, lambda c, n: c.x > -.003)
    parts = [shell, K.box('gasket', (-.030, y0+.004, -.0478), (-.012, y1-.004, -.0366), dark)]
    parts += [K.box(f'rail_{i}', (-.56, min(a, b), -.300), (-.03, max(a, b), -.276), m['steel'], .002,
                    1) for i, (a, b) in enumerate(((y0+.0222, y0+.034), (y1-.028, y1-.0162)))]
    # The open door, its shallow basin, and the lower rack on it.
    leaf = K.box('leaf', (.004, y0+.001, -.815), (.675, y1-.002, -.735), door, .012, 2)
    K.cut(leaf, K.extrude('basin', K.rounded_rect((.05, y0+.06), (.60, y1-.06), .05, 5), -.752, -.70, door))
    parts += [leaf, K.box('hinge_cover', (-.012, y0+.03, -.858), (.0038, y1-.03, -.802), frame, .002, 1)]
    X0, X1, Y0, Y1, Z0, Z1 = -.03, .515, -.606, -.150, -.700, -.560
    ring = lambda z, d=0.: [(X0+d, Y0+d, z), (X1-.05, Y0+d, z), (X1-d, Y0+.05, z), (X1-d, Y1-.05, z), (X1-.05, Y1-d, z), (X0+d, Y1-d, z), (X0+d, Y0+d, z)]
    parts += [_wire(f'low_ring_{i}', ring(z), wire, r, .12) for i, (z, r) in enumerate(((Z1, .0026), (Z1-.045, .0020), (Z0, .0026)))]
    parts += [_wire(f'low_x_{i}', [(X0, y, Z0), (X1, y, Z0)], wire, .002, .12) for i, y in enumerate(np.linspace(Y0+.055, Y1-.12, 6))]
    parts += [_wire(f'low_y_{i}', [(x, Y0, Z0-.0035), (x, Y1, Z0-.0035)], wire, .002, .12) for i, x in enumerate(np.linspace(X0+.05, X1-.06, 7))]
    parts += [_wire(f'low_up_{i}', [(x, y, Z0), (x, y, Z1)], wire, .0018, 1., (1, 0, 0), 5) for i, (x, y) in enumerate([(x,
            Y0) for x in np.linspace(X0+.02, X1-.06, 9)]+[(X1, y) for y in np.linspace(Y0+.06, Y1-.06, 7)]+[(x,
            Y1) for x in np.linspace(.20, X1-.06, 4)])]
    parts += [_wire(f'tine_{i}_{j}', [(x, y, Z0), (x-.012, y, Z0+.075)], wire, .0018, 1., (1, 0, 0),
                    5) for i, y in enumerate((-.500, -.390, -.290)) for j, x in enumerate(np.linspace(.12, X1-.05, 8))]
    parts += [K.move(K.revolve(f'wheel_{i}', [(0, 0), (.017, 0), (.017, .008), (0, .008)], dark, 20), (x, y, -.7175),
                     (90, 0, 0)) for i, (x, y) in enumerate(((.13, Y0-.004), (.40, Y0-.004)))]
    # Cutlery basket: dark ribbed box, light grids on top, a high handle.
    bx0, bx1, by0, by1, bz = .070, .438, -.238, -.158, -.492
    basket = K.box('basket', (bx0, by0, -.690), (bx1, by1, bz-.004), dark, .004, 1)
    parts.append(basket)
    parts += [K.box(f'rib_{i}', (bx0+.006, by0-.0022, z), (bx1-.006, by0-.0002, z+.004), dark) for i, z in enumerate(np.linspace(-.675, -.52, 9))]
    for i, (a, b, n) in enumerate(((bx0+.004, .150, 6), (.156, .318, 13), (.352, bx1-.004, 6))):
        g = K.box(f'grid_{i}', (a, by0+.004, bz-.0038), (b, by1-.004, bz), lid)
        w = (b-a-.006)/n
        for k in range(n):
            for lo, hi in ((by0+.010, -.202), (-.196, by1-.010)):
                K.cut(g, K.box('slot', (a+.003+w*k+.0025, lo, bz-.0022), (a+.003+w*(k+1)-.0025, hi, bz+.01), dark))
        parts.append(g)
    parts += [K.box(f'post_{i}', (x, -.207, bz+.0002), (x+.022, -.189, -.420), dark, .003, 1) for i, x in enumerate((.153, .320))]
    parts.append(K.box('grip', (.148, -.208, -.4198), (.347, -.188, -.400), dark, .005, 2))
    # The upper rack, drawn shut: rim, a lower double bar at its front, bottom ring, uprights, floor of wires.
    x, back, a, b, top, second, low = .037, -.465, -.592, -.129, -.194, -.242, -.332
    dip = -.2265                                            # both bars hang lower across the front, where the hand takes the rack; drawn out, the rack droops 3 % (bar in both cameras: -.234 at 70 mm, -.237 at 365, -.239 at 405, each to 4 mm; at 70 mm the rising finger still pushes it, so it is not below -.230)
    rim = [(back, a, top), (x-.036, a, top), (x-.004, a+.019, top), (x-.004, a+.036, top), (x-.006, a+.043, top-.018),
           (x-.007, a+.060, dip), (x-.007, b-.058, dip), (x-.006, b-.041, top-.018), (x-.004, b-.034, top),
           (x-.004, b-.022, top), (x-.036, b, top), (back, b, top), (back, a, top)]
    flat = lambda z, d, e: [(back+d, a+d, z), (x-.036, a+d, z), (x+e, a+.030, z), (x+e, b-.030, z), (x-.036, b-d, z), (back+d, b-d, z), (back+d, a+d, z)]
    front = [(back, a, second), (x-.036, a, second), (x-.003, a+.030, second), (x-.006, a+.060, dip-.027),
             (x-.006, b-.058, dip-.027), (x-.003, b-.030, second), (x-.036, b, second), (back, b, second),
             (back, a, second)]
    body = [_wire('rim', rim, wire, .0028, .05, sides=8), _wire('second', front, wire, .0024, .05, sides=8),
            _wire('bottom', flat(low, 0., -.002), wire, .0024, .05)]
    ups = [(back, y) for y in np.linspace(a+.05, b-.05, 7)]+[(u, v) for v in (a, b) for u in np.linspace(back+.04, x-.045, 10)]
    body += [_wire(f'up_{i}', [(u, v, low), (u, v, top)], wire, .0017, .07, (1, 0, 0), 5) for i, (u, v) in enumerate(ups)]
    body += [_wire(f'front_{i}', [(x-.003, y, low), (x-.0025, y, dip-.027), (x-.0065, y, dip)], wire, .0017, .07, (1, 0, 0),
                   5) for i, y in enumerate(np.linspace(-.542, -.192, 7))]
    body += [_wire(f'floor_x_{i}', [(back, y, low), (x-.002, y, low)], wire, .0018, .07) for i, y in enumerate(np.linspace(a+.055, b-.055, 7))]
    body += [_wire(f'floor_y_{i}', [(u, a, low-.0035), (u, b, low-.0035)], wire, .0018, .07) for i, u in enumerate(np.linspace(back+.045, x-.05, 8))]
    body += [_wire(f'prong_{i}_{j}', [(u, v, low), (u, v, low+.062)], wire, .0017, 1., (1, 0, 0),
                   5) for i, v in enumerate((-.475, -.400, -.325)) for j, u in enumerate(np.linspace(back+.09, x-.095, 6))]
    body += [K.box(f'height_{i}', (-.235, min(p, q), -.291), (-.190, max(p, q), -.187), dark, .004,
                   1) for i, (p, q) in enumerate(((a-.012, a+.010), (b-.010, b+.0035)))]
    body.append(K.move(_tub('box_front', .170, .165, .075, clear), (x-.012, -.505, low+.087), (0, -83, 0)))
    body.append(K.move(_tub('box_front_2', .150, .140, .060, clear), (x-.115, -.480, low+.080), (0, -76, 0)))
    body.append(K.move(_tub('box_back', .185, .130, .070, clear2), (x-.270, -.515, low+.096), (0, -86, 0)))
    body.append(K.move(K.revolve('lid_round', [(0, 0), (.083, 0), (.086, .003), (.086, .009), (.080, .010), (.074, .006), (0, .006)], blue, 40),
                       (x-.300, -.395, low+.088), (0, 78, 0)))
    body.append(K.move(_tub('lid_square', .135, .150, .014, plum), (x-.150, -.285, low+.072), (0, -74, 0)))
    body += [K.box('clip', (x-.140, -.222, low+.095), (x-.120, -.200, low+.125), red, .003,
                   1), K.move(K.extrude('spatula', K.rounded_rect((-.03, -.026), (.05, .026), .012, 4), 0, .004, orange, .001, 1),
                   (x-.215, -.215, low+.040), (0, -60, 12)),
             _wire('spoon', [(x-.31, -.200, low+.022), (x-.010, -.163, low+.030)], wood, .0065, .06, sides=10)]
    rack = body[0]
    for part in body[1:]:
        K.join(rack, part)
    rack.name = 'rack'
    return K.cut_up(parts)+[rack], dict(rack=dict(joint='slide', axis=[.99955, 0., -.03], limits=[-.008, out], q0=0.))


@K.model
def round_nook(light=8.):
    """The kitchen's corner round the dishwasher, same origin as dishwasher: counter with splash boards, side wall, cupboards, a fridge across, bowls and lids on the counter."""
    m = _stuff()
    white, steel, dark, marble = m['white'], m['steel'], m['dark'], m['marble']
    wall, floor, trim = K.material('dishwasher_wall2', (.60, .57, .52), .9), K.material('dishwasher_floor', rough=.42, image=_boards(K.TEX/'dishwasher_floor.jpg')), K.material('dishwasher_trim', (.78, .78, .77), .5)
    fridge, lamp = K.material('dishwasher_fridge', (.30, .29, .275), .38, .6), K.material('dishwasher_lamp2', (1., .94, .84), .5, emit=light)
    blue, red, clear = K.material('dishwasher_lid_blue', (.09, .14, .42), .35), K.material('dishwasher_lid_red', (.60, .10, .03), .35), K.material('dishwasher_clear3', (.66, .67, .62), .3)
    f, h, w = -.900, 1.55, -2.7
    parts = [K.slab('counter', (-.65, w, -.036), (0, -.0004, 0), marble, .9, .003), K.box('splash', (-.6298, -.020, .0002), (-.002, -.0004, .105), marble, .002, 1), K.box('splash_back', (-.65, w, .0002), (-.630, -.0004, .105), marble, .002, 1),
             K.box('wall_back', (-.75, w, f), (-.6502, .10, h), wall), K.box('wall_side', (-.6500, .0002, f), (2.4, .10, h), wall), K.slab('floor', (-.75, -3.4, f-.05), (2.4, .10, f-.0002), floor, 1.15, 0), K.box('ceiling', (-.75, -3.4, h+.0002), (2.4, .10, h+.05), trim),
             K.box('wall_far', (-.75, -3.5, f), (2.4, -3.4002, h), wall), K.box('wall_end', (2.4002, -3.4, f), (2.5, .10, h), wall), K.box('skirting', (.03, -.014, f+.0002), (.90, -.0002, f+.085), trim, .003, 1),
             K.box('filler', (-.050, -.0955, f+.0002), (-.022, -.0004, -.0362), white, .001, 1), K.box('base', (-.62, w, f+.10), (-.036, -.680, -.0364), white), K.box('toe', (-.60, w, f+.0002), (-.09, -.680, f+.0998), dark)]
    for i in range(4):
        y = -.684-.46*i
        parts += [shaker(f'door_{i}', y-.455, y, f+.11, -.215, white), K.box(f'drawer_{i}', (-.0335, y-.455, -.210), (-.014, y, -.042), white, .0015, 1), *bar(f'pull_{i}', .020, y-.32, y-.14, -.125, steel)]
    # Cupboards above, the fridge, sockets, lamps.
    parts += [K.box('upper', (-.6498, -2.2, .458), (-.350, -.0004, 1.25), white)]
    for i, (a, b) in enumerate(((-.762, -.202), (-.199, -.004), (-1.48, -.766), (-2.19, -1.484))):
        parts.append(shaker(f'upper_{i}', a, b, .462, 1.246, white, face=-.330, frame=.055 if b-a > .3 else .045))
    parts += [K.box(f'upper_bar_{i}', (-.300, y, .50), (-.289, y+.011, .68), steel, .003, 1) for i, y in enumerate((-.235, -.182))]
    parts += [K.box(f'upper_post_{i}{j}', (-.3298, y+.002, z), (-.3002, y+.009, z+.007), steel) for i, y in enumerate((-.235, -.182)) for j, z in enumerate((.525, .650))]
    parts += [K.box('fridge', (.945, -.925, f+.03), (1.65, -.030, .86), dark, .004, 1), K.box('fridge_door', (.900, -.922, -.200), (.9448, -.033, .855), fridge, .012, 3), K.box('fridge_drawer', (.900, -.922, f+.06), (.9448, -.033, -.215), fridge, .012, 3),
              K.box('fridge_bar', (.855, -.80, -.270), (.872, -.16, -.250), dark, .004, 1), *(K.box(f'fridge_post_{i}', (.8722, y, -.268), (.8998, y+.02, -.252), dark) for i, y in enumerate((-.76, -.22)))]
    parts += [K.box('socket', (-.6498, -.490, .200), (-.644, -.366, .315), trim, .002, 1), K.box('rocker', (-.6438, -.475, .222), (-.641, -.440, .293), trim, .001, 1), *(K.box(f'outlet_{i}', (-.6438, -.413, z), (-.642, -.383, z+.028), trim, .001, 1) for i, z in enumerate((.222, .264)))]
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((.9, -1.5), (.45, -.55)))]
    # On the counter: colander, a steel bowl, clear boxes, lids, a small blender.
    bowl = lambda name, r, foot, z, t=.0015: K.revolve(name, [(0, 0), (foot, 0), (.80*r, .45*z), (r, z-.004), (r+.008, z-.003), (r+.008, z), (r-.002, z), (.80*r-t, .45*z+t), (foot-t, t+.001), (0, t+.001)], steel, 56)
    flat = lambda name, a, b, mat, z=.009: K.loft(name, [[(x, y, q) for x, y in K.rounded_rect((-a/2+d, -b/2+d), (a/2-d, b/2-d), .03, 5)] for q, d in ((0, .002), (.003, 0), (z-.002, 0), (z, .003))], mat)
    parts += [K.move(bowl('colander', .142, .055, .098), (-.470, -.585, .0004)), K.move(bowl('bowl', .118, .045, .085), (-.375, -.255, .046), (0, 22, 25)), K.move(_tub('box_left', .165, .225, .060, clear), (-.525, -.795+.09, .0004), (0, 0, 28)), K.move(_tub('box_right', .140, .235, .060, clear), (-.265, -.455, .0004), (0, 0, -40))]
    parts += [K.move(flat('lid_red', .135, .150, red), (-.130, -.440+.075, .0004), (0, 0, -8)), K.move(flat('lid_blue', .115, .125, blue), (-.205, -.250+.045, .0004), (0, 0, 10)), K.move(_tub('red_box', .150, .085, .045, red), (-.185, -.0815, .0004)), K.move(flat('lid_blue_2', .16, .13, blue), (-.545, -.330, .0004), (0, 0, 15)),
              K.move(flat('lid_big', .215, .260, blue, .011), (-.395, -.0220, .1250), (82, 0, 0))]
    parts += [K.move(K.revolve('blender', [(0, 0), (.046, 0), (.046, .006), (.043, .010), (.043, .105), (.046, .110), (.046, .118), (0, .118)], steel, 32), (-.560, -.105, .0004)), K.move(K.revolve('blender_cup', [(0, 0), (.040, 0), (.031, .150), (.033, .155), (0, .158)], clear, 32), (-.560, -.105, .1188))]
    return K.cut_up(parts)
