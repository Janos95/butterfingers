"""ILIAD's lab in May 2023: a bamboo table with a wooden toy tool box and a red toy screwdriver before a play kitchen (DROID ILIAD+sbd7d2c6+2023-05-07-17h-03m-57s).

Models that stand on the table have their origin on it; `bamboo_table` and `dark_lab` are in the arm's level frame, z = 0 the table's top."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models import textures as T


def _bamboo(path):
    """Pale bamboo: thin strips along x, the picture is .8 m wide."""
    n, g = 1536, np.random.default_rng(12)
    a = np.zeros((n, n, 3))
    grain, soft = T._noise(n, n, (170, 5), 13), T._noise(n, n, (60, 3), 14)
    r = 0
    while r < n:
        h, x = int(g.integers(8, 15)), -int(g.integers(0, 700))
        while x < n:
            w = int(g.integers(500, 1300))
            a[r:r+h, max(x, 0):max(x+w, 0)] = np.array([.81, .685, .455])*(1-.13*g.random())*np.array([1, 1-.03*g.random(), 1-.07*g.random()])
            x += w
        r += h
    return T._save(path, np.clip(a*(.90+.12*grain+.10*soft)[..., None], 0, 1))


def _pine(path):
    n = 1024
    g = T._noise(n, n, (70, 3), 21)
    return T._save(path, T._mix([.83, .72, .53], [.93, .85, .68], np.clip(g*1.2-.1+.15*T._noise(n, n, (260, 6), 22), 0, 1)))


def _brick(path):
    n, a, g = 512, np.full((512, 512, 3), .82), np.random.default_rng(5)
    for r in range(16):
        for c in range(-1, 6):
            x, y = int((c+.5*(r % 2))*n/5), r*n//16
            a[y+2:y+n//16-2, max(x+3, 0):max(x+n//5-3, 0)] = .50+.22*g.random()
    return T._save(path, a)


@K.model
def toy_screwdriver():
    """Red plastic toy screwdriver with a grey cross tip, upright. z = 0 is the lower face of the handle's collar, which rests on the plank; points every 4.5 mm along the grip."""
    red, grey = K.material('ts_red', (.80, .055, .035), .35), K.material('ts_grey', (.42, .45, .49), .45)
    zs = [.0275+.0045*i for i in range(12)]
    prof = [(0, -.0480), (.0012, -.0478), (.0054, -.0350), (.0055, -.0300), (.0055, -.0200), (.0055, -.0100), (.0055, 0),
            (.0098, 0), (.0108, .0012), (.0108, .0085), (.0102, .0110), (.0090, .0150), (.0092, .0185),
            (.0116, .0240)]+[(.0125, z) for z in zs]+[(.0122, .0805), (.0108, .0830), (.0070, .0842), (0, .0845)]
    ob = K.revolve('driver', prof, red, 40)
    for v in ob.data.vertices:                             # six shallow flutes
        x, y, z = v.co
        if .026 < z < .078:
            q = 1-.045*max(0, cos(6*np.arctan2(y, x)))**4
            v.co.x, v.co.y = x*q, y*q
    K.paint(ob, grey, lambda c, n: c.z < -.0001 and np.hypot(c.x, c.y) < .0056)
    return [ob]


@K.model
def toy_tool_box(holes=(-.0828, -.0425, -.0022, .0378, .0785), bore=.0066):
    """Wooden toy tool box: two blue ends, a pierced plank on top, a back, a base, an orange rod, a red trough, a bolt in the middle hole. x along the plank, the rod at -y."""
    pine, blue = K.material('truck_pine', rough=.7, image=_pine(K.TEX/'truck_pine.jpg')), K.material('truck_blue', (.035, .20, .70), .45)
    orange, red = K.material('truck_orange', (.90, .20, .035), .45), K.material('truck_red', (.72, .03, .03), .35)
    bolt, dark = K.material('truck_bolt', (.45, .47, .50), .4, .3), K.material('truck_dark', (.02, .10, .42), .6)
    base = K.box('base', (-.1215, -.074, 0), (.1215, .030, .0186), pine, .0015, 1)
    top = K.box('plank', (-.1260, -.0310, .0980), (.1260, .0310, .1077), pine, .0015, 1)
    for i, x in enumerate(holes):
        if i != 2:
            K.cut(top, K.move(K.revolve(f'bore_{i}', [(0, .09), (bore, .09), (bore, .12), (0, .12)], pine, 32), (x, -.0045, 0)))
    back = K.box('back', (-.1088, .0150, .0188), (.1088, .0240, .0978), pine)
    for p in (base, top, back):
        K.box_uv(p, .5)
    parts = [base, top, back]
    side = [(.0290, .0188), (.0290, .0978), (-.0330, .0978), (-.1015, .0785), (-.1015, .0188)]
    for i, x in enumerate((-.1215, .1090)):
        o = K.extrude(f'end_{i}', side[::-1], x, x+.0125, blue, .0012, 2, axes='xyz')
        K.move(o, (0, 0, 0), (0, 90, 90))                     # outline (y, z), thickness along x
        parts.append(o)
    parts.append(K.move(K.revolve('rod', [(0, -.1088), (.0095, -.1088), (.0095, .1088), (0, .1088)], orange, 28), (0, -.0830, .0620), (0, 90, 0)))
    trough = [(.0140*cos(q), .0140*sin(q)) for q in np.linspace(pi, 2*pi, 12)]+[(.0115*cos(q), .0115*sin(q)) for q in np.linspace(2*pi, pi, 12)]
    parts.append(K.move(K.extrude('trough', trough, -.088, .080, red, axes='xyz'), (0, -.0570, .0330), (0, 90, 90)))
    x = holes[2]
    parts += [K.move(K.revolve('bolt', [(0, 0), (.0100, 0), (.0100, .0075), (.0090, .0090), (.0045, .0090), (.0045, .0060), (0, .0060)], bolt, 6),
                     (x, -.0045, .1079)), K.move(K.revolve('bolt_end', [(0, 0), (.0055, 0), (.0055, .022), (0, .022)], bolt, 20),
                     (x, -.0045, .0756))]
    for i, (sx, y, z) in enumerate(((-.1217, -.020, .045), (-.1217, -.020, .078), (.1217, -.020, .045), (.1217, -.020, .078))):
        parts.append(K.move(K.revolve(f'dot_{i}', [(0, -.0002), (.0045, -.0002), (.0045, .0002), (0, .0002)], dark, 16),
                            (sx+(.0002 if sx > 0 else -.0002), y, z), (0, 90, 0)))
    return parts


@K.model
def bamboo_table(ground=-.72):
    """The table: rounded bamboo top on a black frame."""
    top, black = K.material('it_bamboo', rough=.42, image=_bamboo(K.TEX/'it_bamboo.jpg')), K.material('it_black', (.03, .03, .033), .5)
    t = K.extrude('top', K.rounded_rect((.290, -.580), (1.005, .640), .030, 8), -.0230, 0, top, .003, 2)
    for v in t.data.vertices:                              # the strips run along y
        pass
    uv = t.data.uv_layers.get('UVMap') or t.data.uv_layers.new(name='UVMap')
    for p in t.data.polygons:
        for i in p.loop_indices:
            c = t.data.vertices[t.data.loops[i].vertex_index].co
            uv.data[i].uv = (c.y/.8, (c.x+c.z)/.8)
    parts = [t]
    parts += [K.box(f'beam_{i}', (x, -.50, -.0632), (x+.05, .56, -.0232), black) for i, x in enumerate((.40, .85))]
    parts += [K.box(f'leg_{i}', (.605, y, ground+.0302), (.675, y+.07, -.0634), black, .004, 1) for i, y in enumerate((-.40, .39))]
    parts += [K.box(f'cross_{i}', (.4502, y, -.0600), (.8498, y+.07, -.0236), black) for i, y in enumerate((-.40, .39))]
    parts += [K.box(f'foot_{i}', (.330, y, ground+.0002), (.950, y+.07, ground+.0300), black, .005, 1) for i, y in enumerate((-.40, .39))]
    return parts


@K.model
def toy_things():
    """What stands on the bamboo table and is not touched: teal mug, blue and black cup, box of picture books, card pack, black box, camera on its tripod, power bricks, wires."""
    teal, steel = K.material('ih_teal', (.27, .62, .56), .45), K.material('ih_steel', (.55, .55, .55), .25, .9)
    black, blue = K.material('ih_black', (.03, .03, .033), .5), K.material('ih_blue', (.035, .115, .24), .45)
    red, white = K.material('ih_red', (.78, .10, .045), .6), K.material('ih_white', (.86, .87, .88), .6)
    sky, dark = K.material('ih_sky', (.28, .60, .80), .6), K.material('ih_dark', (.055, .055, .06), .6)
    yellow = K.material('ih_yellow', (.86, .66, .10), .6)
    parts = []
    # the mug, its handle to the camera side
    mug = [(0, .004), (.033, .004), (.036, 0), (.038, .001), (.0385, .010), (.0425, .060), (.0430, .096)]
    cup = K.revolve('mug', mug+[(.0430, .110), (.0415, .111), (.0400, .110), (.0395, .060), (.036, .012), (0, .010)], teal, 56)
    K.paint(cup, steel, lambda c, n: c.z > .0962 or n.x*c.x+n.y*c.y < -1e-4 or c.z > .0095 and n.z > .9)
    grip = K.sweep('mug_grip',
                   K.smooth([(.0425, 0, .092), (.060, 0, .094), (.078, 0, .088), (.080, 0, .050), (.070, 0, .026), (.0415, 0, .024)], 5),
                   K.oval(0, 0, .0085, .0045, .0045, 2.6, 16), black, (0, 1, 0))
    parts += [K.move(K.join(cup, grip), (.428, -.152, .0002), (0, 0, 35))]
    parts.append(K.move(K.revolve('blue_cup', [(0, .003), (.026, .003), (.027, 0), (.029, .001), (.0350, .060),
            (.0362, .062), (.0368, .082), (.0350, .082), (.0336, .062), (.027, .006),
            (0, .006)], blue, 48), (.563, .102, .0002)))
    parts.append(K.move(K.revolve('black_cup',
                                  [(0, .003), (.030, .003), (.031, 0), (.033, .001), (.043, .112), (.0412, .112), (.031, .006), (0, .006)],
                                  dark, 48), (.478, .500, .0002)))
    # box of books
    a = [K.box('book_box', (-.128, -.047, 0), (.128, -.0445, .100), red),
         K.box('book_box_2', (-.128, .0445, 0), (.128, .047, .100), red),
         K.box('book_box_3', (-.128, -.0443, 0), (-.1255, .0443, .100), sky),
         K.box('book_box_4', (.1255, -.0443, 0), (.128, .0443, .070), sky),
         K.box('book_floor', (-.1253, -.0443, 0), (.1253, .0443, .002), red)]
    a += [K.box(f'book_{i}', (.1240-.0165*(i+1)+.0008, -.042, .0022), (.1240-.0165*i, .042, .088+.006*(i % 3)),
                (yellow, white, sky, yellow, red, white)[i % 6], .001, 1) for i in range(7)]
    a += [K.move(K.box('leaf', (-.060, -.040, 0), (.060, .040, .0012), white), (-.045, 0, .062), (0, 28, 8))]
    a += [K.box('book_mark', (-.1284, -.020, .050), (-.1282, .020, .066), white)]
    parts += [K.move(p, (.477, -.440, .0002), (0, 0, 14)) for p in a]
    parts += [K.move(p, (.700, -.292, .0002),
                     (0, 0, 45)) for p in (K.box('cards', (-.042, -.030, 0), (.042, .030, .013), white, .001, 1),
                     K.box('cards_top', (-.0415, -.0295, .0132), (.030, .0295, .0137), sky))]
    parts += [K.move(p, (.790, -.505, .0002),
                     (0, 0, 20)) for p in (K.box('mini_pc', (-.060, -.057, .003), (.060, .057, .050), dark, .010, 3),
                     K.box('mini_pc_feet', (-.050, -.047, 0), (.050, .047, .0028), black),
                     K.box('sticker', (-.030, -.022, .0502), (.030, .022, .0508), red))]
    # camera lying on a small tripod
    parts += [K.move(p, (.915, -.330, .0002),
                     (0, 0, -30)) for p in (K.box('camera', (-.055, -.040, .030), (.055, .040, .105), black, .010, 3),
                     K.box('camera_grip', (-.030, -.030, .1052), (.040, .030, .125), dark, .006, 2),
                     K.move(K.revolve('lens', [(0, 0), (.030, 0), (.032, .050), (0, .050)], dark, 32), (-.0552, 0, .067), (0, -90, 0)))]
    parts += [K.sweep(f'tripod_{i}', [(.915, -.330, .0295), (.915+.085*cos(q), -.330+.085*sin(q), .0040)],
                      K.circle(.0036, 10), black, (0, 0, 1)) for i, q in enumerate((.4, 2.5, 4.6))]
    # bricks and wires at the far left
    parts += [K.move(K.box('brick', (-.075, -.030, 0), (.075, .030, .035), black, .006, 2), (.830, .455, .0002), (0, 0, 62)),
              K.move(K.box('brick_2', (-.080, -.034, 0), (.080, .034, .038), black, .006, 2), (.950, .270, .0002), (0, 0, 70))]
    wire = K.circle(.0032, 8)
    for i, w in enumerate(([(.800, .395), (.770, .420), (.700, .500), (.640, .590)],
                           [(.980, .185), (.960, .120), (.990, .060), (.940, .010), (.960, -.060), (.985, -.150)],
                           [(.900, .110), (.930, .060), (.890, .000), (.920, -.060), (.900, -.130), (.940, -.200)],
                           [(.870, .200), (.850, .120), (.880, .050)])):
        parts.append(K.sweep(f'wire_{i}', K.smooth([(x, y, .0036+.0068*(i % 3)) for x, y in w], 7), wire, black, (0, 0, 1)))
    return K.cut_up(parts)


@K.model
def dark_lab(ground=-.72, h=1.75):
    """The room: dark carpet, a black and white play kitchen behind the table, a whiteboard, dark shelves, windows far right, strip lights."""
    carpet, wall = K.material('ir_carpet', (.055, .056, .060), .95), K.material('ir_wall', (.60, .61, .62), .8)
    black, white = K.material('ir_black', (.035, .035, .038), .55), K.material('ir_white', (.80, .81, .82), .35)
    board, brick = K.material('ir_board', (.70, .73, .77), .25), K.material('ir_brick', rough=.7, image=_brick(K.TEX/'ir_brick.png'))
    grey, steel = K.material('ir_grey', (.40, .41, .43), .6), K.material('ir_steel', (.60, .60, .61), .35, .7)
    orange, day = K.material('ir_orange', (.75, .28, .03), .9), K.material('ir_day', (.42, .60, .50), .5, emit=1.2)
    lamp, wood = K.material('ir_lamp', (1., .98, .95), .5, emit=10.), K.material('ir_wood', (.55, .36, .18), .6)
    ceil, card, tap = K.material('ir_ceiling', (.50, .50, .51), .9), K.material('ir_card', (.45, .31, .19), .8), K.material('ir_tap', (.75, .08, .05), .4)
    X0, X1, Y0, Y1 = -2.6, 4.6, -4.2, 3.2
    parts = [K.box('floor', (X0, Y0, ground-.05), (X1, Y1, ground), carpet),
             K.box('strip', (.2, -2.6, ground+.0002), (1.1, -1.15, ground+.004), orange),
             K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.05), ceil),
             K.box('wall_far', (X1+.0002, Y0, ground), (X1+.08, Y1, h), wall),
             K.box('wall_near', (X0-.08, Y0, ground), (X0-.0002, Y1, h), wall),
             K.box('wall_left', (X0, Y1+.0002, ground), (X1, Y1+.08, h), wall),
             K.box('wall_right', (X0, Y0-.08, ground), (X1, Y0-.0002, h), wall)]
    parts += [K.box(f'window_{i}', (.4+1.05*i, Y0+.0002, -.10), (1.35+1.05*i, Y0+.02, 1.15), day) for i in range(4)]
    # play kitchen, front along -x
    x, b = 1.310, 1.720
    parts += [K.box('fridge', (x, -.075, ground+.0002), (b, .205, .52), black, .004, 1),
              K.box('fridge_door', (x-.016, -.060, -.115), (x-.0002, .190, .43), white, .004, 1),
              K.box('fridge_low', (x-.016, -.060, ground+.06), (x-.0002, .190, -.125), white, .004, 1),
              K.box('fridge_show', (x-.0190, .010, .090), (x-.0162, .135, .300), black, .002, 1),
              K.box('fridge_tap', (x-.0190, .020, -.330), (x-.0162, .100, -.190), grey, .002, 1),
              K.box('fridge_grip', (x-.040, -.045, .150), (x-.026, -.030, .330), steel, .002, 1),
              K.box('fridge_grip_a', (x-.0258, -.043, .160), (x-.0162, -.032, .172), steel),
              K.box('fridge_grip_b', (x-.0258, -.043, .308), (x-.0162, -.032, .320), steel)]
    parts += [K.box('counter', (x, -.790, -.025), (b, -.0752, .0), white, .003, 1),
              K.box('low', (x+.01, -.790, ground+.0002), (b, -.0752, -.0252), black),
              K.box('splash', (b-.02, -.790, .0002), (b, -.0752, .285), brick),
              K.box('upper', (b-.16, -.790, .2852), (b, -.0752, .52), black, .003, 1)]
    K.box_uv(parts[-2], .30)
    parts += [K.box('oven_door', (x-.006, -.780, -.40), (x+.0098, -.440, -.100), white, .003, 1),
              K.box('oven_glass', (x-.0085, -.740, -.36), (x-.0062, -.480, -.170), black),
              K.box('micro', (b-.20, -.330, .295), (b-.1602, -.100, .430), white, .004, 1),
              K.box('micro_glass', (b-.2030, -.290, .315), (b-.2002, -.160, .410), black)]
    parts += [K.move(K.revolve(f'plate_{i}', [(0, 0), (.060, 0), (.060, .004), (0, .004)], black, 36),
                     (px, py, .0002)) for i, (px, py) in enumerate(((x+.10, -.52), (x+.10, -.67), (x+.27, -.52), (x+.27, -.67)))]
    parts += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.018, 0), (.016, .016), (0, .016)], black, 20),
                     (x-.0062, -.47-.07*i, -.060), (0, -90, 0)) for i in range(5)]
    parts += [K.box('basin', (x+.05, -.340, .0002), (x+.30, -.120, .006), steel, .002, 1), K.sweep('spout',
                    K.smooth([(x+.335, -.225, .0002), (x+.335, -.225, .110), (x+.300, -.225, .150), (x+.250, -.225, .140), (x+.240, -.225, .110)], 5),
                    K.circle(.008, 12), steel, (0, 1, 0))]
    parts += [K.move(K.revolve(f'tap_{i}', [(0, 0), (.012, 0), (.014, .030), (0, .036)], tap, 16), (x+.335, y, .0002)) for i, y in enumerate((-.275, -.175))]
    parts += [K.box(f'spoon_{i}', (b-.026, y-.010, .070), (b-.0202, y+.010, .250), wood, .002, 1) for i, y in enumerate((-.47, -.56, -.63))]
    # whiteboard, shelves, cartons
    parts += [K.box('whiteboard', (.15, -1.224, -.40), (1.62, -1.200, 1.45), board, .004, 1),
              K.box('board_rim', (.12, -1.232, -.44), (1.65, -1.192, -.4002), steel),
              K.box('board_foot', (.25, -1.40, ground+.0002), (.31, -1.06, ground+.05), grey, .004, 1),
              K.box('board_foot_2', (1.45, -1.40, ground+.0002), (1.51, -1.06, ground+.05), grey, .004, 1),
              K.box('board_post', (.26, -1.222, ground+.0502), (.30, -1.202, -.4402), grey),
              K.box('board_post_2', (1.46, -1.222, ground+.0502), (1.50, -1.202, -.4402), grey)]
    ink = K.material('ir_ink', (.12, .13, .22), .6)
    parts += [K.sweep(f'ink_{i}', K.smooth([(x0+.022*k, -1.1994, z+.012*((k*7+i) % 3-1)) for k in range(n)], 3),
                      [(-.0006, -.0012), (.0006, -.0012), (.0006, .0012), (-.0006, .0012)], ink,
                      (0, 1, 0)) for i, (x0, z, n) in enumerate(((1.15, .62, 11), (1.05, .52, 8), (1.25, .44, 7), (.80, .50, 9), (.72, .20, 6)))]
    for i, (px, py) in enumerate(((3.4, -3.4), (3.3, -.6), (2.6, 1.2), (-.3, 2.5))):
        parts += [K.box(f'rack_{i}_{k}', (px, py, z), (px+.95, py+.45, z+.03),
                        black) for k, z in enumerate((ground+.15, ground+.62, ground+1.09, ground+1.56))]
        parts += [K.box(f'rack_{i}_post_{k}', (qx, qy, ground+.0002), (qx+.035, qy+.035, ground+1.75),
                        black) for k, (qx, qy) in enumerate(((px-.036, py-.036), (px+.951, py-.036), (px-.036, py+.451), (px+.951, py+.451)))]
        g = np.random.default_rng(i)
        for k in range(9):
            z, u = (ground+.18, ground+.65, ground+1.12)[k % 3]+.0002, px+.04+.31*(k//3)
            parts.append(K.box(f'crate_{i}_{k}', (u, py+.05, z), (u+.24, py+.38, z+.14+.20*g.random()),
                               (card, grey, white, card, black)[(k*2+i) % 5], .003, 1))
    parts += [K.box('carton', (.55, -1.10, ground+.0002), (1.05, -.72, ground+.42), card, .003, 1),
              K.box('cabinet', (.10, 1.10, ground+.0002), (.65, 2.0, .35), white, .006, 1),
              K.box('cabinet_door', (.0880, 1.14, ground+.10), (.0998, 1.54, .30), grey, .002, 1)]
    parts += [K.box(f'lamp_{i}{j}', (px, py, h-.03), (px+.16, py+1.1, h-.0004),
                    lamp) for i, px in enumerate((-1.4, .6, 2.8)) for j, py in enumerate((-2.9, .1))]
    return K.cut_up(parts)


# ---- May 23rd: another table of the same lab, a toy tool case on a carton (DROID ILIAD+7ae1bcff+2023-05-23-19h-11m-57s and -12m-25s) ----

TAPE = (25.5, 26.7, 29.3, 34.1, 35.3, 31.4, 28.2, 26.4, 25.6, 25.4, 26.7, 28.1, 29.3, 29.1, 28.2, 27.6, 29.3, 31.2, 32.4,
        32.4, 31.4, 30.1, 29.7, 30.3, 31.7, 32.6, 31.4, 28.7, 26.4, 25.4)


def _round_tape(more=0., n=60):
    """Outline of the toy tape measure in m, measured every 12 degrees in the picture straight from above; `more`: that much wider."""
    a = np.arange(0, 361, 12.)
    r = np.interp(np.arange(n)*360/n, a, (*TAPE, TAPE[0]))/1e3
    r = sum(np.roll(r, k)*w for k, w in ((-2, .1), (-1, .2), (0, .4), (1, .2), (2, .1)))+more
    q = np.radians(np.arange(n)*360/n)
    return [(float(x), float(y)) for x, y in zip(r*np.cos(q), r*np.sin(q))]


@K.model
def toy_tape_measure(height=.0235, less=0.):
    """Red plastic toy tape measure lying flat, blue disc on top with a red crank knob near its edge, blue end hook at the square corner. Origin: under the disc's middle."""
    red, blue = K.material('tm_red', (.80, .070, .035), .30), K.material('tm_blue', (.10, .10, .56), .30)
    ring = lambda e, z: [(x, y, z) for x, y in _round_tape(e-less)]
    body = K.loft('body', [ring(-.0040, 0), ring(-.0012, .0012), ring(0, .0045), ring(0, .0110), ring(0, height-.0060),
                           ring(-.0012, height-.0025), ring(-.0036, height-.0006), ring(-.0060, height)], red)
    disc = K.revolve('disc',
                     [(0, height-.004), (.0171, height-.004), (.0171, height+.0016), (.0162, height+.0025), (.0060, height+.0034), (0, height+.0035)],
                     blue, 56)
    knob = K.move(K.revolve('knob', [(0, height+.001), (.0043, height+.001), (.0043, .0390), (.0036, .0400), (0, .0400)], red, 28), (.0079, -.0115, 0))
    hook = K.move(K.box('hook', (.0300, -.0050, .0030), (.0410, .0030, .0120), blue, .001, 1), (0, 0, 0), (0, 0, 47))
    tab = K.box('tab', (-.0085, .0220, .0030), (.0000, .0325, .0100), blue, .001, 1)
    return [K.join(K.join(K.join(K.join(body, disc), knob), hook), tab)]


CRANK = [(-32, -28), (-5, -23), (21.9, -18), (22.2, -14.8), (21.6, -7), (20.8, 1.4), (19, 11.8), (12.6, 18.8), (7, 24),
         (0, 27), (-8, 26), (-17, 20), (-23, 9.5), (-30, 7), (-37, 4.6), (-38.4, 2), (-36.5, -13)]


@K.model
def crank_tape_measure(height=.0300):
    """Yellow plastic toy tape measure lying flat: black disc on top, on it a black crank knob near the edge, a dark hook. Origin: under the disc's middle, x along the straight base."""
    yellow, black = K.material('ct_yellow', (.90, .62, .0), .45), K.material('ct_black', (.030, .030, .033), .25)
    line = lambda e: [(x/1e3*(1-e), y/1e3*(1-e)) for x, y in CRANK]
    body = K.extrude('body', line(0), 0, height, yellow, .0022, 2)
    K.join(body, K.extrude('step',
                           [(x/1e3, y/1e3) for x, y in ((-15, 21.5), (12.6, 18.9), (10, 24.0), (2, 28.5), (-8, 28.5), (-14, 25.5))],
                           .0040, height-.0090, yellow, .0010, 1))
    disc = K.revolve('disc', [(0, height-.004), (.0147, height-.004), (.0147, height+.0010), (.0138, height+.0017), (0, height+.0017)], black, 48)
    z = height+.0010
    knob = K.move(K.revolve('knob', [(0, z), (.0044, z), (.0044, z+.0035), (.0044, z+.0070), (.0044, z+.0105), (.0038, z+.0115), (0, z+.0115)], black, 24),
                  (-.0094, -.0043, 0))
    hook = K.box('hook', (.0205, -.0120, .0030), (.0245, -.0040, .0080), black)
    return [K.join(K.join(K.join(body, disc), knob), hook)]


def _leaning(normal, yaw):
    """Matrix of a thing turned by `yaw` degrees about its own axis, that axis then leaned to `normal` (x, y, 1)."""
    n = np.array([*normal, 1.])/np.linalg.norm([*normal, 1.])
    v, c, s = np.array([-n[1], n[0], 0.]), cos(radians(yaw)), sin(radians(yaw))
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return (np.eye(3)+k+k @ k/(1+n[2])) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


# where the two tape measures lie in the tray: middle of the bottom over the table, lean, yaw
RED = dict(at=(.6095, -.1015, .1357), normal=(.154, .151), yaw=5)
YELLOW = dict(at=(.5655, -.0293, .1229), normal=(-.207, -.055), yaw=53.7)


def _staves(path):
    """Oiled butcher block, staves along y, the picture is 1 m wide."""
    n, g = 1536, np.random.default_rng(31)
    a = np.zeros((n, n, 3))
    grain, soft = T._noise(n, n, (190, 5), 32), T._noise(n, n, (50, 3), 33)
    r = 0
    while r < n:
        h, x = 58, -int(g.integers(0, 500))
        while x < n:
            w = int(g.integers(280, 800))
            a[r:r+h, max(x, 0):max(x+w, 0)] = np.array([.74, .51, .215])*(1-.26*g.random())*np.array([1, 1-.05*g.random(), 1-.13*g.random()])
            a[r:r+1, max(x, 0):max(x+w, 0)] *= .8
            x += w
        r += h
    return T._save(path, np.clip(a*(.86+.18*grain+.12*soft)[..., None], 0, 1))


def _letters(path, words, w, h, size, at, rgb=(.12, .12, .13), bold=True):
    """White carton print with a line of words."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (w, h), (236, 237, 238))
    d = ImageDraw.Draw(im)
    for s, (x, y) in zip(words, at):
        d.text((x, y), s, fill=tuple(int(255*c) for c in rgb), font=ImageFont.load_default(size))
    im.save(path)
    return path


@K.model
def butcher_table(ground=-.77):
    """The long table of oak staves on dark legs."""
    top, black = K.material('it_staves', rough=.40, image=_staves(K.TEX/'it_staves.jpg')), K.material('it_black', (.03, .03, .033), .5)
    t = K.box('top', (.222, -.565, -.040), (1.172, 1.90, 0), top, .004, 2)
    uv = t.data.uv_layers.get('UVMap') or t.data.uv_layers.new(name='UVMap')
    for p in t.data.polygons:
        for i in p.loop_indices:
            c = t.data.vertices[t.data.loops[i].vertex_index].co
            uv.data[i].uv = (c.y, c.x+c.z)
    return [t]+[K.box(f'leg_{i}', (x, y, ground+.0002), (x+.06, y+.06, -.0402), black, .004,
                      1) for i, (x, y) in enumerate(((.28, -.50), (1.05, -.50), (.28, 1.78), (1.05, 1.78)))]


@K.model
def toy_case_on_carton(floor=.1376, top=.115, case=None):
    """White carton (origin: the table under the arm's frame) with an open black tool case on it: white moulded tray, clear lid laid back, red latches; in the tray a pocket for the
    two toy tape measures (where they lie: RED, YELLOW), a yellow nut driver and a grey bolt; beside it an orange cup and a wooden strip.
    `case` = (x, y, degrees) moves the case on the carton, and the cup then stands in the tray."""
    white, black = K.material('tc_white', (.90, .905, .91), .55), K.material('tc_black', (.060, .066, .075), .42)
    red = K.material('tc_red', (.86, .10, .05), .35)
    tray, clear = K.material('tc_tray', (.86, .875, .91), .22), K.material('tc_clear', (.74, .77, .77), .15)
    yellow = K.material('tc_yellow', (.88, .60, .03), .4)
    orange, wood = K.material('tc_orange', (.98, .42, .22), .45), K.material('tc_wood', (.74, .46, .20), .6)
    grey, blue = K.material('tc_bolt', (.52, .54, .57), .4, .3), K.material('tc_blue', (.12, .43, .72), .5)
    mark = K.material('tc_mark', (.10, .10, .11), .6)
    ask = K.material('tc_ask', rough=.55, image=_letters(K.TEX/'tc_ask.png', ['Any questions?  Visit support.robotiq.com'], 1640, 450, 74, [(120, 150)]))
    lean = K.material('tc_lean', rough=.55, image=_letters(K.TEX/'tc_lean.png', ['L E A N   R O B O T I C S'], 1280, 450, 60, [(330, 230)]))
    X0, X1, Y0, Y1 = .505, .820, -.269, .144
    parts = [K.box('carton', (X0, Y0, .0003), (X1, Y1, top), white, .0015, 1)]
    parts += [K.fit_uv(K.box('ask', (X0-.0009, Y0+.004, .004), (X0-.0002, Y1-.004, top-.004), ask), (Y1-.004, .004), (Y0+.004, top-.004), (1, 2)),
              K.fit_uv(K.box('lean', (X0+.004, Y1+.0002, .004), (X1-.004, Y1+.0009, top-.004), lean), (X1-.004, .004), (X0+.004, top-.004), (0, 2)),
              K.fit_uv(K.box('lean_2', (X0+.004, Y0-.0009, .004), (X1-.004, Y0-.0002, top-.004), lean), (X0+.004, .004), (X1-.004, top-.004), (0, 2))]
    parts += [K.box(f'bar_{i}', (x, .118, top+.0002), (x+.036, .124, top+.0006), mark) for i, x in enumerate((.560, .605, .650))]
    parts += [K.box(f'arrow_{i}', (.520+.034*i, -.262+.012*j, top+.0002), (.548+.034*i, -.252+.012*j, top+.0006), blue) for i in range(3) for j in range(2)]
    # the case: a black dish, white tray in it, the carrying handle on the arm's side
    a, b, c, d, z = .505, .702, -.236, .024, top+.0004
    out = lambda e, r=.030: K.rounded_rect((a+e, c+e), (b-e, d-e), r, 8)
    rim = top+.0355
    dish = K.loft('dish', [[(x, y, h) for x, y in out(e)] for e, h in ((.012, z), (.008, z+.002), (.003, rim-.008),
            (0, rim-.0075), (0, rim), (.0035, rim), (.0040, rim-.0060), (.0110, z+.0009))], black)
    grip = K.extrude('grip', [(.507, -.158), (.507, -.048), (.482, -.052), (.474, -.064), (.474, -.142), (.482, -.154)], rim-.016, rim-.001, black, .002, 2)
    K.cut(grip, K.extrude('grip_hole', K.rounded_rect((.4825, -.140), (.4985, -.066), .007, 6), rim-.05, rim+.05, black))
    parts += [dish, K.move(grip, (-.0005, 0, 0))]
    e = .0115
    outline = [(b-e, d-e-.02), (b-e-.006, d-e-.006), (b-e-.02, d-e), (a+e+.02, d-e), (a+e+.006, d-e-.006), (a+e, d-e-.02),
               (a+e, -.046), (a+e+.006, -.054), (a+e+.012, -.064), (a+e+.012, -.142), (a+e+.006, -.152), (a+e, -.160),
               (a+e, c+e+.02), (a+e+.006, c+e+.006), (a+e+.02, c+e), (b-e-.02, c+e), (b-e-.006, c+e+.006), (b-e, c+e+.02)]
    slab = K.extrude('tray', outline, z+.0012, floor+.0085, tray, .0025, 2)
    turn = lambda pts, yaw, x, y: [(x+u*cos(radians(yaw))-v*sin(radians(yaw)), y+u*sin(radians(yaw))+v*cos(radians(yaw))) for u, v in pts]
    hole = lambda name, pts, lo: K.cut(slab, K.extrude(name, pts, lo, floor+.05, tray, .0015, 1))

    def nest(name, line, more, w):
        """A pocket whose floor leans as the thing in it does, its walls open upwards."""
        q, c = _leaning(w['normal'], w['yaw']), np.array(w['at'])
        low, high = [np.array([(x*(1+e), y*(1+e), 0) for x, y in line]) for e in more]
        K.cut(slab, K.loft(name, [(low @ q.T+c).tolist(), (high @ q.T*[1, 1, 0]+c+[0, 0, .045]).tolist()], tray))
    nest('p_red', _round_tape(), (.32, .50), RED)
    nest('p_yellow', [(x/1e3, y/1e3) for x, y in CRANK], (.15, .45), YELLOW)
    for i, (x0, y0, x1, y1, dz) in enumerate(((.530, -.215, .580, -.200, .004), (.530, -.190, .548, -.172, .006),
            (.532, -.160, .585, -.148, .005), (.600, -.200, .632, -.172, .004), (.640, -.215, .682, -.170, .006),
            (.665, -.135, .684, -.050, .007))):
        hole(f'p_{i}', K.rounded_rect((x0, y0), (x1, y1), min(x1-x0, y1-y0)*.45, 6), floor+.0085-dz)
    if case:
        K.cut(slab, K.move(K.revolve('p_cup', [(0, top+.0035), (.0240, top+.0035), (.0300, floor+.03), (0, floor+.03)], tray, 40), (.670, -.034, 0)))
    parts.append(slab)
    parts += [K.extrude(f'hill_{i}', K.rounded_rect(p, q, .010, 6), floor+.0087, floor+h, tray, .004,
                        3) for i, (p, q, h) in enumerate(() if case else (((.640, -.030), (.684, .008), .021),))]
    # latches and hinge
    for i, y in enumerate((-.183, -.026)):
        parts.append(K.box(f'latch_{i}', (a-.0125, y-.010, rim-.012), (a-.0006, y+.010, rim-.002), black, .001, 1))
        parts.append(K.box(f'latch_red_{i}', (a-.0190, y-.014, rim-.052), (a-.0130, y+.014, rim-.002), red, .002, 2))
    parts += [K.box(f'hinge_{i}', (b+.0004, y, rim-.010), (b+.010, y+.055, rim-.001), black, .002, 1) for i, y in enumerate((-.200, -.070))]
    # the clear lid, laid back behind the case, open side up
    l = lambda e, r=.030: K.rounded_rect((b+.0110+e, c+e), (b+.206-e, d-e), max(r-e*.5, .008), 8)
    parts.append(K.loft('lid', [[(x, y, h) for x, y in l(e_)] for e_, h in ((.014, top+.0006), (.008, top+.0030),
            (.003, rim-.004), (0, rim-.0035), (0, rim), (.0032, rim), (.0052, rim-.0040), (.0105, top+.0048),
            (.0160, top+.0026))], clear))
    # loose things that nobody touches
    zt = floor+.0087
    driver = [K.move(K.revolve('nut_a', [(.0055, 0), (.0100, 0), (.0100, .020), (.0062, .024), (.0062, .034), (.0055, .034)], yellow, 28), (0, 0, 0)),
              K.revolve('nut_b', [(0, .0342), (.0062, .0342), (.0064, .045), (.0105, .049), (.0105, .062), (0, .062)], yellow, 28)]
    parts += [K.move(o, (.672, -.142, zt+.0108), (-90, 0, 0)) for o in driver]
    bolt = K.revolve('bolt', [(0, 0), (.0095, 0), (.0095, .008), (.0050, .0082), (.0050, .013), (.0038, .014),
                              (.0050, .017), (.0038, .020), (.0050, .023), (.0038, .026), (.0050, .029), (.0040, .036),
                              (0, .036)], grey, 24)
    parts.append(K.move(bolt, (.632, .012, zt+.0098), (0, -86, 5)))
    cup = K.revolve('orange_cup', [(0, .0004), (.0185, .0004), (.0200, .0012), (.0262, .0520), (.0250, .0520), (.0186, .0030), (0, .0030)], orange, 44)
    parts.append(K.move(cup, (.670, -.034, top+.0037) if case else (.655, .088, top+.0002)))
    strip = K.box('strip', (-.049, -.0125, 0), (.049, .0125, .009), wood, .001, 1)
    for x in (-.030, 0, .030):
        K.cut(strip, K.move(K.revolve(f's_{x}', [(0, -.01), (.0045, -.01), (.0045, .02), (0, .02)], wood, 20), (x, 0, 0)))
    parts.append(K.move(strip, (b+.046, -.095, top+.0052), (0, 0, 78)))
    if case:
        parts = [o if o.name.split('_')[0] in ('carton', 'ask', 'lean', 'bar', 'arrow') else K.move(o, (*case[:2], 0), (0, 0, case[2])) for o in parts]
    return parts


@K.model
def butcher_things():
    """On the oak table, untouched: black lamp head, grey pot, its black lid, white mug, a roll of green tape. Origin: the table under the arm's frame."""
    black, grey = K.material('battery_black', (.035, .033, .035), .22), K.material('battery_grey', (.47, .47, .48), .4)
    inside = K.material('battery_inside', (.42, .44, .47), .35)
    white, green = K.material('battery_white', (.89, .89, .90), .3), K.material('battery_green', (.25, .60, .16), .6)
    steel, paper = K.material('battery_steel', (.72, .73, .74), .2, .8), K.material('battery_paper', (.78, .75, .68), .8)
    parts = []
    parts += [K.move(o, (.572, .262, 0),
                     (0, 0, 24)) for o in (K.box('lamp', (-.017, -.017, .0002), (.017, .017, .060), black, .003, 2),
                     K.revolve('lamp_top', [(0, .0602), (.0150, .0602), (.0150, .066), (.012, .069), (0, .069)], steel, 32))]
    pot = K.revolve('pot', [(0, .0003), (.056, .0003), (.0600, .004), (.0625, .060), (.0600, .060), (.0575, .006), (0, .0040)], grey, 64)
    K.paint(pot, inside, lambda q, n: n.x*q.x+n.y*q.y < -1e-4 or .003 < q.z < .02 and n.z > .5)
    ears = [K.box(f'ear_{i}', (.0655 if i else -.090, -.016, .046), (.090 if i else -.0655, .016, .056), black, .003, 2) for i in (0, 1)]
    ring = K.revolve('pot_ring', [(.0632, .046), (.0655, .046), (.0655, .060), (.0632, .060)], black, 64)
    parts += [K.move(o, (.805, -.372, 0), (0, 0, -52)) for o in (pot, ring, *ears)]
    parts.append(K.move(K.revolve('pot_lid', [(0, .0003), (.060, .0003), (.066, .004), (.066, .007), (.040, .015),
            (.018, .018), (.012, .019), (.011, .026), (.019, .032), (.019, .036), (0, .038)], black, 56), (.745, -.487, 0)))
    mug = K.revolve('mug', [(0, .0003), (.041, .0003), (.043, .002), (.0455, .088), (.0425, .088), (.0400, .006), (0, .005)], white, 56)
    ear = K.sweep('mug_ear',
                  K.smooth([(.0435, 0, .074), (.062, 0, .078), (.078, 0, .064), (.076, 0, .040), (.058, 0, .026), (.0425, 0, .024)], 5),
                  K.oval(0, 0, .0060, .0035, .0035, 2.6, 14), white, (0, 1, 0))
    parts.append(K.move(K.join(mug, ear), (.648, -.448, 0), (0, 0, -100)))
    parts += [K.move(o,
                     (.985, -.262, 0)) for o in (K.revolve('green_tape', [(.0395, .0003), (.052, .0003), (.052, .024), (.0395, .024)], green, 48),
                     K.revolve('green_core', [(.0370, .0003), (.0392, .0003), (.0392, .024), (.0370, .024)], paper, 48))]
    return parts


@K.model
def dark_hall(ground=-.77, h=1.95):
    """The other end of ILIAD's lab: dark carpet, desks with clutter, a white cart top leaning on its side, chairs' shapes, a white play fridge, black partitions, strip lights."""
    carpet, wall = K.material('ih2_carpet', (.045, .046, .050), .95), K.material('ih2_wall', (.42, .43, .44), .8)
    black, white = K.material('ih2_black', (.030, .030, .033), .55), K.material('ih2_white', (.82, .83, .84), .4)
    grey, wood = K.material('ih2_grey', (.38, .39, .41), .6), K.material('ih2_wood', (.62, .44, .25), .5)
    card, orange = K.material('ih2_card', (.42, .29, .18), .8), K.material('ih2_orange', (.78, .30, .02), .9)
    lamp, dark = K.material('ih2_lamp', (1., .985, .96), .5, emit=10.), K.material('ih2_dark', (.09, .09, .10), .7)
    green, purple = K.material('ih2_green', (.20, .45, .20), .6), K.material('ih2_purple', (.62, .54, .68), .9)
    glass = K.material('ih2_glass', (.30, .42, .42), .4, emit=.5)
    X0, X1, Y0, Y1 = -2.6, 5.4, -3.6, 5.0
    parts = [K.box('floor', (X0, Y0, ground-.05), (X1, Y1, ground), carpet),
             K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.05), dark),
             K.box('strip', (.1, -1.25, ground+.0002), (1.6, -.62, ground+.004), orange),
             K.box('wall_far', (X1+.0002, Y0, ground), (X1+.08, Y1, h), wall),
             K.box('wall_near', (X0-.08, Y0, ground), (X0-.0002, Y1, h), wall),
             K.box('wall_left', (X0, Y1+.0002, ground), (X1, Y1+.08, h), wall),
             K.box('wall_right', (X0, Y0-.08, ground), (X1, Y0-.0002, h), wall)]
    parts += [K.box(f'pane_{i}', (X1-.03, -2.2+1.3*i, -.2), (X1-.0004, -1.1+1.3*i, 1.6), glass) for i in range(3)]
    g = np.random.default_rng(8)
    desks = ((3.3, .3, 1.5, .75, 0), (3.2, 2.1, 1.6, .75, 0), (1.5, 3.4, 1.7, .8, 0), (-1.2, 3.3, 1.6, .8, 0),
             (3.1, -1.75, .9, .7, 1), (-2.1, .9, .7, 1.6, 0))
    for i, (x, y, w, d_, light) in enumerate(desks):
        parts.append(K.box(f'desk_{i}', (x, y, -.06), (x+w, y+d_, -.02), wood, .004, 1))
        parts += [K.box(f'desk_{i}_leg_{k}', (qx, qy, ground+.0002), (qx+.06, qy+.06, -.0602),
                        white if light else grey) for k, (qx, qy) in enumerate(((x+.05, y+.05), (x+w-.11, y+.05), (x+.05, y+d_-.11), (x+w-.11, y+d_-.11)))]
        for k in range(int(w/.26)):
            z = .08+.42*g.random()
            parts.append(K.box(f'stuff_{i}_{k}', (x+.05+.25*k, y+.10, -.0198), (x+.26+.25*k, y+.42, z),
                               (black, grey, white, card, dark, black)[int(g.integers(0, 6))], .004, 1))
            if g.random() < .8:
                parts.append(K.box(f'under_{i}_{k}', (x+.12+.23*k, y+.14, ground+.0004),
                                   (x+.33+.23*k, y+.52, ground+.18+.25*g.random()),
                                   (card, black, dark, white)[int(g.integers(0, 4))], .004, 1))
    parts += [K.box('fridge', (2.25, -1.95, ground+.0002), (2.65, -1.62, .62), white, .01, 2),
              K.box('fridge_show', (2.235, -1.88, .18), (2.2498, -1.72, .42), black, .003, 1),
              K.box('fridge_box', (2.235, -1.86, -.20), (2.2498, -1.74, -.04), grey, .003, 1),
              K.box('low_table', (1.75, -1.85, -.52), (2.15, -1.10, -.48), wood, .004, 1),
              K.box('low_table_2', (1.77, -1.83, ground+.0002), (2.13, -1.12, -.5202), card, .004, 1)]
    # the cart's white side leaning, green dots
    lean = [K.box('lean', (0, -.33, .01), (.03, .33, 1.05), white, .02, 3)]+[K.box(f'lean_dot_{i}',
                  (-.0010, y-.025, z-.025), (-.0002, y+.025, z+.025),
                  green) for i, (y, z) in enumerate(((-.25, .12), (.25, .12), (-.25, .92), (.25, .92)))]+[K.box('lean_mark',
                  (-.0010, -.05, .48), (-.0002, .05, .58), black)]
    parts += [K.move(o, (2.65, .80, ground+.012), (0, 12, 25)) for o in lean]
    parts += [K.box('coat', (2.25, 1.15, -.30), (2.62, 1.50, -.08), purple, .06, 4),
              K.box('coat_chair', (2.28, 1.18, ground+.0002), (2.60, 1.48, -.3002), black, .02, 2)]
    parts += [K.box('white_stack', (-.95, 1.75, ground+.0002), (-.25, 2.25, .04), white, .02, 2),
              K.box('white_carton', (-.90, 1.80, .0402), (-.40, 2.18, .16), white, .003, 1),
              K.box('screen', (-1.6, -.9, ground+.0002), (-1.55, .5, 1.1), black, .004, 1),
              K.box('tool_cart', (-.10, -1.55, ground+.0002), (.75, -.98, -.35), black, .01, 2)]
    parts += [K.box(f'post_{i}', (x, y, ground+.0002), (x+.05, y+.05, h-.0002), grey) for i, (x, y) in enumerate(((1.9, 2.3), (2.9, -.9), (.6, 2.6)))]
    parts += [K.box(f'lamp_{i}{j}', (px, py, h-.03), (px+.18, py+1.2, h-.0004),
                    lamp) for i, px in enumerate((-1.2, .7, 3.0)) for j, py in enumerate((-1.9, 1.1))]
    return K.cut_up(parts)
