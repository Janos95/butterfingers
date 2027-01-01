"""DROID's IRIS lab, the games room with the football table, and the arm's stand there."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.lab_tableware import lab_stand

W, FIRST, STEP, DEEP, WALL, HIGH = .747, .191, .1472, .033, .034, .286       # width along the rods, first rod from the end, from rod to rod, rods under the rim, side board, its height
LONG = 2*FIRST+7*STEP
# Rod: how far the near end stands out at rest (the handle's end, or the bare tube's), handle on the near side, players along the rod from that end, colour, turn of the players
RODS = {1: (.175, True, (.435, .630, .835), 'black', -25), 2: (.182, True, (.575, .825), 'black', 0),
        3: (.182, False, (.309, .483, .673), 'yellow', 0), 4: (.248, True, (.36, .49, .62, .75, .88), 'black', 0),
        5: (.109, False, (.19, .31, .43, .55, .67), 'yellow', 0), 6: (.183, True, (.44, .65, .85), 'black', -20),
        7: (.344, False, (.43, .67), 'yellow', 0), 8: (.177, False, (.26, .46, .67), 'yellow', 0)}


def _pine(path):
    n = 512
    long, fine = T._noise(n, n, (150, 5), 21), T._noise(n, n, (400, 9), 22)
    return T._save(path, T._mix([.62, .46, .15], [.87, .73, .34], np.clip(.35*long+.65*fine, 0, 1)))


def _planks(path):
    n = 1024
    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:n, 0:n]
    row = y*8//n
    shift = rng.integers(0, n, 8)[row]
    piece = row*7+((x+shift) % n)*3//n
    tone = rng.uniform(.70, 1.15, 80)[piece]
    rgb = T._mix([.13, .064, .020], [.26, .132, .042], T._noise(n, n, (5, 160), 23))*tone[..., None]
    return T._save(path, np.where(((y*8 % n) < 14)[..., None], np.array([.035, .025, .018]), rgb))


def _tube(name, x0, x1, r, mat, n=24):
    return K.move(K.revolve(name, [(0, 0), (r-.001, 0), (r, .001), (r, x1-x0-.001), (r-.001, x1-x0), (0, x1-x0)], mat, n), (x0, 0, 0), (0, 90, 0))


def _handle(name, flat=0.):
    """Eight-sided wooden handle, 121 mm long and 36 mm over the flats, its end at x = 0, the rod towards +x. flat: direction of one flat about x, from y to z."""
    wood, burnt = K.material('foos_pine', rough=.45, image=_pine(K.TEX/'foos_pine.jpg')), K.material('foos_burnt', (.23, .135, .065), .6)
    loops = []
    # Rings every 5 mm and points along the flats: contacts start at the corners of triangles, and between rings 30 mm apart the pads sank in 7 mm.
    X, H = zip((0, .0160), (.0020, .0180), (.030, .0180), (.055, .0178), (.072, .0160), (.088, .0137), (.098, .0143),
               (.106, .0165), (.118, .0168), (.121, .0155))
    for x in sorted({*X, *np.arange(.007, .117, .005).round(4)}):
        h, loop = float(np.interp(x, X, H)), []
        for k in range(8):
            for a in (22.5-4, 22.5+4):                   # each corner a little blunt
                b = radians(flat+45*k+a)
                loop.append((x, h/cos(radians(18.5))*cos(b), h/cos(radians(18.5))*sin(b)))
        loops.append(loop)
    ob = K.box_uv(K.loft(name, loops, wood), .25)
    K.paint(ob, burnt, lambda c, n: c.x > .1062)
    return ob


def _player(name, x, turn, colour):
    """A player pinned on the rod: his feet hang along -z at turn = 0, a positive turn lifts them towards -y ... about +x."""
    mat = K.material('foos_yellow', (.86, .66, .03), .35) if colour == 'yellow' else K.material('foos_black', (.030, .030, .032), .4)
    body = K.loft(name, [[(a*sx, b*sy+oy, z) for a, b in ((-1, -.6), (-.6, -1), (.6, -1), (1, -.6), (1, .6), (.6, 1),
                           (-.6, 1), (-1, .6))] for z, sx, sy, oy in
                         ((-.076, .0085, .0040, -.003), (-.072, .0095, .0065, -.0015), (-.056, .0095, .0065, 0),
                          (-.052, .0072, .0048, 0), (-.030, .0075, .0055, 0), (-.016, .0130, .0115, 0),
                          (.000, .0170, .0150, 0), (.014, .0170, .0140, 0), (.0200, .0080, .0080, 0))], mat)
    head = K.move(K.revolve(name+'_head', [(0, -.0158)]+[(.0158*sin(t), -.0158*cos(t)) for t in np.linspace(.35, pi-.35, 8)]+[(0, .0158)], mat, 16),
                  (0, 0, .0325))
    return K.move(K.join(body, head), (x, 0, 0), (turn, 0, 0))


def _rod(i, near, handle, players, colour, turn, flat=0., length=1.16):
    """One rod with all that sits on it; x = 0 is the outer face of the near side board, the axis is z = 0."""
    steel, grey = K.material('foos_steel', (.70, .70, .71), .16, .9), K.material('foos_bumper', (.12, .115, .11), .8)
    x0 = -near+(.105 if handle else 0)
    ob = _tube(f'rod_{i}', x0, max(W+.13, length-near) if handle else W+.02, .008, steel)
    if handle:
        ob = K.join(ob, K.move(_handle('handle', flat), (-near, 0, 0)))
    for k, s in enumerate(players):
        ob = K.join(ob, _player(f'player_{k}', s-near, turn, colour))
    ob = K.join(ob, _tube('stop_a', players[0]-near-.0175, players[0]-near-.0090, .0165, grey))
    ob = K.join(ob, _tube('stop_b', players[-1]-near+.0095, players[-1]-near+.040, .0165, grey))
    ob.name = f'rod_{i}'
    return ob


@K.model
def foosball(moves=1, joint='hinge', near=None, turn=None, flat=0., limits=(-.03, .17), turns=None, ground=-.88):
    """Football table. The corner of its rim nearest to the arm is the origin: x along the rods to the far side, the table towards -y, z = 0 the rim's top.
    moves: the rod that moves, by its joint: `hinge` turns about +x (angle 0: players hanging), `slide` comes out towards -x (0: as at the start). near: how far that rod stands out at the start;
    turn: how its players hang (slide only); turns: the turn of other rods' players; flat: where a flat of the moving handle points when its angle is 0."""
    black, tan = K.material('foos_rim', (.050, .052, .056), .55), K.material('foos_board', (.60, .44, .29), .5)
    white = K.material('foos_inside', (.76, .79, .72), .5)
    pale, green = K.material('foos_end', (.70, .64, .58), .5), K.material('foos_green', (.022, .36, .22), .4)
    line, dark = K.material('foos_line', (.86, .88, .86), .5), K.material('foos_hole', (.012, .012, .012), .8)
    cap, field, low = .111, -.125, -HIGH                  # the end wall leaves room for the feet of the outermost rod: it is turned right round in two recordings
    rods = {k: list(v) for k, v in RODS.items()}
    for k, a in (turns or {}).items():
        rods[k][4] = a
    if near is not None:
        rods[moves][0] = near
    if turn is not None:
        rods[moves][4] = turn
    parts, y = [], {i: -(FIRST+(i-1)*STEP) for i in rods}
    for side, (a, b) in dict(near=(0, WALL), far=(W-WALL, W)).items():
        t = K.box(f'side_{side}', (a, -LONG+cap, low), (b, -cap, 0), tan)
        K.paint(t, black, lambda c, n: n.z > .5)
        K.paint(t, white, lambda c, n: n.x > .5 if side == 'near' else n.x < -.5)
        for i in rods:
            K.cut(t, K.move(K.revolve('hole', [(0, -.1), (.0128, -.1), (.0128, .1), (0, .1)], dark, 24), ((a+b)/2, y[i], -DEEP), (0, 90, 0)))
        parts.append(t)
        for i in rods:
            ring = [(.0098, -.0040), (.0220, -.0040), (.0220, -.0002), (.0125, -.0002), (.0125, WALL+.0002),
                    (.0220, WALL+.0002), (.0220, WALL+.0040), (.0098, WALL+.0040)]
            parts.append(K.move(K.revolve(f'bushing_{side}_{i}', ring, black, 24), (a, y[i], -DEEP), (0, 90, 0)))
    for name, a, b in (('end_near', -cap+.0002, 0), ('end_far', -LONG, -LONG+cap-.0002)):
        t = K.box(name, (0, a, low), (W, b, 0), pale, .0015, 1)
        K.paint(t, black, lambda c, n: c.z > -.012)
        K.paint(t, tan, lambda c, n: abs(n.x) > .9 and c.z <= -.012)
        parts.append(t)
        parts.append(K.box('goal_'+name, (W/2-.10, a-.0012 if name == 'end_near' else b+.0002, field+.001),
                           (W/2+.10, a-.0002 if name == 'end_near' else b+.0012, field+.078), dark))
    parts.append(K.box('field', (WALL+.0002, -LONG+cap+.0002, field-.02), (W-WALL-.0002, -cap-.0002, field), green))
    y0, y1, z = -cap-.0004, -LONG+cap+.0004, field

    def stripe(name, a, b):
        parts.append(K.box(name, (*a, z+.0001), (*b, z+.0006), line))
    a, b = WALL+.004, W-WALL-.004
    for k, (m, s) in enumerate(((y0, -1), (y1, 1))):
        for j, (half, deep) in enumerate(((.195, .260), (.095, .152))):
            lo, hi = sorted((m+s*.002, m+s*deep))
            stripe(f'box_{k}{j}a', (W/2-half, lo), (W/2-half+.008, hi))
            stripe(f'box_{k}{j}b', (W/2+half-.008, lo), (W/2+half, hi))
            stripe(f'box_{k}{j}c', (W/2-half+.0082, *sorted((m+s*(deep-.008), m+s*deep))[:1]), (W/2+half-.0082, sorted((m+s*(deep-.008), m+s*deep))[1]))
        arc = [(W/2+.075*cos(t), m+s*(.262+.060*sin(t)), z+.0004) for t in np.linspace(.0, pi, 15)]
        parts.append(K.sweep(f'arc_{k}', arc, [(-.004, -.0003), (.004, -.0003), (.004, .0002), (-.004, .0002)], line, (0, 0, 1)))
    stripe('edge_a', (a-.003, y1), (a+.005, y0))
    stripe('edge_b', (b-.005, y1), (b+.003, y0))
    stripe('middle',
           (a+.0054, -LONG/2-.004), (b-.0054, -LONG/2+.004))
    parts.append(K.move(K.revolve('badge', [(0, 0), (.062, 0), (.062, .0004), (0, .0004)], K.material('foos_badge', (.80, .33, .20), .5), 32),
                        (W/2, -LONG/2, z+.0008)))
    # Score beads on the black ends, screws in the side.
    for k, m in enumerate((-.064, -LONG+.064)):
        parts += [K.move(K.revolve(f'post_{k}{j}', [(0, 0), (.0125, 0), (.0125, .034), (.0110, .036), (0, .036)], black, 20),
                         (x, m, .0002)) for j, x in enumerate((.27, .60))]
        parts.append(_tube(f'wire_{k}', .2828, .5872, .003, K.material('foos_steel', (.70, .70, .71), .16, .9), 12))
        K.move(parts[-1], (0, m, .024))
        for j in range(10):
            parts.append(K.move(K.revolve(f'bead_{k}{j}', [(.0034, 0), (.0135, .001), (.0135, .009), (.0034, .010)], black, 18),
                                ((.285+.0105*j) if j < 5 else (.585-.0105*(j-4)), m, .024), (0, 90, 0)))
    for j, (v, h) in enumerate(((.03, .045), (.03, .255), (.045, .20), (.10, .06), (.125, .115), (.095, .195), (.095, .225),
                                (.265, .085), (.41, .10), (.56, .10), (.70, .10))):
        parts.append(K.move(K.revolve(f'screw_{j}', [(0, 0), (.0055, 0), (.0055, .0008), (0, .0008)], dark, 12), (-.0010, -v, -h), (0, 90, 0)))
    parts += [K.box(f'leg_{i}', (x, m, ground+.0002), (x+.075, m+.075, low-.0002), black, .003,
                    1) for i, (x, m) in enumerate(((.045, -.20), (W-.12, -.20), (.045, -LONG+.125), (W-.12, -LONG+.125)))]
    parts.append(K.box('bottom', (.0002, -LONG+cap, low-.0002-.012), (W-.0002, -cap, low-.0002), dark))
    for i in rods:
        ob = _rod(i, *rods[i], flat=flat if i == moves else 0.)
        ob.data.transform(K.Matrix.Translation((0, 0, 0)))
        if i == moves:
            ob.name = 'rod'
            ob.location = (0, y[i], -DEEP)
            parts.append(ob)
        else:
            parts.append(K.move(ob, (0, y[i], -DEEP)))
    data = dict(joint='hinge', axis=[1., 0., 0.], limits=[radians(-200), radians(200)],
                q0=0.) if joint == 'hinge' else dict(joint='slide', axis=[-1., 0., 0.], limits=list(limits), q0=0.)
    return K.cut_up([p for p in parts if p.name != 'rod'])+[p for p in parts if p.name == 'rod'], dict(rod=data)


@K.model
def foosball_stand(ground=-.88):
    """lab_stand with legs down to this floor."""
    black = K.material('stand_black', (.030, .032, .036), .38)
    return lab_stand()+[K.box(f'foot_{i}', (x-.004, y-.004, ground+.0002), (x+.054, y+.054, -.8362), black, .002,
                              1) for i, (x, y) in enumerate(((-.60, -.44), (.11, -.42), (-.60, .24), (.11, .23)))]


@K.model
def games_room(ground=-.88):
    """Games room around the football table, in its axes: dark plank floor, blue window wall with a black sofa behind it, kitchen at its far end, orange stool and purple table tennis table on the near side."""
    floor = K.material('games_floor', rough=.7, image=_planks(K.TEX/'games_planks.jpg'))
    blue, white = K.material('games_blue', (.020, .115, .20), .8), K.material('games_white', (.66, .66, .62), .85)
    grey, black = K.material('games_grey', (.40, .41, .41), .85), K.material('sofa_black', (.028, .030, .035), .45)
    day, lamp = K.material('games_day', (.82, .92, 1.), .5, emit=3.), K.material('panel_light', (1., .98, .95), .5, emit=9.)
    orange = K.material('stool_orange', (.66, .31, .005), .8)
    oak, steel = K.material('games_oak', (.68, .42, .12), .5), K.material('games_steel', (.52, .53, .54), .3, .85)
    purple, dark = K.material('tennis_purple', (.16, .11, .33), .5), K.material('games_dark', (.045, .047, .05), .5)
    x0, x1, y0, y1, h = -3.6, 2.75, -5.6, 2.9, 1.75
    parts = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor, 1.2, 0),
             K.box('wall_blue', (x1, -2.8, ground), (x1+.1, y1+.1, h), blue),
             K.box('wall_step', (2.3, y0, ground), (x1+.1, -2.8002, h), white),
             K.box('wall_kitchen', (x0-.1, y0-.1, ground), (x1+.1, y0, h), white),
             K.box('wall_near', (x0-.1, y0, ground), (x0, y1+.1, h), white),
             K.box('wall_back', (x0, y1, ground), (x1, y1+.1, h), grey), K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white)]
    for i in range(3):
        parts += [K.box(f'window_{i}', (x1-.012, -1.3+1.25*i, .0), (x1-.0002, -.25+1.25*i, 1.25), day)]
    parts += [K.box('sofa_seat', (1.95, -2.7, ground+.0002), (2.60, 1.2, ground+.42), black, .03, 3),
              K.box('sofa_back', (2.46, -2.7, ground+.4204), (2.70, 1.2, ground+.86), black, .04, 3)]
    parts += [K.move(K.box(f'cushion_{i}', (-.05, -.20, -.18), (.05, .20, .18), K.material(f'cushion_{i}', rgb, .95), .03, 3),
                     (2.33, y, ground+.65),
                     (0, -14, 0)) for i, (y, rgb) in enumerate(((-1.55, (.25, .28, .32)), (-1.05, (.50, .52, .53))))]
    parts += [K.box('oak_box', (1.25, .28, ground+.0002), (1.62, .68, ground+.50), oak, .004, 1),
              K.box('low_table', (1.10, .85, ground+.62), (1.95, 2.3, ground+.655), K.material('low_white', (.80, .80, .78), .5), .004, 1)]
    parts += [K.box(f'low_leg_{i}', (x, y, ground+.0002), (x+.05, y+.05, ground+.6198),
                    oak) for i, (x, y) in enumerate(((1.12, .88), (1.88, .88), (1.12, 2.2), (1.88, 2.2)))]
    stool = [(0, 0), (.20, 0), (.24, .02), (.255, .12), (.255, .36), (.245, .42), (.20, .445), (0, .45)]
    parts.append(K.move(K.revolve('stool', K.smooth(stool, 3), orange, 40), (-1.45, -1.0, ground+.0002)))
    # Table tennis table: its corner next to the football table was measured.
    parts += [K.box('tennis_top', (-2.73, -.72, -.140), (-1.20, 2.02, -.120), purple, .002, 1),
              K.box('tennis_edge', (-2.73, -.742, -.165), (-1.20, -.7202, -.1202), K.material('tennis_white', (.72, .72, .74), .5))]
    parts += [K.box(f'tennis_leg_{i}', (x, y, ground+.0002), (x+.05, y+.05, -.1402),
                    K.material('tennis_white', (.72, .72, .74), .5)) for i, (x, y) in enumerate(((-2.6, -.40), (-1.5, -.40), (-2.6, 1.6), (-1.5, 1.6)))]
    # Air hockey table, kitchen, fridge, bins.
    parts += [K.box('hockey_box', (-.80, -3.05, -.30), (1.15, -2.10, -.0902), oak, .006, 1),
              K.box('hockey_top', (-.76, -3.01, -.0900), (1.11, -2.14, -.0850), K.material('hockey_white', (.82, .82, .84), .3))]
    parts += [K.box(f'hockey_leg_{i}', (x, y, ground+.0002), (x+.10, y+.10, -.3002),
                    dark) for i, (x, y) in enumerate(((-.7, -2.95), (.95, -2.95), (-.7, -2.3), (.95, -2.3)))]
    cream = K.material('kitchen_white', (.72, .72, .69), .5)
    parts += [K.box('counter', (-1.0, y0+.0002, ground+.0002), (1.35, y0+.60, ground+.88), cream),
              K.box('counter_top', (-1.0, y0+.0002, ground+.8802), (1.35, y0+.62, ground+.92), K.material('kitchen_top', (.60, .59, .56), .4)),
              K.box('upper_a', (.45, y0+.0002, .62), (1.35, y0+.34, 1.20), cream),
              K.box('upper_b', (-1.0, y0+.0002, .62), (-.30, y0+.34, 1.05), cream),
              K.box('oven', (.80, y0+.6002, ground+.12), (1.33, y0+.612, ground+.80), dark),
              K.box('fridge', (1.45, y0+.0002, ground+.0002), (2.20, y0+.72, ground+1.78), steel, .01, 2),
              K.box('towels', (.12, y0+.0002, .68), (.36, y0+.10, 1.0), dark, .01, 2)]
    parts += [K.box(f'seam_{i}', (x-.003, y0+.6002, ground+.1), (x+.003, y0+.602, ground+.87), dark) for i, x in enumerate((-.6, -.2, .2, .6))]
    parts += [K.box(f'bin_{i}', (x, y, ground+.0002), (x+.5, y+.5, ground+.95), dark, .03, 2) for i, (x, y) in enumerate(((-3.1, -4.6), (-2.4, -5.0)))]
    parts += [K.box('carton_oak', (-1.95, -4.0, ground+.0002), (-1.60, -3.75, ground+.60), oak, .004, 1),
              K.box('notice', (2.28, -4.1, .30), (2.2998, -3.2, 1.1), grey, .004, 1)]
    parts += [K.box(f'light_{i}', (x-.3, y-.6, h-.02), (x+.3, y+.6, h-.001), lamp, .004,
                    1) for i, (x, y) in enumerate(((.4, -.7), (-1.6, -.7), (.4, -3.4), (-1.6, -3.4), (.2, 1.5)))]
    return K.cut_up(parts)
