"""DROID's IRIS lab, a cafe corner with white round tables and orange tub chairs (March 2023), and what lies on the table beside a teal party cup."""
from math import cos, radians, sin

import numpy as np

from models import kit as K
from models.lab_tableware import _weave

TABLE = (.881, -.130, .4607)                             # the round table's middle and radius on the arm's floor plan


@K.model
def cup_cafe(ground=-.836, top=-.1445):
    """Cafe corner in the evening: grey carpet with orange tiles, a glass office front, an orange wall, white round tables on star feet, orange tub chairs on wooden legs, a navy and a
    pink couch. x and y are the arm's, z = 0 the arm's base; top: the tables'."""
    carpet = K.material('casserole_carpet', rough=.98, image=_weave(K.TEX/'casserole_carpet.jpg', [.100, .102, .108], [.052, .054, .060], 18))
    orange, shell = K.material('casserole_tub', (.86, .27, .030), .6), K.material('casserole_tub_back', (.13, .125, .12), .8)
    tile = K.material('casserole_tile', (.54, .20, .025), .97)
    white, steel = K.material('casserole_cafe_top', (.86, .87, .88), .25), K.material('casserole_nickel', (.62, .61, .58), .28, .85)
    wood = K.material('casserole_leg_wood', (.42, .16, .06), .5)
    wall, glass = K.material('casserole_cafe_wall', (.62, .60, .50), .85), K.material('casserole_office', (.17, .19, .18), .15)
    door, paint = K.material('casserole_door', (.50, .30, .12), .5), K.material('casserole_orange_wall', (.58, .21, .03), .8)
    navy, pink = K.material('casserole_navy', (.050, .060, .10), .9), K.material('casserole_couch_pink', (.50, .33, .27), .9)
    board, lamp = K.material('casserole_board', (.80, .81, .82), .25), K.material('casserole_lamp_cafe', (1., .97, .92), .5, emit=8.)
    dark, foil = K.material('casserole_ceiling', (.16, .15, .15), .9), K.material('casserole_foil', (.70, .70, .70), .3, .8)
    glow = K.material('casserole_glow', (1., .97, .85), .5, emit=1.2)
    g, h, x0, x1, y0, y1 = ground+.0002, 1.85, -2.6, 4.4, -4.4, 5.4
    parts = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), carpet, .8, 0),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), dark)]
    parts += [K.box('wall_far', (x1, y0-.1, g), (x1+.1, y1+.1, h-.0002), paint),
              K.box('wall_back', (x0-.1, y0-.1, g), (x0, y1+.1, h-.0002), wall),
              K.box('wall_office', (x0+.0002, y1, g), (x1-.0002, y1+.1, h-.0002), wall),
              K.box('wall_right', (x0+.0002, y0-.1, g), (x1-.0002, y0, h-.0002), wall)]
    for i, (a, b) in enumerate(((-2.4, -.95), (.12, 1.35), (1.52, 2.45), (3.05, 4.3))):
        parts += [K.box(f'office_{i}', (a, y1-.02, g+.05), (b, y1-.0002, 1.15), glass),
                  K.box(f'desk_{i}', (a+.2, y1-.30, g), (a+.75, y1-.05, ground+.62), white),
                  K.box(f'easel_{i}', (a+.35, y1-.36, ground+.70), (a+.85, y1-.33, ground+1.15), board, .003, 1)]
    parts += [K.box('transom', (x0+.1, y1-.03, 1.22), (x1-.1, y1-.0002, 1.50), glow)]
    for i, a in enumerate((-.85, 2.5)):
        parts += [K.box(f'door_{i}', (a, y1-.05, g), (a+.86, y1-.0002, 1.15), door),
                  K.box(f'pane_{i}', (a+.14, y1-.055, ground+.25), (a+.72, y1-.0502, 1.02), glass)]
    parts += [K.box('board', (x1-.03, .9, .05), (x1-.0002, 2.6, 1.05), board, .003, 1), K.box('notice', (x1-.02, 2.85, .2), (x1-.0002, 3.1, .5), board)]
    parts += [K.box(f'tile_{i}', (a, b, g), (c, d,
                                  ground+.0015), tile) for i, (a, b, c, d) in enumerate(((-.70, 1.86, .02, 2.10),
                                  (-.12, 2.32, .50, 2.80), (2.3, -2.6, 2.85, -2.1), (1.5, 2.9, 2.1, 3.4),
                                  (.25, -1.0, .85, -.45), (-1.6, .6, -1., 1.1), (.4, 3.7, 1., 4.2)))]

    def table(i, x, y, r):
        out = [K.revolve(f'top_{i}',
                         [(0, top-.022), (r-.004, top-.022), (r-.0005, top-.018), (r, top-.012), (r, top-.0015), (r-.0015, top), (0, top)],
                         white, 96), K.revolve(f'post_{i}',
                         [(0, g+.075), (.028, g+.075), (.028, top-.0222), (0, top-.0222)], steel, 20)]
        for k in range(4):
            a = radians(45+90*k+12*i)
            out.append(K.move(K.extrude(f'star_{i}{k}', [(.0, .035), (.06, .010), (.30, .012), (.30, .030), (.06, .070), (.0, .0748)], -.015, .015, steel),
                              (0, 0, 0), (90, 0, 0)))
            K.move(out[-1], (.0295*cos(a), .0295*sin(a), g), (0, 0, np.degrees(a)))
        return [K.move(p, (x, y, 0)) for p in out]
    parts += table(0, *TABLE)+table(1, 1.78, 1.32, .40)+table(2, .50, -1.90, .42)

    def chair(i, x, y, yaw):
        """Tub chair facing local -y: a round seat in a shell whose sides fold forward."""
        out = [K.extrude(f'seat_{i}', K.subdivide(K.rounded_rect((-.27, -.27), (.27, .22), .10, 5), .1), .36, .45, orange, .02, 3)]
        line = [(-.33, -.20, .20), (-.345, .02, .28), (-.21, .235, .40), (.21, .235, .40), (.345, .02, .28), (.33, -.20, .20)]
        rows_in, rows_out = [], []
        for x_, y_, up in line:
            d = np.array([x_, y_+.05])/np.hypot(x_, y_+.05)
            rows_in.append((x_, y_, d, up))
        loops = []
        for x_, y_, d, up in rows_in:
            lean = .10*up/.40
            a, b = np.array([x_, y_]), np.array([x_, y_])+d*lean
            loops.append([(*(a+d*.045), .34), (*(b+d*.045), .45+up-.02), (*(b+d*.028), .45+up), (*(b+d*.012), .45+up-.006), (*b, .45+up-.03), (*a, .34)])
        back = K.loft(f'back_{i}', loops, orange)
        K.paint(back, shell, lambda c, n: n.x*c.x+n.y*(c.y+.05) > .3*np.hypot(c.x, c.y+.05))
        out.append(back)
        for s in (1, -1):
            for t in (1, -1):
                out.append(K.sweep(f'leg_{i}{s}{t}', [(s*.27, t*.24-.02, 0), (s*.20, t*.17-.02, .3598)],
                                   K.rounded_rect((-.016, -.011), (.016, .011), .005, 2), wood, (0, 1, 0)))
        return [K.move(p, (x, y, g), (0, 0, yaw)) for p in out]
    for i, (x, y, yaw) in enumerate(((.93, .74, 5), (.98, -1.17, 176), (1.98, .02, -85), (-.10, -1.42, 215),
            (2.35, 1.85, -40), (1.30, -2.45, -35), (2.55, .95, -75))):
        parts += chair(i, x, y, yaw)
    for i, (x, y, yaw, w, mat) in enumerate(((3.45, .10, -95, 1.5, navy), (3.10, -1.75, -120, 1.7, pink))):
        out = [K.box(f'couch_{i}', (-w/2, -.35, .16), (w/2, .28, .44), mat, .03, 3),
               K.move(K.box(f'couch_back_{i}', (-w/2-.05, 0, .16), (w/2+.05, .10, .95), mat, .03, 3), (0, .285, 0))]
        out += [K.box(f'couch_leg_{i}{s}{t}', (s*(w/2-.12)-.02, t-.02, 0), (s*(w/2-.12)+.02, t+.02, .1598), wood) for s in (1, -1) for t in (-.25, .20)]
        parts += [K.move(p, (x, y, g), (0, 0, yaw)) for p in out]
    # On the table behind: a foil tray and two bottles
    parts += [K.box('tray', (.44, -1.98, top+.0002), (.60, -1.86, top+.045), foil, .012, 2),
              K.move(K.revolve('jar', [(0, 0), (.030, 0), (.030, .10), (.024, .115), (0, .115)], door, 24), (.36, -1.90, top+.0002)),
              K.move(K.revolve('sauce', [(0, 0), (.024, 0), (.024, .11), (.012, .15), (0, .15)], orange, 24), (.30, -1.98, top+.0002))]
    parts += [K.box(f'lamp_{i}', (x-.3, y-.3, h-.02), (x+.3, y+.3, h-.0002), lamp, .004,
                    1) for i, (x, y) in enumerate(((.7, .1), (2.4, .4), (.2, 2.2), (2.2, 3.4), (.6, -2.2), (2.8, -2.4), (-1.4, .2)))]
    return K.cut_up(parts)


@K.model
def teal_party_cup(r=.0465, foot=.0315, height=.1190, wall=.0016):
    """Teal party cup, pale inside, with a rolled white lip and three steps below it, on z = 0."""
    teal, pale = K.material('casserole_teal', (.010, .44, .50), .35), K.material('casserole_teal_inside', (.42, .66, .74), .35)
    white = K.material('casserole_teal_lip', (.80, .86, .88), .35)
    a = r-.0021
    side = lambda z: foot+.0008+(a-foot-.0008)*(z/height)
    zs = [.0030, .012, .021, .030]+list(np.arange(.036, height-.004, .0045))
    line = [(side(z), z) for z in zs]+[(a, height-.0040)]
    inn = [(q-wall, z) for q, z in line[::-1] if z > .008]
    lip = [(r-.0003, height-.0036), (r, height-.0020), (r-.0008, height-.0004), (r-.0022, height), (a-wall+.0004, height-.0008)]
    cup = K.revolve('cup',
                    [(0, .0010), (foot-.006, .0010), (foot-.0045, 0), (foot-.0012, 0)]+line+lip+inn+[(foot-.0014, .0050), (foot-.005, .0032), (0, .0030)],
                    teal, 72)
    K.paint(cup, white, lambda c, n: c.z > height-.0040)
    K.paint(cup, pale, lambda c, n: height-.0040 > c.z > .0025 and (n.x*c.x+n.y*c.y < 0 or (n.z > .5 and c.z < .010)))
    return [cup]


@K.model
def dark_pen(length=.128, r=.0052):
    """Dark blue pen with a clip along x, origin at its middle."""
    blue = K.material('casserole_pen_blue', (.012, .045, .13), .3)
    body = K.move(K.revolve('pen', [(0, 0), (.0012, 0), (.0040, .013), (r, .016), (r, length*.62), (r+.0006, length*.622),
                                    (r+.0006, length-.004), (.0035, length),
                                    (0, length)], blue, 20), (-length/2, 0, 0), (0, 90, 0))
    return [body]


@K.model
def laptop_bag(high=.052):
    """Black laptop bag lying on z = 0, its handle on the -y side; origin: middle of its lower side."""
    black, trim = K.material('casserole_bag', (.012, .012, .013), .85), K.material('casserole_bag_trim', (.03, .03, .032), .6)
    w, d = .355, .255
    ring, rows = K.subdivide(K.rounded_rect((-w/2, -d/2), (w/2, d/2), .035, 6), .04), []
    for z, e in ((0, .016), (.006, .006), (.016, .0), (high-.018, .0), (high-.006, .010), (high, .030)):
        rows.append([(x*(1-2*e/w), y*(1-2*e/d), z) for x, y in ring])
    parts = [K.loft('bag', rows, black), K.box('zip', (-.140, -.052, high+.0002), (.140, -.048, high+.0022), trim)]
    line = K.smooth([(-.062, -d/2-.0005, .022), (-.066, -d/2-.030, .020), (-.045, -d/2-.056, .018), (.045, -d/2-.056, .018),
                     (.066, -d/2-.030, .020), (.062, -d/2-.0005, .022)], 6)
    return parts+[K.sweep('bag_handle', line, K.rounded_rect((-.012, -.004), (.012, .004), .003, 2), black, (0, 0, 1))]


@K.model
def packet():
    """Open paper packet of wooden stirrers on z = 0 along x; stirrers fan out at its -x end."""
    paper, dark = K.material('casserole_paper', (.76, .77, .82), .5), K.material('casserole_print', (.05, .05, .05), .6)
    wood = K.material('casserole_stick', (.62, .45, .25), .7)
    rng = np.random.default_rng(3)
    parts = [K.box('packet', (-.085, -.062, .0002), (.110, .062, .046), paper, .006, 2), K.box('mouth', (-.0862, -.050, .006), (-.0852, .050, .038), dark)]
    parts += [K.move(K.box(f'mark_{i}', (-.005, -.005, 0), (.005, .005, .0002), K.material('casserole_mark', (.45, .46, .55), .5)),
                     (x, y, .0462),
                     (0, 0, 45)) for i, (x, y) in enumerate([(a, b) for a in np.arange(-.065, .1, .032) for b in (-.04, -.013, .013, .04)])]
    for i in range(22):
        z = .0002+.0022*(i//6)
        y = -.055+.020*(i % 6)+rng.uniform(-.002, .002)
        parts.append(K.move(K.box(f'stick_{i}', (-.150, -.0030, 0), (0, .0030, .0018), wood), (-.0875-.0035*(i % 3), y*.75, z)))
    parts += [K.move(K.box(f'loose_{i}', (-.075, -.0030, 0), (.075, .0030, .0018), wood),
                     (-.165, -.005+.018*i, .0092+.0022*i), (0, 0, 62-9*i)) for i in range(4)]
    return parts


@K.model
def dark_tea_box():
    """Dark grey carton with pale green labels, on z = 0."""
    dark, green = K.material('casserole_carton', (.050, .052, .055), .5), K.material('casserole_label', (.36, .52, .42), .5)
    print_ = K.material('casserole_carton_print', (.34, .34, .33), .6)
    x, y, z = .057, .034, .117
    parts = [K.box('carton', (-x, -y, 0), (x, y, z), dark, .001, 1),
             K.box('label', (-.018, y+.0001, .030), (.018, y+.0004, z-.012), green),
             K.box('label_top', (-.018, .012, z+.0001), (.018, y, z+.0004), green)]
    return parts+[K.box(f'print_{i}', (-.040, y+.0001, .012+.005*i), (-.024+.003*(i % 3), y+.0004, .0142+.005*i),
                        print_) for i in range(4)]+[K.box(f'print_top_{i}', (-.036, -.026+.006*i, z+.0001),
                        (.010+.008*(i % 3), -.0236+.006*i, z+.0004), print_) for i in range(6)]
