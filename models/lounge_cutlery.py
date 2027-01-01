"""DROID's IRIS lab, a corner of a lounge with red and grey armchairs, a small white side table, and a black cutlery rack on it."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.lab_tableware import _weave


TABLE = [(.2835, -.2985), (.7105, -.3875), (.7925, .0085), (.4355, .1375)]       # the side table's corners on the arm's floor plan


@K.model
def grey_lounge(ground=-.565, top=-.126):
    """Lounge at dusk: grey carpet, a red armchair with a steel grip on its back, grey wing chairs, a white side table on one foot, more red chairs, a yellow round table and dark
    windows further off. x and y are the arm's, z = 0 the arm's base; ground: the floor; top: the side table's."""
    carpet = K.material('casserole_carpet', rough=.98, image=_weave(K.TEX/'casserole_carpet.jpg', [.100, .102, .108], [.052, .054, .060], 18))
    red, grey = K.material('casserole_red', (.72, .17, .010), .9), K.material('casserole_grey', (.30, .30, .305), .95)
    seat = K.material('casserole_seat', (.095, .097, .105), .95)
    white, steel = K.material('casserole_table', (.86, .87, .88), .35), K.material('casserole_nickel', (.62, .61, .58), .28, .85)
    black = K.material('casserole_black', (.022, .022, .024), .25)
    wall, glass = K.material('casserole_lounge_wall', (.56, .56, .55), .85), K.material('casserole_window', (.030, .045, .070), .12)
    door = K.material('casserole_door', (.50, .30, .12), .5)
    yellow, lamp = K.material('casserole_yellow', (.66, .46, .17), .4), K.material('casserole_lamp_lounge', (1., .97, .92), .5, emit=8.)
    orange = K.material('casserole_orange', (.75, .30, .02), .6)
    h, x0, x1, y0, y1 = 1.70, -3.2, 2.6, -4.2, 4.0
    g = ground+.0002
    parts = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), carpet, .8, 0),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), wall)]
    parts += [K.box('wall_x', (x1, y0-.1, g), (x1+.1, y1+.1, h-.0002), wall),
              K.box('wall_x0', (x0-.1, y0-.1, g), (x0, y1+.1, h-.0002), wall),
              K.box('wall_y', (x0+.0002, y1, g), (x1-.0002, y1+.1, h-.0002), wall),
              K.box('wall_y0', (x0+.0002, y0-.1, g), (x1-.0002, y0, h-.0002), wall)]
    parts += [K.box('window_y', (x0+.3, y1-.02, ground+.5), (.4, y1-.0002, h-.15), glass),
              K.box('window_x', (x0+.0002, .2, ground+.5), (x0+.02, y1-.3, h-.15), glass)]
    for i, x in enumerate((-.9, .75)):
        parts += [K.box(f'door_{i}', (x, y0+.0002, g), (x+.82, y0+.04, h-.25), door),
                  K.box(f'pane_{i}', (x+.14, y0+.0402, ground+.25), (x+.68, y0+.045, h-.40), glass)]
    parts += [K.box('pane_wide', (-.02, y0+.0002, ground+.1), (.70, y0+.02, h-.25), glass), K.box('pillar', (-1.25, -2.3, g), (-.95, -2.0, h-.0002), wall)]
    # The side table
    c = np.array(TABLE)
    r = .012
    ring = []
    for i in range(4):
        a, b, d = c[i-1]-c[i], c[(i+1) % 4]-c[i], c[i]
        a, b = a/np.hypot(*a), b/np.hypot(*b)
        half = np.arccos(a @ b)/2
        mid = d+(a+b)/np.hypot(*(a+b))*r/np.sin(half)
        s, e = d+a*r/np.tan(half)-mid, d+b*r/np.tan(half)-mid
        w0, w1 = np.arctan2(s[1], s[0]), np.arctan2(e[1], e[0])
        w1 = w0+(w1-w0) % (2*pi)
        ring += [tuple(mid+r*np.array([cos(w), sin(w)])) for w in np.linspace(w0, w1, 6)]
    parts.append(K.extrude('table', K.subdivide(ring, .06), top-.020, top, white, .002, 2))
    m, leg = c.mean(0), np.array([.637, -.068])
    parts += [K.box('table_plate', (m[0]-.10, m[1]-.03, top-.0262), (m[0]+.10, m[1]+.12, top-.0202), white),
              K.box('table_post', (leg[0]-.035, leg[1]-.02, ground+.0302), (leg[0]+.035, leg[1]+.02, top-.0264), white, .004, 1),
              K.move(K.box('table_foot', (-.35, -.035, 0), (.05, .035, .030), white, .004, 1), (*leg, g), (0, 0, 27)),
              K.move(K.box('table_foot_2', (-.30, -.035, 0), (-.082, .035, .030), white, .004, 1), (*leg, g), (0, 0, -58))]

    def red_chair(i, x, y, yaw, grip=False):
        out = [K.box(f'red_seat_{i}', (-.36, .16, .13), (.36, .78, .42), red, .03, 3),
               K.move(K.box(f'red_back_{i}', (-.40, 0, 0), (.40, .150, .47), red, .03, 3), (0, 0, .13), (5, 0, 0))]
        out += [K.box(f'red_arm_{i}{s}', (min(s*.362, s*.46), .16, .13), (max(s*.362, s*.46), .76, .52), red, .03, 3) for s in (1, -1)]
        out += [K.box(f'red_foot_{i}{s}{t}', (s*.33-.02, t-.02, 0), (s*.33+.02, t+.02, .1298), black) for s in (1, -1) for t in (.12, .66)]
        if grip:
            line = K.smooth([(-.16, .058, .475), (-.155, .020, .472), (0, .012, .445), (.155, .020, .472), (.16, .058, .475)], 6)
            out.append(K.move(K.sweep('red_grip', line, K.circle(.006, 10), steel, (0, 0, 1)), (0, -.066, .02), (0, 0, 0)))
        return [K.move(p, (x, y, g), (0, 0, yaw)) for p in out]

    def wing_chair(i, x, y, yaw):
        """Grey shell with a dark cushion, facing local -y."""
        out = [K.revolve(f'wing_shell_{i}', [(0, .16), (.20, .17), (.335, .26), (.375, .36), (.360, .385), (0, .386)], grey, 32),
               K.move(K.box(f'wing_cushion_{i}', (-.24, -.30, .3864), (.24, .16, .450), seat, .025, 3), (0, 0, 0))]
        rows = []
        for z, r, half in ((.392, .335, 76), (.50, .365, 72), (.62, .372, 62), (.74, .362, 52), (.80, .350, 42)):
            w = np.radians(np.linspace(90-half, 90+half, 15))
            back = .10*(z-.39)
            rows.append([(r*cos(a), r*sin(a)*.95+back, z) for a in w]+[((r-.055)*cos(a), (r-.055)*sin(a)*.95+back, z) for a in w[::-1]])
        out.append(K.loft(f'wing_back_{i}', rows, grey))
        out.append(K.move(K.box(f'wing_head_{i}', (-.25, -.05, 0), (.25, .05, .24), grey, .04, 4), (0, .340, .835), (-6, 0, 0)))
        out += [K.revolve(f'wing_post_{i}', [(0, .03), (.03, .03), (.03, .1598), (0, .1598)], steel, 20),
                K.revolve(f'wing_foot_{i}', [(0, 0), (.27, 0), (.27, .012), (.03, .0298), (0, .0298)], steel, 32)]
        return [K.move(p, (x, y, g), (0, 0, yaw)) for p in out]
    parts += red_chair(0, .775, .295, -29, True)+red_chair(1, -.10, 1.35, 40)+red_chair(2, -.65, 2.25, 40)
    parts += wing_chair(0, 1.27, -.22, 212)+wing_chair(2, -.75, -1.75, 150)
    parts += [K.move(K.revolve('ottoman', [(0, .05), (.15, .05), (.180, .16), (.190, .34), (.175, .395), (.15, .405), (0, .405)], grey, 32), (.61, -.585, g)),
              K.move(K.revolve('ottoman_foot', [(0, 0), (.15, 0), (.15, .012), (.04, .0498), (0, .0498)], black, 24), (.61, -.585, g))]
    parts += [K.move(K.revolve('round_top', [(0, 0), (.35, 0), (.355, .012), (.35, .024), (0, .024)], yellow, 48), (-1.15, 1.75, ground+.70)),
              K.move(K.revolve('round_post', [(0, .02), (.022, .02), (.022, .6998), (0, .6998)], steel, 16), (-1.15, 1.75, ground)),
              K.move(K.revolve('round_foot', [(0, 0), (.26, 0), (.26, .01), (0, .0198)], black, 24), (-1.15, 1.75, g))]
    parts += [K.box('couch', (-2.6, 1.0, g), (-1.9, 3.2, ground+.42), grey, .04, 3),
              K.box('couch_back', (-2.85, 1.0, g), (-2.602, 3.2, ground+.80), grey, .04, 3)]
    parts += [K.box('orange_tile', (.27, -1.13, g), (.76, -.70, ground+.0020), orange)]
    parts += [K.box(f'lamp_{i}', (x-.3, y-.3, h-.02), (x+.3, y+.3, h-.0002), lamp, .004,
                    1) for i, (x, y) in enumerate(((.5, -.7), (.9, 1.2), (-1.3, .4), (-1.0, 2.6), (-.4, -2.9), (1.5, -2.6)))]
    return K.cut_up(parts)


def _fork(name, mat, length=.165):
    """White plastic fork lying on z = 0, its tines to +x, the handle's end at x = 0."""
    a = length
    outline = [(0, -.0035), (.004, -.0055), (.075, -.0040), (a-.058, -.0040), (a-.048, -.0095), (a-.040, -.0118),
               (a-.0010, -.0105), (a, -.0095), (a-.0010, -.0083), (a-.030, -.0078), (a-.0310, -.0052),
               (a-.0010, -.0050), (a, -.0036), (a-.0010, -.0022), (a-.030, -.0020), (a-.030, .0020), (a-.0010, .0022),
               (a, .0036), (a-.0010, .0050), (a-.0310, .0052), (a-.030, .0078), (a-.0010, .0083), (a, .0095),
               (a-.0010, .0105), (a-.040, .0118), (a-.048, .0095), (a-.058, .0040), (.075, .0040), (.004, .0055), (0, .0035)]
    ob = K.extrude(name, outline, 0, .0022, mat)
    for v in ob.data.vertices:                           # hollow handle's and head's gentle bow
        v.co.z += .010*np.sin(np.pi*np.clip((v.co.x-.55*a)/(.45*a), 0, 1))**2
    return ob


@K.model
def white_fork():
    """White plastic fork on z = 0, along x, tines to +x; origin at its middle."""
    ob = _fork('fork', K.material('casserole_plastic_white', (.84, .84, .87), .35))
    return [K.move(ob, (-.0825, 0, 0))]
