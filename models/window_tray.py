"""Things of (far starts: blocks, pans, lids). Names start with window_tray_."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T


@K.model
def red_tomato(d=.0414, h=.0385, flat=.0110):
    """Red hard plastic toy tomato, a ball with steep sides on a small flat spot (`flat`: its radius), a shallow dimple with a small green star on top. Rings every 4 mm for the jaws."""
    red, green = K.material('red_tomato', (.78, .035, .020), .32), K.material('window_tray_tomato_star', (.05, .27, .07), .5)
    r, p = d/2, 2.6
    k = lambda x: (1-min(abs(2*x/h-1), 1)**p)**(1/p)                               # the wrist picture shows it like a barrel: its sides are steeper than a ball's
    z = np.r_[np.linspace(.0008, .0060, 5), np.linspace(.0095, h-.0095, 6), np.linspace(h-.0060, h-.0010, 5)]
    prof = [(0, .0002), (flat-.001, .0002), (flat, 0)]+[(max(r*k(q), flat+.0004), float(q)) for q in z if r*k(q) > flat]+[(r*.30, h-.0004), (0, h-.0020)]
    ob = K.revolve('tomato', prof, red, 40)
    star = K.extrude('star',
                     [((.0062 if k % 2 == 0 else .0024)*cos(pi*k/5), (.0062 if k % 2 == 0 else .0024)*sin(pi*k/5)) for k in range(10)],
                     h-.0030, h-.0001, green)
    return [ob, star]


@K.model
def small_steel_pan(r=.0678, h=.0275, foot=.0460, wall=.0012, reach=.1400):
    """Small shiny steel toy frying pan with a flat floor and straight sloping sides; a handle of bent wire along +x ends `reach` from the middle. z = 0 is what it stands on."""
    steel = K.material('window_tray_pan_steel', (.62, .61, .60), .22, .9)
    out = [(foot+(r-foot)*q, h*q) for q in (0, .06, .25, .45, .65, .85, .97)]
    n = np.array([h, -(r-foot)])/np.hypot(h, r-foot)*wall                           # outwards and down
    prof = [(0, 0), (foot-.0010, 0)]+[(x, z) for x, z in out[1:]]+[(r, h-.0008), (r+.0004, h), (r-.0012, h+.0002)]
    prof += [(x-n[0], z-n[1]) for x, z in out[:0:-1]]+[(foot-.0014, wall), (0, wall)]
    pan = K.revolve('pan', prof, steel, 56)
    e, w = reach-.0085, .0085
    line = [(r+.0010, -w, h-.0050), (r+.006, -w, h-.0035), (r+.020, -w, h-.0010),
            (e, -w, h)]+[(e+w*sin(q), -w*cos(q), h) for q in np.linspace(.4, pi-.4, 6)]+[(e, w, h), (r+.020, w, h-.0010),
            (r+.006, w, h-.0035), (r+.0010, w, h-.0050)]
    return [pan, K.sweep('wire', line, K.circle(.0015, 8), steel, (0, 0, 1))]


@K.model
def window_orange_cloth(outline=((0, 0), (.11, -.06), (.146, .015), (.084, .105), (.012, .107)), thick=.0230, layers=3):
    """Thick orange microfibre cloth, folded into a flat pack with `outline` seen from above, the fold's edges held by a black binder clip on its side 3 to 4. Lies on z = 0."""
    orange, dark = K.material('window_tray_cloth', (.86, .24, .005), .95), K.material('window_tray_cloth_low', (.72, .18, .005), .95)
    black = K.material('window_tray_clip', (.02, .02, .022), .35)
    o = np.asarray(outline, float)
    c = o.mean(0)
    t, out = thick/layers, []
    for i in range(layers):
        q = c+(o-c)*(1-.018*i)
        out.append(K.extrude(f'layer_{i}', [tuple(p) for p in K_round(q, .010)], i*t+(.0001 if i else 0), (i+1)*t, orange if i != 1 else dark, .0028, 2))
    a, b = o[2], o[3]
    m, u = (a+b)/2, (b-a)/np.linalg.norm(b-a)
    v = np.array([-u[1], u[0]])
    v = v if v @ (c-m) > 0 else -v
    yaw = np.degrees(np.arctan2(u[1], u[0]))
    out.append(K.move(K.box('clip', (-.021, -.009, 0), (.021, .009, .007), black, .002, 2), (*(m+.008*v), thick+.0002), (0, 0, yaw)))
    return out


def K_round(q, r, n=5):
    """A convex outline with rounded corners."""
    out = []
    for i in range(len(q)):
        p, a, b = q[i], q[i-1], q[(i+1) % len(q)]
        u, v = (a-p)/np.linalg.norm(a-p), (b-p)/np.linalg.norm(b-p)
        s, e = p+r*u, p+r*v
        out += [(1-t)**2*s+2*t*(1-t)*p+t**2*e for t in np.linspace(0, 1, n)]
    return out


@K.model
def toy_donut(r=.0310, h=.0260):
    """Brown plastic toy doughnut with wavy black icing and a brown middle, lying."""
    brown, black = K.material('window_tray_dough', (.42, .13, .03), .4), K.material('window_tray_icing', (.03, .025, .025), .3)
    prof = [(0, .0002), (r*.70, .0002), (r*.76, 0), (r*.90, .0025), (r*.98, .0070), (r, h*.48), (r*.96, h*.68),
            (r*.86, h*.84), (r*.72, h*.95), (r*.58, h*.98), (r*.42, h*.90), (r*.26, h*.84), (0, h*.86)]
    ob = K.revolve('donut', prof, brown, 48)
    K.paint(ob, black, lambda c, nn: c.z > h*.62 and r*.40 < np.hypot(c.x, c.y) < r*(.84+.07*sin(6*np.arctan2(c.y, c.x))))
    return [ob]


WINDOWS = .0500                                                                  # from window to window of the tray


@K.model
def window_tray(size=(.2090, .0510, .0165), window=(.0385, .0370), floor=.0040, soft=.0008):
    """Pale wooden tray with a row of four square windows along x, their edges a little rounded; z = 0 is what it lies on. Rows of points in the windows' walls."""
    pale = K.material('window_tray_tray', (.80, .66, .45), .6)
    a, b, h = size
    tray = K.box('tray', (-a/2, -b/2, 0), (a/2, b/2, h), pale, .0012, 2)
    p, q = window
    for i in range(4):
        x = (i-1.5)*WINDOWS
        o = lambda e: [(x+u, v) for u, v in K.rounded_rect((-p/2-e, -q/2-e), (p/2+e, q/2+e), .003+e, 3)]
        K.cut(tray, K.loft(f'window_{i}',
                           [[(u, v, z) for u, v in o(e)] for z, e in ((floor, 0), (h-.0040, 0), (h-soft, 0), (h, soft), (h+.004, soft+.004))],
                           pale))
    return [tray]


@K.model
def number_table_toys():
    """What lies on the number board's table and is not touched: seven discs, a small yellow block, the blue carton of a small computer. x, y of the arm's base, z = 0 the table."""
    from models.seasonings import ORANGE, RED, _ring
    e, yellow = .0003, (.86, .78, .03)
    out = [K.move(_ring(f'{n}_{i}', c, .0200, .0045, .0097), (x, y, e)) for i, (n, c, x, y) in enumerate((
        ('red', RED, .5162, .0536), ('red', RED, .5486, .0738), ('orange', ORANGE, .5790, .1010), ('orange', ORANGE, .5547, .0102), ('yellow', yellow, .6010, .0120),
        ('orange', ORANGE, .6590, .1240), ('red', RED, .4893, -.0038), ('red', RED, .4240, .0610), ('orange', ORANGE, .7480, .0140), ('red', RED, .4726, -.1700)))]
    out.append(K.move(K.box('yellow_block', (-.0140, -.0125, 0), (.0140, .0125, .0160), K.material('window_tray_yellow', (.86, .76, .03), .5), .001, 1), (.5942, .2245, e), (0, 0, 153.)))
    blue, dark, white = K.material('window_tray_carton', (.05, .06, .40), .45), K.material('window_tray_carton_side', (.035, .035, .10), .4), K.material('window_tray_carton_print', (.35, .60, .85), .5)
    g = lambda ob: K.move(ob, (.7980, -.1050, e), (0, 0, 5.))
    out += [g(K.box('carton', (-.087, -.078, 0), (.087, .078, .133), blue, .001, 1)), g(K.box('window', (-.0875, -.050, .030), (-.0871, .045, .105), dark)), g(K.box('window_2', (-.055, .0781, .030), (.055, .0785, .105), dark))]
    for i, (x, w) in enumerate(((-.030, .030), (.002, .022), (.026, .022))):                     # the letters on its top, only hinted at
        out.append(g(K.box(f'letter_{i}', (-.010, x, .1331), (.012, x+w, .1335), white)))
    return out


@K.model
def window_block(size=(.0275, .0335, .0400), rgb=(.03, .30, .20), worn=(.13, .17, .10)):
    """Painted wooden block with soft edges on z = 0; its four sides worn to a dark wood colour except for a rim. Points every 5 mm on the sides for the jaws."""
    paint = K.material('window_tray_block_'+''.join(f'{int(100*c):02d}' for c in rgb), rgb, .5)
    a, b, c = size
    ob = K.loft('block', [[(u, v, z) for u, v in K.rounded_rect((-a/2+e, -b/2+e), (a/2-e, b/2-e), .0016, 2)] for z, e in ((0, .0014),
            (.0004, .0005), (.0014, 0), *((q, 0) for q in np.arange(.005, c-.004, .005)), (c-.0014, 0), (c-.0004, .0005),
            (c, .0014))], paint)
    K.paint(ob, K.material('window_tray_worn', worn, .7), lambda p, n: abs(n.z) < .3 and abs(n.y) > .9)
    return [ob]


@K.model
def white_saucepan(r=.1027, height=.109, tip=.286, turn=60.):
    """White saucepan on z = 0, closed by its white lid with an arched steel strap (turn: its direction), and a steel handle towards +x: it forks into two feet on the pan's wall, 108 mm apart. Points every 5 mm where jaws take the handle, 115 to 145 mm from the pan's middle."""
    from models.casserole_kitchen import _lid
    white, grey, steel = K.material('casserole_pan_white', (.80, .78, .70), .22), K.material('casserole_pan_inside', (.16, .16, .165), .3), K.material('casserole_pan_steel', (.60, .60, .59), .25, .9)
    w, h = .0035, height
    out = [(0, 0), (r-.018, 0), (r-.007, .003), (r-.0015, .012), (r, .024), (r, h*.6), (r, h-.002), (r-.001, h)]
    inn = [(r-w, h-.001), (r-w, h*.6), (r-w, .026), (r-w-.004, .010), (r-.022, .0052), (0, .0052)]
    pan = K.revolve('pan', out+inn, white, 72)
    K.paint(pan, grey, lambda c, n: n.x*c.x+n.y*c.y < -.2*c.xy.length or (n.z > .5 and c.z < .02))
    z = lambda x: float(np.interp(x, (.086, .100, .112, .124, .145, .168, .215, tip), (h-.036, h-.034, h-.031, h-.026, h-.016, h-.007, h+.002, h+.007)))
    xs = [.1105, .115, .120, .125, .130, .135, .140, .145, .155, .168, .185, .215, .250, tip]
    grip = K.sweep('grip', [(x, 0, z(x)) for x in xs], K.rounded_rect((-.0122, -.0040), (.0122, .0040), .0022, 2), steel, (0, 1, 0))
    parts = [pan, grip]
    for i, s in enumerate((1, -1)):
        line = K.smooth([(.0895, .0540*s, z(.086)), (.0980, .0440*s, z(.098)), (.1080, .0270*s, z(.108)), (.1180, .0130*s, z(.118)), (.1300, .0072*s, z(.130)), (.1400, .0068*s, z(.140))], 4)
        parts += [K.sweep(f'fork_{i}', line, K.rounded_rect((-.0052, -.0038), (.0052, .0038), .0020, 2), steel, (0, 1, 0))]
    return parts+[K.move(p, (0, 0, h+.0004), (0, 0, turn)) for p in _lid(r+.001, white, steel)]


# ---- the living room of N260 (ILIAD, 20 August 2023): a small white table on a carton between two armchairs
JAR, RIM = .1685, .0010                                                          # height of the jar's mouth over the table; the lid's plate under its top


@K.model
def clear_glass_jar(height=JAR, r=.0420, neck=.0302, wall=.0024):
    """Open preserving jar of clear glass, drawn pale and solid: straight sides between two soft bulges, round shoulders, a threaded neck. Stands on z = 0."""
    glass = K.material('window_tray_jar_glass', (.56, .60, .58), .08)
    h = height
    out = [(0, .0030), (r*.70, .0030), (r*.78, .0002), (r*.90, .0010), (r*.985, .0080), (r*.99, .0190), (r*.955, .0270),
           (r*.95, h-.058), (r*.99, h-.050), (r, h-.040), (r*.96, h-.030), (r*.86, h-.0205), (neck+.0004, h-.0165),
           (neck-.0010, h-.0140), (neck, h-.0115), (neck, h-.0100), (neck-.0010, h-.0080), (neck-.0010, h-.0008),
           (neck-.0018, h)]
    inn = [(neck-wall, h-.0006), (neck-wall, h-.0150), (r*.86-wall, h-.0225), (r*.95-wall, h-.032), (r-.0006-wall, h-.041),
           (r*.95-wall, h-.060), (r*.95-wall, .028), (r*.95-wall-.003, .0095), (r*.70, .0065), (0, .0065)]
    return [K.revolve('jar', out+inn, glass, 64)]


@K.model
def gold_jar_lid(r=.0331, h=.0100, inner=.0317, plate=RIM):
    """Gold-coloured twist-off lid of thin sheet, open below, z = 0 its lower rim; a low ring and dark print on top. Points every 3 mm up the rim for the jaws."""
    gold, ink = K.material('window_tray_gold_2', (.64, .60, .27), .34, .25), K.material('window_tray_ink', (.10, .08, .04), .5)
    prof = [(inner, .0004), (inner+.0004, 0), (r-.0004, 0), (r, .0005), (r, .0033), (r, .0066), (r-.0004, h-.0008),
            (r-.0014, h), (r-.0050, h), (r-.0062, h-.0006), (.0150, h-.0006), (.0142, h-.0003), (.0128, h-.0003),
            (.0120, h-.0006), (0, h-.0006),
            (0, h-.0006-plate), (inner-.0010, h-.0006-plate), (inner, h-.0016-plate)]
    lid = K.revolve('lid', prof, gold, 72)
    K.paint(lid, ink, lambda c, n: n.z > .9 and ((.0170 < np.hypot(c.x, c.y) < .0235 and abs(c.x) < .0060) or np.hypot(c.x, c.y) < .0040))
    return [lid]


@K.model
def whisk(handle=.123, length=.262, r=.0118, head=.0290):
    """Whisk with a black handle and black wires, lying along x: handle from x = 0, z = 0 the table."""
    black, wire = K.material('window_tray_whisk_black', (.022, .022, .024), .35), K.material('window_tray_whisk_wire', (.05, .05, .055), .35, .4)
    parts = [K.move(K.revolve('grip',
                              [(0, 0), (r*.7, .0005), (r, .006), (r*.92, .05), (r*.80, .10), (r*.62, handle-.004), (r*.5, handle), (0, handle)],
                              black, 24), (0, 0, r), (0, 90-6.5, 0))]
    a = np.radians(6.5)
    for i in range(5):
        t = pi*i/5+.1
        line = []
        for q in np.linspace(0, 1, 25):
            s = handle-.006+(length-handle+.006)*sin(pi*q)**.75
            w = head*np.sign(.5-q)*sin(pi*min(max((s-handle+.006)/(length-handle+.006), 0), 1)**1.25)**.9 if 0 < q < 1 else (.0035 if q < .5 else -.0035)
            line.append((s*cos(a)-w*sin(t)*sin(a), w*cos(t), max(r+s*sin(a)+w*sin(t)*cos(a), .0012)))
        parts.append(K.sweep(f'wire_{i}', line, K.circle(.0010, 6), wire, (0, cos(t+pi/2), sin(t+pi/2))))
    return parts


def _stripes(path, n=768):
    rng, im, y = np.random.default_rng(6), np.zeros((n, n, 3)), 0
    tones = .8*np.array([(.20, .15, .10), (.30, .33, .33), (.45, .38, .26), (.17, .20, .22), (.31, .20, .12), (.26, .24, .19)])
    k = 0
    while y < n:
        w = int(rng.integers(18, 62))
        im[y:y+w] = tones[k % len(tones)]
        y, k = y+w, k+int(rng.integers(1, 4))
    weave = 1+.16*(T._noise(n, n, (190, 190), 3)-.5)+.06*(np.arange(n) % 4 < 2)[:, None]
    return T._save(path, np.clip(im*weave[..., None], 0, 1).transpose(1, 0, 2))


@K.model
def small_den(ground=-.72, day=2.2):
    """Corner of a small living room round the table: origin under the middle of its top, z = 0 its upper side, x to the light wall, -y to the wall with the window. A white plastic table top with round corners on a brown carton, a striped armchair on
    the window side of its -x edge, a grey-green one with a yellow pillow at its +y edge, white walls, a big window behind a blind. What lies behind the arm is a guess: plain walls."""
    white, wall = K.material('window_tray_table', (.80, .81, .83), .45), K.material('window_tray_wall', (.56, .57, .54), .85)
    carton = K.material('window_tray_brown', (.30, .18, .09), .7)
    carpet = K.material('window_tray_carpet', (.10, .085, .075), .95)
    stripe = K.material('window_tray_stripe', rough=.95, image=_stripes(K.TEX/'window_tray_stripe_3.jpg'))
    grey = K.material('window_tray_grey_cloth', (.115, .115, .085), .95)
    from models.air_conditioner_room import _blinds
    pane = K.material('window_tray_day', (.95, .98, 1.), .5, emit=day)
    blind = K.material('window_tray_blind', (.9, .92, .92), rough=.6, image=_blinds(K.TEX/'air_conditioner_lr_blind.jpg'), emit=.7)
    seam = K.material('window_tray_seam', (.12, .12, .12), .4)
    a, b, g, X, Y, h = .303, .3055, ground, .480, -.620, 1.55
    X0, Y1 = -2.6, 2.6
    top = K.extrude('top', K.rounded_rect((-a, -b), (a, b), .038, 6), -.036, 0, white, .006, 3)
    parts = [K.slab('floor', (X0-.1, Y-.1, g-.05), (X+.1, Y1+.1, g), carpet, 1., 0),
             K.box('ceiling', (X0-.1, Y-.1, h+.0002), (X+.1, Y1+.1, h+.05), wall), top,
             K.box('carton', (-a-.022, -b-.010, g+.0002), (a+.010, b+.020, -.0362), carton, .003, 1),
             K.box('wall_light', (X, Y-.1, g+.0002), (X+.1, Y1+.1, h), wall),
             K.box('wall_back', (X0-.1, Y-.1, g+.0002), (X0, Y1+.1, h), wall),
             K.box('wall_left', (X0, Y1, g+.0002), (X-.0002, Y1+.1, h), wall)]
    lo, hi, r = -.12, 1.40, -.270                                                # the window, from x = r to the left
    parts += [K.box('win_low', (X0, Y-.1, g+.0002), (X-.0002, Y, lo), wall),
              K.box('win_high', (X0, Y-.1, hi), (X-.0002, Y, h), wall),
              K.box('win_side', (r, Y-.1, lo+.0002), (X-.0002, Y, hi-.0002), wall),
              K.box('win_end', (X0, Y-.1, lo+.0002), (-2.20, Y, hi-.0002), wall),
              K.box('pane', (-2.1998, Y-.07, lo+.0002), (r-.0002, Y-.06, hi-.0002), pane),
              K.box('post', (-1.06, Y-.055, lo+.0002), (-.98, Y-.004, hi-.0002), white, .003, 1)]
    for i, (p, q) in enumerate(((-.978, r-.0004), (-2.1996, -1.062))):
        parts.append(K.fit_uv(K.box(f'blind_{i}', (p, Y-.034, lo+.0002), (q, Y-.024, hi-.0002), blind), (p, lo), (q, lo+1.05), (0, 2)))
    parts += [K.box('rod', (.194, Y+.0002, g+.01), (.206, Y+.010, h-.01), seam),
              K.box('outlet', (-.005, Y+.0002, -.180), (.065, Y+.006, -.070), white, .002, 1),
              K.box('plug', (.015, Y+.0062, -.150), (.045, Y+.030, -.120), seam, .003, 1)]
    # the striped armchair, its back to the window
    s = [K.box('arm_1', (-.515, -.48, g+.05), (-.345, .40, -.075), stripe, .05, 4),
         K.box('arm_2', (-1.33, -.48, g+.05), (-1.16, .40, -.075), stripe, .05, 4),
         K.box('chair_back', (-1.158, -.50, g+.05), (-.517, -.32, .02), stripe, .05, 3),
         K.box('chair_seat', (-1.155, -.318, g+.06), (-.520, .20, -.265), stripe, .04, 3),
         K.move(K.box('chair_cushion', (-.31, -.08, 0), (.31, .08, .31), stripe, .05, 4), (-.835, -.225, -.262), (12, 0, 0))]
    for p in s:
        K.box_uv(p, .9)
    parts += s
    # the grey one
    yellow, blue = K.material('window_tray_yellow_cloth', (.50, .30, .01), .9), K.material('window_tray_blue_cloth', (.02, .20, .40), .9)
    parts += [K.box('grey_arm', (-.20, .350, g+.05), (.40, .500, -.120), grey, .05, 4),
              K.box('grey_back', (.24, .502, g+.05), (.46, 1.20, .040), grey, .06, 4),
              K.box('grey_seat', (-.22, .502, g+.06), (.238, 1.20, -.330), grey, .04, 3),
              K.box('grey_arm_2', (-.20, 1.202, g+.05), (.40, 1.35, -.120), grey, .05, 4),
              K.move(K.box('yellow', (-.18, -.18, 0), (.18, .18, .10), yellow, .045, 4), (.02, .74, -.328), (0, 0, 12)),
              K.move(K.box('blue', (-.05, -.17, 0), (.05, .17, .26), blue, .045, 4), (.16, .90, -.328), (0, 12, 0))]
    lamp = K.material('window_tray_lamp', (1., .98, .95), .5, emit=6.)
    parts += [K.box(f'lamp_{i}', (x-.45, y-.45, h-.03), (x+.45, y+.45, h-.0004), lamp, .01,
                    2) for i, (x, y) in enumerate(((-.35, .15), (-1.6, .3), (-.6, 1.7)))]
    return K.cut_up(parts)


# ---- the play kitchen of N261 (ILIAD, 18 May 2023; the kitchen itself is toy_stove_kitchen)
@K.model
def grey_toy_pot(r=.0605, foot=.0555, height=.0575, wall=.0030):
    """Grey enamelled toy saucepan, open, on z = 0; under its white rim a black band with two flat black handles along x."""
    grey, inside = K.material('window_tray_pot_grey', (.60, .62, .66), .3), K.material('window_tray_pot_rim', (.70, .72, .75), .3)
    black = K.material('window_tray_pot_black', (.025, .025, .027), .4)
    h = height
    prof = [(0, 0), (foot-.004, 0), (foot-.001, .0012), (foot, .004), (foot, h-.019), (foot+.0004, h-.0184), (r, h-.0180),
            (r, h-.0050), (r-.0004, h-.0044), (r-.0004, h-.0008), (r-.0012, h), (r-wall+.0008, h), (r-wall, h-.0008),
            (r-wall-.0004, h-.015), (foot-wall, h-.017), (foot-wall, .006), (foot-wall-.003, .003), (0, .003)]
    pot = K.revolve('pot', prof, grey, 72)
    K.paint(pot, black, lambda c, n: h-.0188 < c.z < h-.0046 and n.x*c.x+n.y*c.y > 0)
    parts = [pot]
    for i, s in enumerate((1, -1)):
        line = [(s*(r-.0008), -.0190), (s*(r+.012), -.0185), (s*(r+.024), -.0130), (s*(r+.0265), 0), (s*(r+.024), .0130),
                (s*(r+.012), .0185), (s*(r-.0008), .0190)]
        parts.append(K.extrude(f'handle_{i}', line[::s], h-.0165, h-.0075, black, .002, 2))
    return parts


@K.model
def toy_glass_lid(r=.0610, plug=.0548, dome=.0135, tall=.0345, knob=.0150):
    """Domed lid of smoked glass with a thin steel rim and a round black knob; drawn dark and solid. z = 0: the rim's lower face, which lies on the pot; the plug under it goes 3 mm into the pot.
    Points every 4 mm up the knob for the jaws."""
    glass, steel = K.material('window_tray_smoked', (.075, .070, .068), .06), K.material('window_tray_lid_rim', (.55, .55, .54), .2, .9)
    black = K.material('window_tray_knob', (.022, .022, .024), .4)
    line = [(0, -.0010), (plug-.004, -.0010), (plug-.003, -.0030), (plug-.0008, -.0030), (plug, -.0020), (plug, 0),
            (r-.0010, 0), (r, .0008), (r, .0026), (r-.0010, .0034)]
    line += [(q, .0034+(dome-.0034)*(1-(q/(r-.001))**2)) for q in np.linspace(r-.004, .010, 10)]+[(0, dome)]
    lid = K.revolve('lid', line, glass, 64)
    K.paint(lid, steel, lambda c, n: np.hypot(c.x, c.y) > r-.0016 and c.z > -.0002)
    k, z = knob, dome-.0012
    top = K.revolve('knob', [(0, z), (k*.93, z), (k*.90, z+.0020), (k*.86, z+.0050), (k*.88, z+.0085), (k*.95, z+.0125),
                             (k, z+.0160), (k, tall-.0030), (k-.0010, tall-.0010), (k-.0035, tall), (0, tall)], black, 48)
    return [lid, top]


# ---- the toy kitchen table of N263 (PennPAL, 31 October 2023)
@K.model
def side_handle_lid(r=.0615, thick=.0095, skirt=.0060, play=.0590, boss=.0360, tip=.1270):
    """Black lid of a toy pressure cooker: a flat disc (z = 0 its lower face, which lies on the pot's rim) with a skirt outside the rim, sunk a little on top, and on it a flat grey handle towards +x, a round boss 36 mm from the
    middle, tapering to 22 mm. Points every 5 mm along the handle where jaws take it."""
    black, grey = K.material('toy_pot_black', (.030, .030, .036), .22), K.material('toy_grey', (.50, .51, .54), .45)
    dark = K.material('window_tray_dimple', (.012, .012, .014), .5)
    t = thick
    prof = [(0, 0), (play, 0), (play, -skirt+.0004), (play+.0004, -skirt), (r-.0008, -skirt), (r, -skirt+.0010),
            (r, t-.0020), (r-.0012, t), (r-.0050, t), (r-.0080, t-.0020), (0, t-.0020)]
    lid = K.revolve('lid', prof, black, 40)      # 72 sides on the pot's 72 made more contacts than the solver takes
    half = [(boss-.0195+.0195*(1-cos(a)), .0195*sin(a)) for a in np.linspace(.25, 1.95, 9)]            # the round end
    keys = [(.0560, .0172), (.0620, .0158), (.0680, .0146), (.0740, .0136), (.0790, .0129), (.0840, .0124), (.0890, .0120),
            (.0940, .0117), (.0990, .0115), (.1040, .0113), (.1100, .0112), (tip-.0080, .0110), (tip-.0030, .0088),
            (tip, .0044)]  # 15 % wider than clicked: the jaws stood 25.5 mm apart on it
    side = half+keys
    top = lambda x: float(np.interp(x, (0, .056, .068, .120, tip), (t+.0125, t+.0115, t+.0095, t+.0050, t+.0040)))
    low = lambda x: float(np.interp(x, (0, .0600, .0640, .070, .120, tip), (t-.0024, t-.0024, t-.0002, t-.0005, t-.0055, t-.0062)))
    loops = []
    for x, w in side:
        hi, lo = top(x), low(x)
        loops.append([(x, -w, lo+.0010), (x, -w+.0010, lo), (x, w-.0010, lo), (x, w, lo+.0010), (x, w, hi-.0016),
                      (x, w-.0016, hi), (x, -w+.0016, hi), (x, -w, hi-.0016)])
    grip = K.loft('grip', loops, grey)
    parts = [lid, grip, K.move(K.revolve('screw',
            [(0, top(boss)-.0010), (.0070, top(boss)-.0010), (.0070, top(boss)+.0012), (.0060, top(boss)+.0020), (0, top(boss)+.0020)],
            grey, 24), (boss, 0, 0)),
             K.move(K.revolve('hole', [(0, top(.119)-.0010), (.0028, top(.119)-.0010), (.0028, top(.119)+.0003), (0, top(.119)+.0003)], dark, 12),
                    (.119, 0, 0))]
    return parts+[K.move(K.revolve(f'dimple_{i}', [(0, t-.0024), (.0045, t-.0024), (.0045, t-.0016), (0, t-.0016)], dark, 16),
                         (x, 0, 0)) for i, x in enumerate((0, -.0150))]


@K.model
def fruit_display():
    """Cloth fruit as it lies on the blue plate, all one still life: pineapple, eggplant, slice of melon, strawberry, half an orange. Origin: the plate's middle, z = 0 its floor; axes of the arm's base."""
    from models.vegetable_basket import _ball
    from models.sink_basket import pineapple
    purple, leaf = K.material('window_tray_eggplant', (.13, .055, .23), .8), K.material('window_tray_leaf', (.05, .42, .12), .8)
    red, white = K.material('window_tray_fruit_red', (.80, .10, .06), .8), K.material('window_tray_rind', (.70, .74, .68), .8)
    dark, orange = K.material('window_tray_seed', (.03, .03, .03), .7), K.material('window_tray_orange', (.85, .33, .02), .8)
    parts = [K.move(p, (-.020, -.008, .012), (0, 0, 205)) for p in pineapple()]
    parts += [_ball('eggplant', .0290, (.022, -.074, .038), purple, (1, 1.25, .95)),
              _ball('eggplant_leaf', .0100, (.048, -.082, .040), leaf, (1.2, 1, .5)),
              _ball('half_orange', .0200, (.074, -.036, .034), orange, (1, 1, .9)),
              _ball('strawberry', .0210, (.090, .036, .036), red, (1.1, 1, 1)), _ball('strawberry_leaf', .0110, (.074, .046, .046), leaf, (1, 1, .4))]
    arc = [(-.040+.110*t, .092+.012*cos(pi*(t-.5))-.040*t, .030) for t in np.linspace(0, 1, 13)]
    parts += [K.sweep('melon', arc, [(.0180*cos(a), .0200*sin(a)) for a in np.linspace(0, 2*pi, 20, endpoint=False)], red,
                      (0, 0, 1)), K.sweep('rind', [(x+.006, y+.0145, z-.002) for x, y, z in arc],
                      [(.0100*cos(a), .0190*sin(a)) for a in np.linspace(0, 2*pi, 16, endpoint=False)], white, (0, 0, 1))]
    parts += [_ball(f'seed_{i}', .0042, (x-.002, y-.006, z+.0172), dark, (1.3, .8, .4)) for i, (x, y, z) in enumerate(arc[2:-1:2])]
    return parts


@K.model
def fruit_table_clutter():
    """What stands further back on that table, one still life: a green cup, a box of chocolates, a red shaker, a yellow roll, a sheet of paper, a brown carton, the red and white box at the near edge. Axes of the arm's base, z = 0 the table."""
    green, brown, red, yellow, paper, card, label, white = (K.material(f'window_tray_{n}', c,
            r) for n, c, r in (('cup_green', (.02, .52, .13), .35), ('choc', (.24, .13, .09), .5),
            ('shaker', (.78, .06, .02), .35), ('roll', (.86, .52, .02), .5), ('paper', (.78, .80, .52), .8),
            ('card', (.42, .30, .19), .8), ('label', (.80, .80, .78), .6), ('box_white', (.80, .79, .77), .5)))
    e = .0002
    parts = [K.move(K.revolve('green_cup',
                              [(0, 0), (.0260, 0), (.0275, .002), (.0410, .097), (.0400, .098), (.0390, .097), (.0258, .004), (0, .004)],
                              green, 48), (.940, -.128, .0008)),
             K.move(K.box('choc', (-.038, -.026, 0), (.038, .026, .017), brown, .001, 1), (.852, -.165, e), (0, 0, -16)),
             K.move(K.box('choc_label', (-.030, -.006, .0171), (.030, .016, .0174), label), (.852, -.165, e), (0, 0, -16)),
             K.move(K.revolve('shaker', [(0, 0), (.0210, 0), (.0215, .002), (.0195, .030), (.0185, .058), (.0140, .068), (.0060, .072), (0, .0725)], red, 40),
                    (.872, -.232, e)),
             K.move(K.revolve('roll', [(0, 0), (.0165, 0), (.0170, .001), (.0170, .091), (.0165, .092), (0, .092)], yellow, 32),
                    (.915, -.190, .0172), (90, 0, 25)),
             K.move(K.box('paper', (-.080, -.060, 0), (.080, .060, .0005), paper), (1.015, -.070, e), (0, 0, 4)),
             K.move(K.box('carton', (-.070, -.140, 0), (.070, .140, .105), card, .002, 1), (1.110, -.265, .0010), (0, 0, 4)),
             K.move(K.box('carton_label', (-.045, -.110, .1051), (.045, .060, .1055), label), (1.110, -.265, .0010), (0, 0, 4)),
             K.move(K.box('velo', (-.070, -.045, 0), (.070, .045, .046), red, .002, 1), (.350, .560, e), (0, 0, -20)),
             K.move(K.box('velo_white', (-.066, -.042, .0461), (.066, .042, .0466), white), (.350, .560, e), (0, 0, -20))]
    return parts


# ---- the lab kitchen of N262 (PennPAL, 23 June 2023; the same counter as specked_kitchen, seen from another place)
@K.model
def lab_kitchen(ground=-.87, h=1.75):
    """Counter along a wall in the axes of the arm's base: +x across it to the wall, y along it, z = 0 its top. A black glass hob with two knobs, a wall cupboard on each side of a steel hood, oak doors and a black oven below, the end wall to +y, and what lies about: a jacket under
    a thin grey laptop, a white shaker, a bottle of glue, sauce bottles, a black power supply with its cable, a second laptop, a fire extinguisher. Behind the arm: a blue bin, an orange chair, plain walls."""
    from models.mint_bowl import _specks
    M = K.material
    top = M('window_tray_speck', rough=.4, image=_specks(K.TEX/'speck_counter.jpg'))
    wall, oak = M('window_tray_lab_wall', (.60, .62, .64), .85), M('window_tray_oak', (.62, .44, .25), .55)
    dark, steel = M('window_tray_dark', (.022, .022, .026), .5), M('window_tray_steel', (.60, .60, .60), .3, .8)
    glass, floor = M('window_tray_hob', (.010, .010, .012), .12), M('window_tray_lab_floor', (.17, .17, .17), .95)
    x0, x1, y0, y1, e = .478, 1.078, -1.05, 1.22, .0002
    slab_ = K.box('top', (x0, y0, -.040), (x1, y1-e, 0), top, .003, 2)
    K.box_uv(slab_, .5)
    parts = [slab_, K.box('splash', (x1-.018, y0, e), (x1-e, y1-e, .100), top, .002, 1),
             K.box('base', (x0+.030, y0+.02, ground+.100), (x1-.002, y1-.002, -.0402), oak),
             K.box('kick', (x0+.075, y0+.03, ground+e), (x1-.01, y1-.03, ground+.0998), dark)]
    pull = lambda n, a, b, z, w=.0: K.sweep(n,
            [(x0+.0115, a, z), (x0-.016, a, z), (x0-.020, a+.008*np.sign(b-a), z), (x0-.020, b-.008*np.sign(b-a), z), (x0-.016, b, z), (x0+.0115, b, z)],
            K.circle(.0042, 8), steel, up=(0, 0, 1))
    for i, (a, b) in enumerate(((-1.02, -.665), (-.660, -.385), (.300, .560), (.565, .880))):              # doors with a drawer over them
        parts += [K.box(f'front_{i}', (x0+.012, a, ground+.130), (x0+.0298, b, -.215), oak, .003, 1),
                  K.box(f'drawer_{i}', (x0+.012, a, -.205), (x0+.0298, b, -.050), oak, .003, 1),
                  pull(f'pull_{i}', (a+b)/2-.050, (a+b)/2+.050, -.125),
                  K.sweep(f'bow_{i}',
                          [(x0+.0115, b-.045, z) if q else (x0-.018, b-.045, z) for z, q in ((-.260, 1), (-.262, 0), (-.352, 0), (-.354, 1))],
                          K.circle(.0042, 8), steel, up=(0, 1, 0))]
    parts += [K.box('oven', (x0+.008, -.380, ground+.130), (x0+.0298, .295, -.052), dark, .004, 2),
              K.box('oven_window', (x0+.0060, -.300, ground+.230), (x0+.0078, .215, -.260), glass, .0005, 1),
              K.sweep('oven_bar', [(x0-.030, y, -.175) for y in (-.330, .245)], K.circle(.0095, 12), steel, up=(0, 0, 1)),
              *[K.box(f'oven_post_{i}', (x0-.022, y-.008, -.182), (x0+.0078, y+.008, -.168), steel, .002, 1) for i, y in enumerate((-.300, .215))],
              K.box('dishwasher', (x0+.010, .885, ground+.130), (x0+.0298, 1.200, -.050), dark, .003, 1)]
    # hob
    parts += [K.box('hob_frame', (.5465, -.2020, e), (1.0250, .0950, .0040), steel, .001, 1),
              K.box('hob', (.5560, -.1920, .0042), (1.0150, .0850, .0056), glass, .0005, 1)]
    ring = M('window_tray_ring', (.20, .20, .22), .3)
    for i, (x, r) in enumerate(((.727, .080), (.905, .072))):
        parts.append(K.move(K.revolve(f'ring_{i}', [(r, 0), (r+.0012, 0), (r+.0012, .0003), (r, .0003)], ring, 72), (x, -.055, .0057)))
    for i, y in enumerate((-.0330, .0422)):
        parts += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.0200, 0), (.0190, .0060), (0, .0070)], steel, 32), (.5850, y, .0058)),
                  K.box(f'wing_{i}', (.5660, y-.0050, .0129), (.6050, y+.0050, .0260), steel, .002, 1)]
    # over it
    parts += [K.box('hood', (.640, -.410, .560), (x1-e, .325, .640), steel, .003, 1),
              K.box('hood_up', (.780, -.400, .6402), (x1-e, .315, 1.10), steel, .003, 1),
              K.box('hood_dark', (.655, -.395, .5520), (x1-.02, .310, .5598), dark),
              *[K.box(f'baffle_{i}', (.675, -.380+.0525*i, .5440), (x1-.04, -.350+.0525*i, .5518), steel, .001, 1) for i in range(13)],
              K.box('hood_blue', (.700, -.270, .5380), (.790, -.100, .5438), M('window_tray_hood_blue', (.05, .13, .30), .5))]
    for j, (a, b) in enumerate(((.335, .772), (.776, 1.215), (-1.05, -.420))):
        parts += [K.box(f'cupboard_{j}', (x1-.300, a, .490), (x1-e, b, 1.20), oak, .003, 1),
                  K.box(f'cup_door_{j}', (x1-.320, a+.003, .494), (x1-.3002, b-.003, 1.196), oak, .003, 1),
                  K.sweep(f'grip_{j}',
                          [(x1-.3202, a+.04, .53), (x1-.346, a+.04, .535), (x1-.346, a+.04, .625), (x1-.3202, a+.04, .63)],
                          K.circle(.004, 8), steel, up=(0, 1, 0))]
    # on the counter
    jacket, grey = M('window_tray_jacket', (.020, .028, .070), .95), M('window_tray_laptop', (.30, .31, .33), .4, .4)
    white, red = M('window_tray_shaker', (.70, .70, .68), .4), M('window_tray_sauce_red', (.76, .06, .02), .35)
    cap = M('window_tray_cap_orange', (.85, .20, .02), .4)
    parts += [K.extrude('jacket', K.smooth([(.605, .400), (.780, .330), (.930, .330), (.965, .450), (.930, .600), (.760, .660), (.610, .600), (.580, .500)],
            4,
            closed=True), e, .034, jacket, .012, 3), K.extrude('jacket_2', K.smooth([(.700, .400), (.880, .370), (.920, .520), (.760, .590), (.670, .500)],
            4, closed=True), .0342, .060, jacket, .011, 3),
              K.move(K.box('laptop', (-.170, -.120, 0), (.170, .120, .012), grey, .003, 2), (.760, .520, .0610), (0, 0, 12)),
              K.move(K.revolve('shaker', [(0, 0), (.036, 0), (.040, .004), (.045, .150), (.046, .1502), (.046, .180),
                                          (.030, .190), (.014, .192), (.013, .215),
                                          (0, .216)], white, 40), (.640, .860, e)),
              K.move(K.revolve('glue',
                               [(0, 0), (.022, 0), (.024, .003), (.024, .085), (.012, .100), (.010, .130), (0, .131)],
                               M('window_tray_glue', (.80, .22, .04), .4), 32), (.650, 1.070, e))]
    bottle = lambda n, x, y, r, z, mat, c: [K.move(K.revolve(n,
            [(0, 0), (r-.002, 0), (r, .002), (r, .62*z), (.45*r, .80*z), (.40*r, .88*z), (0, .88*z)], mat, 32), (x, y,
            e)), K.move(K.revolve(n+'_cap', [(0, 0), (.48*r, 0), (.44*r, .12*z), (0, .12*z)], c, 24), (x, y, .8802*z+e))]
    parts += [*bottle('ketchup', 1.034, .0600, .0200, .112, red, red),
              *bottle('ketchup_2', 1.036, .0130, .0180, .090, red, cap),
              *bottle('mustard', 1.0385, -.0290, .0170, .066, M('window_tray_mustard', (.62, .56, .34), .4), M('window_tray_lid_grey', (.40, .40, .38), .4)),
              *bottle('relish', 1.0365, .1080, .0190, .062, M('window_tray_relish', (.22, .30, .06), .4), white)]
    parts += [K.sweep('fork_grip', [(.950, .010, .0118), (.985, -.018, .0125), (1.010, -.045, .0130)], K.circle(.0060, 10),
                      M('window_tray_teal_grip', (.02, .34, .40), .4),
                      up=(0, 0, 1)), K.move(K.box('fork_head', (0, -.020, 0), (.050, .020, .012), M('window_tray_cream', (.70, .68, .48), .5), .004, 2),
                      (1.014, -.052, .0062), (0, 0, -100))]
    parts += [K.move(K.box('supply', (-.035, -.085, 0), (.035, .085, .036), dark, .004, 2), (1.010, -.380, e), (0, 0, 8)),
              K.sweep('cable', K.smooth([(.990, -.300, .010), (.930, -.270, .008), (.880, -.330, .008), (.900, -.430, .008),
                                         (.970, -.480, .008), (.955, -.560, .008), (.880, -.540, .008),
                                         (.850, -.450, .008)], 5), K.circle(.0040, 8), dark, up=(0, 0, 1)),
              K.move(K.box('laptop_2', (-.115, -.165, 0), (.115, .165, .016), dark, .003, 1), (.850, -.690, e), (0, 0, -14)),
              K.move(K.box('laptop_2_screen', (-.004, -.165, 0), (.004, .165, .210), grey, .002, 1), (.972, -.725, .0165), (0, 8, -14)),
              K.move(K.revolve('extinguisher',
                               [(0, 0), (.045, 0), (.050, .006), (.050, .260), (.030, .300), (.014, .310), (.014, .335), (0, .336)],
                               M('window_tray_ext_red', (.72, .05, .03), .35), 40), (1.000, -.955,
                               e)), K.box('ext_top', (.965, -.985, .3368), (1.035, -.925, .3600), dark, .004, 1)]
    for i, (y, c) in enumerate(((.640, (.60, .54, .34)), (.720, (.80, .80, .78)), (-.655, (.60, .54, .34)))):
        parts.append(K.box(f'socket_{i}', (x1-.0060, y-.035, .180), (x1-e, y+.035, .295), M(f'window_tray_socket_{i}', c, .4), .002, 1))
    # the room
    X0, Y0, w = -2.3, -1.9, .08
    parts += [K.box('wall', (x1, Y0-w, ground), (x1+w, y1+w, h), wall),
              K.box('wall_end', (.420, y1, ground), (x1-e, y1+w, h), wall),
              K.box('wall_far', (X0, 2.90, ground), (.4198, 2.98, h), wall),
              K.box('wall_side', (.420, y1+w+e, ground), (.500, 2.98, h), wall),
              K.box('wall_r', (X0, Y0-w, ground), (x1-e, Y0, h), wall),
              K.box('wall_b', (X0-w, Y0-w, ground), (X0-e, 2.98, h), wall),
              K.slab('floor', (X0-w, Y0-w, ground-.05), (x1+w, 2.98, ground-e), floor, 1., 0),
              K.box('ceiling', (X0-w, Y0-w, h+e), (x1+w, 2.98, h+.05), wall)]
    chair, blue = M('window_tray_chair', (.40, .085, .020), .8), M('window_tray_bin', (.025, .05, .22), .5)
    parts += [K.box('bin', (.150, 1.52, ground+e), (.400, 1.90, ground+.620), blue, .02, 3),
              K.move(K.box('chair_back', (-.200, -.030, 0), (.200, .030, .440), chair, .028, 4), (.210, 1.02, ground+.500), (8, 0, 100)),
              K.box('chair_seat', (.180, .780, ground+.430), (.420, 1.230, ground+.498), chair, .030, 4),
              K.box('chair_post', (.270, .980, ground+.100), (.320, 1.030, ground+.4298), dark),
              K.box('chair_foot', (.120, .820, ground+.050), (.440, 1.180, ground+.0998), dark, .02, 2)]
    lamp = M('window_tray_lab_lamp', (1., .985, .95), .5, emit=11.)
    parts += [K.box(f'lamp_{i}', (x-.3, y-.6, h-.03), (x+.3, y+.6, h-e), lamp) for i, (x, y) in enumerate(((-.35, -.55), (-.35, 1.15), (-1.5, .3)))]
    return K.cut_up(parts)


@K.model
def filled_pot(r=.0555, height=.080, ball=.0265):
    """The black toy pot with its long grey handle towards +x and the small loop opposite, and in it a purple ball of cloth that belongs to it, since nobody touches it."""
    from models.vegetable_basket import _ball
    from models.motions import toy_pot
    return [*toy_pot(r=r, height=height),
            _ball('purple_ball', ball, (-.006, .010, .0033+ball), K.material('window_tray_purple', (.26, .08, .42), .9), (1, 1, .97))]


@K.model
def melon_pot(r=.0595, height=.086):
    """The teal toy pot with two grey ears, and in it half a slice of toy melon that belongs to it."""
    from models.breakfast_oven import blue_pot
    from models.vegetable_basket import _ball
    red, rind = K.material('window_tray_fruit_red', (.80, .10, .06), .8), K.material('window_tray_rind', (.70, .74, .68), .8)
    return [*blue_pot(r=r, height=height), _ball('melon', .0270, (.004, .004, .0335), red, (1, 1, 1)),
            _ball('melon_rind', .0200, (.012, -.016, .0290), rind, (1, 1, 1))]
