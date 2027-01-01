"""Things opened, turned and carried by a handle that the jaws hold: a wall cupboard, a fridge, a drawer, a knob, four lids."""
from math import cos, degrees, hypot, pi, radians, sin

from mathutils import Matrix
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K, textures as T
from models.sponge_and_sink import sponge_sink_kitchen


def _cherry(path):
    """Orange-brown veneer, the grain along v."""
    n = 768
    long, fine = T._noise(n, n, (4, 90), 16), T._noise(n, n, (10, 260), 17)
    return T._save(path, T._mix([.50, .27, .050], [.74, .45, .125], np.clip(.55*long+.45*fine, 0, 1)))


def rows(a, b, step=.005):
    """Points from a to b, both included, about every `step`."""
    a, b = np.array(a, float), np.array(b, float)
    n = max(1, int(np.ceil(np.linalg.norm(b-a)/step)))
    return [tuple(a+(b-a)*k/n) for k in range(n+1)]


def bow(a, b, out, r, mat, name='bar', bend=.012, n=14, up=(0, 0, 1)):
    """A bar handle: from a on the face out by the vector `out`, along to b's side and back in, round corners, a ring every 5 mm on the straight part."""
    a, b, out = (np.array(v, float) for v in (a, b, out))
    d, o = (b-a)/np.linalg.norm(b-a), out/np.linalg.norm(out)
    c, e = a+out, b+out
    first = [tuple(c-bend*o*(1-sin(t))+bend*d*(1-cos(t))) for t in np.linspace(0, pi/2, 5)]
    last = [tuple(e-bend*o*(1-sin(t))-bend*d*(1-cos(t))) for t in np.linspace(pi/2, 0, 5)]
    path = [tuple(a-.002*o)]+first+rows(first[-1], last[0])[1:-1]+last+[tuple(b-.002*o)]
    return K.sweep(name, path, K.circle(r, n), mat, up)


# ---- the kitchen of WEIRD+d5edb57c on 29 November 2023: sponge_sink_kitchen with its wall cupboards as measured, hollow, their doors on hinges
GAPS, FACE, LOW, HIGH, THICK = (-1.178, -.7396, -.2710, .0175, .3405), .330, .462, 1.240, .019
PIVOT = .012                                             # the axis of these concealed hinges: so far inside the door's edge and so far before its face (fitted to the hand's arc)
SIDE = dict(door_1='left', door_2='right', door_3='left', door_4='right')          # where each hangs, seen from the room


def cup_door(i):
    """The i-th cupboard door (1 to 4 from the left) shut, in the kitchen's frame, and its hinge."""
    veneer, steel = K.material('brush_cherry', rough=.42, image=_cherry(K.TEX/'brush_cherry.jpg')), K.material('sponge_steel', (.50, .49, .47), .28, .85)
    a, b, left = GAPS[i-1]+.0015, GAPS[i]-.0015, SIDE[f'door_{i}'] == 'left'
    door = K.box_uv(K.box(f'door_{i}', (a, FACE, LOW), (b, FACE+THICK, HIGH), veneer, .0015, 1), .5)
    x = b-.055 if left else a+.058
    door = K.join(door, bow((x, FACE, .509), (x, FACE, .609), (0, -.026, 0), .0066, steel, up=(1, 0, 0)))
    door = K.join(door, K.box('label', (x-.045 if left else a+.004, FACE-.0004, LOW+.006),
                              (b-.004 if left else x+.075, FACE+.001, LOW+.024),
                              K.material('brush_tape', (.62, .63, .66), .4)))
    door.name = f'door_{i}'
    pivot = (a+PIVOT if left else b-PIVOT, FACE-PIVOT, 0)
    door.data.transform(Matrix.Translation((-pivot[0], -pivot[1], 0)))
    door.location = pivot
    return door, dict(joint='hinge', axis=[0., 0., -1. if left else 1.], limits=[0., radians(112.)], q0=0.)


@K.model
def brush_kitchen(moves=('door_2',)):
    """Kitchen front with a sink, wall cupboards with four doors, a shelf unit with two microwaves. Origin and frame as sponge_sink_kitchen: on the counter's front edge, x to the right, y to the wall, z up.
    moves: which cupboard doors turn; angle + opens."""
    parts = [p for p in sponge_sink_kitchen()[0] if not p.name.startswith(('upper_', 'pull_u'))]
    wood, inside = K.material('brush_carcass', (.56, .30, .07), .5), K.material('sponge_panel_wood')
    back, y0 = .633, FACE+THICK+.0015
    a, b = GAPS[0], GAPS[-1]
    parts += [K.box('cup_low', (a, y0, LOW+.002), (b, back, LOW+.024), wood), K.box('cup_top', (a, y0, HIGH-.022), (b, back, HIGH), wood), K.box('cup_back', (a, back-.008, LOW+.0245), (b, back, HIGH-.0225), inside)]
    ends = [(a, a+.018)]+[(g-.009, g+.009) for g in GAPS[1:-1]]+[(b-.018, b)]
    parts += [K.box(f'cup_side_{i}', (u, y0, LOW+.0243), (v, back-.0083, HIGH-.0223), wood) for i, (u, v) in enumerate(ends)]
    parts += [K.box(f'cup_shelf_{i}', (u[1]+.0005, y0+.02, .800), (v[0]-.0005, back-.0085, .818), wood) for i, (u, v) in enumerate(zip(ends, ends[1:]))]
    # behind the second door, as the open door shows it: green cup, glass jug, two boxes of tea
    z, green, glass = LOW+.0245, K.material('brush_green_cup', (.20, .72, .10), .35), K.material('brush_jug', (.55, .57, .52), .1)
    parts += [K.move(K.revolve('green_cup', [(0, 0), (.030, 0), (.043, .125), (.040, .125), (.028, .004), (0, .004)], green, 28), (-.655, .455, z)),
              K.move(K.revolve('jug', [(0, 0), (.050, 0), (.060, .200), (.057, .200), (.047, .006), (0, .006)], glass, 28), (-.520, .470, z))]
    for i, x in enumerate((-.415, -.340)):
        parts.append(K.box(f'tea_{i}', (x, .420, z), (x+.066, .480, z+.125), K.material('brush_tea', (.86, .85, .82), .5)))
        parts.append(K.box(f'tea_band_{i}', (x-.0005, .4192, z+.004), (x+.0665, .4806, z+.035), K.material('brush_tea_band', (.85, .30, .16), .5)))
    doors, joints = [], {}
    for i in range(1, 5):
        d, j = cup_door(i)
        doors.append(d)
        if d.name in moves:
            joints[d.name] = j
    fixed = [d for d in doors if d.name not in joints]
    return K.cut_up(parts+fixed)+[d for d in doors if d.name in joints], joints


@K.model
def dish_brush():
    """Blue dish brush that stands on its suction foot, a round white head on top. z = 0 under the foot."""
    blue, white = K.material('brush_brush_blue', (.03, .22, .72), .4), K.material('brush_bristle', (.86, .85, .78), .9)
    b = K.revolve('brush', [(0, 0), (.022, 0), (.019, .006), (.008, .012), (.0085, .030), (.0065, .110), (.0075, .180), (0, .182)], blue, 24)
    head = K.revolve('head', [(0, -.012), (.022, -.010), (.027, .004), (.020, .018), (0, .022)], white, 28)
    b = K.join(b, K.move(head, (-.012, 0, .196), (0, -62, 0)))
    b.name = 'brush'
    return [b]


# ---- the white kitchen of IRIS+ef107c48 on 31 May 2023: a row of white drawers with steel bars under a dark counter
def _streaked(path):
    """Near-black stone with pale streaks along u."""
    n = 1024
    a, b, c = T._noise(n, n, (18, 5), 31), T._noise(n, n, (70, 9), 32), T._noise(n, n, (220, 160), 33)
    vein = np.clip(1-np.abs(a+.35*b-.68)*22, 0, 1)*np.clip(1.6*c-.3, 0, 1)
    return T._save(path, T._mix([.030, .031, .033], [.30, .30, .31], np.clip(.55*vein+.10*b*c, 0, 1)))


def _greyboards(path):
    n = 1024
    long, fine = T._noise(n, n, (6, 60), 34), T._noise(n, n, (14, 300), 35)
    y = np.arange(n)[None, :]*6//n
    tone = np.random.default_rng(5).uniform(-.18, .18, 6)[y]
    return T._save(path, T._mix([.27, .25, .23], [.60, .57, .53], np.clip(.5*long+.5*fine+tone, 0, 1)))


PITCH, FRONTS, DEEP = .4145, (-1.7295, -1.3150, -.9005, -.4860, -.0715, .3430, .7575, 1.1720), .0190          # left ends of the drawer fronts; how thick a front is
F_LOW, F_HIGH, BAR_Z = -.2220, -.0520, -.1315


def straw_drawer(i, straws=True):
    """The i-th top drawer (FRONTS), shut, in the kitchen's frame: front with a bar and a lock, box of pale wood, paper straws in it (one solid piece with it)."""
    white, steel = K.material('brush_white', (.80, .80, .79), .45), K.material('brush_bar', (.60, .59, .57), .28, .9)
    birch, paper = K.material('brush_birch', (.80, .62, .34), .55), K.material('brush_straws', (.90, .89, .84), .6)
    dark = K.material('brush_lock', (.12, .12, .12), .4)
    a, b = FRONTS[i]+.0015, FRONTS[i]+PITCH-.0025
    m = (a+b)/2
    d = K.box('drawer', (a, 0, F_LOW), (b, DEEP, F_HIGH), white, .001, 1)
    x0, x1, z0, z1, deep = a+.022, b-.022, F_LOW+.022, F_HIGH-.022, .46
    tray = K.box('tray', (x0, DEEP-.002, z0), (x1, deep, z1), birch)
    K.cut(tray, K.box('hollow', (x0+.013, DEEP+.0005, z0+.010), (x1-.013, deep-.013, z1+.05), birch))
    d = K.join(d, tray)
    if straws:
        n, w = 26, x1-x0-.030
        ridge = [(DEEP+.030+(deep-.075-DEEP)*k/(4*n), z0+.060+.0045*abs(sin(pi*k/4))+.008*sin(k/19)) for k in range(4*n+1)]
        d = K.join(d, K.extrude('straws', [(ridge[-1][0], z0+.006), *ridge[::-1], (ridge[0][0], z0+.006)][::-1], x0+.015, x0+.015+w, paper, axes='yzx'))
    d = K.join(d, bow((m-.054, 0, BAR_Z), (m+.054, 0, BAR_Z), (0, -.0270, 0), .0047, steel, bend=.010, n=12))
    lock = K.move(K.revolve('lock', [(0, -.002), (.0105, -.002), (.0105, .004), (.008, .0055), (0, .0055)], steel, 24), (b-.085, 0, -.100), (90, 0, 0))
    d = K.join(d, lock)
    K.paint(d, dark, lambda c, n: abs(c.x-(b-.085)) < .0075 and abs(c.z+.100) < .0075 and c.y < -.005)
    d.name = f'drawer_{i}'
    return d


@K.model
def straw_kitchen(moves=(3,), ground=-.90):
    """White kitchen front: seven top drawers under a dark streaked counter, doors below, white wall cupboards above; an espresso machine on a mat, a steel kettle, a cream toaster, a microwave, two straws.
    Origin: on the shut fronts' face at the height of the counter's top, x to the right along the front, y to the wall, z up. moves: which drawers slide (0 to 6 from the left); + is out."""
    white, wall = K.material('brush_white', (.80, .80, .79), .45), K.material('brush_wall', (.55, .56, .53), .85)
    stone = K.material('brush_streaked', rough=.30, image=_streaked(K.TEX/'brush_streaked.jpg'))
    floor = K.material('brush_greyboards', rough=.45, image=_greyboards(K.TEX/'brush_greyboards.jpg'))
    steel, black, chrome = K.material('brush_brushed', (.52, .51, .49), .30, .85), K.material('brush_black', (.022, .022, .024), .4), K.material('brush_chrome', (.78, .78, .77), .14, .95)
    bar, gap = K.material('brush_bar', (.60, .59, .57), .28, .9), K.material('brush_gap', (.10, .10, .10), .8)
    lamp = K.material('brush_lamp', (1., .99, .96), .5, emit=14.)
    L, Rr, back = FRONTS[0], FRONTS[-1], .600
    parts = [K.box_uv(K.box('counter', (L-.02, -.028, -.040), (Rr+.02, back, 0), stone, .003, 2), .9), K.box_uv(K.box('splash', (L-.02, back-.020, .0002), (Rr+.02, back-.0002, .100), stone, .002, 1), .9)]
    # the carcass: uprights between the drawers, a board below them, doors
    parts.append(K.box('carcass', (L, .0195, ground+.10), (Rr, back-.001, F_LOW-.004), white))
    for k, x in enumerate(FRONTS):
        parts.append(K.box(f'upright_{k}', (x-.008, .0200, F_LOW-.0035), (x+.008, back-.001, -.0405), white))
    parts.append(K.box('drawer_back', (L+.009, back-.02, F_LOW-.0033), (Rr-.009, back-.0015, -.0407), gap))
    for k in range(7):
        a, b = FRONTS[k]+.0015, FRONTS[k]+PITCH-.0025
        parts.append(K.box(f'door_low_{k}', (a, 0, ground+.11), (b, .0188, F_LOW-.0035), white, .001, 1))
        x = b-.036 if k % 2 == 1 else a+.036
        parts.append(bow((x, 0, F_LOW-.050), (x, 0, F_LOW-.158), (0, -.0270, 0), .0047, bar, name=f'pull_{k}', bend=.010, n=10, up=(1, 0, 0)))
        ub = K.box(f'upper_{k}', (a, .270, .440), (b, .2885, 1.16), white, .001, 1)
        parts += [ub, bow((x, .270, .490), (x, .270, .598), (0, -.0270, 0), .0047, bar, name=f'pull_u{k}', bend=.010, n=10, up=(1, 0, 0))]
    parts += [K.box('upper_body', (L, .2890, .4405), (Rr, back-.001, 1.16), white), K.box('kick', (L, .06, ground+.0005), (Rr, back-.001, ground+.0995), gap)]
    # room
    x0, x1, y0, h = -3.0, 2.6, -2.7, 1.62
    parts += [K.box_uv(K.box('floor', (x0, y0, ground-.05), (x1, back+.08, ground), floor), 1.1), K.box('wall_back', (x0, back+.0002, ground+.0002), (x1, back+.08, h), wall), K.box('wall_left', (x0-.08, y0, ground), (x0, back+.08, h), wall),
              K.box('wall_right', (x1, y0, ground), (x1+.08, back+.08, h), wall), K.box('wall_front', (x0, y0-.08, ground), (x1, y0, h), wall), K.box('ceiling', (x0, y0, h), (x1, back+.08, h+.05), white)]
    parts += [K.box(f'lamp_{i}', (x-.6, y-.08, h-.045), (x+.6, y+.08, h-.001), lamp) for i, (x, y) in enumerate(((-1.6, -.5), (.4, -.5), (-1.6, -1.8), (.4, -1.8)))]
    # espresso machine on its mat
    put = lambda ob, x, y, yaw=0., z=.0002: K.move(ob, (x, y, z), (0, 0, yaw))
    ex, ey, turn = -.640, .400, 14.
    parts += [put(K.box('mat', (-.215, -.230, 0), (.215, .170, .008), black, .003, 1), ex, ey, turn)]
    body = K.box('esp', (-.160, -.02, .0085), (.160, .150, .325), steel, .006, 2)
    for ob in (body, K.box('esp_tray', (-.160, -.190, .0085), (.160, -.0205, .070), steel, .006, 2), K.box('esp_head', (-.166, -.150, .235), (.166, -.0205, .325), steel, .010, 2), K.box('esp_grid', (-.140, -.175, .0702), (.140, -.045, .0725), chrome),
               K.revolve('esp_hopper', [(0, .3255), (.062, .3255), (.080, .400), (.078, .420), (0, .420)], black, 32)):
        parts.append(put(ob, ex, ey, turn))
    for i, x in enumerate((-.130, -.085, -.045, .055, .092, .127)):
        parts.append(put(K.move(K.revolve(f'esp_key_{i}', [(0, .0004), (.013, .0004), (.012, .006), (0, .006)], chrome, 20), (x, -.150, .292), (90, 0, 0)), ex, ey, turn))
    parts += [put(K.move(K.revolve('esp_dial', [(0, .0004), (.027, .0004), (.026, .006), (0, .006)], K.material('brush_dial', (.85, .85, .82), .4), 32), (.005, -.150, .278), (90, 0, 0)), ex, ey, turn),
              put(K.revolve('esp_group', [(0, .205), (.033, .205), (.033, .2348), (0, .2348)], black, 28), ex, ey, turn, 0), put(K.sweep('esp_wand', [(.150, -.110, .234), (.168, -.140, .180), (.180, -.165, .110)], K.circle(.005, 10), chrome, (1, 0, 0)), ex, ey, turn, 0)]
    # kettle, toaster, microwave, straws
    parts += [put(K.revolve('kettle', [(0, 0), (.044, 0), (.044, .012), (.041, .014), (.041, .165), (.036, .172), (0, .172)], steel, 40), -.205, .405), put(K.sweep('kettle_grip', [(.040, 0, .150), (.075, 0, .145), (.078, 0, .060), (.040, 0, .050)], K.circle(.008, 12), black, (0, 1, 0)), -.205, .405)]
    cream, tx, ty, tt = K.material('brush_cream', (.80, .83, .62), .3), .043, .180, -13.7
    side = [(0, .012), (.012, .010), (.250, .010), (.262, .014), (.262, .150), (.245, .180), (.205, .192), (.055, .192), (.018, .180), (.004, .150)]
    parts += [put(K.box('toast_foot', (-.147, 0, 0), (.147, .262, .0095), K.material('brush_grey', (.40, .40, .40), .4), .003, 1), tx, ty, tt), put(K.extrude('toaster', side, -.128, .128, chrome, .004, 2, axes='yzx'), tx, ty, tt)]
    parts += [put(K.extrude(f'toast_end_{i}', [(y*1.0, z) for y, z in side], *e, cream, .008, 3, axes='yzx'), tx, ty, tt) for i, e in enumerate(((-.1475, -.1283), (.1283, .1475)))]
    parts += [put(K.box(f'toast_slot_{i}', (x-.014, .070, .1921), (x+.014, .215, .1932), black), tx, ty, tt) for i, x in enumerate((-.090, -.032, .032, .090))]
    parts += [put(K.box(f'toast_lever_{i}', (x-.024, -.026, .118), (x+.024, .0030, .128), black, .003, 1), tx, ty, tt) for i, x in enumerate((-.062, .062))]
    parts += [put(K.move(K.revolve(f'toast_dial_{i}', [(0, 0), (.0125, 0), (.0115, .014), (0, .014)], chrome, 24), (x, .0020, .050), (90, 0, 0)), tx, ty, tt) for i, x in enumerate((-.026, .026))]
    mx, my, mw = .500, .062, .515
    parts += [put(K.box('mw', (-mw/2, .022, .008), (mw/2, .400, .300), black, .004, 1), mx, my), put(K.box('mw_front', (-mw/2, 0, .008), (mw/2, .0215, .300), steel, .004, 1), mx, my), put(K.box('mw_glass', (-mw/2+.03, -.0022, .060), (mw/2-.120, -.0003, .270), black, .001, 1), mx, my)]
    parts += [put(K.box(f'mw_foot_{i}', (x, y, 0), (x+.03, y+.03, .0078), black), mx, my) for i, (x, y) in enumerate(((-.23, .05), (.20, .05), (-.23, .34), (.20, .34)))]
    parts += [put(K.move(K.revolve(f'straw_{i}', [(0, 0), (.0042, 0), (.0042, .250), (0, .250)], K.material('brush_straws'), 12), (0, 0, .0044), (0, 90, 0)), -.415+.010*i, .137-.012*i, -7+2*i) for i in range(2)]
    drawers = [straw_drawer(k, k == 3) for k in range(7)]
    joints = {d.name: dict(joint='slide', axis=[0., -1., 0.], limits=[0., .330], q0=0.) for k, d in enumerate(drawers) if k in moves}
    return K.cut_up(parts+[d for d in drawers if d.name not in joints])+[d for d in drawers if d.name in joints], joints


# ---- the steel kettle on AUTOLab's workshop table, 23 July 2023 (N228)
@K.model
def small_kettle():
    """Small steel kettle without its lid, open on top, its black handle folded down to +y, the spout to +x. Stands on z = 0. Its hollow is a straight cylinder."""
    steel, inside, black = K.material('brush_kettle_steel', (.60, .58, .54), .20, .92), K.material('brush_kettle_in', (.24, .20, .15), .38, .7), K.material('brush_kettle_grip', (.020, .020, .021), .45)
    out = [(0, 0), (.0470, 0), (.0530, .0020), *rows((.0553, .0070), (.0555, .0490), .0065), (.0546, .0560), (.0515, .0610), (.0485, .0635), (.0485, .0720), (.0478, .0730), (.0466, .0730)]
    body = K.revolve('kettle', out+[*rows((.0460, .0722), (.0460, .0060), .0080), (.0440, .0040), (0, .0040)], steel, 72)
    K.paint(body, inside, lambda c, n: c.z > .0035 and hypot(c.x, c.y) < .04615)
    K.join(body, K.sweep('spout', K.smooth([(.0510, -.0080, .0300), (.0640, -.0085, .0400), (.0800, -.0092, .0520), (.0950, -.0100, .0640)], 3), K.circle(.0078, 16), steel, (0, 1, 0)))
    strap = [(-.0050, -.0009), (.0050, -.0009), (.0050, .0009), (-.0050, .0009)]
    way = [(-.0535, -.006, .0560), (-.0585, .004, .0575), (-.0590, .020, .0590), (-.0570, .046, .0600), (-.0480, .0600, .0605), (-.0360, .0630, .0605)]
    for s in (1, -1):
        w = K.smooth([(s*-x, y, z) for x, y, z in way], 4)
        K.join(body, K.sweep(f'strap_{s}', w if s < 0 else w[::-1], strap, steel, (0, 0, 1)))
    grip = K.smooth([(-.0400, .0628, .0605), (-.0200, .0668, .0605), (0, .0680, .0605), (.0200, .0668, .0605), (.0400, .0628, .0605)], 4)
    return [K.join(body, K.sweep('grip', grip, [(.0062*c, .0056*s) for c, s in K.circle(1., 14)], black, (0, 0, 1)))]


@K.model
def kettle_lid():
    """Its lid: a flat steel dome with a rolled rim and a black knob of 26 mm; a low ring under the rim goes 3.5 mm into the kettle's mouth. Lies on z = 0 on that ring."""
    steel, black = K.material('brush_kettle_steel', (.60, .58, .54), .20, .92), K.material('brush_kettle_knob', (.022, .022, .024), .22)
    dome = [(.0440, .0071), (.0390, .0086), (.0330, .0100), (.0280, .0111), (.0240, .0119), (.0215, .0125), (.0185, .0125)]
    knob = [(.0100, .0127), (.0100, .0149), (.0118, .0151), *rows((.0130, .0165), (.0130, .0270), .0036), (.0121, .0291),
            (.0095, .0303), (.0050, .0305), (0, .0305)]
    under = [(0, .0093), (.0200, .0093), (.0330, .0071), (.0418, .0041), (.0424, .0000), (.0438, .0000), (.0444, .0034),
             (.0478, .0035), (.0487, .0043), (.0487, .0058), (.0476, .0068), (.0462, .0067)]
    lid = K.revolve('lid', under+dome+knob, steel, 72)
    return [K.paint(lid, black, lambda c, n: hypot(c.x, c.y) < .0135 and c.z > .01255) or lid]


@K.model
def lying_pepper(length=.080, r=.0375):
    """Orange-red bell pepper on its side, its stalk to +x and a little up; lies on z = 0 on two of its four lobes."""
    skin, end, stalk = K.material('brush_pepper', (.86, .075, .008), .22), K.material('brush_pepper_end', (.72, .36, .03), .4), K.material('brush_pepper_stalk', (.16, .10, .03), .7)
    ring = lambda u, w: [(length*(u-.5), r*w*(1-.09*(1-abs(sin(2*q))**.7))*cos(q), r*w*(1-.09*(1-abs(sin(2*q))**.7))*sin(q)) for q in np.linspace(0, 2*pi, 64, endpoint=False)]
    loops, u0, w0 = [], 0, 0
    for u, w in ((0, .30), (.02, .50), (.07, .68), (.20, .82), (.42, .94), (.62, 1.), (.80, .96), (.91, .80), (.965, .58), (.975, .30)):
        n = max(1, int(np.ceil(length*(u-u0)/.005))) if loops else 1
        loops += [ring(u0+(u-u0)*k/n, w0+(w-w0)*k/n) for k in range(1, n+1)]
        u0, w0 = u, w
    body = K.loft('pepper', loops, skin)
    K.paint(body, end, lambda c, n: c.x > length*.462)
    K.join(body, K.sweep('stalk', K.smooth([(length*.465, 0, 0), (length*.50, 0, .002), (length*.60, .002, .007)], 4), K.circle(.0022, 10), stalk, (0, 1, 0)))
    low = min(v.co.z for v in body.data.vertices)
    return [K.move(body, (0, 0, -low))]


@K.model
def small_spice_jar(r=.0175, height=.0560):
    """Small jar of spice: orange below, a pale label, a grey screw cap. Stands on z = 0."""
    glass, label, grey = K.material('brush_jar', (.80, .22, .03), .3), K.material('brush_jar_label', (.80, .66, .30), .5), K.material('brush_jar_cap', (.42, .43, .42), .4)
    cap = height-.0120
    ob = K.revolve('jar', [(0, 0), (r-.0015, 0), *rows((r, .0015), (r, cap-.0010), .0050), (r-.0012, cap), (r-.0002, cap+.0003), (r-.0002, height-.0010), (r-.0014, height), (0, height)], glass, 40)
    K.paint(ob, label, lambda c, n: .0120 < c.z < cap-.0010 and n.z < .5)
    K.paint(ob, grey, lambda c, n: c.z > cap-.0001)
    return [ob]


def _crackers(path):
    """Top of a cracker box as one looks at it: red-orange, big white letters, three round crackers."""
    w, h = 670, 970
    im = Image.new('RGB', (w, h), (222, 48, 14))
    d = ImageDraw.Draw(im)
    f = lambda s, n='DejaVuSans-Bold.ttf': ImageFont.truetype(n, s)
    d.text((w/2, 130), 'CRISPY', font=f(150), fill=(250, 240, 230), anchor='mm')
    d.text((w/2, 290), 'Classic', font=f(120), fill=(248, 226, 206), anchor='mm')
    d.text((w/2, 405), 'CRACKERS', font=f(88), fill=(244, 190, 90), anchor='mm')
    for x, y in ((250, 560), (420, 545), (340, 640)):
        d.ellipse([x-95, y-70, x+95, y+70], fill=(236, 178, 92), outline=(196, 120, 50), width=6)
        for k in range(7):
            a = 2*pi*k/7
            d.ellipse([x+50*cos(a)-5, y+36*sin(a)-5, x+50*cos(a)+5, y+36*sin(a)+5], fill=(180, 108, 44))
    d.ellipse([70, 800, 150, 850], fill=(240, 240, 235))
    d.ellipse([165, 800, 245, 850], fill=(240, 240, 235))
    d.rectangle([330, 830, 600, 850], fill=(246, 200, 180))
    d.rectangle([330, 865, 560, 880], fill=(246, 200, 180))
    im.save(path)
    return path


@K.model
def cracker_box(size=(.134, .194, .054)):
    """Red cardboard box of crackers, lying flat, its big letters towards +y. Lies on z = 0."""
    x, y, z = size
    ob = K.box('box', (-x/2, -y/2, 0), (x/2, y/2, z), K.material('brush_crackers', rough=.42, image=_crackers(K.TEX/'brush_crackers.png')), .0012, 1)
    return [K.fit_uv(ob, (-x/2, -y/2), (x/2, y/2))]


# ---- the laundry of TRI on 11 December 2023, pots on the dryer (N231); machines, shelf and room are those of models/crate_and_blocks.py
def _lid_top(q, r=.1196):
    """Upper side of the green lid at q from its middle: a flat, slightly sunken middle (the finger tips of the recording go down to there), a swelling, a shallow slope, a thin edge."""
    return float(np.interp(q, (0, .042, .056, .066, .080, .098, .112, r), (.0108, .0108, .0128, .0134, .0128, .0098, .0066, .0040)))


@K.model
def dark_green_lid(r=.1196, knob=.0268, top=.0305):
    """Dark green enamel lid, 24 cm, shallow, a leaf pattern pressed into it, a round black knob on a stem. Lies on its edge, z = 0."""
    green, black = K.material('brush_enamel', (.022, .200, .115), .12), K.material('brush_lid_knob', (.012, .012, .012), .5)
    over = [(q, _lid_top(q)) for q in (r-.0010, .1150, .1100, .1040, .0980, .0920, .0860, .0800, .0740, .0680, .0620, .0560, .0490, .0420, .0300)]
    under = [(0, .0070), (.0420, .0070), (.0560, .0088), (.0680, .0092), (.0800, .0082), (.0880, .0068), (.0960, .0052), (.1060, .0024), (.1130, 0), (r-.0012, 0), (r, .0012), (r, .0028)]
    stem = [(.0155, .0108), (.0140, .0124), (.0140, .0186), (.0170, .0196), (knob-.0022, .0200)]
    cap = [*rows((knob, .0218), (knob, top-.0020), .0035), (knob-.0014, top-.0004), (knob-.0040, top), (.0120, top-.0004), (0, top-.0004)]
    lid = K.revolve('lid', under+over+stem+cap, green, 96)
    K.paint(lid, black, lambda c, n: hypot(c.x, c.y) < knob+.002 and c.z > .01085)
    for i in range(8):                                        # the leaves: low ribs like the fingers of a shell
        a0 = 2*pi*i/8
        for k, (a, q0, q1) in enumerate(((-.17, .078, .098), (0., .072, .106), (.17, .078, .098))):
            line = [((q)*cos(a0+a*(1.25-q*4)), (q)*sin(a0+a*(1.25-q*4)), _lid_top(q)-.0006) for q in np.linspace(q0, q1, 6)]
            K.join(lid, K.sweep(f'rib_{i}{k}', line, K.circle(.0020, 8), green, (0, 0, 1)))
    return [lid]


@K.model
def dark_pot(r=.0916, height=.1190, reach=.243):
    """Dark grey saucepan, straight sides, a long black handle to +x that rises a little, two rivets inside. Stands on z = 0."""
    grey, inside, black, steel = K.material('brush_pot', (.060, .062, .062), .42, .3), K.material('brush_pot_in', (.022, .021, .020), .5), K.material('brush_pot_handle', (.014, .014, .015), .4), K.material('brush_pot_steel', (.62, .62, .60), .3, .8)
    out = [(0, 0), (.0740, 0), (.0850, .0040), (.0915, .0140), *rows((.0935, .0260), (r, height-.0015), .0090), (r-.0008, height), (r-.0030, height)]
    pot = K.revolve('pot', out+[*rows((r-.0040, height-.0010), (r-.0040, .0150), .0110), (r-.0120, .0060), (0, .0050)], grey, 80)
    K.paint(pot, inside, lambda c, n: hypot(c.x, c.y) < r-.0036 and c.z > .0045)
    for s in (-1, 1):
        K.join(pot, K.move(K.revolve('rivet', [(0, -.001), (.0050, -.001), (.0045, .0016), (0, .0024)], steel, 16), ((r-.0042)*cos(.16*s), (r-.0042)*sin(.16*s), height-.022), (0, -90, degrees(.16*s))))
    K.join(pot, K.box('bracket', (r-.0036, -.0130, height-.0340), (r+.0200, .0130, height-.0120), steel, .002, 2))
    line = K.smooth([(r+.010, 0, height-.0200), (r+.045, 0, height-.0120), (r+.095, 0, height+.0010), (reach, 0, height+.0110)], 4)
    return [K.join(pot, K.sweep('handle', line, [(.0100*c, .0085*s) for c, s in K.circle(1., 16)], black, (0, 1, 0)))]


@K.model
def black_pan(r=.1034, height=.0340, reach=.262):
    """Small black frying pan, its handle to +x, rising. Stands on z = 0."""
    black, inside = K.material('brush_pan', (.022, .021, .020), .45, .2), K.material('brush_pan_in', (.016, .016, .017), .25)
    pan = K.revolve('pan', [(0, 0), (.0700, 0), (.0790, .0040), (.0930, .0200), (r, height-.0010), (r-.0010, height), (r-.0032, height), (.0900, .0212), (.0750, .0060), (.0680, .0040), (0, .0040)], black, 72)
    K.paint(pan, inside, lambda c, n: n.z > .2 and c.z > .0035)
    line = K.smooth([(.0960, 0, .0240), (.1200, 0, .0350), (.1600, 0, .0480), (.2100, 0, .0580), (reach, 0, .0600)], 4)
    return [K.join(pan, K.sweep('handle', line, [(.0110*c, .0075*s) for c, s in K.circle(1., 16)], black, (0, 1, 0)))]


@K.model
def wire_ledge(length=.300, deep=.050, height=.0400):
    """The wire foot that sticks out before the basket on the washer: two wires along x, one at the table, one above it at y = 0, joined by hoops that go back to y = -deep."""
    wire = K.material('crate_rim_wire', (.40, .38, .36), .35, .7)
    a, w = length/2, .0021
    parts = [K.sweep('front', [(x, 0, height-w) for x in np.linspace(-a, a, 61)], K.circle(w, 10), wire, (0, 1, 0)), K.sweep('low', [(-a, -.012, w), (a, -.012, w)], K.circle(w, 10), wire, (0, 1, 0))]
    for i, x in enumerate(np.linspace(-a+.004, a-.004, 9)):
        parts.append(K.sweep(f'hoop_{i}', K.smooth([(x, -.012, 2*w+.0018), (x, -.004, height*.6), (x, -.0045, height-w), (x, -deep, height-w)], 3), K.circle(.0016, 8), wire, (1, 0, 0)))
    return parts


# ---- the white tray with small steel pots in REAL's meeting room, 19 May 2023 (N229); most things on it are those of folding_chair_and_dishes.py and cafe_cookware.py
@K.model
def lidded_pan(rim=.0526, body=.0490, height=.0393, reach=.1420, top=.0585):
    """Small low steel pan with its lid on, one piece: a rolled lip, a domed lid with a knob, a long loop of wire as its handle to +x. Stands on z = 0."""
    steel, bright, wire = K.material('folding_chair_pot_steel', (.60, .60, .59), .24, .92), K.material('folding_chair_lid_steel', (.58, .58, .57), .16, .94), K.material('folding_chair_pot_wire', (.70, .70, .69), .2, .95)
    h = height
    dome = [(q, h+.0010+.0070*(1-(q/(rim-.0030))**2)) for q in np.linspace(rim-.0050, .0100, 8)]
    pan = K.revolve('pan', [(0, 0), (body-.0040, 0), (body-.0010, .0008), (body, .0030), (body, h-.0060), (rim-.0004, h-.0028), (rim, h-.0014), (rim-.0004, h), (rim-.0026, h+.0010)]+dome+[(.0052, h+.0080), (.0046, top-.0104), (.0074, top-.0098), (.0088, top-.0080), (.0088, top-.0022), (.0080, top-.0010), (.0058, top), (0, top)], steel, 72)
    K.paint(pan, bright, lambda c, n: c.z > h+.0002)
    P = K.smooth([(body-.0010, -.0110, h-.0120), (body+.0200, -.0100, h-.0090), (reach-.0080, -.0080, h+.0010), (reach, -.0030, h+.0016), (reach, .0030, h+.0016), (reach-.0080, .0080, h+.0010), (body+.0200, .0100, h-.0090), (body-.0010, .0110, h-.0120)], 4)
    return [K.join(pan, K.sweep('loop', P, K.circle(.0015, 8), wire, (0, 0, 1)))]


@K.model
def green_soap(length=.138, wide=.058, thick=.036):
    """Flat green soap bottle on its side, its neck and cap to +x. Lies on z = 0."""
    green, cap = K.material('brush_soap', (.36, .62, .015), .4), K.material('brush_soap_cap', (.50, .66, .02), .45)
    a, w = length/2, wide/2
    side = K.smooth([(-a, -w), (-a, w), (a-.050, w), (a-.034, w*.62), (a-.024, .0110), (a-.018, .0095), (a-.018, -.0095), (a-.024, -.0110), (a-.034, -w*.62), (a-.050, -w)], 1)
    ob = K.extrude('soap', side[::-1], 0, thick, green, .004, 2)
    tip = K.revolve('cap', [(0, 0), (.0095, 0), (.0105, .001), (.0095, .016), (.0060, .019), (0, .019)], cap, 24)
    return [K.join(ob, K.move(tip, (a-.0190, 0, thick/2), (0, 90, 0)))]


@K.model
def wire_tools():
    """Three small kitchen tools of steel with wire handles side by side: a slotted turner, a ladle, a flat spoon; heads towards +x. One fixed thing on z = 0."""
    steel, wire = K.material('folding_chair_pot_steel', (.60, .60, .59), .24, .92), K.material('folding_chair_pot_wire', (.70, .70, .69), .2, .95)
    parts = []
    for i, (y, a, shape) in enumerate(((-.034, 9., 'ladle'), (0., -4., 'turner'), (.030, -16., 'spoon'))):
        P = [(.030, -.004, .0060), (-.020, -.004, .0040), (-.075, -.007, .0025), (-.088, -.0035, .0025), (-.088, .0035, .0025), (-.075, .007, .0025), (-.020, .004, .0040), (.030, .004, .0060)]
        tool = K.sweep(f'loop_{i}', K.smooth(P, 3), K.circle(.0013, 8), wire, (0, 0, 1))
        if shape == 'turner':
            K.join(tool, K.box('blade', (.028, -.0175, .0040), (.072, .0175, .0056), steel, .0006, 1))
        elif shape == 'ladle':
            K.join(tool, K.move(K.revolve('cup', [(0, 0), (.009, .0008), (.0155, .006), (.0175, .014), (.0163, .014), (.0145, .007), (.0085, .0024), (0, .0016)], steel, 32), (.044, 0, .0008)))
        else:
            K.join(tool, K.extrude('disc', [(.046+.022*c, .017*s) for c, s in K.circle(1., 32)], .0035, .0055, steel))
        parts.append(K.move(tool, (0, y, 0), (0, 0, a)))
    return parts


@K.model
def small_strainer(r=.0480, height=.0300):
    """Small round steel bowl with a wide rim and two wire ears, as it stands in the big pan. Stands on z = 0."""
    steel, wire = K.material('folding_chair_pot_steel', (.60, .60, .59), .24, .92), K.material('folding_chair_pot_wire', (.70, .70, .69), .2, .95)
    h = height
    ob = K.revolve('strainer', [(0, 0), (.0190, 0), (.0215, .0020), (.0340, .0150), (r-.0070, h-.0020), (r, h-.0010), (r, h), (r-.0080, h), (.0325, .0160), (.0200, .0038), (0, .0020)], steel, 64)
    for i, s in enumerate((1, -1)):
        x = s*(r-.0014)
        K.join(ob, K.sweep(f'ear_{i}', K.smooth([(x-s*.004, -.0140, h-.0008), (x+s*.0120, -.0130, h-.0008), (x+s*.0160, -.0060, h), (x+s*.0160, .0060, h), (x+s*.0120, .0130, h-.0008), (x-s*.004, .0140, h-.0008)], 3), K.circle(.0014, 8), wire, (0, 0, 1)))
    return [ob]
