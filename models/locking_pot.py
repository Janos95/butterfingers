"""The pot with a lid that two orange knobs on its handles lock (DROID IRIS+938130c4+2023-07-14), and what stood round it that day."""
from math import atan2, cos, degrees, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.doors import _cushion
from models.lab_tableware import Heap
from models.copper_pot_kitchen import copper_stove  # noqa: F401  (its textures)
from models.stove_and_spoon import round_stove
from models.pot_and_towels import _black, _towel

AXIS, SEAT = .1450, .1326                                # the knobs' axes from the pot's, the lower face of a knob


def _knob(name, big=.0330, small=.0240, wide=.0165, waist=.0135, high=.0130):
    """One orange knob round its own axis: half a disc of `big` to -y, a smaller half to +y, and between them a rib along x that the jaws hold; it is as wide as the screw's seat
    in the middle and at its ends, narrower between. Points about every 4 mm on the rib's sides."""
    orange, steel = K.material('locking_pot_knob_orange', (.93, .45, .30), .5), K.material('locking_pot_screw', (.42, .42, .44), .22, .9)
    a = [-pi+pi*i/36 for i in range(37)]
    line = [(big*cos(t), big*sin(t)) for t in a]+[(small*cos(t), small*sin(t)) for t in [pi*i/28 for i in range(29)]]
    disc = K.extrude(name, line, 0, .0060, orange, .0010, 2)
    xs = np.linspace(-big+.0010, big-.0010, 17)
    half = [wide/2-(wide-waist)/2*np.exp(-((abs(x)-.0165)/.0050)**2) for x in xs]
    side = [(x, -h) for x, h in zip(xs, half)]+[(x, h) for x, h in zip(xs[::-1], half[::-1])]
    loops = [[(x, y, z) for x, y in side] for z in (.0050, .0090, .0130, .0060+high-.0012)]+[[(x*.985, y*.88, .0060+high) for x, y in side]]
    knob = K.join(disc, K.loft('rib', loops, orange))
    knob = K.join(knob, K.revolve('screw', [(0, .0060+high-.001), (.0058, .0060+high-.001), (.0058, .0060+high+.0002),
            (.0040, .0060+high+.0010), (0, .0060+high+.0012)], steel, 24))
    knob.name = name
    return knob


@K.model
def lock_pot(r=.1110, foot=.1070, height=.1239, wall=.0026, near=0., stop=(-15., 75.), bow_at=0.):
    """The dark blue pot of birch_flat.copper_pot as it is with its lid on: glass lid with a steel bow along x, black round handles at +x and -x, and on each an orange knob that turns about an upright
    axis and holds the lid down. Lid and pot are one piece. Joints knob_far (+x) and knob_near (-x): 0 is locked, the rib along the pot's radius; far opens to +, near to -.
    near: where the near one starts, degrees; stop: how far they go, degrees, for the far one.
    bow_at: how far the lid's bow stands turned from the line through the knobs, degrees."""
    blue, copper = K.material('pot_blue', (.155, .165, .215), .45), K.material('pot_copper', (.72, .42, .12), .28, .35)
    black = K.material('pot_ear', (.02, .02, .022), .5)
    n = 80

    def ring(q, z, out=0.):
        return [((q+out*max(np.exp(-((a-t+pi) % (2*pi)-pi)**2/.045) for t in (1.39, -1.81)))*cos(a),
                 (q+out*max(np.exp(-((a-t+pi) % (2*pi)-pi)**2/.045) for t in (1.39, -1.81)))*sin(a),
                 z) for a in 2*pi*np.arange(n)/n]
    h, i = height, wall
    loops = [ring(.060, 0), ring(foot-.012, 0), ring(foot-.003, .003), ring(foot, .011), ring(foot+.6*(r-foot), .055),
             ring(r-.0006, h-.032), ring(r-.0004, h-.018, .002), ring(r, h-.006, .0065), ring(r, h, .0085)]
    loops += [ring(r-i, h, .0085), ring(r-i-.0002, h-.007, .0062), ring(r-i-.0004, h-.018, .002), ring(r-i-.0006, h-.032),
              ring(foot+.6*(r-foot)-i, .055), ring(foot-i, .014), ring(foot-i-.005, .0055), ring(foot-i-.014, .0036),
              ring(.060, .0036)]
    pot = K.loft('pot', loops, blue)
    K.paint(pot, copper, lambda c, m: c.z > .003 and (c.x*m.x+c.y*m.y < -.02 or m.z > .5 and c.z < h-.02))
    parts, bolt = [pot], K.material('locking_pot_bolt', (.72, .72, .70), .2, .95)
    for s in (1, -1):
        ear = K.revolve('ear',
                        [(0, .100), (.030, .100), (.0385, .105), (.0415, .113), (.0420, .1235), (.0405, .1300), (.0365, .1312), (.0350, .1300), (0, .1300)],
                        black, 48)
        ear = K.move(K.join(ear, K.box('arm', (-.050, -.018, .062), (-.020, .018, .108), black, .004, 2)), (AXIS, 0, 0))
        K.cut(ear, K.revolve('inside', [(0, .03), (r-.0006, .03), (r-.0006, .1200), (.1168, .1200), (.1168, .2), (0, .2)], black, n))
        ear = K.join(ear, K.move(K.move(K.revolve('bolt', [(0, 0), (.0050, 0), (.0045, .0022), (0, .0028)], bolt, 20), rot=(0, 90, 0)),
                                 (AXIS-.0202, 0, .076)))
        parts.append(K.move(ear, rot=(0, 0, 0 if s > 0 else 180)))
        parts[-1].name = f'ear_{"far" if s > 0 else "near"}'
    # The lid: a thin dome of glass in a steel band, a bow of flat steel along x.
    glass, steel = K.material('locking_pot_lid_glass', (.92, .93, .90), .05, clear=.92), K.material('lid_band', (.70, .69, .67), .2, .95)
    bright = K.material('lid_handle', (.76, .755, .74), .13, .95)
    R, dome, t, b = .1148, .0125, .0030, h+.0001
    up = lambda q: b+.0068+dome*(1-(q/(R-.006))**2)
    qs = [*np.linspace(.015, R-.012, 8), R-.0060]
    parts.append(K.revolve('lid_glass',
                           [(0, up(0)-t), *((q, up(q)-t) for q in qs), (R-.0060, up(R-.006)+.0004), *((q, up(q)) for q in qs[::-1][1:]), (0, up(0))],
                           glass, n))
    parts.append(K.revolve('lid_band', [(R-.0062, b), (R-.0014, b+.0003), (R, b+.0020), (R, b+.0062), (R-.0016, b+.0080), (R-.0062, b+.0082)], steel, n))
    f, wide, top = .0577, .0142, b+.0560
    z = up(f)
    u = [(f+.0085, z+.0012), (f, z+.0030), (f-.0085, z+.0062), (f-.0150, z+.0170), (f-.0230, top-.0125), (f-.0370, top-.0040)]
    path = K.smooth([(-y, 0, v) for y, v in u]+[(0, 0, top-.0021)]+[(y, 0, v) for y, v in u[::-1]], 5)
    bow = K.sweep('bow', path,
                  [(.5*wide*(1 if c > 0 else -1)*abs(c)**.35, .0021*(1 if s > 0 else -1)*abs(s)**.7) for c, s in K.circle(1., 20)],
                  bright, (0, 1, 0))
    for s in (1, -1):
        bow = K.join(bow, K.move(K.revolve('foot', [(0, -.0065), (.0052, -.0065), (.0052, .0052), (.0040, .0066), (0, .0070)], bright, 24), (s*f, 0, z)))
    parts.append(K.move(bow, rot=(0, 0, bow_at)) if bow_at else bow)
    far, close = _knob('knob_far'), _knob('knob_near')
    lo, hi = map(radians, stop)
    return parts+[far, close], dict(knob_far=K.hinged(far, (AXIS, 0, SEAT), (lo, hi), 0.),
                  knob_near=K.hinged(close, (-AXIS, 0, SEAT), (-hi, -lo), radians(near)))


@K.model
def deep_grey_bowl(r=.0785, foot=.045, height=.0735, wall=.0042):
    """Deep bowl of pale grey stoneware."""
    clay = K.material('locking_pot_stoneware', (.72, .71, .67), .3)
    i = wall
    line = [(0, .0030), (foot-.006, .0030), (foot-.004, 0), (foot, 0), (foot+.002, .003), (foot+.012, .010), (r-.012, .030),
            (r-.003, .052), (r, height-.002), (r-.0015, height), (r-i+.001, height), (r-i, height-.002), (r-.003-i, .052),
            (r-.013-i, .032), (foot+.008, .0125), (foot-.006, .0080), (0, .0075)]
    return [K.revolve('bowl', line, clay, 64)]


@K.model
def stove_side(big=(.1006, -.234), white=(.497, .144), steel=(.457, .033), holder=(.390, .254), towel=(), mid=(0, 0), th=.055, hood=0.):
    """round_stove without the lid on its back coil, the holder with the tools on the back left coil, and what stood on the stove on 14 July: a large white plastic bowl, a white tumbler and
    a steel one, a white towel. big, white, steel, holder: their places; towel: outline of its heap in the same frame. All of it fixed.
    hood: so much higher than there (measured in both room cameras of pot_to_empty_burner: 9 cm)."""
    parts = [p for p in round_stove() if p.name not in ('july_lid', 'july_grip')]
    for p in parts:
        if hood and p.name in ('hood', 'hood_lamp'):
            K.move(p, (0, 0, hood))
        if p.name.startswith(('july_holder', 'july_stick', 'july_fork', 'july_spatula', 'july_beater', 'july_scoop')):
            K.move(p, (holder[0]-.435, holder[1]-.048, .0062))
    top = -.0190+.0002
    snow, lilac = K.material('locking_pot_white_plastic', (.90, .90, .92), .35), K.material('locking_pot_tumbler', (.88, .88, .90), .3)
    black, metal = K.material('locking_pot_tumbler_lid', (.03, .03, .035), .35), K.material('steel_brushed', (.62, .61, .58), .32, .85)
    R, H = .151, .108
    bowl = K.revolve('locking_pot_big_bowl', [(0, 0), (.088, 0), (.096, .004), (R-.022, H-.016), (R-.006, H-.004),
            (R, H-.004), (R, H), (R-.012, H), (R-.028, H-.018), (.092, .0075), (0, .0060)], snow, 72)
    parts.append(K.move(bowl, (*big, -.0130+.0002)))
    pasta = K.material('locking_pot_pasta', (.035, .033, .035), .35)
    g = np.random.default_rng(3)
    for i in range(14):
        a, q = g.uniform(0, 2*pi), .060*g.random()**.5
        bit = K.move(K.revolve(f'locking_pot_pasta_{i}', [(0, -.012), (.0045, -.012), (.0045, .012), (0, .012)], pasta, 12), rot=(90, 0, 0))
        parts.append(K.move(K.move(bit, rot=(0, 0, float(g.uniform(0, 180)))), (big[0]+q*cos(a), big[1]+q*sin(a), -.0128+.0118+.0092*(i % 3))))
    parts += [K.move(K.revolve('locking_pot_white_tumbler',
                               [(0, 0), (.0310, 0), (.0330, .003), (.0355, .190), (.0355, .192), (0, .192)], lilac,
                               40), (*white, top)), K.move(K.revolve('locking_pot_white_tumbler_lid',
                               [(0, .1922), (.0340, .1922), (.0340, .216), (.029, .218), (.027, .210), (0, .210)], black,
                               40), (*white, top)),
              K.move(K.revolve('locking_pot_steel_tumbler',
                               [(0, 0), (.0300, 0), (.0320, .003), (.0385, .165), (.0385, .167), (0, .167)], metal,
                               40), (*steel, top)), K.move(K.revolve('locking_pot_steel_tumbler_lid',
                               [(0, .1672), (.0390, .1672), (.0390, .180), (.0345, .180), (.0330, .172), (0, .172)], black,
                               40), (*steel, top))]
    if towel:
        parts.append(K.move(Heap(towel, mid, th, 6, 6, 90).mesh('locking_pot_towel', K.material('locking_pot_towel', (.90, .90, .89), .95), 12), (0, 0, top)))
    return parts


@K.model
def grey_counter_things(noon=False):
    """What stood on the counters of the grey kitchen (cart_kitchen.grey_kitchen) on 9 June 2023 and stays there, in the arm's frame, z = 0 on the counter: two stacked trays, boxes, spray bottle,
    plate with mills and two jars, paper roll, clear plastic bowl and cover, map, glass, a towel with blue stripes; on the second counter bottles, coffee can, coffee maker, toaster, kettle.
    noon=True: as they stood at 12:48: towel, roll, plastic bowl and cover elsewhere."""
    white = K.material('locking_pot_things_white', (.86, .86, .84), .35)
    steel = K.material('locking_pot_things_steel', (.60, .59, .57), .22, .9)
    black = K.material('locking_pot_things_black', (.018, .018, .02), .35)
    clear, wood = K.material('locking_pot_things_clear', (.56, .57, .57), .10), K.material('locking_pot_tray', (.125, .120, .108), .6)
    inner = K.material('locking_pot_tray_in', (.20, .185, .155), .6)
    red, paper = K.material('locking_pot_things_red', (.70, .05, .03), .4), K.material('locking_pot_paper', (.88, .88, .87), .9)
    card = K.material('locking_pot_card', (.80, .80, .78), .6)
    parts = _towel('locking_pot_blue_towel', [(.573, -.288), (.463, -.438), (.625, -.497), (.700, -.368)], -34.,
                   (.520, -.360), .087, .0140, (.13, .33, .66), 'locking_pot_towel_blue.jpg', 3)
    up = .0002
    if noon:                                                # folded back over itself: a lower piece and a flap on it
        parts = _towel('locking_pot_noon_towel',
                       [(.632, -.312), (.483, -.430), (.557, -.552), (.655, -.522), (.715, -.400)], -52., (.632, -.312),
                       .110, .0140, (.13, .33, .66), 'locking_pot_towel_noon.jpg', 3)
        parts += [K.move(p, (0, 0, .0143)) for p in _towel('locking_pot_noon_flap',
                         [(.640, -.322), (.612, -.372), (.640, -.500), (.705, -.500), (.716, -.402)], -40., (.640, -.322),
                         .5, .0080, (.13, .33, .66), 'locking_pot_towel_flap.jpg', 2)]

    def put(ob, x, y, z=0., yaw=0.):
        parts.append(K.move(ob, (x, y, z+up), (0, 0, yaw)))
    for i, z in enumerate((0, .0452)):                      # its long side runs from (.838, .59) to (.905, .245)
        tray = K.box(f'tray_{i}', (0, -.352, 0), (.235, 0, .045 if i == 0 else .050), wood, .002, 1)
        K.cut(tray, K.box(f'tray_in_{i}', (.010, -.342, .008), (.225, -.010, .1), inner))
        put(tray, .838, .592, z, 11.)
    kit = K.box('aid_kit', (-.022, -.095, 0), (.022, .095, .124), white, .010, 2)
    put(kit, 1.150, .150, 0, 8)
    for i, (y0, y1, z0, z1) in enumerate(((.040, .072, .072, .082), (.051, .061, .061, .093), (-.075, .025, .080, .092), (-.075, .030, .062, .070))):
        put(K.box(f'aid_print_{i}', (-.0226, y0, z0), (-.0221, y1, z1), red), 1.150, .150, 0, 8)
    salt = K.box('salt_box', (-.028, -.050, 0), (.028, .050, .163), card, .002, 1)
    put(salt, 1.180, -.002, 0, 5)
    put(K.box('salt_low', (-.0286, -.047, .003), (-.0281, .047, .040), K.material('locking_pot_things_blue', (.03, .10, .42), .35)), 1.180, -.002, 0, 5)
    put(K.revolve('beaker', [(0, 0), (.030, 0), (.038, .098), (.0360, .098), (.029, .004), (0, .004)], clear, 40), 1.082, .010)
    b = K.revolve('spray', [(0, 0), (.042, 0), (.045, .004), (.045, .095), (.036, .130), (.016, .160), (0, .160)],
                  K.material('locking_pot_bottle', (.62, .66, .70), .3), 40)
    K.paint(b, K.material('locking_pot_label', (.10, .16, .22), .5), lambda c, n: .025 < c.z < .088 and n.x < -.1)
    put(b, 1.200, -.112)
    put(K.revolve('spray_neck', [(0, .1602), (.022, .1602), (.020, .172), (.012, .182), (.010, .262), (0, .262)], black, 24), 1.200, -.112)
    put(K.move(K.box('spray_head', (-.060, -.013, .2625), (.035, .013, .300), black, .010, 2), rot=(0, 0, 115)), 1.200, -.112)
    h = .018
    put(K.revolve('plate', [(0, .0015), (.0600, .0015), (.0620, 0), (.0670, 0), (.0820, h*.55), (.1090, h-.002),
                            (.110, h-.001), (.1085, h), (.0810, h*.72), (.0660, .0060),
                            (0, .0060)], white, 72), 1.090, -.340)
    for i, (x, y) in enumerate(((1.128, -.292), (1.142, -.352))):
        put(K.revolve(f'mill_{i}', [(0, 0), (.0225, 0), (.0235, .002), (.0215, .055), (.0205, .057), (.0215, .059),
                                    (.0205, .185), (.0190, .197), (.0120, .203), (0, .204)], steel, 36), x, y, .0062)
        K.paint(parts[-1], black, lambda c, n: .012 < c.z < .050)
    for i, (x, y, m) in enumerate(((1.062, -.318, K.material('locking_pot_things_blue', (.03, .10, .42), .35)), (1.068, -.372, black))):
        put(K.revolve(f'jar_{i}', [(0, 0), (.017, 0), (.018, .002), (.018, .040), (0, .040)], m, 28), x, y, .0062)
        put(K.revolve(f'jar_lid_{i}', [(0, .0402), (.0185, .0402), (.0185, .050), (0, .050)], white, 28), x, y, .0062)
    roll = K.revolve('roll', [(0, -.129), (.0190, -.129), (.0560, -.129), (.0570, -.128), (.0570, .128), (.0560, .129), (.0190, .129), (0, .129)], paper, 56)
    K.paint(roll, black, lambda c, n: abs(c.z) > .1285 and c.x**2+c.y**2 < .019**2)
    put(K.move(roll, rot=(90, 0, 0)), *((.985, -.228, .0570, -52.) if noon else (.995, -.2650, .0570, -17.)))
    put(K.revolve('clear_bowl', [(0, .0020), (.096, .0020), (.098, 0), (.104, 0), (.112, .006), (.120, .048), (.128, .050),
                                 (.128, .053), (.1175, .053), (.1090, .010), (.100, .0050),
                                 (0, .0050)], clear, 72), *((.938, -.053) if noon else (.930, .064)))
    put(K.revolve('clear_cover', [(0, .066), (.070, .066), (.104, .060), (.122, .044), (.129, .006), (.143, .003),
                                  (.143, 0), (.146, 0), (.146, .006), (.132, .009), (.125, .047), (.106, .064),
                                  (.071, .070), (0, .070)], clear, 80), *((.867, -.432) if noon else (.885, -.505)))
    put(K.revolve('glass', [(0, 0), (.028, 0), (.036, .095), (.0340, .095), (.0265, .006), (0, .006)], clear, 36), 1.212, -.500)
    put(K.box('map', (-.100, -.215, 0), (.100, .215, .012), K.material('locking_pot_map', (.74, .70, .55), .9), .003, 1), 1.160, -.800, 0, 10)
    put(K.box('map_print', (-.060, -.150, .0122), (.055, .150, .0128), K.material('locking_pot_map_print', (.78, .52, .06), .9)), 1.160, -.800, 0, 10)
    for i, (x, y) in enumerate(((1.230, -1.090), (1.130, -1.110))):
        put(K.revolve(f'wine_{i}', [(0, 0), (.037, 0), (.038, .003), (.038, .180), (.030, .205), (.015, .225), (.0145, .290), (0, .290)], black, 32), x, y)
        put(K.revolve(f'wine_label_{i}', [(.0382, .045), (.0386, .045), (.0386, .125), (.0382, .125)], white, 32), x, y)
    put(K.box('coffee_can', (-.085, -.080, 0), (.085, .080, .290), black, .015, 3), .965, -1.275, 0, 10)
    pot = K.material('locking_pot_moka', (.62, .06, .02), .25)
    put(K.revolve('moka',
                  [(0, 0), (.044, 0), (.046, .003), (.036, .062), (.036, .070), (.048, .140), (.046, .146), (.012, .158), (.010, .172), (0, .173)],
                  pot, 10), .745, -1.370)
    K.paint(parts[-1], black, lambda c, n: c.z < .050)
    put(K.sweep('moka_ear', K.smooth([(.040, 0, .135), (.074, 0, .140), (.082, 0, .120), (.076, 0, .070)], 5),
                K.rounded_rect((-.008, -.005), (.008, .005), .003, 3), black, (0, 1, 0)), .745, -1.370, 0, 20)
    put(K.box('coffee_pack', (-.042, -.028, 0), (.042, .028, .115), K.material('locking_pot_pack', (.03, .13, .07), .4), .006, 2), .600, -1.330, 0, 10)
    put(K.box('toaster', (-.150, -.090, .010), (.150, .090, .180), steel, .025, 4), .110, -1.450, 0, 6)
    for i, x in enumerate((-.100, .040)):
        put(K.box(f'toaster_front_{i}', (x, .0898, .045), (x+.060, .0915, .150), black, .001, 1), .110, -1.450, 0, 6)
    put(K.revolve('kettle', [(0, 0), (.078, 0), (.080, .004), (.066, .190), (.060, .205), (.014, .212), (.012, .226), (0, .227)], steel, 48), -.080, -1.110)
    return parts


@K.model
def red_towel(noon=False):
    """Folded white towel with two red stripes, two layers, flat on the counter, in the arm's frame. noon: where it lay at 12:48, beside the trays."""
    if noon:
        return _towel('red_towel', [(.478, .610), (.481, .411), (.766, .441), (.826, .585)], 6., (.480, .510), .060, .0045,
                      (.70, .12, .13), 'locking_pot_towel_red.jpg')
    return _towel('red_towel', [(.390, .490), (.435, .301), (.756, .362), (.722, .566)], 11.5, (.412, .395), .080, .0045,
                  (.70, .12, .13), 'locking_pot_towel_red.jpg')


@K.model
def rim_pot(r=.1222, height=.1005, wall=.0030):
    """mila.black_pot, 5 mm lower as measured on 9 June, with mesh points every 4 to 5 mm on both faces of its upper wall, where jaws pinch it."""
    coat, inside = K.material('cart_pot_out', (.035, .035, .037), .42), K.material('cart_pot_in', (.022, .022, .023), .36)
    lip, steel = K.material('cart_pot_lip', (.74, .74, .73), .22, .9), K.material('cart_pot_stub', (.72, .72, .71), .2, .95)
    black = _black()
    q, h = r-wall, height
    out = [(0, 0), (.035, 0), (.070, 0), (.1010, 0), (.1085, .0016), (.1150, .0075), (.1185, .0170),
           (.1200, .0300)]+[(.1200+(r-.1200)*t, .0300+(h-.0318)*t) for t in (.2, .4, .5, .56, .62, .68, .74, .80, .86, .92, 1.)]
    top = [(r-.0004, h-.0006), (r-.0012, h), (q+.0010, h), (q+.0002, h-.0006)]
    inn = [(q-(q-.1168)*t, h-.0018-(h-.0318)*t) for t in (0, .08, .14, .20, .26, .32, .38, .44, .50, .6, .8, 1.)]+[(.1155, .0190),
            (.1115, .0100), (.1050, .0058), (.0980, .0045), (.070, .0045), (.035, .0045), (0, .0045)]
    pot = K.revolve('pot', out+top+inn, coat, 168)
    K.paint(pot, inside, lambda c, n: (c.x*n.x+c.y*n.y < 0 or n.z > .5) and c.z > .003)
    K.paint(pot, lip, lambda c, n: c.z > h-.0019)
    for s in (1, -1):                                    # drawn at +x, then turned; the loop rises by 9 degrees
        z = h-.0265
        stub = K.move(K.sweep('stub', [(r-.0045, 0, 0), (r+.0030, 0, 0), (r+.0200, 0, 0)],
                              K.rounded_rect((-.0145, -.0060), (.0145, .0060), .0045, 4), steel, (0, 1, 0)), (0, 0, z))
        ring = [(.0002, -.012), (.0002, .012)]+[tuple(p) for p in K.smooth([(.0060, .0330), (.0180, .0440), (.0340, .0420),
                (.0480, .0290), (.0560, 0), (.0480, -.0290), (.0340, -.0420), (.0180, -.0440), (.0060, -.0330)], 5)]
        loop = K.extrude('loop', ring[::-1], -.0068, .0068, black, .0045, 3)
        hole = K.extrude('hole', K.oval(.0325, 0, .0125, .0255, .0255, 2.4, 40), -.02, .02, black)
        K.cut(loop, hole)
        K.move(loop, (r+.0180, 0, z+.0010), (0, -9, 0))
        pot = K.join(pot, K.move(stub, rot=(0, 0, 0 if s > 0 else 180)))
        pot = K.join(pot, K.move(loop, rot=(0, 0, 0 if s > 0 else 180)))
    pot.name = 'pot'
    return [pot]


# ---- the living room of DROID TRI+52ca9b6a+2023-10-18: models in the sofa's frame (yaw -32 degrees to the arm's): x along its arm from the front to the window wall at 1.48, y across it to the fireplace, z as the arm's

GROUND = -.80


def _brick(path):
    """Brick wall painted white, one metre square."""
    n = 1024
    y, x = np.mgrid[0:n, 0:n]/n
    row = np.floor(y*14)
    a, b = (x*4.67+.5*(row % 2)) % 1, (y*14) % 1
    gap = (a < .035) | (b < .11)
    tone = T._noise(n, n, (14, 5), 3)*.10+T._noise(n, n, (90, 90), 2)*.06
    return T._save(path, (np.array([.80, .81, .80])*(.92+tone)[..., None])*np.where(gap, .80, 1.)[..., None])


def _venetian(path):
    """Slatted blind before a bright window, one metre square, 34 slats."""
    n = 1700
    y = (np.arange(n)+.5)/n*34 % 1
    f = np.where(y < .22, .45, .72+.20*np.sin(np.pi*(y-.22)/.78))
    return T._save(path, np.broadcast_to(f[:, None, None], (n, 64, 3))*np.array([.90, .98, .97]))


def _chenille(path):
    """The sofa's brown-grey woven cloth, 25 cm square."""
    n = 768
    f, g = T._noise(n, n, (110, 60), 2), T._noise(n, n, (5, 5), 4)
    return T._save(path, T._mix([.39, .365, .295], [.58, .55, .455], np.clip(.65*f+.35*g, 0, 1)))


def _veneer(path, k=1.):
    """Dark red-brown veneer, grain along u."""
    n = 1024
    f, g = T._noise(n, n, (150, 4), 4), T._noise(n, n, (6, 3), 3)
    return T._save(path, k*T._mix([.23, .105, .055], [.41, .205, .11], np.clip(.6*f+.4*g, 0, 1)))


def _glass_window(name, x, y0, y1, z0, z1, day, sill=True, near=-1, lift=.10):
    """A window with a blind on the wall x = const: near is the side of the room. Frame, blind, bright gap under the blind."""
    trim = K.material('locking_pot_trim', (.86, .86, .87), .45)
    blind = K.material('locking_pot_blind', rough=.6, image=_venetian(K.TEX/'locking_pot_blind.jpg'), emit=.25*day)
    sky = K.material('locking_pot_sky', (.93, .97, 1.), .3, emit=1.6*day)
    a, b = sorted((x+near*.0002, x+near*.012))
    parts = [K.box(f'{name}_sky', (a, y0, z0), (b, y1, z0+lift-.0002), sky), K.box(f'{name}_blind', (a, y0, z0+lift), (b, y1, z1), blind)]
    for o in parts[1:]:
        K.box_uv(o, 1.)
    c, d = sorted((x+near*.0002, x+near*.030))
    parts += [K.box(f'{name}_jamb_{i}', (c, u, z0), (d, w, z1), trim, .004, 1) for i, (u, w) in enumerate(((y0-.09, y0-.0002), (y1+.0002, y1+.09)))]
    if sill:
        e, f = sorted((x+near*.0002, x+near*.072))
        parts.append(K.box(f'{name}_sill', (e, y0-.13, z0-.035), (f, y1+.13, z0-.0002), trim, .005, 2))
    return parts


@K.model
def round_living_room(day=1.8, light=30., h=1.55, later=False):
    """Room round the sofa: window wall with two blinds at x = 1.48, white brick chimney with a black fireplace and two small windows at y = 2.05, grey walls, a pale carpet; before the chimney an easy chair, in
    the corner an eight-sided marble table with a crystal lamp and a square one. later: the easy chair as it stood at 13.48, turned to the arm, its footstool apart."""
    g, X, Y = GROUND, 1.48, 2.05
    wall, trim = K.material('locking_pot_wall', (.62, .61, .60), .9), K.material('locking_pot_trim', (.86, .86, .87), .45)
    carpet = K.material('locking_pot_carpet', (.52, .47, .40), .97)
    brick = K.material('locking_pot_brick', rough=.7, image=_brick(K.TEX/'locking_pot_brick.jpg'))
    black, brass = K.material('locking_pot_black', (.015, .015, .016), .5), K.material('locking_pot_brass', (.55, .40, .16), .3, .9)
    lamp = K.material('locking_pot_lamp', (1., .97, .92), .5, emit=light)
    x0, y0 = -2.6, -2.9
    parts = [K.box('floor', (x0-.1, y0-.1, g-.1), (X+.1, Y+.1, g), carpet),
             K.box('wall_window', (X, y0-.1, g+.0002), (X+.1, Y+.1, h), wall),
             K.box('wall_fire', (x0-.1, Y, g+.0002), (X-.0002, Y+.1, h), wall),
             K.box('wall_near', (x0-.1, y0-.1, g+.0002), (x0, Y-.0002, h), wall),
             K.box('wall_side', (x0+.0002, y0-.1, g+.0002), (X-.0002, y0, h), wall),
             K.box('ceiling', (x0-.1, y0-.1, h+.0002), (X+.1, Y+.1, h+.1), trim)]
    parts += _glass_window('win_a', X, .643, 1.193, -.215, 1.30, day)+_glass_window('win_b', X, -2.26, .478-.1, -.215, 1.30, 1.6*day, lift=.55)
    # the chimney: bricks round a black opening, a shelf either side, small windows over it, glass cupboards below
    c = .10
    flue = K.box('flue', (-1.10, Y-c, g+.0004), (.29, Y-.0002, h-.0002), brick)
    K.cut(flue, K.box('hearth', (-.85, Y-c-.1, g-.1), (.02, Y-.02, -.085), black))
    K.box_uv(flue, 1.)
    parts += [flue, K.box('screen', (-.83, Y-c-.040, g+.0004), (.0, Y-c-.030, -.12), black, .002, 1)]
    for i, x in enumerate((-.80, -.55, -.30, -.06)):
        parts.append(K.box(f'screen_rod_{i}', (x, Y-c-.0475, g+.0004), (x+.008, Y-c-.0402, -.115), brass, .002, 1))
    for i in range(3):
        m, r = (-.671, -.421, -.176)[i], (.121, .121, .116)[i]
        arc = [(m+r*cos(t), Y-c-.044, -.115+.055*sin(t)) for t in np.linspace(0, pi, 15)]
        parts.append(K.sweep(f'screen_arc_{i}', arc, K.circle(.0035, 8), brass, (0, 1, 0)))
    for i, (a, b) in enumerate(((-2.05, -1.1002), (.2902, X-.031))):
        parts += [K.box(f'mantel_{i}', (a, Y-c-.02, .36), (b, Y-.0002, .435), trim, .006, 2),
                  K.box(f'case_{i}', (a, Y-c+.02, g+.0004), (b, Y-.0002, .3598), trim, .003, 1)]
        for k in range(2):
            u, w = a+.05+(b-a-.05)*k/2, a+(b-a-.05)*(k+1)/2
            parts.append(K.box(f'pane_{i}{k}', (u, Y-c+.0135, g+.12), (w, Y-c+.0196, .24), K.material('locking_pot_pane', (.36, .38, .37), .15), .002, 1))
            parts.append(K.box(f'board_{i}{k}', (u, Y-c+.0110, -.26), (w, Y-c+.0133, -.235), trim))
    parts += _turn(_glass_window('win_c', 0, .60, 1.13, .47, 1.30, .35*day, lift=.02),
                   Y)+_turn(_glass_window('win_d', 0, -1.83, -1.25, .47, 1.12, .20*day, lift=.02), Y)
    parts += [K.box('picture_frame', (-.86, Y-c-.022, .66), (-.10, Y-c-.0002, 1.28), K.material('locking_pot_gilt', (.42, .34, .18), .45, .4), .006, 2),
              K.box('picture', (-.80, Y-c-.0250, .72), (-.16, Y-c-.0222, 1.22), K.material('locking_pot_painting', (.27, .25, .17), .6), .001, 1)]
    # easy chair with oak sides before the chimney
    tan, oak = K.material('locking_pot_chair', (.42, .40, .33) if later else (.56, .50, .41), .95), K.material('locking_pot_oak', (.50, .27, .11), .45)
    if later:
        chair = [K.move(_cushion('chair_seat', (.50, .54, .17), tan, (0, 0, 0), (0, 0, 0)), (0, 0, -.44)),
                 K.move(_cushion('chair_back', (.52, .62, .13), tan, (0, 0, 0), (0, 0, 0)), (0, .355, -.095), (74, 0, 0)),
                 K.move(_cushion('chair_head', (.49, .20, .10), tan, (0, 0, 0), (0, 0, 0)), (0, .345, .085), (74, 0, 0)),
                 K.box('chair_foot', (-.25, -.20, g+.0004), (.25, .25, -.56), oak, .01, 2)]
        for i, x in enumerate((-.290, .262)):
            chair += [K.extrude(f'chair_side_{i}',
                                [(-.30, -.20), (.26, -.17), (.26, -.21), (-.18, -.245), (-.20, -.62), (-.25, -.62)][::-1],
                                x, x+.028, oak, .006, 2,
                                'yzx'), K.move(_cushion(f'chair_arm_{i}', (.08, .46, .09), tan, (0, 0, 0), (0, 0, 0)),
                                (x+.014, -.03, -.150))]
        stool = [_cushion('chair_stool', (.54, .46, .15), tan, (0, 0, -.49), (0, 0, 0)),
                 K.box('stool_foot', (-.16, -.14, g+.0004), (.16, .14, -.57), oak, .01, 2)]
        parts += [K.move(p, (-.04, 1.16, 0), (0, 0, -35.6)) for p in chair]+[K.move(p, (-.93, 1.10, 0), (0, 0, -40)) for p in stool]
    else:
        parts += [K.move(_cushion('chair_seat', (.56, .54, .17), tan, (0, 0, 0), (0, 0, 0)), (.12, 1.38, -.44), (0, 0, 12)),
                  K.move(_cushion('chair_back', (.56, .74, .16), tan, (0, 0, 0), (0, 0, 0)), (.235, 1.62, -.04), (72, 0, 12)),
                  K.move(_cushion('chair_stool', (.52, .42, .15), tan, (0, 0, 0), (0, 0, 0)), (-.36, 1.36, -.58), (0, 0, 12)),
                  K.box('stool_foot', (-.44, 1.29, g+.0004), (-.28, 1.43, -.659), black, .01, 2)]
        for i, x in enumerate((-.205, .420)):
            side = K.extrude(f'chair_side_{i}',
                             [(1.10, -.35), (1.62, -.30), (1.62, -.35), (1.18, -.40), (1.16, g+.0004), (1.12, g+.0004)][::-1],
                             x, x+.028, oak, .006, 2, 'yzx')
            parts.append(side)
    # corner table and lamps
    stone, dark = K.material('locking_pot_marble', rough=.18, image=T.marble(K.TEX/'marble.jpg')), K.material('locking_pot_cabinet', (.30, .16, .08), .45)
    line = [(.96, .925), (1.36, .925), (1.36, 1.55), (1.22, 1.68), (.80, 1.68), (.655, 1.53), (.655, 1.24), (.80, .985)]
    top = K.extrude('marble', line, -.240, -.212, stone, .006, 2)
    K.box_uv(top, 1.6)
    parts += [top, K.extrude('marble_foot', [(x*.88+.12, y*.88+.155) for x, y in line], g+.0004, -.2402, dark, .004, 1)]
    glass, shade = K.material('locking_pot_crystal', (.70, .74, .74), .08), K.material('locking_pot_shade', (.93, .92, .88), .9, emit=.10*day)
    foot = K.revolve('crystal_foot', [(0, 0), (.075, 0), (.085, .008), (.070, .024), (.040, .034), (.030, .050), (0, .050)], brass, 40)
    stem = K.revolve('crystal_stem', [(0, .0502), (.052, .0502), (.055, .070), (.040, .088), (.020, .100), (.030, .125),
            (.018, .150), (.026, .185), (.016, .220), (.024, .250), (.012, .285), (.012, .345), (0, .345)], glass, 24)
    bell = K.revolve('crystal_shade',
                     [(.245, .300), (.251, .300), (.205, .420), (.165, .600), (.156, .735), (.150, .735), (.159, .600), (.199, .420)],
                     shade, 48)
    parts += [K.move(p, (.785, 1.075, -.2118)) for p in (foot, stem, bell)]
    parts += [K.box('square_foot', (1.03, 1.20, -.2118), (1.18, 1.35, -.202), K.material('locking_pot_steel', (.40, .38, .35), .35, .8), .002, 1),
              K.box('square_pole', (1.098, 1.268, -.2018), (1.112, 1.282, .3598), K.material('locking_pot_chrome', (.7, .7, .69), .2, .95), .002, 1),
              K.box('square_shade', (.955, 1.125, .165), (1.255, 1.425, .455), shade, .004, 2)]
    parts += [K.box(f'ceiling_lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0002), lamp, .01, 1) for i, (x, y) in enumerate(((.1, .3), (-1.3, -.6)))]
    return K.cut_up(parts)


def _turn(parts, y):
    """What stands on the wall x = 0 facing -x, along y, put on the wall y = const facing -y, along x."""
    out = []
    for p in parts:
        for v in p.data.vertices:
            v.co.x, v.co.y = v.co.y, v.co.x+y-.0002
        p.data.flip_normals()
        out.append(p)
    return out


SOFA_ARM = [(.480, -.775), (.480, -.292), (.497, -.262), (.508, -.235), (.5125, -.205), (.510, -.178), (.500, -.148),
            (.482, -.124), (.462, -.1062), (.445, -.0992), (.420, -.1008), (.395, -.1024), (.370, -.1039), (.345, -.1055),
            (.318, -.1098), (.290, -.1190), (.262, -.1360), (.238, -.1600), (.220, -.1900), (.211, -.2250), (.213, -.2600),
            (.225, -.2950), (.232, -.340), (.232, -.775)]


@K.model
def brown_sofa(sag=.022, dip=.16, flat=False):
    """Brown-grey sofa: the arm that faces the camera has a rolled top, nearly flat along 10 cm (it falls 3.6 degrees to the seat), a piped front at x = .385; seat at z = -.37, cushions along the window wall, four pillows, a tennis ball and a phone.
    Firm: the real cloth gives way under a hand. dip: how far from its front the arm's top hangs down; flat: the top stays straight 5 cm further to the seat."""
    g = GROUND
    shape = [(.318, -.1072), (.300, -.1085), (.284, -.1150), (.262, -.1330)]
    shape = SOFA_ARM[:14]+shape+SOFA_ARM[17:] if flat else SOFA_ARM
    cloth, cord = K.material('brown_sofa', rough=.95, image=_chenille(K.TEX/'brown_sofa.jpg')), K.material('locking_pot_cord', (.34, .31, .25), .9)
    loops = []
    for x in (.3860, .3900, .42, .47, .53, .60, .67, .74, .81, .90, 1.0, 1.12, 1.26, 1.40):
        low = sag*max(0., 1-(x-.386)/dip)**1.6
        k = (x-.3860)/.004 if x < .39 else 1.
        loops.append([(x, .36+(y-.36)*(.985+.015*min(k, 1.)), z-low*max(0., min(1., (z+.32)/.15))-(.004*(1-min(k, 1.)) if z > -.5 else 0)) for y, z in shape])
    arm = K.loft('sofa_arm', loops, cloth)
    pipe = [(.3835, .36+(y-.36)*.985, z-sag*max(0., min(1., (z+.32)/.15))-.004) for y, z in shape[1:-1]]
    parts = [arm, K.sweep('sofa_piping', K.smooth(pipe, 2), K.circle(.0032, 8), cord, (1, 0, 0))]
    far = K.box('sofa_far_arm', (.386, -2.02, g+.025), (1.40, -1.72, -.11), cloth, .07, 4)
    parts += [far, K.box('sofa_base', (.41, -1.7198, g+.05), (1.40, .2308, -.5002), cloth, .02, 2),
              K.box('sofa_frame', (1.24, -1.7198, -.5), (1.400, .2090, -.02), cloth, .05, 3)]
    for i, (a, b) in enumerate(((-.300, .2085), (-.990, -.304), (-1.715, -.994))):
        parts.append(K.box(f'sofa_seat_{i}', (.385, a, -.500), (1.239, b, -.370), cloth, .028, 3))
    for i, (y, w) in enumerate(((.045, .76), (-.715, .72), (-1.40, .62))):
        cushion = K.move(_cushion(f'sofa_back_{i}', (.47, w, .23), cloth, (0, 0, 0), (0, 0, 0)), (1.135, y, -.120), (0, -78, 0))
        parts.append(cushion)
    for p in parts:
        if p.name != 'sofa_piping':
            K.box_uv(p, .25)
    navy, orange = K.material('locking_pot_navy', (.040, .042, .075), .9), K.material('locking_pot_pillow_orange', (.78, .27, .12), .9)
    yellow = K.material('locking_pot_pillow_yellow', (.72, .55, .06), .9)

    def pillow(name, size, mat, at, roll, lean, turn):
        parts.append(K.move(K.move(K.move(_cushion(name, size, mat, (0, 0, 0), (0, 0, 0)), rot=(0, 0, roll)), rot=(0, lean, 0)), at, (0, 0, turn)))
    pillow('pillow_navy', (.47, .50, .13), navy, (.660, -.500, -.190), 24, -48, 8)
    pillow('pillow_orange', (.42, .42, .11), orange, (.820, -.330, -.165), 30, -55, 4)
    pillow('pillow_yellow', (.42, .42, .11), yellow, (.830, -.960, -.200), 20, -50, -8)
    pillow('pillow_blue', (.40, .44, .14), navy, (.880, -1.440, -.190), 15, -55, 0)
    parts.append(K.move(K.revolve('ball', [(.033*sin(t), -.033*cos(t)) for t in np.linspace(0, pi, 21)],
                                  K.material('locking_pot_ball', (.72, .82, .10), .9), 32), (.8110, .1920-.0165, -.3365)))
    parts.append(K.move(K.box('phone', (-.026, -.063, 0), (.026, .063, .020), K.material('locking_pot_phone', (.03, .03, .032), .45), .005, 2),
                        (.808, .022, -.3697), (0, 0, -22)))
    return K.cut_up(parts, .3)


@K.model
def dark_side_table(along=.398, deep=.62, legs=False, high=-GROUND-.244):
    """Side table of dark red-brown veneer, its top z = 0; origin at the corner beside the sofa's seat, x along the edge at the sofa's arm, y away from the sofa under the arm's bench. A drawer front under the top, closed sides; legs: open below a rail of 10 cm, on four turned legs. high: its height."""
    wood = K.material('locking_pot_veneer_dark', rough=.35,
                      image=_veneer(K.TEX/'locking_pot_veneer_dark.jpg', .60)) if legs else K.material('locking_pot_veneer',
                      rough=.35, image=_veneer(K.TEX/'locking_pot_veneer.jpg'))
    g = -high
    if legs:
        turned = [(0, g+.0002), (.012, g+.0002), (.015, g+.02), (.013, g+.05), (.022, g+.24), (.024, g+.36), (.016, g+.385),
                  (.025, g+.40), (.025, g+.41), (.017, g+.425), (0, g+.425)]
        parts = [K.box('table_top', (0, 0, -.018), (along, deep, 0), wood, .003, 2),
                 K.box('table_rail', (.012, .012, -.118), (along-.012, deep-.012, -.0182), wood, .002, 1)]
        for i, (x, y) in enumerate(((.040, .040), (along-.040, .040), (.040, deep-.040), (along-.040, deep-.040))):
            parts += [K.move(K.revolve(f'table_leg_{i}', turned, wood, 24), (x, y, 0)),
                      K.box(f'table_post_{i}', (x-.024, y-.024, g+.4252), (x+.024, y+.024, -.1182), wood, .002, 1)]
    else:
        parts = [K.box('table_top', (0, 0, -.026), (along, deep, 0), wood, .003, 2),
                 K.box('table_body', (.012, .012, g+.05), (along-.012, deep-.012, -.0262), wood, .003, 1),
                 K.box('table_foot', (.03, .03, g+.0002), (along-.03, deep-.03, g+.0498), wood, .002, 1)]
    for p in parts:
        K.box_uv(p, .7)
        for d in p.data.uv_layers['UVMap'].data:
            d.uv = d.uv[1], d.uv[0]
    return parts


def _ac_vent(parts, w, dark, grey):
    """The outlet of the air conditioner, open: a hole in the front with a post, two flat slats and upright fins, and below it the window of the water tank."""
    a, b, lo, hi = .052, w-.052, -.206, -.084
    front, vent = parts[0], next(p for p in parts if p.name == 'ac_vent')
    for p in (front, vent):
        K.cut(p, K.box('hole', (-.02, a, lo), (.085, b, hi), dark))
    parts += [K.box('ac_post', (.004, w/2-.008, lo+.0004), (.020, w/2+.008, hi-.0004), grey, .001, 1)]
    for i, z in enumerate((lo+.030, lo+.074)):
        for j, (u, v) in enumerate(((a+.0006, w/2-.0084), (w/2+.0084, b-.0006))):
            parts.append(K.move(K.box(f'ac_slat_{i}{j}', (-.020, u, -.0015), (.020, v, .0015), grey, .0005, 1), (.026, 0, z), (0, 22, 0)))
    n = int((b-a)/.036)
    parts += [K.box(f'ac_fin_{i}', (.056, y-.0010, lo+.0004), (.080, y+.0010, hi-.0004), grey) for i, y in enumerate(np.linspace(a+.02, b-.02, n))]
    window = K.extrude('ac_tank', K.oval(w-.108, -.360, .056, .086, .092, 2.4, 40), -.0022, -.0009,
                       K.material('locking_pot_ac_tank', (.045, .075, .115), .25), axes='yzx')
    return parts+[window]


@K.model
def air_conditioner(w=.357, vent=False):
    """Portable air conditioner on the floor: origin at the upper corner of its front beside the sofa's arm, z = 0 the front's upper edge, y along its front, x to its back. White front part, grey back part. w: its width; vent: the flap of the outlet stands open and shows the slats."""
    g, k = GROUND, w/.357
    white, grey = K.material('locking_pot_ac_white', (.80, .81, .81), .35), K.material('locking_pot_ac_grey', (.42, .44, .46), .5)
    line, dark = K.material('locking_pot_ac_line', (.52, .53, .54), .5), K.material('locking_pot_ac_screen', (.03, .035, .035), .2)
    panel, key = K.material('ac_panel', (.70, .71, .71), .4), K.material('locking_pot_ac_key', (.88, .88, .88), .3)
    front = K.extrude('ac_front', [(0, g+.03), (.112, g+.03), (.112, .008), (.100, .0180), (.012, .0020), (0, -.008)], 0, w, white, .008, 3, 'xzy')
    parts = [front, K.box('ac_foot', (.02, .03, g+.0002), (.33, w-.03, g+.0298), dark, .003, 1)]
    back = K.extrude('ac_back', [(.1122, g+.03), (.350, g+.03), (.350, -.300), (.300, -.040), (.1122, -.012)], .020, w-.020, grey, .010, 3, 'xzy')
    parts += [back, K.box('ac_slot', (-.0008, .030, -.560), (-.0002, w-.030, -.268), panel),
              K.box('ac_vent', (-.0012, .034, -.230), (-.0002, w-.034, -.058), panel, .0004, 1)]
    if vent:
        parts = _ac_vent(parts, w, dark, grey)
    parts += [K.box(f'ac_groove_{i}', (-.0014, .020, z), (-.0002, w-.020, z+.006), line) for i, z in enumerate((-.244, -.046, -.580))]
    slope = -degrees(atan2(.016, .088))
    top = [K.box('ac_panel', (-.026, .035, .0002), (.026, w-.035, .0010), panel, .0003, 1), K.box('ac_screen',
                 (-.017, .150*k, .0011), (.012, .207*k, .0018),
                 K.material('locking_pot_ac_lit', (.05, .20, .80), .3, emit=1.) if vent else dark, .0003, 1)]
    top += [K.move(K.revolve(f'ac_key_{i}', [(0, .0011), (.0075, .0011), (.0070, .0032), (0, .0036)], key, 20),
                   (0, y*k, 0)) for i, y in enumerate((.052, .080, .108, .132, .228, .254, .280, .306))]
    parts += [K.move(p, (.056, 0, .0102), (0, slope, 0)) for p in top]
    return parts


@K.model
def ac_hose():
    """The air conditioner's grey corrugated hose from its back over the corner table to the window, in the sofa's frame."""
    grey, dark = K.material('locking_pot_hose', (.46, .47, .49), .55), K.material('locking_pot_hose_end', (.30, .31, .33), .5)
    line = [np.array(p) for p in K.smooth([(.688, .884, -.235), (.765, .832, -.232), (.890, .800, -.190),
            (1.03, .815, -.130), (1.17, .865, -.090), (1.29, .925, -.112), (1.395, .985, -.155)], 28)]
    loops = []
    for i, p in enumerate(line):
        d = line[min(i+1, len(line)-1)]-line[max(i-1, 0)]
        d /= np.linalg.norm(d)
        a = np.cross((0, 0, 1.), d)
        a /= np.linalg.norm(a)
        b, r = np.cross(d, a), .0655 if i % 2 else .0605
        loops.append([tuple(p+r*(a*cos(t)+b*sin(t))) for t in (2*pi*k/28 for k in range(28))])
    return [K.loft('hose', loops, grey), K.box('hose_board', (1.4105, .66, -.2145), (1.435, 1.18, -.085), dark, .004, 1)]


@K.model
def locking_bench(ground=GROUND):
    """What the arm stands on in the living room: two aluminium profiles on a long bench of light wood with dark legs, z = 0 under the arm's foot."""
    alu = K.material('profile', (.70, .71, .72), .35, .7)
    wood = K.material('locking_pot_bench_wood', rough=.45, image=T.wood(K.TEX/'wood.jpg'))
    dark = K.material('stand_steel', (.05, .05, .055), .5)
    top = K.box('bench', (-.62, -.340, -.092), (.137, 1.15, -.0452), wood, .003, 2)
    K.box_uv(top, .9)
    for d in top.data.uv_layers['UVMap'].data:
        d.uv = d.uv[1], d.uv[0]
    parts = [top]
    for i, x in enumerate((-.190, .020)):
        for k in range(2):
            parts.append(K.box(f'rail_{i}{k}', (x+.0405*k, -.330, -.045), (x+.0405*k+.040, 1.0, -.0006), alu, .002, 1))
    parts.append(K.box('plate', (-.1088, -.12, -.020), (.0198, .12, -.0006), alu, .001, 1))
    parts += [K.box(f'bench_leg_{i}', (x, y, ground+.0004), (x+.07, y+.07, -.0922), dark, .003,
                    1) for i, (x, y) in enumerate(((-.58, -.30), (.055, -.30), (-.58, 1.04), (.055, 1.04)))]
    return K.cut_up(parts)


def _remote(name, L, ends, face, waist=0.):
    """A remote's body along x on z = 0, its keys upward. ends: (half width, thickness) at -x, in the middle, at +x. Points every 5 mm along the upright sides."""
    X = [-L, -L+.0012, -L+.0045, *np.linspace(-L+.0100, L-.0100, int(L/.0025)), L-.0045, L-.0012, L]
    loops = []
    for x in X:
        e = L-abs(x)
        d = .0040 if e < .0007 else .0013 if e < .0030 else 0.
        w, t = (float(np.interp(x, (-L, 0, L), [q[k] for q in ends])) for k in (0, 1))
        w, lo, hi = w-d-waist*cos(pi*x/(2*L)), d*.7, t-d*.7
        side = [(w-.0050, lo), (w-.0018, lo+.0016), (w-.0004, lo+.0050), (w, lo+(hi-lo)*.45), (w, lo+(hi-lo)*.65),
                (w, lo+(hi-lo)*.82), (w-.0008, hi-.0012), (w-.0026, hi)]
        loops.append([(x, y, z) for y, z in side+[(-y, z) for y, z in side[::-1]]])
    return K.loft(name, loops, face)


@K.model
def dark_grey_remote(length=.191):
    """Dark grey cable remote: number keys at the -x end, where it is widest and thickest, a silver square pad in the middle, small keys behind. z = 0 is its back."""
    body, key = K.material('locking_pot_remote_grey', (.135, .145, .150), .5), K.material('locking_pot_remote_key', (.30, .31, .325), .5)
    pad = K.material('locking_pot_remote_pad', (.78, .79, .80), .3, .3)
    L = length/2
    parts = [_remote('grey_remote', L, ((.0252, .0262), (.0245, .0240), (.0230, .0200)), body)]
    slope = lambda x: float(np.interp(x, (-L, 0, L), (.0262, .0240, .0200)))
    tilt = lambda x: degrees(atan2(.0022, L)) if x < 0 else degrees(atan2(.0040, L))

    def put(tag, x, y, a, b, mat, high=.0009):
        parts.append(K.move(K.box(tag, (-a, -b, .0002), (a, b, high), mat, .0002, 1), (x, y, slope(x)), (0, tilt(x), 0)))
    for i in range(4):
        for j in range(3):
            put(f'num_{i}{j}', -.0605+.0105*i, -.0135+.0135*j, .0040, .0050, key)
    for j in range(3):
        put(f'soft_{j}', -.0185, -.0140+.0140*j, .0026, .0058, key)
    put('pad', .0035, 0, .0140, .0150, pad, .0014)
    put('pad_mid', .0035, 0, .0052, .0052, K.material('locking_pot_remote_ok', (.60, .61, .62), .35, .3), .0019)
    for i in range(5):
        for j in range(3):
            put(f'play_{i}{j}', .0260+.0112*i, -.0130+.0130*j, .0036, .0046, key)
    return parts


@K.model
def blue_remote(length=.206):
    """Shiny black remote with rows of white keys and a blue field with a round white key in the middle. Along x, z = 0 is its back."""
    body, key = K.material('locking_pot_remote_black', (.018, .018, .020), .18), K.material('locking_pot_remote_white', (.74, .77, .82), .4)
    blue, ring = K.material('locking_pot_remote_blue', (.13, .22, .47), .35), K.material('locking_pot_remote_ring', (.27, .42, .72), .35)
    L, t = length/2, .0220
    parts = [_remote('blue_remote', L, ((.0235, t), (.0240, t), (.0235, t)), body, .0015)]
    parts += [K.box('field', (-.026, -.0185, t+.0002), (.026, .0185, t+.0007), blue, .0002, 1),
              K.revolve('ring', [(0, t+.0008), (.0150, t+.0008), (.0145, t+.0016), (0, t+.0016)], ring, 32),
              K.revolve('ok', [(0, t+.0017), (.0062, t+.0017), (.0058, t+.0025), (0, t+.0026)], key, 24)]
    for s in (-1, 1):
        for i in range(5):
            for j in range(3):
                x, y = s*(.0335+.0118*i), -.0125+.0125*j
                parts.append(K.box(f'key_{(s+1)//2}{i}{j}', (x-.0030, y-.0040, t+.0002), (x+.0030, y+.0040, t+.0011), key, .0002, 1))
    return parts
