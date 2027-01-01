"""The gas-stove kitchen of DROID's WEIRD lab with two open drawers, a vitamin bottle and its lid (5a211037)."""
import numpy as np

from models import kit as K
from models.pot_and_towels import _towel_picture
from models.frying_pan_cart import _lump, frying_counter_things
from models.sponge_and_sink import sponge_stove_kitchen


def _rows(line, step=.005):
    """More points on the straight parts of a profile, for what the jaws touch."""
    out = [line[0]]
    for (r0, z0), (r1, z1) in zip(line, line[1:]):
        n = max(1, int(np.ceil(np.hypot(r1-r0, z1-z0)/step)))
        out += [(r0+(r1-r0)*k/n, z0+(z1-z0)*k/n) for k in range(1, n+1)]
    return out


@K.model
def vitamins_stove_kitchen(out=.25):
    """sponge_stove_kitchen with the two drawers right of the stove pulled out by `out`: a brown oven mitt in one, red measuring cups in the other. Nothing on it moves.
    Origin at counter height below the front left corner of the stove's panel, x to the right along the front, y to the wall, z up."""
    parts, _ = sponge_stove_kitchen('knob')
    parts = [p for p in parts if p.name not in ('cab_r', 'front_3', 'front_4', 'pull_3', 'pull_4')]
    wood, black, steel = K.material('sponge_wood'), K.material('sponge_black'), K.material('sponge_steel')
    white, red = K.material('vitamin_white', (.86, .86, .84), .5), K.material('vitamin_red', (.80, .055, .03), .35)
    W, front, back, g, right = .757, .0915, .700, -.914, 1.437
    parts += [K.box('cab_low', (W+.006, front+.020, g+.10), (right-.002, back-.001, -.1885), wood),
              K.box('cab_left', (W+.006, front+.020, -.1880), (W+.0115, back-.001, -.0385), wood),
              K.box('cab_mid', (1.0890, front+.020, -.1880), (1.0970, back-.001, -.0385), wood),
              K.box('cab_right', (1.4305, front+.020, -.1880), (right-.002, back-.001, -.0385), wood)]
    y = front-out
    for i, (a, b) in enumerate(((W+.012, 1.0885), (1.0975, 1.430))):
        parts += [K.box(f'face_{i}', (a, y, -.185), (b, y+.0185, -.045), wood, .0015, 1),
                  K.box(f'tray_{i}', (a+.010, y+.0190, -.176), (b-.010, front+.33, -.172), black),
                  K.box(f'side_a{i}', (a+.010, y+.0190, -.1715), (a+.020, front+.33, -.085), black),
                  K.box(f'side_b{i}', (b-.020, y+.0190, -.1715), (b-.010, front+.33, -.085), black)]
        x, z = (a+b)/2, -.115
        parts.append(K.sweep(f'grip_{i}',
                             [(x-.045, y+.001, z), (x-.045, y-.028, z), (x+.045, y-.028, z), (x+.045, y+.001, z)],
                             K.circle(.0045, 10), steel, up=(0, 0, 1)))
    brown, leaf = K.material('vitamin_brown', (.34, .16, .07), .9), K.material('vitamin_leaf', (.55, .74, .22), .9)
    mitt = K.smooth([(.800, -.100), (.900, -.125), (1.010, -.110), (1.045, -.040), (1.030, .040), (.960, .075),
                     (.900, .030), (.850, .060), (.805, .030)], 4, True)
    parts += [K.box('paper', (.785, -.135, -.1715), (1.055, .30, -.166), white), K.extrude('mitt', mitt, -.1655, -.140, brown, .008, 2)]
    parts += [K.move(K.extrude(f'leaf_{i}',
                               K.smooth([(.028*c, .024*s) for c, s in ((1, 0), (.6, .8), (-.3, 1), (-1, .3), (-.9, -.5), (-.2, -1), (.6, -.7))], 3, True),
                               -.1399, -.1385, leaf), (x, v, 0))
              for i, (x, v) in enumerate(((.850, -.075), (.930, -.085), (1.000, -.060), (.840, -.005), (.915, -.020), (.985, .010)))]
    for i, (x, v, r, h) in enumerate(((1.205, -.080, .042, .050), (1.190, .045, .036, .045))):
        parts.append(K.move(K.revolve(f'red_{i}', [(0, 0), (r*.9, 0), (r, h), (r-.002, h), (r*.9-.002, .002), (0, .002)], red, 32), (x, v, -.1712)))
    parts += [K.box('white_a', (1.255, -.100, -.1712), (1.285, .060, -.155), white, .004, 1),
              K.box('white_b', (1.330, -.110, -.1712), (1.400, .070, -.140), black, .01, 2)]
    lid, wicker = K.material('vitamin_pale', (.80, .80, .78), .4), K.material('vitamin_wicker', (.40, .22, .08), .8)
    parts += [K.box('tubs', (1.215, .36, .3306), (1.410, .60, .440), lid, .01, 2),
              K.move(K.revolve('basket', [(0, 0), (.055, 0), (.095, .055), (.090, .055), (.052, .004), (0, .004)], wicker, 32), (.965, .47, .3306))]
    return K.cut_up(parts)


@K.model
def vitamin_bottle(r=.0275, neck=.0215, height=.110):
    """White plastic tablet bottle without its lid: smooth neck, silver seal in the mouth, a label with a coloured band. z = 0 under the foot."""
    white = K.material('vitamin_bottle', (.90, .90, .89), .35)
    ob = K.revolve('bottle', _rows([(0, 0), (r-.003, 0), (r-.0005, .0015), (r, .004), (r, .080), (r-.001, .0865),
                                    (r-.0035, .0910), (neck+.0005, .0930), (neck, .0935), (neck, height-.0008),
                                    (neck-.0008, height), (0, height)]), white, 44)
    for i, (rgb, lo, hi) in enumerate((((.86, .20, .05), .0695, .0745), ((.93, .74, .10), .0645, .0695),
            ((.10, .48, .22), .0495, .0645), ((.08, .30, .66), .0395, .0495))):
        K.paint(ob, K.material(f'vitamin_band_{i}', rgb, .4), lambda c, n, lo=lo, hi=hi: lo < c.z < hi and np.hypot(c.x, c.y) > r*.98 and c.x < .010)
    K.paint(ob, K.material('vitamin_foil', (.62, .62, .60), .25, .8), lambda c, n: c.z > height-.0004 and np.hypot(c.x, c.y) < neck-.001)
    return [ob]


@K.model
def vitamin_lid(r=.0262, inner=.0243, height=.019, plate=.003):
    """The bottle's white lid, a hollow cap that lies loosely on the neck. z = 0 under its edge."""
    white = K.material('vitamin_lid', (.93, .93, .92), .4)
    return [K.revolve('lid', _rows([(0, height-plate), (inner, height-plate), (inner, 0), (r-.0006, 0), (r, .0006),
                                    (r, height-.0010), (r-.0010, height), (0, height)], .0045), white, 44)]


@K.model
def white_spray():
    """White cleaning bottle with a green trigger head. Origin under its foot, the nozzle towards +x."""
    white, green = K.material('vitamin_white', (.86, .86, .84), .5), K.material('vitamin_green', (.03, .50, .22), .4)
    loops = [[(a*np.cos(t)+d, b*np.sin(t), z) for t in np.linspace(0, 2*np.pi, 28, endpoint=False)] for a, b, z, d in
             ((.044, .026, .0005, 0), (.047, .028, .006, 0), (.046, .028, .070, 0), (.036, .025, .120, -.004),
              (.020, .018, .160, -.010), (.0135, .0135, .180, -.012), (.0135, .0135, .198, -.012))]
    return [K.loft('body', loops, white), K.box('head', (-.034, -.013, .1985), (.028, .013, .242), green, .006, 2),
            K.box('nozzle', (.0285, -.009, .215), (.047, .009, .238), white, .002, 1),
            K.box('trigger', (.012, -.006, .165), (.020, .006, .198), white, .002, 1)]


# ---- the grey kitchen of cart_kitchen again, five weeks later: two recordings on its counter, in the arm's frame of each, z = 0 on the counter
def _pick(put, names):
    return [p for p in put if p.name.startswith(names)]


@K.model
def vitamins_back():
    """What stands at the far end of grey_kitchen and on its second counter: wine, coffee machine, toaster (as in frying_counter_things), a red moka pot and a kettle. In the frame of frying_counter_things."""
    parts = _pick(frying_counter_things(), ('wine', 'coffee', 'toaster'))
    red, steel = K.material('mt_red', (.58, .03, .012), .2), K.material('mt_steel', (.60, .59, .57), .22, .9)
    black = K.material('mt_black', (.018, .018, .02), .35)
    parts += [K.move(K.revolve('moka',
                               [(0, 0), (.050, 0), (.050, .070), (.036, .090), (.050, .170), (.046, .178), (.010, .190), (.008, .205), (0, .205)],
                               red, 10), (.830, -1.420, .0002)),
              K.move(K.box('moka_ear', (.055, -.008, .080), (.085, .008, .165), black, .004, 1), (.830, -1.420, .0002)),
              K.move(K.revolve('kettle', [(0, 0), (.080, 0), (.082, .020), (.066, .190), (.050, .215), (0, .222)], steel, 48), (.470, -1.400, .0002)),
              K.move(K.sweep('kettle_ear',
                             K.smooth([(.074, 0, .040), (.125, 0, .060), (.125, 0, .170), (.050, 0, .205)], 5),
                             K.circle(.009, 10), black, (0, 1, 0)), (.470, -1.400, .0002), (0, 0, 40))]
    return parts


def _cans(at):
    out = []
    for i, ((x, y), rgb) in enumerate(zip(at, ((.03, .10, .42), (.02, .02, .022)))):
        body, cap = K.material(f'vitamin_can_{i}', rgb, .35), K.material('mt_white', (.86, .86, .84), .35)
        out += [K.move(K.revolve(f'can_{i}', [(0, 0), (.022, 0), (.022, .080), (0, .080)], body, 32), (x, y, 0)),
                K.move(K.revolve(f'cap_{i}', [(0, .0802), (.0215, .0802), (.0215, .087), (0, .087)], cap, 32), (x, y, 0))]
    return out


def _mill(name, x, y, z):
    ob = K.revolve(name,
                   [(0, 0), (.0275, 0), (.0275, .060), (.0265, .062), (.0265, .200), (.0240, .214), (.0100, .220), (0, .221)],
                   K.material('mt_steel', (.60, .59, .57), .22, .9), 36)
    K.paint(ob, K.material('vitamin_salt', (.62, .42, .34), .3), lambda c, n: .012 < c.z < .055)
    return K.move(ob, (x, y, z))


def _white_plate(x, y, r=.120, h=.018):
    white = K.material('mt_white', (.86, .86, .84), .35)
    return K.move(K.revolve('plate', [(0, .0015), (r*.55, .0015), (r*.57, 0), (r*.62, 0), (r*.75, h*.55), (r-.001, h-.002),
            (r, h-.001), (r-.0015, h), (r*.74, h*.72), (r*.60, .0060), (0, .0060)], white, 72), (x, y, .0002))


def _roll(x, y, r=.056, h=.280):
    paper, tube = K.material('mt_paper', (.86, .86, .85), .9), K.material('vitamin_tube', (.22, .15, .10), .9)
    ob = K.revolve('roll', [(0, 0), (r, 0), (r, h), (.021, h), (.021, h-.03), (0, h-.03)], paper, 48)
    K.paint(ob, tube, lambda c, n: np.hypot(c.x, c.y) < .0215 and c.z > h-.031)
    return K.move(ob, (x, y, .0002))


def _spray_black(x, y, yaw):
    bottle, black = K.material('mt_bottle', (.72, .75, .78), .3), K.material('mt_black', (.018, .018, .02), .35)
    b = K.revolve('spray', [(0, 0), (.042, 0), (.045, .004), (.045, .110), (.036, .150), (.016, .185), (.014, .205), (0, .205)], bottle, 40)
    return [K.move(o, (x, y, .0002), (0, 0, yaw)) for o in (b,
                   K.revolve('spray_neck', [(0, .2055), (.017, .2055), (.013, .235), (.010, .285), (0, .285)], black, 24),
                   K.box('spray_head', (-.060, -.013, .2855), (.035, .013, .318), black, .010, 2))]


def _salt(x, y, yaw):
    return [K.move(K.box('salt_box', (-.030, -.052, 0), (.030, .052, .185), K.material('mt_salt', (.78, .78, .76), .6), .002, 1), (x, y, .0002), (0, 0, yaw)),
            K.move(K.box('salt_low', (-.0306, -.050, .003), (-.0301, .050, .045), K.material('mt_blue', (.03, .10, .42), .35)), (x, y, .0002), (0, 0, yaw))]


def _kit(x, y, yaw, w=.110):
    white, red = K.material('mt_white', (.86, .86, .84), .35), K.material('mt_cross', (.70, .05, .03), .5)
    parts = [K.box('kit', (0, -w, 0), (.040, w, .135), white, .008, 2)]
    parts += [K.box(f'kit_print_{i}', (-.0006, a, c), (-.0001, b,
            d), red) for i, (a, b, c, d) in enumerate(((.052, .087, .080, .092), (.0635, .0755, .068, .104),
            (-.080, .035, .090, .104), (-.080, .040, .070, .080)))]
    return [K.move(p, (x, y, .0002), (0, 0, yaw)) for p in parts]


def _tray(x, y, yaw, w=.42, d=.300, h=.055):
    """Dark grey tray with a rim; (x, y) its near right corner, its long side along +y of its own."""
    wood = K.material('vitamin_tray', (.105, .098, .092), .6)
    t = K.box('tray', (0, 0, 0), (d, w, h), wood, .002, 1)
    K.cut(t, K.box('tray_in', (.012, .012, .008), (d-.012, w-.012, h+.1), wood))
    return K.move(t, (x, y, .0002), (0, 0, yaw))


@K.model
def counter_cup():
    """What stands on the counter around the red cup (REAL+de601749+2023-06-10-13h-23m-45s) and stays there."""
    red_stripes = K.material('mt_towel_red', rough=.95, image=_towel_picture('cart_towel_d.jpg', (.70, .12, .13), .19, 9))
    plain = K.material('vitamin_towel', (.80, .80, .79), .95)
    clear, yellow = K.material('mt_clear', (.60, .62, .62), .10), K.material('mt_mat', (.70, .62, .30), .9)
    white = K.material('mt_white', (.86, .86, .84), .35)
    parts = [_roll(.900, -.250), _white_plate(.945, -.470),
             *(_mill(f'mill_{i}', x, y, .0066) for i, (x, y) in enumerate(((.985, -.430), (.945, -.535)))),
             *(K.move(o, (0, 0, .0066)) for o in _cans(((.895, -.440), (.872, -.497)))),
             *_spray_black(1.010, -.305, 100), *_salt(1.030, -.170, -8), *_kit(.992, -.010, -11),
             _tray(.792, .140, -6, d=.286),
             K.move(K.revolve('jar', [(0, 0), (.036, 0), (.043, .150), (.041, .150), (.034, .004), (0, .004)], clear, 40), (.985, -.675, .0002))]
    parts.append(K.move(K.revolve('beaker', [(0, 0), (.030, 0), (.040, .100), (.0380, .100), (.029, .004), (0, .004)], clear, 40), (.955, -.150, .0002)))
    parts.append(K.extrude('mat', K.smooth([(.800, -.680), (.995, -.700), (.965, -1.080), (.780, -1.060)], 3, True)[::-1], .0002, .004, yellow, .001, 1))
    parts.append(K.extrude('towel_a', K.smooth([(.330, -.392), (.472, -.405), (.500, -.520), (.340, -.580)], 3, True)[::-1], .0002, .0070, plain, .003, 2))
    t = _lump('towel_b', [(.588, -.436), (.745, -.514), (.690, -.660), (.560, -.625), (.520, -.535)], .014, red_stripes, 6)
    parts.append(K.move(t, (0, 0, .0002)))
    bowl = [(0, .002), (.034, .002), (.036, 0), (.042, 0), (.062, .030), (.070, .072), (.0725, .076), (.0690, .076), (.059, .034), (.038, .006), (0, .005)]
    parts.append(K.move(K.revolve('bowl_white', bowl, white, 56), (.615, .372, .0002)))
    return parts


@K.model
def counter_lid():
    """What stands on the counter around the pot and its glass lid (REAL+de601749+2023-06-21-19h-48m-36s) and stays there."""
    clear, yellow = K.material('mt_clear', (.60, .62, .62), .10), K.material('mt_mat', (.70, .62, .30), .9)
    steel = K.material('mt_steel', (.60, .59, .57), .22, .9)
    red, box = K.material('mt_red', (.58, .03, .012), .2), K.material('vitamin_box', (.66, .62, .62), .3)
    violet = K.material('vitamin_box_low', (.26, .22, .36), .3)
    blue_stripes = K.material('mt_towel_blue', rough=.95, image=_towel_picture('cart_towel_e.jpg', (.13, .33, .66), .115, 10))
    parts = [_roll(.735, .155), _white_plate(.870, -.500), _mill('mill_0', .870, -.425, .0066),
             _mill('mill_1', .835, -.510, .0066), *_cans(((.930, -.303), (.925, -.352))), *_spray_black(.972, -.366, 60),
             *_salt(1.050, -.180, -20), *_kit(1.120, .085, -20, .080),
             _tray(.872, .138, -19.6, w=.36), K.move(K.revolve('steel_bowl', [(0, .001), (.040, .001), (.055, .006),
                     (.080, .034), (.0925, .068), (.0965, .070), (.0960, .0715), (.0910, .0705), (.0785, .036),
                     (.054, .0085), (0, .0035)], steel, 64), (.765, -.045, .0002))]
    for i, (m, z0, z1, a, b) in enumerate(((violet, 0, .070, .052, .085), (box, .0812, .150, .048, .078))):
        lo = K.extrude(f'food_{i}', K.rounded_rect((-a, -b), (a, b), .020, 5), z0, z1, m, .004, 2)
        lid = K.extrude(f'food_lid_{i}', K.rounded_rect((-a-.005, -b-.005), (a+.005, b+.005), .024, 5), z1+.0002, z1+.0108, red, .003, 2)
        parts += [K.move(o, (1.030, -.020, .0002), (0, 0, -20+4*i)) for o in (lo, lid)]
    parts.append(K.move(_lump('towel', [(0, 0), (.02, .17), (.20, .20), (.27, .10), (.20, -.02), (.09, .02)], .040, blue_stripes, 5, 3),
                        (.965, .220, .0100), (0, 0, -19.6)))
    jug = K.revolve('jug', [(0, 0), (.048, 0), (.050, .002), (.062, .190), (.0640, .192), (.0600, .192), (.047, .005), (0, .005)], clear, 48)
    ear = K.sweep('jug_ear',
                  K.smooth([(.0590, 0, .165), (.100, 0, .160), (.105, 0, .110), (.090, 0, .050), (.0520, 0, .040)], 5),
                  K.rounded_rect((-.009, -.003), (.009, .003), .002, 3), clear, (0, 1, 0))
    parts += [K.move(o, (.668, -.530, .0002), (0, 0, -80)) for o in (jug, ear)]
    parts.append(K.extrude('mat', K.smooth([(.880, -.740), (.690, -.690), (.500, -1.170), (.690, -1.240)], 3, True), .0002, .004, yellow, .001, 1))
    for i, (x, y) in enumerate(((.790, -.790), (.725, -.900), (.650, -1.060))):
        parts.append(K.move(K.revolve(f'glass_{i}', [(0, .150), (.032, .150), (.040, 0), (.043, 0), (.0350, .156), (0, .156)], clear, 36), (x, y, .0044)))
    return parts


@K.model
def vitamins_red_cup(r=.046, height=.084, wall=.0055):
    """Red enamel-look cup with a rolled lip, held by its rim; the ear towards +x."""
    red = K.material('vitamin_red_glaze', (.62, .030, .010), .18)
    out = [(0, .0015), (.030, .0015), (.0315, 0), (.0345, 0), (.0370, .0030), (.0400, .030), (.0432, height-.010),
           (r-.0006, height-.0055), (r, height-.0030), (r-.0010, height-.0006), (r-.0030, height)]
    q = r-.0010-wall
    line = _rows(out+[(q+.0008, height-.0008), (q, height-.0030), (q-.0020, height-.030), (.0350, .012), (.0320, .0060), (0, .0055)], .005)
    cup = K.revolve('cup', line, red, 72)
    ear = K.sweep('ear', K.smooth([(.0400, 0, .062), (.0560, 0, .0640), (.0700, 0, .0560), (.0730, 0, .0420),
                                   (.0650, 0, .0260), (.0520, 0, .0180),
                                   (.0385, 0, .0180)], 5), K.oval(0, 0, .0062, .0042, .0042, 2.2, 14), red, (0, 1, 0))
    cup = K.join(cup, ear)
    cup.name = 'cup'
    return [cup]


@K.model
def clear_dish(r=.124, foot=.112, height=.087, wall=.0022):
    """Wide dish of thin clear plastic, drawn pale: our pictures know no glass."""
    clear = K.material('vitamin_clear', (.63, .66, .64), .15)
    q = r-wall
    return [K.revolve('dish', _rows([(0, 0), (foot-.010, 0), (foot, .006), (foot+.004, .030), (r-.004, height-.006),
            (r, height-.003), (r-.0006, height), (q-.002, height), (foot+.002, .032), (foot-.003, .008), (foot-.012, .0024),
            (0, .0024)], .012), clear, 88)]


# ---- the sink kitchen of worktop_kitchens (bcd0b679) on another day: a toaster with two levers
