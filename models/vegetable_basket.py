"""Toy kitchen things on the white lab table of PennPAL (18 June and 31 October 2023), measured from the two calibrated room cameras of the DROID recordings."""
from math import cos, degrees, pi, sin

from mathutils import Vector

from models import kit as K
from models.motions import toy_pot
from models.sink_basket import _ball, red_basket
from models.pennpal_fries import toy_fry


def _tail(rows, name, mat, n=40):
    """Closed skin along x: rows of x, half width, height above and below the axis, squareness."""
    return K.loft(name, [[(x, y, z) for y, z in K.oval(0, 0, a, low, high, p, n)] for x, a, high, low, p in rows], mat)


@K.model
def purple_eggplant(r=.0335, held=.0215):
    """Plush toy eggplant, purple, 78 mm long. Its body is a ball round the origin; towards +x it is pressed flat to `held` between y = +-held/2, as the jaws of the recording squeeze the soft thing;
    ours is stiff and has this flat place from the start. Points every 4 mm there."""
    skin, cap = K.material('vegetable_purple', (.20, .070, .36), .95), K.material('vegetable_cap', (.10, .42, .16), .9)
    h, rows = held/2, []
    for k in range(1, 12):                               # the ball up to x = +.004
        x = -r*cos(pi*k/20)
        c = (r*r-x*x)**.5
        rows.append((x, c, c, c, 2.))
    rows = [(-r, .0030, .0030, .0030, 2.)]+[q for q in rows if q[0] < .0042]
    rows += [(.0064, .0306, .0328, .0326, 2.), (.0092, .0262, .0322, .0314, 2.1), (.0117, .0195, .0314, .0297, 2.4)]
    rows += [(x, h+(.0016 if x < .015 else 0), up, low, 3.6) for x, up, low in ((.0140, .0307, .0284),
              (.0170, .0300, .0275), (.0210, .0290, .0260), (.0250, .0278, .0245), (.0290, .0264, .0230),
              (.0330, .0246, .0210), (.0370, .0222, .0185))]
    rows += [(.0405, h-.0020, .0190, .0150, 3.), (.0430, h-.0055, .0140, .0100, 2.4), (.0442, .0025, .0060, .0040, 2.)]
    body = _tail(rows, 'eggplant', skin)
    # a plush ball lies on a flattened place and does not roll: flat places 27 mm wide, 3 mm deep (2 below, above and beside the jaws), also where it leans on body and tail
    for i, (x, y, z) in enumerate(((-1, 0, 0), (0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0), (-1, 0, -1), (-1, 0, 1),
                                   (-1, -1, 0), (-1, 1, 0), (0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1), (.6, -.8, 0),
                                   (.6, .8, 0), (.4, 0, -.92), (.4, 0, .92))):
        n = Vector((x, y, z)).normalized()
        off = K.box(f'off_{i}', (-.02, -.02, r-(.0018 if x == 0 and not (y and z) else .0030)), (.02, .02, r+.02), skin)
        K.move(off, rot=[degrees(a) for a in Vector((0, 0, 1)).rotation_difference(n).to_euler()])
        body = K.cut(body, off)
    K.paint(body, cap, lambda c, n: c.x > .0395)
    return [body]


@K.model
def vegetable_basket(height=.1010):
    """The gingham picnic basket of thin cardboard with the toy fruit of 18 June in it, all fixed: tomato, half an orange, banana, melon slice, a green and two coral ones. z = 0 is its underside, x its long side.
    At (-.046, -.046) is the hollow in which the eggplant lies, on a fruit that no picture shows."""
    M = lambda n, rgb: K.material(n, rgb, .9)
    red, orange, yellow, green, coral, melon, white = (M('vegetable_red', (.496, .030, .010)),
            M('vegetable_orange', (.589, .175, .010)), M('vegetable_banana_yellow', (.660, .510, .150)),
            M('vegetable_green', (.074, .250, .080)),
                                                       M('vegetable_coral', (.558, .080, .045)),
                                                       M('vegetable_melon', (.012, .180, .145)),
                                                       M('vegetable_cream', (.620, .590, .490)))
    # what carries the eggplant: flat under its body, rising under its flat end, narrower than the jaws are apart when they hold it
    seat = K.extrude('vegetable_under_3', [(x-.0525, z+.1090) for x, z in ((-.024, -.0800), (.0360, -.0800),
            (.0360, -.0196), (.0210, -.0268), (.0142, -.0294), (.0080, -.0338), (-.0200, -.0338),
            (-.024, -.0370))], -.0070, .0070, orange, .0012, 2, axes='xzy')
    K.move(seat, (0, -.0488, 0))
    parts = red_basket(rim=(.264, .170), floor=(.206, .126), height=height, fruit=False)
    parts += [_ball('vegetable_tomato', .034, (.066, -.010, .052), red, (1, 1, .9)),
              _ball('vegetable_half_orange', .026, (.090, .038, .062), orange, (1, 1, .8)),
              _ball('vegetable_under_1', .022, (.075, .034, .0245), coral),
              _ball('vegetable_banana', .0205, (.019, -.037, .078), yellow, (1., 1.05, 1.35), (0, -14, 0)),
              _ball('vegetable_under_2', .0235, (.020, -.030, .0265), coral),
              _ball('vegetable_peeled', .0150, (.020, .004, .066), white, (1., 1.6, 1.)),
              _ball('vegetable_coral_1', .0215, (.036, .040, .0240), coral), _ball('vegetable_tangerine', .0190, (-.010, .034, .0215), orange), seat,
              _ball('vegetable_green_1', .0245, (-.094, -.042, .0660), green), _ball('vegetable_under_4', .0150, (-.086, -.020, .0180), coral),
              _ball('vegetable_coral_2', .0180, (-.088, .012, .0400), coral)]
    slice_ = K.extrude('vegetable_melon', [(.046*cos(pi*k/24), .046*sin(pi*k/24)) for k in range(25)], -.0140, .0140, red, .002, 2, axes='xzy')
    K.paint(slice_, white, lambda c, n: abs(n.y) > .7 and (c.x**2+c.z**2)**.5 > .036)
    K.paint(slice_, melon, lambda c, n: (c.x**2+c.z**2)**.5 > .040 and abs(n.y) < .7 and c.z > .002)
    parts.append(K.move(slice_, (-.040, .052, .0500), (8, 0, 12)))
    return parts


@K.model
def small_saucer(r=.0500, height=.0120, rgb=(.02, .27, .36)):
    """Small flat toy saucer of teal plastic."""
    return [K.revolve('small_saucer',
                      [(0, 0), (r*.62, 0), (r, height-.0016), (r-.0010, height), (r-.0026, height-.0002), (r*.60, .0032), (0, .0032)],
                      K.material('vegetable_teal', rgb, .4), 56)]


@K.model
def corn_dish():
    """Toy corn cob with its green leaves in an oval cream dish on a red saucer; one still life, nobody touches it."""
    red, cream = K.material('penn_red', (.74, .035, .012), .28), K.material('vegetable_cream', (.88, .86, .66), .4)
    corn, leaf = K.material('penn_corn', (.78, .47, .04), .5), K.material('vegetable_leaf', (.03, .46, .14), .5)
    dish = K.revolve('vegetable_red_dish', [(0, 0), (.034, 0), (.050, .009), (.0485, .010), (.033, .0025), (0, .0025)], red, 40)
    bowl = K.revolve('vegetable_cream_dish', [(0, 0), (.026, 0), (.041, .025), (.0385, .025), (.0245, .0025), (0, .0025)], cream, 40)
    K.move(bowl, (.004, 0, .0027))
    cob = _ball('vegetable_cob', .0165, (.006, 0, .0290), corn, (2.1, 1, 1))
    a = _ball('vegetable_husk_1', .0075, (-.004, .0245, .0300), leaf, (3.6, 1, 1.3), (0, 0, 10))
    b = _ball('vegetable_husk_2', .0075, (-.004, -.0245, .0300), leaf, (3.6, 1, 1.3), (0, 0, -10))
    return [dish, bowl, cob, a, b]


@K.model
def deep_plate(r=.1274, height=.0403, rgb=(.055, .115, .36)):
    """Deep plastic plate with a wide flat floor, the shape of the grey one of July (pennpal_fries.fry_plate), here in blue."""
    f, w = .0900, .0030
    return [K.revolve('plate', [(0, 0), (f-.010, 0), (f-.006, .0012), (f+.014, .0140), (r-.0100, height-.0140),
                                (r, height-.0012), (r-.0008, height), (r-w+.0004, height), (r-w, height-.0010),
                                (r-.0125, height-.0120),
                                (f+.0110, .0150), (f+.0010, .0068), (f-.0030, .0050), (f-.0055, .0056), (f-.0080, .0040), (0, .0036)],
                                K.material(f'vegetable_plate_{int(rgb[2]*99)}', rgb, .45), 72)]


@K.model
def fry_pot(r=.0580, height=.0870):
    """Black toy saucepan, grey handle towards +x, with yellow toy fries on its floor; the fries belong to it, since nobody touches them. The spoon's tip stands in the gap between those at the wall."""
    pot = toy_pot(r=r, height=height)[0]
    lie = lambda x, y, z, a, size=.0540: K.move(toy_fry(size)[0], (x, y, z), (0, 0, a))
    return [pot]+[lie(x, y, .0036, 90) for x, y in ((.0195, .002), (.0045, -.004), (-.0105, .003),
                      (-.0255, -.001))]+[lie(.0405, y, z, 90, l) for z in (.0036, .0180) for y, l in ((-.0083, .0220),
                      (.0130, .0132))]+[lie(-.012, .0232, .0180, 3), lie(-.012, -.0232, .0180, -2), lie(-.0260, -.001,
                      .0180, 4, .030)]


@K.model
def vegetable_spoon(length=.1460, rgb=(.80, .27, .16)):
    """Toy spoon of coral plastic along x: the handle ends at x = 0, the bowl's tip at x = length and opens to +z. The handle is 12 mm wide and 10 thick at its end, thinner towards the bowl. Points every 5 mm."""
    #        x      half width  thick  depth  up
    keys = [(0, .0040, .0066, 0, 0), (.0010, .0052, .0090, 0, 0), (.0035, .0058, .0100, 0, 0), (.0100, .0059, .0101, 0, 0), (.0300, .0058, .0099, 0, 0), (.0500, .0055, .0090, 0, 0), (.0760, .0048, .0072, 0, .0004),
            (.0940, .0046, .0058, 0, .0010), (.1025, .0064, .0042, .0010, .0016), (.1095, .0102, .0026, .0036, .0026), (.1180, .0132, .0022, .0058, .0034), (.1270, .0142, .0021, .0064, .0038),
            (.1360, .0118, .0021, .0048, .0036), (.1420, .0074, .0021, .0022, .0030), (.1450, .0036, .0020, .0006, .0026), (length, .0014, .0016, 0, .0026)]
    m, loops, plastic = 10, [], K.material('vegetable_coral_plastic', rgb, .45)
    for x, w, t, d, up in [q for a, b in zip(keys, keys[1:]) for q in ([a] if b[0]-a[0] < .0105 else [tuple(p+(s-p)*k/round((b[0]-a[0])/.005) for p, s in zip(a, b)) for k in range(round((b[0]-a[0])/.005))])]+keys[-1:]:
        u = [-1+2*k/m for k in range(m+1)]
        low = [(w*a, up-d*(1-a*a)-t/2*(1-.45*a**4)) for a in u]
        high = [(w*a, up-d*(1-a*a)+t/2*(1-.45*a**4)) for a in u]
        loops.append([(x, y, z) for y, z in low+high[::-1]])
    return [K.loft('spoon', loops, plastic)]


@K.model
def mint_bowl(r=.0844, height=.0930):
    """Mint green mixing bowl of thin plastic with a small lip."""
    return [K.revolve('mint_bowl', [(0, 0), (.040, 0), (.046, .003), (.066, .035), (.078, .070), (r-.003, height-.006),
                                    (r, height-.003), (r-.0008, height), (r-.0040, height), (r-.0060, height-.004),
                                    (.0755, .070), (.0635, .036),
                                    (.0440, .0062), (0, .0040)], K.material('vegetable_mint', (.27, .50, .40), .35), 64)]
