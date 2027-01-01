"""IRIS study: birch desk in front of an open shelf, a laptop, a lamp that wears a cap, window on the right; what lies on the desk: bottle, plate, bowl, mug, tub.
Measured in DROID IRIS+938130c4+2023-07-14-16h-34m-44s with both room cameras."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models import textures as T
from models.room import lamps


@K.model
def cream_bottle(r=.0452, height=.2555, cap=.0200):
    """Cream steel bottle; the small round cap stands 8 mm off the axis towards -x, the carrying loop hangs at +x. A point every 4 mm on the cap, where jaws take it."""
    cream, ring = K.material('bottle_cream_matt', (.83, .70, .47), .55), K.material('bottle_ring', (.50, .45, .36), .3, .7)
    body = K.revolve('bottle', [(0, .0010), (r-.010, .0010), (r-.008, 0), (r-.004, .0008), (r, .005), (r, .030),
                                (r-.0006, .034), (r-.0006, .160), (r-.0030, .176), (r-.0090, .1885), (r-.0105, .1900),
                                (r-.0105, .1960), (0, .1960)], cream, 64)
    K.paint(body, ring, lambda c, n: c.z > .1892)
    lid = K.revolve('collar', [(0, .1950), (.0372, .1950), (.0380, .1960), (.0380, .2130), (.0350, .2200), (.0240, .2240), (0, .2240)], cream, 64)
    top = K.revolve('cap', [(0, .2100), (cap-.0010, .2100),
                            *[(cap-.0010+.0010*min(1, i), .2140+.0040*i) for i in range(10)], (cap-.0008, .2530),
                            (cap-.0030, height), (cap-.0060, height-.0006), (0, height-.0010)], cream, 32)
    lid = K.join(lid, K.move(top, (-.008, 0, 0)))
    lid = K.join(lid, K.box('bracket', (.0140, -.0125, .2100), (.0430, .0125, .2255), cream, .003, 2))
    loop = K.sweep('loop', K.smooth([(.0400, -.010, .2170), (.0485, -.015, .2080), (.0530, -.017, .1850),
            (.0520, -.011, .1660), (.0515, 0, .1610), (.0520, .011, .1660), (.0530, .017, .1850), (.0485, .015, .2080),
            (.0400, .010, .2170)], 5), K.oval(0, 0, .0034, .0024, .0024, 2.4, 14), cream, up=(1, 0, 0))
    return [K.join(K.join(body, lid), loop)]


@K.model
def teal_plate(r=.134, height=.022):
    """Plain teal plate with a raised edge."""
    teal = K.material('plate_teal', (.10, .32, .33), .35)
    return [K.revolve('plate', [(0, .0010), (.066, .0010), (.068, 0), (.080, 0), (.084, .0025), (.112, .0090),
                                (r-.0020, height-.0015), (r, height), (r-.0040, height), (.111, .0150), (.086, .0086),
                                (.078, .0076), (0, .0076)], teal, 96)]


@K.model
def shallow_mosaic_bowl(r=.1010, height=.0500, wall=.0042, cutlery=False):
    """Shallow sand-coloured bowl, its wall inside a ring of dark tiles, black outside. The rim has a point every 4 to 5 mm for the jaws.
    cutlery: a fork and a wrapped set lie in it, one body with it."""
    sand, black = K.material('bowl_sand', (.56, .50, .33), .25), K.material('bowl_black', (.025, .022, .024), .25)
    tiles = [K.material(f'bowl_tile_{i}', c, .2) for i, c in enumerate(((.045, .040, .045), (.09, .10, .13), (.045, .07, .15), (.12, .12, .10)))]
    side = [(.052, .0030), (.066, .0090), (.0800, .0180), (.0890, .0270), (.0950, .0360), (.0988, .0440), (r, height-.0012)]
    out = [(0, .0014), (.044, .0014), (.045, 0), (.050, 0)]+side
    inn = [(r-.0006, height), (r-wall+.0010, height), (r-wall, height-.0012), (.0946, .0440), (.0908, .0365),
           (.0846, .0280), (.0755, .0195), (.062, .0110), (.048, .0066), (0, .0060)]
    bowl = K.revolve('bowl', out+inn, black, 144)
    K.paint(bowl, sand, lambda c, n: n.z > .05 and np.hypot(c.x, c.y) < .0790 and c.z > .0055)
    for i, t in enumerate(tiles):
        K.paint(bowl, t, lambda c, n, i=i: n.z > .05 and .0790 <= np.hypot(c.x,
                c.y) < r-wall-.0002 and int((np.arctan2(c.y, c.x)+7)*144/(2*pi)) % 3 and (int((np.arctan2(c.y, c.x)+7)*48/(2*pi))*7) % 4 == i)
    if cutlery:
        steel = K.material('study_steel', (.55, .55, .55), .3, .85)
        bowl = K.join(bowl, K.sweep('bowl_fork',
                                    K.smooth([(-.030, .010, .0085), (.010, .004, .0105), (.060, -.006, .034), (.128, -.018, .070)], 6),
                                    K.oval(0, 0, .0055, .0013, .0013, 3, 12), steel, up=(0, 0, 1)))
        pack = [[(-.078+.156*s-.1*w, -.040-.018*s+w, .0245+.034*(2*s-1)**2+q) for w, q in ((-.017, 0), (.017, 0),
                  (.016, .006+.002*sin(9*s)), (0, .010+.002*sin(14*s)), (-.016, .006))] for s in np.linspace(0, 1, 14)]
        bowl = K.join(bowl, K.loft('bowl_pack', pack, K.material('wrap_white', (.66, .68, .70), .35)))
    return [bowl]


@K.model
def flask_mug(r=.0480, foot=.0405, height=.178, wall=.0055):
    """Tall cooking mug in a black sleeve, slightly wider at the top, a flat strap for the hand at +x. The wall has a point every 4 to 5 mm for the jaws."""
    sleeve, inner, strap, silver = (K.material(*a) for a in (('mug_sleeve', (.022, .022, .026), .8),
            ('mug_inner', (.10, .10, .11), .45), ('mug_strap', (.05, .05, .055), .85), ('mug_print', (.42, .42, .44), .6)))
    at = lambda z: foot+(r-foot)*min(1, z/.150)
    zs = [*np.arange(.010, .115, .012), *np.linspace(.118, height-.0016, 14)]
    cup = K.revolve('mug', [(0, .0012), (foot-.008, .0012), (foot-.006, 0), (foot-.002, .0008),
                            (foot, .004)]+[(at(z), z) for z in zs]+[(r-.0010, height),
                            (r-wall+.0010, height)]+[(at(z)-wall, z) for z in zs[::-1]]+[(foot-.010, .0060),
                            (0, .0056)], sleeve, 64)
    K.paint(cup, inner, lambda c, n: np.hypot(c.x, c.y) < at(c.z)-wall/2 and c.z > .004)
    K.paint(cup, silver, lambda c,
            n: np.hypot(c.x, c.y) > at(c.z)-.001 and .100 < c.z < .160 and abs(sin(5*np.arctan2(c.y, c.x)+45*c.z)) < .10 and abs(np.arctan2(c.y, c.x)) > .9)
    loop = K.sweep('strap',
                   K.smooth([(.0455, 0, .150), (.062, 0, .150), (.071, 0, .138), (.071, 0, .075), (.060, 0, .060), (.0415, 0, .058)], 5),
                   K.oval(0, 0, .0125, .0018, .0018, 5, 20), strap, up=(0, 1, 0))
    return [K.join(cup, loop)]


@K.model
def blue_tub(r=.0820, foot=.066, height=.0860):
    """Round tub of clear plastic with white grains, a turquoise edge on its lid."""
    clear, lid, edge = K.material('tub_clear', (.60, .68, .72), .25), K.material('tub_lid', (.74, .80, .84), .3), K.material('tub_edge', (.10, .50, .58), .4)
    tub = K.revolve('tub', [(0, .0010), (foot-.006, .0010), (foot-.004, 0), (foot, .004), (r-.004, height-.014),
                            (r, height-.0135), (r, height-.002), (r-.002, height), (r-.007, height), (r-.009, height-.003),
                            (0, height-.003)], clear, 80)
    K.paint(tub, edge, lambda c, n: np.hypot(c.x, c.y) > r-.0085 and c.z > height-.0142)
    K.paint(tub, lid, lambda c, n: n.z > .9 and np.hypot(c.x, c.y) < r-.0085 and c.z > .05)
    return [tub]


FRONT, SHELF, BACK, RIGHT, LEFT = .387, .960, 1.240, -.745, .545      # desk edge, shelf front, its back, window wall, white wall


@K.model
def desk_study(ground=-.835, h=1.70, lean=-12., pad=True, cutlery=True, laptop=-.050, mail=None):
    """Desk, shelf with books and finds, laptop, lamp and the room. Origin: height of the desk's top; x from the desk's front edge (.387) to the shelf (.960), y along it to the left.
    lean: the laptop's screen from upright, towards the user below 0. pad, cutlery: the notepad; a fork and a wrapped one, as they lay in this recording. laptop: its y, None: it is not there. mail: x, y, turn of a white posting bag. Everything here is fixed; books, finds, plants are simplified."""
    birch, pine = K.material('birch', rough=.38, image=T.wood(K.TEX/'wood.jpg')), K.material('shelf_pine', (.74, .58, .36), .55)
    white, dark = K.material('study_wall', (.80, .80, .79), .9), K.material('study_black', (.022, .022, .025), .5)
    steel, paper = K.material('study_steel', (.55, .55, .55), .3, .85), K.material('study_paper', (.86, .86, .87), .8)
    grey = K.material('laptop_grey', (.085, .085, .092), .45, .3)
    top = K.box('desk', (FRONT, RIGHT+.002, -.030), (BACK+.020, LEFT-.002, 0), birch, .003, 2)
    parts = [K.box_uv(top, .9)]
    parts += [K.box(f'leg_{i}', (x, y, ground), (x+.05, y+.05, -.0302),
                    dark) for i, (x, y) in enumerate(((.46, -.69), (.46, .44), (1.15, -.69), (1.15, .44)))]
    # Shelf: boards, posts, back.
    t, z1, z2, e = .018, .447, .727, .0003
    parts += [K.box('shelf_back', (BACK, RIGHT+.012, .0003), (BACK+.010, .490, z2+t), pine),
              K.box('board_mid', (SHELF, RIGHT+.012+t+e, z1), (BACK-e, .490-t-e, z1+t), pine),
              K.box('board_top', (SHELF, RIGHT+.012, z2), (BACK-e, .490, z2+t), pine)]
    parts += [K.box(f'post_{i}', (SHELF, y, a), (BACK-e, y+t,
                                  b), pine) for i, (y, a, b) in enumerate(((RIGHT+.012, e, z2-e), (.490-t, e, z2-e),
                                  (-.105, e, z1-e), (.100, z1+t+e, z2-e), (-.290, z1+t+e, z2-e)))]
    # Books, frames, letter rack, microscope in the lower half.
    y = .466
    shades = ((.05, .07, .10), (.62, .64, .66), (.04, .05, .05), (.10, .16, .12), (.55, .50, .40), (.03, .03, .04),
              (.30, .42, .50), (.66, .62, .52), (.45, .04, .05))
    for i, (w, hi, c) in enumerate(zip((.026, .018, .030, .022, .016, .028, .020, .024, .018),
            (.235, .228, .220, .222, .190, .205, .195, .180, .165), shades)):
        parts.append(K.box(f'book_{i}', (SHELF+.012+.004*(i % 3), y-w, .0004), (SHELF+.170, y-.0008, hi), K.material(f'book_{i}', c, .5), .001, 1))
        y -= w
    parts += [K.move(K.box('picture', (-.006, -.105, 0), (.006, .105, .200), dark), (1.120, .075, .0032),
                     (0, 12, 0)), K.move(K.box('picture_print', (-.0072, -.09, .015), (-.0062, .09, .185), K.material('print_grey', (.35, .33, .30), .5)),
                     (1.120, .075, .0032), (0, 12, 0))]
    red = K.material('rack_red', (.16, .035, .025), .4)
    parts.append(K.box('rack', (.985, -.375, .0004), (1.055, -.165, .034), red, .003, 2))
    parts += [K.sweep(f'loop_{i}',
                      K.smooth([(x, -.350, .030), (x, -.350, .195), (x, -.340, .205), (x, -.200, .205), (x, -.190, .195), (x, -.190, .030)], 4),
                      K.circle(.0022, 10), steel, up=(1, 0, 0)) for i, x in enumerate((1.000, 1.022, 1.043))]
    note = K.box('note', (BACK-.0022, -.460, .215), (BACK-.0004, -.170, .425), paper)
    parts += [note,
              *[K.box(f'stroke_{i}', (BACK-.0030, -.21-.045*i, .285), (BACK-.0023, -.207-.045*i, .310), dark) for i in range(5)],
              *[K.box(f'word_{i}', (BACK-.0030, -.30-.02*i, .385-.04*i), (BACK-.0023, -.215, .388-.04*i), dark) for i in range(2)]]
    parts += [K.box('scope_foot', (1.02, -.610, .0004), (1.17, -.500, .030), paper, .004, 2),
              K.box('scope_arm', (1.12, -.575, .0302), (1.16, -.535, .210), paper, .006, 2),
              K.box('scope_stage', (1.03, -.600, .090), (1.1198, -.510, .102), dark, .002, 1),
              K.move(K.revolve('scope_tube', [(0, 0), (.018, 0), (.018, .10), (.013, .101), (.013, .150), (0, .150)], dark, 28),
                     (1.105, -.555, .150), (0, -28, 0))]
    # Finds in the upper half, plant and discs on top.
    z = z1+t+.0004
    bone, brown = K.material('find_bone', (.62, .56, .44), .7), K.material('find_brown', (.10, .075, .05), .7)
    ball = lambda name, at, r, mat, k=1.: K.move(K.revolve(name,
            [(0, 0)]+[(r*sin(a), k*r*(1-cos(a))) for a in np.linspace(.2, pi-.2, 14)]+[(0, 2*k*r)], mat, 36), at)
    parts += [ball('egg', (1.08, .200, z), .052, K.material('find_white', (.80, .79, .75), .6)),
              ball('stone', (1.02, .130, z), .022, brown, .7), ball('shell', (1.09, .020, z), .050, brown, 1.1),
              ball('oil', (1.02, -.235, z), .017, K.material('find_gold', (.55, .36, .05), .2), 1.3)]
    whale = K.loft('whale', [[(1.05+w*x, .410-.11*s, z+.045+.6*w*y+.02*s) for x, y in K.circle(1., 16)] for s, w in ((0, .003),
            (.15, .010), (.4, .017), (.7, .013), (.9, .005), (1, .003))], brown)
    parts += [whale, K.box('whale_foot', (1.04, .355, z), (1.06, .372, z+.036), brown)]
    parts.append(K.move(K.revolve('big_bowl', [(0, 0), (.040, 0), (.085, .025), (.108, .060), (.103, .060), (.080, .030), (.036, .006), (0, .006)], bone, 56),
                        (1.190, -.125, z+.108), (0, -80, 0)))
    dots = K.box('dotted_box', (1.02, -.520, z), (1.06, -.360, z+.195), K.material('box_white', (.80, .76, .74), .6), .002, 1)
    parts += [dots, *[K.box(f'dot_{i}', (1.0190, -.378-.036*(i % 4)-.012*(i//4 % 2), z+.018+.030*(i//4)),
                            (1.0199, -.366-.036*(i % 4)-.012*(i//4 % 2), z+.030+.030*(i//4)),
                            K.material('box_dot', (.25, .08, .06), .6)) for i in range(20)]]
    for i, (y, w) in enumerate(((-.560, .05), (-.640, .04))):
        parts.append(ball(f'doll_{i}', (1.05, y, z), .028, K.material(f'doll_{i}', ((.45, .05, .04), (.08, .08, .10))[i], .4), 1.6))
    z = z2+t+.0004
    sun, black = K.material('sun_yellow', (.75, .55, .08), .5), K.material('record_black', (.03, .03, .035), .35)
    parts += [K.move(K.box('poster', (-.005, -.095, 0), (.005, .095, .195), black, .001, 1), (1.12, .245, z+.0022), (0, 10, 0)),
              K.move(K.revolve('sun', [(0, 0), (.040, 0), (.040, .001), (0, .001)], sun, 24), (1.1285, .245, z+.098), (0, -80, 0)),
              K.move(K.revolve('disc', [(.008, 0), (.075, 0), (.075, .0015), (.008, .0015)], paper, 56), (1.10, -.205, z+.090), (0, -80, 0)),
              K.box('disc_back', (1.125, -.300, z), (1.133, -.110, z+.180), black)]
    pot = K.revolve('plant_pot', [(0, 0), (.035, 0), (.045, .080), (.040, .080), (.032, .006), (0, .006)], brown, 32)
    green = K.material('leaf_green', (.07, .17, .045), .5)
    parts.append(K.move(pot, (1.030, .030, z)))
    vine = [((1.015, .010, z+.075), (.965, -.005, z+.110), (.940, -.020, z+.040), (.936, -.030, z-.060), (.938, -.045, z-.170)),
            ((1.020, .050, z+.075), (.960, .070, z+.095), (.938, .085, z+.020), (.935, .095, z-.110)),
            ((1.030, -.010, z+.075), (.975, -.060, z+.120), (.940, -.090, z+.060), (.936, -.100, z-.050))]
    for i, line in enumerate(vine):
        line = K.smooth(line, 5)
        parts.append(K.sweep(f'vine_{i}', line, K.circle(.0016, 8), green, up=(0, 1, 0)))
        for j, p in enumerate(line[4::3]):
            s = .8+.35*sin(3*i+5*j)
            leaf = K.extrude(f'leaf_{i}_{j}',
                             [(x*s, y*s) for x, y in ((0, -.004), (.012, -.024), (.034, -.026), (.060, 0), (.034, .026), (.012, .024), (0, .004))],
                             0, .0008, green)
            parts.append(K.move(leaf, (p[0]-.006, p[1], p[2]), (20*sin(j+i), 70+12*sin(2*j), 90+70*sin(1.7*j+i))))
    # Laptop: base, key block, touch pad, screen.
    lx, ly, w, deep = .712, laptop or 0., .356, .243
    base = K.box('laptop', (0, -w/2, .0006), (deep, w/2, .0125), grey, .002, 2)
    black_keys = K.material('laptop_keys_black', (.018, .018, .02), .5)
    well = K.box('keys_bed', (.105, -.150, .0126), (.222, .150, .0130), black_keys)
    keys = [K.box(f'key_{i}_{j}', (.107+.0195*i, -.147+.0212*j, .01305), (.1235+.0195*i, -.1285+.0212*j, .0142),
                  K.material('laptop_key', (.035, .035, .04), .55)) for i in range(6) for j in range(14)]
    pad = K.box('touch_pad', (.008, -.075, .0126), (.098, .075, .0129), K.material('laptop_pad', (.11, .11, .118), .4, .2))
    screen = K.box('screen', (-.0045, -w/2, .004), (0, w/2, .240), grey, .001, 1)
    glass = K.box('glass', (-.0052, -w/2+.004, .010), (-.0046, w/2-.004, .236), K.material('laptop_glass', (.008, .008, .010), .08))
    for p in [base, well, *keys, pad]+[K.move(q, (deep-.004, 0, .0110), (0, lean, 0)) for q in (screen, glass)] if laptop is not None else []:
        parts.append(K.move(p, (lx, ly, 0), (0, 0, 1.5)))
    # Lamp: foot, pole, shade behind, cap over it.
    lx, ly = .835, -.600
    parts += [K.move(K.revolve('lamp_foot', [(0, 0), (.070, 0), (.070, .008), (.064, .012), (.008, .014), (.008, .020), (0, .020)], steel, 48),
                     (lx, ly, .0004)), K.sweep('lamp_pole', [(lx, ly, .0190), (lx, ly+.010, .28), (lx+.005, ly+.080, .575)],
                     K.circle(.0045, 12), steel, up=(1, 0, 0))]
    cloth = K.material('cap_white', (.78, .78, .75), .9)
    crown = K.loft('cap', [[(lx-.005+a*x, ly+.115+b*y, q) for x, y in K.circle(1., 40)] for q, a, b in ((.462, .083, .096),
            (.466, .085, .098), (.510, .083, .096), (.550, .070, .080), (.575, .045, .050), (.586, .012, .014))], cloth)
    K.paint(crown, K.material('cap_print', (.20, .27, .22), .9), lambda c, n: c.x < lx-.045 and .490 < c.z < .545 and sin(140*c.y)*sin(170*c.z) > .1)
    visor = K.loft('visor', [[(lx-.005-.050-s*.115+.0*y, ly+.115+(.086-.045*s*s)*y,
                               .4600-.055*s+u-.012*(1-y*y)*0) for y, u in ((-1, 0), (-.5, .004), (0, .0055), (.5, .004),
                               (1, 0), (1, .003), (.5, .007), (0, .0085), (-.5, .007),
                               (-1, .003))] for s in (0, .33, .66, 1)], cloth)
    parts += [crown, visor]
    # Walls: white one on the left that ends at a door, window on the right with a radiator, the room behind.
    x0, x1 = -1.9, BACK+.0204
    far = LEFT+1.15
    parts += [K.box('wall_left', (.450, LEFT, ground), (x1, LEFT+.10, h), white),
              K.box('wall_back', (x1, RIGHT-.1, ground), (x1+.1, far+.1, h), white),
              K.box('wall_far', (x0, far, ground), (x1, far+.1, h), white),
              K.box('wall_front', (x0-.1, RIGHT-.1, ground), (x0, far+.1, h), white)]
    a, b, lo, hi = -.950, .430, .080, .980
    parts += [K.box('wall_right_low', (x0, RIGHT-.1, ground), (x1, RIGHT, lo), white),
              K.box('wall_right_high', (x0, RIGHT-.1, hi), (x1, RIGHT, h), white),
              K.box('wall_right_a', (x0, RIGHT-.1, lo), (a, RIGHT, hi), white),
              K.box('wall_right_b', (b, RIGHT-.1, lo), (x1, RIGHT, hi), white)]
    frame = K.material('window_frame', (.10, .10, .115), .5)
    parts += [K.box('sky', (a, RIGHT-.099, lo), (b, RIGHT-.090, hi), K.material('study_sky', (.80, .88, .95), .5, emit=2.2)),
              K.box('trees', (a, RIGHT-.0898, lo), (b, RIGHT-.086, .36), K.material('study_trees', (.42, .50, .40), .8, emit=1.3))]
    parts += [K.box(f'frame_{i}', p, q, frame) for i, (p, q) in enumerate((((a, RIGHT-.080, lo), (b, RIGHT-.030, lo+.035)),
            ((a, RIGHT-.080, hi-.035), (b, RIGHT-.030, hi)), ((a, RIGHT-.080, lo+.0352), (a+.035, RIGHT-.030, hi-.0352)),
            ((b-.035, RIGHT-.080, lo+.0352), (b, RIGHT-.030, hi-.0352)),
            ((-.27, RIGHT-.080, lo+.0352), (-.24, RIGHT-.030, hi-.0352))))]
    parts += [K.box('radiator', (-.80, RIGHT+.001, -.55), (.36, RIGHT+.060, -.06), K.material('radiator_cream', (.62, .60, .55), .5), .004, 2),
              K.box('sill', (a-.03, RIGHT+.0005, lo-.030), (b+.03, RIGHT+.045, lo-.004), paper, .003, 1)]
    parts += [K.box('floor', (x0-.1, RIGHT-.2, ground-.08), (x1+.1, far+.1, ground), K.material('study_carpet', (.085, .085, .085), .95)),
              K.box('ceiling', (x0-.1, RIGHT-.1, h), (x1+.1, far+.1, h+.08), white)]
    parts += [K.box('door', (-.10, far-.045, ground+.002), (.80, far-.001, 1.20), K.material('door_white', (.72, .74, .77), .5), .003, 1),
              K.box('mirror', (.10, far-.052, -.25), (.45, far-.0455, .80), K.material('mirror_dark', (.18, .20, .23), .1, .5)),
              K.box('door_edge', (.4300, LEFT-.004, ground), (.4498, LEFT+.104, h-.002), dark)]
    for i, (x, r, c) in enumerate(((.612, .024, (.28, .03, .04)), (.836, .024, (.30, .22, .32)))):
        parts += [K.box(f'ribbon_{i}', (x-.014, LEFT-.0030, .185), (x+.014, LEFT-.0006,
                                        .640-.18*i), K.material(f'ribbon_{i}', c, .6)), K.move(K.revolve(f'medal_{i}',
                                        [(0, 0), (.029, 0), (.029, .003), (0, .003)],
                                        K.material('medal_grey', (.13, .13, .14), .4, .6), 36), (x, LEFT-.0006, .160), (90,
                                        0, 0))]
    parts.append(K.move(K.revolve('tin', [(0, 0), (.046, 0), (.048, .003), (.048, .172), (.044, .175), (0, .175)],
                                  K.material('tin_black', (.028, .026, .028), .55), 48), (.885, .440, .0004)))
    parts.append(K.move(K.box('receipt', (0, 0, 0), (.075, .165, .0006), paper), (.700, .330, .0004), (0, 0, 22)))
    if pad:
        parts += [K.move(K.box('notepad', (0, 0, 0), (.200, .165, .006), paper, .0008, 1), (.445, -.700, .0004),
                         (0, 0, 9)), K.sweep('pen', [(.500, -.600, .0112), (.590, -.560, .0112)], K.circle(.0045, 12),
                         K.material('pen_navy', (.02, .025, .07), .4), up=(0, 0, 1))]
    if cutlery:
        fork = [(.455, .080, .0030), (.500, .072, .0060), (.560, .085, .0105), (.600, .098, .0060), (.622, .104, .0030)]
        parts.append(K.sweep('fork', K.smooth(fork, 4), K.oval(0, 0, .0045, .0011, .0011, 3, 12), steel, up=(0, 0, 1)))
        foil = [[(.580+.100*s-.72*w, .262+.084*s+w*.75, q) for w, q in ((-.022, .0004), (.022, .0004),
                  (.021, .006+.003*sin(9*s)), (.0, .011+.002*sin(14*s)),
                  (-.021, .005+.003*cos(8*s)))] for s in np.linspace(0, 1, 14)]
        parts.append(K.loft('wrapped_fork', foil, K.material('wrap_clear', (.70, .73, .75), .3)))
    if mail:
        x, y, turn = mail
        blue = K.material('mail_blue', (.05, .16, .42), .55)
        bag = [K.box('mail', (-.1588, -.1205, 0), (.1588, .1205, .0012), paper, .0004, 1),
               *[K.box(f'mail_edge_{i}', (-.150, q-.004, .00121), (.150, q+.004, .0014), blue) for i, q in enumerate((-.112, .112))],
               K.box('mail_label', (-.060, -.055, .00121), (.070, .040, .0014), K.material('mail_grey', (.70, .71, .73), .7)),
               *[K.box(f'mail_line_{i}', (-.050, -.040+.016*i, .00141), (.020+.012*(i % 3), -.036+.016*i, .0015), dark) for i in range(5)]]
        parts += [K.move(q, (x, y, .0003), (0, 0, turn)) for q in bag]
    return parts+lamps([(-.35, .0)], h-.03)
