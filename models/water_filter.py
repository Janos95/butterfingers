"""Tabletop gravity water filter in its loose parts: white foot, two clear tanks, collar frame, ring, cartridge, dome filter, dish and lid.
All numbers in mm at 0.6 of the real size. Every part has its origin where it touches the part below; the round front looks to -y."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, filter_textures as finish
from models.processor_and_chess import rows
from models.threads import ridge

FOOT, SHOULDER, LOW, UP = 46., 34., 108., 106.         # height of the foot, of the shoulder on the lower tank, of the two tanks
SKIRT, PLATE, LIP = 12., 4., 11.                       # collar: skirt below its plate, plate, lip above it
FLOOR = 32.                                            # hollow under the floor of the upper tank
TAP = 45.                                              # height of the tap's hole over the shoulder of the lower tank
TURN = 1.833                                           # the tap's thread is cut so that its spout points down when tight, if the nut's flats are square to the tank
THREAD = dict(tap=(4., -15.5, -7., -31.), dome=(4.4, -12.5, -4., -20.))        # pitch, lowest crest, near and far end of the nut


def mm(p):
    return [(a/1e3, b/1e3) for a, b in p]


def _half():
    """Right half of the D from the middle of the back to the middle of the front."""
    p = [(0, 76), (16, 76), (32, 76), (48, 76), (64, 76)]
    p += [(66+12*sin(a), 64+12*cos(a)) for a in np.linspace(pi/10, pi/2, 5)]
    p += [(78, y) for y in (50, 36, 22, 8, -6, -20, -32)]
    return np.array(p+[(77, -41), (73, -48), (66, -53), (57, -57), (46, -62.5), (32, -68.5), (16, -72.5), (0, -74)], float)


def outline(inset, z=None):
    """The D (156 wide, 150 deep) made smaller by `inset`, clockwise seen from below = counter-clockwise from above."""
    h = _half()
    p = np.concatenate([h, h[-2:0:-1]*[-1, 1]])[::-1]
    t = np.roll(p, -1, 0)-np.roll(p, 1, 0)
    n = np.stack([t[:, 1], -t[:, 0]], 1)/np.linalg.norm(t, axis=1)[:, None]          # outwards
    q = (p-n*inset)/1e3
    return [tuple(a) for a in q] if z is None else [(a, b, z/1e3) for a, b in q]


def vessel(name, prof, mat):
    return K.loft(name, [outline(i, z) for i, z in prof], mat)


def slab(name, inset, z0, z1, mat, r=0.):
    return K.extrude(name, outline(inset), z0/1e3, z1/1e3, mat, r/1e3, 2)


def _mats():
    return K.material('water_filter_white', (.978, .966, .945), .23), K.material('water_filter_clear', (.925, .885, .999),
                      .075, clear=.965), K.material('water_filter_cream', (.956, .918, .846), .28)


@K.model
def filter_foot():
    white, _, _ = _mats()
    ob = vessel('foot', [(-3, 0), (-3, 2), (-2.5, 14), (-1, 24), (-1, 40), (-2, FOOT-1.5), (-1, FOOT), (3.5, FOOT), (5, FOOT-1.5), (5, 40), (5, 22), (5, 5), (6, 4)], white)
    return [finish.moulding(ob, 0, FOOT, [3, 22, 42])]+finish.badge([K.box(f'name_{k}', ((-14+5*k)/1e3, -.0778, .033), ((-11+5*k)/1e3, -.0745, .038), white, .0003, 1) for k in range(6)])


def stud(name, mat, start=0.):
    """The thread on the stub of tap or dome filter; `nut` is what goes on it, both in one frame when tight."""
    pitch, low, _, _ = THREAD[name]
    return ridge('thread', .008, .001, .0022, pitch/1e3, 1.5, start, low/1e3, mat, down=True)


def nut(name, mat, start=0.):
    pitch, low, near, far = THREAD[name]
    ob = K.extrude('nut', K.hexagon(.024), far/1e3, near/1e3, mat, .0006, 1)
    K.cut(ob, K.extrude('bore', K.circle(.0094, 48), (far-2)/1e3, (near+2)/1e3, mat))
    return [ob, ridge('thread', .0094, -.001, .0022, pitch/1e3, 1.5, start, low/1e3, mat, down=True, face=near/1e3)]


@K.model
def filter_low():
    """Lower tank: its narrow part goes into the foot, its shoulder rests on it. Origin on the shoulder. The hole for the tap is in its front."""
    _, clear, _ = _mats()
    s, h = -SHOULDER, LOW-SHOULDER
    ob = vessel('tank', [(10, s), (8.5, s+1.5), *[(8.2-.9*k/4, s+4+k*6) for k in range(5)], (7, -1.5), (6, 0), (1, 0), (0, 1), *[(-.5, 4+k*(h-6)/5) for k in range(6)], (-.5, h-.5), (0, h), (2, h), (2.5, h-.5),
                         *[(2.5, 5+k*(h-8)/5) for k in range(5, -1, -1)], (3.4, 1.5), (9.5, -2), *[(10.7-.9*k/4, s+4+k*6) for k in range(4, -1, -1)], (12, s+3)], clear)
    boss = K.move(K.extrude('boss', K.circle(.0135, 48), -.077, -.070, clear, axes='xzy'), (0, 0, TAP/1e3))
    for o in (ob, boss):
        K.cut(o, K.move(K.extrude('hole', K.circle(.0103, 48), -.09, -.05, clear, axes='xzy'), (0, 0, TAP/1e3)))
    return [finish.tank(ob, h/1e3), boss]


def _spout_section():
    """Keep the original 12 corners. Halfway to the next, raise the flat by 0.09 mm.

    The full circle would be 0.143 mm outside the old face at that point.
    """
    middle = .0042*cos(pi/12)+.00009
    old = K.circle(.0042, 12)
    between = K.circle(middle, 24)[1::2]
    return [p for pair in zip(old, between) for p in pair]


@K.model
def filter_tap():
    """Tap. Its stub points down (-z) and goes through the wall, the face at z = 0 lies on it; the spout points to +x."""
    steel = K.material('filter_tap', (.86, .865, .87), .175, .91)
    white, _, _ = _mats()
    seal = K.material('water_filter_washer', (.52, .51, .55), .56)
    stub = K.revolve('stub', mm([(0, -18), (7, -18), (8, -17), (8, -8), (8, 0), (13.4, 0), (14, .6), (14, 3), (13.4, 3.6), (0, 3.6)]), white, 48)
    K.paint(stub, seal, lambda p, n: p.z < .0005 and p.x*p.x+p.y*p.y > .008**2)
    return [stub, stud('tap', steel, TURN),
            K.box('body', (-.010, -.012, .003), (.010, .012, .026), white, .0012, 2),
            K.sweep('spout', K.smooth([(.006, 0, .014), (.018, 0, .014), (.027, 0, .013), (.033, 0, .009), (.035, 0, .001)], 4), _spout_section(), steel, up=(0, 1, 0)),
            finish.lever(K.box('lever', (-.026, -.004, .0245), (.008, .004, .029), steel, .001, 1))]


@K.model
def filter_tap_nut():
    return nut('tap', K.material('water_filter_nut', (.92, .92, .90), .45))


@K.model
def filter_dome_nut():
    return nut('dome', K.material('water_filter_greynut', (.40, .43, .47), .45))


@K.model
def filter_collar():
    """Frame between the tanks. Origin on the underside of its plate, which rests on the lower tank's edge."""
    _, _, cream = _mats()
    ob = slab('collar', -6.5, -SKIRT, PLATE+LIP, cream, 1.5)
    K.cut(ob, slab('below', -3.3, -SKIRT-5, 0, cream))
    K.cut(ob, slab('above', 6., PLATE, PLATE+LIP+5, cream))
    K.cut(ob, K.extrude('hole', K.circle(.051, 72), -.01, .02, cream))
    ring = K.revolve('ring', mm([(25.5, -8), (48.6, -8), (49.4, -7), (49.4, -3), (49.4, 0), *[(r, 0) for r in (53, 57, 59.4)], (60, .6), (60, 2.4), (59.4, 3), *[(r, 3) for r in (54, 48, 43)], (39, 3), (38.6, 3.4), (38.6, 6), (38.6, 9), (38.6, 12.4), (38, 13), (33.6, 13), (33, 12.4), (33, 9), (33, 6), (33, 3), (33, -1), (29, -1), (25.5, -1), (25.5, -4.5)]), cream, 96)
    return [finish.moulding(ob, -SKIRT, PLATE+LIP, [-9.5, 12], '#f5ebd9'), K.move(ring, (0, 0, PLATE/1e3))]


@K.model
def filter_cartridge():
    """Black filter cartridge with its flange (origin on its underside) and the knob on top."""
    white, _, _ = _mats()
    black = K.material('water_filter_coal', (.082, .075, .094), .36)
    ob = K.revolve('cartridge', mm([(0, -60), (10, -60), (17, -60), (20.5, -58.6), (22.8, -55.8), (23.6, -52), *[(23.6, z) for z in rows(-46, -8, 7)], (23.6, 0), (27, 0), (31, 0), (31.4, .5), (31.4, 2.5), (31, 3), (26, 3), (20, 3), (10.4, 3), (10, 3.6), (10, 8), (10, 13), (9.2, 14), (0, 14)]), black, 64)
    band = K.revolve('band', mm([(23.4, -51), (23.9, -51), (23.9, -38), (23.4, -38)]), white, 64)
    return finish.cartridge(ob, band)


@K.model
def filter_up():
    """Upper tank: rests on its lower edge (origin), its floor lies FLOOR higher and has a hole in the middle with a low ring around it."""
    _, clear, _ = _mats()
    ob = vessel('tank', [(3.5, FLOOR), (2.5, FLOOR-1), (2.5, 24), (3, 20), (10, 17), (10.6, 14), (10.6, 5), (10.4, .5), (10, 0), (8.6, 0), (8, .5), (8, 6), (8, 13), (7, 15), (2, 17), (0, 19), *[(0, 20+k*(UP-22)/8) for k in range(9)], (0, UP-.5), (.5, UP), (2, UP), (2.5, UP-.5), *[(2.5, FLOOR+8+k*(UP-FLOOR-12)/6) for k in range(6, -1, -1)], (3.5, FLOOR+4)], clear)
    K.cut(ob, K.extrude('hole', K.circle(.0103, 48), .005, .05, clear))
    return [finish.tank(ob, UP/1e3), K.revolve('seat', mm([(34, FLOOR+3.5), (36, FLOOR+3.5), (36, FLOOR+6.5), (34, FLOOR+6.5)]), clear, 64)]


@K.model
def filter_dome():
    """White ceramic dome filter on its grey base, whose stub goes through the hole. Origin on the underside of the base."""
    ceramic, grey = finish.ceramic(), K.material('water_filter_grey', (.58, .57, .61), .36)
    return [K.revolve('base', mm([(0, -14.5), (7, -14.5), (8, -13.5), (8, -5), (8, 0), *[(r, 0) for r in (12, 20, 27)], (30.4, 0), (31, .6), (31, 3.4), (30.4, 4), (24, 4), (0, 4)]), grey, 64), stud('dome', grey),
            K.revolve('dome', mm([(0, 3.8), (26, 3.8), *[(27, z) for z in rows(5, 48, 6)], *[(27*cos(a), 48+15*sin(a)) for a in np.linspace(.2, pi/2-.15, 7)], (0, 63)]), ceramic, 64)]


@K.model
def filter_dish():
    """Round white dish with a grid lid, full of mineral stones. Origin underneath."""
    white, _, _ = _mats()
    hole = K.material('water_filter_slot', (.965, .95, .92), .32)
    parts = [K.revolve('dish', mm([(0, 0), (12, 0), (24, 0), (33, 0), (35, 1), (36, 3), (36, 9), (36, 15), (35, 17.4), (33, 18), (24, 18), (12, 18), (0, 18)]), white, 64)]
    K.paint(parts[0], finish.dish(), lambda p, n: p.z > .0179 and n.z > .98)
    K.fit_uv(parts[0], (-.036, -.036), (.036, .036))
    for k in range(12):
        parts.append(K.move(K.box(f'slot_{k}', (.012, -.0011, .0176), (.029, .0011, .0182), hole), rot=(0, 0, 30*k)))
    return parts


@K.model
def filter_lid():
    """Lid. Origin on the underside of its plate, which rests on the upper tank's edge; its skirt hangs 11 below, a square knob stands on it."""
    white, _, _ = _mats()
    ob = slab('lid', -4.6, -11, 4, white, 2.)
    K.cut(ob, slab('below', -1.6, -16, 0, white))
    return [finish.moulding(ob, -11, 4, [-8.5]),
            finish.lid(K.extrude('step', [(.74*x, .74*y) for x, y in outline(0)], .0035, .007, white, .001, 2)),
            K.box('knob', (-.019, -.019, .0065), (.019, .019, .021), white, .003, 2)]


@K.model
def filter_table():
    """Low brown wooden table, z = 0 is its top."""
    wood = finish.veneer()
    legs = [K.box(f'leg_{i}{j}', (x-.03, y-.03, -.60), (x+.03, y+.03, -.0302), wood, .003,
                  1) for i, x in enumerate((-.35, .38)) for j, y in enumerate((-.31, .20))]
    top = K.box('top', (-.41, -.37, -.03), (.44, .26, 0), wood, .006, 3)
    return [K.fit_uv(top, (-.412, -.372), (.442, .262)), *[K.box_uv(o, .63) for o in legs]]


@K.model
def filter_box():
    """The red carton that lies on the table in the film; here the upper tank lies on it, so that a hand can turn beside it."""
    return finish.carton()
