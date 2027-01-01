"""Electric toothbrush, brush head and travel case."""
from math import asin, degrees, pi, radians
import numpy as np

from models import kit as K


def _points(ob, x=(), y=(), z=()):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for axis, places in enumerate((x, y, z)):
        n = [0, 0, 0]
        n[axis] = 1
        for p in places:
            c = [0, 0, 0]
            c[axis] = p
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=c, plane_no=n)
    bm.to_mesh(ob.data)
    bm.free()
    return ob

LONG, WIDE, RIM, WALL, SIDE = .215, .0602, .0235, .0012, .0006  # half case: length, width, rim height, wall, crease offset
SLOT, DISC = .0445, .2010                                        # head slot x-center and brush disc y
GROOVE, AXIS = .0190, .0072                                      # handle groove x, head axis z above table


def _half(name, mat):
    """Open half shell: upright long walls with rounded floor corners."""
    def outline(a, b, z, r, top):
        return [(a, top), *K.arc(a+r, z+r, r, 180, 270, 7), *K.arc(b-r, z+r, r, 270, 360, 7), (b, top)]
    ob = K.extrude(name, outline(SIDE, SIDE+WIDE, 0, .0105, RIM), 0, LONG, mat, axes='xzy')
    K.cut(ob, K.extrude('inside', outline(SIDE+WALL, SIDE+WIDE-WALL, WALL, .0093, RIM+.01), WALL, LONG-WALL, mat, axes='xzy'))
    return ob


def _rib(name, y, r, mat):
    """Rib across the floor with a handle trough and head notch of radius r."""
    top, g = .0125, .0130
    m, q = .0006, .0099  # foot and ends lie in the middle of the shell wall
    e = degrees(asin((.0152-top)/g))
    line = [*K.arc(SIDE+m+q, m+q, q, 180, 270, 7), *K.arc(SIDE+WIDE-m-q, m+q, q, 270, 360, 7),
            (SIDE+WIDE-m, top), (SLOT+r+.0022, top), *K.arc(SLOT, AXIS, r, 0, -180, 9), (SLOT-r-.0022, top),
            *K.arc(GROOVE, .0152, g, -e, -180+e, 11), (SIDE+m, top)]
    return K.extrude(name, line, y, y+.0014, mat, axes='xzy')


@K.model
def toothbrush_case(q0=180.):
    """Cloudy plastic travel case, two half shells hinged on the y-axis at rim height (z = 0 table).
    Ribbed half on +x; lid shut at 0 deg, open on -x at 180 deg; head slots at +y."""
    cloudy, dark = K.material('plotter_cloudy', (.90, .90, .93), .28, clear=.80), K.material('plotter_sign', (.10, .10, .12), .5)
    case = _half('case', cloudy)
    xs, ys = (.0123, .0203, .0303, .0403, .0487), np.arange(.0117, .21, .0121)
    _points(case, x=xs, y=ys, z=(.0131, .0183))
    for y, r in ((.1411, .0066), (.1680, .0052)):
        K.join(case, _rib('rib', y, r, cloudy))
    for x in (SLOT, .0165):  # low wall round each slot, open towards the rib
        a, b = .0078, .0092
        ring = [(x+a, .1690), (x+b, .1690), *K.arc(x, DISC, b, 0, 180, 13),
                (x-b, .1690), (x-a, .1690), *K.arc(x, DISC, a, 180, 0, 13)]
        K.join(case, K.extrude('slot', ring, .00105, .0070, cloudy))
    lid = K.move(K.move(_half('lid', cloudy), rot=(0, 180, 0)), (2*SIDE+WIDE, 0, 2*RIM+.0004))
    for y in (.055, .150):  # two latch tabs over the rim
        tab = K.box('tab', (SIDE+WIDE-.0004, y, RIM+.0008), (SIDE+WIDE+.0018, y+.010, RIM+.0060), cloudy)
        hook = K.box('hook', (SIDE+WIDE+.0004, y+.0004, RIM-.0030), (SIDE+WIDE+.0016, y+.0096, RIM+.0020), cloudy)
        K.join(lid, K.join(tab, hook))
    _points(lid, x=xs, y=ys, z=(.029, .034))
    sign = K.tube('sign', .0062, .0078, 2*RIM, 2*RIM+.0007, dark, 32, (.0307, .120, 0))
    lid = K.move(K.join(lid, sign), (0, 0, -RIM-.0004))  # drawn round its hinge
    lid.name = 'lid'
    lid.location = (0, 0, RIM+.0004)
    return [case, lid], {'lid': dict(joint='hinge', axis=[0., -1., 0.], limits=[0., pi], q0=radians(q0))}


@K.model
def brush_head():
    """Round electric toothbrush head (71 mm) along +y; open end with blue ring at y = 0, bristles +z."""
    white, blue = K.material('plotter_head', (.93, .93, .92), .3), K.material('plotter_ring', (.10, .30, .70), .35)
    green, light = K.material('plotter_green', (.45, .75, .10), .7), K.material('plotter_bristle', (.72, .88, .92), .7)
    rod = K.move(K.revolve('rod', K.mm([
        (0, 10), (3, 10), (3.2, 0), (6.2, 0), (6.6, .5), (6.6, 2.8), (6, 3.2),
        (6, 8), (6, 14), (5.3, 20), (4.7, 26), (4.5, 32), (4.4, 38), (4.4, 44),
        (4.3, 50), (4.3, 58), (0, 60)]), white, 28), rot=(-90, 0, 0))
    disc = K.move(K.revolve('disc', K.mm([
        (0, -5.7), (5.5, -5.7), (6.6, -4.6), (6.8, -2), (6.8, 2.4), (6.4, 3.2), (0, 3.2)]), white, 28), (0, .0640, 0))
    K.join(rod, disc)
    hair = K.revolve('hair', K.mm([(0, 2.8), (6.1, 2.8), (6.3, 10.5), (5.5, 11.2), (0, 10.4)]), light, 24)
    K.paint(hair, green, lambda c, n: abs(c[1]) > .0034)
    K.join(rod, K.move(hair, (0, .0640, 0)))
    K.paint(rod, blue, lambda c, n: c[1] < .0031 and c[0]**2+c[2]**2 > .0055**2)
    return [rod]


@K.model
def travel_toothbrush():
    """Electric toothbrush handle (188 mm) along +y; foot at y = 0, shaft at +y, button towards +z."""
    white, teal = K.material('plotter_handle', (.93, .94, .94), .32), K.material('plotter_teal', (.42, .74, .80), .4)
    steel, grey = K.material('plotter_shaft', (.72, .73, .74), .25, .85), K.material('plotter_button', (.80, .82, .84), .3)
    body = ([(0, 0), (.0125, 0), (.0140, .0015)]
            + [(.0140, y) for y in np.arange(.010, .111, .010)]
            + K.mm([(13.7, 120), (12.7, 130), (11.4, 140), (10.4, 150), (9.5, 160),
                    (8.5, 164), (5, 166), (4.6, 173), (0, 173.5)]))
    ob = K.move(K.revolve('handle', body, white, 40), rot=(-90, 0, 0))
    K.paint(ob, teal, lambda c, n: c[1] > .155 or (n[2] > .55 and c[1] > .012))
    button = K.move(K.revolve('button', K.mm([(0, 10), (5.5, 10), (5.5, 14.1), (4.8, 14.5), (0, 14.5)]), grey, 24),
                    (0, .105, 0))
    shaft = K.move(K.revolve('shaft', K.mm([(0, 170), (1.9, 170), (1.9, 187), (1.4, 188), (0, 188)]), steel, 14),
                   rot=(-90, 0, 0))
    K.join(ob, button)
    K.join(ob, shaft)
    return [ob]


@K.model
def pine_table(size=(1.5, .86), top=.032, height=.74):
    """Reddish pine table; top at z = 0, origin at middle of near edge."""
    from models.kitchen_robot_stand import _strips
    wood = K.material('plotter_pine', rough=.42, image=_strips(K.TEX/'plotter_pine.jpg', [.80, .50, .34], [.71, .41, .26], 5, 1, 9, .9))
    x, y = size[0]/2, size[1]
    parts = [K.slab('top', (-x, 0, -top), (x, y, 0), wood, .60)]
    for i, (a, b) in enumerate(((-x+.05, .05), (x-.12, .05), (-x+.05, y-.12), (x-.12, y-.12))):
        parts.append(K.slab(f'leg_{i}', (a, b, -height), (a+.07, b+.07, -top-.0002), wood, .60))
    return parts


@K.model
def canister():
    """Coffee bean canister with white lid."""
    beans, white = K.material('plotter_beans', (.10, .055, .035), .5), K.material('plotter_canister_lid', (.90, .90, .90), .4)
    return [K.box('beans', (-.055, -.055, .0002), (.055, .055, .170), beans, .008, 2),
            K.box('lid', (-.058, -.058, .1702), (.058, .058, .195), white, .006, 2)]


@K.model
def toothbrush_white_room(x0=-1.9, x1=2.0, y0=-2.2, y1=.62, floor=-.74, h=1.75):
    """Plain white room with lamps and pale floor."""
    from models.room import lamps
    wall, ground = K.material('plotter_wall', (.80, .80, .79), .8), K.material('plotter_ground_2', (.52, .47, .42), .6)
    parts = [K.box(n, lo, hi, m) for n, lo, hi, m in [
        ('floor', (x0-.2, y0-.2, floor-.1), (x1+.2, y1+.2, floor), ground),
        ('back', (x0, y1, floor), (x1, y1+.2, h), wall),
        ('near', (x0, y0-.2, floor), (x1, y0, h), wall),
        ('left', (x0-.2, y0-.2, floor), (x0, y1+.2, h), wall),
        ('right', (x1, y0-.2, floor), (x1+.2, y1+.2, h), wall),
        ('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall),
    ]]
    return parts + lamps([(-.7, -.7), (.8, -.7)], h)
