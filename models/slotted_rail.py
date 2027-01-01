"""Post on a slotted aluminium rail (scene post_on_rail): rail, post with two angle brackets, screw, hammer nut, hexagon driver and its stand. Lengths in metres.
Profile 40 x 40 with 8 mm slots as makers print it: opening 8.2, lips 4.5 thick, room of 20 mm below them, 12.8 deep in all."""
from math import atan2, cos, pi, sin, sqrt

from models import kit as K
from models.metric_thread import auto_sectors, metric_stud, tooth

RAIL, PLATE, LIP = .040, .005, .0045                     # height of the rail, thickness of the bracket's foot, of the slot's lips
D, PITCH, PLAY = .006, .001, .00015
RT = D/2-3*sqrt(3)*PITCH/16


def alu():
    return K.material('pipette_rail_alu', (.72, .74, .76), .32, .75)


def black():
    return K.material('pipette_rail_black', (.045, .047, .05), .5)


def steel():
    return K.material('pipette_rail_steel', (.50, .51, .54), .33, .8)


@K.model
def slotted_rail():
    """Rail along x, 260 mm long, both ends closed by black caps. Foot at z = 0."""
    a, h = .020, RAIL
    side = lambda s: [(s*a, .0159), (s*(a-.009), .0159), (s*(a-.009), .0241), (s*a, .0241)]
    right, left = side(1), side(-1)[::-1]
    top = [(a, h), (.0041, h), (.0041, h-LIP), (.0100, h-LIP), (.0100, h-.0110), (.0080, h-.0128), (-.0080, h-.0128),
           (-.0100, h-.0110), (-.0100, h-LIP), (-.0041, h-LIP), (-.0041, h), (-a, h)]
    bar = K.extrude('rail', [(-a, 0), (a, 0)]+right+top+left, -.130, .130, alu(), axes='yzx')
    return [bar, *[K.box(f'cap{s}', (min(s*.130, s*.134), -a, 0), (max(s*.130, s*.134), a, h), black(), .0008) for s in (-1, 1)]]


@K.model
def slotted_post():
    """Upright of the same profile, 200 mm, with an angle bracket on either side (+x, -x); holes of the feet at x = +-40 mm. The feet stand on z = 0."""
    a = .020
    q = [(a, -.0041), (a-.009, -.0041), (a-.009, .0041), (a, .0041)]
    ring = [(-a, -a)]
    for k in range(4):
        c, s = [(0, -1), (1, 0), (0, 1), (-1, 0)][k]
        ring += [(c*x-s*y, s*x+c*y) for x, y in q]+([(a, -a), (a, a), (-a, a)][k:k+1])
    parts = [K.extrude('post', ring, 0, .200, alu()), K.box('cap', (-a, -a, .200), (a, a, .204), black(), .001)]
    cast = K.material('pipette_rail_cast', (.60, .62, .64), .5, .55)
    for s in (1, -1):
        foot = K.box('foot', (.0200, -.018, 0), (.0600, .018, PLATE), cast)
        K.cut(foot, K.move(K.revolve('hole', [(0, -.01), (.0037, -.01), (.0037, .02), (0, .02)], cast, 20), (.040, 0, 0)))
        back = K.box('back', (.0200, -.018, PLATE), (.0245, .018, .040), cast)
        walls = [K.extrude('wall', [(.0245, PLATE), (.0600, PLATE), (.0600, .0075), (.0265, .040), (.0245, .040)], y,
                           y+.0035, cast, axes='xzy') for y in (-.018, .0145)]
        head = K.move(K.revolve('fixed', [(0, 0), (.0050, 0), (.0050, .0040), (.0040, .0048), (0, .0048)], steel(), 20), (.0245, 0, .030), (0, 90, 0))
        parts += [K.move(p, rot=(0, 0, 0 if s > 0 else 180)) for p in (foot, back, *walls, head)]
    return parts


@K.model
def slot_screw():
    """M6 x 16 cap screw, +z from the head to the tip, z = 0 under the head; hexagon of 5.15 mm with a small countersink."""
    m = steel()
    long = .016
    head = K.revolve('head', [(0, -.006), (.0046, -.006), (.0050, -.0056), (.0050, 0), (0, 0)], m, 30)
    mouth = K.revolve('mouth', [(0, -.0061), (.0037, -.0061), (.0029, -.0051), (0, -.0051)], black(), 24)
    recess = K.extrude('recess', K.hexagon(.00515), -.0055, -.0024, black())
    parts = metric_stud(d=D, pitch=PITCH, length=long)
    for o in parts:
        o.data.materials.clear()
        o.data.materials.append(m)
    return [*parts, K.cut(K.cut(head, mouth), recess)]


@K.model
def hammer_nut():
    """Hammer nut: collar 7 x 7 x 3 with two round corners (z 0 to 3), below it the hammer 7 x 16 x 5 along x. Built to be turned over, z down, the screw comes in at z = 0.
    In the slot it can turn by a quarter clockwise, seen from above, then the square corners stand against the walls."""
    m, w = K.material('pipette_rail_zinc', (.66, .66, .62), .38, .7), .0035
    r = RT+PLAY
    bore = r+.25*PITCH
    n = auto_sectors(bore)
    def ray(a, hx, hy):
        return min(hx/max(1e-9, abs(cos(a))), hy/max(1e-9, abs(sin(a))))
    def outer(a, z):
        if z < .003:
            q = int((a % (2*pi))//(pi/2))
            return w if q in (0, 2) else ray(a, w, w)    # (+,+) and (-,-) here are (+,-) and (-,+) from above
        return ray(a, .0080, w)
    ang = sorted(set([2*pi*i/n for i in range(n)]+[pi/4+k*pi/2 for k in range(4)]+[s*atan2(w, .008)+k*pi for s in (1, -1) for k in (0, 1)]))
    bm = K.bmesh.new()
    rings = []
    for a in ang:
        o1, o2 = outer(a, 0), outer(a, .004)
        pts = [(bore, 0), (o1, 0), (o1, .003), (max(o2, o1), .003) if o2 > o1+1e-6 else (o1, .0031), (max(o2, 0), .008), (bore, .008)]
        rings.append([bm.verts.new((x*cos(a), x*sin(a), z)) for x, z in pts])
    for A, B in zip(rings, rings[1:]+rings[:1]):
        for i in range(6):
            bm.faces.new((A[i-1], A[i], B[i], B[i-1]))
    return [K._object('nut', bm, m), tooth(r, PITCH, .008, True, m, n, d=D, play=PLAY)]


@K.model
def hex_driver():
    """Hexagon driver, 5 mm, 250 mm long, tip at z = 0; red handle with six flats, 26 mm across, from 150 mm on."""
    red = K.material('pipette_rail_red', (.72, .045, .05), .4)
    f = .026/sqrt(3)
    loop = lambda k, z: [(k*f*cos(i*pi/3), k*f*sin(i*pi/3), z) for i in range(6)]
    return [K.extrude('bit', K.hexagon(.005), 0, .012, steel(), .0001, 1),
            K.revolve('shaft', [(0, .010), (.0030, .010), (.0030, .152), (0, .152)], steel(), 20),
            K.loft('handle', [loop(.55, .148), loop(1, .160), loop(1, .240), loop(.75, .250)], red)]


@K.model
def slotted_driver_stand():
    """Wooden block 60 x 60 x 95 mm with a hole for the driver, 9.5 mm wide, open wider at its mouth."""
    wood = K.material('pipette_rail_wood', (.62, .44, .26), .6)
    block = K.box('block', (-.030, -.030, 0), (.030, .030, .095), wood, .002)
    return [K.cut(block, K.revolve('hole', [(0, .015), (.00475, .015), (.00475, .089), (.0090, .0955), (0, .0955)], black(), 24))]


@K.model
def rail_bench():
    """Light grey plate under the rail on a dark bench, a wall behind, light."""
    return [K.box('top', (-.75, -.65, -.03), (.75, .75, -.006), K.material('rail_bench', (.20, .22, .24), .6), .003),
            K.box('plate', (-.26, -.24, -.006), (.26, .20, 0), K.material('pipette_rail_plate', (.42, .45, .48), .5), .001),
            K.box('wall', (-1.4, .95, -.75), (1.4, .98, 1.6), K.material('pipette_rail_wall', (.55, .57, .58), .8)),
            K.box('light', (-.55, -.45, 1.45), (.55, .40, 1.46), K.material('pipette_rail_light', (1, 1, 1), emit=15))]
