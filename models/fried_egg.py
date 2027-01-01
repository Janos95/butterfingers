"""Rough models for the fried egg. CaryX Everyday Ego sample (CC BY 4.0), clip EA1-0026, 146 to 160 s.
Scale: the raw egg beside the plate is 45 mm thick. Wok 330 mm across inside, blade 95 x 75 mm, strap 15 mm, orange handle 120 mm, clear plate 200 mm."""
from math import cos, pi, radians, sin, sqrt

from models import kit as K

R, OPEN, UP = .1908, .165, .100                          # wok: radius of its bowl, half its opening, height of its lowest inner point above the counter
BLADE, BEND, STRAP, HANDLE = .075, 42., .130, .120       # spatula: length of the blade, angle of the strap to the blade, lengths


@K.model
def wok():
    """Grey wok. Origin on the counter below its middle, where the stove below (flat_stove) carries it; its handle to -x."""
    return _wok()[:2]


@K.model
def flat_stove():
    """Flat gas stove with a trivet of four arms, for wok."""
    return _wok(False)


def _wok(wok=True):
    iron, steel = K.material('egg_iron', (.36, .36, .35), .38, .55), K.material('flat_stove', (.70, .71, .72), .3, .7)
    black, blue = K.material('egg_black', (.03, .03, .03), .5), K.material('egg_glass', (.05, .16, .24), .15)
    w, c, n = .0025, UP+R, 26
    inner = [(R*sin(a), c-R*cos(a)) for a in (k*(1.0464)/n for k in range(n, 0, -1))]          # asin(.165/.1908) = 1.046
    outer = [((R+w)*sin(a), c-(R+w)*cos(a)) for a in (k*(1.0464)/n for k in range(1, n+1))]
    if not wok:
        return _stove(w, c, steel, black, blue)
    wok = K.revolve('wok', [(0, UP-w)]+outer+[(outer[-1][0]+.002, inner[0][1]+.001), (inner[0][0]+.001, inner[0][1]+.001)]+inner+[(0, UP)], iron, 96)
    parts = [wok]
    z = UP+.080
    parts.append(K.sweep('wok_handle',
                         [(-.157, 0, z), (-.180, 0, z+.006), (-.21, 0, z+.014), (-.25, 0, z+.024), (-.30, 0, z+.036)],
                         K.circle(.011, 12), black, (0, 0, 1)))
    return parts


def _stove(w, c, steel, black, blue):
    parts = []
    parts.append(K.box('stove', (-.21, -.17, .004), (.21, .17, .066), steel, .006, 3))
    parts.append(K.box('stove_front', (.2101, -.165, .010), (.2125, .165, .060), blue, .0005, 1))
    parts.append(K.revolve('burner', [(0, .0661), (.045, .0661), (.045, .076), (.040, .080), (0, .080)], black, 40))
    for k in range(4):
        a = pi/4+pi/2*k
        h = c-sqrt((R+w+.0004)**2-.075**2)                # the trivet's arms carry the wok 75 mm from its middle
        parts.append(K.move(K.box(f'trivet_{k}', (.0750, -.0035, .0661), (.150, .0035, h-.0035), black, .001, 1), rot=(0, 0, 45+90*k)))
        parts.append(K.move(K.box(f'trivet_tip_{k}', (.0750, -.0035, h-.0036), (.0770, .0035, h), black), rot=(0, 0, 45+90*k)))
    for i in range(4):
        parts.append(K.move(K.revolve(f'stove_foot_{i}', [(0, 0), (.012, 0), (.012, .0041), (0, .0041)], black, 12), (.17*(-1)**i, .13*(-1)**(i//2), 0)))
    return parts


def width(x):
    """Half the blade's width, x m behind its front edge."""
    pts = [(0, .0465), (.010, .0478), (.022, .0475), (.036, .0445), (.050, .0380), (.062, .0280), (.070, .0180), (BLADE, .0080)]
    for (a, p), (b, q) in zip(pts, pts[1:]):
        if x <= b:
            return p+(q-p)*(x-a)/(b-a)


@K.model
def steel_spatula(thick=.0012, sag=.195):
    """Steel spatula with an orange handle. Origin in the middle of the blade's front edge, on its underside; the blade lies back along +x, the strap rises from its end. The blade is bent about x with
    the radius of the wok, and its front edge is ground down to .3 mm over 6 mm."""
    steel, orange = K.material('egg_blade', (.76, .77, .78), .28, .85), K.material('egg_orange', (.93, .32, .05), .4)
    loops = []
    for x in (0, .003, .006, .015, .030, .045, .060, BLADE):
        w, m = width(x), 8
        t = .0003+(thick-.0003)*min(1, x/.006)
        low = [(x, -w+2*w*k/m) for k in range(m+1)]
        z = lambda y: y*y/(2*sag)
        loops.append([(x, y, z(y)) for x, y in low]+[(x, y, z(y)+t) for x, y in low[::-1]])
    blade = K.loft('blade', loops, steel)
    a = radians(BEND)
    s = lambda d: (BLADE-.012+.012*min(1, d/.012)+max(0, d-.012)*cos(a), 0, .0022+max(0, d-.012)*sin(a))
    way = [s(d) for d in (0, .006, .012, .018, .030, .050, .070, .090, .110, STRAP, STRAP+.012+.010)]
    strap = K.sweep('strap', way, [(-.001, -.0075), (.001, -.0075), (.001, .0075), (-.001, .0075)], steel, (0, 0, 1))

    b = STRAP+.012
    secs = []
    for d, h, w in ((0, .0060, .0095), (.004, .0070, .0110), (.010, .0070, .0110), (.016, .0070, .0110),
                    (.022, .0070, .0110), (.028, .0070, .0110), (.034, .0070, .0110), (.040, .0070, .0110),
                    (.046, .0070, .0110),
                    (.052, .0070, .0110), (.060, .0070, .0110), (.080, .0070, .0110), (.100, .0072, .0110), (.116, .0070, .0105), (HANDLE, .0055, .0085)):
        o = s(b+d)
        secs.append([(o[0]-v*sin(a), u, o[2]+v*cos(a)) for u, v in [(p*w/.011,
                q*h/.007) for p, q in K.subdivide(K.rounded_rect((-.011, -.007), (.011, .007), .0045, 3), .005)]])
    handle = K.loft('handle', secs, orange)
    return [blade, strap, handle]


@K.model
def clear_plate(r=.100):
    """Clear glass plate with a broad rim. Origin on the table."""
    glass = K.material('clear_plate', (.93, .96, .95), .06, clear=.96)
    return [K.revolve('plate', [(0, .0012), (.050, .0012), (.056, 0), (.062, 0), (.068, .0030), (.080, .0100),
                                (.095, .0165), (r, .0190), (r+.0006, .0204), (r-.001, .0216), (.094, .0196), (.079, .0132),
                                (.067, .0062), (.060, .0046), (0, .0044)], glass, 48)]


@K.model
def grey_board():
    """Grey-white plastic cutting board under the plate, on a dark counter. Origin on the counter below the middle of the board."""
    pale, stone = K.material('grey_board', (.66, .67, .67), .5), K.material('egg_stone', (.17, .19, .20), .3)
    return [K.box('board', (-.15, -.13, .0001), (.19, .13, .008), pale, .003, 2)]


@K.model
def fried_counter():
    return [K.box('counter', (-.30, -.80, -.04), (.90, .80, 0), K.material('egg_stone', (.17, .19, .20), .3), .004, 2)]
