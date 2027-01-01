"""Cups and bowls that go into each other (DROID). Things stand on z = 0.

Nested walls: the real ones wedge wall on wall. Here a cup or bowl stands with its foot on a ledge in the one below (cup) or on its floor (bowl), at the height measured in the videos, and the walls
stay about 1 mm apart: a few contacts at the foot instead of hundreds on the walls (the solver takes 128, and it looks .5 mm ahead, more where
something comes fast: a cup that drops into the next one touches it all round for a moment, so few sides and no
rings between foot and rim; the pads that hold it have points of their own). The foot is one ring of points."""
from models import kit as K


def _half(ob, n, fine):
    """Every second point of a turned thing with n sides goes to its neighbour, except where fine(radius, z): many sides where jaws hold it, few where it only stands in another one."""
    import bmesh
    from math import atan2, hypot, pi
    b = bmesh.new()
    b.from_mesh(ob.data)
    at, to = {}, {}
    for v in b.verts:
        r = hypot(v.co.x, v.co.y)
        if r > 1e-5:
            at[round(r, 6), round(v.co.z, 6), round(atan2(v.co.y, v.co.x)/(2*pi/n)) % n] = v
    for (r, z, k), v in at.items():
        if k % 2 and not fine(r, z):
            to[v] = at[r, z, k-1]
    bmesh.ops.weld_verts(b, targetmap=to)
    b.to_mesh(ob.data)
    b.free()
    return ob


def _name(rgb):
    return '_'.join(f'{100*c:.0f}' for c in rgb)


@K.model
def stacking_cup(r=.0378, foot=.0262, height=.086, wall=.0016, step=.0205, rgb=(.80, .20, .05), rough=.38, n=16):
    """Coloured plastic children's cup, a little wider at the top. The next one inside stands `step` higher."""
    m = K.material('stacking_cup_'+_name(rgb), rgb, rough)
    side = lambda z: foot+(r-foot)*z/height
    out = [(0, .0012), (foot-.0030, .0012), (foot-.0010, 0)]+[(r, height-.0004), (r-.0004, height)]
    inn = [(r-wall, height)]+[(side(step)-wall, step), (foot-.0055, step), (foot-.0070, .0032), (0, .0032)]
    return [K.revolve('cup', out+inn, m, n)]


def _paper(r=.0449, foot=.0286, height=.107, wall=.0008, step=.0091, bead=.0008, n=20, rings=0):
    """Half outline of a paper cup, standing: its floor lies `step` above the edge it stands on. rings: so many rows of points, 5 mm apart, up its outer side from the foot, where jaws hold it."""
    side = lambda z: foot+(r-bead-foot)*z/height
    out = [(0, step-.0010), (side(step-.0010)-wall-.0016, step-.0010), (foot-wall-.0016, .0004), (foot-.0004, 0)]
    out += [(side(.005*k), .005*k) for k in range(1, rings+1)]
    out += [(side(height-.0038), height-.0038), (r, height-.0028), (r-.0004, height)]
    return out+[(side(height)-wall, height)]+[(side(step)-wall, step), (0, step)]


@K.model
def stacking_paper_cup(count=1, step=.0091, n=20, rings=0):
    """White paper cup, upside down: z = 0 is its rim, z = .107 its foot. The next one over it stands `step` higher. count=2: two of them, one over the other, as one thing. rings: see _paper."""
    m = K.material('stacking_paper', (.80, .79, .77), .6)
    parts = []
    for i in range(count):
        c = K.revolve(f'cup_{i}', _paper(step=step, rings=rings), m, n)
        parts.append(K.move(c, (0, 0, .107+i*step), (180, 0, 0)))
    return parts


@K.model
def stacking_bowl(r=.0846, height=.0605, foot=.045, wall=.0028, step=.0035, rgb=(.028, .029, .031), rough=.5, n=40):
    """Matt plastic bowl: a wide flat foot, a round side that is steep at the rim. The next one inside stands on the floor, `step` high: for the lower of two
    bowls thicker than the real one's, whose walls wedge; the one the jaws hold needs the true floor (3.5 mm), or they press on it."""
    m = K.material('stacking_bowl_'+_name(rgb), rgb, rough)
    k, h = (r-foot)/.0396, height/.0605
    s = lambda a, z: (foot+(a-.045)*k, z*h)              # drawn for the bowl of 169 mm
    low = [tuple(p) for p in K.smooth([s(.0450, .0010), s(.0550, .0062), s(.0640, .0155), s(.0715, .0270), s(.0765, .0355)], 2)]
    top = [s(a, z) for a, z in ((.0790, .0405), (.0810, .0455), (.0826, .0505), (.0839, .0555))]
    out = [(0, .0010), (foot-.0040, .0010), (foot-.0022, 0)]+low+top+[(r, height-.0012), (r-.0005, height-.0002), (r-wall/2, height)]
    side = low+top+[(r, height)]

    def at(z):
        for (a, u), (b, v) in zip(side, side[1:]):
            if u <= z <= v:
                return a+(b-a)*(z-u)/(v-u)
    inn = [(r-wall+.0005, height-.0002), (r-wall, height-.0012)]
    for z in [q[1] for q in top[::-1]]:
        d = (at(z+.001)-at(z-.001))/.002
        inn.append((at(z)-wall*(1+d*d)**.5, z))
    low = [z for z in (.0360, .0300, .0240, .0180, .0130, .0085, .0055) if z > step+.0022]
    inn += [(at(z)-wall*(1+((at(z+.0005)-at(z-.0005))/.001)**2)**.5, z) for z in low]
    inn += [(inn[-1][0]-.0045, step), (0, step)]         # a flat floor: the bowl inside stands on it
    return [K.revolve('bowl', out+inn, m, n)]


@K.model
def stacking_block(size=(.029, .029, .029), rgb=(.09, .22, .50), r=.0022):
    """Painted wooden toy block."""
    a, b, c = size
    return [K.box('block', (-a/2, -b/2, 0), (a/2, b/2, c), K.material('stacking_block_'+_name(rgb), rgb, .55), r, 2)]


@K.model
def octagon(r=.0190, height=.034, rgb=(.015, .16, .10)):
    """Painted wooden block with eight sides, standing."""
    from math import cos, pi, sin
    return [K.extrude('octagon', [(r*cos(pi/8+k*pi/4), r*sin(pi/8+k*pi/4)) for k in range(8)], 0, height,
                      K.material('stacking_oct_'+_name(rgb), rgb, .55), .0012, 1)]


@K.model
def dowel(r=.0045, height=.095, lean=(-.24, -.09)):
    """Wooden stick that sticks in a hole of the bench, held by crossed strips of paper tape."""
    wood, tape = K.material('dowel', (.80, .70, .48), .6), K.material('stacking_tape', (.80, .80, .74), .8)
    x, y = lean[0]*height, lean[1]*height
    return [K.sweep('dowel', [(0, 0, .0014), (x, y, height)], K.circle(r, 14), wood, (0, 1, 0)),
            K.revolve('tape', [(0, .0002), (.016, .0002), (.010, .006), (0, .0062)], tape, 12)]


@K.model
def tall_tumbler(r=.0445, foot=.0300, height=.153, wall=.0016, step=.0257, collar=.034, rgb=(.80, .20, .05), rough=.35, n=18):
    """Tall coloured plastic tumbler with a wide collar at the top. The next one inside stands `step` higher, on a floor that is thicker than the real one's."""
    m = K.material('stacking_tumbler_'+_name(rgb), rgb, rough)
    top = r-.0003
    side = lambda z: foot+(top-foot)*z/height
    c = height-collar                                    # the collar stands out .3 mm, the real one 1 mm: walls keep 1.2 mm of play
    out = [(0, .0012), (foot-.0030, .0012), (foot-.0010, 0), (side(c), c), (side(c+.0008)+.0003, c+.0008)]
    out += [(r, height-.0004), (r-.0004, height)]
    inn = [(r-wall, height)]+[(side(step)-wall, step), (foot-.0065, step), (foot-.0080, .0032), (0, .0032)]
    return [K.revolve('tumbler', out+inn, m, n)]


@K.model
def tumbler_pile(blue=(.06, .42, .62), yellow=(.86, .58, .02), count=7, step=.0215):
    """The tall pile that stands at the edge of the recorded table: blue tumblers in each other, a yellow one on top."""
    kit = [dict(rgb=blue, step=step)]*(count-1)+[dict(rgb=blue, step=.0300), dict(rgb=yellow)]
    parts, z = [], 0.
    for i, k in enumerate(kit):
        for p in tall_tumbler(**k):
            p.name = f'{p.name}_{i}'
            parts.append(K.move(p, (0, 0, z+.0001*i)))
        z += k.get('step', step)
    return parts


@K.model
def pole(height=1.2):
    """Black steel post on a square foot, screwed to the bench."""
    m = K.material('pole', (.03, .03, .033), .5)
    return [K.box('foot', (-.055, -.055, .0002), (.055, .055, .008), m, .002, 1), K.box('post', (-.0125, -.0125, .0084), (.0125, .0125, height), m, .002, 1)]


@K.model
def stacking_grey_bowl(floor=.0045, wall=.0030, n=48):
    """The grey bowl of nest_bowl_counter (169 mm wide, 72 mm high) with a flat floor inside at `floor`. The lower one of two gets a thick floor, on which the other stands as high as walls that wedge hold it in reality."""
    from models.whiteboard_office import GREY, HIGH, OUT
    low = [OUT[k] for k in (0, 1, 2, 4, 7, 12)]
    out = low+[(.0843, HIGH-.0004), (.0839, HIGH)]
    inn = [(.0843-wall, HIGH)]+[(r-wall*(1+.5*max(0., (.035-z)/.035)), z) for r, z in (OUT[k] for k in (12, 7)) if z > floor+.004]
    edge = next(p[0]+(q[0]-p[0])*(floor-p[1])/(q[1]-p[1]) for p, q in zip(out, out[1:]) if p[1] <= floor < q[1])-wall     # the floor ends inside the wall
    inn += [(edge, floor), (0, floor)] if floor > .010 else [(.0560, .0135), (.0460, .0088), (.0300, floor), (0, floor)]
    ob = K.revolve('bowl', out+inn, K.material('nest_grey', GREY, .55), n)
    return [_half(ob, n, (lambda r, z: z > .045) if floor < .010 else (lambda r, z: z > .045 and r > .0843-wall+.0001))]


@K.model
def two_light_bowls(n=32):
    """Two wide pale bowls in each other, as one thing: nobody takes them apart."""
    m = K.material('stacking_pale', (.80, .78, .68), .55)
    out = [(0, .0010), (.0560, .0010), (.0580, 0), (.0620, 0), (.0850, .0085), (.0990, .0230), (.1065, .0400),
           (.1090, .0500), (.1092, .0512), (.1080, .0520), (.1086, .0545), (.1110, .0690), (.1104, .0703)]
    inn = [(.1082, .0700), (.1050, .0540), (.0990, .0400), (.0890, .0280), (.0760, .0215), (0, .0210)]
    return [K.revolve('bowls', out+inn, m, n)]


@K.model
def three_tumblers(low=(.06, .42, .62), middle=(.05, .048, .30), top=(.22, .62, .06), step=.0257, last=.0310):
    """Three tumblers in each other, as one thing: the top one takes the next."""
    parts = []
    for i, c in enumerate((low, middle, top)):
        for p in tall_tumbler(rgb=c, step=last if i == 2 else step):
            p.name = f'{p.name}_{i}'
            parts.append(K.move(p, (0, 0, i*(step+.0001))))
    return parts


@K.model
def cup_pair(low=(.13, .50, .74), top=(.80, .66, .025), step=.0205):
    """Two cups in each other, as one thing; z = 0 is the foot of the outer one. The inner one has its true thin floor, the jaws reach into it."""
    return [K.move(p, (0, 0, z)) for rgb, s, z in ((low, step, 0), (top, .0035, step+.0001)) for p in stacking_cup(rgb=rgb, step=s)]


@K.model
def grey_pair(step=.0185):
    """Two grey bowls in each other, as one thing; z = 0 is the foot of the outer one."""
    return stacking_grey_bowl(floor=step, wall=.0018)+[K.move(p, (0, 0, step+.0001)) for p in stacking_grey_bowl()]
