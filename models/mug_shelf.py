"""Models from HD-EPIC (CC BY-NC 4.0: non-commercial) and other films. Nothing of the films is in here, only measures."""
from math import asin, cos, pi, radians, sin, tan

from models import kit as K

UNDER, EDGE, WALL, STEP = .46, -.022, .100, .100           # the shelf over the sink: its under side above the worktop, its front edge and the wall seen from the row of hooks, from hook to hook
BAR, WIDE = .008, .012                                    # a mug's handle: how thick, how wide


EAR = .55                                                 # middle of the handle, share of the mug's height


@K.model
def mug_shelf(r=.038, h=.088, wall=.0040, out=.027, look='cream'):
    """Mug, its handle towards +x. The handle is an ear: two straight legs, 22 degrees askew, and a round top; its hole is 33 mm long at the wall, 18 at the top and out-BAR/2 deep.
    Origin under the middle of its foot."""
    glaze = K.material('utensil_'+look, dict(cream=(.90, .89, .80), dotted=(.93, .93, .91), orange=(.92, .90, .82),
            blue=(.92, .93, .93), dark=(.05, .05, .055)).get(look, (.9, .9, .88)), .16)
    f = r*.90
    out_ = [(0, .0025), (f*.80, .0025), (f*.86, .0003), (f*.96, 0), (f, .0015), (r*.985, .0070), (r, .0120),
            (r, .0170), (r, .0220), (r, .0320), (r, .0460), (r, .0600), (r, h-.012), (r, h-.0030), (r-.0010, h-.0006),
            (r-wall/2, h)]
    in_ = [(r-wall+.0010, h-.0006), (r-wall, h-.0030), (r-wall, h-.020), (r-wall, .040), (r*.97-wall, .0160),
           (f-wall-.002, .0090), (f*.6, .0070), (0, .0070)]
    body = K.revolve('mug', out_+in_, glaze, 72)
    z, c, q, t = h*EAR, r+out-.013, .013, tan(radians(22))
    foot = lambda x: q*cos(radians(22))+(c+q*sin(radians(22))-x)*t       # height of a leg over the ear's middle at x
    leg = [(x, 0, z+foot(x)) for x in (r-.0025, r+.0015, r+.0055, r+.0100, r+.0145)]
    line = leg+[(c+q*sin(radians(a)), 0, z+q*cos(radians(a))) for a in range(22, 159, 17)]+[(x, 0, 2*z-w) for x, _, w in leg[::-1]]
    K.join(body, K.sweep('ear', line, K.rounded_rect((-WIDE/2, -BAR/2), (WIDE/2, BAR/2), .0034, 3), glaze, (0, 1, 0)))
    if look == 'orange':
        for lo, hi in ((.006, .030), (.062, .082)):
            K.paint(body, K.material('utensil_band', (.86, .20, .05), .2), lambda c,
                    m: lo < c.z < hi and c.x**2+c.y**2 < (r+.0005)**2 and m.x*c.x+m.y*c.y > 0)
    return [body, *(_dots(r, z) if look == 'dotted' else [])]


def _dots(r, z):
    """Dark dots, .3 mm proud of the glaze."""
    dark, out = K.material('utensil_dot', (.10, .11, .15), .3), []
    for i, q in enumerate((.034, .048, .062, .076)):
        for k in range(12):
            a = 2*pi*(k+.5*(i % 2))/12
            if abs((a+pi) % (2*pi)-pi) < .25:
                continue
            out.append(K.move(K.move(K.revolve(f'dot_{i}_{k}', [(0, -.001), (.0028, -.001), (.0026, .0003), (0, .0003)], dark, 10), rot=(0, 90, 0)),
                              (r*cos(a), r*sin(a), q), (0, 0, 360*a/2/pi)))
    return out


@K.model
def steel_hook(drop=.029, wire=.0015, round_=.008):
    """Steel cup hook, open towards -y. Origin where its stem goes into the shelf; it hangs below."""
    steel = K.material('steel_hook', (.16, .16, .17), .4, .8)
    zc = -(drop-wire-round_)
    p = [(0, 0, -.0002), (0, 0, -.003), (0, 0, -.007), (0, 0, -.012), (0, 0, zc+.003)]
    p += [(0, -round_+round_*cos(radians(a)), zc-round_*sin(radians(a))) for a in range(0, 141, 14)]
    a = radians(140)
    p += [(0, -round_+round_*cos(a)-k*sin(a), zc-round_*sin(a)-k*cos(a)) for k in (.0022, .0044)]
    s = K.sweep('hook', p, K.circle(wire, 12), steel, (1, 0, 0))
    return [K.join(s, K.revolve('collar', [(0, -.0012), (.0040, -.0012), (.0046, -.0003), (.0046, -.0002), (0, -.0002)], steel, 20))]


@K.model
def dark_shelf(x0=-.62, x1=.62):
    """Dark plank over the sink. Origin: middle of the hooks' row, on its under side."""
    wood = K.material('utensil_plank', (.17, .10, .055), .55)
    return [K.box('plank', (x0, EDGE, 0), (x1, WALL-.0002, .022), wood, .002, 2)]


@K.model
def mug_wall(x0=-1.1, x1=1.1):
    """Worktop, a strip of tiles and the wall above. Origin on the worktop below the hooks."""
    wood, white, tile = K.material('utensil_worktop', (.36, .22, .12), .5), K.material('mug_wall', (.72, .76, .80),
                                   .85), K.material('utensil_tile', (.70, .62, .50), .35)
    parts = [K.box('worktop', (x0, -.42, -.04), (x1, WALL, 0), wood, .004, 2),
             K.box('wall', (x0, WALL+.006, -.04), (x1, WALL+.10, 1.15), white),
             K.box('front', (x0+.02, -.38, -.90), (x1-.02, WALL, -.0402), K.material('utensil_front', (.80, .80, .76), .5)),
             K.box('grout', (x0, WALL+.0002, .0002), (x1, WALL+.0058, .355), K.material('utensil_grout', (.60, .55, .47), .8)),
             K.box('light', (-.60, -1.15, 1.45), (.60, -.35, 1.47), K.material('utensil_lamp', (1, .98, .95), emit=16.))]
    for j in range(5):
        for i in range(15):
            x = x0+.15*i+(.075 if j % 2 else 0)
            if x+.147 < x1:
                parts.append(K.box(f'tile_{j}_{i}', (x+.0015, WALL-.0030, .0700*j+.0018), (x+.1485, WALL+.0001, .0700*j+.0685), tile, .001, 1))
    return parts


# t152, oven glove by its loop: rail, hooks and what hangs beside it (HD-EPIC P01-20240202-195538). Scale: the rail, IKEA HULTARP, 16 mm thick (ikea.com), and wall tiles of 200 x 100 mm.
RAIL, LOW, WIRE = .008, -.0496, .0014                     # rail's radius; lowest place of a hook's wire (its middle) under the rail's middle; the wire's radius


@K.model
def black_rail(x0=-.251, x1=.181, wall=.055):
    """Black rail under a plank, on two straps, with end knobs. Origin: middle of the rail, above the free hook. The plank's under side is 80 mm above it, the wall `wall` behind it."""
    black, wood = K.material('utensil_black', (.035, .035, .038), .55), K.material('utensil_oak', (.62, .40, .25), .55)
    parts = [K.move(K.revolve('rail', [(0, 0), (RAIL, 0), (RAIL, x1-x0), (0, x1-x0)], black, 40), (x0, 0, 0), (0, 90, 0))]
    for k, (x, s) in enumerate(((x0-.0162, 1), (x1+.0002, 1))):
        parts.append(K.move(K.revolve(f'knob_{k}', [(0, 0), (.0095, 0), (.0105, .001), (.0105, .015), (.0095, .016), (0, .016)], black, 32), (x, 0, 0), (0, 90, 0)))
    for k, x in enumerate((x0+.030, x1-.022)):
        parts.append(K.box(f'strap_{k}', (x-.0125, RAIL+.0002, .0082), (x+.0125, RAIL+.0032, .0798), black, .0005, 1))
        parts.append(K.box(f'foot_{k}', (x-.0125, RAIL+.0034, -.006), (x+.0125, wall-.0002, .006), black, .001, 1))
        parts.append(K.box(f'lip_{k}', (x-.0125, -.0985, .0802), (x+.0125, -.0955, .130), black, .0005, 1))
    return parts+[K.box('plank', (x0-.045, -.095, .080), (x1+.060, wall-.0002, .100), wood, .002, 2)]


@K.model
def wire_s_hook():
    """S hook of 2.8 mm wire over the rail: its stem leaves the rail in front (-y), crosses to the back, its lower bow opens to the front; the tip ends in a drop of 4.8 mm. Origin: middle of the rail."""
    black = K.material('utensil_wire', (.03, .03, .032), .4, .5)
    R, r, zc = RAIL+WIRE+.0001, .0095, LOW+.0095
    up = [(0, R*cos(radians(a)), R*sin(radians(a))) for a in range(-25, 171, 13)]
    stem = [(0, -.0090, -.0060), (0, -.0066, -.0140), (0, -.0010, -.0220), (0, .0050, -.0290), (0, .0085, -.0345)]
    low = [(0, r*cos(radians(a)), zc-r*sin(radians(a))) for a in range(0, 191, 14)]
    hook = K.sweep('hook', up+stem+low, K.circle(WIRE, 12), black, (1, 0, 0))
    ball = K.revolve('ball', [(0, -.0024), (.0012, -.0021), (.0021, -.0012), (.0024, 0), (.0021, .0012), (.0012, .0021), (0, .0024)], black, 20)
    return [K.join(hook, K.move(ball, low[-1]))]


def _plate(name, outline, holes, y0, y1, mat, r=0.):
    """A plate in the x-z plane with round holes (x, z, radius)."""
    p = K.extrude(name, outline, y0, y1, mat, r, 2, 'xzy')
    for x, z, a in holes:
        p = K.cut(p, K.move(K.revolve('hole', [(0, -.05), (a, -.05), (a, .05), (0, .05)], mat, 28), (x, 0, z), (90, 0, 0)))
    return p


@K.model
def hanging_utensils(what='tongs'):
    """What hangs beside the glove. Origin: where the hook's wire bears it, the upper edge of its hole; it hangs below."""
    black, white, steel = K.material('utensil_black', (.035, .035, .038), .55), K.material('utensil_white', (.85, .84, .80), .4), K.material('utensil_steel', (.62, .61, .59), .3, .9)
    if what == 'tongs':
        parts = [_plate('ring', K.rounded_rect((-.013, -.026), (.013, .005), .0128, 10), [(0, -.0075, .0075)], -.003, .003, black, .001)]
        for s in (-1, 1):
            parts.append(K.loft(f'arm_{s}', [[(s*x+w, y, z) for w, y in K.rounded_rect((-.0035, -.006), (.0035, .006), .002, 3)] for x, z in ((.0045, -.0262), (.013, -.075), (.016, -.130), (.012, -.170))], steel))
            parts.append(K.loft(f'head_{s}', [[(s*.0115+w*k, y*k, z) for w, y in K.rounded_rect((-.0065, -.015), (.0065, .015), .006, 5)] for k, z in ((.65, -.1702), (.95, -.190), (1, -.215), (.75, -.238), (.4, -.244))], black))
        return [K.group('tongs_steel', parts[1::2]), K.group('tongs_black', parts[::2])]
    if what == 'slicer':
        return [_plate('handle', K.rounded_rect((-.0155, -.108), (.0155, .008), .015, 10), [(0, -.0045, .0045)], -.005, .005, black, .0015), K.box('blade', (-.024, -.0012, -.190), (.024, .0012, -.1082), steel, .0004, 1)]
    if what == 'brush':
        return [_plate('brush', K.rounded_rect((-.009, -.225), (.009, .006), .0088, 10), [(0, -.004, .004)], -.003, .003, white, .001), K.box('head', (-.013, -.012, -.285), (.013, .006, -.2252), white, .003, 2)]
    pink, yellow = K.material('utensil_pack', (.80, .04, .30), .35), K.material('utensil_pack_yellow', (.90, .72, .05), .35)
    head = _plate('head', K.rounded_rect((-.045, -.022), (.045, .007), .006, 5), [(-.011, -.004, .004), (.011, -.004, .004)], -.0012, .0012, pink)
    bag = K.loft('bag', [[(x*a, y*b-.002, z) for x, y in K.oval(0, 0, .061, .012, .012, 2.6, 48)] for z, a, b in ((-.0222, .74, .1), (-.035, .95, .35), (-.070, 1, .9), (-.150, 1, 1), (-.205, 1, .7), (-.228, .98, .1))], pink)
    K.paint(bag, yellow, lambda c, m: -.195 < c.z < -.095 and abs(c.x) < .035 and m.y < -.3)
    return [head, bag]


@K.model
def tiled_worktop(x0=-.80, x1=.80, wall=.055, rail=.47):
    """Worktop, white metro tiles of 200 x 100 mm up to 20 mm under the rail, painted wall above. Origin on the worktop below the free hook."""
    wood, white, tile = K.material('utensil_top', (.50, .30, .18), .45), K.material('utensil_paint', (.80, .74, .66), .85), K.material('utensil_metro', (.88, .84, .78), .15)
    parts = [K.box('worktop', (x0, -.56, -.04), (x1, wall, 0), wood, .003, 2), K.box('wall', (x0, wall+.007, -.04), (x1, wall+.10, 1.2), white), K.box('front', (x0+.02, -.53, -.90), (x1-.02, wall, -.0402), K.material('utensil_front', (.80, .80, .76), .5)),
             K.box('grout', (x0, wall+.0012, .0002), (x1, wall+.0068, rail-.02), K.material('utensil_dark_grout', (.22, .17, .14), .9))]
    for j in range(5):
        lo, hi = rail-.02-.1*(j+1)+.0015, rail-.02-.1*j-.0015
        for i in range(9):
            a, b = max(x0, x0-.1+.2*i+(.1 if j % 2 else 0)+.0015), min(x1, x0+.1+.2*i+(.1 if j % 2 else 0)-.0015)
            if b-a > .03:
                parts.append(K.box(f'metro_{j}_{i}', (a, wall, max(lo, .0004)), (b, wall+.0050, hi), tile, .0015, 2))
    return parts


# oak_4, one cube with the bamboo tongs: sizes from the scans and the tracking of OakInk-v2 (kelvin34501/OakInk-v2 on Hugging Face, CC BY-SA 4.0), redrawn; no scan is in here.
LEG_A = [(0, 0), (.0008, -.0065), (.0035, -.0140), (.0085, -.0212), (.0160, -.0275), (.0265, -.0322), (.0400, -.0340),
         (.0600, -.0357), (.0800, -.0370), (.1200, -.0400), (.1600, -.0420), (.2000, -.0435), (.2400, -.0446),
         (.2800, -.0455), (.3200, -.0460), (.3600, -.0464), (.3820, -.0466)]
LEG_B = [(0, 0), (.0008, .0065), (.0035, .0140), (.0085, .0212), (.0160, .0262), (.0265, .0298), (.0400, .0325),
         (.0600, .0363), (.0800, .0402), (.1200, .0480), (.1600, .0560), (.2000, .0632), (.2400, .0697),
         (.2800, .0756), (.3200, .0812), (.3600, .0868), (.3770, .0888)]


@K.model
def bamboo_tongs(thick=.0042, wide=.0250):
    """Tongs of one bent strip of bamboo, 384 mm long, open as they lie: 155 mm at the tips, 66 between the legs 40 mm from the bend. Origin at the middle of the bend, legs along +x, the strip on edge (z is across it).
    The two halves are stiff and turn about the bend (OakInk tracks them so too): joint `leg`, 0 as drawn, negative shuts."""
    wood = K.material('utensil_bamboo', (.80, .62, .38), .5)

    def leg(name, line):
        from mathutils import Vector
        P = [Vector((x, y)) for x, y in K.smooth([(x, y) for x, y in line], 4)] if False else [Vector(p) for p in line]
        way = [0]
        for a, b in zip(P, P[1:]):
            way.append(way[-1]+(b-a).length)
        S = [s for s in [.003*k for k in range(12)]+[.036+.006*k for k in range(14)]+[.12+.02*k for k in range(12)]+[.345+.006*k for k in range(20)] if s < way[-1]-.002]+[way[-1]]

        def at(s):
            k = next(i for i in range(1, len(way)) if way[i] >= s-1e-9)
            return P[k-1].lerp(P[k], (s-way[k-1])/(way[k]-way[k-1]))
        loops = []
        for s in S:
            d = at(min(s+.004, way[-1]))-at(max(s-.004, 0))
            n, p, h, w, b = Vector((-d.y, d.x)).normalized(), at(s), thick/2, wide/2, .0008
            if s > way[-1]-1e-6:
                h, w = h-.0006, w-.0006
            side = [(-h, -w+b), (-h, -w*.5), (-h, 0), (-h, w*.5), (-h, w-b), (-h+b, w), (h-b, w), (h, w-b), (h, w*.5),
                    (h, 0), (h, -w*.5), (h, -w+b), (h-b, -w), (-h+b, -w)]
            loops.append([(p.x+n.x*u, p.y+n.y*u, z) for u, z in side])
        return K.loft(name, loops, wood)
    return [leg('tongs', LEG_A), leg('leg', LEG_B)], dict(leg=dict(joint='hinge', axis=[0., 0., 1.], limits=[-.335, .12], q0=0.))


@K.model
def shallow_dish():
    """Shallow white bowl, 207 mm wide, 39 high, floor 10.4 mm above the table; dark rim. Origin under its middle."""
    white, dark = K.material('utensil_china', (.88, .87, .88), .12), K.material('utensil_dark_rim', (.12, .09, .10), .3)
    out_ = [(0, .0058), (.030, .0057), (.0560, .0055), (.0580, 0), (.0640, 0), (.0660, .0020), (.0800, .0048),
            (.0900, .0100), (.0970, .0165), (.1010, .0245), (.1030, .0350), (.1036, .0382), (.1029, .0390)]
    in_ = [(.1012, .0386), (.0990, .0330), (.0940, .0245), (.0880, .0183), (.0800, .0140), (.0720, .0117),
           (.0620, .0105), (.0450, .0104), (.0300, .0104), (.0150, .0104), (0, .0104)]
    b = K.revolve('dish', out_+in_, white, 72)
    K.paint(b, dark, lambda c, m: c.z > .0372)
    return [b]


@K.model
def white_cube(a=.0295):
    """Printed white cube. Origin at its middle."""
    return [K.box('cube', (-a/2, -a/2, -a/2), (a/2, a/2, a/2), K.material('white_cube', (.86, .86, .88), .5), .0007, 1)]


@K.model
def beaker(fill=.034):
    """Blue printed cup, 85 mm wide, 100 high, with green and orange beads of 6 mm in it. The beads are one piece with the cup."""
    blue, green, orange = K.material('utensil_blue', (.03, .33, .72), .45), K.material('utensil_bead_green',
                                     (.04, .28, .14), .35), K.material('utensil_bead_orange', (.82, .36, .16), .35)
    wall = lambda z: .0335+.0088*z/.100
    cup = K.revolve('cup', [(0, 0), (wall(0)-.001, 0), (wall(.001), .001), (wall(.03), .03), (wall(.06), .06),
                            (wall(.099), .099), (wall(.1)-.0006, .1), (wall(.1)-.0024, .1), (wall(.099)-.003, .099),
                            (wall(.06)-.003, .06), (wall(fill)-.003, fill-.003), (0, fill-.003)], blue, 60)
    parts, k = [cup], 0
    for ring, n in ((0, 1), (.0066, 6), (.0132, 12), (.0198, 18), (.0262, 25)):
        for i in range(n):
            a, k = 2*pi*(i+.37*ring*1e3)/n, k+1
            h = fill-.0002-.0011*((k*7) % 5)/4
            bead = K.revolve(f'bead_{k}',
                             [(0, -.0030)]+[(.0030*cos(radians(q)), .0030*sin(radians(q))) for q in range(-60, 61, 30)]+[(0, .0030)],
                             orange if ring*cos(a) > .004 and k % 3 else green, 10)
            parts.append(K.move(bead, (ring*cos(a), ring*sin(a), h-.0002)))
    return parts


@K.model
def tongs_jar(r=.0645, h=.192, neck=.052, look='white'):
    """Closed jar with a lid."""
    m, lid = (K.material('utensil_jar_white', (.88, .88, .86), .3),
              )*2 if look == 'white' else (K.material('utensil_jar_grey', (.45, .45, .43), .5),
              K.material('utensil_jar_wood', (.72, .50, .30), .5))
    top = h-.022
    return [K.revolve('jar', [(0, 0), (r-.004, 0), (r, .004), (r, top*.80), (r-.003, top*.88), (neck, top-.004), (neck, top), (0, top)], m, 56),
            K.revolve('lid', [(0, top+.0002), (neck+.003, top+.0002), (neck+.004, top+.002), (neck+.004, h-.002), (neck+.002, h), (0, h)], lid, 56)]


@K.model
def tongs_pot(r=.041, h=.095, rgb=(.80, .05, .08), handle=False, stick=0.):
    """Plastic mug; stick: a spoon or rod leans in it, so many degrees from upright."""
    red = K.material('utensil_pot_%d%d%d' % tuple(round(100*c) for c in rgb), rgb, .4)
    b = K.revolve('pot',
                  [(0, 0), (r*.86-.001, 0), (r*.86, .001), (r, h-.001), (r-.001, h), (r-.002, h), (r-.003, h-.001), (r*.86-.003, .004), (0, .004)],
                  red, 48)
    if handle:
        K.join(b, K.sweep('ear',
                          [(r-.0045, 0, h*.80), (r+.012, 0, h*.80), (r+.022, 0, h*.68), (r+.022, 0, h*.42), (r+.012, 0, h*.30), (r*.92-.0025, 0, h*.30)],
                          K.circle(.004, 10), red, (0, 1, 0)))
    parts = [b]
    if stick:
        t = radians(stick)
        parts.append(K.move(K.revolve('stick', [(0, 0), (.0035, .001), (.0038, .170), (0, .172)], K.material('utensil_stick', (.45, .24, .14), .5), 12),
                            (-(r*.86-.011), 0, .0062+.0038*sin(t)), (0, stick, 0)))
    return parts


@K.model
def tongs_table(x0=-.78, x1=.72, y0=-.52, y1=.45):
    """Table under a green cloth, a woven mat, green walls. Origin on the cloth."""
    cloth, wall = K.material('utensil_green_cloth', (.13, .42, .22), .95), K.material('utensil_green_wall', (.42, .55, .12), .9)
    parts = [K.box('table', (x0, y0, -.03), (x1, y1, 0), cloth, .004, 2),
             K.box('wall_back', (-2.2, 1.30, -.76), (2.2, 1.34, 1.5), wall),
             K.box('wall_side', (-1.80, -2., -.76), (-1.76, 1.2998, 1.5), wall),
             K.box('floor', (-2.2, -2., -.80), (2.2, 1.34, -.7602), K.material('utensil_floor', (.45, .29, .19), .5))]
    for k, (x, y) in enumerate(((x0+.06, y0+.06), (x1-.06, y0+.06), (x0+.06, y1-.06), (x1-.06, y1-.06))):
        parts.append(K.box(f'leg_{k}', (x-.02, y-.02, -.76), (x+.02, y+.02, -.0302), K.material('utensil_leg', (.1, .1, .1), .5)))
    return parts


@K.model
def tongs_mat(size=(.45, .30), t=.0015):
    """Woven place mat."""
    a, b = size
    return [K.box('mat', (-a/2, -b/2, 0), (a/2, b/2, t), K.material('tongs_mat', (.36, .30, .28), .9), .0004, 1)]


@K.model
def white_panel():
    """The white test plate of REASSEMBLE round the BNC jack: its top is z = 0. Neighbours estimated from the wrist film."""
    white, black = K.material('utensil_white', (.85, .86, .84)), K.material('utensil_black', (.053, .055, .058))
    return [K.box('plate', (-.25, -.20, -.012), (.15, .20, 0), white, .002, 2), K.box('carrier', (-.045, .114, 0), (.068, .180, .038), white, .002, 2),
            K.box('relay', (-.092, -.135, 0), (-.065, -.099, .040), black, .001, 2), K.box('terminal',
                  (.042, .076, 0), (.072, .094, .018), black, .001, 2)]


@K.model
def connector_bench():
    return [K.box('table', (-.8, -.6, -.032), (.8, .6, 0), K.material('utensil_maple', (.61, .45, .29))),
            K.box('light', (-.48, -.46, 1.05), (.48, .28, 1.07), K.material('utensil_lamp', (1, .98, .95), emit=14.)),
            K.box('wall', (-.9, .6, -.8), (.9, .625, 1.3), K.material('utensil_grey', (.75, .74, .71)))]


PINS = dict(bottom_mid=(.139, .010), bottom_left=(.030, .011), left_mid=(.010, .108), top_left=(.010, .188),
            top_mid=(.120, .190), top_right=(.230, .190), right_mid=(.250, .118), bottom_right=(.250, .014))


@K.model
def pin_frame(W=.260, H=.200, a=.020, tall=.028, r=.004):
    """Frame of 20 mm aluminium profile lying on the table, eight upright pins of 8 mm in its slots. Origin: lower left outer corner, on the table. The short rails run through, the long ones stand between them."""
    alu, clip, steel = K.material('utensil_alu', (.80, .81, .82), .35, .7), K.material('utensil_clip',
                                  (.86, .86, .83), .5), K.material('utensil_pin', (.55, .56, .57), .22, 1.)
    s, d = .0031, .0055
    prof = lambda c: [(c-a/2, 0), (c+a/2, 0), (c+a/2, a), (c+s, a), (c+s, a-d), (c-s, a-d), (c-s, a), (c-a/2, a)]
    parts = []
    for i, x in enumerate((a/2, W-a/2)): parts.append(K.extrude(f'short_{i}', [(-p, q) for p, q in prof(-x)][::-1], 0, H, alu, .0003, 1, axes='xzy'))
    for i, y in enumerate((a/2, H-a/2)): parts.append(K.extrude(f'long_{i}', prof(y), a+.0002, W-a-.0002, alu, .0003, 1, axes='yzx'))
    for i, (x, y, sx, sy) in enumerate(((a, a, 1, 1), (W-a, a, -1, 1), (a, H-a, 1, -1), (W-a, H-a, -1, -1))):
        o = [(x+sx*.0003, y+sy*.0003), (x+sx*.024, y+sy*.0003), (x+sx*.024, y+sy*.004), (x+sx*.004, y+sy*.024), (x+sx*.0003, y+sy*.024)]
        parts.append(K.extrude(f'bracket_{i}', o if sx*sy > 0 else o[::-1], .003, .017, alu, .0005, 1))
    nuts = dict(bottom_mid=[(1, 0), (-1, 0)], top_mid=[(1, 0), (-1, 0)], left_mid=[(0, -1), (0, 1)],
                right_mid=[(0, -1), (0, 1)], bottom_left=[(1, 0)], top_left=[(0, -1)], top_right=[(-1, 0)],
                bottom_right=[(0, 1)])
    for n, (x, y) in PINS.items():
        parts.append(K.revolve(n, [(0, a-d+.0005), (r, a-d+.0005), (r, a+tall-.0005), (r-.0005, a+tall), (0, a+tall)], steel, 32))
        K.move(parts[-1],
                (x, y, 0))
        for j, (p, q) in enumerate(nuts[n]):
            c = (x+p*.0135, y+q*.0135)
            parts.append(K.extrude(f'{n}_clip{j}',
                    [(c[0]+.0075, c[1]), (c[0], c[1]+.0075), (c[0]-.0075, c[1]), (c[0], c[1]-.0075)], a+.0001,
                    a+.0032, clip, .0005, 1))
    return parts


@K.model
def rj45_plug():
    """Network plug with its boot, lying: its nose towards +x, origin in the middle of the plug's body, half its height."""
    clear, white = K.material('utensil_clear', (.80, .82, .84), .15), K.material('utensil_boot', (.90, .90, .87), .5)
    body = K.box('body', (-.0110, -.00585, -.0040), (.0115, .00585, .0040), clear, .0003, 1)
    sec = lambda x, w, h: [(x, w*c, h*s) for c, s in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    boot = K.loft('boot', [sec(-.0230, .0024, .0024), sec(-.0190, .0042, .0034), sec(-.0111, .0057, .0039)], white)
    return [K.group('plug', [body, boot])]


@K.model
def teal_worktable():
    return [K.box('table', (-.60, -.55, -.03), (.90, .65, 0), K.material('teal_worktable', (.10, .30, .32), .55)),
            K.box('light', (-.30, -.40, 1.05), (.60, .50, 1.07), K.material('utensil_lamp2', (1, .98, .95), emit=11.)),
            K.box('wall', (-.60, .65, -.6), (.90, .67, 1.2), K.material('utensil_grey2', (.62, .64, .64)))]


@K.model
def strap(hole=.0100, wide=.0165, long=.064, high=.0145, hump=.0176):
    """White support for a pipe, screwed to a board with 25 mm holes: a foot at each end with its screw, an arch with a round-topped hole between them. The hole runs along x, open to the board below."""
    white, steel = K.material('strap', (.86, .86, .85), .5), K.material('utensil_bolt', (.05, .05, .055), .4, .6)
    t, r, R = .0035, hole/2, hump/2
    top = high-R
    n = 14
    out = [(-long/2, 0), (-r, 0), (-r, r)]+[(-r*cos(pi*i/n), r+r*sin(pi*i/n)) for i in range(1, n)]+[(r, r), (r, 0),
           (long/2, 0), (long/2, t), (R, t), (R, top)]
    out += [(R*cos(pi*i/n), top+R*sin(pi*i/n)) for i in range(1, n)]+[(-R, top), (-R, t), (-long/2, t)]
    parts = [K.extrude('strap', out, -wide/2, wide/2, white, .0004, 1, axes='yzx')]
    for s in (-1, 1):
        parts.append(K.revolve(f'bolt_{s}',
                               [(0, t+.0001), (.0052, t+.0001), (.0052, t+.0045), (.0045, t+.0052), (.0025, t+.0052), (.0025, t+.002), (0, t+.002)],
                               steel, 24))
        K.move(parts[-1], (0, s*.025, 0))
    return parts


@K.model
def pipe_board():
    parts = [K.box('board', (-.45, -.30, -.012), (.45, .30, 0), K.material('utensil_board', (.030, .031, .032), .5), .002, 2),
             K.box('table', (-.9, -.7, -.06), (.9, .7, -.0125), K.material('utensil_white2', (.8, .8, .79))),
             K.box('light', (-.40, -.45, 1.05), (.40, .45, 1.07),
                   K.material('utensil_lamp3', (1, .98, .95), emit=16.)), K.box('wall', (-.9, .7, -.6),
                   (.9, .72, 1.2), K.material('utensil_door', (.72, .69, .65)))]
    return parts


@K.model
def panel_bnc_jack(flange=17.5, thick=1.6, n=32):
    """bnc_jack of models/bnc.py with fewer triangles (a wall is at most .02 mm off its circle, the play is .1 mm) and a wider hole for the middle pin, and a slimmer foot of the tube, where nothing guides."""
    nickel, ptfe = K.material('nickel', (.62, .61, .58), .25, 1.), K.material('ptfe', (.86, .85, .80), .5)
    ref, f = thick+3., flange/2
    top, lug = ref+8.41, ref+8.41-5.23+.99
    parts = [K.box('flange', (-f/1e3, -f/1e3, 0), (f/1e3, f/1e3, thick/1e3), nickel, .0008, 2),
             K.revolve('tube', K.mm([(0, thick-.4), (4.35, thick-.4), (4.35, ref+1.6), (4.825, ref+2.0),
                                     (4.825, top-.25), (4.575, top), (4.46, top), (4.19, top-1.6), (4.06, ref+.8),
                                     (4.06, ref), (2.325, ref), (2.325, ref-.4), (0, ref-.4)]), nickel, n),
             K.revolve('insulator',
                       K.mm([(1.0, ref-.5), (2.325, ref-.5), (2.325, ref+4.83), (2.125, ref+5.03), (1.2, ref+5.03), (1.0, ref+4.8)]),
                       ptfe, 16)]
    for k in range(2):
        l = K.extrude(f'lug_{k}', [(.99e-3*cos(2*pi*i/20), .99e-3*sin(2*pi*i/20)) for i in range(20)], .0044, .00551, nickel, .00012, 1)
        parts.append(K.move(K.move(l, rot=(90, 0, 90)), (0, 0, lug/1e3), (0, 0, 180*k)))
    for x in (-1, 1):
        for y in (-1, 1):
            parts.append(K.revolve(f'screw_{x}{y}',
                                   K.mm([(0, thick-.2), (1.6, thick-.2), (1.6, thick+.7), (1.2, thick+1.2), (0, thick+1.2)]),
                                   nickel, 10))
            K.move(parts[-1], (x*6.35e-3, y*6.35e-3, 0))
    return parts


@K.model
def cable_bnc_plug(knurl=13.0, long=15.5, n=32, m=3., far_m=10.):
    """bnc_plug of models/bnc.py with fewer triangles: the slot in steps of 3 degrees (.28 mm), the rest of the wall in steps of 10, the walls as in panel_bnc_jack; the middle pin is .45 thick instead of .67. The barrel guides with twelve edges on its lowest millimetre (the real one touches with six spring fingers there), so that fewer faces lie near each other; for the same reason the bore of the nut guides on lines 30 degrees apart and is .09 mm wider between them."""
    from models.bnc import slot
    nickel, gold = K.material('nickel', (.62, .61, .58), .25, 1.), K.material('gold', (.80, .62, .28), .25, 1.)
    body = [K.revolve('body', K.mm([(2.65, .15), (3.55, 0), (3.8, .2), (3.8, 8.7), (4.45, 9.3), (4.45, 12.),
                                    (3.9, 12.4), (3.9, long+6.), (3.3, long+6.6), (0, long+6.6), (0, 5.6),
                                    (2.65, 5.6)]), nickel, n),
            K.revolve('guide', K.mm([(3.3, .4), (3.85, .1), (4.0, .4), (4.0, 1.1), (3.7, 1.4), (3.3, 1.2)]), nickel, 12),
            K.revolve('pin', K.mm([(0, .35), (.2, .35), (.45, 1.2), (.45, 5.8), (0, 5.8)]), gold, 8)]
    washer = K.revolve('washer', K.mm([(4.8, 9.7), (5.7, 9.7), (5.7, 10.1), (4.8, 10.1)]), nickel, 24)
    front, r0, r1 = -1.03, 4.9225+.006, 5.95
    at, end = slot()
    R = 5.4
    parts = []
    def piece(name, a0, a1, low, high):
        A, u, loops = [a0], (end+1.2)/R, []                 # fine along the slot, coarse where the wall is whole
        while A[-1] < a1-1e-6: A.append(min(a1, A[-1]+radians(m if (A[-1]-a0) % pi < u else far_m)))
        for a in A:
            lo, hi = low(a)+front, high(a)+front
            g = r0 if a in (a0, a1) or abs((a/(pi/6)+.5) % 1-.5) < .05 else r0+.09
            loops.append([(r*cos(a)/1e3, r*sin(a)/1e3, z/1e3) for r, z in ((g, lo), (r1, lo), (r1, hi), (g, hi))])
        parts.append(K.loft(name, loops, nickel))
    mid, w = 6.0, 1.15/R
    for k in range(2):
        b = pi*k
        A = lambda a: (at((a-b)*R) or (mid-.02, mid+.02))
        far = b+pi-w
        piece(f'back_{k}', b-w, b+pi-w-.008, lambda a: A(a)[1], lambda a: 9.2)
        piece(f'front_{k}', b+w*1.0001, far, lambda a: 0., lambda a: A(a)[0])
    ring = K.revolve('knurl', K.mm([(5.75, front+7.4), (knurl/2-.3, front+7.4), (knurl/2, front+7.7),
                                    (knurl/2, front+13.7), (knurl/2-.3, front+14.), (4.85, front+14.),
                                    (4.85, front+11.4), (5.75, front+11.4)]), nickel, n)
    return [K.group('body', body[:2]), body[2], washer,
            K.group('nut', [*parts, ring])], dict(washer=dict(joint='slide', axis=[0., 0., -1.], limits=[0., .0012], q0=0.),
            nut=dict(joint='hinge', axis=[0., 0., 1.], limits=[-60., 60.], q0=0., on='washer'))


# The plug adapter of HomER v2 id 739 (CC BY 4.0). x, y of what lies under what, in millimetres in the frame of the half with the pins; the other half is turned over about y, so its x is the other way round.
ROW, BOLT, EARTH, NEST = 9.5, -7., 15.2, 4.5


def _mm(name, lo, hi, mat):
    return K.box(name, [v/1e3 for v in lo], [v/1e3 for v in hi], mat)


def _bent(name, x0, x1, y0, y1, low, top, r, mat, at=(-ROW, ROW)):
    """A wall across x with round cuts of radius r at its upper edge, their middle at z = 0."""
    p = [(y0, low), (y1, low), (y1, top)]
    for y in sorted(at, reverse=True):
        a0 = asin(min(1., max(-1., -top/r)))
        p += [(y+r*cos(a), -r*sin(a)) for a in [a0+(pi-2*a0)*k/5 for k in range(6)]]
    p += [(y0, top)]
    return K.move(K.move(K.extrude(name, [(a/1e3, b/1e3) for a, b in p], x0/1e3, x1/1e3, mat), rot=(90, 0, 0)), rot=(0, 0, 90))


def _cast(name, holes, depth, mat, saddles=True):
    """A shallow half, 50 x 42 mm, open at z = 0: floor with round holes (x, y, r), walls, and saddles for the four contact sleeves."""
    f = K.extrude('floor', [(x/1e3, y/1e3) for x, y in K.rounded_rect((-25, -21), (25, 21), 1., 1)], -(depth+2)/1e3, -depth/1e3, mat)
    parts = [_drill(f, holes, mat)]
    for s in (-1, 1):
        wall = [(19*s, -depth-.1), (21*s, -depth-.1), (21*s, -.5), (20.5*s, 0), (19*s, 0)]          # its outer edge is broken by half a millimetre
        parts.append(K.move(K.move(K.extrude(f'side_{s}', [(a/1e3, b/1e3) for a, b in (wall if s > 0 else wall[::-1])], -.025, .025, mat), rot=(90, 0, 0)),
                            rot=(0, 0, 90)))
        parts.append(_bent(f'end_{s}', *sorted((s*23, s*25)), -19.1, 19.1, -depth-.1, 0, 3.2, mat))
        if not saddles:                                   # flat ribs under them instead
            parts += [_mm(f'shelf_{s}{t}', (min(s*17., s*18.6), min(t*5., t*14.2), -depth-.1),
                          (max(s*17., s*18.6), max(t*5., t*14.2), -3.85), mat) for t in (-1, 1)]
        for t in (-1, 1) if saddles else ():
            parts.append(_bent(f'saddle_{s}{t}', *sorted((s*17., s*18.6)), *sorted((t*5., t*14.2)), -depth-.1, -.3, 4.1, mat, (t*ROW,)))
    return parts


def _drill(p, holes, mat):
    for x, y, r in holes:
        p = K.cut(p, K.move(K.revolve('hole', [(0, -.05), (r/1e3, -.05), (r/1e3, .05), (0, .05)], mat, 10), (x/1e3, y/1e3, 0)))
    return p


@K.model
def adapter_pins():
    """The half of the adapter that carries the two pins, open side up; origin in the middle of its rim plane. The strips' plates rest on two bosses."""
    m = K.material('utensil_cream', (.86, .83, .66), .35); holes = [(BOLT, ROW, 2.7), (BOLT, -ROW, 2.7), (EARTH, 0, 3.8)]
    parts = _cast('A', holes, 10., m, False)
    out = [(-13, -15), (4, -15), (21, -6), (21, 6), (4, 15), (-13, 15)]
    parts.append(_drill(K.extrude('raised', [(x/1e3, y/1e3) for x, y in out], -.0140, -.0119, m), [(BOLT, ROW, 2.25), (BOLT, -ROW, 2.25), (EARTH, 0, 3.8)], m))
    for t in (-1, 1):
        parts.append(K.move(K.revolve(f'boss_{t}', K.mm([(2.25, -10.1), (4.2, -10.1), (4.2, -4.2), (2.25, -4.2)]), m, 10), (BOLT/1e3, t*ROW/1e3, 0)))
        for s in (-1, 1):
            parts.append(_mm(f'rib_{t}{s}', (11.8, t*ROW+min(s*1.9, s*3.1), -10.1), (13.8, t*ROW+max(s*1.9, s*3.1), -.3), m))
    return [K.group('half', parts)]


@K.model
def adapter_face():
    """The other half, open side up, origin in the middle of its rim plane: tubes behind the socket's holes, and the seat for the sleeve with a sprung tongue on one side (the sleeve is slit and springs itself in the film)."""
    m = K.material('utensil_cream', (.86, .83, .66), .35); T = [(-BOLT, ROW, 0.), (-BOLT, -ROW, 0.)]
    parts = _cast('B', [(x, y, 2.7) for x, y in ((-BOLT, ROW), (-BOLT, -ROW), (-4.5, 8.5), (-4.5, -8.5))]+[(-EARTH, 0, 3.5)], 9., m)
    for i, (x, y, z) in enumerate(T):
        parts.append(K.move(K.revolve(f'tube_{i}', K.mm([(2.7, -9.1), (3.7, -9.1), (3.7, z), (2.7, z)]), m, 10), (x/1e3, y/1e3, 0)))
    a = [radians(24+312*k/11) for k in range(12)]
    ring = [(5.9*cos(q), 5.9*sin(q)) for q in a]+[(4.68*cos(q), 4.68*sin(q)) for q in a[::-1]]
    parts.append(K.extrude('seat', [((x-EARTH)/1e3, y/1e3) for x, y in ring], -.0091, -NEST/1e3, m))
    lip = [(4.3, -8.95), (5.9, -8.95), (5.9, -NEST), (5.0, -NEST), (4.3, -NEST-1.2)]
    tongue = K.move(K.extrude('tongue', [((x-EARTH)/1e3, z/1e3) for x, z in lip], -.0014, .0014, m, axes='xzy'))
    return [K.group('half', parts), tongue], dict(tongue=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .0008], q0=0.))


@K.model
def contact_strip():
    """Brass contact of the adapter: sleeve, plate with a round hole, two upright leaves, sleeve. Its frame is that of the half in which it lies, in the middle between its two sleeves."""
    b = K.material('utensil_brass', (.72, .55, .24), .28, 1.); parts = []
    for s in (-1, 1):
        parts.append(K.move(K.revolve(f'sleeve_{s}', K.mm([(2.95, 0), (3.75, 0), (3.75, 7.6), (2.95, 7.6)]), b, 12), (s*22.6/1e3 if s < 0 else .015, 0, 0), (0, 90, 0)))
    parts += [K.move(K.revolve('plate', K.mm([(2.3, -4.2), (4.3, -4.2), (4.3, -3.), (2.3, -3.)]), b, 10), (BOLT/1e3, 0, 0)),
              _mm('neck', (-15.1, -1.5, -4.0), (-10.6, 1.5, -2.9), b), _mm('bridge', (-3.6, -1.5, -4.1), (2.1, 1.5, -3.0), b), _mm('foot', (9.9, -1.5, -4.1), (15.1, 1.5, -1.5), b),
              _mm('leaf_a', (2., -1.5, -4.1), (10., -.6, 3.2), b), _mm('leaf_b', (2., .6, -4.1), (10., 1.5, 3.2), b), _mm('between', (2., -.7, -4.1), (10., .7, -2.6), b)]
    return [K.group('strip', parts)]


@K.model
def adapter_bolt():
    """M4 x 16 with a flat head, thread on its last 8 mm; origin under the head, +z towards the tip."""
    s, d = K.material('utensil_bolt', (.10, .10, .11), .35, .8), K.material('utensil_slot', (.01, .01, .01), .8)
    rings = [(2., 8.5), (2., 11.5), (1.75, 11.8), (1.75, 12.3), (2., 12.6), (2., 15.7)]    # one groove; the contact with the pin is that of a real M4 helix
    return [K.revolve('bolt', K.mm([(0, -2.2), (3.1, -2.2), (3.5, -1.8), (3.5, 0), (1.9, 0), (1.9, 8.), *rings, (1.7, 16.), (0, 16.)]), s, 10), _mm('slot', (-3., -.45, -2.24), (3., .45, -2.15), d)]


@K.model
def adapter_pin():
    """Round brass pin of a small plug, 5.08 mm thick, 20 mm long, hollow and threaded inside from 2.4 mm behind its open end (z = 0) on."""
    b = K.material('utensil_brass', (.72, .55, .24), .28, 1.)
    return [K.revolve('pin', K.mm([(2.3, 0), (2.54, .25), (2.54, 18.6), (1.6, 20.), (0, 20.), (0, 12.), (2.05, 11.5), (2.05, 2.6), (2.3, 2.3)]), b, 12)]


@K.model
def earth_sleeve():
    """Brass sleeve, 9 mm thick, 15 mm long; origin in the middle of its lower end."""
    return [K.revolve('sleeve', K.mm([(3.6, 0), (4.2, 0), (4.5, .4), (4.5, 14.6), (4.2, 15.), (3.6, 15.)]), K.material('utensil_brass', (.72, .55, .24), .28, 1.), 14)]


@K.model
def white_paper():
    """A desk with a white sheet on it, its upper face at z = 0, a lamp and a wall."""
    return [K.box('sheet', (-.21, -.15, -.0004), (.21, .15, 0), K.material('utensil_sheet', (.80, .81, .83), .8)), K.box('desk', (-.60, -.42, -.03), (.60, .42, -.0004), K.material('utensil_desk', (.05, .05, .06), .6), .004, 2),
            K.box('light', (-.40, -.45, 1.05), (.40, .45, 1.07), K.material('utensil_lamp3', (1, .98, .95), emit=16.)), K.box('wall', (-1.2, .9, -.6), (1.2, .92, 1.2), K.material('utensil_door', (.72, .69, .65)))]


def _printed(name, *pieces):
    """Pieces of the FurnitureBench chair (CLVR Lab @ KAIST, MIT, models/furniture_bench/LICENSE), flat faces joined to larger triangles, the threads left out: arrays in chair_mesh.npz."""
    import numpy as np
    from pathlib import Path
    out = []
    with np.load(Path(__file__).with_name('chair_mesh.npz')) as d:
        for p in pieces:
            bm = K.bmesh.new()
            v = [bm.verts.new(x) for x in d[p].tolist()]
            for t in d[p+'F'].tolist():
                bm.faces.new([v[k] for k in t])
            out.append(K._object(p, bm, K.material('utensil_print', (.80, .81, .79), .55)))
    return K.group(name, out)


def _winding(name, r, out, turns, z0, start, face):
    """Round ridge of the printed chair thread, 6 mm pitch, on a wall of radius r (mm); out < 0: inwards."""
    from math import sqrt
    from models.threads import arc_ridge
    slope = 1.875 / sqrt(2.625**2 - 1.875**2)
    return arc_ridge(
        name, r / 1e3, out / 1e3, abs(out) / 1e3, .006, turns, start, z0 / 1e3,
        K.material('utensil_print', (.80, .81, .79), .55),
        fade=.0005, slope=slope, face=face, foot=.0005,
    )


@K.model
def chair_seat():
    """Seat with both legs, standing on its edge as in the film: two posts up (z), 70 mm apart, legs towards +y."""
    return [K.group('chair', [_printed('seat', 'seat_0', 'leg1_0', 'leg2_0'),
                              *[K.move(_winding(f'wind_{x}', 6., 1.3125, 2., 66., 0., .08225), (x/1e3, -.0005, 0)) for x in (-35, 35)]])]


@K.model
def chair_back():
    """Lattice back with two through holes, lying flat."""
    return [_printed('back', 'back_0', 'back_1', 'back_2', 'back_3')]


@K.model
def chair_nut():
    """30 mm cube with a blind threaded hole from below (z = -14)."""
    return [K.group('nut', [_printed('cube', 'nut1_0'), _winding('wind', 7.875, -1.3125, 2., -11.4, radians(30), .001)])]


@K.model
def plain_bench():
    return [K.box('table', (-.80, -.60, -.032), (.80, .60, 0), K.material('utensil_dark', (.045, .047, .055), .6)),
            K.box('light', (-.48, -.46, 1.05), (.48, .28, 1.07), K.material('utensil_lamp3', (1, .98, .95), emit=16.)),
            K.box('wall', (-.9, .75, -.8), (.9, .775, 1.3), K.material('utensil_green', (.03, .20, .09), .8))]
