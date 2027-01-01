"""The kitchen island of DROID's TRI recordings of 6 November 2023 with everything that lies in its drawer and on it, for the sims where a tool goes in or out.

Shape of the island: corners and edges clicked in both room cameras in three episodes, fitted together with the cameras (see models/scenes/island_setup.py), mostly within 3 px. Island frame: x points into the
island, x = 0 is the closed drawer's face, y = 0 the middle of its handle, z = 0 lies TOP below the table top. Things in the drawer are given in the
drawer's own frame, which is the island's when it is shut. Every place below was clicked in both cameras (their rays pass each other within 0-6 mm) or in one, at
the height of what it lies on."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.kitchen_robot_stand import _maple, _pine, _tool, handle

TOP, FLOOR, TRAY = .0950, -.0870, -.0790                  # heights: table top, the drawer's white floor, the cutlery tray's floor
STEEL = 'tool_steel', (.66, .66, .67), .22, .85
NYLON = 'nylon', (.045, .045, .05), .45
BLADE = 'steel_blade', (.70, .71, .72), .28, .8
GRIP = 'knife_black', (.035, .035, .04), .4
WHITE = 'peeler_white', (.88, .87, .82), .4
GREEN = 'grip_green', (.02, .42, .12), .45


def mat(m):
    return K.material(*m)



def lay(parts, a, b, roll=0.):
    """From its own frame (end of the handle at 0, the tip along +x, z up) to lie from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    d = b-a
    x = d/np.linalg.norm(d)
    y = np.cross([0, 0, 1], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    c, s = cos(radians(roll)), sin(radians(roll))
    from mathutils import Matrix
    m = Matrix([[*r, t] for r, t in zip(np.stack([x, c*y+s*z, c*z-s*y], 1), a)]+[[0, 0, 0, 1]])
    for p in parts:
        p.data.transform(m)
        p.data.update()
    return parts


def bowl(name, cx, a, b, depth, wall, m, z=0.):
    """Oval dish, open upwards, its rim at height z, 2a long and 2b wide."""
    n = 9
    t = np.linspace(0, pi/2, n)
    out = [(sin(q)**.92, -depth*cos(q)**.9 if q < pi/2 else 0.) for q in t]
    r = 1-wall/((a+b)/2)
    inn = [(r*sin(q)**.92, -(depth-wall)*cos(q)**.9 if q < pi/2 else 0.) for q in t[::-1]]
    prof = [(0, -depth)]+out[1:]+[((1+r)/2, wall*.4)]+inn[:-1]+[(0, -(depth-wall))]
    ob = K.revolve(name, prof, m, 48)
    for v in ob.data.vertices:
        v.co = (cx+v.co.x*a, v.co.y*b, z+v.co.z)
    ob.data.update()
    return ob


def bar(name, line, half, m, power=3.2, rings=5):
    """A bar in the xz plane whose section is a rounded rectangle (half width, half thickness), smooth between the given places."""
    P, W = K.smooth(line, rings), K.smooth([(a, b, 0) for a, b in half], rings)
    loops = []
    for i, p in enumerate(P):
        t = (P[min(i+1, len(P)-1)]-P[max(i-1, 0)]).normalized()
        loops.append([(p.x-t.z*h, y, p.z+t.x*h) for y, h in K.oval(0, 0, W[i].x, W[i].y, W[i].y, power, 24)])
    return K.loft(name, loops, m)


def spoon(name, L=.219, a=.034, b=.0225, depth=.0115, wide=.0135, neck=.0045, m=STEEL, arch=.017, thick=.0017):
    """Table spoon with a handle that widens towards its rounded end and a neck nearly as thick as wide. The bowl's underside and the end of the handle touch z = 0."""
    m = mat(m)
    H, rim = L-2*a, depth+.0012
    line = [(0, 0, thick), (.0012, 0, .0021), (.005, 0, .0029), (.014, 0, .0046), (.040, 0, .0100), (H*.55, 0, arch),
            (H*.80, 0, arch+.0012), (H-.004, 0, rim+.0030), (H+.006, 0, rim-.0002), (H+.012, 0, rim-.0045)]
    half = [(wide*.40, thick*.7), (wide*.62, thick), (wide*.90, thick), (wide, thick), (wide*.86, thick),
            (wide*.48, thick*1.3), (neck, .0030), (neck, .0028), (neck*1.5, .0018), (neck*1.2, .0014)]
    ob = K.join(bowl(f'{name}_bowl', L-a, a, b, depth, .0014, m, rim), bar(name, line, half, m))
    ob.name = name
    return [ob]


def fork(name, L=.20, wide=.0095, head=.0125, m=STEEL, arch=.015, thick=.0016):
    m = mat(m)
    H = L-.050
    line = [(0, 0, thick), (.012, 0, .004), (.040, 0, .009), (H*.6, 0, arch), (H-.030, 0, arch-.002), (H-.010, 0, .0075), (H, 0, .0058)]
    half = [(wide*.6, thick), (wide, thick), (wide*.9, thick), (wide*.42, thick*1.1), (.0036, thick*1.2), (.0055, thick), (head*.92, thick*.8)]
    ob = _tool(name, line, half, m)
    parts = [ob, K.move(K.box(f'{name}_palm', (H-.004, -head, .0046), (H+.010, head, .0069), m, .0008, 2))]
    for i in range(4):
        y = -head+.0022+(2*head-.0044)*i/3
        parts.append(_tool(f'{name}_tine_{i}', [(H+.006, y, .0058), (H+.026, y, .0042), (H+.042, y, .0052), (L, y, .0095)],
                           [(.0021, .0010), (.0018, .0010), (.0016, .0009), (.0007, .0005)], m))
    return parts


def chef(name, L=.32, grip=.112, tall=.043, spine=.0011, m=BLADE, serrated=False):
    """Riveted kitchen knife lying on its side, the edge towards -y."""
    steel, black = mat(m), mat(GRIP)
    B = L-grip
    b = K.extrude(f'{name}_blade',
                  [(grip, -tall*.52), (grip+B*.60, -tall*.52), (grip+B*.86, -tall*.25), (L, tall*.30), (grip+B*.80, tall*.46), (grip, tall*.48)],
                  .0075, .0075+2*spine, steel, .0004, 1)
    h = K.extrude(f'{name}_grip',
                  [(.0, -.010), (.010, -.017), (.030, -.013), (.070, -.0125), (grip-.012, -.014), (grip-.012, .012), (.012, .013), (.0, .006)],
                  .0004, .0172, black, .0045, 3)
    parts = [b, h, K.box(f'{name}_bolster', (grip-.0119, -.0135, .0028), (grip+.006, .0115, .0150), steel, .002, 2)]
    for i in range(3):
        parts.append(K.move(K.revolve(f'{name}_rivet_{i}', [(0, 0), (.0034, 0), (.0034, .0008), (0, .0010)], mat(STEEL), 16), (.022+.032*i, -.001, .0171)))
    return parts


def rod(name, L, r, m=STEEL, r2=None):
    r2 = r2 or r
    return [K.move(K.revolve(name, [(0, 0), (r-.0015, 0),
                                    (r, .0015)]+[(r+(r2-r)*t, .0015+(L-.003)*t) for t in np.linspace(.08, .92, 12)]+[(r2, L-.0015),
                                    (r2-.0015, L), (0, L)], mat(m), 28), rot=(0, 90, 0))]


def ladle(name, L=.31, grip=.150, r=.0092, R=.044):
    """Steel handle, black nylon neck and bowl. The axis of the handle is z = 0."""
    black = mat(NYLON)
    H = L-R
    neck = _tool(f'{name}_neck',
                 [(grip-.012, 0, 0), (grip+.010, 0, 0), (grip+(H-R-grip)*.5, 0, .002), (H-R-.004, 0, .010), (H-R+.0045, 0, .013)],
                 [(.0072, .0072), (.0090, .0085), (.0085, .0060), (.0100, .0040), (.0110, .0026)], black)
    dish = K.revolve(f'{name}_dish', [(0, 0), (.014, .0012), (.028, .0075), (.038, .0180), (R-.0008, .0320), (R, .0335),
            (R-.0022, .0335), (.0360, .0185), (.0266, .0095), (.0135, .0036), (0, .0025)], black, 48)
    K.move(dish, (H, 0, -.0165))
    return rod(f'{name}_grip', grip, r)+[neck, dish]


def flat_spoon(name, L=.335, grip=.150, r=.0095, a=.056, b=.036, holes=True):
    """Serving spoon of black nylon on a steel handle, with holes or without (then rather a turner)."""
    black = mat(NYLON)
    s = grip+.012
    line = [(grip-.012, 0, 0), (s, 0, 0), (s+.030, 0, .003), (L-2*a-.004, 0, .004), (L-2*a+.018, 0, -.002)]
    neck = _tool(f'{name}_neck', line, [(.0075, .0075), (.0092, .0085), (.0080, .0060), (.0105, .0045), (.0190, .0024)], black)
    head = bowl(f'{name}_head', L-a, a, b, .0120, .0024, black, .004)
    if holes:
        for i, (x, y) in enumerate([(p*.0125+(q % 2)*.0062, q*.0105) for p in range(-2, 3) for q in range(-1, 2)]):
            K.cut(head, K.move(K.revolve(f'hole_{i}', [(0, -.04), (.0026, -.04), (.0026, .04), (0, .04)], black, 14), (L-a+x, y, 0)))
    return rod(f'{name}_grip', grip, r)+[neck, head]


def scoop(name, L=.20):
    """Ice cream spoon: yellow handle with a pale end, small steel bowl."""
    yellow, pale = K.material('scoop_yellow', (.86, .84, .06), .4), K.material('scoop_end', (.80, .82, .74), .4)
    g = K.revolve(f'{name}_grip',
                  [(0, 0), (.007, .0008), (.0118, .005), (.0132, .012), (.0125, .020), (.0098, .045), (.0082, .080), (.0070, .108), (.0045, .112), (0, .112)],
                  yellow, 32)
    K.paint(g, pale, lambda c, n: c.z < .013)
    K.move(g, rot=(0, 90, 0))
    neck = _tool(f'{name}_neck', [(.108, 0, 0), (.128, 0, .001), (L-.052, 0, .0035)], [(.0042, .0042), (.0040, .0036), (.0075, .0018)], mat(STEEL))
    return [g, neck, bowl(f'{name}_dish', L-.0275, .0275, .0230, .0145, .0016, mat(STEEL), .0045)]


def turned(name, L, line, m):
    """Any handle: (part of the length, half width, half thickness)."""
    return [_tool(name, [(L*t, 0, 0) for t, _, _ in line], [(w, h) for _, w, h in line], mat(m))]


def ring_peeler(name, L=.105, m=WHITE, thick=.0065):
    ob = K.extrude(name, K.oval(L/2, 0, L/2, .021, .021, 3.), 0, thick, mat(m), .0025, 2)
    return [K.cut(ob, K.extrude('hole', K.oval(L-.026, 0, .012, .0085, .0085), -.01, .03, mat(m)))]


def white_peeler(name, L=.205, grip=.115, low=.0065):
    body = K.extrude(f'{name}_grip', K.rounded_rect((0, -.0125), (grip, .0125), .0115, 6), 0, .0170, mat(WHITE), .0055, 3)
    blade = K.extrude(f'{name}_blade', K.rounded_rect((grip-.010, -.0065), (L, .0065), .006, 5), low, low+.0020, mat(STEEL), .0004, 1)
    K.cut(blade, K.extrude('slot', K.rounded_rect((grip+.012, -.0016), (L-.012, .0016), .0015, 4), -.01, .03, mat(STEEL)))
    return [body, blade]


def corkscrew(name, L=.118):
    """Waiter's friend, folded: dark steel with a serrated blade and a lever."""
    dark = K.material('cork_dark', (.05, .05, .055), .35, .5)
    body = K.extrude(f'{name}_body', K.rounded_rect((0, -.007), (L-.010, .007), .006, 5), 0, .0100, dark, .002, 2)
    lever = K.extrude(f'{name}_lever',
                      [(.012, -.0035), (L-.022, -.0040), (L-.004, -.0090), (L, 0), (L-.004, .0085), (L-.022, .0040), (.012, .0035)],
                      .0101, .0125, mat(STEEL), .0005, 1)
    K.cut(lever, K.move(K.extrude('hole', K.circle(.0036, 16), 0, .03, dark), (L-.011, 0, 0)))
    return [body, lever]


def peeler(name='peeler', L=.172):
    """Swivel peeler: black oval rubber handle with a hole at its end, green collar and a green bow over the steel blade. The axis of the handle is z = 0."""
    black, green = mat(NYLON), mat(GREEN)
    grip = _tool(f'{name}_grip', [(x, 0, 0) for x in (0, .0012, .006, .020, .045, .080, .100, .108)],
                 [(.0060, .0040), (.0100, .0070), (.0130, .0088), (.0150, .0100), (.0160, .0108), (.0160, .0108), (.0152, .0104), (.0140, .0098)],
                 black)
    K.cut(grip, K.extrude('hole', K.oval(.017, 0, .0070, .0042, .0042), -.03, .03, black))
    collar = _tool(f'{name}_collar', [(x, 0, 0) for x in (.1081, .1092, .1120, .1140)],
                   [(.0150, .0110), (.0162, .0118), (.0150, .0110), (.0115, .0085)], green)
    bow = _tool(f'{name}_bow',
                [(.1141, 0, .0045), (.125, 0, .0080), (.140, 0, .0095), (L-.012, 0, .0080), (L-.004, 0, .0030), (L, 0, -.0030)],
                [(.0100, .0040), (.0076, .0030), (.0070, .0027), (.0070, .0030), (.0070, .0050), (.0060, .0030)], green)
    blade = K.extrude(f'{name}_blade', [(.1141, -.0052), (L-.003, -.0052), (L-.003, .0052), (.1141, .0052)], -.0052, -.0036, mat(STEEL), .0003, 1)
    K.cut(blade, K.extrude('slot', K.rounded_rect((.1200, -.0012), (L-.012, .0012), .0008, 3), -.02, .01, mat(STEEL)))
    return [grip, collar, bow, blade]


def opener(head, ends, z):
    """Can opener: two steel tubes from its jaws."""
    p = []
    for i, e in enumerate(ends):
        q = np.array(head[i])
        L = np.linalg.norm(np.array(e)-q)
        p += lay(rod(f'opener_tube_{i}', L, .0098), e, q)
    m = np.mean(head, 0)
    d = np.mean(head, 0)-np.mean(ends, 0)
    d = d/np.linalg.norm(d)
    dark = K.material('opener_dark', (.10, .10, .11), .35, .7)
    a = m+d*.012
    plate = K.box('opener_plate', (-.012, -.021, -.0045), (.050, .021, .0045), dark, .002, 2)
    knob = K.move(K.revolve('opener_knob', [(0, 0), (.0135, 0), (.0135, .0055), (.007, .0065), (.007, .012), (0, .012)], mat(STEEL), 32),
                  (.030, -.006, .0046))
    jaw = K.box('opener_jaw', (.040, -.010, -.0210), (.072, .012, .0040), dark, .002, 2)
    return p+lay([plate, knob, jaw], a, a+d)


def island(width_far=.3905, ends=(-.535, .5195)):
    """Butcher block on pine legs, two shut drawers below; without the open one."""
    steel = K.material('brushed_steel', (.42, .42, .43), .30, .85)
    maple, leg = K.material('butcher_block', rough=.42, image=_maple(K.TEX/'maple.jpg')), K.material('island_leg', (.72, .46, .25), .5)
    rodm = K.material('rod_steel', (.80, .80, .80), .18, .85)
    y0, y1, under, ground = -width_far, .3855, TOP-.0219, -.705
    parts = [K.slab('top', (-.032, ends[0], under), (.600, ends[1], TOP), maple, .75, .003, 1)]
    for i, (x, y) in enumerate(((.004, y1+.012), (.004, y0-.090), (.50, y1+.012), (.50, y0-.090))):
        parts.append(K.box(f'leg_{i}', (x, y, ground), (x+.078, y+.078, under-.0002), leg, .003, 2))
    parts += [K.box('rail', (.0045, y0-.0119, -.640), (.060, y1+.0119, -.608), leg, .002, 2),
              K.box('back', (.580, y0-.0119, -.60), (.595, y1+.0119, under-.0002), leg)]
    for i, z in enumerate((-.1075, -.3035)):
        parts += [K.box(f'front_{i}', (0, y0, z-.1930), (.0160, y1, z), steel, .0008, 1), handle(f'handle_{i}', -.228, .228, z-.0915, .027, rodm)]
    return parts


def drawer(tray_y, width_far=.3905):
    """The top drawer, drawn shut: steel front, pine boards, white floor and the grey tray with three wide troughs."""
    steel, side = K.material('brushed_steel', (.42, .42, .43), .30, .85), K.material('steel_edge', (.55, .55, .56), .28, .85)
    pine, white = K.material('island_pine', rough=.5, image=_pine(K.TEX/'pine.jpg')), K.material('drawer_white', (.88, .89, .89), .45)
    grey, light = K.material('tray_grey', (.105, .108, .122), .5), K.material('tray_floor', (.40, .41, .43), .6)
    y0, y1, z1, z0, back = -width_far, .3855, .0756, -.1002, .520
    front = K.box('drawer', (0, y0, z0), (.0160, y1, z1), steel, .0008, 1)
    K.paint(front, side, lambda c, n: abs(n.x) < .5)
    K.paint(front, white, lambda c, n: n.x > .5)
    d = [front, handle('rod', -.228, .228, -.0158, .027, K.material('rod_steel', (.80, .80, .80), .18, .85))]
    for name, lo, hi in (('near', (.0161, .3725, -.100), (back, .3855, .0155)),
                         ('far', (.0161, -.3870, -.100), (back, -.3740, .0155)),
                         ('back', (back+.0001, -.3870, -.100), (back+.013, .3855, 0))):
        d.append(K.slab(f'board_{name}', lo, hi, pine, .30, .001))
    d.append(K.box('bottom', (.0161, -.3739, FLOOR-.008), (back-.0001, .3724, FLOOR), white))
    # The tray: a dark moulding, three troughs with slanted walls.
    t0, t1, x0, x1, rim = tray_y+.004, tray_y+.349, .042, .448, -.0255
    tray = K.extrude('tray', K.rounded_rect((x0, t0), (x1, t1), .022, 5), FLOOR+.0002, rim, grey, .002, 2)
    for i, (p, q) in enumerate(((.010, .111), (.116, .2205), (.2255, .343))):
        u, v = .013 if i else .005, .013 if i < 2 else .005   # the partitions are as good as sharp on top and widen towards the floor

        def ring(z, g, h, k, r):
            return [(x, y, z) for x, y in K.rounded_rect((x0+.007+k, tray_y+p+g), (x1-.007-k, tray_y+q-h), r, 5)]
        w = K.loft(f'trough_{i}', [ring(TRAY, u, v, .0045, .014), ring(-.045, 0, 0, .0015, .012), ring(rim+.004, 0, 0, 0, .012)], light)
        K.paint(w, grey, lambda c, n: abs(n.z) < .7)
        K.cut(tray, w)
    dip = [(x0+.010, .02), (x0+.010, -.0490), (.115, -.0535), (.190, -.0605), (.280, -.0700), (.330, -.0735),
           (.400, -.0735), (x1-.012, -.0600), (x1-.010, .02)]  # the partitions sink towards the middle
    K.cut(tray, K.move(K.extrude('low', dip[::-1], -tray_y-.300, -tray_y-.050, grey), rot=(90, 0, 0)))
    return d+[tray]


def on(z, x, y):
    return x, y, z


def common_drawer(dy, late=False):
    """What stays in the drawer in all recordings: clips, screwdriver, glue, spatula, wooden box, scissors, a jar."""
    d, F = [], FLOOR
    yellow, blue = K.material('clip_yellow', (.86, .80, .06), .4), K.material('clip_blue', (.03, .33, .75), .4)
    teal = K.material('clip_teal', (.02, .27, .36), .4)
    for i, (a, b, m) in enumerate((((.071, .012), (.066, .068), yellow),
                                   ((.050, .012), (.048, .068), teal)) if late else (((.084, .022), (.076, .078), yellow),
                                   ((.063, .024), (.058, .080), teal))):
        d += lay([K.box(f'clip_{i}', (0, -.0055, 0), (.056, .0055, .013), m, .0015, 2)], (a[0], a[1]+dy, TRAY+.0002), (b[0], b[1]+dy, TRAY+.0002))
    dark, bright = K.material('driver_black', (.02, .02, .05), .4), K.material('driver_yellow', (.95, .78, .02), .4)
    grip = K.revolve('driver', [(0, 0), (.012, .001), (.0155, .008), (.0165, .030), (.0135, .055), (.0110, .070),
                                (.0145, .080), (.0145, .090), (.0085, .098), (0, .099)], dark, 28)
    K.paint(grip, bright, lambda c, n: .012 < c.z < .060 and abs(c.x) > .008)
    K.move(grip, rot=(0, 90, 0))
    a, b = np.array([.271, -.085, F+.0168]), np.array([.171, -.257, F+.0040])
    d += lay([grip]+[K.move(p, (.098, 0, 0)) for p in rod('driver_rod', np.linalg.norm(b-a)-.098, .0029)], a, b)
    # Grey turner beside the tray, a wooden handle, the glue stick, a cap, a wooden box.
    turner = K.extrude('turner',
                       [(0, -.012), (.190, -.013), (.212, -.031), (.318, -.030), (.318, .030), (.212, .030), (.190, .011), (0, .010)],
                       0, .0035, K.material('turner_grey', (.23, .24, .24), .5), .001, 1)
    d += lay([turner], *(((.062, -.075, F+.0003), (.385, -.058, F+.0003)) if late else ((.082, -.058, F+.0003), (.404, -.036, F+.0003))))
    if late:
        d += lay(corkscrew('corkscrew'), (.2565, -.081, F+.0003), (.381, -.106, F+.0003))
        d += lay([K.box('clip_floor', (0, -.0055, 0), (.056, .0055, .012), blue, .0015, 2)], (.196, -.188, F+.0003), (.197, -.132, F+.0003))
    d += lay(turned('wood_grip', .16, ((0, .008, .006), (.1, .012, .008), (.7, .014, .008), (1, .008, .005)), ('old_wood', (.33, .17, .08), .6)),
             (.30, -.100, F+.0085), (.455, -.080, F+.0085))
    d += lay(rod('glue', .075, .0135, ('glue_green', (.01, .24, .13), .35)), (.375, -.120, F+.0137), (.425, -.066, F+.0137))
    d.append(K.move(K.revolve('cap', [(0, 0), (.016, 0), (.019, .004), (.012, .022), (.011, .034), (0, .035)],
                              K.material('cap_white', (.85, .85, .83), .4), 28), (.470, -.045, F+.0002)))
    wood = K.material('box_wood', (.52, .34, .20), .6)
    for i, (lo, hi) in enumerate((((.322, -.255, 0), (.500, -.246, .070)), ((.322, -.365, 0), (.330, -.2551, .070)),
                                  ((.3301, -.365, 0), (.500, -.2551, .006)), ((.3301, -.365, .0061), (.500, -.357, .070)))):
        d.append(K.box(f'crate_{i}', (*lo[:2], lo[2]+F+.0002), (*hi[:2], hi[2]+F), wood, .001, 1))
    d.append(K.move(K.revolve('packing', [(0, 0), (.030, 0), (.040, .02), (.030, .05), (.012, .068), (0, .070)],
                              K.material('packing', (.62, .56, .52), .4), 24), (.410, -.306, F+.0065)))
    red = K.material('scissors_red', (.70, .04, .03), .4)
    for i, (x, y) in enumerate(((.085, -.026), (.112, -.020))):
        o = K.extrude(f'eye_{i}', K.oval(x, y, .0165, .012, .012), F+.0002, F+.0102, red, .003, 2)
        d.append(K.cut(o, K.extrude('hole', K.oval(x, y, .0095, .0060, .0060), F-.02, F+.04, red)))
    d.append(K.box('scissors_blades', (.129, -.030, F+.0003), (.235, -.016, F+.0043), mat(STEEL), .001, 1))
    d += lay(rod('jar', .10, .019, ('jar_white', (.55, .54, .68), .4)), (.480, -.030, F+.0192), (.480, -.130, F+.0192))
    return d


def table_knife(name, L=.197):
    """Butter knife with a thin neck and a short wide blade."""
    return [bar(f'{name}_grip', [(0, 0, 0), (.0015, 0, 0), (.006, 0, 0), (.020, 0, 0), (.045, 0, 0), (.080, 0, 0), (.105, 0, 0), (.112, 0, 0)],
                [(.0045, .0010), (.0075, .0014), (.0098, .0017), (.0105, .0018), (.0088, .0019), (.0040, .0026), (.0030, .0026), (.0034, .0022)], mat(STEEL)),
            K.extrude(f'{name}_blade',
                      [(.110, -.0040), (.116, -.0092), (L-.027, -.0090), (L, .0040), (L-.016, .0092), (.116, .0088), (.110, .0040)],
                      -.0012, .0010, mat(BLADE), .0003, 1)]


def sharpener(name, L, grip=.115):
    """Honing steel: thin rod, black handle with a guard."""
    return rod(f'{name}_rod', L-grip, .0058, r2=.0045)+[K.move(p, (L-grip+.0002, 0, 0)) for p in rod(f'{name}_guard', .012,
            .0150, GRIP, .0140)+[K.move(q, (.0122, 0, 0)) for q in rod(f'{name}_grip', grip-.0124, .0110, GRIP, .0120)]]


def cutlery(which, dy):
    """What changes from one recording to the next, everything in the tray. What a recording moves is not here but in its sim."""
    T, d = TRAY+.0003, []
    late = which in ('ladle', 'spatula')
    if late:
        d += lay(chef('knife_a', .333, .112, .046), on(T+.004, .037, .143), on(T+.022, .3615, .2335))
        d += lay(chef('knife_b', .312, .112, .030), on(T, .078, .203), on(T, .3865, .2535))
        d += lay(chef('knife_c', .260, .108, .020), on(T, .079, .184), on(T, .335, .222))
        d += lay(fork('fork_b', .176, .0085, .0115), on(T, .250, .202), on(T+.008, .425, .208))
        for i in range(3):
            d += lay(fork(f'fork_c{i}', .222, .0105, .0135), on(T+.0045*i, .412-.003*i, .1225), on(T+.018+.0045*i, .1945-.003*i, .079))
        d += lay(spoon('spoon_a', .219, .034, .0225), on(T, .2065, .0505), on(T, .4245, .0700))
        d += lay(fork('fork_e', .197, .0095, .0125), on(T+.0120, .222, .1255), on(T+.0100, .416, .163))
        d += lay([K.extrude('flat_bar', K.rounded_rect((0, -.006), (.104, .006), .005, 4), 0, .0025, mat(STEEL), .0006, 1)],
                 on(T+.0070, .248, .1625), on(T+.0025, .352, .1646))
        d += lay(sharpener('steel', .345), (.4005, .3335, T+.0048), (.0565, .3166, T+.0122))
        if which == 'ladle':
            d += lay(flat_spoon('slotted_spoon', .353, .158, r=.011), (.0768, .2935, T+.0114), (.429, .3030, T+.0100))
        return d
    d += lay([K.box('clip_big', (0, -.006, 0), (.062, .006, .012), K.material('clip_blue', (.03, .33, .75), .4), .0015, 2)],
             on(T, .098, .030), on(T, .155, .048))
    d += lay(chef('knife_a', .307, .112, .046), on(T+.004, .056, .165), on(T+.024, .361, .196))
    d += lay(chef('knife_b', .298, .112, .030), on(T, .085, .199), on(T, .382, .214))
    d += lay(chef('knife_c', .240, .105, .020), on(T, .154, .149), on(T, .392, .162))
    d += lay(fork('fork_b', .176, .0085, .0115), on(T, .250, .192), on(T+.008, .425, .198))
    d += lay(fork('fork_c', .200, .0105, .0135), on(T, .222, .034), on(T+.018, .421, .036))
    if which == 'spoon':
        d += lay(fork('fork_a', .19, .0085, .0115), on(T, .205, .134), on(T+.022, .392, .160))
        d += lay(spoon('spoon_a', .200, .032, .0215, wide=.0120), on(T, .218, .062), on(T, .416, .041))
        d += lay(ladle('ladle'), (.075, .276, T+.0170), (.412, .268, T+.0300))
        d += lay(scoop('scoop', .19), on(T+.0135, .249, .300), on(T+.0145, .435, .302))
        d += lay(rod('steel_bar', .165, .0072)+[K.move(p, (.1655, 0, 0)) for p in rod('steel_bar_grip', .115, .0118, GRIP, .0100)],
                 (.360, .322, T+.0125), (.082, .3175, T+.0120))
        d += lay(ring_peeler('ring'), on(T, .330, .1005), on(T, .4275, .084))
        d += lay(corkscrew('corkscrew'), on(T, .176, .083), on(T, .293, .097))
        d += lay(peeler('peeler'), (.324, .066, T+.0115), (.4095, .2055, T+.0540))
    if which == 'peeler':
        d += lay(fork('fork_d', .200, .0105, .0135), on(T+.0040, .220, .030), on(T+.0220, .419, .032))
        d += lay(ring_peeler('ring'), on(T+.0072, .331, .0950), on(T+.0072, .431, .0935))
        d += lay(corkscrew('corkscrew'), on(T, .163, .076), on(T+.036, .2725, .130))
        d += lay([K.extrude('flat_bar', K.rounded_rect((0, -.006), (.097, .006), .005, 4), 0, .0025, mat(STEEL), .0006, 1)],
                 on(T+.0120, .250, .1405), on(T+.0070, .347, .1530))
        d += [K.extrude('hinge', K.oval(.3765, .1625+dy, .0105, .0105, .0105), T, T+.0143, mat(STEEL), .001, 2)]
        d += lay(sharpener('steel', .345), (.4025, .3246, T+.0048), (.0594, .3093, T+.0122))
    return d


@K.model
def drawer_island(which='spoon', travel=.4137, dy=0.):
    """The drawer stands fully open, at its stop, in every recording. dy: how far the tray lies nearer to the sink than in the spoon recording."""
    d = K.gather('drawer', drawer(dy)+common_drawer(dy, which in ('ladle', 'spatula'))+cutlery(which, dy))
    return island()+[d], dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., round(travel+.0005, 4)], q0=travel))


@K.model
def big_spoon():
    """The table spoon, 221 mm long; the end of its handle at 0, its bowl along +x, lying on z = 0."""
    return spoon('spoon')


def pail(x, y, yaw):
    """Rounded square bucket with a bin bag hanging out under its green lid."""
    white, bag = K.material('pail_white', (.84, .85, .85), .45), K.material('bin_bag', (.66, .78, .70), .35)
    green = K.material('lid_green', (.02, .36, .15), .35)
    def ring(z, a, r):
        return [(p[0], p[1], z) for p in K.rounded_rect((-a, -a), (a, a), r, 6)]
    body = K.loft('pail', [ring(0, .092, .045), ring(.004, .096, .047), ring(.10, .103, .05), ring(.235, .112, .05)], white)
    rim = K.loft('pail_bag', [ring(.150, .1165, .052), ring(.170, .1205, .052), ring(.215, .1210, .052), ring(.2495, .1225, .052)], bag)
    K.cut(rim, K.loft('inside', [ring(.14, .1155, .05), ring(.2352, .1155, .05)], bag))
    lid = K.loft('pail_lid', [ring(.2497, .124, .053), ring(.262, .127, .054), ring(.268, .122, .05), ring(.272, .10, .045)], green)
    strap = K.sweep('pail_strap', K.smooth([(-.128, .020, .235), (-.150, .055, .170), (-.150, .110, .110),
            (-.118, .150, .085), (-.050, .165, .090), (.030, .150, .150), (.040, .1285, .235)], 6),
                    [(-.010, -.0012), (.010, -.0012), (.010, .0012), (-.010, .0012)], green, (0, 0, 1))
    return [K.move(K.move(p, rot=(0, 0, yaw)), (x, y, TOP+.0003)) for p in (body, rim, lid, strap)]


def scissors(tip, pivot, a, b):
    dark = K.material('scissors_black', (.03, .03, .035), .4)
    z = TOP+.0014
    p = lay([K.extrude('scissors_blade', [(0, -.007), (.085, -.0012), (.088, .0012), (0, .007)], 0, .003, mat(STEEL), .0003, 1)], on(z, *pivot), on(z, *tip))
    for i, e in enumerate((a, b)):
        L = np.hypot(e[0]-pivot[0], e[1]-pivot[1])
        o = K.extrude(f'scissors_eye_{i}', K.oval(-.004, 0, .021, .0135, .0135, 2.3), 0, .009, dark, .003, 2)
        K.cut(o, K.extrude('hole', K.oval(-.004, 0, .0140, .0080, .0080), -.01, .03, dark))
        p += lay([o, K.box(f'scissors_arm_{i}', (.0145, -.0045, .0004), (L+.012, .0045, .0080), dark, .002, 2)], on(z, *e), on(z, *pivot))
    return p


def orange_peeler(a, b):
    m = K.material('orange', (.95, .42, .03), .4)
    ob = _tool('orange_peeler', [(0, 0, 0), (.02, 0, .001), (.06, 0, 0), (.10, 0, -.001), (.135, 0, 0)],
               [(.003, .003), (.0065, .0045), (.0085, .0050), (.0075, .0045), (.004, .003)], m)
    K.paint(ob, K.material('orange_tip', (.95, .72, .05), .4), lambda c, n: c.x < .035)
    return lay([ob], a, b)


@K.model
def kitchen_island_counter(which='spoon'):
    """What stands and lies on the island and stays there."""
    from models.lab_tableware import Heap
    d, z = [], TOP+.0003
    d += pail(.329, -.070, -20)
    glaze = K.material('glaze', (.90, .90, .90), .2)
    cup = K.revolve('white_mug', [(0, 0), (.032, 0), (.036, .004), (.042, .095), (.0390, .095), (.0335, .008), (0, .006)], glaze, 48)
    ear = K.sweep('mug_ear', K.smooth([(-.036, 0, .078), (-.058, 0, .080), (-.068, 0, .055), (-.055, 0, .028), (-.034, 0, .022)], 5), K.oval(0, 0, .0055, .0035, .0035, 2., 14), glaze, (0, 1, 0))
    d += [K.move(p, (.335, -.430, z)) for p in (cup, ear)]
    bag, print_ = K.material('packet', (.80, .82, .78), .4), K.material('packet_green', (.16, .42, .14), .4)
    pk = K.loft('packet', [[(p[0], p[1], h) for p in K.rounded_rect((-w, -t), (w, t), min(t, .02)*.9, 4)] for h, w, t in ((0, .044, .020), (.006, .047, .025), (.05, .048, .030), (.12, .047, .027), (.17, .046, .015), (.20, .046, .003))], bag)
    K.paint(pk, print_, lambda c, n: c.z > .085 and (c.z > .13 or abs(c.x) < .03))
    d.append(K.move(K.move(pk, rot=(0, 0, 17)), (.092, -.374, z)))
    pet, cap = K.material('pet', (.62, .66, .66), .08), K.material('bottle_label', (.50, .22, .20), .4)
    b = K.revolve('flask', [(0, 0), (.026, 0), (.0325, .008), (.0325, .055), (.030, .060), (.0325, .065), (.0325, .120), (.024, .150), (.0125, .170), (.0125, .190), (0, .190)], pet, 40)
    K.paint(b, cap, lambda c, n: .070 < c.z < .100)
    d += lay([K.move(b, rot=(0, 90, 0))], on(z+.0327, .252, -.385), on(z+.0327, .207, -.200))
    late = which in ('ladle', 'spatula')
    d += lay(chef('far_knife', .245, .118, .030), on(z, .300, .655), on(z, *((.1730, .4530) if late else (.1955, .4486))))
    paper = K.material('brown_paper', (.50, .36, .23), .75)
    d.append(K.extrude('paper', [(.015, -.096), (.033, -.152), (.100, -.198), (.224, -.171), (.224, -.090), (.1995, .008), (.068, .013)], z, z+.0012, paper))
    d.append(K.extrude('paper_fold', [(.120, -.182), (.214, -.160), (.193, -.004), (.170, -.002)], z+.0014, z+.0028, paper))
    d += scissors((.183, -.108), (.125, -.176), (.083, -.183), (.081, -.222))
    if which == 'spoon':
        d += lay(table_knife('butter_knife'), (0, -.107, z+.0050), (.156, .009, z+.0050))
        d += lay(white_peeler('white_peeler', .184, .108), on(z, .1035, .011), on(z, .236, .139))
        d += opener(((.208, .225, TOP+.0245), (.186, .245, TOP+.0225)), ((.1557, .1339, TOP+.0245), (.0975, .1963, TOP+.0265)), z)
        d += orange_peeler((.0473, .112, TOP+.0230), (.152, .162, TOP+.0100))
        d += lay(flat_spoon('slotted_spoon', .353, .156), on(TOP+.0098, -.0016, .1534), on(TOP+.0098, .2182, .4312))
    if which == 'peeler':
        d += lay(ladle('ladle', .3425, .160), (.0067, .0432, TOP+.0098), (.327, .1644, TOP+.0181))
        d += lay(white_peeler('white_peeler', .184, .108, .0015), on(z, .1037, .0049), on(z, .2235, .1445))
        d += opener(((.205, .239, TOP+.030), (.1805, .2486, TOP+.030)), ((.169, .132, TOP+.0215), (.103, .194, TOP+.0215)), z)
        d += orange_peeler((.0545, .1778, TOP+.0220), (.182, .134, TOP+.0055))
        d += lay(flat_spoon('slotted_spoon', .353, .156), on(TOP+.0098, .0217, .1441), on(TOP+.0098, .2302, .4296))
        d += lay(flat_spoon('solid_spoon', .354, .160, holes=False, a=.058, b=.038), on(TOP+.0098, -.0167, .1623), on(TOP+.0238, .1766, .4591))
        d += lay(scoop('scoop', .185), on(TOP+.0136, .0133, .2505), on(TOP+.0140, .1015, .4128))
    if late:
        d += lay(table_knife('butter_knife'), (.010, -.096, z+.0050), (.173, .012, z+.0050))
        d += lay(ladle('ladle', .3425, .160), (.0171, .041, TOP+.0098), (.3365, .1630, TOP+.0181))
        d += lay(white_peeler('white_peeler', .184, .108, .0015), on(z, .1000, .0148), on(z, .2220, .1530))
        d += lay(peeler('green_peeler'), (.114, -.014, TOP+.0128), (.2755, .0560, TOP+.0116))
        d += lay(ring_peeler('ring', thick=.0100), on(z, -.0025, .1300), on(z, .0990, .1030))
        d += opener(((.1993, .2383, TOP+.030), (.1763, .2578, TOP+.030)), ((.1755, .1390, TOP+.0215), (.110, .190, TOP+.0215)), z)
        d += orange_peeler((.0633, .1790, TOP+.0220), (.195, .149, TOP+.0055))
        d += lay(scoop('scoop', .185), on(TOP+.0136, .0175, .2500), on(TOP+.0140, .1050, .4130))
    d += [Heap([(.344, .305), (.326, .375), (.312, .470), (.420, .478), (.522, .460), (.565, .380), (.560, .270), (.456, .212)], (.44, .345), .035, 5).mesh('cloth', K.material('cloth_blue', (.12, .28, .62), .85))]
    K.move(d[-1], (0, 0, TOP+.0003))
    return d


@K.model
def loose_fork():
    return fork('fork', .200, .0105, .0135)


@K.model
def butter_knife():
    return table_knife('knife')


@K.model
def slotted_spoon():
    return flat_spoon('slotted', .353, .158, r=.0098)
