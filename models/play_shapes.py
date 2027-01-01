"""Things that are carried to a named place, measured from the calibrated room cameras of the DROID recordings."""
from math import cos, degrees, exp, pi, radians, sin

import numpy as np
from mathutils import Vector

from models import kit as K
from models.vegetable_basket import _tail


@K.model
def play_eggplant(long=.0240, wide=.0310, up=.0345, held=.0262):
    """Plush toy eggplant, purple with a green end, 7 cm long, in the shape it has between the jaws: its thick end is a short ball round the origin; from x = +.005 on it is pressed flat to `held`
    between y = +-held/2, as the jaws squeeze the soft thing; ours is stiff and has this flat place from the start. Points every 4 mm there. Flat below, above and at the sides: plush does not roll on."""
    skin, cap = K.material('vegetable_purple', (.20, .070, .36), .95), K.material('vegetable_cap', (.10, .42, .16), .9)
    h, rows = held/2, [(-long, .0060, .0070, .0070, 2.)]
    for k in range(1, 10):
        x = -long*cos(pi*k/20)
        a = (1-(x/long)**2)**.5
        rows.append((x, wide*a, up*a, up*a, 2.2))
    rows += [(-.0010, .0290, up, up, 2.2), (.0012, .0225, up, up, 2.3), (.0032, h+.0040, up, up, 2.6)]
    rows += [(x, h+(.0008 if x < .007 else 0), u, u, 3.8) for x, u in ((.0052, up-.0002), (.0090, up-.0006), (.0130, up-.0012), (.0170, up-.0020), (.0210, up-.0032), (.0250, up-.0048), (.0290, up-.0068), (.0330, up-.0092), (.0370, up-.0122), (.0400, up-.0150))]
    rows += [(.0425, h-.0020, .0160, .0160, 3.), (.0442, h-.0060, .0120, .0120, 2.4), (.0450, .0025, .0060, .0060, 2.)]
    body = _tail(rows, 'eggplant', skin)
    for i, (n, d) in enumerate((((0, 0, -1), up-.0015), ((0, 0, 1), up-.0015), ((0, -1, 0), wide-.0010), ((0, 1, 0), wide-.0010), ((0, -1, -1), .0305), ((0, 1, -1), .0305), ((0, -1, 1), .0305), ((0, 1, 1), .0305), ((-1, 0, 0), long-.0015))):
        off = K.box(f'off_{i}', (-.05, -.05, d), (.05, .05, d+.02), skin)
        K.move(off, rot=[degrees(a) for a in Vector((0, 0, 1)).rotation_difference(Vector(n).normalized()).to_euler()])
        body = K.cut(body, off)
    K.paint(body, cap, lambda c, n: c.x > .0385)
    return [body]


def _rings(outline, t, b, step=.005):
    """A block from an outline: rounded edges (b) and points every `step` up its sides, so that jaws find them."""
    cx, cy = sum(p[0] for p in outline)/len(outline), sum(p[1] for p in outline)/len(outline)
    q = K.subdivide(outline, step)
    small = lambda d: [(cx+(x-cx)*(1-d), cy+(y-cy)*(1-d)) for x, y in q]
    n = max(2, round((t-2*b)/step))
    return [[(x, y, 0.) for x, y in small(.04)]]+[[(x, y, b+(t-2*b)*k/n) for x, y in small(0)] for k in range(n+1)]+[[(x, y, t) for x, y in small(.04)]]


@K.model
def square_wedge(leg=.0715, t=.0350, rgb=(.90, .60, .06), tag='yellow'):
    """Toy building block: half a square, a triangle with a right angle, lying flat. Origin under the middle of the triangle, the legs along +x and +y."""
    c = leg/3
    return [K.loft('wedge', _rings([(-c, -c), (leg-c, -c), (-c, leg-c)], t, .0012), K.material(f'play_shape_wood_{tag}', rgb, .6))]


@K.model
def play_brick(size=(.0760, .0350, .0340), rgb=(.72, .075, .020), tag='red'):
    """Toy building block, a plain brick, long along x, z = 0 its underside."""
    x, y = size[0]/2, size[1]/2
    return [K.loft('brick', _rings([(-x, -y), (x, -y), (x, y), (-x, y)], size[2], .0012), K.material(f'play_shape_wood_{tag}', rgb, .6))]


@K.model
def round_bridge(size=(.0700, .0350, .0340), r=.0175, rgb=(.02, .50, .22), tag='green'):
    """Toy building block with a half round hollow in its top, long along x."""
    x, y, h = size[0]/2, size[1]/2, size[2]
    line = [(-x, 0), (x, 0), (x, h), (r, h)]+[(r*cos(pi*k/12), h-r*(1-(k/6-1)**2)**.5) for k in range(1, 12)]+[(-r, h), (-x, h)]
    return [K.extrude('bridge', line, -y, y, K.material(f'play_shape_wood_{tag}', rgb, .6), axes='xzy')]


@K.model
def half_disc(r=.0180, t=.0300, rgb=(.86, .50, .16), tag='orange'):
    """The half round piece that was sawn out of the bridge, flat side up."""
    line = [(r*cos(pi+pi*k/14), r+r*0+r*-1*(1-(k/7-1)**2)**.5) for k in range(15)]
    return [K.extrude('half_disc', line, -t/2, t/2, K.material(f'play_shape_wood_{tag}', rgb, .6), axes='xzy')]


@K.model
def orange_bear(held=.0400):
    """Orange plastic toy of round lumps, 74 mm long, lying along x: a small knob at +x, a broad lump, then two pairs of lumps with a groove between them. Between x = -.034 and -.008, where the jaws
    hold it, its sides are flat and `held` apart, points every 4 mm. Its underside is flat at z = -.0130."""
    h, skin = held/2, K.material('play_shape_orange', (1.0, .44, .006), .35)
    rows = [(-.0410, .0080, .0060, 0), (-.0395, .0135, .0100, .001), (-.0370, .0180, .0128, .003),
            (-.0340, h, .0144, .0045), (-.0300, h, .0150, .005), (-.0260, h, .0144, .0045), (-.0225, h, .0128, .0035),
            (-.0195, h, .0126, .0035), (-.0160, h, .0143, .0045), (-.0120, h, .0150, .005), (-.0080, h, .0145, .0045),
            (-.0045, .0182, .0128, .003), (-.0015, .0175, .0122, .001), (.0020, .0186, .0140, 0), (.0060, .0196, .0151, 0),
            (.0100, .0199, .0155, 0), (.0140, .0186, .0147, 0), (.0175, .0155, .0126, 0), (.0202, .0112, .0095, 0),
            (.0220, .0084, .0076, 0), (.0245, .0086, .0080, 0), (.0275, .0080, .0076, 0), (.0305, .0058, .0055, 0),
            (.0325, .0025, .0024, 0)]
    loops = []
    for x, w, u, g in rows:
        ring = []
        for k in range(40):
            a = 2*pi*k/40
            y, z = (abs(f)**(2/(2.6 if sin(a) > -1e-9 else 1.9))*(1 if f > 0 else -1) for f in (cos(a), sin(a)))
            ring.append((x, w*y, u*z-(g*exp(-(w*y/.0045)**2) if z > 0 else 0)))
        loops.append(ring)
    return [K.cut(K.loft('bear', loops, skin), K.box('under', (-.05, -.05, -.05), (.05, .05, -.0130), skin))]


@K.model
def candle_stand(r=.0478, height=.0905, foot=.0207):
    """Black iron candle stand: a flat round foot, a bell, a thin neck, and a funnel that opens to a wide thin rim; a ball lies in the funnel. Measured from the outline in one picture."""
    k = r/.0478
    out = [(0, 0), (foot-.0012, 0), (foot, .0010), (foot, .0030), (foot-.0025, .0050), (.0140, .0070), (.0128, .0110),
           (.0126, .0180), (.0122, .0260), (.0108, .0330), (.0080, .0375), (.0058, .0395), (.0055, .0425), (.0066, .0455),
           (.0085, .0500),
           (.0110, .0576), (.0140, .0680), (.0180, .0740), (.0230, .0781), (.0290, .0808), (.0345, .0830), (.0410, .0858),
           (r-.0006, height-.0016), (r, height-.0008), (r-.0008, height)]
    inside = [(.0405*k, .0876), (.0345*k, .0852), (.0290, .0830), (.0240, .0808), (.0190, .0775), (.0150, .0735), (.0110, .0690), (.0060, .0668), (0, .0664)]
    return [K.revolve('stand', out+inside, K.material('play_shape_iron', (.055, .052, .046), .42), 64)]


@K.model
def wood_crown(long=.0560, deep=.0290, up=.0210):
    """Puzzle piece of brown wood: a straight back along x (y = 0), and three teeth towards +y, 'up' high."""
    x = long/2
    line = [(-x, 0), (x, 0), (x+.0040, deep), (x*.52, deep*.55), (.0010, deep*.92), (-x*.50, deep*.55), (-x-.0040, deep)]
    return [K.extrude('crown', line, 0, up, K.material('play_shape_puzzle', (.40, .22, .12), .55), .0010, 2)]


@K.model
def window_console(ground=-.86):
    """The room of the tennis ball in the arm's frame, z = 0 the top of a white built-in console under two windows, with drawers in front; on it, fixed: a clear cup, a crumpled napkin, a black battery, a light blue packet. The house of
    bedroom_window_counter (its room and lights are taken from there)."""
    M = K.material
    white, wall, floor = M('sill_white', (.80, .80, .78), .30), M('sill_wall', (.44, .43, .40), .9), M('sill_floor', (.17, .12, .085), .9)
    trim = M('sill_trim', (.84, .84, .82), .5)
    sky, leaf, pale = M('sill_sky', (.80, .88, .95), .5, emit=2.2), M('play_shape_leaf', (.30, .35, .25), .9, emit=.5), M('sill_pale', (.72, .71, .67), .9)
    a, b = (-.239, .971), (.971, .239)                    # along the console to the left, and towards the window
    P0 = .3180, .0783                                     # on its front edge
    at = lambda s, d: (P0[0]+s*a[0]+d*b[0], P0[1]+s*a[1]+d*b[1])

    def bar(n, s0, s1, d0, d1, z0, z1, m, r=0.):
        pts = [at(s0, d0), at(s0, d1), at(s1, d1), at(s1, d0)]
        return K.extrude(n, pts, z0, z1, m, r, 2) if r else K.extrude(n, pts, z0, z1, m)
    parts = [bar('top', -.52, 1.10, 0, .4600, -.030, 0, white, .003), bar('body', -.50, 1.08, .025, .4600, ground+.0002, -.0302, white)]
    for i in range(3):
        s = -.47+.52*i
        for k, (z0, z1) in enumerate(((-.200, -.050), (-.44, -.215), (-.76, -.455))):
            parts += [bar(f'drawer_{i}{k}', s, s+.48, .012, .0248, z0, z1, white, .002),
                      bar(f'knob_{i}{k}', s+.225, s+.255, -.012, .0118, (z0+z1)/2-.012, (z0+z1)/2+.012, M('sill_knob', (.62, .64, .65), .1), .004)]
    parts += [bar('ledge', -1.9, 1.6, .4604, .5400, -.0300, .0430, trim, .004),
              bar('ledge_2', -1.9, 1.6, .4804, .5400, .0432, .1000, trim, .003),
              bar('wall_low', -2.1, 1.9, .5402, .62, ground+.0002, .1000, trim),
              bar('wall_high', -2.1, 1.9, .5402, .62, .85, 1.50, wall)]
    parts += [bar(f'post_{i}', s0, s1, .5000, .62, .1004, .8498, trim) for i, (s0, s1) in enumerate(((-2.1, -1.25), (-.50, -.25), (.33, 1.9)))]
    parts += [bar(f'sash_{i}{k}', s0, s1, .560, .590, z0, z1, trim) for i, (s0, s1) in enumerate(((-.2498, .3298),
            (-1.2498, -.5002))) for k, (z0, z1) in enumerate(((.1004, .140), (.445, .475), (.815, .8498)))]
    parts += [bar('sky', -2.0, 1.8, .95, .98, .30, 1.40, sky), bar('trees', -2.0, 1.8, .92, .9498, -.30, .42, leaf)]
    parts += [K.box('floor', (-2.6, -2.2, ground-.05), (2.4, 2.3, ground), floor),
              K.box('ceiling', (-2.7, -6.2, 1.5004), (2.9, 2.4, 1.55), trim),
              K.box('end_wall', (-.10, -2.28, ground), (2.4, -2.2002, 1.50), wall),
              K.box('end_casing', (-.20, -2.29, ground), (-.1002, -2.16, 1.50), trim),
              K.box('left_wall', (-2.6, 2.3002, ground), (2.4, 2.38, 1.50), pale),
              K.box('near_wall', (-2.68, -6.2, ground), (-2.6002, 2.4, 1.50), pale),
              K.box('floor_2', (-2.6, -6.2, ground-.05), (2.4, -2.2002, ground), M('sill_oak', (.80, .72, .58), .5)),
              K.box('wall_2', (-2.6, -6.28, ground), (2.4, -6.2002, 1.50), M('sill_cream', (.88, .86, .80), .9)),
              K.box('window_2', (-1.9, -6.195, -.1), (-.7, -6.18, 1.2), sky),
              K.box('sofa_seat', (-1.5, -5.1, ground+.0002), (.2, -4.3, ground+.42), M('sill_sofa', (.52, .45, .32), .9), .06, 3),
              K.box('sofa_back', (-1.5, -5.35, ground+.0002), (.2, -5.1002, ground+.85), M('sill_sofa', (.52, .45, .32), .9), .06, 3)]
    lamp = M('panel_light', (1., .98, .95), .5, emit=9.)
    parts += [K.box(f'lamp_{i}', (x, y, 1.47), (x+.55, y+.55, 1.5000), lamp) for i, (x, y) in enumerate(((-.9, -.9), (-.6, .9)))]
    # what lies there
    clear = M('sill_clear', (.93, .95, .95), .08, clear=.92)
    parts.append(K.move(K.revolve('clear_cup', [(0, 0), (.0325, 0), (.0335, .001), (.0530, .102), (.0560, .1030),
            (.0560, .1050), (.0518, .1050), (.0323, .0026), (0, .0022)], clear, 48), (.6333, -.1970, .0004)))
    rings, ph = [], (1.1, 4.0, 2.2, 5.3)
    wob = lambda q: 1+.15*sin(3*q+ph[0])+.10*sin(5*q+ph[1])+.05*sin(9*q+ph[2])
    for t, z in ((.02, 0), (.97, 0), (1., .0015), (.90, .010), (.74, .022), (.52, .033), (.30, .040), (.03, .042)):
        rings.append([(.592+.075*t*wob(q)*cos(q), .055+.100*t*wob(q)*sin(q),
                       .0004+z*(1+.35*sin(7*q+ph[3])*t*(1-t)*4)) for q in (2*pi*j/44 for j in range(44))])
    parts.append(K.loft('napkin', rings, M('sill_paper', (.86, .87, .88), .9)))
    parts.append(K.move(K.box('battery', (-.0200, -.0200, 0), (.0200, .0620, .0320), M('play_shape_battery', (.020, .020, .022), .35), .003, 2),
                        (.4745, .4480, .0004), (0, 0, 15.5)))
    parts.append(K.move(K.box('packet', (0, 0, 0), (.1430, .1310, .0160), M('play_shape_packet', (.42, .62, .70), .5), .003, 2),
                        (.4248, .4445, .0004), (0, 0, 107.5)))
    return parts


@K.model
def yellow_duck(H=.0644, held=.0260, grip=10.):
    """Yellow rubber duck, 8 cm long, its beak towards +x, standing on a flat spot on z = 0. The jaws take its head from behind and in front, `grip` degrees out of its axis; the real head gives, ours has the two flat sides
    `held` apart from the start (points every 4 mm). Its beak sits 1 cm lower than the real one, under the jaws, where the real one is pressed."""
    rubber, orange = K.material('play_shape_duck', (.95, .80, .0), .5), K.material('play_shape_beak', (.92, .24, .01), .5)
    white, black = K.material('play_shape_eye', (.92, .92, .90), .4), K.material('play_shape_pupil', (.02, .02, .02), .4)

    def blob(name, c, r, m, low=None, n=36, k=20):
        rings = [[(c[0]+r[0]*sin(pi*i/k)*cos(2*pi*j/n), c[1]+r[1]*sin(pi*i/k)*sin(2*pi*j/n),
                   max(c[2]-r[2]*cos(pi*i/k), low if low is not None else -1.)+(.0002*sin(pi*i/k)*0)) for j in range(n)] for i in range(1, k)]
        return K.loft(name, rings, m)
    body = [(-.0480, .0035, .0365, .0030), (-.0455, .0080, .0350, .0060), (-.0410, .0155, .0315, .0100),
            (-.0360, .0220, .0270, .0140), (-.0300, .0268, .0230, .0170), (-.0220, .0302, .0205, .0185),
            (-.0130, .0318, .0195, .0190), (-.0030, .0318, .0190, .0188),
            (.0070, .0302, .0186, .0184), (.0150, .0268, .0184, .0176), (.0220, .0215, .0184, .0160),
            (.0270, .0150, .0186, .0130), (.0300, .0080, .0190, .0080), (.0312, .0025, .0194, .0030)]
    duck = K.loft('duck', [[(x, w*cos(2*pi*j/40), max(z+u*sin(2*pi*j/40), .0004*(1-0))) for j in range(40)] for x, w, z, u in body], rubber)
    hx, hz, r = .0175, .0475, .0170
    # the head: a ball between two flat sides, rings along the line between the jaws
    a, h = radians(grip), held/2
    rows = [(-h, .0095), (-h+.0010, .0118), (-.0088, .0146), (-.0044, .0164), (0, r), (.0044, .0164), (.0088, .0146), (h-.0010, .0118), (h, .0095)]
    head = K.loft('head',
                  [[(hx+t*cos(a)-q*cos(2*pi*j/40)*sin(a), t*sin(a)+q*cos(2*pi*j/40)*cos(a), hz+q*sin(2*pi*j/40)) for j in range(40)] for t, q in rows],
                  rubber)
    neck = K.loft('neck',
                  [[(hx-.0015+q*cos(2*pi*j/32), q*sin(2*pi*j/32), z) for j in range(32)] for z, q in ((.0240, .0125), (.0310, .0118), (.0370, .0110))],
                  rubber)
    K.join(duck, neck)
    K.join(duck, head)
    K.join(duck, blob('beak', (hx+.0130, 0, .0305), (.0150, .0085, .0032), orange, n=28, k=12))
    for s in (-1, 1):
        for m, d, q in ((white, .0004, .0034), (black, .0009, .0018)):
            n = Vector((.62, s*.70, .36)).normalized()
            if n.x*cos(a)+n.y*sin(a) > .76:                # this eye would lie on the flat side
                n = Vector((.36, s*.86, .36)).normalized()
            eye = K.move(K.revolve('eye', [(0, -.0012), (q, -.0012), (q*.8, .0002), (0, .0004)], m, 16),
                         rot=[degrees(v) for v in Vector((0, 0, 1)).rotation_difference(n).to_euler()])
            t = n.x*cos(a)+n.y*sin(a)
            reach = min(r, (h/abs(t)) if abs(t) > 1e-6 else r)
            K.join(duck, K.move(eye, tuple(Vector((hx, 0, hz))+n*(reach*.985+d))))
    return [duck]


@K.model
def play_vanity():
    """The stone counter with the oval basin of window_sink_vanity, as measured in the duck's recording: deeper, and it ends 44 cm right of the basin's middle. The tap does not move."""
    from models.motions import granite_vanity
    parts, _ = granite_vanity(y0=-.470, y1=.440, depth=.553)
    return [p for p in parts if not p.name.startswith(('drawer_', 'pull_'))]


@K.model
def bath_things():
    """What stands on that counter and is never moved, in the arm's frame, z = 0 the stone: a towel, three cartons, a purple jar, an electric toothbrush, a blue tube on its cap."""
    M = K.material
    white, teal = M('play_shape_carton', (.86, .87, .88), .5), M('play_shape_teal', (.05, .52, .50), .5)
    red, grey = M('play_shape_colgate', (.50, .36, .66), .4), M('play_shape_handle', (.20, .24, .34), .35)
    purple, blue = M('play_shape_lid', (.10, .06, .34), .35), M('play_shape_tube', (.22, .50, .70), .4)
    parts = []
    rings = []
    for t, z in ((.02, 0), (.97, 0), (1., .0020), (.92, .014), (.78, .027), (.55, .037), (.30, .043), (.03, .045)):
        rings.append([(.325+.085*t*(1+.13*sin(3*q+.6)+.08*sin(5*q+2.))*cos(q),
                       .285+.090*t*(1+.13*sin(3*q+.6)+.08*sin(5*q+2.))*sin(q),
                       .0004+z*(1+.30*sin(6*q+1.)*t*(1-t)*4)) for q in (2*pi*j/44 for j in range(44))])
    parts.append(K.loft('towel', rings, M('play_shape_towel', (.86, .82, .68), .95)))
    box = lambda n, c, size, yaw, m: K.move(K.box(n, (-size[0]/2, -size[1]/2, 0), (size[0]/2, size[1]/2, size[2]), m, .0015, 2), (*c, .0004), (0, 0, yaw))
    parts += [box('toothpaste', (.350, .505), (.235, .070, .060), 5, red),
              box('gloves', (.575, .425), (.120, .115, .130), 12, white),
              box('gloves_front', (.5155, .4122), (.0020, .100, .110), 12, teal),
              box('carton', (.470, .372), (.150, .036, .034), 12, white),
              box('carton_2', (.505, -.262), (.150, .040, .036), -78, white)]
    parts.append(K.move(K.revolve('jar', [(0, 0), (.018, 0), (.020, .002), (.020, .024), (0, .024)], white, 36), (.665, -.113, .0004)))
    parts.append(K.move(K.revolve('jar_lid', [(0, .0242), (.0215, .0242), (.0215, .043), (.019, .045), (0, .045)], purple, 36), (.665, -.113, .0004)))
    parts.append(K.move(K.revolve('brush_base', [(0, 0), (.028, 0), (.030, .003), (.028, .022), (.014, .030), (0, .030)], white, 36), (.716, -.218, .0004)))
    parts.append(K.move(K.revolve('brush', [(0, .0302), (.013, .0302), (.0155, .060), (.0135, .130), (.0075, .150),
            (.0040, .160), (.0036, .205), (.0060, .212), (.0060, .226), (0, .226)], grey, 32), (.716, -.218, .0004)))
    parts.append(K.move(K.revolve('blue_tube',
                                  [(0, 0), (.0135, 0), (.0135, .018), (.0170, .020), (.0165, .060), (.0120, .100), (.0050, .118), (0, .118)],
                                  blue, 32), (.796, -.005, .0004)))
    return parts


@K.model
def clear_oil_bottle(height=.2813, r=.0468, cap=.0208, drop=.0026):
    """Clear ribbed bottle of cooking oil, a quarter full: a label with a blue foot, a waist, a wide ribbed shoulder and a blue screw cap (2*cap wide, 20 mm high) by which the jaws hold it.
    The cap's side is a barrel, `drop` thinner at both ends: the recorded hand leans 20 degrees when it closes, and real rubber pads give, ours do not."""
    M = K.material
    clear, oil = M('oil_clear', (.62, .66, .66), .12), M('play_shape_oil', (.56, .50, .08), .1)
    label, blue = M('play_shape_oil_label', (.70, .66, .52), .5), M('play_shape_oil_blue', (.05, .22, .62), .45)
    z = height-.0200
    line = [(0, .0020), (.0360, .0020), (.0375, 0), (r-.0030, .0012), (r, .0050), (r, .0230), (r+.0006, .0250),
            (r+.0006, .0980), (r-.0010, .1010), (.0405, .1160), (.0375, .1270), (.0395, .1380), (.0440, .1480),
            (.0415, .1560), (.0450, .1640), (.0420, .1720), (.0445, .1800),
            (.0410, .1880), (.0425, .1960), (.0370, .2080), (.0290, .2230), (.0205, .2360), (.0165, .2420), (.0165, z-.0002), (0, z-.0002)]
    line = [(q, t*(height/.2690 if t < z-.001 else 1)) for q, t in line]
    ob = K.revolve('oil', line, clear, 56)
    K.paint(ob, oil, lambda c, n: c.z < .0240 or .0985 < c.z < .1150)
    K.paint(ob, label, lambda c, n: .0250 < c.z < .0980 and np.hypot(c.x, c.y) > r-.0005)
    band = K.revolve('oil_band', [(r+.0004, .0262), (r+.0010, .0266), (r+.0010, .0478), (r+.0004, .0482)], blue, 56)
    lid = K.revolve('oil_cap',
                    [(0, z)]+[(cap-drop*((q-.0100)/.0100)**2, z+q) for q in np.linspace(0, .0200, 11)]+[(0, z+.0200)],
                    M('oil_cap', (.03, .13, .50), .4), 40)
    return [K.join(K.join(ob, band), lid)]


@K.model
def play_juice_carton(size=(.040, .060, .115)):
    """Small pale green drink carton with two white straws on its side."""
    w, d, h = size
    green, white = K.material('play_shape_mint', (.30, .72, .48), .5), K.material('play_shape_straw', (.82, .84, .80), .4)
    ob = K.box('juice', (-w/2, -d/2, 0), (w/2, d/2, h), green, .0015, 2)
    for s in (0, 1):
        ob = K.join(ob, K.sweep(f'straw_{s}', [(-w/2-.0010, -.018+.011*s, .030), (-w/2-.0010, .004+.011*s, .108)], K.circle(.0020, 10), white, up=(1, 0, 0)))
    return [ob]


@K.model
def oil_kitchen(ground=-.838, h=1.55, long=.660):
    """round_stove as on 11 July 2023 at 22:09: the right counter is longer (its inner corner `long` from the stove), other things on it. Origin and heights as there. Nothing here moves."""
    from models.copper_pot_kitchen import _bottle, _lump, copper_stove
    from models.stove_and_spoon import round_stove
    gone = ('oil', 'july_bottle', 'july_plate', 'july_glass', 'july_soap', 'counter_right', 'base_right', 'base_side',
            'splash_side', 'front_1', 'front_0', 'front_2', 'front_3', 'pull_0', 'pull_1', 'upper_side', 'upper_back',
            'splash_back', 'cooker', 'rack', 'bowl', 'floor', 'ceiling', 'wall_back', 'wall_side', 'wall_far', 'wall_left')
    parts = [p for p in round_stove(ground, h) if not p.name.startswith(gone)]
    M, half, top = K.material, .3790, -.0170
    stone = next(m for p in parts if p.name == 'counter_left' for m in p.data.materials)
    wood, steel = M('cabinet_maple', (.72, .56, .38), .5), M('steel_brushed', (.62, .61, .58), .32, .85)
    wall, white = M('flat_wall_white', (.80, .80, .79), .8), M('kitchen_white', (.84, .85, .85), .4)
    dark = M('kitchen_black', (.022, .022, .025), .35)
    c = -half-.006-long                                       # the front of the counter that comes back to the arm
    e = c-.640                                                # the wall behind that one
    parts.append(K.box_uv(K.extrude('counter_right',
                                    [(.6602, -half-.006), (.008, -half-.006), (.008, c), (-.95, c), (-.95, e), (.6602, e)],
                                    top-.040, top, stone, .003, 2), .62))
    parts += [K.box_uv(K.box('splash_back', (.6604, e, top+.0002), (.680, 1.02, .50), stone), .62),
              K.box_uv(K.box('splash_side', (-.95, e-.020, top+.0002), (.6602, e-.0004, .50), stone), .62)]
    parts += [K.box('base_right', (.026, c-.016, ground+.10), (.655, -half-.008, top-.0404), wood),
              K.box('base_side', (-.945, e+.005, ground+.10), (.655, c-.0164, top-.0404), wood)]
    m = -half-.02
    for i, (lo, hi) in enumerate((((.010, c+.35, -.215), (.0258, m, -.068)), ((.010, c+.35, ground+.11), (.0258, m, -.222)),
                                  ((.010, c+.014, -.215), (.0258, c+.345, -.068)),
                                  ((.010, c+.014, ground+.11), (.0258, c+.345, -.222)),
                                  ((-.50, c-.0159, ground+.11), (-.02, c-.002, -.068)),
                                  ((-.94, c-.0159, ground+.11), (-.51, c-.002, -.068)))):
        parts.append(K.box(f'front_{i}', lo, hi, wood, .0015, 1))
        if i < 4:
            y = (lo[1]+hi[1])/2
            p = [(.0098, y-.055, -.140), (-.018, y-.055, -.140), (-.018, y+.055, -.140),
                 (.0098, y+.055, -.140)] if i % 2 == 0 else [(.0098, y-.10, -.27), (-.018, y-.10, -.27),
                 (-.018, y-.10, -.40), (.0098, y-.10, -.40)]
            parts.append(K.sweep(f'pull_{i}', K.smooth(p, 5), K.circle(.005, 10), steel, up=(0, 0, 1) if i % 2 == 0 else (0, 1, 0)))
    parts += [K.box('upper_back', (.350, e+.0004, .5004), (.6600, -half-.040, 1.30), wood, .002, 1),
              K.box('upper_side', (-.95, e+.0004, .5004), (.3496, e+.320, 1.30), wood, .002, 1)]
    for i in range(3):
        a = -half-.044-.31*i
        parts += [K.box(f'upper_door_{i}', (.334, a-.304, .503), (.3496, a, 1.298), wood, .0015,
                        1), K.sweep(f'upper_bar_{i}',
                        K.smooth([(.3338, a-.27, .53), (.306, a-.27, .53), (.306, a-.27, .72), (.3338, a-.27, .72)], 5),
                        K.circle(.005, 10), steel, up=(0, 1, 0))]
    parts.append(K.box('socket', (.6570, -.700, .090), (.6602, -.625, .215), white, .001, 1))
    # Room.
    x0, x1, y0, y1 = -2.4, .6804, e-.0204, 1.90
    floor = M('play_shape_floor', (.36, .20, .10), .45)
    parts += [K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor),
              K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), wall),
              K.box('wall_back', (x1, y0, ground), (x1+.1, y1, h), wall),
              K.box('wall_side', (x0, y0-.1, ground), (x1+.1, y0, h), wall),
              K.box('wall_far', (x0-.1, y0, ground), (x0, y1, h), wall), K.box('wall_left', (x0, y1, ground), (x1+.1, y1+.1, h), wall)]
    return parts


@K.model
def oil_things():
    """What stands on that counter, in the arm's frame, z = 0 the stone: a towel, two green and one black bottle, a spice jar, a glass jug, a coffee dripper, a tub; round the corner a steel cup, a blue bottle and a toaster oven with a white pot. Nothing here moves."""
    from models.copper_pot_kitchen import _bottle
    M = K.material
    white, stripe = M('play_shape_linen', (.80, .79, .74), .95), M('play_shape_stripe', (.10, .10, .11), .9)
    green, black = M('bottle_green', (.05, .07, .05), .1), M('kitchen_black', (.022, .022, .025), .35)
    gold = M('play_shape_gold', (.55, .40, .10), .3, .4)
    steel, glass = M('steel_brushed', (.62, .61, .58), .32, .85), M('play_shape_glass', (.50, .52, .44), .08)
    oil, blue = M('play_shape_oil', (.56, .50, .08), .1), M('play_shape_blue', (.03, .12, .48), .2)
    label = M('play_shape_label', (.66, .66, .56), .5)
    parts, rings = [], []
    for t, z in ((.02, 0), (.97, 0), (1., .0020), (.95, .014), (.82, .030), (.60, .045), (.33, .054), (.03, .057)):
        rings.append([(.548+.082*t*(1+.12*sin(3*q+.6)+.07*sin(5*q+2.))*cos(q),
                       .115+.084*t*(1+.12*sin(3*q+.6)+.07*sin(5*q+2.))*sin(q),
                       .0004+z*(1+.34*sin(6*q+1.)*t*(1-t)*4)) for q in (2*pi*j/60 for j in range(60))])
    heap = K.loft('towel', rings, white)
    K.paint(heap, stripe, lambda c, n: abs(c.x-.548+.6*(c.y-.115)-.052) < .0045 or abs(c.x-.548-.9*(c.y-.115)+.060) < .0045)
    parts.append(heap)
    parts += _bottle('green_a', (.925, .205, .0004), .033, .255, .013, green, black)+_bottle('green_b', (.885, .118, .0004),
                     .037, .245, .015, green, gold)+_bottle('green_c', (.905, .040, .0004), .030, .265, .012, green, black)
    parts += [K.move(K.box('black_bottle', (-.027, -.027, 0), (.027, .027, .190), black, .006, 3), (.955, -.035, .0004), (0, 0, 10)),
              K.move(K.revolve('black_neck', [(0, .1902), (.013, .1902), (.013, .270), (0, .270)], black, 24), (.955, -.035, .0004)),
              K.move(K.box('black_label', (-.0282, -.020, .055), (-.0272, .020, .160), label), (.955, -.035, .0004), (0, 0, 10))]
    jar = K.revolve('spice', [(0, 0), (.021, 0), (.0225, .002), (.0225, .072), (.0230, .074), (.0230, .092), (0, .093)], label, 36)
    K.paint(jar, M('play_shape_spice', (.36, .30, .24), .4), lambda c, n: .060 < c.z < .073 or c.z < .012)
    parts.append(K.move(jar, (.800, .232, .0004)))
    jug = K.revolve('jug', [(0, 0), (.054, 0), (.057, .003), (.057, .100), (.045, .130), (.044, .150), (.050, .165), (0, .165)], glass, 48)
    K.paint(jug, oil, lambda c, n: c.z < .055)
    parts += [K.move(jug, (.960, -.125, .0004)), K.move(K.sweep('jug_grip',
                           K.smooth([(0, -.0455, .148), (0, -.075, .150), (0, -.090, .110), (0, -.0575, .050)], 6),
                           K.circle(.006, 12), M('play_shape_straw', (.82, .84, .80), .4), up=(1, 0, 0)), (.960, -.125,
                           .0004), (0, 0, 20))]
    parts += [K.move(K.revolve('dripper',
                               [(0, 0), (.030, 0), (.034, .003), (.046, .034), (.052, .036), (.052, .042), (.043, .042), (.030, .010), (0, .008)],
                               black, 48), (.858, -.180, .0004)),
              K.move(K.revolve('steel_dish', [(0, 0), (.045, 0), (.049, .003), (.058, .036), (.0565, .036), (.046, .005), (0, .004)], steel, 56),
                     (.925, -.262, .0004))]
    tub = K.extrude('tub', K.rounded_rect((-.105, -.070), (.105, .070), .02, 5), 0, .045, M('play_shape_tub', (.66, .70, .72), .2), .004, 2)
    K.cut(tub, K.extrude('tub_in', K.rounded_rect((-.099, -.064), (.099, .064), .017, 5), .004, .1, tub.data.materials[0]))
    parts.append(K.move(tub, (.945, -.395, .0004), (0, 0, 80)))
    cup = K.revolve('steel_cup', [(0, 0), (.034, 0), (.036, .003), (.038, .095), (.0368, .095), (.0345, .005), (0, .004)], steel, 48)
    parts.append(K.move(cup, (.575, -.585, .0004)))
    parts += [K.move(K.revolve('blue_bottle',
                               [(0, 0), (.034, 0), (.037, .004), (.037, .170), (.030, .195), (.024, .205), (.028, .207), (.028, .240), (0, .242)],
                               blue, 40), (.735, -.600, .0004))]
    oven = K.box('oven', (-.20, -.14, .012), (.20, .14, .240), black, .010, 3)
    parts += [K.move(oven, (.420, -.800, .0004),
                     (0, 0, 6)), K.move(K.box('oven_glass', (-.180, .1402, .050), (.090, .1420, .205), M('play_shape_ovenglass', (.10, .09, .08), .08)),
                     (.420, -.800, .0004),
                     (0, 0, 6)), K.move(K.box('oven_side', (.110, .1402, .040), (.190, .1424, .225), steel),
                     (.420, -.800, .0004), (0, 0, 6)),
              *[K.move(K.box(f'oven_foot_{i}', (x-.012, y-.012, 0), (x+.012, y+.012, .0118), black), (.420, -.800, .0004),
                       (0, 0, 6)) for i, (x, y) in enumerate(((-.17, -.11), (.17, -.11), (-.17, .11), (.17, .11)))]]
    parts.append(K.move(K.revolve('white_pot',
                                  [(0, 0), (.085, 0), (.095, .006), (.115, .090), (.122, .092), (.122, .097), (.111, .097), (.090, .012), (0, .008)],
                                  M('kitchen_white', (.84, .85, .85), .4), 56), (.430, -.800, .2412)))
    return parts
