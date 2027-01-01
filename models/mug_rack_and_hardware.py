"""Things for manipulation scenes. Sizes: see the sims."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T


def _wire(name, path, r, mat, n=8, up=(0, 0, 1)):
    return K.sweep(name, path, [(r*cos(2*pi*k/n), r*sin(2*pi*k/n)) for k in range(n)], mat, up)


def _round(points, r=.007, n=4):
    """A line with its corners rounded."""
    P = [np.array(p, float) for p in points]
    out = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, v = (a-b)/np.linalg.norm(a-b), (c-b)/np.linalg.norm(c-b)
        d = min(r, .45*np.linalg.norm(a-b), .45*np.linalg.norm(c-b))
        out += [(1-t)**2*(b+u*d)+2*t*(1-t)*b+t*t*(b+v*d) for t in np.linspace(0, 1, n)]
    return [tuple(p) for p in out+[P[-1]]]


@K.model
def cup_rack(half=(.108, .0600), rod=.1750, tip=.1540, foot=.038, lean=.0430, wire=.0018):
    """White wire rack for drinking glasses: a flat frame, two flat posts with a wooden rod on top, on each side three upright loops of wire whose tops bend outward and wear a white plastic cap.
    x along the rod, y across, z = 0 the table."""
    white, cap, wood = K.material('audio_rack', (.80, .82, .84), .35), K.material('audio_cap', (.88, .89, .91),
                                  .45), K.material('audio_rod', (.76, .60, .40), .6)
    a, b, h, t = *half, .006, .0015
    frame = K.box('frame', (-a-t, -b-t, 0), (a+t, b+t, h), white)
    K.cut(frame, K.box('hole', (-a+t, -b+t, -.01), (a-t, b-t, .02), white))
    parts = [frame]
    for i, s in enumerate((-1, 1)):
        parts.append(K.box(f'post_{i}', (min(s*(a-t), s*(a-3*t)), -.0095, .0010), (max(s*(a-t), s*(a-3*t)), .0095, rod+.0085), white, .0005, 1))
    parts.append(K.move(K.revolve('rod', [(0, 0), (.0058, 0), (.0058, .058), (.0058, .116), (.0058, .174), (.0058, .230), (0, .230)], wood, 20),
                        (-.115, 0, rod), (0, 90, 0)))
    for i, s in enumerate((-1, 1)):
        line = [(-a, s*foot, .0042)]
        for x in (-.073, 0., .073):
            line += [(x-.014, s*foot, .0042), (x-.0072, s*lean, tip-.002), (x-.0072, s*(lean+.012), tip+.0005),
                     (x+.0072, s*(lean+.012), tip+.0005), (x+.0072, s*lean, tip-.002), (x+.014, s*foot, .0042)]
        line += [(a, s*foot, .0042)]
        parts.append(_wire(f'wire_{i}', _round(line, .005, 3), wire, white))
        for k, x in enumerate((-.073, 0., .073)):
            o = [(-.0085, -.001), (.0085, -.001), (.0085, .013), (.0060, .0185), (0, .0205), (-.0060, .0185), (-.0085, .013)]
            c = K.extrude(f'cap_{i}{k}', o, -.0024, .0032, cap, .0010, 1)
            parts.append(K.move(c, (x, s*(lean+.0005), tip), (0, 0, 0 if s > 0 else 180)))
    return parts


@K.model
def mug_glass(rim=.0425, foot=.0340, height=.120, wall=.0030, reach=.0720):
    """Clear glass mug standing on z = 0, a little wider at the rim, thick bottom, round handle towards +x."""
    glass = K.material('audio_glass', (.93, .96, .96), .04, clear=.985)
    out = [(foot-.0015, 0), (foot, .0015), (.0350, .010), (.0352, .020), (.0354, .030), (.0358, .045), (.0366, .060),
           (.0378, .075), (.0394, .092), (.0410, .107), (rim, height-.0012), (rim-.0010, height)]
    inn = [(r-wall, z) for r, z in out[4:-2][::-1]]
    body = K.revolve('mug', [(0, .0012), (foot-.010, .0012), (foot-.008, 0)]+out+[(rim-wall+.0008, height),
                             (rim-wall, height-.0012)]+inn+[(.0318, .012), (.0290, .0090), (0, .0085)], glass, 56)
    q, m = reach-.0052, []
    line = K.smooth([(.0345, 0, .0900), (.0480, 0, .0940), (.0620, 0, .0880), (q, 0, .0720), (q-.004, 0, .0540), (.0520, 0, .0410), (.0330, 0, .0350)], 5)
    handle = _wire('handle', [tuple(p) for p in line], .0052, glass, 12, (0, 1, 0))
    return [K.join(body, handle)]


@K.model
def dark_board(size=(.90, .60), thick=.012, height=.74):
    """A glossy dark board of wood on a workbench of aluminium rails. Origin in the middle of the board's top."""
    a, b = size[0]/2, size[1]/2
    wood = K.material('audio_wood', (.42, .17, .07), .12, image=_grain(K.TEX/'audio_grain.jpg'))
    alu, dark = K.material('audio_alu', (.70, .71, .73), .35, .7), K.material('audio_groove', (.12, .12, .13), .6)
    parts = K.cut_up([K.box_uv(K.box('board', (-a, -b, -thick), (a, b, 0), wood), .8)])
    parts.append(K.box('base', (-a-.25, -b-.25, -thick-.045), (a+.25, b+.25, -thick-.006), dark))
    n = 24
    for i in range(n):
        y = -b-.25+(2*b+.5)*i/n
        parts.append(K.box(f'rail_{i}', (-a-.25, y+.004, -thick-.0059), (a+.25, y+(2*b+.5)/n-.004, -thick-.0001), alu))
    parts += [K.box(f'leg_{i}', (x-.03, y-.03, -height), (x+.03, y+.03, -thick-.0451),
                    alu) for i, (x, y) in enumerate(((-a-.2, -b-.2), (a+.2, -b-.2), (-a-.2, b+.2), (a+.2, b+.2)))]
    return parts


def _grain(path):
    n = 1024
    a, b, c = T._noise(n, n, (90, 3), 5), T._noise(n, n, (220, 6), 6), T._noise(n, n, (14, 3), 7)
    g = np.clip(.5+1.3*(a-.5)+.6*(b-.5), 0, 1)
    rgb = T._mix([.17, .055, .025], [.58, .27, .11], g*(.55+.6*c))
    return T._save(path, rgb)


def _thread(path, turns=16):
    """Metal with fine rings, for a threaded shank: v along the section."""
    n = 512
    y = (np.arange(n)+.5)/n
    a = .5+.5*np.sin(2*pi*turns*y)
    return T._save(path, np.repeat((.34+.40*a)[:, None, None]*np.array([1., 1., 1.01]), 64, 1))


@K.model
def washer_bolt(d=.0158, long=.060, wide=.024, head=.010, cap=False, socket=0.):
    """Bolt standing on its head: shank of outer diameter d and length `long` above the head, chamfered tip. Hexagon head `wide` across the flats, or round (cap). Origin under the head."""
    steel, m = K.material('audio_steel', (.62, .63, .65), .32, .85), K.material('audio_thread', rough=.40, metal=.8,
                          image=_thread(K.TEX/'audio_thread.jpg', 26))
    r, c, z0, z1 = d/2, .09*d, head-.0002, head+long
    shank = K.revolve('shank', [(0, z0), (r, z0), (r, z1-c), (r-c, z1), (0, z1)], m, 24)
    if cap:
        h = K.revolve('head', [(0, 0), (wide/2-.0003, 0), (wide/2, .0003), (wide/2, head-.0006), (wide/2-.0006, head), (0, head)], steel, 48)
    else:
        R = wide/3**.5
        h = K.extrude('head', [(R*cos(pi/3*k), R*sin(pi/3*k)) for k in range(6)], 0, head, steel)
    return [h, shank]


@K.model
def flat_washer(hole=.017, wide=.030, t=.003, n=14):
    """Flat steel washer, lying; origin in the middle of its under side. The middles of the hole's short sides stand at its true radius, so that nothing is narrower than it is."""
    m, a, b = K.material('audio_zinc', (.60, .61, .64), .28, .85), hole/2/cos(pi/n), wide/2
    return [K.revolve('ring', [(a, 0), (b, 0), (b, t), (a, t)], m, n)]


@K.model
def washer_bench(size=(1.4, .8), height=.74):
    """White laminate table on grey legs. Origin in the middle of its top."""
    w, d = size[0]/2, size[1]/2
    white, leg = K.material('audio_white', (.86, .88, .885), .35), K.material('audio_leg', (.35, .36, .38), .5)
    top = K.cut_up([K.box('top', (-w, -d, -.025), (w, d, 0), white)])
    return [*top, *(K.box(f'leg_{i}', (x-.025, y-.025, -height), (x+.025, y+.025, -.0251),
                          leg) for i, (x, y) in enumerate(((-w+.05, -d+.05), (w-.05, -d+.05), (-w+.05, d-.05), (w-.05, d-.05))))]


@K.model
def bow_frame(size=.310, bar=.024, deep=.012, wall=1.6):
    """A frame of beech for practising bows, hung on a white wall by two white plastic hooks; two clear hooks with a wire below it. x right, y into the wall, the front of the cloth at y = 0, z = 0 the frame's middle."""
    beech, white, paint = K.material('audio_beech', (.72, .50, .28), .5), K.material('audio_hook', (.86, .87, .87), .3), K.material('audio_wall', (.80, .78, .76), .9)
    clear, steel = K.material('audio_clear', (.85, .87, .88), .15, clear=.7), K.material('audio_steel', (.75, .75, .77), .25, .9)
    a, y = size/2, .0012
    parts = [K.box('top', (-a, y, a-bar), (a, y+deep, a), beech, .001, 1), K.box('bottom', (-a, y, -a), (a, y+deep, -a+bar), beech, .001, 1)]
    parts += [K.box(f'side_{i}', (min(s*a, s*(a-bar)), y, -a+bar+.0001), (max(s*a, s*(a-bar)), y+deep, a-bar-.0001), beech, .001, 1) for i, s in enumerate((-1, 1))]
    back = y+deep+.006
    parts.append(K.box('wall', (-wall/2, back, -.55), (wall/2, back+.08, 1.1), paint))
    for i, s in enumerate((-1, 1)):
        x = s*.115
        parts.append(K.box(f'hook_{i}', (x-.010, back-.0055, a+.0003), (x+.010, back-.0001, a+.030), white, .001, 1))
        parts.append(K.box(f'lip_{i}', (x-.010, y+.001, a+.0003), (x+.010, back-.0056, a+.003), white, .0005, 1))
        parts.append(K.box(f'plate_{i}', (x-.011, back-.004, -a-.065), (x+.011, back-.0001, -a-.018), clear, .001, 1))
        parts.append(_wire(f'pin_{i}', _round([(x, back-.0065, -a-.030), (x, back-.0065, -a-.060), (x, back-.016, -a-.060), (x, back-.016, -a-.050)], .004, 4), .0012, steel, up=(1, 0, 0)))
    return parts


HEAD, NOZZLE = ((.0079, .0085, .0086), (0, 0, 0)), ((.0045, .0045, .0043), (-.0055, -.0020, .0010))
STEM = (.0025, .0045, .0031, -.0222)                     # x, y, radius, lower end; all from the middle of the head


def _egg(name, half, at, mat, grow=0., n=16, m=7):
    """An ellipsoid. Coarse: bud and hole have the same facets, so the play between them is right, and each facet is a contact (at most 176)."""
    a, b, c = (h+grow for h in half)
    ob = K.revolve(name, [(abs(sin(pi*k/m)), -cos(pi*k/m)) if 0 < k < m else (0, -1. if k == 0 else 1.) for k in range(m+1)], mat, n)
    u, w = cos(pi/n), sin(pi/n)                         # flats, not edges, towards the jaws and the table (n a multiple of 4)
    for v in ob.data.vertices:
        v.co = ((v.co[0]*u-v.co[1]*w)*a+at[0], (v.co[0]*w+v.co[1]*u)*b+at[1], v.co[2]*c+at[2])
    return ob


def _bud(name, side, mat, grow=0., deep=0.):
    """What one earbud fills, stem down; side 1: the right-hand hole. grow: that much bigger all round."""
    x, y, r, low = STEM
    s = K.move(K.revolve('stem', [(0, low-grow), (r-.0008, low-grow), (r+grow, low+.0008-grow), (r+grow, -.002), (0, -.002)], mat, 8), (x, y, 0))
    head = _egg(name, *HEAD, mat, grow)
    for v in head.data.vertices:                         # the bud stands on its stem's end, the floor of the bowl lies free of it: fewer contacts
        v.co[2] -= deep*max(0, -v.co[2]/HEAD[0][2]-.3)/.7
    ob = K.join(K.join(head, _egg('nozzle', *NOZZLE, mat, grow, 10, 5)), s)
    if side < 0:
        for v in ob.data.vertices:
            v.co[0] *= -1
        ob.data.flip_normals()
    return ob


@K.model
def earbud(side=1):
    """White earbud with a short stem (AirPods of the third kind): origin in the middle of the head, stem down."""
    white, dark = K.material('audio_bud', (.90, .90, .91), .12), K.material('audio_vent', (.03, .03, .035), .5)
    ob = _bud('bud', side, white)
    vent = K.move(K.extrude('vent', K.rounded_rect((-.0030, -.0013), (.0030, .0013), .0012, 4), -.0010, 0, dark), (0, -.0012, .00868))
    from models.earbuds import finish_bud
    finish_bud(ob, vent, side, (HEAD, NOZZLE), STEM)
    return [ob, vent]


@K.model
def bud_case(half=(.0272, .0107), low=.0294, high=.0170, apart=.0130, sunk=.0019, play=.00035, wall=.0017, limit=2.0, q0=2.0):
    """White charging case for two earbuds, open. Origin in the middle of the rim, x along it, the hinge at the back (+y). The middle of a head sits `sunk` above the rim, `apart` from the middle."""
    white, grey = K.material('audio_case', (.89, .89, .90), .15), K.material('audio_hinge', (.60, .61, .63), .3, .8)
    a, b = half

    def ring(d, z, n=12):                                # the outline, d further in
        return [(x, y, z) for x, y in K.rounded_rect((-a+d, -b+d), (a-d, b-d), b-d-.0002, n)]

    def round_off(h, r, d=0., k=6):                      # from the rim to the rounded end
        return [ring(d, 0.), *[ring(d+r*(1-cos(pi/2*i/k)), h-r+r*sin(pi/2*i/k)) for i in range(k+1)]]
    liner = K.material('audio_liner', (.905, .917, .95), .20)
    body = K.loft('body', [[(x, y, -z) for x, y, z in l] for l in round_off(low, .0080)], white)
    for s in (-1, 1):
        K.cut(body, K.move(_bud('hole', s, liner, play, .0012), (s*apart, 0, sunk)))
    lid = K.loft('lid', round_off(high, .0085), white)
    K.cut(lid, K.loft('room', [[(x, y, z-(.001 if i == 0 else 0)) for x, y, z in l] for i, l in enumerate(round_off(high-wall, .0070, wall))], liner))
    K.move(lid, (0, -b, .0001))
    lid.location = (0, b, 0)
    strip = K.box('strip', (-.0105, b-.0001, -.0028), (.0105, b+.0003, -.0004), grey)
    from models.earbuds import finish_case
    finish_case(body, lid, strip, half, low, high)
    return [body, lid, strip], dict(lid=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., limit], q0=q0))


@K.model
def case_clamp(gap=.0107, low=.0294, top=.0150, thick=.009, wide=.016):
    """A small bench clamp of black plastic that holds the case at its front and back, as the second gripper does in the film. Origin like the case's; it stands .0374 lower."""
    black, foot = K.material('audio_clamp', (.05, .055, .06), .6), .0080
    from models.earbuds import finish_clamp
    parts = [K.box('foot', (-.032, -.026, -low-foot), (.032, .026, -low), black, .001, 2), *[K.box(f'jaw_{i}',
                            (-wide, min(s*gap, s*(gap+thick)), -low+.0001), (wide, max(s*gap, s*(gap+thick)), -top), black,
                            .001, 2) for i, s in enumerate((-1, 1))]]
    return finish_clamp(parts)


def _hex(name, flats, levels, mat):
    """A hexagonal bar through (height, share of the full width) levels."""
    return K.loft(name, [[(x*k, y*k, z) for x, y in K.circle(flats/3**.5, 6)] for z, k in levels], mat)


@K.model
def blue_driver():
    """Blue electric screwdriver with a 4 mm hexagon bit that turns by itself when it is pressed on (joint `bit`). z from the bit's tip to the handle, 176 mm."""
    blue, steel, black = K.material('audio_blue', (.02, .07, .60), .4), K.material('audio_bit', (.40, .42, .45), .3,
                                    .8), K.material('audio_boot', (.03, .03, .036), .6)
    shell = K.revolve('handle',
                      [(0, .033), (.010, .033), (.015, .041), (.017, .055), (.018, .060), (.018, .165), (.017, .170), (.013, .173), (0, .173)],
                      blue, 40)
    bit = K.group('bit', [_hex('tip', .0040, ((0, .80), (.0004, 1.), (.0120, 1.)), steel),
                          K.revolve('shank', [(0, .011), (.0025, .011), (.0025, .026), (.006, .026), (.007, .028), (.007, .033), (0, .033)], steel, 24)])
    return [shell, K.revolve('cap', [(0, .173), (.013, .173), (.012, .176), (0, .176)], black, 32),
            bit], dict(bit=dict(joint='hinge', axis=[0., 0., 1.], limits=[-100., 100.], q0=0.))


@K.model
def m5_screw():
    """Black socket screw M5 x 20, head towards -z, its 4 mm recess 3 mm deep with the usual countersunk mouth. Origin under the head."""
    from models.metric_thread import metric_stud
    black = K.material('audio_black_steel', (.045, .048, .055), .35, .6)
    head = K.revolve('head', [(0, -.005), (.004, -.005), (.00425, -.0047), (.00425, 0), (0, 0)], black, 16)
    K.cut(head, _hex('recess', .00414, ((-.006, 1.), (-.002, 1.)), black))
    K.cut(head, K.revolve('mouth', [(0, -.0060), (.0034, -.0060), (.0019, -.0045), (0, -.0045)], black, 12))
    return [*metric_stud(d=.005, pitch=.0008, length=.020, sectors=36), head]


@K.model
def gripper_finger():
    """The robot hand of `robot_hand` with its real counterbore seat at z = -5 mm and a pressed-in M5 threaded insert below it (z = -20 to -29 mm)."""
    from math import sqrt
    from models.metric_thread import metric_nut, tooth
    from models.gripper_screw_and_meter import robot_hand
    parts = robot_hand()
    ins_mat = K.material('audio_insert', (.13, .13, .13))
    K.cut(parts[0], K.revolve('insert', [(0, -.030), (.00455, -.030), (.00455, -.019), (0, -.019)], ins_mat, 48))
    nut_body, _ = metric_nut(d=.005, pitch=.0008, height=.009, flats=.0078, play=.00012, sectors=36)
    r = .005 / 2. - 3. * sqrt(3.) * .0008 / 16. + .00012
    th = tooth(r, .0008, .009, True, nut_body.data.materials[0], 36, d=.005, play=.00012, face=-.015)
    parts.append(K.move(nut_body, (0, 0, -.020), (180, 0, 0)))
    parts.append(K.move(th, (0, 0, -.020), (180, 0, 0)))
    return parts


def _rust(path, a, b, seed=0):
    """Cast iron that has rusted: two browns in patches with fine grain."""
    n = T._noise(256, 256, (6, 6))
    f = T._noise(256, 256, (40, 40))
    t = np.clip(.65*n+.35*f, 0, 1)[..., None]
    return T._save(path, np.array(a)*(1-t)+np.array(b)*t)


def _iron(kind):
    a, b = dict(caliper=((.50, .43, .39), (.68, .60, .54)), carrier=((.42, .33, .28), (.60, .47, .39)), disc=((.52, .36, .31), (.68, .51, .45)))[kind]
    return K.material(f'audio_iron_{kind}', rough=.78, metal=.15, image=_rust(K.TEX/f'audio_iron_{kind}.jpg', a, b))


def _along(ob, x=0., y=0., z=0.):
    """What was made along z, laid along +x."""
    return K.move(ob, (x, y, z), (0, 90, 0))


BRAKE = dict(up=.100, disc=(.148, .140, .012), pad=.0290, play=.0007, ear=(.0475, .0375), pin=.0365)        # pins' height, disc: middle, radius, half its thickness; back of the pads; the ear from .. to; the pin's face


@K.model
def brake_disc():
    """Brake disc on a stand with the carrier and both pads. x along the axle, the caliper comes from -y. Origin midway between the two guide pins; their bores are for inserts (metric_nut)."""
    up, (dy, dr, dt), pad = BRAKE['up'], BRAKE['disc'], BRAKE['pad']
    iron, disc = _iron('carrier'), _iron('disc')
    steel, dark, black = K.material('audio_ground', (.52, .51, .50), .35, .7), K.material('audio_lining', (.17, .16, .155),
                                    .85), K.material('audio_boot', (.03, .03, .03), .7)
    blue = K.material('audio_stand', (.07, .27, .50), .45)
    parts = [_along(K.revolve('disc',
                              [(.030, -dt), (dr, -dt), (dr, -.004), (dr-.012, -.004), (dr-.012, .004), (dr, .004), (dr, dt), (.030, dt)],
                              disc, 96), 0, dy),
             _along(K.revolve('hat', [(0, .0), (.070, .0), (.070, .045), (.066, .049), (.033, .049), (.033, .062), (0, .062)], disc, 64), 0, dy),
             _along(K.revolve('axle', [(0, -.062), (.026, -.062), (.026, -.013), (0, -.013)], iron, 32), 0, dy)]
    for k in range(5):
        a = 2*pi*(k+.25)/5
        parts.append(_along(K.revolve(f'stud_{k}', [(0, .0485), (.007, .0485), (.007, .056), (.005, .058), (0, .058)], iron, 12),
                            0, dy+.050*cos(a), .050*sin(a)))
    # Pads: arcs round the axle, lining and steel back
    def arc(r0, r1, half, n=14):
        A = [half*(2*k/n-1) for k in range(n+1)]
        return [(dy-r1*cos(a), r1*sin(a)) for a in A][::-1]+[(dy-r0*cos(a), r0*sin(a)) for a in A]
    for s, side in ((-1, 'inner'), (1, 'outer')):
        x = sorted((s*(dt+.0004), s*(pad-.0055)))
        parts.append(K.extrude('lining_'+side, arc(.088, .134, .50), *x, dark, axes='yzx'))
        x = sorted((s*(pad-.0053), s*pad))
        parts.append(K.extrude('back_'+side, arc(.086, .137, .53), *x, steel, axes='yzx'))
    # Carrier: two tubes over the disc's edge, joined on the axle's side behind the pads
    for s, side in ((1, 'upper'), (-1, 'lower')):
        parts += [_along(K.revolve('tube_'+side, [(.0088, -.026), (.012, -.026), (.013, -.025), (.013, .058), (.011, .060),
                (0, .060), (0, .002), (.0055, .002), (.0055, -.0245), (.0088, -.0245)], iron, 32), 0, 0, s*up),
                  _along(K.revolve('boot_'+side,
                                   [(.0092, -.0338), (.0112, -.0338), (.0122, -.032), (.0106, -.030), (.0122, -.028), (.0112, -.0262), (.0092, -.0262)],
                                   black, 24), 0, 0, s*up),
                  K.box('arm_'+side, (-.0245, .010, s*up-.011), (.052, .040, s*up+.011), iron, .002, 1)]
        K.cut(parts[-1], K.box('gap', (-dt-.004, .024, s*up-.02), (dt+.004, .05, s*up+.02), iron))
        for q, x in (('a', (-.0245, -.0165)), ('b', (.040, .052))):
            parts.append(K.box(f'leg_{side}_{q}', (x[0], .036, s*up-.011), (x[1], .090, s*up+.011), iron, .0015, 1))
    parts.append(K.box('plate', (-.0245, .074, -up-.0110), (-.0165, .094, up+.0110), iron, .0015, 1))
    # The stand on the bench
    parts += [K.box('knuckle', (-.062, dy-.034, -.034), (-.0246, dy+.040, .034), iron, .004, 2),
              K.box('bridge', (-.0245, .092, -.020), (-.0165, dy, .020), iron),
              K.box('post', (-.066, dy+.002, -.260+.012), (-.026, dy+.042, -.0338), blue, .002, 1),
              K.box('foot', (-.150, dy-.050, -.260), (.090, dy+.110, -.260+.012), blue, .002, 1)]
    return parts


@K.model
def brake_caliper():
    """Floating caliper: wall over the disc's edge with its slot, two claws outside, cylinder and two ears with holes inside. Frame of `brake_disc` when it sits."""
    up, (dy, dr, dt), pad, play, (e0, e1) = BRAKE['up'], BRAKE['disc'], BRAKE['pad'], BRAKE['play'], BRAKE['ear']
    iron = _iron('caliper')
    x0, cy = pad+play, dy-.110
    wall = K.extrude('body',
                     [(-.060, -.040), (-.036, -.0855), (.043, -.0855), (.048, -.080), (.048, .080), (.043, .0855), (-.036, .0855), (-.060, .040)][::-1],
                     -.012, .002, iron, axes='xzy')
    K.cut(wall, K.extrude('slot', [(p[0], p[1]) for p in K.rounded_rect((-.012, -.014), (.027, .014), .0135, 5)][::-1], -.03, .02, iron, axes='xzy'))
    claw = K.box('claw', (x0, -.012, -.056), (.0479, dy-.092, .056), iron, .003, 2)
    K.cut(claw, K.box('fork', (.02, .012, -.022), (.06, .09, .022), iron, .006, 3))
    K.join(wall, claw)
    cyl = _along(K.revolve('cyl', [(0, -.078), (.026, -.078), (.030, -.074), (.030, -.052), (.0315, -.050), (.0315, -x0), (0, -x0)], iron, 40), 0, cy)
    K.join(wall, cyl)
    K.join(wall, K.box('web', (-.0585, -.0120, -.026), (-x0-.0001, cy, .026), iron, .002, 1))
    K.join(wall, K.box('grip', (-.056, -.031, -.031), (-.010, -.0100, .031), iron, .002, 2))
    for s in (1, -1):                                    # an ear: a plate from the cylinder out to the pin
        a = [pi*k/10 for k in range(11)]
        p = [(.0125*cos(t), up+.0125*sin(t)) for t in a]+[(-.0125, .030), (.052, .018), (.040, .052)]
        ear = K.extrude('ear', [(y, s*z) for y, z in p][::s], -e0, -e1, iron, axes='yzx')
        K.join(wall, ear)
        K.cut(wall, _along(K.revolve('hole', [(0, -.06), (.0052, -.06), (.0042, -e0+.0008), (.0042, -e1-.0008), (.0052, -.03), (0, -.03)], iron, 24),
                           0, 0, s*up))
    return [wall]


@K.model
def m8_bolt():
    """Hexagon bolt M8 x 22 with a flange, the last 12 mm threaded, towards +z. Origin under the head."""
    from models.metric_thread import metric_stud
    zinc = K.material('audio_zinc', (.60, .58, .50), .35, .75)
    R = .013/3**.5
    head = K.extrude('head', [(R*cos(pi/3*k), R*sin(pi/3*k)) for k in range(6)], -.0085, -.0013, zinc, .0004, 1)
    flange = K.revolve('flange', [(0, -.0016), (.0083, -.0016), (.0087, -.0011), (.0087, 0), (0, 0)], zinc, 32)
    shank = K.revolve('plain', [(0, .0001), (.00398, .0001), (.00398, .0100), (.0036, .0104), (0, .0104)], zinc, 24)
    return [*(K.move(o, (0, 0, .010)) for o in metric_stud(d=.008, pitch=.00125, length=.012, sectors=24)), shank, K.join(head, flange)]


@K.model
def bolt_stand():
    """Block with two tubes in which the bolts stand. Origin between them on the bench."""
    grey = K.material('audio_block', (.33, .34, .36), .5)
    out = [K.box('block', (-.022, -.050, 0), (.022, .050, .010), grey, .002, 2)]
    for s, n in ((-1, 'a'), (1, 'b')):
        out.append(K.move(K.revolve('tube_'+n, [(.0046, .0095), (.0078, .0095), (.0078, .0355), (.0074, .036), (.0052, .036), (.0046, .0352)], grey, 24),
                          (0, s*.030, 0)))
    return out



CHIP = (.0390, .0033)                                    # diameter, thickness


@K.model
def flat_chip(body=(.72, .10, .10), spot=(.90, .89, .86), n=20):
    """Clay poker chip lying flat, origin in its middle: coloured edge with six light spots, a printed middle."""
    r, t = CHIP[0]/2, CHIP[1]/2
    main, light = K.material('audio_chip_%02x%02x%02x' % tuple(int(255*c) for c in body), body, .5), K.material('audio_chip_spot', spot, .5)
    ob = K.revolve('chip', [(0, -t), (.62*r, -t), (r, -t), (r, t), (.62*r, t), (0, t)], main, n)
    K.paint(ob, light, lambda c, m: np.hypot(c[0], c[1]) < .5*r or (np.hypot(c[0], c[1]) > .62*r and (np.degrees(np.arctan2(c[1], c[0])) % 90) < 360/n*.9))
    return [ob]


CHIP_COLOURS = dict(orange=((.055, .050, .055), (.80, .30, .09)), blue=((.05, .20, .46), (.82, .50, .30)),
                    purple=((.45, .20, .50), (.85, .82, .85)), red=((.62, .05, .06), (.88, .85, .84)),
                    green=((.10, .30, .16), (.12, .20, .50)))


def _roll_image(path, chips, a, b):
    """Side of a roll of chips: u round, v along the roll. Six light spots a chip, other for every chip, dark lines between them."""
    h, w = 24*chips, 240
    img = np.empty((h, w, 3))
    r = np.random.default_rng(chips)
    for k in range(chips):
        on = ((np.arange(w)+r.integers(0, 40)) % 40) < 15
        img[24*k:24*(k+1)] = np.where(on[:, None], b, a)
        img[24*k:24*k+2] *= .35
        img[24*k+22:24*k+24] *= .5
    return T._save(path, img)


def _roll(name, chips, colour, length=None, d=.0390, n=20):
    """A roll of chips along +y from 0."""
    a, b = CHIP_COLOURS[colour]
    L = length or chips*CHIP[1]
    m = K.material(f'audio_roll_{colour}_{chips}', rough=.35, image=_roll_image(K.TEX/f'audio_roll_{colour}_{chips}.jpg', chips, a, b))
    ob = K.revolve(name, [(0, 0), (d/2, 0), (d/2, L), (0, L)], m, n)
    uv = ob.data.uv_layers['UVMap'].data                 # the ends take the colour of their chip, the side the whole picture
    for f in ob.data.polygons:
        for li in f.loop_indices:
            co = ob.data.vertices[ob.data.loops[li].vertex_index].co
            uv[li].uv = (uv[li].uv[0], min(max(co[2]/L, .3/chips), 1-.3/chips))
    return K.move(ob, rot=(-90, 0, 0))


@K.model
def poker_chip(colour='orange', n=20):
    """Clay chip, flat, origin in its middle: coloured with six spots on the edge, a white printed middle."""
    r, t = CHIP[0]/2, CHIP[1]/2
    a, b = CHIP_COLOURS[colour]
    main, spot, white = K.material('audio_chip_'+colour, a, .5), K.material('audio_spot_'+colour, b, .5), K.material('audio_chip_white', (.86, .86, .84), .5)
    ob = K.revolve('chip', [(0, -t), (.60*r, -t), (r-.0004, -t), (r, -t+.0005), (r, t-.0005), (r-.0004, t), (.60*r, t), (0, t)], main, n)
    K.paint(ob, white, lambda c, m: np.hypot(c[0], c[1]) < .5*r)
    K.paint(ob, spot, lambda c, m: np.hypot(c[0], c[1]) > .62*r and int(np.degrees(np.arctan2(c[1], c[0])) % 360/(360/n)) % 4 == 0)
    return [ob]


@K.model
def chip_roll(chips=25, colour='orange'):
    """Chips in their wrapping, one piece, along +y from the origin on their axis."""
    return [_roll('roll', chips, colour)]


CASE = dict(rows=(-.106, -.0635, .0635, .106), y0=.012, long=.1647, z=.0315, rim=.048, r=.0200)       # rows' middles, where they begin, their length, height of the chips' axis, of the frame; the half-round's radius


@K.model
def poker_case():
    """Open aluminium-framed case for 200 chips: four half-round rows in black foam (the left one full), cards and dice between them, the lid up behind. Front at y = 0, bottom at z = 0."""
    foam, black, frame, steel = K.material('audio_foam', (.045, .045, .05), .9), K.material('audio_case_black',
            (.03, .03, .035), .6), K.material('audio_case_frame', (.05, .05, .055), .35, .3), K.material('audio_case_steel',
            (.78, .78, .80), .22, .9)
    y0, L, z, rim, r = CASE['y0'], CASE['long'], CASE['z'], CASE['rim'], CASE['r']
    W, Y = .148, y0+L+.012
    parts = [K.box('floor', (-W, 0, 0), (W, Y, .006), black)]
    for i, x in enumerate(CASE['rows']):                 # each row is a block of its own, so that nothing thin is cut
        lo, hi = x-.02125, x+.02125
        b = K.box(f'row_{i}', (lo, y0-.0001, .0061), (hi, y0+L+.0001, z-.003), foam)
        K.cut(b, K.extrude('cut', [(x+r*cos(2*pi*k/40), z+r*sin(2*pi*k/40)) for k in range(40)][::-1], y0-.01, y0+L+.01, foam, axes='xzy'))
        parts.append(b)
    for n, x, seq in (('l', CASE['rows'][0], (('red', 20), ('green', 29))),):
        y = y0+L-.0006
        for c, k in seq:
            y -= k*CHIP[1]
            parts.append(K.move(_roll(f'full_{n}_{c}', k, c, k*CHIP[1]-.0002), (x, y, z-.0008)))
    a = CASE['rows'][1]+.02125
    parts += [K.box('middle', (a+.0002, y0-.0001, .0061), (-a-.0002, y0+L+.0001, .022), foam)]
    card, ink, yellow, white, die = K.material('audio_card', (.80, .74, .74), .4), K.material('audio_ink', (.08, .10, .38),
            .4), K.material('audio_blind', (.85, .55, .05), .4), K.material('audio_deck', (.75, .78, .72),
            .4), K.material('audio_die', (.62, .02, .03), .15, clear=.3)
    parts += [K.box('cards', (-.031, .020, .0222), (.031, .082, .040), card, .002, 1),
              K.move(K.revolve('small_blind', [(0, .0402), (.024, .0402), (.024, .0435), (0, .0435)], ink, 32), (0, .051, 0)),
              K.box('deck', (-.031, .104, .0222), (.031, .168, .038), white, .002, 1),
              K.move(K.revolve('big_blind', [(0, .0382), (.024, .0382), (.024, .0415), (0, .0415)], yellow, 32), (0, .136, 0))]
    parts += [K.box(f'die_{i}', (-.034+.0145*i, .0855, .0222), (-.021+.0145*i, .0985, .0352), die, .0015, 2) for i in range(5)]
    for n, lo, hi in (('front', (-W, 0, .0061), (W, y0-.0003, rim)), ('back', (-W, y0+L+.0003, .0061), (W, Y, rim)),
                      ('left', (-W, y0-.0002, .0061), (-.1275, y0+L+.0002, rim)),
                      ('right', (.1275, y0-.0002, .0061), (W, y0+L+.0002, rim))):
        parts.append(K.box('frame_'+n, lo, hi, frame))
    for i, (x, y) in enumerate(((-W, 0), (W, 0), (-W, Y), (W, Y))): parts.append(K.box(f'corner_{i}',
                                (x-.004, y-.004, .001), (x+.004, y+.004, rim+.001), steel, .002, 2))
    parts += [K.box('latch_a', (-.085, -.0045, .020), (-.060, -.0003, .046), steel, .001, 1),
              K.box('latch_b', (.060, -.0045, .020), (.085, -.0003, .046), steel, .001, 1)]
    lid = [K.box('lid', (-W, 0, 0), (W, .012, Y), black, .002, 1), K.box('lid_foam', (-W+.012, -.022, .012), (W-.012, -.0002, Y-.012), foam), *(K.box(f'lid_edge_{i}', lo, hi, frame) for i, (lo, hi) in enumerate((((-W,
            -.022, 0), (-W+.0118, -.0002, Y)), ((W-.0118, -.022, 0), (W, -.0002, Y)), ((-W+.012, -.022, Y-.0118), (W-.012,
            -.0002, Y)))))]
    parts += [K.move(o, (0, Y+.0245, rim+.004), (-12, 0, 0)) for o in lid]
    return parts


# A small computer in its case (audio_lime_*). One frame for all: that of the closed case, x to the yellow plate, z up, origin in the middle of its underside.
LIME = dict(half=(.0420, .0300), pcb=(.0055, .0071), plate=(.0020, .0305, .0018, .0243), gap=.00035, out=(.0465, .0325),
            inn=.0307, seam=.0105, top=.0260, wall=.0018, over=.0023, play=.00045)
SOCKETS = dict(front=((-.0205, .0160, 0., .0133), (-.0055, .0068, 0., .0131), (.0045, .0068, 0., .0131), (.0190, .0090, 0., .0110)),      # y, width, from and to above the board: network, USB, USB, power
               rear=((-.0215, .0080, 0., .0040), (-.0060, .0150, 0., .0060), (.0135, .0165, 0., .0088)))                                     # mini USB, HDMI, SATA


def _lime_plastic(): return K.material('audio_lime_case', (.028, .028, .030), .45)


@K.model
def lime_board():
    """Single-board computer 84 x 60 with its sockets over both short edges. In the frame of the closed case."""
    L = LIME
    (hx, hy), (z0, z1), o = L['half'], L['pcb'], L['over']
    red, chip, tin, dark = K.material('audio_pcb_red', (.55, .035, .045), .35), K.material('audio_chip_black',
            (.035, .035, .04), .4), K.material('audio_tin', (.66, .66, .64), .3, .8), K.material('audio_socket',
            (.02, .02, .022), .5)
    gold, white = K.material('audio_gold', (.80, .60, .20), .35, .7), K.material('audio_nylon', (.85, .84, .80), .5)
    parts = [K.extrude('pcb', K.rounded_rect((-hx, -hy), (hx, hy), .002, 2), z0, z1, red)]
    deep = dict(front=((.0210, tin), (.0190, tin), (.0190, tin), (.0140, dark)), rear=((.0090, gold), (.0110, tin), (.0130, dark)))
    for side, s in (('front', 1), ('rear', -1)):
        for k, ((y, w, a, b), (d, m)) in enumerate(zip(SOCKETS[side], deep[side])):
            x = sorted((s*(hx+o), s*(hx+o-d)))
            ob = K.box(f'{side}_{k}', (x[0], y-w/2, z1+a), (x[1], y+w/2, z1+b), m, .0004, 1)
            m2 = .0016 if b > .005 else .0010
            face = sorted((s*(hx+o-.0050), s*(hx+o+.001)))       # the opening of the socket
            hole = K.box('hole', (face[0], y-w/2+m2, z1+a+m2), (face[1], y+w/2-m2, z1+b-m2), dark) if (side, k) != ('front',
                         3) else K.move(K.revolve('hole', [(0, -.003), (.0031, -.003), (.0031, .003), (0, .003)], dark, 12),
                         (s*(hx+o-.002), y, z1+.0060), (0, 90, 0))
            K.cut(ob, hole)
            parts.append(ob)
    for s in (1, -1):
        parts.append(K.box(f'header_{s}', (-.0200, s*.0258-.0025, z1), (.0180, s*.0258+.0025, z1+.0045), dark, .0003, 1))
        for r in (-1, 1): parts.append(K.box(f'pins_{s}_{r}', (-.0190, s*.0258+r*.0011-.0003, z1+.0044), (.0170, s*.0258+r*.0011+.0003, z1+.0062), gold))
    parts += [K.box('cpu', (-.0130, -.0080, z1), (.0030, .0080, z1+.0012), chip),
              K.box('memory_a', (.0075, -.0125, z1), (.0165, -.0015, z1+.0011), chip),
              K.box('memory_b', (.0075, .0015, z1), (.0165, .0125, z1+.0011), chip),
              K.box('pmu', (-.0245, -.0040, z1), (-.0175, .0040, z1+.0010), chip),
              K.box('battery', (-.0390, .0238, z1), (-.0330, .0288, z1+.0060), white, .0004, 1),
              K.move(K.revolve('cap', [(0, 0), (.0032, 0), (.0032, .0088), (0, .0088)], dark, 12), (-.0255, .0150, z1))]
    return parts


@K.model
def lime_plate(side='front'):
    """End plate of the case with its openings over the sockets; upright, in the frame of the closed case (pushed against the board)."""
    L = LIME
    s = 1 if side == 'front' else -1
    t, w, z0, z1 = L['plate']
    hx = L['half'][0]
    p = L['play']
    m = K.material('audio_plate_yellow', (.86, .74, .02), .35) if side == 'front' else K.material('audio_plate_black', (.035, .035, .04), .25)
    x = sorted((s*(hx+.0001), s*(hx+.0001+t)))
    ob = K.box('plate', (x[0], -w, z0), (x[1], w, z1), m, .0003, 1)
    S = SOCKETS[side]
    for y, wd, a, b in S: K.cut(ob, K.box('hole', (x[0]-.002, y-wd/2-p, L['pcb'][1]+a-p-(.0004 if a == 0 else 0)), (x[1]+.002, y+wd/2+p, L['pcb'][1]+b+p), m))
    return [ob]


def _lime_half(lid):
    """One shell: floor, long walls, and at both ends a groove between a rib inside and a lip with two corner pillars outside."""
    L = LIME
    m = _lime_plastic()
    (ox, oy), iy, w = L['out'], L['inn'], L['wall']
    t, pw, z0, z1 = L['plate']
    g0, g1 = L['half'][0]+.0001-L['gap'], L['half'][0]+.0001+t+L['gap']
    a, b = (0., L['seam']) if not lid else (L['seam'], L['top'])
    floor = (0., .0015) if not lid else (z1+.0004, L['top'])
    deep = (0., .0042) if not lid else (z1-.0028, L['top'])
    parts = [K.box('floor', (-ox, -oy, floor[0]), (ox, oy, floor[1]), m, .0006, 1)]
    for s in (1, -1):
        y = sorted((s*iy, s*oy))
        parts.append(K.box(f'wall_{s}', (-ox, y[0], a+.0002*(not lid)), (ox, y[1], b-.0002*lid), m, .0004, 1))
        for k, (u, v) in dict(rib=(g0-.0018, g0), lip=(g1, ox)).items():
            x = sorted((s*u, s*v))
            c = .0007                  # the groove opens towards the plate
            zs = [deep[0]+.0002, deep[1]-c, deep[1]] if not lid else [deep[1]-.0002, deep[0]+c, deep[0]]
            i = (v, v-c) if k == 'rib' else (u, u+c)
            o = u if k == 'rib' else v
            poly = [(s*o, zs[0]), (s*i[0], zs[0]), (s*i[0], zs[1]), (s*i[1], zs[2]), (s*o, zs[2])]
            if sum(p[0]*q[1]-q[0]*p[1] for p, q in zip(poly, poly[1:]+poly[:1])) < 0: poly = poly[::-1]
            parts.append(K.extrude(f'{k}_{s}', poly, -iy-.0004, iy+.0004, m, axes='xzy'))
        for q in (1, -1):                                    # pillars in the corners, outside the plate
            x, y = sorted((s*g1, s*ox)), sorted((q*(iy-.0030), q*(iy+.0004)))
            parts.append(K.box(f'pillar_{s}_{q}',
                           (x[0], y[0], a+.0002), (x[1], y[1], b-.0002), m))
        if not lid:
            for q in (1, -1): parts.append(K.box(f'post_{s}_{q}', (s*.0350-.003, q*.0245-.003, .0013), (s*.0350+.003, q*.0245+.003, L['pcb'][0]), m))
        else:                                                # a lip that goes into the lower half
            y = sorted((s*(iy-.0002), s*(iy-.0010)))
            parts.append(K.box(f'tongue_{s}', (-.0390, y[0], L['seam']-.0018),
                        (.0390, y[1], L['seam']+.004), m, .0003, 1))
            y = sorted((s*(iy-.0010), s*(iy+.0004)))
            parts.append(K.box(f'root_{s}', (-.0390, y[0], L['seam']+.0012), (.0390, y[1], L['seam']+.004), m))
    body = parts[0]
    for q in parts[1:]: K.join(body, q)
    return [body]


@K.model
def lime_base():
    """Lower half of the case."""
    return _lime_half(False)


@K.model
def lime_lid():
    """Upper half of the case, in the frame of the closed case."""
    return _lime_half(True)


@K.model
def lime_block():
    """Foam block on which the bare board lies while its plates are put on. Origin in the middle on the table."""
    return [K.box('foam', (-.034, -.026, 0), (.034, .026, .022), K.material('audio_foam', (.70, .72, .74), .95), .001, 1)]


@K.model
def lime_rack(apart=.060):
    """Two slots in which the end plates stand, `apart` from each other along x. Origin in the middle on the table."""
    m = K.material('audio_foam', (.70, .72, .74), .95)
    out = [K.box('foot', (-apart/2-.009, -.034, 0), (apart/2+.009, .034, .003), m, .0006, 1)]
    for k, x in enumerate((-apart/2, apart/2)):
        for s in (1, -1):
            u = sorted((x+s*.0013, x+s*.0060))
            out.append(K.box(f'jaw_{k}_{s}', (u[0], -.034, .0028), (u[1], .034, .0100), m, .0005, 1))
    return out
