"""The mini kitchen of the DROID recordings GuptaLab+553d1bd5+2023-04-30: a steel sink unit on a white tube frame, its tap, a wooden counter, the room."""
from math import atan2, cos, pi, radians, sin

from models import kit as K
from models.kitchen_robot_stand import _strips
from models.room import ceiling, lamps

FLOOR = -.92


def _tube(name, path, mat, w=.026, d=.026, r=.007, up=(1, 0, 0)):
    return K.sweep(name, path, K.rounded_rect((-w/2, -d/2), (w/2, d/2), r, 4), mat, up)


def _bend(points, r=.05, n=8):
    """A polyline with its inner corners rounded."""
    V, out = [K.Vector(p) for p in points], [points[0]]
    for a, b, c in zip(V, V[1:], V[2:]):
        p, q = b+(a-b).normalized()*r, b+(c-b).normalized()*r
        out += [tuple((1-t)**2*p+2*t*(1-t)*b+t*t*q) for t in (k/n for k in range(n+1))]
    return out+[points[-1]]


def tap(chrome):
    """One piece: body, lever and spout, drawn with the spout towards +y, turning about z. Sizes from both room cameras and the wrist camera."""
    body = K.revolve('tap', [(0, .0055), (.0205, .0055), (.0212, .0065), (.0212, .0100), (.0195, .0125), (.0195, .0280),
                             (.0204, .0290), (.0204, .0400), (.0195, .0410), (.0185, .070), (.0185, .0880),
                             (.0178, .0884), (.0178, .0896), (.0186, .0900), (.0186, .1080), (.0170, .1130), (.0120, .1160), (0, .1170)], chrome, 48)
    # spout: a flat tube, y (from the axis), z, half width, half thickness
    rows = [(.0130, .0290, .0125, .0062), (.0300, .0385, .0125, .0062), (.0600, .0535, .0125, .0060),
            (.0950, .0730, .0126, .0058), (.1300, .0965, .0127, .0056), (.1600, .1165, .0128, .0055),
            (.1850, .1325, .0128, .0054), (.2050, .1430, .0127, .0053),
            (.2200, .1480, .0125, .0052), (.2350, .1500, .0120, .0050), (.2450, .1500, .0112, .0047),
            (.2520, .1493, .0085, .0040), (.2555, .1485, .0040, .0025)]
    mid = K.smooth([r[:2] for r in rows], 4)
    size = K.smooth([r[2:] for r in rows], 4)
    loops = []
    for i, ((y, z), (w, t)) in enumerate(zip(mid, size)):
        (a, b), (c, d) = mid[max(i-1, 0)], mid[min(i+1, len(mid)-1)]
        e = atan2(d-b, c-a)
        loops.append([(w*abs(cos(q))**.75*(1 if cos(q) > 0 else -1), y-t*sin(q)*sin(e), z+t*sin(q)*cos(e)) for q in (2*pi*(k+.5)/28 for k in range(28))])
    spout = K.loft('spout', loops, chrome)
    mouth = K.move(K.revolve('mouth',
                             [(0, .1200), (.0080, .1200), (.0100, .1180), (.0108, .1190), (.0108, .1300), (.0098, .1312), (.0098, .1480), (0, .1480)],
                             chrome, 32), (0, .2420, 0))
    rows = [(-.004, .1060, .0120, .0050), (.010, .1110, .0120, .0055), (.022, .1145, .0100, .0050),
            (.040, .1180, .0078, .0040), (.060, .1195, .0072, .0036), (.074, .1195, .0070, .0034),
            (.0800, .1188, .0040, .0022)]
    lever = K.loft('lever', [[(w*cos(q), y, z+t*sin(q)) for q in (2*pi*k/20 for k in range(20))] for y, z, w, t in rows], chrome)
    for p in (spout, mouth, lever):
        body = K.join(body, p)
    return body


@K.model
def sink_unit(turns=True):
    """Steel worktop with one bowl on a white tube frame. The origin is the tap's axis on the worktop; x runs along the unit to the wall, y towards its front.
    Joint `tap`: 0 with the spout straight to the front, positive towards the wall."""
    steel, chrome = K.material('worktop_steel', (.50, .50, .50), .27, .94), K.material('tap_chrome', (.62, .62, .62), .10, .97)
    bowl_steel, white = K.material('bowl_steel', (.62, .62, .61), .30, .90), K.material('frame_white', (.86, .87, .87), .42)
    rect = lambda d, r, z: [(x, y, z) for x, y in K.rounded_rect((-.222-d, .033-d), (.208+d, .405+d), r, 10)]
    top = K.box('worktop', (-.2560, -.0440, -.030), (.8290, .4690, 0), steel, .003, 2)
    K.cut(top, K.loft('press', [rect(.0325, .115, z) for z in (-.0018, .02)], steel))          # the pressed ring around the bowl
    K.cut(top, K.loft('hole',
                      [rect(0, .085, -.05), rect(0, .085, -.0045), rect(.0008, .086, -.0030), rect(.0026, .088, -.0018), rect(.0040, .089, .01)],
                      steel))
    out = [(.0060, .088, -.0302), (.0040, .088, -.060), (.0000, .086, -.110), (-.010, .080, -.138), (-.034, .064, -.1500), (-.070, .050, -.1515)]
    inn = [(-.070, .050, -.1470), (-.036, .060, -.1460), (-.016, .074, -.1370), (-.0050, .083, -.1100), (-.0006, .086, -.060), (0, .085, -.0302)]
    bowl = K.loft('bowl', [rect(*p) for p in out[::-1]+inn[::-1]], bowl_steel)
    drain = K.revolve('drain', [(0, .0004), (.056, .0004), (.0570, .0010), (.054, .0026), (.040, .0014), (.037, .0010),
                                (.030, .0010), (.029, .0032), (.008, .0036), (.006, .0062), (0, .0066)], chrome, 56)
    K.paint(drain, K.material('drain_dark', (.20, .20, .205), .45, .6), lambda c, n: .010 < (c.x*c.x+c.y*c.y)**.5 < .0285)
    K.move(drain, (-.004, .176, -.1470))
    parts = [top, bowl, drain, K.box('backsplash', (-.2560, -.0575, -.030), (.8290, -.0442, .0680), steel, .003, 2),
             K.revolve('tap_foot', [(0, .0002), (.0235, .0002), (.0235, .0030), (.0222, .0050), (0, .0050)], chrome, 48)]
    for i, x in enumerate((-.2705, .8435)):                                                   # end frames: front leg, over the edge, back post
        parts += [_tube(f'end_{i}', _bend([(x, .466, FLOOR), (x, .466, .060), (x, -.0405, .060)], .085), white),
                  _tube(f'low_{i}', [(x, -.0405, -.70), (x, .4525, -.70)], white, .022, .022, .005)]
    y = -.0545
    parts.append(_tube('back_frame', _bend([(-.2705, y, FLOOR), (-.2705, y, .474), (.8435, y, .474), (.8435, y, FLOOR)], .045), white, up=(0, 1, 0)))
    for i, z in enumerate((.300, .392)):
        parts.append(_tube(f'bar_{i}', [(-.2573, y, z), (.8303, y, z)], white, .022, .020, .005, (0, 1, 0)))
    parts += [K.box('shelf', (-.2570, -.040, -.712), (.8300, .440, -.690), white, .003, 1)]
    t = tap(chrome)
    if not turns:
        return K.cut_up(parts+[t])
    return K.cut_up(parts)+[t], dict(tap=dict(joint='hinge', axis=[0., 0., -1.], limits=[radians(-75), radians(75)], q0=0.))


@K.model
def sink_kitchen(x0=-.170, x1=.502):
    """What stands around the sink unit, in the unit's frame: wooden counter with white drawers in front of it, the desk behind it, the wall with its cupboard and door.
    The counter reaches from x0 to x1: it was moved between the recordings."""
    wood = K.material('counter_wood', rough=.42, image=_strips(K.TEX/'sink_unit_wood.jpg', [.80, .67, .37], [.71, .57, .28], 5, 1, 21, 1.1))
    white, rod = K.material('cabinet_white', (.86, .87, .88), .42), K.material('handle_steel', (.62, .62, .60), .3, .9)
    dark = K.material('counter_dark', (.10, .08, .07), .6)
    y0, y1 = .4745, 1.75
    parts = [K.slab('counter', (x0, y0, -.030), (x1, y1, .010), wood, .7, .002, 1), K.box('counter_box', (x0+.020, y0+.003, FLOOR+.08), (x1-.005, y1-.003, -.0305), white, .002, 1),
             K.box('counter_foot', (x0+.06, y0+.02, FLOOR+.0002), (x1-.02, y1-.02, FLOOR+.0798), dark)]
    for i, (a, b) in enumerate(((y0+.37, y0+.77), (y0+.773, y1-.006))):
        parts += [K.box(f'drawer_{i}', (x0+.003, a, -.190), (x0+.0197, b, -.045), white, .002, 1), K.box(f'cup_door_{i}', (x0+.003, a, FLOOR+.085), (x0+.0197, b, -.193), white, .002, 1)]
        m = (a+b)/2
        parts.append(K.sweep(f'pull_{i}', [(x0+.0035, m-.06, -.11), (x0-.026, m-.06, -.11), (x0-.027, m-.059, -.11), (x0-.027, m+.059, -.11), (x0-.026, m+.06, -.11), (x0+.0035, m+.06, -.11)], K.circle(.005, 12), rod, (0, 0, 1)))
    parts += [K.slab('desk', (-.335, -.90, -.035), (.80, -.125, 0), wood, .7, .002, 0), K.box('desk_side_a', (-.33, -.89, FLOOR+.0002), (-.31, -.135, -.0352), white), K.box('desk_side_b', (.77, -.89, FLOOR+.0002), (.79, -.135, -.0352), white)]
    tin, lid, red = K.material('big_tin', (.66, .60, .30), .5), K.material('tin_lid', (.80, .66, .42), .5), K.material('red_case', (.80, .16, .05), .45)
    parts += [K.move(K.revolve('tin', [(0, .0002), (.097, .0002), (.100, .004), (.100, .306), (.097, .310), (0, .310)], tin, 64), (.05, -.300, 0)),
              K.move(K.revolve('tin_lid', [(0, .3102), (.133, .3102), (.135, .313), (.135, .322), (.133, .325), (0, .325)], lid, 64), (.05, -.300, 0)),
              K.box('case', (-.27, -.52, .0002), (-.07, -.24, .042), red, .008, 3), K.box('papers', (.30, -.60, .0002), (.62, -.30, .055), K.material('dark_papers', (.10, .13, .10), .6), .004, 1)]
    # Room. The wall with the cupboard and the door is at x = .872.
    X0, X1, Y0, Y1, H = -3.2, .872, -3.6, 2.6, 1.72
    paint, blue = K.material('lab_wall', (.56, .565, .57), .85), K.material('door_blue', (.05, .09, .16), .5)
    oak = K.material('door_oak', (.62, .37, .10), .45)
    parts += [K.box('floor', (X0-.1, Y0-.1, FLOOR-.1), (X1+.1, Y1+.1, FLOOR), K.material('carpet', (.17, .175, .19), .95)), K.box('wall_sink', (X1, Y0, FLOOR), (X1+.1, Y1, H), paint),
              K.box('wall_board', (X0, Y1, FLOOR), (X1+.1, Y1+.1, H), paint), K.box('wall_back', (X0-.1, Y0, FLOOR), (X0, Y1+.1, H), paint), K.box('wall_window', (X0-.1, Y0-.1, FLOOR), (X1+.1, Y0, H), paint),
              ceiling(X0, X1, Y0, Y1, H)]+lamps(((-1.0, .55), (-1.0, -1.4), (.1, -.4)), H)
    parts += [K.box('cupboard_a', (.530, .230, .480), (X1-.0002, .749, 1.400), white, .003, 1), K.box('cupboard_b', (.530, .751, .480), (X1-.0002, 1.270, 1.400), white, .003, 1)]
    parts += [K.box('door_frame', (X1-.030, -1.22, FLOOR+.0002), (X1-.0002, -.24, 1.27), blue, .003, 1), K.box('door', (X1-.045, -1.15, FLOOR+.0002), (X1-.0302, -.31, 1.20), oak, .003, 1),
              K.box('door_glass', (X1-.050, -.98, .28), (X1-.0452, -.62, .98), K.material('window_glass', (.16, .22, .24), .05), .001, 1)]
    blind = K.material('lab_blind', (.78, .82, .85), .7, emit=.5)
    for i, x in enumerate((-2.6, -1.4, -.2)):
        parts += [K.box(f'window_frame_{i}', (x-.05, Y0+.0002, -.10), (x+.95, Y0+.030, 1.30), blue, .003, 1), K.box(f'blind_{i}', (x, Y0+.0302, -.05), (x+.90, Y0+.036, 1.25), blind)]
    return K.cut_up(parts)


@K.model
def black_mug(r=.0425, height=.092, wall=.0042):
    """Black glazed mug with a brown, printed band and a handle towards +x."""
    black, brown = K.material('mug_black', (.022, .018, .017), .14), K.material('mug_brown', (.23, .11, .075), .45)
    side = [(r, .008+(height-.012)*k/10) for k in range(11)]
    mug = K.revolve('mug', [(0, .0008), (r-.010, .0008), (r-.008, 0), (r-.004, 0),
                            (r-.0008, .003)]+side+[(r-.0010, height-.0008), (r-wall/2, height),
                            (r-wall+.0008, height-.0008), (r-wall, height-.004), (r-wall, .012), (r-wall-.004, .007),
                            (0, .006)], black, 64)
    K.paint(mug, brown, lambda c, n: .014 < c.z < height-.014 and c.x*c.x+c.y*c.y > (r-.001)**2)
    grip = K.sweep('grip',
                   [(r-.0018, 0, .024), (r+.018, 0, .022), (r+.030, 0, .032), (r+.032, 0, .048), (r+.030, 0, .064), (r+.018, 0, .074), (r-.0018, 0, .072)],
                   K.rounded_rect((-.0070, -.0038), (.0070, .0038), .0034, 4), black, up=(0, 1, 0))
    return [K.join(mug, grip)]


@K.model
def flat_box(size=(.205, .150, .048)):
    """White carton with a red end and coloured dots, lying on a white tray of card. z = 0 is what it lies on."""
    w, red, card = K.material('carton_white', (.88, .88, .87), .5), K.material('carton_red', (.80, .10, .04), .5), K.material('card', (.83, .82, .79), .7)
    x, y, z = size
    box = K.box('carton', (-x/2, -y/2, .0302), (x/2, y/2, .0302+z), w, .0012, 2)
    K.paint(box, red, lambda c, n: n.x < -.9)
    parts = [box, K.box('tray', (-x/2-.015, -y/2+.01, 0), (x/2-.03, y/2+.020, .030), card, .002, 2)]
    for i, rgb in enumerate(((.75, .20, .15), (.10, .10, .11), (.35, .65, .80), (.88, .55, .12), (.40, .60, .25))):
        d = K.move(K.revolve(f'dot_{i}', [(0, 0), (.0105, 0), (.0105, .0006), (0, .0006)], K.material(f'dot_{i}g', rgb, .5), 24),
                   (-.066+.033*i, y/2-.0002, .046), (-90, 0, 0))
        parts[0] = K.join(parts[0], d)
    return parts


@K.model
def orange_cup(r=.0425, foot=.0270, height=.130, wall=.0035):
    """Tall, smooth cup of orange plastic, open at the top, standing on z = 0."""
    orange = K.material('cup_orange', (.86, .165, .015), .33)
    n = 14
    out = [(foot+(r-foot)*(k/n)**.9, .003+(height-.004)*k/n) for k in range(n+1)]
    inn = [(a-wall, b) for a, b in out[::-1] if b > .010]
    return [K.revolve('cup', [(0, .0010), (foot-.006, .0010), (foot-.0045, 0), (foot-.0015, 0)]+out[:-1]+[(r, height-.0008),
                              (r-wall/2, height), (r-wall, height-.0008)]+inn[1:]+[(foot-.0010, .0062), (foot-.004, .0040),
                              (0, .0034)], orange, 72)]


@K.model
def green_bowl(r=.0725, height=.075, foot=.034, wall=.0032):
    """Pale green bowl with a thin round lip and fine upright ribs on its outside."""
    green = K.material('bowl_green', (.47, .73, .55), .38)
    line = K.smooth([(foot, .0012), (.0480, .0085), (.0600, .0225), (.0675, .0420), (.0712, .0600), (r, height-.0010)], 6)
    inside = K.smooth([(0, .0055), (.0200, .0058), (.0420, .0095), (.0558, .0235), (.0637, .0425), (.0677, .0600), (r-wall, height-.0010)], 6)
    bowl = K.revolve('green_bowl', [(0, .0018), (foot-.006, .0018), (foot-.0045, 0), (foot-.0010,
            0)]+[tuple(p) for p in line]+[(r-wall/2, height)]+[tuple(p) for p in inside[::-1]][:-1]+[(0,
            .0055)], green, 120)
    return [bowl]


@K.model
def almond(length=.0220, width=.0125, thick=.0080):
    """One almond, lying on z = 0, long along x, pointed at one end."""
    skin = K.material('almond_skin', (.42, .235, .11), .62)
    n, loops = 14, []
    for k in range(n+1):
        t = k/n
        x = length*(t-.5)
        a = (sin(pi*min(1, t/.62)/2)**.62 if t < .62 else cos(pi*(t-.62)/.38/2)**.80) if 0 < t < 1 else 0
        a = max(a, .06)
        loops.append([(x, a*width/2*cos(q), thick/2+a*thick/2*sin(q)) for q in (2*pi*j/16 for j in range(16))])
    return [K.loft('almond', loops, skin)]


@K.model
def red_party_cup(r=.0490, foot=.0315, height=.125, wall=.0028):
    """Party cup: red outside, white inside, a rolled white lip and two steps in its side."""
    red, white = K.material('party_red', (.70, .060, .025), .35), K.material('party_white', (.86, .82, .83), .35)
    a = r-.0022
    line = [(foot, .0035), (foot+.0060, .0500), (foot+.0080, .0525), (a-.0035, .0960), (a-.0020, .0980), (a, height-.0042)]
    inn = [(x-wall, z+(.0008 if z < .1 else 0)) for x, z in line[::-1]][:-1]
    lip = [(r-.0003, height-.0038), (r, height-.0020), (r-.0008, height-.0004), (r-.0024, height), (a-wall+.0006, height-.0008)]
    cup = K.revolve('party_cup', [(0, .0010), (foot-.006, .0010), (foot-.0045, 0), (foot-.0012, 0)]+line+lip+inn+[(foot-.0008, .0062), (foot-.004, .0040), (0, .0034)], red, 72)
    K.paint(cup, white, lambda c, n: c.z > height-.0042 or (c.z > .0030 and n.x*c.x+n.y*c.y < 0) or (.0030 < c.z < .0090 and n.z > .5))
    return [cup]


@K.model
def grey_bowl(r=.0945, height=.068, foot=.055, wall=.0040):
    """Plain, pale grey bowl: a flat bottom, a tight round corner, a steep side."""
    grey = K.material('bowl_grey', (.56, .60, .61), .5)
    line = K.smooth([(foot, .0010), (.0700, .0050), (.0815, .0160), (.0872, .0330), (.0918, .0530), (r, height-.0010)], 6)
    inside = K.smooth([(0, .0050), (.0450, .0052), (.0660, .0090), (.0772, .0190), (.0830, .0340), (.0876, .0530), (r-wall, height-.0010)], 6)
    return [K.revolve('grey_bowl', [(0, .0016), (foot-.006, .0016), (foot-.0045, 0), (foot-.0010,
            0)]+[tuple(p) for p in line]+[(r-wall/2, height)]+[tuple(p) for p in inside[::-1]][:-1]+[(0,
            .0050)], grey, 112)]
