"""The sink corner of the kitchen with white tiled counters (rolltop_kitchen, TRI, 24 October 2023) and its lever tap, measured from both room cameras of TRI+52ca9b6a+2023-10-24-13h-22m-46s."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from models import kit as K
from models.white_kitchen import _hose, _oval

PIN = .1370                                              # the lever's axis above the plate under the tap


@K.model
def steel_lever_tap(open_=19.9, stop=43.3):
    """Brushed steel kitchen tap of one piece with a low arched spout, whose spray head has a black button; on top a dome with a slim lever, wide as a finger at its end, that turns with it. The lever leans towards +x,
    the spout stands 40 degrees to its right. z = 0 is the foot. lever: degrees from upright; it starts `open_` (water on), its end stop at `stop` is shut."""
    steel, dark = K.material('vegetable_tap_steel', (.40, .37, .33), .30, .85), K.material('vegetable_tap_dark', (.03, .03, .03), .5)
    foot = K.loft('foot', [_oval((x, 0, z), a, b) for z, x, a, b in ((0, .0040, .0320, .0300), (.006, .0040, .0316, .0296),
                                 (.030, .0040, .0300, .0282), (.080, .0030, .0272, .0268), (.110, .0015, .0276, .0274),
                                 (PIN-.0060, 0, .0288, .0288))], steel)
    foot = K.cut(foot, K.revolve('socket',
                                 [(0, PIN-.0272)]+[(.0272*sin(t), PIN-.0272*cos(t)) for t in np.linspace(.12, pi/2, 12)]+[(.0272, PIN+.02), (0, PIN+.02)],
                                 steel, 40))
    line = K.smooth([(.004, 0, .085), (.030, 0, .102), (.058, 0, .122), (.088, 0, .146), (.120, 0, .165), (.154, 0, .1755),
                     (.187, 0, .1745), (.212, 0, .164), (.229, 0, .147), (.238, 0, .127)], 4)
    u = np.linspace(0, 1, len(line))
    size = [np.interp(w, (0, .25, .55, .75, .93, 1), (.0190, .0165, .0165, .0190, .0215, .0185)) for w in u]
    spout = _hose('spout', line, [(s, s*.94) for s in size], steel)
    K.paint(spout, dark, lambda c, n: .150 < c.x < .195 and n.z > .80 and abs(c.y) < .011)
    spout = K.move(spout, rot=(0, 0, -40))
    lever = K.loft('lever', [[(x+t*cos(a), w*sin(a), z) for a in (2*pi*k/24 for k in range(24))] for z, x, t, w in _lever_rows()], steel)
    dome = K.revolve('dome', [(0, -.0258)]+[(.0258*sin(t), -.0258*cos(t)) for t in np.linspace(.15, pi/2, 12)]+[(.0262, .0060),
            (.0250, .0160), (.0216, .0250), (.0160, .0330), (.0095, .0385), (0, .0405)], steel, 48)
    lever = K.join(dome, lever)
    lever.name = 'lever'
    lever.location = (0, 0, PIN)
    return [foot, spout, lever], dict(lever=dict(joint='hinge', axis=[0., 1., 0.], limits=[radians(12), radians(stop)], q0=radians(open_)))


def _lever_rows():
    """Height above the axis, middle, half thickness and half width of the upright lever; rows of points every 4 mm."""
    rows = np.array([(.0060, -.0262, .0020, .0060), (.0085, -.0262, .0050, .0100), (.0140, -.0262, .0070, .0125),
                     (.0240, -.0262, .0082, .0142), (.0340, -.0250, .0084, .0145), (.0480, -.0222, .0062, .0132),
                     (.0600, -.0207, .0045, .0105), (.0720, -.0197, .0041, .0080),
                     (.0860, -.0172, .0046, .0062), (.1000, -.0135, .0057, .0060), (.1120, -.0097, .0067, .0084),
                     (.1220, -.0066, .0072, .0118), (.1290, -.0036, .0060, .0132), (.1328, -.0016, .0036, .0115),
                     (.1345, -.0008, .0014, .0060)])
    z = np.r_[.0060, .0085, np.arange(.0125, .1285, .004), .1290, .1328, .1345]
    return [(float(a), *(float(np.interp(a, rows[:, 0], rows[:, i])) for i in (1, 2, 3))) for a in z]


def _flowers(path):
    """White cotton with red flowers, small blue ones and grey-green twigs; one image is 45 cm."""
    n, r = 1400, np.random.default_rng(7)
    im = Image.new('RGB', (n, n), (236, 234, 228))
    d = ImageDraw.Draw(im)

    def each(f):                                         # drawn over the edges too, so that it repeats
        for a in (-n, 0, n):
            for b in (-n, 0, n):
                f(a, b)

    for _ in range(120):                                  # twigs with leaves
        x, y, a, c = *r.uniform(0, n, 2), r.uniform(0, 2*pi), [(78, 92, 88), (104, 112, 104), (70, 80, 96)][r.integers(3)]
        p = [(x, y)]
        for _ in range(9):
            a += r.uniform(-.45, .45)
            p.append((p[-1][0]+24*cos(a), p[-1][1]+24*sin(a)))
        def twig(u, v):
            d.line([(q[0]+u, q[1]+v) for q in p], fill=c, width=5)
            for i, q in enumerate(p[1:]):
                t = a+(1 if i % 2 else -1)*1.0
                m = (q[0]+u+20*cos(t), q[1]+v+20*sin(t))
                d.polygon([(m[0]+22*cos(t), m[1]+22*sin(t)), (m[0]-9*sin(t), m[1]+9*cos(t)),
                           (m[0]-22*cos(t), m[1]-22*sin(t)), (m[0]+9*sin(t), m[1]-9*cos(t))], fill=c)
        each(twig)
    for i in range(170):                                  # flowers
        x, y, s, t = *r.uniform(0, n, 2), (r.uniform(24, 58) if i % 3 else r.uniform(16, 34)), r.uniform(0, 2*pi)
        c, e = ((128, 26, 34), (188, 96, 92)) if i % 3 else ((74, 88, 104), (150, 160, 172))
        def flower(u, v):
            for k in range(6):
                w = t+k*pi/3
                d.ellipse([x+u+.55*s*cos(w)-.42*s, y+v+.55*s*sin(w)-.42*s, x+u+.55*s*cos(w)+.42*s, y+v+.55*s*sin(w)+.42*s], fill=c, outline=e, width=3)
            d.ellipse([x+u-.26*s, y+v-.26*s, x+u+.26*s, y+v+.26*s], fill=(226, 196, 150))
        each(flower)
    im.filter(ImageFilter.GaussianBlur(1.5)).save(path, quality=90)
    return path


@K.model
def white_sink_room(ground=-.93, h=1.55, end=-1.45, night=False, drain=None):
    """The kitchen's corner with the white double sink under the window. The origin is where the front edges of both counters meet, z = 0 the tiles' top; x goes to the window wall (.60), y to the left along the sink.
    The other counter goes to -x, its wall is at y = -.66. Everything is fixed; the tap (steel_lever_tap) is a thing of its own, its foot plate belongs to the room.
    end: where that counter ends. night: the only light is a tube under the cupboards above it, its wall is tiled and ends with it, and a tap that does not move stands in its place.
    drain: how far the drains lie from the front edge, else in the middle of the basins."""
    from models.rolltop_desk import _counter_tile, _door, _knob, _paint, _wall_tile, TILE
    tile, wtile, paint, chrome = _counter_tile(), _wall_tile(), _paint(), K.material('rolltop_chrome', (.72, .72, .73), .18, .9)
    plaster, trim = K.material('vegetable_plaster', (.70, .67, .63), .85), K.material('vegetable_trim', (.90, .89, .87), .4)
    edge = K.material('rolltop_tile_edge', (.92, .91, .87), .14)
    china, steel = K.material('vegetable_china', (.93, .92, .88), .10), K.material('vegetable_tap_steel', (.40, .37, .33), .30, .85)
    dark = K.material('vegetable_drain_dark', (.03, .03, .03), .5)
    WX, WY, L, A = .600, -.660, 2.30, end                                 # the walls, the ends of the counters
    parts = []
    # both counters, tiled; the sink lies flush in its own
    hole = (.0165, -.0365), (.5935, .7465)
    parts += [K.box_uv(K.box('wing', (A, WY, -.040), (.0160, -.0460, 0), tile), TILE),
              K.box_uv(K.box('wing_end', (.0162, WY, -.040), (WX, -.0370, 0), tile), TILE),
              K.box_uv(K.box('left_top', (.0162, .7470, -.040), (WX, L, 0), tile), TILE),
              K.box_uv(K.box('behind', (.5937, -.0368, -.040), (WX, .7468, 0), tile), TILE)]
    nose = [(-.0455, -.040), (.0158, -.040), (.0158, 0), (-.018, 0), (-.034, -.005), (-.043, -.016)]
    parts += [K.extrude('sink_edge', nose, .0072, L, edge, axes='xzy'), K.extrude('wing_edge',
                        [(-.0458, -.040), (-.0458, 0), (-.018, 0), (-.004, -.005), (.004, -.016), (.0068, -.040)][::-1], A,
                        .0160, edge, axes='yzx')]
    for i, y in enumerate(np.arange(.10, L-.05, .150)):
        parts.append(K.box(f'joint_{i}', (-.0180, y, -.0010), (.0157, y+.0022, .0003), K.material('vegetable_joint', (.55, .52, .46), .7)))
    # the sink
    rect = lambda x0, y0, x1, y1, r: K.rounded_rect((x0, y0), (x1, y1), r, 6)
    sink = K.extrude('sink', rect(*hole[0], *hole[1], .012), -.012, .0045, china, .0030, 2)
    deep = -.185
    for i, b in enumerate(((.072, .004, .418, .306), (.058, .346, .408, .700))):
        x0, y0, x1, y1 = b
        tub = K.loft(f'tub_{i}', [[(x, y, z) for x, y in rect(x0-.007+s, y0-.007+s, x1+.007-s, y1+.007-s, .055)] for z, s in ((deep-.007, .022),
                (deep+.02, .012), (-.004, 0))], china)
        sink = K.join(sink, tub)
        sink = K.cut(sink, K.loft(f'in_{i}', [[(x, y, z) for x, y in rect(x0+s, y0+s, x1-s, y1-s, r)] for z, s, r in ((deep, .030, .040),
                (deep+.006, .017, .046), (deep+.025, .009, .050), (-.012, .0010, .050), (-.001, -.001, .051),
                (.0050, -.0060, .055), (.02, -.0065, .055))], china))
        c = (drain or (x0+x1)/2, (y0+y1)/2, deep)
        parts.append(K.move(K.revolve(f'drain_{i}',
                                      [(0, .0004), (.044, .0004), (.044, .0030), (.036, .0030), (.030, .0016), (0, .0016)],
                                      K.material('vegetable_drain', (.45, .44, .42), .3, .8), 32), c))
        parts.append(K.move(K.revolve(f'strainer_{i}', [(0, .0018), (.027, .0018), (.030, .0080), (.027, .0086), (.024, .0040), (0, .0040)], dark, 24), c))
    parts.append(sink)
    parts.append(K.extrude('plate', rect(.5120, .2230, .5680, .4860, .0275), .0047, .0120, steel, .002, 2))
    # cupboards under both counters
    base = K.box('sink_base', (-.012, .0002, ground+.10), (WX-.0002, L-.01, -.0402), paint)
    K.cut(base, K.box('room', (.0300, .0100, deep-.03), (.575, .730, .1), paint))
    parts += [base, K.box('sink_plinth', (.05, .0002, ground+.0002), (WX-.0002, L-.01, ground+.0998), K.material('rolltop_plinth', (.35, .33, .30), .7))]
    for i, (y, w) in enumerate(((.030, .405), (.442, .405), (.86, .40), (1.27, .40), (1.68, .40))):
        parts += _door(f'front_{i}', (-.030, y, -.230), (-.0122, y+w, -.058), paint)+_door(f'low_{i}',
                       (-.030, y, ground+.12), (-.0122, y+w, -.245),
                       paint)+[_knob(f'low_knob_{i}', (-.0300, y+(w-.04 if i % 2 == 0 else .04), -.300), 0, chrome)]
    turn = lambda obs: [K.move(o, rot=(0, 0, -90)) for o in obs]           # built with its front to -x, y to the left: its front then looks to +y
    wing = [K.box('wing_base', (.0580, A+.01, ground+.10), (-WY-.0002, -.0145, -.0402), paint),
            K.box('wing_plinth', (.10, A+.01, ground+.0002), (-WY-.0002, -.0145, ground+.0998), K.material('rolltop_plinth', (.35, .33, .30), .7))]
    for i, y in enumerate((-.4350, -.8350, -1.2350)):
        wing += _door(f'drawer_{i}', (.0390, y, -.205), (.0578, y+.390, -.058), paint)+_door(f'wing_door_{i}',
                      (.0390, y, ground+.12), (.0578, y+.390, -.220), paint)
        wing += [_knob(f'drawer_knob_{i}', (.0390, y+.195, -.13), 0, chrome),
                 _knob(f'wing_knob_{i}', (.0390, y+(.345 if i == 1 else .045), -.275), 0, chrome)]
    # what hangs above the wing
    wing += [K.box('upper', (.3500, min(A+.35, -1.10), .490), (-WY-.0002, WX-.0002, 1.32), paint)]
    for i, (y, w, k) in enumerate(((.186, .37, .035), (-.215, .395, .035), (-.625, .405, .360), (-1.05, .42, .035))):
        wing += _door(f'upper_{i}', (.3300, y, .486), (.3498, y+w, 1.31), paint)+[_knob(f'upper_knob_{i}', (.3300, y+k, .5250), 0, chrome)]
    parts += turn(wing)
    # walls: the window's, with tiles as high as the sill, the wing's, the others far away
    parts += [K.box_uv(K.box('tiles_low', (WX-.0100, -.2100, .0002), (WX-.0002, .985, .3480), wtile), TILE),
              K.box_uv(K.box('tiles_right', (WX-.0100, WY, .0002), (WX-.0002, -.2102, .4640), wtile), TILE),
              K.box_uv(K.box('tiles_left', (WX-.0100, .9852, .0002), (WX-.0002, L, .4640), wtile), TILE),
              K.box('sill', (WX-.0420, -.2100, .3482), (WX-.0002, .985, .3700), trim, .004, 2),
              K.box('wall_right', (WX, WY-.10, ground), (WX+.10, -.1300, h), plaster),
              K.box('wall_left', (WX, .9100, ground), (WX+.10, 3.2, h), plaster),
              K.box('wall_low', (WX, -.1298, ground), (WX+.10, .9098, .3600), plaster), K.box('wall_over',
                    (WX, -.1298, 1.20), (WX+.10, .9098, h), plaster), K.box('pane', (WX+.060, -.1298, .3602),
                    (WX+.070, .9098, 1.1998),
                    K.material('vegetable_dusk', (.02, .03, .06), .3) if night else K.material('vegetable_day', (.62, .78, .95), .4, emit=2.2)),
              K.box('frame_right', (WX-.0200, -.2100, .3702), (WX-.0002, -.1300, 1.28), trim, .003, 1),
              K.box('frame_left', (WX-.0200, .9100, .3702), (WX-.0002, .985, 1.28), trim, .003, 1),
              K.box('mullion', (WX+.010, .370, .3602), (WX+.040, .405, 1.1998), trim),
              K.box('wing_wall', (A-.030 if night else -2.6, WY-.10, ground), (WX-.0002, WY, h), plaster),
              K.box('left_wall', (-2.6, 3.0, ground), (WX-.0002, 3.1, h), plaster),
              K.box('back_wall', (-2.7, WY-.10, ground), (-2.6002, 3.1, h), K.material('rolltop_hall', (.45, .50, .62), .9)),
              K.box('ceiling', (-2.7, WY-.10, h+.0002), (WX+.10, 3.2, h+.05), plaster),
              K.box_uv(K.box('floor', (-2.7, WY-.10, ground-.05), (WX+.10, 3.2, ground-.0002), K.material('shoebox_floor_pale', (.62, .56, .48), .5)), .6)]
    lamp = K.material('vegetable_lamp_low', (.55, .65, 1.), .5, emit=.35) if night else K.material('vegetable_lamp', (1., .97, .92), .5, emit=9.)
    if night:
        parts += [K.box_uv(K.box('tiles_wing', (A-.028, WY+.0002, .0002), (WX-.0102, WY+.0100, .4880), wtile), TILE),
                  K.box('tube_case', (-1.080, -.4700, .4620), (-.140, -.4100, .4898), trim, .003, 1),
                  K.box('tube', (-1.070, -.4640, .4360), (-.150, -.4160, .4618), K.material('vegetable_tube', (1., .98, .96), .5, emit=30.), .006, 2),
                  K.box('far_wall', (-2.6, -1.9, ground), (A-.032, -1.8, h), K.material('rolltop_hall', (.45, .50, .62), .9)),
                  K.box('trim_end', (A-.052, WY-.10, ground), (A-.0302, WY+.004, h), trim)]
    parts += [K.box(f'lamp_{i}', (x, y, h-.03), (x+.60, y+.60, h-.0002), lamp) for i, (x, y) in enumerate(((-.55, .15), (-1.7, .15), (-.55, 1.6)))]
    cloth = K.material('vegetable_flowers', rough=.9, image=_flowers(K.TEX/'vegetable_flowers.jpg'))
    for name, y, wide, z, folds in (('curtain_right', -.120, .548, .3300, 6), ('curtain_left', .490, .425, .3080, 5)):
        line = [(WX-.062+.011*sin(2*pi*folds*i/60)+.004*sin(2*pi*2.3*i/60), y+wide*i/60) for i in range(61)]
        c = K.extrude(name, line+[(p+.004, q) for p, q in line[::-1]], z, 1.24, cloth)
        parts.append(K.fit_uv(c, (y, z), (y+.45, z+.45), (1, 2)))
    parts.append(K.move(K.revolve('rod', [(0, -.62), (.008, -.62), (.008, .62), (0, .62)], trim, 16), (WX-.060, .395, 1.255), (90, 0, 0)))
    return K.cut_up(parts)


@K.model
def round_sink_things():
    """What stands round the sink, all fixed: the dish with rings in the shape of a corncob, the air gap, soap, a green lid, a jug, the dish rack, a slotted turner, red bowls, a plate, a clock, a bottle, a mat with gloves, a pan, a kettle, a teal cup in the
    left basin. Same origin as white_sink_room."""
    from models.kitchen_island import bar
    M = lambda n, rgb, r=.4, m=0.: K.material(n, rgb, r, m)
    white, red = M('vegetable_plastic_white', (.88, .88, .85), .35), M('vegetable_bowl_red', (.70, .03, .02), .3)
    green, black = M('vegetable_lid_green', (.0, .36, .23), .45), M('vegetable_black', (.03, .03, .035), .4)
    clear = M('vegetable_cloudy', (.80, .82, .82), .25)
    chrome, yellow = M('rolltop_chrome', (.72, .72, .73), .18, .9), M('vegetable_corn_yellow', (.72, .47, .06), .35)
    leaf, orange = M('vegetable_leaf', (.10, .30, .08), .4), M('vegetable_ball_orange', (.75, .27, .06), .4)
    grey = M('vegetable_mat', (.38, .38, .37), .9)
    p = []
    at = lambda ob, x, y, z=.0002, turn=0: p.append(K.move(ob, (x, y, z), (0, 0, turn)))
    dish = K.revolve('corn_dish', [(0, 0), (.044, 0), (.050, .008), (.054, .045), (.050, .046), (.046, .010), (0, .008)], yellow, 36)
    K.paint(dish, leaf, lambda c, n: c.x < -.026 or (c.y < -.040))
    at(dish, .526, -.004, .0047)
    at(K.revolve('dish_ball', [(.012*sin(t), -.012*cos(t)) for t in np.linspace(0, pi, 10)], orange, 16), .500, .046, .0180)
    at(K.revolve('ring_dark', [(0, .0085), (.036, .0085), (.038, .030), (.030, .034), (.020, .026), (0, .024)], black, 28), .526, -.004, .0047)
    gap = K.revolve('air_gap', [(0, 0), (.0225, 0), (.0225, .050), (.0205, .062), (.0150, .068), (0, .0695)], chrome, 32)
    K.paint(gap, black, lambda c, n: .024 < c.z < .046 and n.x < -.80 and abs(c.y) < .008)
    at(gap, .523, .155, .0047)
    soap = K.loft('soap', [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), min(a, b)*.7, 4)] for z, a, b in ((0, .036, .020),
            (.004, .038, .022), (.090, .037, .021), (.112, .026, .017), (.118, .013, .013), (.142, .013, .013),
            (.145, .006, .006))], white)
    at(soap, .350, -.094, turn=40)
    lid = K.revolve('green_lid', [(0, 0), (.044, 0), (.047, .003), (.047, .032), (.043, .037), (0, .037)], green, 40)
    p += [K.move(lid, (.196, -.092, .0002))]+[K.move(K.box(f'rib_{i}', (.0465, -.0022, .004), (.0486, .0022, .031), green),
                 (.196, -.092, .0002), (0, 0, 15*i)) for i in range(24)]
    jug = K.loft('jug', [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), .022, 5)] for z, a, b in ((0, .048, .048),
            (.004, .052, .052), (.215, .062, .062), (.215, .0595, .0595), (.008, .049, .049))], clear)
    K.join(jug, K.sweep('jug_ear',
                        K.smooth([(0, -.060, .185), (0, -.092, .180), (0, -.100, .110), (0, -.078, .055), (0, -.055, .050)], 5),
                        K.rounded_rect((-.010, -.0035), (.010, .0035), .003, 2), clear))
    at(jug, .215, -.235, turn=-10)
    rack = K.box('rack', (-.150, -.190, .012), (.150, .190, .105), white, .018, 3)
    K.cut(rack, K.box('hollow', (-.140, -.180, .022), (.140, .180, .2), white, .014, 3))
    for i in range(9):
        for s in (-1, 1):
            K.cut(rack, K.box('slot', (s*.150-.03, -.160+.038*i, .040), (s*.150+.03, -.146+.038*i, .088), white))
    at(rack, .400, -.430, .0052)
    at(K.box('tray', (-.175, -.205, 0), (.175, .205, .005), white, .002, 1), .400, -.430)
    for i in range(6):
        at(K.sweep(f'rack_loop_{i}', K.smooth([(-.110, -.150+.050*i, .021), (-.110, -.150+.050*i, .150),
                (-.080, -.150+.050*i, .165), (-.050, -.150+.050*i, .150),
                (-.050, -.150+.050*i, .021)], 4), K.circle(.004, 8), white, (0, 1, 0)), .400, -.430, .0052)
    at(bar('turner',
           [(0, 0, .010), (.060, 0, .010), (.160, 0, .013), (.262, 0, .013), (.285, 0, .008), (.310, 0, .0035), (.365, 0, .0030)],
           [(.008, .007), (.009, .008), (.007, .006), (.006, .004), (.022, .002), (.032, .0016), (.034, .0016)], black, 2.6,
           4), -.463, -.159, turn=-26)
    bowl = lambda n, r, h, m: K.revolve(n,
            [(0, 0), (r*.45, 0), (r*.80, h*.40), (r, h-.001), (r-.0015, h), (r-.004, h-.0005), (r*.76, h*.44), (r*.42, .005), (0, .005)],
            m, 48)
    at(bowl('red_bowl', .068, .048, red), -.345, -.345)
    at(bowl('red_tub', .058, .070, red), -.760, -.350)
    at(K.revolve('plate', [(0, 0), (.070, 0), (.118, .014), (.117, .017), (.068, .0045), (0, .0045)], white, 56), -.500, -.440)
    clock = K.revolve('clock', [(0, 0), (.078, 0), (.082, .006), (.082, .052), (.070, .058), (.064, .050), (0, .050)], black, 48)
    K.paint(clock, white, lambda c, n: c.z > .049 and (c.x**2+c.y**2)**.5 < .063)
    p.append(K.move(clock, (-.660, -.590, .098), (-72, 0, 0)))
    box = K.box('carton', (-.020, -.035, 0), (.020, .035, .150), white, .001, 1)
    at(box, -.330, -.520, turn=20)
    napkin = K.revolve('napkin', [(0, 0), (.060, 0), (.072, .006), (.050, .020), (.022, .015), (0, .024)], M('vegetable_paper', (.90, .90, .88), .9), 9)
    at(napkin, .020, -.190, turn=25)
    bottle = K.loft('bottle', [_oval((0, 0, z), a, b, 24) for z, a, b in ((0, .018, .030), (.004, .020, .033),
            (.070, .019, .031), (.110, .020, .028), (.150, .014, .018), (.158, .011, .011), (.185, .011, .011),
            (.187, .006, .006))], M('vegetable_purple_bottle', (.10, .02, .13), .3))
    at(bottle, .530, .800)
    at(K.box('mat', (-.13, -.19, 0), (.13, .19, .007), grey, .003, 1), .190, 1.000)
    for i, (x, y, t, c) in enumerate(((.17, .96, 30, (.05, .26, .16)), (.22, 1.04, 80, (.10, .30, .22)), (.12, 1.06, -20, (.06, .22, .15)))):
        at(K.loft(f'glove_{i}', [[(x_, a*cos(q), .016+b*sin(q)) for q in (2*pi*k/14 for k in range(14))] for x_, a, b in ((-.075, .010, .006),
                (-.050, .030, .013), (.010, .036, .015), (.050, .024, .012),
                (.078, .008, .006))], M(f'vegetable_glove_{i}', c, .9)), x, y, .0072, t)
    pan = K.revolve('pan',
                    [(0, 0), (.078, 0), (.085, .006), (.086, .055), (.090, .057), (.090, .060), (.030, .070), (.008, .072), (.008, .086), (0, .087)],
                    M('vegetable_pan_steel', (.45, .45, .44), .25, .85), 48)
    at(pan, .390, .905)
    at(K.box('coffee', (-.10, -.10, 0), (.10, .10, .30), black, .015, 3), .380,
       1.36)
    at(K.box('blue_box', (-.14, -.05, 0), (.14, .05, .085), M('vegetable_blue', (.03, .08, .36), .5), .002, 1),
       .150, 1.33, turn=60)
    at(K.revolve('teal_cup', [(0, 0), (.030, 0), (.044, .030), (.0415, .030), (.028, .004), (0, .004)], M('vegetable_cup_teal', (.02, .33, .38), .35), 36),
       .240, .600, -.1845)
    at(K.box('outlet', (-.004, -.036, -.058), (.0, .036, .058), white, .001, 1), .5898, -.300, .235)
    at(K.box('outlet_wing', (-.036, 0, -.058), (.036, .005, .058), white, .001, 1), .070, -.6598, .235)
    return p
