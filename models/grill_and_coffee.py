"""Lids and what they lie on. Measured in the room cameras of the DROID recordings named at each model."""
import numpy as np

from models import kit as K


@K.model
def grill_tray(length=.236, width=.148, height=.040, floor=(.200, .112)):
    """Black toy grill tray, walls that slope outwards, one half of its floor smooth, the other with ribs across; x is its long side, the ribs lie at +x; z = 0 underside."""
    black = K.material('breakfast_tray_black', (.04, .042, .048), .28)

    def ring(x, y, z, r):
        return [(a, b, z) for a, b in K.rounded_rect((-x, -y), (x, y), r, 6)]
    L, W, l, w = length/2, width/2, floor[0]/2, floor[1]/2
    tray = K.loft('grill_tray', [ring(l-.004, w-.004, 0, .022), ring(l+.003, w+.003, .004, .026),
                                 ring(L-.004, W-.004, height-.004, .034), ring(L, W, height-.0025, .036),
                                 ring(L, W, height-.0005, .036),
                                     ring(L-.001, W-.001, height, .035), ring(L-.007, W-.007, height, .031),
                                     ring(L-.009, W-.009, height-.003, .030), ring(l, w, .0045, .023),
                                     ring(l-.002, w-.002, .004, .022)], black)
    for k in range(5):
        x = .021+k*.0165
        K.join(tray, K.move(K.extrude('rib', [(-w+.006, .0030), (w-.006, .0030), (w-.008, .0062), (-w+.008, .0062)], -.0022, .0022, black, axes='yzx'),
                            (x, 0, 0)))
    return [tray]


@K.model
def white_sink_counter(ground=-.90, wall=.590, end=.425, sink=(-.530, -1.300)):
    """White tiled kitchen counter with a white double sink, the corner beside it and a window over the sink (TRI, the house of rolltop_kitchen, another counter).
    z = 0 the counter's top, the origin a crossing of its joints 4.7 cm behind the front edge, x to the wall, y to the left as one stands before it; the counter ends free at y = `end`."""
    from models.rolltop_desk import _counter_tile, _door, _knob, _paint, _wall_tile, TILE
    tile, wtile, paint, chrome = _counter_tile(), _wall_tile(), _paint(), K.material('rolltop_chrome', (.72, .72, .73), .18, .9)
    edge, plaster = K.material('rolltop_tile_edge', (.92, .91, .87), .14), K.material('rolltop_plaster', (.80, .76, .68), .85)
    trim = K.material('shoebox_trim', (.90, .89, .87), .4)
    enamel, floor = K.material('rolltop_sink', (.95, .94, .91), .12), K.material('shoebox_floor_pale', (.62, .56, .48), .5)
    dark = K.material('shoebox_dark', (.05, .05, .055), .5)
    s1, s0, corner = *sink, -1.460
    nose = [(-.047, -.040), (-.0002, -.040), (-.0002, 0), (-.020, 0), (-.036, -.005), (-.045, -.016)]
    parts = [K.box_uv(K.box('counter', (0, s1+.0002, -.040), (wall-.0002, end, 0), tile), TILE),
             K.box_uv(K.box('strip', (0, corner, -.040), (.030, s1, 0), tile), TILE),
             K.box_uv(K.box('behind', (.520, corner, -.040), (wall-.0002, s1, 0), tile), TILE),
             K.box_uv(K.box('beside', (.0302, corner, -.040), (.5198, s0, 0), tile), TILE),
             K.extrude('counter_edge', nose, corner, end+.0398, edge, axes='xzy'),
             K.box('end_edge', (0, end+.0002, -.040), (wall-.0002, end+.040, -.0002), edge, .010, 3),
             K.box_uv(K.box('return', (-1.5, corner-.62, -.040), (wall-.0002, corner-.0002, 0), tile), TILE)]
    # the sink: a white enamelled tub with two bowls, its rim stands a little over the tiles
    tub = K.box('sink', (.0302, s0+.0002, -.190), (.5198, s1-.0002, .008), enamel, .006, 3)
    mid = (s0+s1)/2
    for a, b in ((mid+.018, s1-.035), (s0+.035, mid-.018)):
        K.cut(tub, K.extrude('bowl', K.rounded_rect((.075, a), (.440, b), .05, 6), -.175, .1, enamel))
    parts += [tub]+[K.revolve(f'drain_{i}', [(0, -.1748), (.040, -.1748), (.040, -.1720), (.030, -.1710), (0, -.1710)], chrome, 24) for i in (0, 1)]
    for d, y in zip(parts[-2:], ((mid+s1)/2, (mid+s0)/2)):
        K.move(d, (.26, y, 0))
    tap = K.sweep('tap',
                  K.smooth([(.485, mid, .0085), (.485, mid, .11), (.47, mid, .165), (.40, mid, .185), (.33, mid, .150)], 5),
                  K.circle(.012, 14), chrome)
    parts += [tap, K.box('tap_foot', (.462, mid-.09, .0082), (.508, mid-.0125, .020), chrome, .003, 2)]
    # below: cupboards, the dishwasher, plinth
    front = -.0122
    parts += [K.box('base', (-.012, s1, ground+.10), (wall-.0002, end+.02, -.0402), paint, .002, 1),
              K.box('base_sink', (-.012, corner, ground+.10), (.0298, s1-.0002, -.0402), paint),
              K.box('base_return', (-1.5, corner-.60, ground+.10), (wall-.0002, corner-.030, -.0402), paint)]
    parts += [K.box('dishwasher', (-.032, -.40, ground+.12), (front, .20, -.150), trim, .004, 2),
              K.box('dw_panel', (-.040, -.40, -.148), (front, .20, -.052), trim, .006, 2)]
    parts += [K.box(f'dw_key_{i}', (-.0412, -.30+.032*i, -.105), (-.0402, -.285+.032*i, -.095), dark) for i in range(10)]
    parts += _door('low_left', (-.030, .22, ground+.12), (front, end+.01, -.058), paint)+_door('low_sink_0',
                   (-.030, -.86, ground+.12), (front, -.42, -.058), paint)+_door('low_sink_1', (-.030, -1.32, ground+.12),
                   (front, -.88, -.058), paint)
    parts += [_knob('knob_0', (-.0300, -.80, -.13), 0, chrome), _knob('knob_1', (-.0300, -.94, -.13), 0, chrome),
              _knob('knob_2', (-.0300, .27, -.13), 0, chrome)]
    for i, x in enumerate((-.50, -.96, -1.42)):              # fronts of the return, seen from the room
        parts += [K.box(f'r_door_{i}', (x, corner-.0298, ground+.12), (x+.44, corner-.012, -.220), paint, .004, 2),
                  K.box(f'r_field_{i}', (x+.06, corner-.0122, ground+.18), (x+.38, corner-.008, -.280), paint, .002, 1),
                  K.box(f'r_drawer_{i}', (x, corner-.0298, -.205), (x+.44, corner-.012, -.058), paint, .004, 2)]
    # walls, wall tiles, cupboards, window
    parts += [K.box('wall', (wall, corner-.75, ground), (wall+.10, end+.55, 1.62), plaster),
              K.box_uv(K.box('wall_tiles', (wall-.0113, corner-.62, .0002), (wall-.0002, end+.02, .485), wtile), TILE)]
    parts += [K.box('upper', (.2885, -.215, .490), (wall-.0002, end-.02, 1.28), paint, .002, 1)]
    for i, (a, b, k) in enumerate(((-.212, .070, .040), (.074, .400, .100))):
        parts += _door(f'upper_{i}', (.268, a, .495), (.2883, b, 1.275), paint)+[_knob(f'upper_knob_{i}', (.2680, k, .535), 0, chrome)]
    parts += [K.box('window', (wall-.012, -1.10, .36), (wall-.0002, -.40, 1.25), K.material('rolltop_window', (.70, .84, .92), .3, emit=2.5))]
    parts += [K.box(f'curtain_{i}', (wall-.040, a, .30), (wall-.014, b, 1.28),
                    K.material('rolltop_curtain', (.80, .70, .66), .9), .004,
                    2) for i, (a, b) in enumerate(((-.62, -.36), (-1.14, -.90)))]
    parts += [K.box('right_wall', (-2.2, corner-.75, ground), (wall-.0002, corner-.6502, 1.62), plaster),
              K.box('right_upper', (-1.5, corner-.6498, .49), (wall-.0002, corner-.33, 1.28), paint, .002, 1),
              K.box('right_glow', (-1.4, corner-.6, .470), (.30, corner-.36, .4896), K.material('shoebox_panel', (1., .97, .92), .5, emit=10.))]
    parts += [K.box('far_wall', (-2.2, 4.2, ground), (wall+2., 4.3, 1.62), K.material('shoebox_blue_grey', (.30, .36, .44), .9)),
              K.box('far_window', (-.9, 4.185, .10), (-.3, 4.199, .95), K.material('rolltop_window', (.70, .84, .92), .3, emit=2.5)),
              K.box('fridge', (-1.35, 1.25, ground+.0002), (-.62, 2.0, .92), dark, .01, 2)]
    parts += [K.box_uv(K.box('floor', (-2.2, corner-.75, ground-.05), (wall+2., 4.3, ground-.0002), floor), .6),
              K.box('ceiling', (-2.2, corner-.75, 1.6202), (wall+2., 4.3, 1.68), plaster)]
    lamp = K.material('shoebox_lamp', (1., .97, .92), .5, emit=12.)
    return parts+[K.box(f'lamp_{i}', (-1.2, y, 1.605), (-.5, y+.6, 1.6200), lamp) for i, y in enumerate((-1.2, .3, 2.0))]


@K.model
def aluminium_silver_lid(r=.0812, lip=.0755, top=.0085, knob=.0350, wide=.0250):
    """Old aluminium lid with a black knob that is wider at its top; z = 0 is the underside of its edge, which lies on the pan's rim, an inner lip hangs 6 mm lower and leans inwards by 4 mm. The knob is widest along y."""
    alu, black = K.material('grill_tray_lid_alu', (.66, .67, .68), .34, .75), K.material('pan_black', (.055, .055, .055), .42)
    lid = K.revolve('aluminium_silver_lid', [(0, top-.0016), (r-.012, top-.0022), (lip-.0060, .0006), (lip-.0060, -.0060),
            (lip-.0044, -.0060), (lip-.0036, -.0052), (lip, -.0002), (lip+.0004, 0), (r-.0006, 0), (r, .0008),
            (r-.0010, .0030), (r-.0060, top-.0012), (r-.012, top-.0002), (0, top)], alu, 64)
    rings = []
    for k in range(9):
        t = k/8
        x, y, z = .0075+.0025*t, wide/2-.0045+.0045*t, top-.0004+knob*t
        rings.append([(a, b, z) for a, b in K.rounded_rect((-x, -y), (x, y), .0048, 4)])
    head = [(a*.86, b*.90, top+.0006+knob) for a, b, _ in rings[-1]]
    return [K.join(lid, K.loft('knob', rings+[head], black))]


@K.model
def quilt_pad(size=(.178, .196), high=.0088):
    """Grey quilted pot holder, lying flat (as firm as wood here)."""
    grey, seam = K.material('grill_tray_quilt', (.43, .41, .37), .95), K.material('grill_tray_seam', (.30, .28, .25), .95)
    x, y = size[0]/2, size[1]/2
    ring = lambda d, z: [(a, b, z) for a, b in K.rounded_rect((-x+d, -y+d), (x-d, y-d), .022, 5)]
    pad = K.loft('quilt_pad', [ring(.004, 0), ring(0, min(.003, .4*high)), ring(0, high-min(.003, .4*high)), ring(.004, high)], grey)
    return [K.paint(pad, seam, lambda c, n: c.z < high-.0005 and abs(n.z) < .5)]


@K.model
def white_coffee_maker():
    """White drip coffee maker, its flap open; front is +x, z = 0 the counter."""
    white, dark = K.material('grill_tray_white', (.88, .88, .87), .25), K.material('shoebox_dark', (.05, .05, .055), .5)
    grey = K.material('grill_tray_plate', (.10, .10, .11), .35)
    foot = K.extrude('foot', K.rounded_rect((-.130, -.090), (.130, .090), .080, 8), 0, .045, white, .006, 2)
    parts = [foot, K.revolve('plate', [(0, .0452), (.058, .0452), (.062, .0480), (.055, .0500), (0, .0490)], grey, 40)]
    K.move(parts[1], (.050, 0, 0))
    body = K.loft('body', [[(a, b, z) for a, b in K.rounded_rect((-.126, -w), (d, w), .040, 6)] for z, d, w in ((.0452, -.030, .078),
            (.180, -.032, .074), (.200, .080, .080), (.290, .095, .084))], white)
    K.cut(body, K.move(K.revolve('well', [(0, 0), (.055, 0), (.070, .1), (0, .1)], white, 40), (.015, 0, .245)))
    flap = K.move(K.extrude('flap', K.rounded_rect((-.075, 0), (.075, .200), .060, 8), -.007, .007, white, .004, 2, axes='yzx'),
                  (-.110, 0, .2905), (0, -18, 0))
    return parts+[body, flap, K.move(K.box('switch', (.0960, -.010, .220), (.0985, .010, .232), dark, .001, 1), (0, 0, 0))]


@K.model
def carafe():
    """Glass coffee pot with a metal band and a white handle towards +x, drawn pale and solid; z = 0 underside."""
    glass, band = K.material('grill_tray_glass', (.70, .73, .72), .08), K.material('grill_tray_band', (.20, .19, .17), .3, .5)
    white = K.material('grill_tray_cream', (.84, .80, .70), .4)
    pot = K.revolve('carafe', [(0, 0), (.058, 0), (.066, .010), (.074, .045), (.070, .085), (.052, .118), (.050, .130), (0, .130)], glass, 48)
    K.paint(pot, band, lambda c, n: .008 < c.z < .020)
    grip = K.sweep('grip',
                   K.smooth([(.046, 0, .122), (.095, 0, .125), (.108, 0, .105), (.104, 0, .060), (.092, 0, .035)], 5),
                   K.rounded_rect((-.008, -.010), (.008, .010), .004, 2), white, up=(0, 1, 0))
    lid = K.move(K.revolve('lid', [(0, 0), (.046, 0), (.048, .006), (.030, .013), (0, .014)], white, 40), (.075, 0, .190), (0, 62, 0))
    return [K.join(pot, grip), lid]


@K.model
def grill_black_cup(r=.0345, height=.0520, reach=.125):
    """Black plastic measuring cup with a flat handle towards +x that has a hole at its end."""
    black = K.material('pan_black', (.055, .055, .055), .42)
    cup = K.revolve('grill_black_cup',
                    [(0, 0), (r-.004, 0), (r-.002, .003), (r, height), (r-.0022, height), (r-.0042, .004), (r-.006, .0028), (0, .0028)],
                    black, 48)
    grip = K.extrude('grip', K.rounded_rect((r-.0016, -.0085), (reach, .0085), .008, 5), height-.0050, height-.0010, black)
    K.cut(grip, K.move(K.extrude('hole', K.circle(.0055, 16), 0, .1, black), (reach-.012, 0, 0)))
    return [K.join(cup, grip)]


@K.model
def paper_filter(r=.062, foot=.036, height=.048):
    """White fluted paper coffee filter, as one firm piece."""
    white = K.material('grill_tray_paper', (.92, .92, .90), .8)
    a = np.linspace(0, 2*np.pi, 48, endpoint=False)
    ring = lambda q, w, z: [((q+w*(-1)**i)*np.cos(t), (q+w*(-1)**i)*np.sin(t), z) for i, t in enumerate(a)]
    return [K.loft('paper_filter', [ring(foot, 0, 0), ring(foot+.004, .001, .003), ring(r, .0025, height),
                                    ring(r-.002, .0025, height), ring(foot+.002, .001, .0045),
                                    ring(foot-.002, 0, .003)], white)]


@K.model
def sink_cups(bowls=((.150, -.640, .055, .040), (.255, -.650, .042, .045), (.330, -.735, .044, .050))):
    """Turquoise plastic bowl and cups in the left bowl of white_sink_counter, in its frame."""
    blue = K.material('grill_tray_turquoise', (.05, .42, .52), .3)
    return [K.move(K.revolve(f'cup_{i}', [(0, 0), (r*.6, 0), (r, h), (r-.002, h), (r*.6-.001, .003), (0, .003)], blue, 40),
                   (x, y, -.1745)) for i, (x, y, r, h) in enumerate(bowls)]


@K.model
def grill_rice_cooker(front=-.148, rear=.172, W=.250, press=.007):
    """Steel rice cooker with a rounded dark lid, a silver sloping front with a small screen (to -x) and a black oval button in the lid's front. z = 0 the counter, origin the middle.
    Joints: 'lid' hinged at the back (0 shut, positive opens), 'button' slides down. The button belongs to the body here, not to the lid as in the real one: it stays behind when the lid is up."""
    steel = K.material('grill_tray_cooker_steel', (.50, .49, .47), .28, .75)
    dark = K.material('grill_tray_cooker_lid', (.115, .112, .110), .30, .2)
    black = K.material('grill_tray_cooker_black', (.022, .022, .024), .4)
    silver = K.material('grill_tray_cooker_silver', (.62, .62, .61), .32, .5)
    lcd, frame = K.material('grill_tray_cooker_lcd', (.36, .44, .42), .25), K.material('grill_tray_cooker_frame', (.16, .16, .165), .25)
    mid, half_l = (front+rear)/2, (rear-front)/2
    ring = K.subdivide(K.rounded_rect((-half_l, -W/2), (half_l, W/2), .098, 14), .010)
    b = lambda x: float(np.interp(x, (-.148, -.070, .172), (.1385, .1580, .1605)))
    h = lambda x: float(np.interp(x, (-.148, -.135, -.119, -.100, -.083, -.061, -.030, 0, .054, .100, .172),
                                  (.004, .012, .025, .0315, .0350, .0388, .0460, .0510, .0555, .0530, .0400)))

    def top(x, y, s):
        return b(x)+h(x)*(1-s**4)

    def dome(name, mat):
        rows = [[(mid+x, y, .1372) for x, y in ring]]
        for s in (1., .985, .96, .92, .87, .81, .74, .66, .58, .50, .42, .34, .26, .18, .10, .04):
            rows.append([(mid+s*x, s*y, top(mid+s*x, s*y, s)) for x, y in ring])
        return K.loft(name, rows, mat)

    def only(ob, x0, x1, z0, z1):                        # what lies in this box
        for lo, hi in (((-1, -1, -1), (x0, 1, 1)), ((x1, -1, -1), (1, 1, 1)), ((-1, -1, -1), (1, 1, z0)), ((-1, -1, z1), (1, 1, 1))):
            c = K.box('c', lo, hi, ob.data.materials[0])
            ob = K.cut(ob, c)
        return ob
    X1, bowl, nose, R = .1460, .032, -.0920, .500          # nose: how far the lid reaches to the front, in an arc of radius R

    def behind(ob, gap, keep=True):                      # what lies behind the arc between lid and panel, or before it
        disc = K.move(K.extrude('disc', K.circle(R-gap, 180), -.5, .5, ob.data.materials[0]), (nose+R, 0, 0))
        if not keep:
            return K.cut(ob, disc)
        block = K.box('block', (-.6, -.6, -.4), (nose+R, .6, .6), ob.data.materials[0])
        return K.cut(ob, K.cut(block, disc))
    rows = lambda zs: [[(mid+x*k, y*k, z) for x, y in ring] for z, k in zs]
    foot = K.loft('foot', rows(((0, .90), (.004, .93), (.0215, .955))), black)
    body = K.loft('body', rows(((.0217, .965), (.026, .985), (.060, 1.), (.120, 1.), (.1368, .992))), steel)
    pit = lambda: K.move(K.revolve('pit', [(0, .030), (.065, .030), (.0830, .050), (.0830, .3), (0, .3)], black, 48), (bowl, 0, 0))
    body = K.cut(body, pit())
    collar = K.cut(behind(only(dome('collar', black), -.3, X1, .1373, .1598), .0003), pit())
    panel = behind(only(dome('panel', silver), -.3, .0, .1373, .4), 0, False)
    back = only(dome('back', dark), X1+.0004, .3, .1373, .4)
    lid = behind(only(dome('lid', dark), -.3, X1-.0006, .1604, .4), .0012)
    # the button: an oval that lies in a hole of the lid, its face 1 mm over the lid
    bx, half, wide = -.0610, .0150, .0290
    hole = K.move(K.extrude('hole', K.oval(0, 0, wide+.0016, half+.0016, half+.0016, 2.2, 48), 0, .4, black), (bx, 0, 0), (0, 0, 90))
    lid = K.cut(lid, hole)
    oval = [(bx-y, x) for x, y in K.oval(0, 0, wide, half, half, 2.2, 48)]
    surf = lambda x: b(x)+h(x)*(1-(abs(x-mid)/half_l)**4)
    face = [[(bx+(x-bx)*q, y*q, surf(bx+(x-bx)*q)+d) for x, y in oval] for q, d in ((1., .0002), (.96, .0010), (.80, .0012),
            (.60, .0012), (.40, .0012), (.20, .0012), (.05, .0012))]
    button = K.loft('button', [[(x, y, .1680) for x, y in oval]]+face, frame)
    stem = K.move(K.extrude('stem', K.circle(.0055, 16), .1599, .1678, black), (bx-.0065, 0, 0))
    # under the lid: the steel plate that shuts the bowl
    plate = K.move(K.revolve('plate', [(0, .1500), (.064, .1500), (.078, .1535), (.080, .1620), (0, .1620)],
                             K.material('grill_tray_plate_alu', (.72, .72, .73), .3, .8), 48), (bowl, 0, 0))
    lid = K.join(lid, plate)
    hx, hz = .1380, .1670
    K.move(lid, (-hx, 0, -hz))
    K.move(button, (-bx, 0, -.1680))
    button.location = (bx, 0, .1680)
    # screen and keys on the slope, vent, grip, sticker
    tilt = -45.
    parts = [foot, body, collar, panel, back, stem]
    put = lambda ob, x, y, up: parts.append(K.move(ob, (x, y, top(x, y, abs(x-mid)/half_l)+up), (0, tilt, 0)))
    put(K.box('screen_frame', (-.0225, -.044, 0), (.0225, .044, .0022), frame, .001, 1), -.1190, 0, .0014)
    put(K.box('screen', (-.0125, -.022, .0024), (.0125, .022, .0030), lcd), -.1190, 0, .0014)
    amber = K.material('grill_tray_cooker_amber', (.80, .42, .04), .4)
    for i, (y, m) in enumerate(((-.062, amber), (.062, silver))):
        x = -.118
        parts.append(K.move(K.revolve(f'key_{i}', [(0, -.004), (.0085, -.004), (.0085, .0030), (.0070, .0040), (0, .0040)], m, 24),
                            (x, y, top(x, y, .84)+.002), (0, -35, 0)))
    red = K.material('grill_tray_sticker', (.62, .06, .05), .5)
    parts.append(K.box('sticker', (front-.0009, -.026, .040), (front-.0002, .026, .092), red))
    for s in (-1, 1):
        parts.append(K.sweep(f'grip_{s}', K.smooth([(.045, s*(W/2+.0004), .118), (.045, s*(W/2+.013), .116),
                (0, s*(W/2+.015), .104), (-.045, s*(W/2+.013), .116),
                (-.045, s*(W/2+.0004), .118)], 4), K.circle(.0050, 8), black, (0, 0, 1)))
    return parts+[lid, button], {'lid': K.hinged(lid, (hx, 0, hz), (0., 1.58), 0., (0., 1., 0.)),
                  'button': dict(joint='slide', axis=[0., 0., -1.], limits=[0., press], q0=0.)}


# ---- the white desk of TRI on 12 October 2023, at noon (the room of maple_kitchen_tri_bench)

@K.model
def grill_spray_bottle(r=.0245, top=.189):
    """The bottle of counter_label_spray (49 x 189 mm: green below, pale label, violet collar) with its spray head bare: a white ring of 28 mm, on which the cap stands, and a narrow nozzle above it."""
    dark, green, label, violet, white = (K.material('spray_ink', (.045, .05, .16), .3),
            K.material('spray_moss', (.30, .36, .12), .35), K.material('spray_grey', (.42, .46, .50), .45),
                                         K.material('spray_violet', (.16, .15, .62), .35), K.material('spray_cap', (.84, .85, .86), .35))
    line = [(0, .0002), (r-.002, .0002), (r, .0022), (r, .034), (r, .124), (r+.0012, .1245), (r+.0012, .1355), (r-.001, .1385), (.0146, .1388)]
    line += [(.0140, z) for z in (.1392, .143, .147, .151, .1548)]+[(.0133, .1560), (.0100, .1561), (.0095, .1566),
            (.0092, .172), (.0086, .1722), (.0080, top-.001), (.0070, top), (0, top)]
    s = K.revolve('spray', line, dark, 56)
    for mat, lo, hi in ((green, .0022, .034), (label, .034, .1242), (violet, .1242, .1389), (white, .1389, 1.)):
        K.paint(s, mat, lambda c, n: lo < c.z < hi)
    return [s]


@K.model
def spray_cap(r=.0122, height=.0420, wall=.0012, opacity=.10):
    """Clear plastic cap to it, open below, stands on z = 0. Points every 4 mm on the outside, where the jaws hold it."""
    clear = K.material('grill_tray_clear', (.90, .92, .93), .12, clear=1-opacity)
    at = lambda z: r-.0005*z/height
    zs = [.0008+k*(height-.0028)/10 for k in range(11)]
    line = [(r-wall, 0), (r-.0004, 0)]+[(at(z), z) for z in zs]+[(r-.0016, height-.0004), (r-.0030, height), (0, height),
            (0, height-wall), (r-.0034, height-wall), (at(height)-wall, height-.0026)]
    return [K.revolve('cap', line+[(at(z)-wall, z) for z in reversed(zs[1:-1:2])], clear, 40)]


@K.model
def snack_bowl(r=.085, bag=True):
    """Paper bowl with blue zigzags, 170 mm wide, a blue bag of crackers lying in it. Stands on z = 0."""
    from models.motions import _zigzag as zigzag
    zig = K.material('paper_zigzag', rough=.7, image=zigzag(K.TEX/'zigzag.png'))
    rim = K.revolve('bowl', [(0, .0003), (r-.028, .0003), (r, .0360), (r-.0006, .0374), (r-.0290, .0022), (0, .0022)], zig, 64)
    uv = rim.data.uv_layers.active.data
    for f in rim.data.polygons:
        for i in f.loop_indices:
            uv[i].uv = uv[i].uv[0]*4, uv[i].uv[1]
    if not bag:
        return [rim]
    blue, pale = K.material('grill_tray_bag_blue', (.02, .14, .55), .3), K.material('grill_tray_bag_pale', (.72, .74, .75), .3)
    brown = K.material('grill_tray_cracker', (.45, .20, .05), .7)
    sheet = K.box('bag', (-.062, -.052, 0), (.075, .052, .020), pale, .008, 3)
    K.paint(sheet, blue, lambda c, n: c.x > .030 or c.x < -.050)
    food = K.move(K.extrude('food', K.oval(0, 0, .030, .026, .026, 2.2, 32), .0202, .0225, brown), (-.012, .004, 0))
    return [rim, K.move(sheet, (0, 0, .0250), (3, 8, 0)), K.move(food, (0, 0, .0250), (3, 8, 0))]


@K.model
def paper_plates(r=.125, bag=True):
    """Two white paper plates in each other with a red bag of chips on them. Stands on z = 0."""
    white, red = K.material('grill_tray_plate', (.89, .89, .87), .55), K.material('grill_tray_chips_red', (.62, .05, .015), .25)
    dark = K.material('grill_tray_chips_dark', (.16, .02, .02), .3)
    parts = [K.revolve('plates', [(0, 0), (r*.68, 0), (r*.74, .003), (r-.003, .018), (r, .0185), (r-.0005, .0225),
                                  (r-.004, .0225), (r*.73, .0065), (r*.67, .0045), (0, .0045)], white, 72)]
    if bag:
        ring = lambda k, z: [(a*k, b*(.6+.4*k), z) for a, b in K.rounded_rect((-.078, -.055), (.078, .055), .010, 4)]
        pack = K.loft('chips', [ring(.80, 0), ring(1., .010), ring(1.02, .018), ring(.94, .030), ring(.60, .040)], red)
        K.paint(pack, dark, lambda c, n: abs(c.x) > .066)
        parts.append(K.move(pack, (.025, .010, .0230), (0, 0, 35)))
    return parts


@K.model
def brown_open_carton(size=(.260, .100, .050), flap=.170):
    """Brown carton, open, a black cable in it; its lid is turned back over the long side at +y. Stands on z = 0."""
    brown, inside = K.material('carton_brown', (.40, .27, .15), .75), K.material('grill_tray_carton_in', (.52, .38, .22), .8)
    black = K.material('grill_tray_cable', (.02, .02, .022), .4)
    a, b, h = size[0]/2, size[1]/2, size[2]
    tub = K.box('carton', (-a, -b, .0003), (a, b, h), brown)
    K.cut(tub, K.box('room', (-a+.003, -b+.003, .0033), (a-.003, b-.003, h+.1), inside))
    lid = K.move(K.box('flap', (-a+.004, 0, -.0015), (a-.004, flap, .0015), inside, .0006, 1), (0, b+.0022, h-.0010), (58, 0, 0))
    ring = lambda q, w, z: K.sweep('cable', [(q*np.cos(t), w*np.sin(t), z) for t in np.linspace(0, 2*np.pi*.96, 26)], K.circle(.0030, 8), black)
    return [tub, lid, K.move(ring(.050, .035, .0080), (-.055, 0, 0)), K.move(ring(.045, .032, .0145), (.050, .004, 0)),
            K.box('plug', (.075, -.035, .0036), (.115, -.012, .022), black, .003, 1)]


@K.model
def white_long_table(things=(), bag=(.225, -.055, 20)):
    """The long white table of TRI's grey meeting room from its rounded end; it runs away from the arm along +x. x, y are the robot's, z = 0 the table's top. `things`: small things as in grey_corner_room;
    bag: place and turn of a crumpled clear bag."""
    from models.motions import _items
    from models.meeting_laptop import _heap, grey_corner_room
    room = getattr(grey_corner_room, '__wrapped__', grey_corner_room)(turn=0.)
    room = [K.move(p, (0, .80, 0)) for p in room if not p.name.startswith(('table', 'pillar', 'c2', 'c3'))]
    edge = [(.510, .640), (.360, .612), (.262, .552), (.190, .430), (.127, .193), (.127, .034), (.160, -.122),
            (.211, -.234), (.294, -.340), (.437, -.440), (.660, -.455), (.880, -.462)]
    line = [(p[0], p[1]) for p in K.smooth([(x, y, 0) for x, y in edge], 4)]
    parts = [K.extrude('table', [*line, (2.45, -.530), (4.10, -.610), (4.30, -.40), (4.30, .45), (4.10, .625)], -.030, 0,
                       K.material('table_white', (.86, .86, .85), .28), .004, 2),
             K.box('foot', (1.0, -.10, -.7398), (1.5, .30, -.0302), K.material('leg_dark', (.10, .10, .11), .5), .01, 2)]
    x, y, yaw = bag
    parts.append(K.move(_heap('bag', .060, .045, .032, K.material('grill_tray_bag_clear', (.74, .77, .78), .35), 7), (x, y, 0), (0, 0, yaw)))
    return parts+_items(things)+room


@K.model
def grey_tissue_box(size=.110, height=.123):
    """Grey box of paper tissues, one sheet standing out of it. Stands on z = 0."""
    grey, foil = K.material('tissue_grey', (.36, .355, .34), .55), K.material('tissue_foil', (.62, .62, .60), .3, .4)
    white = K.material('grill_tray_paper', (.92, .92, .90), .8)
    a = size/2
    sheet = K.loft('sheet', [[(x*k, y*k*.6, z) for x, y in K.circle(.026, 20)] for k, z in ((1., height+.0004),
            (.75, height+.020), (.85, height+.045), (.30, height+.062))], white)
    return [K.box('box', (-a, -a, .0003), (a, a, height), grey, .0015, 1),
            K.extrude('rim', K.oval(0, 0, .036, .036, .036, 2, 40), height+.0001, height+.0003, foil), sheet]


# ---- the white kitchen table of TRI's flat on 11 January 2024, in the afternoon

@K.model
def grill_glass_kettle(open_to=1.06):
    """Electric kettle of glass, 213 mm high, 160 wide: black foot, steel band, black collar with a beak to -x and a long black handle to +x. Its flat black lid turns up about an axis inside the collar,
    33 mm from the middle on the handle's side: joint 'lid', 0 shut, positive opens. z = 0 the table."""
    glass, steel, black = K.material('grill_tray_kettle_glass', (.88, .90, .89), .08, clear=.95), K.material('office_oven_kettle_steel', (.60, .61, .62), .26, .9), K.material('grill_tray_kettle_black', (.030, .030, .033), .42)
    silver = K.material('grill_tray_kettle_button', (.70, .70, .69), .35, .6)
    outer = [(.0790, .0322), (.0806, .045), (.0808, .060), (.0800, .090), (.0768, .120), (.0720, .150), (.0700, .1575)]
    parts = [K.revolve('foot', [(0, 0), (.0780, 0), (.0800, .002), (.0806, .0318), (0, .0318)], black, 72),
             K.revolve('glass', [(0, .0322)]+outer+[(r-.0028, z) for r, z in reversed(outer[1:])]+[(.0750, .0360), (0, .0360)], glass, 72),
             K.revolve('band', [(.0702, .1578), (.0712, .1600), (.0640, .1868), (.0600, .1868), (.0660, .1578)], steel, 72)]
    collar = K.revolve('collar', [(.0600, .1871), (.0640, .1871), (.0632, .1950), (.0602, .2085), (.0590, .2095), (.0480, .2095), (.0474, .2088), (.0474, .1871)], black, 72)
    beak = K.loft('beak', [[(x, y, z) for x, y in [(-.0560, -w), (-.0560, w), (-q, .0040), (-q, -.0040)]] for z, w, q in ((.1890, .0120, .0640), (.2000, .0200, .0790), (.2078, .0230, .0860))], black)
    out = [(.0560, .2070), (.0850, .2050), (.1060, .1970), (.1210, .1820), (.1270, .1650), (.1240, .1400), (.1130, .1060), (.0980, .0760), (.0840, .0550),
           (.0820, .0700), (.0920, .0930), (.1030, .1240), (.1065, .1480), (.1020, .1660), (.0900, .1770), (.0720, .1830), (.0600, .1890)]
    grip = K.extrude('handle', out, -.0130, .0130, black, .004, 3, axes='xzy')
    back = K.extrude('back', [(.0400, -.0240), (.0400, .0240), (.0520, .0100), (.0520, -.0100)], .1900, .2090, black)
    parts += [K.join(K.join(collar, beak), back), grip]
    # the lid: a flat disc, cut off straight behind its axis; a round silver button in its middle
    lid = K.revolve('lid', [(0, -.0060), (.0410, -.0060), (.0424, -.0050), (.0436, .0020), (.0432, .0042), (.0400, .0052), (.0320, .0056), (.0240, .0058), (.0160, .0059), (0, .0059)], black, 72)
    K.cut(lid, K.box('c', (.0355, -.1, -.1), (.2, .1, .1), black))
    K.join(lid, K.revolve('button', [(0, .0050), (.0105, .0050), (.0105, .0068), (.0095, .0072), (0, .0072)], silver, 32))
    K.join(lid, K.box('latch', (-.0465, -.0050, -.0040), (-.0420, .0050, .0010), black, .0008, 1))
    K.move(lid, (-.0330, 0, 0))
    return parts+[lid], {'lid': K.hinged(lid, (.0330, 0, .2070), (0., open_to), 0., (0., 1., 0.))}


@K.model
def white_corner_kitchen(ground=-.76):
    """A white table against a beige wall, a white microwave on it, a kitchen with a window beyond. z = 0 the table's top, the origin its middle: x along the wall to the microwave's side, the wall lies at y = -.405."""
    white, wall, floor = K.material('grill_tray_table_white', (.88, .87, .83), .38), K.material('grill_tray_wall_beige', (.66, .62, .50), .85), K.material('grill_tray_floor_brown', (.30, .20, .14), .7)
    mw, glass, dark = K.material('cereal_mw_white', (.91, .91, .89), .28), K.material('cereal_mw_glass', (.24, .26, .28), .15), K.material('cereal_mw_dark', (.14, .15, .16), .35)
    lack, wood, black = K.material('grill_tray_kitchen_white', (.86, .85, .81), .4), K.material('grill_tray_frame', (.16, .10, .06), .5), K.material('grill_tray_black', (.03, .03, .032), .4)
    parts = [K.extrude('table', K.rounded_rect((-.5835, -.403), (.5835, .403), .080, 8), -.028, 0, white, .003, 2)]
    parts += [K.revolve(f'leg_{i}', [(0, ground+.0003), (.018, ground+.0003), (.018, -.0283), (0, -.0283)], dark, 20) for i in range(4)]
    for p, (x, y) in zip(parts[1:], ((-.5, -.33), (.5, -.33), (-.5, .33), (.5, .33))):
        K.move(p, (x, y, 0))
    x0, x1, y0, y1, h = -.010, .504, -.335, -.005, .294                 # the microwave
    parts += K.cut_up([K.box('microwave', (x0, y0, .008), (x1, y1, h), mw, .006, 2)])
    parts += [K.box('mw_foot', (x0+.03, y0+.03, .0003), (x1-.03, y1-.03, .0078), dark), K.box('mw_door', (x0+.125, y1+.0002, .020), (x1-.006, y1+.018, h-.012), mw, .004, 2), K.box('mw_glass', (x0+.165, y1+.0182, .060), (x1-.060, y1+.0200, h-.058), glass),
              K.box('mw_panel', (x0+.004, y1+.0002, .020), (x0+.122, y1+.014, h-.012), mw, .003, 1), K.box('mw_display', (x0+.018, y1+.0142, h-.062), (x0+.108, y1+.0156, h-.028), dark)]
    parts += [K.box(f'mw_key_{i}{j}', (x0+.024+.028*i, y1+.0142, .075+.020*j), (x0+.044+.028*i, y1+.0152, .088+.020*j), K.material('grill_tray_key', (.62, .62, .60), .5)) for i in range(3) for j in range(7)]
    # on the microwave: a black mug, a blue bottle of cleaner, an orange bag
    mug = K.revolve('mug', [(0, 0), (.030, 0), (.044, .018), (.048, .045), (.043, .088), (.0400, .088), (.044, .045), (.040, .020), (.028, .004), (0, .004)], black, 48)
    K.join(mug, K.sweep('ear', K.smooth([(-.043, 0, .076), (-.068, 0, .070), (-.070, 0, .040), (-.045, 0, .026)], 5), K.circle(.0045, 10), black))
    bottle = K.revolve('bottle', [(0, 0), (.030, 0), (.032, .003), (.032, .115), (.026, .130), (.012, .138), (.012, .160), (.006, .162), (.006, .185), (0, .185)], K.material('grill_tray_bottle', (.80, .84, .86), .3), 40)
    K.paint(bottle, K.material('grill_tray_label_blue', (.05, .32, .55), .5), lambda c, n: .012 < c.z < .100)
    K.paint(bottle, black, lambda c, n: c.z > .137)
    bag = K.loft('chips', [[(x, y, z) for x, y in ((-w, -d), (w, -d), (w, d), (-w, d))] for z, w, d in ((0, .050, .026), (.060, .052, .024), (.135, .050, .008), (.150, .050, .0015))], K.material('grill_tray_bag_orange', (.62, .26, .04), .35))
    K.paint(bag, K.material('grill_tray_bag_cream', (.80, .74, .62), .4), lambda c, n: .030 < c.z < .125 and abs(c.x) < .036)
    parts += [K.move(mug, (.105, -.090, h+.0003), (0, 0, 20)), K.move(bottle, (.079, -.246, h+.0003)), K.move(bag, (.373, -.120, h+.0003), (0, 0, 25))]
    # on the table: paper towel, a bag of popcorn, brown paper, a black pot with popcorn, two flakes, the desk lamp with its charging foot
    foil, corn = K.material('grill_tray_popcorn_bag', (.035, .032, .040), .25), K.material('grill_tray_corn', (.78, .58, .22), .6)
    pop = K.box('popcorn_bag', (-.085, -.055, .0003), (.085, .055, .020), foil, .008, 3)
    parts += [K.move(K.box('towel', (-.120, -.110, .0003), (.120, .110, .0020), K.material('grill_tray_paper', (.92, .92, .90), .8), .0005, 1), (-.156, .172, 0), (0, 0, 12)), K.move(pop, (-.232, -.022, 0), (0, 0, 18)),
              K.move(K.extrude('popcorn_print', K.oval(0, 0, .030, .022, .026, 2.2, 28), .0202, .0212, corn), (-.250, -.028, 0), (0, 0, 30)), K.move(K.box('brown_paper', (-.085, -.065, .0003), (.085, .065, .0060), K.material('grill_tray_kraft', (.42, .30, .20), .85), .001, 1), (-.053, .320, 0), (0, 0, -20)),
              K.move(K.revolve('pot', [(0, 0), (.072, 0), (.078, .005), (.088, .080), (.095, .083), (.095, .086), (.084, .086), (.080, .060), (0, .062)], black, 48), (.480, .230, .0003)),
              K.move(K.revolve('flake_0', [(0, 0), (.007, 0), (.009, .006), (.005, .012), (0, .013)], K.material('grill_tray_flake', (.90, .86, .70), .7), 10), (-.445, .020, .0003))]
    alu = K.material('grill_tray_lamp_alu', (.80, .81, .83), .3, .4)
    K.join(parts[-1], K.move(K.revolve('flake_1', [(0, 0), (.006, 0), (.008, .005), (.004, .011), (0, .012)], K.material('grill_tray_flake', (.90, .86, .70), .7), 10), (-.4505, .024, .0003)))
    foot = K.extrude('lamp_foot', K.rounded_rect((-.105, -.075), (.105, .075), .015, 5), .0003, .016, white, .003, 2)
    parts += [K.move(foot, (-.440, -.190, 0)), K.sweep('lamp_post', [(-.470, -.235, .0164), (-.487, -.215, .370)], [(-.020, -.005), (.020, -.005), (.020, .005), (-.020, .005)], alu, (0, 1, 0)),
              K.sweep('lamp_arm', [(-.487, -.208, .380), (-.329, -.067, .143)], [(-.020, -.005), (.020, -.005), (.020, .005), (-.020, .005)], alu, (0, 1, 0))]
    # the room
    parts += [K.box('wall', (-1.9, -.505, ground), (3.2, -.4052, 1.70), wall), K.box('floor', (-1.9, -.505, ground-.05), (3.2, 2.9, ground-.0003), floor), K.box('ceiling', (-1.9, -.505, 1.7002), (3.2, 2.9, 1.76), lack),
              K.box('wall_end', (3.2002, -.505, ground), (3.3, 2.9, 1.70), wall), K.box('wall_start', (-2.0, -.505, ground), (-1.9002, 2.9, 1.70), wall), K.box('wall_back', (-1.9, 2.9002, ground), (3.2, 3.0, 1.70), wall)]
    parts += [K.box('frame', (-.370, -.4050, .480), (-.004, -.385, 1.060), wood, .004, 1), K.box('mat', (-.335, -.3848, .515), (-.040, -.3838, 1.025), K.material('grill_tray_mat', (.38, .28, .22), .7)),
              K.box('print', (-.290, -.3836, .570), (-.085, -.3826, .970), K.material('grill_tray_print', (.45, .52, .62), .6)), K.box('tower', (-.215, -.3824, .620), (-.150, -.3816, .860), K.material('grill_tray_tower', (.40, .22, .14), .7)),
              K.box('outlet', (-.465, -.4050, .165), (-.390, -.3990, .285), lack, .002, 1), K.box('plug', (-.445, -.3988, .215), (-.415, -.3700, .245), black, .004, 1)]
    parts += [K.box('kitchen', (1.75, -.4050, ground+.0003), (2.35, 2.2, .130), lack, .003, 1), K.box('kitchen_top', (1.72, -.4050, .1302), (2.35, 2.2, .170), K.material('grill_tray_tiles', (.84, .82, .76), .3), .003, 1), K.box('kitchen_foot', (1.752, 2.2004, ground+.0003), (2.35, 2.8, .1), lack)]
    parts += [K.box(f'kitchen_door_{i}', (1.732, -.38+.52*i, ground+.12), (1.7498, .10+.52*i, -.080), lack, .004, 2) for i in range(5)]+[K.box(f'kitchen_drawer_{i}', (1.732, -.38+.52*i, -.060), (1.7498, .10+.52*i, .110), lack, .004, 2) for i in range(5)]
    parts += [K.box(f'kitchen_knob_{i}', (1.712, .04+.52*i, -.13), (1.7318, .06+.52*i, -.11), dark, .003, 1) for i in range(5)]
    parts += [K.box('window', (3.185, .10, .32), (3.1998, 1.7, 1.25), K.material('rolltop_window', (.70, .84, .92), .3, emit=2.5)), K.box('fridge', (-1.55, .25, ground+.0003), (-.95, .95, .95), lack, .01, 2),
              K.box('microbox', (2.0, .15, .1704), (2.22, .55, .34), K.material('shoebox_dark', (.05, .05, .055), .5), .006, 2)]
    lamp = K.material('cereal_mw_light', (1., .98, .94), .5, emit=14.)
    return parts+[K.box(f'light_{i}', (x, .5, 1.68), (x+.7, 1.3, 1.6998), lamp) for i, x in enumerate((-.6, .9))]
