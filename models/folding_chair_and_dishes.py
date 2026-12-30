"""Things of (DROID): the round white table with a red enamel mug, a deep red plate and a striped towel (REAL, 1 June 2023), a small steel pot whose lid has a knob (REAL, 17 May 2023),
and the dark counter with a dotted plate, a roll of yellow tape and a red mug (WEIRD, 7 December 2023)."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.kit import TEX, model


def _dense(line, step=.0045):
    """The same outline with a point at least every 4.5 mm, for what the jaws touch."""
    out = [line[0]]
    for a, b in zip(line, line[1:]):
        k = max(1, int(np.ceil(np.hypot(b[0]-a[0], b[1]-a[1])/step)))
        out += [(a[0]+(b[0]-a[0])*i/k, a[1]+(b[1]-a[1])*i/k) for i in range(1, k)]+[b]
    return out


@model
def folding_red_mug(r=.0445, body=.0415, wall=.0036, height=.0800, foot=.0385, rgb=(.62, .055, .035), dark=False):
    """Red enamel camping mug, 8.9 cm wide at its flared rim and 8 cm high, with a wide strap handle towards +x. Stands on z = 0. Points every 4.5 mm on both sides of the wall."""
    red = K.material('folding_chair_enamel_red', rgb, .16)
    q, h = body-wall, height
    line = [(0, .0014), (foot-.0060, .0014), (foot-.0040, 0), (foot-.0015, .0004), (foot, .0030), (body-.0008, .0140)]
    line += _dense([(body-.0008, .0140), (body, h-.0130), (body+.0006, h-.0070)])[1:]+[(r-.0004, h-.0036), (r, h-.0020), (r-.0008, h-.0004), (r-.0022, h), (r-.0040, h-.0008), (q+.0004, h-.0060)]
    line += _dense([(q+.0004, h-.0060), (q, h-.0120), (q-.0010, .0140)])[1:]+[(foot-.0050, .0062), (foot-.0090, .0050), (0, .0050)]
    mug = K.revolve('mug', line, red, 72)
    ear = K.smooth([(body-.0020, h-.0130), (body+.0130, h-.0105), (body+.0245, h-.0190), (body+.0265, h-.0360), (body+.0220, h-.0550), (body+.0110, h-.0665), (body-.0025, h-.0690)], 5)
    K.join(mug, K.sweep('ear', [(x, 0, z) for x, z in ear], K.rounded_rect((-.0075, -.0024), (.0075, .0024), .0020, 3), red, (0, 1, 0)))
    return [mug]


@model
def folding_deep_plate(r=.1335, height=.0320, rgb=(.66, .070, .025)):
    """Deep red dinner plate, 27 cm wide and 3 cm high, with a broad rim that rises outwards."""
    red = K.material('folding_chair_plate_red', rgb, .16)
    under = [tuple(p) for p in K.smooth([(.0790, .0004), (.0880, .0060), (.0970, .0150), (.1160, .0225), (r, height-.0030)], 5)]
    top = [tuple(p) for p in K.smooth([(r-.0016, height), (.1150, .0268), (.0950, .0192), (.0860, .0105), (.0760, .0070)], 5)]
    return [K.revolve('plate', [(0, .0020), (.070, .0020), (.0725, 0), (.0775, 0)]+under+[(r, height-.0014)]+top+[(.040, .0066), (0, .0066)], red, 96)]


@model
def white_towel(size=(.205, .150), low=.012, high=.030, back=.62, stripes=True):
    """White kitchen towel with two red stripes, folded, its upper half bunched up higher; a stiff lump, stands on z = 0. x along its long side, the high part towards +y."""
    white, red = K.material('white_towel', (.80, .80, .78), .95), K.material('folding_chair_stripe', (.62, .13, .12), .95)
    a, b = size[0]/2, size[1]/2
    flat = K.extrude('flat', K.subdivide(K.rounded_rect((-a, -b), (a, b), .012, 4), .02), 0, low, white, .004, 2)
    m = b-2*b*back
    P = lambda s, z: [(x*s, m+(y-m)*s+.004*sin(40*x), z+.003*sin(55*x+30*y)*(z > low+.004)) for x, y in K.subdivide(K.rounded_rect((-a*.97, m), (a*.90, b*1.04), .018, 5), .012)]
    hump = K.loft('hump', [P(.99, low-.004), P(1., low+.45*(high-low)), P(.96, high-.006), P(.88, high-.0005)], white)
    stripes = [K.box(f's{i}', (x, m+.012, high-.006), (x+.008, b*.90, high+.0036), red, .001, 1) for i, x in enumerate((.010, .026) if stripes else ())]
    return [K.join(flat, hump), *stripes]


@model
def white_folding_chair(ground=-.85):
    """White folding chair with a dark wooden frame. Origin over the middle of its seat at z = 0, its back towards +y; the floor is at `ground`."""
    white, wood = K.material('folding_chair_chair_white', (.80, .80, .78), .5), K.material('folding_chair_chair_wood', (.17, .10, .06), .5)
    s = ground+.44
    parts = [K.box('seat', (-.20, -.20, s-.018), (.20, .19, s), white, .006, 2)]
    lean = lambda z: .20+(z-s)*.22
    back = K.box('back', (-.205, -.009, 0), (.205, .009, .30), white, .006, 2)
    parts.append(K.move(back, (0, lean(s+.14), s+.14), (-12.4, 0, 0)))
    for i, x in enumerate((-.226, .226)):
        parts += [K.sweep(f'post{i}', [(x, -.21, ground+.014), (x, .20, s-.01), (x, lean(ground+.90), ground+.90)], K.rounded_rect((-.011, -.017), (.011, .017), .004, 2), wood, (1, 0, 0)),
                  K.sweep(f'leg{i}', [(x*.90, .26, ground+.014), (x*.90, -.17, s-.022)], K.rounded_rect((-.010, -.015), (.010, .015), .004, 2), wood, (1, 0, 0))]
    return parts


@model
def low_pot(lip=.0499, body=.0462, height=.0371, wall=.0024):
    """Small low steel pot, 10 cm wide at its lip and 3.7 cm high, open: the lip widens like a funnel, the lid sits in it. Two bent wire handles at +-x. Stands on z = 0."""
    steel, wire = K.material('folding_chair_pot_steel', (.60, .60, .59), .24, .92), K.material('folding_chair_pot_wire', (.70, .70, .69), .2, .95)
    q, h = body-wall, height
    pot = K.revolve('pot', [(0, .0008), (body-.0060, .0008), (body-.0045, 0), (body-.0020, .0006), (body, .0030), (body, h*.5), (body, h-.0080), (body+.0008, h-.0052), (lip-.0006, h-.0024), (lip, h-.0012), (lip-.0005, h-.0002),
                            (lip-.0012, h), (lip-.0018, h-.0004), (q+.0022, h-.0040), (q+.0004, h-.0062), (q, h-.0085), (q, .0060), (q-.0030, .0028), (0, .0028)], steel, 72)
    for i, s in enumerate((1, -1)):
        x = s*(body-.0010)
        P = K.smooth([(x, -.0130, h-.0130), (x+s*.0100, -.0135, h-.0110), (x+s*.0200, -.0100, h-.0070), (x+s*.0200, .0100, h-.0070), (x+s*.0100, .0135, h-.0110), (x, .0130, h-.0130)], 4)
        K.join(pot, K.sweep(f'ear{i}', P, K.circle(.0015, 8), wire, (0, 0, 1)))
    return [pot]


@model
def folding_knob_lid(r=.0478, dome=.0098, knob=.0088, top=.0232):
    """Lid of the low pot: thin domed steel with a rolled edge, 9.6 cm wide, on it a steel knob 17.6 mm wide on a short neck. Lies on its edge on z = 0. Points every 3 mm on the side of the knob."""
    steel, bright = K.material('folding_chair_lid_steel', (.58, .58, .57), .16, .94), K.material('folding_chair_knob_steel', (.66, .66, .65), .12, .95)
    t = .0018
    up = lambda q: .0030+(dome-.0030)*(1-(q/(r-.003))**2)
    under = [(0, up(0)-t)]+[(q, up(q)-t) for q in np.linspace(.008, r-.0075, 8)]+[(r-.0040, .0006), (r-.0026, 0), (r-.0012, .0003), (r, .0014), (r-.0002, .0026), (r-.0016, .0034)]
    lid = K.revolve('lid', under+[(q, up(q)) for q in np.linspace(r-.0060, .0075, 9)]+[(0, up(0))], steel, 72)
    z = top-.0100
    side = [(knob, z+a) for a in (.0018, .0048, .0078)]
    K.join(lid, K.revolve('knob', [(0, dome-.0010), (.0052, dome-.0010), (.0046, z-.0004), (knob-.0014, z+.0002)]+side+[(knob-.0008, top-.0010), (knob-.0030, top), (0, top)], bright, 48))
    return [lid]


@model
def switchboard(size=(.215, .155, .028)):
    """Wooden board with coloured buttons and switches, a big red one in the middle. Fixed thing beside the tray."""
    wood, h = K.material('folding_chair_board', (.74, .62, .43), .6), size[2]
    c = lambda n, rgb: K.material(f'folding_chair_b_{n}', rgb, .35)
    x, y = size[0]/2, size[1]/2
    parts = [K.box('board', (-x, -y, 0), (x, y, h), wood, .003, 2)]
    for i, (u, v, r, t, n, rgb) in enumerate(((.0, .0, .023, .006, 'red', (.75, .10, .07)), (-.045, .035, .010, .012, 'green', (.05, .33, .22)), (-.075, .010, .009, .014, 'blue', (.05, .10, .33)), (.050, .045, .012, .010, 'dark', (.05, .05, .055)),
                                              (.075, -.010, .010, .012, 'yellow', (.62, .52, .15)), (.045, -.045, .012, .012, 'blue', (.05, .10, .33)), (-.030, -.050, .009, .010, 'red', (.75, .10, .07)))):
        parts.append(K.extrude(f'b{i}', [(u+a, v+b) for a, b in K.circle(r, 20)], h-.001, h+t, c(n, rgb)))
    return parts


def _bow(name, a, b, out, r=.0052, mat=None):
    """A bent bar from a to b (points on a front that looks towards -x); it stands `out` off."""
    a, b = np.array(a, float), np.array(b, float)
    u, o = (b-a)/np.linalg.norm(b-a), np.array([-1., 0, 0])*out
    return K.sweep(name, K.smooth([tuple(p) for p in (a, a+o*.8, a+o+u*.012, b+o-u*.012, b+o*.8, b)], 4), K.circle(r, 14), mat, up=(0, 1, 0) if abs(u[1]) < .5 else (0, 0, 1))


@model
def dark_kitchen(ground=-.90, h=1.75, depth=.640, low=.518, chair=(.12, .47)):
    """Kitchen row in an office (WEIRD): dark grey counter with a steel dishwasher under its left end, a steel sink with its tap further right, dark tiles, oak wall cupboards with steel bows,
    a whiteboard with a poster on the same wall left of the counter. Origin: the counter's front left corner at its top; x to the wall, the counter lies at y < 0. All is fixed."""
    from models.lab_tableware import cut_up
    from models.shoebox_and_jar import _oak, _slate
    oak, edge, dark = K.material('shoebox_oak', rough=.42, image=_oak(TEX/'shoebox_oak.jpg')), K.material('shoebox_oak_edge', (.62, .42, .22), .5), K.material('shoebox_inside', (.022, .021, .021), .5)
    tile, top = K.material('shoebox_slate', rough=.5, image=_slate(TEX/'shoebox_slate.jpg')), K.material('folding_chair_counter', (.060, .060, .062), .42)
    steel, chrome = K.material('shoebox_steel', (.62, .62, .60), .3, .8), K.material('shoebox_chrome', (.75, .75, .75), .15, .9)
    wall, board, paper, ink = K.material('folding_chair_concrete', (.42, .42, .40), .9), K.material('folding_chair_whiteboard', (.80, .82, .82), .3), K.material('folding_chair_poster', (.83, .83, .82), .7), K.material('folding_chair_ink', (.10, .10, .22), .7)
    blue, carpet, lamp = K.material('folding_chair_chair_blue', (.012, .10, .16), .8), K.material('folding_chair_carpet', (.10, .10, .10), .95), K.material('folding_chair_lamp', (1., .97, .92), .5, emit=9.)
    D, L = depth, -2.05
    sink = (.095, -1.475, .565, -.925)                    # x0, y0, x1, y1 of its rim
    c = K.box('counter', (0, L, -.040), (D-.0002, 0, 0), top, .002, 1)
    K.cut(c, K.box('hole', (sink[0]+.012, sink[1]+.012, -.1), (sink[2]-.012, sink[3]-.012, .1), top))
    basin = K.box('basin', (sink[0], sink[1], -.190), (sink[2], sink[3], .004), steel, .004, 2)
    K.cut(basin, K.box('hollow', (sink[0]+.026, sink[1]+.026, -.184), (sink[2]-.080, sink[3]-.026, .1), steel, .02, 3))
    for n, a, b in (('x', (-.1, -.1), (sink[0]+.0135, .1)), ('X', (sink[2]-.0135, -.1), (.1, .1)), ('y', (-.1, -.1), (.1, sink[1]+.0135)), ('Y', (-.1, sink[3]-.0135), (.1, .1))):
        lo = (sink[0]-.1 if n != 'X' else a[0], sink[1]-.1 if n != 'Y' else a[1], -.30)
        hi = (sink[2]+.1 if n != 'x' else b[0], sink[3]+.1 if n != 'y' else b[1], .0003)
        K.cut(basin, K.box('outer_'+n, lo, hi, steel))
    base = K.box('base', (.030, L, ground+.09), (D-.0002, -.0002, -.0402), oak)
    K.cut(base, K.box('room', (sink[0]-.02, sink[1]-.02, -.25), (sink[2]+.02, sink[3]+.02, .1), oak))
    K.cut(base, K.box('bay', (-.1, -.6902, ground), (.55, -.0350, -.02), oak))
    parts = [c, basin, K.box_uv(base, .8), K.box('plinth', (.080, L, ground+.0002), (D-.0002, -.0002, ground+.0898), dark), K.box('bay_back', (.075, -.6900, ground+.0902), (.549, -.0352, -.0403), dark),
             K.box('dish_door', (.004, -.6880, ground+.12), (.0745, -.0920, -.0520), steel, .004, 2)]
    parts.append(K.sweep('dish_bar', K.smooth([(.0035, -.655, -.095), (-.030, -.655, -.092), (-.046, -.60, -.092), (-.050, -.39, -.092), (-.046, -.18, -.092), (-.030, -.125, -.092), (.0035, -.125, -.095)], 6), K.circle(.0125, 18), steel, up=(0, 0, 1)))
    for i, (y0, y1) in enumerate(((-1.198, -.696), (-1.70, -1.202))):
        parts += [K.box_uv(K.box(f'drawer_{i}', (.011, y0, -.205), (.0298, y1, -.050), oak, .001, 1), .8), K.box_uv(K.box(f'low_door_{i}', (.011, y0, ground+.10), (.0298, y1, -.209), oak, .001, 1), .8),
                  _bow(f'low_bow_{i}', (.0112, y0+.06 if i == 0 else y1-.06, -.36), (.0112, y0+.06 if i == 0 else y1-.06, -.24), .030, mat=steel)]
    # wall cupboards
    x = D-.315
    body = K.box('cupboards', (x+.0192, L, low), (D-.0002, -.030, 1.28), edge)
    parts.append(body)
    ys = (-.030, -.362, -.725, -1.22, -1.71, L)
    for i, (y1, y0) in enumerate(zip(ys, ys[1:])):
        parts.append(K.box_uv(K.box(f'door_{i}', (x, y0+.0015, low), (x+.019, y1-.0015, 1.28), oak, .001, 1), .8))
        y = y0+.045 if i % 2 == 0 else y1-.045
        parts.append(_bow(f'bow_{i}', (x+.0002, y, low+.020), (x+.0002, y, low+.128), .030, mat=steel))
    # wall, tiles, whiteboard and poster
    parts += [K.box('wall', (D, -2.9, ground), (D+.06, 3.0, h), wall), K.box_uv(K.box('tiles', (D-.0060, L, .0003), (D-.0003, 0, low-.0003), tile), 1.), K.box('side', (-.10, L-.24, ground+.001), (D-.001, L-.002, h-.01), wall),
              K.box('board', (D-.030, .045, .012), (D-.0004, 2.40, 1.20), board, .003, 1), K.box('tray', (D-.085, .10, .0125), (D-.0304, 2.35, .024), chrome, .002, 1),
              K.box('poster', (D-.0318, .62, .10), (D-.0304, 1.45, 1.17), paper), K.box('title', (D-.0330, .66, 1.08), (D-.0320, 1.41, 1.14), ink)]
    for i, (y, z, w, t, rgb) in enumerate(((.70, .86, .20, .10, (.35, .36, .38)), (.98, .86, .30, .012, (.2, .2, .22)), (.98, .90, .34, .012, (.2, .2, .22)), (.98, .94, .28, .012, (.2, .2, .22)), (.70, .56, .13, .13, (.05, .25, .42)), (.86, .56, .10, .13, (.04, .04, .04)),
                                           (1.05, .56, .13, .13, (.05, .25, .42)), (1.21, .56, .10, .13, (.04, .04, .04)), (.70, .36, .13, .11, (.45, .25, .16)), (.86, .36, .10, .11, (.04, .04, .04)), (1.05, .36, .13, .11, (.45, .25, .16)), (1.21, .36, .10, .11, (.04, .04, .04)))):
        parts.append(K.box(f'print_{i}', (D-.0330, y, z), (D-.0320, y+w, z+t), K.material(f'folding_chair_print_{i}', rgb, .7)))
    parts += [K.box('note', (D-.0072, -1.24, .22), (D-.0062, -1.02, .36), paper), K.box('socket_a', (D-.0100, -.37, .20), (D-.0062, -.30, .30), steel, .001, 1), K.box('socket_b', (D-.0100, -.55, .20), (D-.0062, -.48, .30), steel, .001, 1)]
    # tap, small tap, sponge, soap; a mug and bowls in the sink
    parts += [K.sweep('tap', K.smooth([(.520, -1.215, .0045), (.520, -1.215, .13), (.505, -1.212, .185), (.455, -1.205, .205), (.385, -1.195, .185), (.350, -1.190, .140)], 6), K.circle(.0155, 18), chrome, up=(0, 1, 0)), K.move(K.revolve('tap_foot', [(0, .0042), (.029, .0042), (.025, .040), (0, .040)], chrome, 32), (.520, -1.215, 0)),
              K.sweep('lever', [(.520, -1.215, .150), (.560, -1.22, .230)], K.circle(.009, 12), chrome, up=(0, 1, 0)), K.move(K.revolve('side_knob', [(0, .0042), (.024, .0042), (.022, .060), (0, .062)], chrome, 28), (.525, -1.045, 0)),
              K.sweep('small_tap', K.smooth([(.525, -1.415, .0045), (.525, -1.415, .15), (.500, -1.41, .185), (.455, -1.40, .175)], 5), K.circle(.0055, 12), chrome, up=(0, 1, 0)),
              K.box('sponge', (.500, -1.375, .0044), (.560, -1.275, .030), K.material('shoebox_sponge', (.55, .52, .05), .9), .003, 1)]
    soap = K.revolve('soap', [(0, .0003), (.030, .0003), (.033, .008), (.033, .110), (.014, .135), (.010, .150), (.010, .172), (0, .172)], K.material('folding_chair_soap', (.62, .68, .68), .3), 28)
    parts.append(K.move(soap, (.555, -1.56, 0)))
    lime, white = K.material('folding_chair_lime', (.27, .55, .05), .4), K.material('folding_chair_white_glaze', (.80, .80, .78), .2)
    bowl = lambda r, t: [(0, 0), (r*.5, 0), (r*.85, t*.4), (r, t), (r-.004, t), (r*.82, t*.45), (r*.48, .004), (0, .004)]
    parts += [K.move(K.revolve('bowl_a', bowl(.085, .065), lime, 40), (.26, -1.08, -.1830)), K.move(K.revolve('bowl_b', bowl(.080, .060), lime, 40), (.30, -1.30, -.1830)), K.move(K.revolve('sink_mug', [(0, 0), (.040, 0), (.041, .095), (.037, .095), (.036, .006), (0, .006)], white, 40), (.41, -1.17, -.1830))]
    # office chair left of the counter, room
    a, b = chair
    shell = K.loft('chair_back', [[(a+x_, b+y_*s, z) for x_, y_ in K.subdivide(K.rounded_rect((-.030, -.21), (.030, .21), .025, 4), .05)] for z, s in ((-.42, .86), (-.36, 1.), (-.16, .98), (-.09, .80), (-.075, .55))], blue)
    parts += [shell, K.box('chair_seat', (a-.40, b-.21, -.47), (a+.02, b+.21, -.425), blue, .02, 3), K.box('chair_leg', (a-.22, b-.03, ground+.0002), (a-.16, b+.03, -.4702), dark)]
    parts += [K.box('floor', (-2.4, -2.9, ground-.05), (D-.0002, 3.0, ground), carpet), K.box('wall_behind', (-2.46, -2.9, ground), (-2.4002, 3.0, h), wall), K.box('wall_right', (-2.4, -2.96, ground), (D, -2.9002, h), wall), K.box('wall_left', (-2.4, 3.0002, ground), (D, 3.06, h), wall),
              K.box('ceiling', (-2.46, -2.96, h+.0002), (D+.06, 3.06, h+.05), wall)]
    for i, (p, q) in enumerate(((-.75, -.7), (-.75, .9), (-1.7, .1))):
        parts.append(K.box(f'lamp_{i}', (p-.3, q-.3, h-.032), (p+.3, q+.3, h-.0002), lamp))
    return cut_up(parts)


@model
def dot_plate(r=.0715, height=.0300):
    """Small deep white plate, 14 cm wide and 3 cm high, with dark blue dots. Stands on z = 0."""
    white, blue = K.material('folding_chair_dot_white', (.80, .80, .79), .14), K.material('folding_chair_dot_blue', (.012, .014, .11), .16)
    under = _dense([(.0405, .0010), (.0480, .0065), (r-.0030, height-.0030)], .004)
    top = _dense([(r-.0020, height), (.0470, .0098), (.0400, .0058), (.0010, .0050)], .004)
    ob = K.revolve('plate', [(0, .0020), (.0350, .0020), (.0370, 0), (.0395, 0)]+under+[(r, height-.0014)]+top+[(0, .0050)], white, 96)
    dots = [(.052*cos(radians(a)), .052*sin(radians(a)), .0105) for a in (10, 75, 130, 200, 255, 315)]+[(.012, .006, .0100), (-.020, -.012, .0060)]
    K.paint(ob, blue, lambda c, n: any(np.hypot(c.x-x, c.y-y) < q for x, y, q in dots) and (n.z > .2 or c.z > .012))
    return [ob]


@model
def yellow_tape(r=.0240, core=.0130, height=.0220):
    """Small roll of yellow adhesive tape, 4.8 cm wide, on a white core. Lies on z = 0. Points every 4.5 mm."""
    yellow, white = K.material('folding_chair_tape_yellow', (.72, .62, .16), .35), K.material('folding_chair_tape_core', (.78, .77, .70), .6)
    side = lambda q, a, b: [(q, a+(b-a)*i/5) for i in range(6)]
    ob = K.revolve('tape', [(core, .0010)]+[(core+.0010, 0), (core+.0055, 0), (r-.0010, 0)]+side(r, .0010, height-.0010)+[(r-.0010, height), (core+.0055, height), (core+.0010, height)]+side(core, height-.0010, .0010), yellow, 40)
    K.paint(ob, white, lambda c, n: np.hypot(c.x, c.y) < core+.004)
    return [ob]


@model
def pen_cup(r=.0400, foot=.0320, height=.110):
    """Dark blue plastic cup full of pens and forks. Stands on z = 0."""
    blue = K.material('folding_chair_cup_blue', (.012, .012, .20), .3)
    parts = [K.revolve('cup', [(0, .0008), (foot-.003, .0008), (foot, 0), (foot+.001, .003), (r, height), (r-.0025, height), (foot-.002, .006), (0, .006)], blue, 48)]
    for i, (x, y, dx, dy, l, rgb) in enumerate(((.010, .006, 14, 4, .160, (.02, .02, .03)), (-.012, .010, -10, 9, .150, (.55, .55, .55)), (.002, -.014, 5, -13, .165, (.05, .05, .06)), (-.010, -.008, -12, -8, .150, (.45, .02, .02)), (.014, -.006, 15, -6, .155, (.03, .25, .12)))):
        parts.append(K.move(K.revolve(f'pen_{i}', [(0, 0), (.0045, 0), (.0045, l), (.002, l+.004), (0, l+.004)], K.material(f'folding_chair_pen_{i}', rgb, .4), 12), (x*.6, y*.6, .010), (-dy*.8, dx*.8, 0)))
    return parts
