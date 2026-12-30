"""Toast in a steel tray and a green turner."""
from math import atan2, cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.kit import model

FLOOR = .0030                                            # the tray's floor above the table
HANDLE, RISE = .300, 33.                                 # turner: from the tip of the blade to the end of the handle, along both; how steeply the handle rises


def _even(x, y, r, z, m=10):
    """Rounded rectangle with the same number of points whatever its size."""
    out = []
    for (cx, cy, a0), (ex, ey) in zip(((x/2-r, y/2-r, 0), (-x/2+r, y/2-r, 90), (-x/2+r, -y/2+r, 180), (x/2-r, -y/2+r, 270)), ((-1, 0), (0, -1), (1, 0), (0, 1))):
        arc = [(cx+r*cos(radians(a0+15*k)), cy+r*sin(radians(a0+15*k))) for k in range(7)]
        side = (x if ex else y)-2*r
        out += arc+[(arc[-1][0]+ex*side*k/m, arc[-1][1]+ey*side*k/m) for k in range(1, m)]
    return [(p, q, z) for p, q in out]


@model
def steel_tray(size=(.374, .274), high=.046):
    """Deep stainless steel serving tray with a flat rim. Origin on the table under its middle, long side along x."""
    steel = K.material('toast_steel', (.66, .67, .68), .22, .9)
    a, b = size
    c, d = a-.024, b-.024                                # inside of the wall at the top; it slopes by 5 mm
    outer = K.loft('tray', [_even(c-.018, d-.018, .030, 0), _even(c-.007, d-.007, .035, .004), _even(c+.004, d+.004, .040, high-.003), _even(a-.001, b-.001, .050, high-.003), _even(a, b, .050, high-.0015), _even(a-.001, b-.001, .050, high)], steel)
    inner = K.loft('hollow', [_even(c-.026, d-.026, .026, FLOOR), _even(c-.015, d-.015, .031, FLOOR+.0025), _even(c-.011, d-.011, .033, FLOOR+.007), _even(c-.001, d-.001, .038, high-.0015), _even(c+.002, d+.002, .040, high+.0005)], steel)
    return [K.cut(outer, inner)]


@model
def white_toast(seed=0, wide=(.106, .092), long=.100, h=.0145):
    """Slice of white bread: pale on the upper side, toasted brown on the lower; broader at its foot (towards -y). Origin in the middle of its under side."""
    pale, brown, crust = K.material('toast_pale', (.93, .80, .52), .9), K.material('toast_brown', (.42, .21, .07), .9), K.material('toast_crust', (.72, .44, .17), .85)
    rng = np.random.default_rng(seed)
    w = (wide[0]+wide[1])/4
    base = np.array([(p[0], p[1]) for p in _even(2*w, long, .012, 0, 8)])
    base[:, 0] *= 1+(wide[0]-wide[1])/(wide[0]+wide[1])*(-base[:, 1]/(long/2))
    t = np.arctan2(base[:, 1], base[:, 0])
    base = base*(1+.012*np.sin(3*t+rng.uniform(0, 6))+.010*np.sin(5*t+rng.uniform(0, 6)))[:, None]
    r = .0030                                            # the crust's edges are round
    rows = [(r, 0.), (r*.3, r*.3), (0, r), (0, h-r), (r*.3, h-r*.3), (r, h)]
    rings = [[(px*(1-i/w), py*(1-i/(long/2)), z) for px, py in base] for i, z in rows]
    faces = [[(px*s, py*s, z) for px, py in base] for s, z in ((.03, 0.), (.35, 0.), (.65, 0.))]
    top = [[(px*s, py*s, h) for px, py in base] for s in (.65, .35, .03)]
    ob = K.loft('toast', faces+rings+top, crust)
    K.paint(ob, brown, lambda c, m: m.z < -.8)
    return [K.paint(ob, pale, lambda c, m: m.z > .8)]


@model
def green_turner(grip=(.0140, .0110)):
    """Green kitchen turner: a thin leaf-shaped blade that lies on z = 0 with its tip at x = 0, and a handle that rises towards -x."""
    green = K.material('toast_green', (.05, .30, .20), .45)
    edge = [(0, .013), (.004, .020), (.016, .031), (.032, .040), (.048, .043), (.064, .038), (.080, .022), (.092, .009)]       # how far back, half the width there
    L = edge[-1][0]

    def thick(back):                                     # 1.0 mm at the tip, 2.4 mm from 22 mm on, 6 mm at the neck
        return .0010+.0014*min(1, back/.022)+.0036*max(0, min(1, (back-L*.72)/(L*.28)))
    bm = K.bmesh.new()
    rows = np.r_[0, .004, .010, .016, .024, .032, .040, .048, .056, .064, .072, .080, .086, L]
    half = np.interp(rows, *zip(*edge))
    cols = np.linspace(-1, 1, 9)
    lo = [[bm.verts.new((-r, c*k, 0)) for c in cols] for r, k in zip(rows, half)]
    hi = [[bm.verts.new((-r, c*(k-.0004), max(.0009, thick(r)*(1 if abs(c) < .99 else .6)))) for c in cols] for r, k in zip(rows, half)]
    m = len(cols)
    for i in range(len(rows)-1):
        for j in range(m-1):
            bm.faces.new((lo[i][j], lo[i+1][j], lo[i+1][j+1], lo[i][j+1])); bm.faces.new((hi[i][j], hi[i][j+1], hi[i+1][j+1], hi[i+1][j]))
        bm.faces.new((lo[i][0], hi[i][0], hi[i+1][0], lo[i+1][0])); bm.faces.new((lo[i][-1], lo[i+1][-1], hi[i+1][-1], hi[i][-1]))
    for j in range(m-1):
        bm.faces.new((lo[0][j], lo[0][j+1], hi[0][j+1], hi[0][j])); bm.faces.new((lo[-1][j], hi[-1][j], hi[-1][j+1], lo[-1][j+1]))
    ob = K._object('turner', bm, green)
    a, N = radians(RISE), HANDLE-L
    gx, gz = grip[0]/2, grip[1]/2
    s = np.r_[np.linspace(-.006, N-.050, 12), np.arange(N-.045, N+.0001, .005)]
    size = np.interp(s, [-.006, .02, N-.065, N-.050, N], [.62, .66, .74, 1, 1])
    rings = []
    for u, k in zip(s, size):
        o = np.array([-L+.008-u*cos(a), 0, .0032+u*sin(a)])
        up = np.array([sin(a), 0, cos(a)])
        rings.append([tuple(o+np.array([0, p, 0])+up*q) for p, q in ((gx*k, -gz*k*.6), (gx*k, gz*k*.6), (gx*k*.7, gz*k), (-gx*k*.7, gz*k), (-gx*k, gz*k*.6), (-gx*k, -gz*k*.6), (-gx*k*.7, -gz*k), (gx*k*.7, -gz*k))])
    return [K.join(ob, K.loft('handle', rings, green))]


@model
def toast_counter(size=(1.10, .56)):
    """Speckled light kitchen counter. Origin on its top."""
    stone, front = K.material('toast_stone', (.66, .63, .56), .45), K.material('toast_front', (.42, .40, .37), .5)
    x, y = size[0]/2, size[1]/2
    return [K.box('counter', (-x, -y, -.035), (x, y, 0), stone, .003, 2), K.box('front', (-x+.02, -y+.03, -.80), (x-.02, y-.02, -.0352), front)]


NECK, T, PITCH, PLAY = .04510/2, .04750/2, .00423, .00030   # GPI 48-400 finish: neck 45.1, over the thread 47.5, 6 turns an inch; play of lid against jar on each side


@model
def small_jar(body=.0490, high=.092, wall=.0022, base=.008, turns=1.1, first=.0020):
    """Small clear glass jar with a screw neck. z = 0 is its rim (where the lid comes to rest), it stands on z = -high."""
    from models.threads import ridge
    glass, r, n = K.material('toast_glass', (.93, .96, .95), .05, clear=.985), body/2, NECK-wall-.0006
    b = K.revolve('small_jar', [(0, -high+.0012), (r-.007, -high+.0012), (r-.0055, -high), (r-.0035, -high), (r, -high+.0045), (r, -.0180), (r-.0006, -.0166), (NECK, -.0154), (NECK, -.0006), (NECK-.0006, 0), (n+.0006, 0), (n, -.0006),
                              (n, -.0165), (r-wall, -.0205), (r-wall, -high+base+.005), (r-wall-.005, -high+base), (0, -high+base)], glass, 112)
    return [b, ridge('thread', NECK, T-NECK, .0024, PITCH, turns, 0., -first-.0012-PITCH*turns, glass)]


@model
def dropper_lid(outer=.0530, skirt=.0125, teat=.0222, stem=.0072, deep=.058, turns=1.1):
    """Its black lid with a tall black grip on top and a glass pipette below. z = 0 lies on the rim of the jar; the grip ends 47 mm above it."""
    from models.threads import ridge
    black, glass, R, r, g = K.material('toast_black', (.025, .025, .028), .22), K.material('toast_glass', (.93, .96, .95), .05, clear=.985), T+PLAY, outer/2, teat/2
    cap = K.revolve('toast_lid', [(R, -skirt), (r-.0006, -skirt), (r, -skirt+.0006), (r, .0010), (r-.0012, .0038), (r-.0050, .0072), (g+.0040, .0100), (g+.0006, .0116), (g, .0135), (g, .0440), (g-.0012, .0462), (g-.0040, .0470), (0, .0470),
                               (0, -.0040), (.0075, -.0040), (.0085, -.0030), (.0085, 0), (R, 0)], black, 112)
    s = stem/2
    pipe = K.revolve('pipette', [(0, -.0035), (s, -.0035), (s, -deep+.014), (.0018, -deep+.002), (.0016, -deep), (0, -deep)], glass, 32)
    return [cap, ridge('thread', R, -(T-NECK), .0024, PITCH, turns, 0., -skirt+.0016, black), pipe]


# laser printer with its top open (HP LaserJet M102 class, 365 x 247 x 190 mm) and its drum unit. Middle of the length at x = 0, the back towards +y. SEAT: where the axis of the drum ends up, seen from the middle of the printer's foot
SEAT = (0., .140)
PIN, SLOT, STUD, STUD_AT, SPAN, REACH = .0040, .0050, .0030, (-.036, .012), .1415, .1470     # end pins of the drum and their slots (radius), front studs, half length without and with the pins
TAB, TILT = (-.040, .016), 120.                           # root of the unit's handle, its direction from +y


TONER, RAIL = (-.0750, .1202), (.0030, .1465)             # the toner cartridge when it is home: middle of its underside; half width of its end rails and how far out they reach
GROOVE = [(TONER[0]+q, z) for q, z in ((.0060, .1950), (.0060, .1900), (.0042, .1870), (.0042, .1220), (-.0042, .1220), (-.0042, .1870), (-.0060, .1900), (-.0060, .1950))]


def _slot_arc(y, z, r, a0, a1, n=10):
    return [(y+r*cos(radians(a0+(a1-a0)*k/n)), z+r*sin(radians(a0+(a1-a0)*k/n))) for k in range(n+1)]


@model
def drum_printer(toner=False):
    """White laser printer, lid standing open, black inside; toner: with a groove for the toner cartridge in each side wall and a lid that shuts. In each black side wall a slot that starts at the back of the opening and slants down towards the front, and before it a wide pocket with a floor."""
    white, inner, black, grey, roll = K.material('toast_white', (.80, .80, .78), .45), K.material('toast_lid', (.62, .61, .57), .55), K.material('toast_case', (.030, .030, .032), .55), K.material('toast_grey', (.42, .42, .42), .5), K.material('toast_roll', (.10, .10, .11), .7)
    H, D, y0 = .190, SEAT[1], -.108 if toner else -.095    # rim; where the opening begins
    shell = K.box('toast_shell', (-.1825, -.120, 0), (.1825, .127, H), white, .006, 3)
    shell = K.cut(shell, K.box('hollow', (-.1498, y0, .078), (.1498, .102, H+.02), white))
    p = [shell, K.box('toast_foot', (-.1499, y0-.0001, .070), (.1499, .1021, .0785), black), K.box('toast_liner', (-.1500, .0990, .078), (.1500, .1022, H-.003), black), K.box('toast_liner', (-.1500, y0-.0002, .078), (.1500, y0+.0025, H-.003), black)]
    s, a, b = SLOT, (.034, D+.037), (0., D+.001)          # the slot: straight down from the rim to a, slanting down to b
    d = np.array(b)-a; d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])         # n points down and back
    low, up = np.array(a)+s*n+(s-s*n[0])/d[0]*d, np.array(a)-s*n-(s-s*n[0])/d[0]*d
    f = np.degrees(np.arctan2(n[1], n[0]))
    slot = [(a[0]+s+.0040, H+.006), (a[0]+s+.0030, H), (a[0]+s, H-.007), tuple(low)]+_slot_arc(*b, s, f, f-180, 14)+[tuple(up), (a[0]-s, H-.007), (a[0]-s-.0030, H), (a[0]-s-.0040, H+.006)]
    floor = D+STUD_AT[1]-STUD
    pocket = [(.003, H+.006), (-.058, H+.006), (-.058, floor), (-.017, floor), (-.012, floor+.005), (-.010, D+.010), (.003, H-.006)]
    for sx in (-1, 1):
        x0, x1 = sorted((sx*(SPAN+.0015), sx*.1499))
        wall = K.box('toast_side', (x0, y0-.0001, .078), (x1, .1021, H-.0004), black)
        c0, c1 = sorted((sx*.1300, sx*.1492))
        for o in (slot, pocket):
            wall = K.cut(wall, K.extrude('way', o, c0, c1, black, axes='yzx'))
        if toner:
            wall = K.cut(wall, K.extrude('way', GROOVE, c0, c1, black, axes='yzx'))
        p.append(wall)

        p.append(K.box('toast_hinge', (sx*.160-.006, .100, H-.002), (sx*.160+.006, .118, H+.030), black, .002, 2))
        p.append(K.extrude('toast_mark', [(-.004, 0), (.004, 0), (0, -.007)] if sx > 0 else [(-.004, 0), (.004, 0), (0, -.007)], H-.0002, H+.0004, white, axes='xyz'))
        p[-1] = K.move(p[-1], (sx*.156, a[0], 0), (0, 0, 90*sx))
    p += [K.move(K.revolve('toast_transfer', [(0, -.120), (.0060, -.120), (.0060, .120), (0, .120)], roll, 24), (.004, .002, .098), (0, 90, 0)), K.box('toast_rib', (-.142, .060, .078), (.142, .066, .125), black), K.box('toast_bar', (-.142, -.090, .078), (.142, -.070, .120), black)]
    if toner:
        # Recess the feed throat below the cartridge bay. The tray, guides
        # and rollers belong to the loose printer body.
        K.cut(shell, K.box('feed', (-.128, -.13, .029), (.128, -.095, .066), white))
        p += [K.box('feed roller', (-.126, -.102, .031), (.126, -.095, .064), roll),
              K.box('tray', (-.124, -.250, .029), (.124, -.101, .034), inner, .002, 2)]
        for side in (-1, 1):
            x = side*.116
            p.append(K.box('guide', (x-.004, -.246, .033), (x+.004, -.110, .047), white, .002, 2))
            for z in np.arange(.087, .146, .009):
                x = side*.1825
                p.append(K.box('vent', (x-.0006, .012, z), (x+.0006, .096, z+.0035), roll))
    else:
        p += [K.box('toast_panel', (-.178, -.085, H-.001), (-.154, .010, H+.0012), grey, .0005, 1), K.box('toast_paper_tray', (-.110, -.250, .030), (.110, -.110, .034), white, .001, 1)]
    lid = [K.box('toast_lid_plate', (-.165, 0, 0), (.165, .006, .200), inner, .002, 2)]+[K.box('toast_lid_rib', (x-.0015, -.014, .012), (x+.0015, .001, .185), inner) for x in (-.150, -.095, -.045, .045, .095, .150)]+[K.box('toast_lid_box', (-.045, -.012, .040), (.045, .001, .150), grey, .001, 1), K.box('toast_lid_edge', (-.160, -.016, .004), (.160, .001, .016), inner, .001, 1)]
    if toner:                                             # drawn shut: length towards -y, the outside up
        top = K.box('lid', (-.1810, -.2290, 0), (.1810, .0050, .0070), white, .002, 2)
        for x in (-.120, -.060, .060, .120):
            K.join(top, K.box('toast_lid_rib', (x-.0015, -.2050, -.0110), (x+.0015, -.0250, .0010), inner))
        for x in (-.085, .085):
            K.join(top, K.box('toast_lid_foot', (x-.012, -.1950, -.0330), (x+.012, -.1800, .0010), inner, .001, 1))
        # The paper outlet and controls swing with the cover. Leave the
        # front lip where the fingers close it and the underside ribs intact.
        K.cut(top, K.box('well', (-.113, -.186, .003), (.113, -.047, .009), white, .002, 2))
        K.join(top, K.box('stop', (-.052, -.174, .002), (.052, -.114, .006), inner, .001, 2))
        K.join(top, K.box('outlet', (-.112, -.084, .002), (.112, -.048, .018), black, .001, 2))
        K.join(top, K.box('cowl', (-.114, -.081, .017), (.114, -.041, .022), white, .002, 2))
        for x in (-.091, -.045, 0, .045, .091):
            K.join(top, K.box('roller', (x-.006, -.086, .008), (x+.006, -.082, .016), grey, .001, 2))
        K.join(top, K.box('panel', (-.163, -.174, .006), (-.132, -.085, .008), grey, .0008, 2))
        for y, colour in [(-.15, white), (-.124, black), (-.101, K.material('ready', (.32,.78,.27)))]:
            button = K.extrude('button', K.circle(.007, 20), .0075, .009, colour)
            K.join(top, K.move(button, (-.1475, y, 0)))
        top.location = 0, .112, H+.0060
        return p+[top], dict(lid=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., radians(104)], q0=radians(104)))
    return p+[K.move(o, (0, .112, H+.006), (-14, 0, 0)) for o in lid]


@model
def black_toner():
    """Black toner cartridge as it lies in the printer: a long box, at each end an upright rail that goes down into the groove in the side wall, on top a flat handle. The origin is in the middle of its underside, the back towards +y."""
    black, dark, label = K.material('toast_toner_case', (.045, .045, .048), .38), K.material('toast_toner_end', (.028, .028, .030), .5), K.material('toast_toner_label', (.86, .86, .84), .7)
    w, h, L = .0160, .0390, .1395
    p = [K.extrude('toast_toner_box', [(-w, .004), (-w+.004, 0), (w-.006, 0), (w, .008), (w, h-.006), (w-.004, h), (-w+.004, h), (-w, h-.004)], -L+.004, L-.004, black, .0008, 1, axes='yzx')]
    for s in (-1, 1):
        x0, x1 = sorted((s*(L-.006), s*L))
        p.append(K.box('toast_toner_cap', (x0, -w-.0006, -.0003), (x1, w+.0006, h+.001), dark, .001, 1))
        x0, x1 = sorted((s*(L-.001), s*RAIL[1]))
        p.append(K.box('toast_toner_rail', (x0, -RAIL[0], .0055), (x1, RAIL[0], h-.004), dark, .0008, 1))
    p += [K.box('toast_toner_tab', (-.026, -.0028, h-.002), (.026, .0028, h+.0225), black, .001, 2), K.box('toast_toner_sign', (-.110, -.012, h-.0002), (-.045, .010, h+.0003), label)]
    return p


@model
def drum_unit(tilt=TILT):
    """Drum unit as it lies in the printer: green drum around the x axis, black body above and before it, a handle that rises to the front, at each end a round pin on the drum's axis and a thinner stud in front of it."""
    green, black, label, metal = K.material('toast_drum', (.02, .62, .16), .12), K.material('toast_unit', (.035, .035, .037), .42), K.material('toast_label', (.86, .86, .84), .7), K.material('toast_zinc', (.62, .63, .63), .35, .8)
    turn = lambda o, x=0., y=0., z=0.: K.move(o, (x, y, z), (0, 90, 0))
    p = [turn(K.revolve('toast_drum', [(0, -.1200), (.0115, -.1200), (.0120, -.1195), (.0120, .1195), (.0115, .1200), (0, .1200)], green, 48))]
    p.append(K.extrude('toast_body', [(.011, .0135), (.008, .0190), (-.030, .0220), (-.042, .0180), (-.042, .0020), (-.0150, -.0020), (-.0135, .0040), (-.0100, .0100), (-.0040, .0135)], -.1200, .1200, black, axes='yzx'))
    for s in (-1, 1):
        x0, x1 = sorted((s*.1195, s*SPAN))
        p.append(K.extrude('toast_end', [(.0130, 0), (.0115, .0140), (.0080, .0200), (-.0300, .0230), (-.0440, .0185), (-.0440, .0020), (-.0140, -.0100), (0, -.0130), (.0095, -.0090)], x0, x1, black, .0008, 2, axes='yzx'))
        for r, (y, z), m in ((PIN, (0, 0), label), (STUD, STUD_AT, black)):
            p.append(turn(K.revolve('toast_pin', [(0, -.001), (r, -.001), (r, REACH-SPAN-.0006), (r-.0006, REACH-SPAN), (0, REACH-SPAN)] if s > 0 else [(0, -(REACH-SPAN)), (r-.0006, -(REACH-SPAN)), (r, -(REACH-SPAN)+.0006), (r, .001), (0, .001)], m, 24), s*SPAN, y, z))
    tab = [K.box('toast_tab', (-.025, -.003, -.004), (.025, .003, .026), black, .0010, 2), K.box('toast_tab_label', (-.021, -.0033, .006), (.021, -.0028, .012), label), K.box('toast_tab_label', (-.021, -.0033, .015), (.021, -.0028, .021), label)]
    return p+[K.move(o, (0, *TAB), (tilt-90, 0, 0)) for o in tab]


# drip coffee machine with its round filter bucket swung out, and the black holder that goes into it. RING: what the holder's collar comes to rest on, height above the counter; KEY: where the notch in the rim is, seen from above
RING, KEY, BUCKET, COLLAR, VALVE = .2450, 40., (.0635, .0605, .0685), (.0620, .0590, .0340), (.0100, .0140, .0880)

LID, HOOP, RACK = (.0880, .2905), .0290, .1070         # hinge of the lid; height of the hoop's pins in the filter; height of the dish rack


def _loop(a, b, z, n=48):
    return [(a*cos(2*pi*k/n), b*sin(2*pi*k/n), z) for k in range(n)]


@model
def black_filter_holder():
    """Black filter holder: a round collar, below it a cone that ends in a narrow line, a round valve under that line but not in the middle, a small tab on the collar. z = 0 is the collar's lower edge, the tab points along +x."""
    black, ring = K.material('toast_holder', (.030, .030, .032), .22), K.material('toast_valve', (.05, .05, .052), .5)
    r, i, h = COLLAR
    outer = K.loft('toast_cone', [_loop(.0070, .0370, -.0720), _loop(.0080, .0380, -.0710), _loop(.0588, .0588, -.0020), _loop(.0592, .0592, 0), _loop(r-.0006, r-.0006, 0), _loop(r, r, .0006), _loop(r, r, h-.0006), _loop(r-.0006, r-.0006, h)], black)
    inner = K.loft('hollow', [_loop(.0056, .0356, -.0695), _loop(.0566, .0566, -.0020), _loop(i, i, .0010), _loop(i, i, h-.0006), _loop(i+.0006, i+.0006, h+.0004)], black)
    v, off, deep = VALVE
    stem = K.move(K.revolve('toast_valve_stem', [(0, -deep), (v-.0010, -deep), (v, -deep+.0010), (v, -.0690), (0, -.0690)], ring, 32), (0, -off, 0))
    return [K.cut(outer, inner), stem, K.box('toast_tab_key', (r-.0008, -.0040, .0110), (.0672, .0040, .0200), black, .0005, 1)]


@model
def coffee_machine():
    """Black drip coffee machine: hot plate, column at the back with its lid up, and the open round bucket in front of it. The bucket's axis is x = y = 0. Its floor has a hole beside the middle, its rim a notch."""
    black, dark, steel, inside, red = K.material('toast_machine', (.035, .035, .037), .30), K.material('toast_plate', (.06, .06, .062), .6), K.material('toast_strip', (.62, .62, .60), .35, .7), K.material('toast_bucket', (.028, .028, .030), .35), K.material('toast_switch', (.55, .06, .05), .4)
    b, l, o = BUCKET
    p = [K.revolve('toast_base', [(0, 0), (.076, 0), (.078, .002), (.078, .028), (.075, .031), (.0645, .031), (.0645, .0380), (.0640, .0385), (.0608, .0385), (.0603, .0380), (.0603, .031), (0, .031)], black, 96), K.revolve('toast_hotplate', [(0, .0300), (.0600, .0300), (.0600, .0335), (.0590, .0345), (0, .0345)], dark, 64)]
    p += [K.box('toast_column', (-.085, .080, 0), (.085, .200, .2800), black, .008, 3), K.box('toast_foot_piece', (-.060, .040, .001), (.060, .100, .028), black, .002, 1), K.box('toast_neck', (-.045, .0670, .175), (.045, .084, .258), black, .001, 1)]
    rim, floor = RING+.0170, RING-.0800
    cup = K.revolve('toast_cup', [(0, floor-.0030), (.054, floor-.0030), (o-.004, floor+.004), (o, floor+.014), (o, rim-.0008), (o-.0008, rim), (0, rim)], inside, 64)
    cup = K.cut(cup, K.revolve('up', [(0, RING), (b, RING), (b, rim-.0006), (b+.0006, rim+.0002), (b+.0006, rim+.004), (0, rim+.004)], inside, 64))
    cup = K.cut(cup, K.revolve('down', [(0, floor), (l-.012, floor), (l, floor+.012), (l, RING+.001), (0, RING+.001)], inside, 64))
    a = radians(KEY); v, off, _ = VALVE
    cup = K.cut(cup, K.move(K.revolve('hole', [(0, floor-.01), (v+.0025, floor-.01), (v+.0025, floor+.01), (0, floor+.01)], inside, 32), (off*sin(a), -off*cos(a), 0)))
    cup = K.cut(cup, K.move(K.box('notch', (b-.004, -.0053, RING+.0095), (o+.004, .0053, rim+.01), inside), (0, 0, 0), (0, 0, KEY)))
    p += [cup, K.box('toast_switch_box', (.030, .0795, .060), (.050, .0815, .075), red, .0005, 1)]
    band = K.cut(K.revolve('toast_band', [(0, .206), (o+.0010, .206), (o+.0010, .218), (0, .218)], steel, 96), K.revolve('in', [(0, .20), (o-.0002, .20), (o-.0002, .23), (0, .23)], steel, 96))
    band = K.cut(band, K.box('back', (-.1, .03, .19), (.1, .1, .23), steel))
    lid = K.revolve('lid', [(0, 0), (.0780, 0), (.0800, .0020), (.0800, .0090), (.0780, .0110), (.0300, .0130), (0, .0130)], black, 64)
    lid = K.move(lid, (0, -LID[0], -.0070))
    K.join(lid, K.box('toast_lid_arm', (-.022, -.0120, -.0050), (.022, .0060, .0050), black, .001, 1))
    lid.name, lid.location = 'lid', (0, LID[0], LID[1])
    p += [K.box(f'toast_lid_post_{q}', (q*.030-.006, LID[0]-.006, .275), (q*.030+.006, LID[0]+.008, LID[1]+.005), black, .001, 1) for q in (-1, 1)]
    return p+[band, lid], dict(lid=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., radians(102)], q0=radians(102)))


@model
def white_filter():
    """White permanent coffee filter: a ring with a flange that lies on the holder's collar, below it a cone of fine mesh between white ribs that ends in a narrow line along x, and a flat hoop across the ring to carry it, on two pins along x.
    z = 0 is level with the holder's z = 0 when it is home. Hoop angle 0: upright; 88 degrees either way: folded flat inside the ring."""
    white, net = K.material('toast_white', (.86, .85, .80), .45), K.material('toast_net', (.20, .16, .11), .6)
    h = COLLAR[2]
    outer = K.loft('toast_basket', [_loop(.0040, .0325, -.0660), _loop(.0048, .0335, -.0652), _loop(.0550, .0550, .0005), _loop(.0572, .0572, .0025), _loop(.0572, .0572, h+.0001), _loop(.0603, .0603, h+.0001), _loop(.0607, .0607, h+.0005), _loop(.0607, .0607, h+.0021), _loop(.0603, .0603, h+.0025)], white)
    outer = K.cut(outer, K.loft('hollow', [_loop(.0030, .0310, -.0640), _loop(.0534, .0534, .0010), _loop(.0550, .0550, .0030), _loop(.0550, .0550, h+.0030)], white))
    K.paint(outer, net, lambda c, n: -.0600 < c.z < -.0010 and abs((atan2(c.y, c.x)*8/(2*pi)) % 1-.5) < .37)
    K.move(outer, (0, 0, 0), (0, 0, 90))
    pins = [K.box(f'toast_boss_{q}', (min(q*.0515, q*.0560), -.0030, HOOP-.0045), (max(q*.0515, q*.0560), .0030, HOOP+.0030), white, .0004, 1) for q in (-1, 1)]
    out, inn = [(.0508*cos(pi*k/24), .0508*sin(pi*k/24)) for k in range(25)], [(.0428*cos(pi*k/24), .0428*sin(pi*k/24)) for k in range(24, -1, -1)]
    hoop = K.extrude('hoop', out+inn, -.0018, .0018, white, .0003, 1, axes='xzy')
    hoop.name, hoop.location = 'hoop', (0, 0, HOOP)
    return [outer, *pins, hoop], dict(hoop=dict(joint='hinge', axis=[1., 0., 0.], limits=[radians(-88), radians(88)], q0=0.))


@model
def glass_pot():
    """Glass pot of the coffee machine with its black lid and a black handle towards +x, on z = 0, 110 mm high."""
    glass, black = K.material('toast_pot_glass', (.95, .97, .97), .05, clear=.985), K.material('toast_pot_black', (.035, .035, .037), .35)
    wall = [(.0490, 0), (.0505, .0012), (.0570, .0150), (.0620, .0350), (.0620, .0480), (.0570, .0720), (.0480, .0900), (.0470, .0960)]
    body = K.revolve('toast_pot', [(0, 0)]+wall+[(.0448, .0960), (.0458, .0895), (.0548, .0712), (.0598, .0475), (.0598, .0355), (.0548, .0160), (.0490, .0030), (0, .0030)], glass, 64)
    lid = K.revolve('toast_pot_lid', [(0, .0950), (.0490, .0950), (.0500, .0960), (.0500, .1065), (.0485, .1100), (.0400, .1100), (.0340, .1070), (0, .1060)], black, 64)
    bar = K.extrude('toast_pot_handle', K.subdivide([(.0440, .0970), (.0440, .1090), (.0900, .1090), (.1010, .1005), (.1030, .0900), (.1010, .0300), (.0970, .0240), (.0910, .0240), (.0890, .0300), (.0900, .0880), (.0870, .0950), (.0820, .0970)], .005), -.0070, .0070, black, .0015, 2, axes='xzy')
    return [body, lid, bar]


@model
def black_dish_rack():
    """Black dish rack, 107 mm high, with a square opening in its top in which the white filter hangs by its flange."""
    black = K.material('toast_rack', (.045, .047, .052), .5)
    w, o, t = .0900, .0572, RACK
    top = K.cut(K.box('toast_rack_top', (-w, -w, t-.006), (w, w, t), black, .001, 1), K.box('o', (-o, -o, t-.02), (o, o, t+.01), black))
    return [top]+[K.box(f'toast_rack_leg_{i}{j}', (i*(w-.007)-.006, j*(w-.007)-.006, 0), (i*(w-.007)+.006, j*(w-.007)+.006, t-.005), black, .001, 1) for i in (-1, 1) for j in (-1, 1)]+[
        K.box(f'toast_rack_rail_{i}{k}', *(((i*(w-.004)-.003, -w+.005, z), (i*(w-.004)+.003, w-.005, z+.008)) if a else ((-w+.005, i*(w-.004)-.003, z), (w-.005, i*(w-.004)+.003, z+.008))), black, .001, 1) for i in (-1, 1) for a in (0, 1) for k, z in ((a, .012), (a+2, .055))]


@model
def pin_board():
    """The soft board of the crocheted star (models/computer_and_blender.py) with its middle at the origin: upper face z = .010. The table under it is part of it."""
    from models.computer_and_blender import soft_board
    return [K.move(o, (0, 0, .010)) for o in soft_board()]


@model
def metal_needle(shaft=.028, thick=.00065):
    """Hypodermic needle as pin_needle (tip at the origin, shaft along +x, 0.65 mm thick), its hub straight: 17.5 mm long, 5.2 mm wide, rim 7.2 mm."""
    hub, steel = K.material('toast_hub', (.40, .83, .78), .4), K.material('metal_needle', (.45, .45, .46), .25, .9)
    n = [(0, 0), (.0001, .0006), (thick/2, .0020)]+[(thick/2, .002+k*.005) for k in range(1, 6)]+[(thick/2, shaft+.002), (0, shaft+.002)]
    s = shaft; h = [(0, s), (.0014, s), (.0018, s+.0008), (.0020, s+.0030), (.0026, s+.0042), (.0026, s+.0155), (.0036, s+.0159), (.0036, s+.0175), (.0021, s+.0175), (.0019, s+.0070), (0, s+.0070)]
    return [K.move(K.revolve('shaft', n, steel, 8), rot=(0, 90, 0)), K.move(K.revolve('hub', h, hub, 24), rot=(0, 90, 0))]


def _block(name, lo, hi, mat, r=0.):
    return K.box(name, tuple(v/1000 for v in lo), tuple(v/1000 for v in hi), mat, r/1000, 2)


@model
def small_scanner():
    """Flatbed scanner of a small printer (after pegs_copier of the preparation): the glass (z 136 mm) lies 300 x 220 mm free in a frame that stands 2 mm over it; the lid turns up at the back; at the front there is a recess of 100 x 25 mm under its edge, 20 mm deep, for the fingers. Origin on the table under the glass's middle."""
    grey, white, glass = K.material('toast_frame', (.42, .43, .44), .5), K.material('toast_shell', (.90, .90, .91), .4), K.material('toast_platen', (.10, .12, .13), .12)
    dark, pad = K.material('toast_keys', (.12, .12, .13), .4), K.material('toast_pad', (.95, .95, .95), .8)
    parts = [_block('machine', (-225, -120, 0), (198, 149, 133), white, 4), _block('glass', (-150, -110, 133), (150, 110, 136), glass),
             _block('face', (-225, -145, 0), (198, -120, 118), white, 6), _block('face_left', (-225, -145, 118), (-50, -120, 133), white), _block('face_right', (50, -145, 118), (198, -120, 133), white),
             _block('front', (-225, -120, 133), (198, -110, 138), grey), _block('front_left', (-225, -145, 133), (-50, -120, 138), grey), _block('front_right', (50, -145, 133), (198, -120, 138), grey), _block('rear', (-225, 110, 133), (198, 149, 138), grey),
             _block('left', (-225, -110, 133), (-150, 110, 138), grey), _block('right', (150, -110, 133), (198, 110, 138), grey),
             _block('tray', (-110, -228, 0), (110, -145, 14), white, 2)]
    for y in range(-84, 85, 24):
        parts.append(K.move(K.revolve('button', [(0, 0), (.007, 0), (.007, .001), (0, .001)], dark, 20), (-.201, y/1000, .138)))
    lid = K.group('lid', [_block('lid', (-172, -268, 0), (177, 0, 13), white, 4), _block('foam', (-147, -241, -1.4), (147, -25, 0), pad, .5)])
    lid.location = (0, .133, .138)
    return parts+[lid], dict(lid=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0, 1.847], q0=0.))


@model
def scan_desk(front=-.234):
    """Pale desk whose front edge is at y = front; it ends at x = .35, the arm stands beside it."""
    m = K.material('toast_laminate', (.62, .62, .61), .5)
    return [_block("desk", (-620, front*1000, -32), (350, 560, 0), m, 1.5)]


# ---- timing gears of an aircraft engine (timing_gears), sizes in mm; z = 0 is the face of the gear case, x runs from the camshaft (-42) to the crankshaft (+42)
CAM, CRANK, MODULE = -42., 42., 2.                        # 56 and 28 teeth: 84 mm between the shafts
SPIGOT, DOWEL, PIN_AT = 12., 4., (0., 24.)                # radius of the camshaft's spigot and of its dowel, the dowel's place when the marks meet
STUDS = [(-114., 0.), (-66.6, 67.7), (-66.6, -67.7), (8., 60.4), (8., -60.4), (85.1, 13.9), (85.1, -13.9)]


def _gear(teeth, slack, tip=0.):
    """Outline of a spur gear, 20 degrees; a tooth in the middle of +x; slack = how much narrower than half the pitch a tooth is; tip = so much shorter teeth."""
    a = np.radians(20); rp = MODULE*teeth/2; rb = rp*np.cos(a); inv = lambda r: np.tan(np.arccos(min(1., rb/r)))-np.arccos(min(1., rb/r))
    half = lambda r: np.pi/2/teeth-slack/2/rp+inv(rp)-inv(max(r, rb))
    rr, ra = rp-1.3*MODULE, rp+MODULE-tip; one = [(rr, half(rb)+.15/rp), (max(rb, rr+.6), half(rb)), (rp, half(rp)), (ra, half(ra))]; out = []
    for k in range(teeth):
        c = 2*np.pi*k/teeth
        out += [(r*np.cos(c-h)*.001, r*np.sin(c-h)*.001) for r, h in one]+[(r*np.cos(c+h)*.001, r*np.sin(c+h)*.001) for r, h in one[::-1]]
    return out


def _pear(cam, crank, n=22):
    """Outline round both gears: a circle of radius cam about the camshaft, one of radius crank about the crankshaft, and the tangents."""
    t = np.arccos((cam-crank)/(CRANK-CAM)); a, b = np.linspace(t, 2*np.pi-t, 2*n), np.linspace(-t, t, n)
    return [((CAM+cam*np.cos(q))*.001, cam*np.sin(q)*.001) for q in a]+[((CRANK+crank*np.cos(q))*.001, crank*np.sin(q)*.001) for q in b]


def _hole(part, r, x, y, z0, z1, n=20):
    K.cut(part, K.move(K.extrude('hole', K.circle(r*.001, n), z0*.001, z1*.001, part.data.materials[0]), (x*.001, y*.001, 0)))


def _turning(name, parts):
    """Closed solids of several materials as one part that turns (kit.group keeps only one material)."""
    import bmesh, bpy
    bm, mats = bmesh.new(), []
    for ob in parts:
        m = ob.data.materials[0]; mats += [m]*(m not in mats); ob.data.transform(ob.matrix_world)
        for q in ob.data.polygons: q.material_index = mats.index(m)
        bm.from_mesh(ob.data); bpy.data.objects.remove(ob)
    out = K._object(name, bm, mats[0])
    for m in mats[1:]: out.data.materials.append(m)
    return out


def _dot(name, x, y, z, m, r=1.5):
    return K.move(K.extrude(name, K.circle(r*.001, 12), -.0003, .00015, m), (x*.001, y*.001, z*.001))


@model
def engine_front(face=120.):
    """Front of a small flat aircraft engine that stands with its gear case up: block, bearing, seven studs; crankshaft with its gear (28 teeth, square bore, two punch marks) and camshaft (flange, spigot, one dowel) turn."""
    paint, cast, steel, bright, dark = K.material('toast_engine', (.10, .12, .14), .5), K.material('toast_case', (.40, .41, .42), .55), K.material('toast_shaft', (.50, .50, .50), .35, .6), K.material('toast_gear', (.66, .66, .64), .35, .5), K.material('toast_mark', (.03, .03, .03), .8)
    f = face*.001
    parts = [_block('block', (-128, -92, 0), (104, 92, face-14), paint, 5), K.move(K.extrude('case', _pear(80, 52), -.016, 0, cast, .001, 1), (0, 0, f))]
    for i, (x, y) in enumerate(STUDS):
        parts.append(K.move(K.extrude(f'stud_{i}', K.circle(.0035, 14), -.004, .020, steel, .0012, 1), (x*.001, y*.001, f)))
    gear = K.extrude('crank_gear', _gear(28, .35, .2), .003, .015, bright, .0005, 1)
    K.cut(gear, K.move(K.box('bore', (-.0105, -.0105, -.01), (.0105, .0105, .03), bright), rot=(0, 0, 45)))
    a = 2*np.pi/28
    crank = [K.extrude('crank_end', K.circle(.0205, 28), .0005, .0036, steel), gear]
    K.move(gear, rot=(0, 0, 180/28))                      # a gap towards the camshaft
    for s in (-1, 1): crank.append(_dot(f'crank_mark_{s}', -23.*np.cos(a/2), s*23.*np.sin(a/2), 15, dark))
    for i in range(4): crank.append(_dot(f'crank_screw_{i}', 18.6*np.cos(np.pi/2*i), 18.6*np.sin(np.pi/2*i), 15.2, steel, 3))
    crank = _turning('crank', crank); crank.location = (CRANK*.001, 0, f)
    cam = [K.extrude('cam_flange', K.circle(.033, 28), .0005, .002, steel), K.extrude('spigot', K.circle(SPIGOT*.001, 24), .0018, .022, steel, .002, 1),
           K.move(K.extrude('dowel', K.circle(DOWEL*.001, 16), .0018, .020, bright, .002, 1), (PIN_AT[0]*.001, PIN_AT[1]*.001, 0))]
    cam = _turning('cam', cam); cam.location = (CAM*.001, 0, f)
    turn = dict(joint='hinge', axis=[0., 0., 1.], limits=[-30., 30.])
    return parts+[crank, cam], dict(crank=dict(turn, q0=0.), cam=dict(turn, q0=0.))


@model
def cam_gear():
    """Camshaft gear, 56 teeth of module 2, 116 mm across; origin in the middle of the hub's lower face; tooth with the punch mark towards +x; bore for the spigot, one hole for the dowel, one large hole in the web."""
    bright, dark = K.material('toast_gear', (.66, .66, .64), .35, .5), K.material('toast_mark', (.03, .03, .03), .8)
    g = K.extrude('rim', _gear(56, .35, .2), .001, .013, bright, .0005, 1)
    K.cut(g, K.extrude('web', K.circle(.046, 40), .009, .03, bright)); _hole(g, 30, 0, 0, -10, 40, 28); _hole(g, 6.5, 40*np.cos(2.5), 40*np.sin(2.5), -10, 40)
    h = K.extrude('hub', K.circle(.034, 32), 0, .021, bright, .001, 1)
    _hole(h, SPIGOT+.55, 0, 0, -10, 40, 24); _hole(h, DOWEL+.55, *PIN_AT, -10, 40, 16)
    marks = [_dot('cam_mark', 50.2, 0, 13, dark)]+[_dot(f'tapped_{i}', 24*np.cos(q), 24*np.sin(q), 21, dark, 2.) for i, q in enumerate(np.radians([0, 135, 180, 225, 270]))]
    return [g, h, *marks]


@model
def gear_cover():
    """Cover of the gear case, cast aluminium, origin on its lower face: rim with seven holes, walls, roof with the round opening over the crankshaft, a rib to hold it by."""
    cast = K.material('toast_cover', (.60, .61, .62), .5)
    rim = K.extrude('rim', _pear(80, 52), 0, .006, cast, .001, 1); K.cut(rim, K.extrude('in', _pear(63.5, 35), -.01, .02, cast))
    for x, y in STUDS: _hole(rim, 4.2, x, y, -10, 20, 16)
    wall = K.extrude('wall', _pear(67, 38.5), .004, .034, cast, .003, 2); K.cut(wall, K.extrude('in', _pear(63.5, 35), -.01, .030, cast)); _hole(wall, 21, CRANK, 0, -10, 60, 32)
    ring = K.move(K.extrude('ring', K.circle(.028, 32), .0335, .042, cast, .001, 1), (CRANK*.001, 0, 0)); _hole(ring, 21, CRANK, 0, -10, 60, 32)
    return [rim, wall, ring, _block('rib', (-55, -9, 32), (5, 9, 54), cast, 2), _block('rib_cross', (-62, -40, 32), (-48, 40, 40), cast, 2)]


@model
def gear_cap():
    """Black cap for the round opening of the cover, origin on the lower face of its flange."""
    black = K.material('toast_cap', (.045, .045, .05), .35)
    return [K.revolve('cap', [(0, -.007), (.0190, -.007), (.0204, -.0055), (.0204, 0), (.028, 0), (.028, .004), (.0215, .006), (.0200, .022), (.0165, .0255), (0, .0265)], black, 32)]


BEAR, WEB, LONG = 55., 25.4, 103.                         # the two bearings at x = +-55, thickness of their webs, half length of the case inside
OIL, AXIS = 4., 60.                                       # how far the oil hole is from the bearing's middle; height of the shaft over the bench


def _arc(r, a0, a1, n):
    return [(r*np.cos(np.radians(a))*.001, r*np.sin(np.radians(a))*.001) for a in np.linspace(a0, a1, n)]


def _pipe(name, r, x0, x1, m, n=28, y=0., z=0.):
    """Round rod along x."""
    return K.extrude(name, [(a+y*.001, b+z*.001) for a, b in K.circle(r*.001, n)], x0*.001, x1*.001, m, axes='yzx')


@model
def crankcase():
    """Lower half of a small crankcase, open at the top, 60 mm to its flange: two webs with half-round bearing seats (radius 26.35), each with an oil hole 4 mm off its middle towards the end wall, a notch for the shaft's nose, four studs."""
    cast, dark, steel = K.material('crankcase', (.44, .45, .46), .55), K.material('toast_oilhole', (.02, .02, .02), .9), K.material('toast_stud', (.55, .55, .56), .35, .5)
    a = _block('case', (-111, -50, 0), (111, 50, AXIS-3), cast, 2); K.cut(a, _block('in', (-LONG, -47, 10), (LONG, 47, 70), cast))
    f = _block('flange', (-116, -68, AXIS-10), (116, 68, AXIS), cast, 1); K.cut(f, _block('in2', (-LONG, -47, 40), (LONG, 47, 70), cast)); parts = [a, f]
    for p in (a, f): K.cut(p, _pipe('nose', 17, 90, 130, cast, 32, z=AXIS))
    for i, s in enumerate((-1, 1)):
        seat = [(.0475, 0), (.0475, -.0515), (-.0475, -.0515), (-.0475, 0)]+[(-y, z) for y, z in _arc(26.35, 0, -180, 33)]
        w = K.move(K.extrude(f'web_{i}', seat, (s*BEAR-WEB/2)*.001, (s*BEAR+WEB/2)*.001, cast, axes='yzx'), (0, 0, AXIS*.001))
        x = s*(BEAR+OIL); K.cut(w, K.move(K.extrude('oil', K.circle(.0027, 14), .024, .04, dark), (x*.001, 0, 0)))
        parts += [w, K.move(K.extrude(f'dark_{i}', K.circle(.0032, 14), .020, .0245, dark), (x*.001, 0, 0))]
    for i, (x, y) in enumerate([(-90, -59), (90, -59), (90, 59), (-90, 59)]):
        parts.append(K.move(K.extrude(f'stud_{i}', K.circle(.0035, 14), .052, .078, steel, .0012, 1), (x*.001, y*.001, 0)))
    return parts


@model
def bearing_half():
    """Half of a crankshaft bearing, open side up, origin on the shaft's axis: wall 4 mm, inside radius 22, a rim at both ends, one oil hole 4 mm off the middle towards +x."""
    m = K.material('toast_bearing', (.74, .73, .69), .3, .5)
    ring = lambda n, r, a, b: K.extrude(n, _arc(22, 180.4, 359.6, 33)+_arc(r, 359.6, 180.4, 33), a*.001, b*.001, m, axes='yzx')
    w = ring('wall', 26, -13.5, 13.5); K.cut(w, K.move(K.extrude('oil', K.circle(.0025, 14), -.03, -.01, m), (OIL*.001, 0, 0)))
    return [w, ring('rim_a', 33, -16, -13), ring('rim_b', 33, 13, 16)]


@model
def crankshaft():
    """Short crankshaft with one throw that hangs down, origin on its axis in the middle; two journals of 21.6 mm radius, longer nose towards +x."""
    m, d = K.material('toast_crank', (.60, .60, .60), .3, .6), K.material('toast_crank_dark', (.30, .30, .31), .5, .3)
    web = _arc(20, 0, 180, 11)+[(y, z-.017) for y, z in _arc(17, 190, 350, 13)]
    out = [_pipe('pin', 12, -25, 25, m, 24, z=-17)]
    for i, s in enumerate((-1, 1)):
        lo, hi = sorted((s*24, s*37.5)); out.append(K.extrude(f'web_{i}', web, lo*.001, hi*.001, d, .0008, 1, axes='yzx'))
        lo, hi = sorted((s*37, s*74)); out.append(_pipe(f'journal_{i}', 21.6, lo, hi, m, 40))
    return out+[_pipe('stub', 15, -88, -73, m), _pipe('nose', 15, 73, 146, m)]


@model
def crankcase_top():
    """Other half of the crankcase, closed above, origin in the middle of its flange's lower face: four holes, notch for the nose, two webs over the journals, a rib to hold it by."""
    cast = K.material('crankcase_top', (.52, .53, .55), .5)
    f = _block('flange', (-116, -68, 0), (116, 68, 8), cast, 1); K.cut(f, _block('in', (-LONG, -47, -10), (LONG, 47, 30), cast))
    for x in (-90, 90):
        for y in (-59, 59): _hole(f, 4.2, x, y, -10, 20, 16)
    h = _block('hood', (-111, -50, 6), (111, 50, 44), cast, 3); K.cut(h, _block('in2', (-LONG, -47, -10), (LONG, 47, 38), cast)); parts = [f, h]
    for p in (f, h): K.cut(p, _pipe('nose', 17, 90, 130, cast, 32))
    for i, s in enumerate((-1, 1)):
        seat = [(.0475, .0005), (.0475, .039), (-.0475, .039), (-.0475, .0005)]+[(y, z) for y, z in _arc(22.3, 178.5, 1.5, 33)]
        parts.append(K.extrude(f'web_{i}', seat, (s*BEAR-11)*.001, (s*BEAR+11)*.001, cast, axes='yzx'))
        parts.append(K.move(K.extrude(f'pad_{i}', K.circle(.027, 36), .043, .048, cast, .001, 1), (s*.068, 0, 0)))
    return parts+[_block('rib', (-30, -9, 42), (30, 9, 66), cast, 2)]
