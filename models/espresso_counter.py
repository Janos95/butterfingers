"""Espresso counter."""
from math import cos, pi, radians, sin

from models import kit as K


# ---- an espresso machine of 51 mm with three lugs (De'Longhi Dedica) and its filter holder ----
LUGS = (60., 180., 300.)                                 # of the holder, from its handle
PITCH, HALF, GAP = .050, 12.9, 15.35                     # mm a degree; half the width of a lug and of a gap, degrees: 16 and 19 mm on a radius of 35.5
SEAT, INTO = .200, 225.                                  # the free gasket's face above the counter; where the handle points as the lugs go in, degrees


def _arc(name, a0, a1, r0, r1, low, high, mat, step=5., cut=0.):
    """A piece of a ring from a0 to a1 (degrees), in mm; low and high are its under and upper side at an angle; cut: its upper outer edge is broken by so much."""
    n = max(1, round((a1-a0)/step))
    loops = []
    for i in range(n+1):
        d = a0+(a1-a0)*i/n
        a = radians(d)
        loops.append([(r*cos(a)/1e3, r*sin(a)/1e3, z/1e3) for r, z in ((r0, low(d)), (r1, low(d)), (r1, high(d)-cut),
                       (r1-cut, high(d)), (r0, high(d)))[:5 if cut else 3]+(() if cut else ((r0, high(d)),))])
    return K.loft(name, loops, mat)


@K.model
def espresso_filter_holder():
    """z = 0 is the rim that seals, the handle points along x. Lugs 4 mm high, their under side climbs like the ramps in the machine."""
    steel, black = K.material('espresso_chrome', (.78, .77, .75), .22, 1.), K.material('espresso_black', (.045, .045, .05), .42)
    coffee = K.material('espresso_coffee', (.20, .10, .055), .95)
    parts = [K.revolve('bowl', K.mm([(0, -9), (24.6, -9), (25.4, -8.2), (25.6, -1), (26.6, 0), (29.7, 0), (30.5, -.9),
            (30.5, -30), (29, -36), (22, -41), (12, -43), (0, -43)]), steel, 48),
             K.revolve('coffee', K.mm([(0, -9.5), (25., -9.5), (25., -7.4), (23, -6.8), (0, -6.6)]), coffee, 48)]
    for k, c in enumerate(LUGS):
        slope = lambda d, c=c: -8.5+PITCH*(d-c)
        def low(d, c=c):                                 # its leading edge is broken, as cast
            e = abs(d-c)-(HALF-1.8)
            return slope(d)+(max(0., e)*.45)
        parts.append(_arc(f'lug_{k}', c-HALF, c+HALF, 30.2, 35.5, low, lambda d: -4.5, steel, 4.3, 1.))
    neck = K.sweep('neck', [(.0285, 0, -.028), (.045, 0, -.028), (.056, 0, -.028)], K.circle(.0070, 20), steel, up=(0, 0, 1))
    rows = [(.052, 9.5, 9.5), (.055, 11.5, 11.), (.062, 12.4, 11.6), *[(.067+.005*i, 13., 12.) for i in range(18)],
            (.157, 12.6, 11.6), (.163, 11.4, 10.6), (.166, 9, 8.4)]
    loops = [[(x, a*abs(cos(t))**.8*(1 if cos(t) > 0 else -1)/1e3,
               -.028+b*abs(sin(t))**.8*(1 if sin(t) > 0 else -1)/1e3) for t in (2*pi*(i+.5)/20 for i in range(20))] for x, a, b in rows]
    parts += [neck, K.loft('handle', loops, black)]
    parts.append(K.revolve('cap', K.mm([(0, -1), (9.4, -1), (9.8, 0), (9.8, 2.6), (8.6, 3.4), (0, 3.4)]), steel, 32))
    K.move(parts[-1],
            (.1655, 0, -.028), (0, 90, 0))
    spout = K.box('spout', (-.019, -.0085, -.0520), (.019, .0085, -.0420), black, .003, 3)
    K.move(spout, rot=(0, 0, 90))
    parts.append(spout)
    for s in (-1, 1):
        parts.append(K.revolve(f'nozzle_{s}', K.mm([(3.4, -63), (5.6, -63), (6.2, -51), (0, -51), (0, -55), (3.4, -56)]), black, 24))
        K.move(parts[-1],
                (0, s*.0125, 0))
    return parts


@K.model
def espresso_machine(width=.149, front=-.070, back=.255, tall=.303):
    """Its front looks to -y, the axis of the holder is the z axis, the counter z = 0. The three gaps for the lugs open downward; the ramps behind them lead the lugs up against the gasket, a rubber ring on a spring."""
    steel, black = K.material('espresso_brushed', (.70, .69, .67), .34, .9), K.material('espresso_black', (.045, .045, .05), .42)
    dark = K.material('espresso_grey', (.16, .16, .165), .5)
    cast, rubber = K.material('espresso_cast', (.52, .52, .51), .45, .6), K.material('espresso_rubber', (.10, .10, .10), .8)
    chrome = K.material('espresso_chrome', (.78, .77, .75), .22, 1.)
    w, Z = width/2, 1e3*SEAT
    at = lambda r, a: (r*cos(radians(a)), r*sin(radians(a)))
    head = K.extrude('head', K.rounded_rect((-w, front), (w, back), .016, 6), SEAT-.007, tall, steel, .006, 3)
    head = K.cut(head, K.revolve('hole', K.mm([(0, Z-20), (44.6, Z-20), (44.6, Z+9), (0, Z+9)]), black, 72))
    parts = [head, K.extrude('column', K.rounded_rect((-w+.003, .062), (w-.003, back-.003), .012, 5), .010, SEAT-.0065, steel),
             K.extrude('foot', K.rounded_rect((-w, front-.022), (w, back), .022, 6), 0, .034, black, .003, 2),
             K.extrude('tray', K.rounded_rect((-w+.010, front-.012), (w-.010, .058), .014, 6), .0335, .046, black, .002, 2),
             K.extrude('grid', K.rounded_rect((-w+.016, front-.006), (w-.016, .052), .010, 6), .0455, .0480, chrome, .0008, 2),
             K.box('top', (-w+.018, front+.050, tall-.0005), (w-.018, back-.030, tall+.004), chrome, .002, 2)]
    for i in range(3):
        parts.append(K.revolve(f'button_{i}', K.mm([(0, -2), (8.5, -2), (8.5, 1.8), (7.6, 2.6), (0, 2.6)]), dark, 32))
        K.move(parts[-1],
                ((i-1)*.030, front, tall-.022), (90, 0, 0))
    ring = K.revolve('group', K.mm([(36.5, Z-14.2), (37.3, Z-15), (43.4, Z-15), (44.4, Z-14), (44.4, Z+8.5), (36.5, Z+8.5)]), cast, 48)
    roof = K.revolve('roof', K.mm([(32.3, Z+1), (36.8, Z+1), (36.8, Z+8.5), (32.3, Z+8.5)]), cast, 48)
    screen = K.revolve('screen', K.mm([(0, Z-.4), (22, Z-.4), (24.5, Z+.2), (24.5, Z+8.5), (0, Z+8.5)]), chrome, 48)
    parts += [ring, roof, screen]
    for k, c in enumerate(LUGS):
        m = INTO+c                                       # the middle of the gap
        def ramp(d, m=m):
            f = d-m
            return Z-10.+PITCH*f-max(0., GAP+3.-f)*.5     # its first 3 degrees are broken by 1.5 mm
        parts.append(_arc(f'ramp_{k}', m+GAP, m+74., 32., 36.8, lambda d: Z-15, ramp, cast))
        parts.append(_arc(f'stop_{k}', m+74.02, m+120-GAP, 32., 36.8, lambda d: Z-15, lambda d: Z+1.2, cast))
    gasket = K.revolve('gasket', K.mm([(25.2, Z), (31.6, Z), (31.6, Z+6), (25.2, Z+6)]), rubber, 24)
    wand = K.sweep('wand', K.smooth([(w-.004, front+.030, SEAT+.030), (w+.018, front+.026, SEAT+.026),
            (w+.024, front+.018, SEAT-.010),
            (w+.026, front+.004, SEAT-.085)], 6), K.circle(.0048, 12), chrome, up=(0, 1, 0))
    tip = K.sweep('tip', [(w+.0252, front+.010, SEAT-.045), (w+.0262, front+.003, SEAT-.090)], K.circle(.0085, 16), black, up=(0, 1, 0))
    parts += [wand, tip]
    for s in (-1, 1):                                    # the marks on the head: open and shut
        a = INTO if s < 0 else 270.
        x = max(-w+.016, min(w-.016, .070*cos(radians(a))*1.0))
        parts.append(K.box(f'mark_{s}', (x-.0035, front-.0006, SEAT-.004), (x+.0035, front+.001, SEAT+.006), black))
    return [*parts, gasket], dict(gasket=dict(joint='slide', axis=[0., 0., 1.], limits=[0., .0022], q0=0.))


@K.model
def espresso_counter(x0=-.75, x1=.55, y0=-.33, y1=.300, low=-.90, high=.62, glow=13.):
    """An oak worktop with a tiled wall behind it, and two neighbours."""
    oak, white = K.material('espresso_oak', (.62, .44, .27), .5), K.material('espresso_tile', (.86, .84, .80), .25)
    blue, grey = K.material('espresso_doors', (.35, .43, .50), .6), K.material('espresso_grout', (.55, .53, .50), .9)
    paint, lamp = K.material('espresso_paint', (.80, .80, .78), .85), K.material('espresso_lamp', (1., .93, .84), .8, emit=glow)
    parts = [K.box('lamp', (-1.0, -1.1, 1.535), (-.2, -.7, 1.548), lamp),
             K.box('lamp_2', (.3, -1.1, 1.535), (1.1, -.7, 1.548), lamp),
             K.box('ceiling', (-2.2, -2.4, 1.55), (2.2, y1+.05, 1.60), paint),
             K.box('back', (-2.2, -2.45, low), (2.2, -2.4, 1.55), paint),
             K.box('left', (-2.25, -2.4, low), (-2.2, y1+.05, 1.55), paint),
             K.box('right', (2.2, -2.4, low), (2.25, y1+.05, 1.55), paint),
             K.box('far', (-2.2, y1+.051, low), (2.2, y1+.10, 1.55), paint),
             K.box('top', (x0, y0, -.038), (x1, y1, 0), oak, .003, 2),
             K.box('doors', (x0, y0+.03, low), (x1, y1, -.0385), blue),
             K.box('wall', (x0, y1+.006, -.038), (x1, y1+.05, high), grey),
             K.box('floor', (-2.2, -2.4, low-.05), (2.2, y1+.05, low), K.material('espresso_floor', (.45, .42, .40), .7))]
    for j in range(6):
        for i in range(-1, 5):
            a, b = x0+.30*i+.15*(j % 2)+.002, x0+.30*(i+1)+.15*(j % 2)-.002
            a, b = max(a, x0), min(b, x1)
            if b-a > .01:
                parts.append(K.box(f'tile_{j}_{i}', (a, y1, .1*j+.002), (b, y1+.0065, .1*j+.098), white, .0012, 1))
    return parts


@K.model
def espresso_grinder():
    black, glass = K.material('espresso_black', (.045, .045, .05), .42), K.material('espresso_grey', (.16, .16, .165), .5)
    return [K.box('body', (-.048, -.07, 0), (.048, .07, .20), black, .006, 3), K.box('hopper', (-.042, -.055, .1995), (.042, .055, .245), glass, .006, 3)]


@K.model
def espresso_food_box():
    lid, body = K.material('espresso_brown', (.33, .17, .13), .5), K.material('espresso_cream', (.78, .76, .72), .4)
    return [K.box('body', (-.115, -.075, 0), (.115, .075, .115), body, .018, 4), K.box('lid', (-.125, -.083, .1145), (.125, .083, .135), lid, .008, 3)]
