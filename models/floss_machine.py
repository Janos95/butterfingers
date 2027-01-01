"""Floss machine.  HD-EPIC (CC BY-NC 4.0): P01-20240202-171220, candy floss machine."""
from math import cos, pi, radians, sin

from models import kit as K

# candy floss machine, metres above the counter
RIM, FACE, THICK, STEM, SLOT, PIN = .190, .193, .014, .030, .006, .0009       # housing's rim; disc's upper face when it sits; disc; stem below it; slot in the stem's end; radius of the cross pin
FOOT = FACE-THICK-STEM                                   # lower end of the stem when it sits


@K.model
def floss_machine(rods=0., pin=35.):
    """Red candy floss machine with its bowl, without the disc. Origin on the counter below the shaft. rods, pin: directions of the heater rods and of the cross pin in the shaft, degrees."""
    red, white = K.material('floss_red', (.62, .02, .13), .22, .25), K.material('floss_bowl', (.90, .88, .85), .35)
    black = K.material('floss_black', (.03, .03, .035), .45)
    clear, steel = K.material('floss_guard', (.97, .97, .98), .08, clear=.94), K.material('floss_steel', (.78, .78, .78), .25, .85)
    quartz = K.material('floss_quartz', (.80, .76, .68), .2)
    brass = K.material('floss_shaft', (.80, .80, .82), .3, .8)
    loops = [[(x, y, z) for x, y in K.rounded_rect((-a, -a), (a, a), r, 6)] for a, r, z in ((.104, .030, .004),
            (.108, .032, .010), (.106, .032, .020), (.090, .030, .060), (.080, .030, .100), (.078, .030, .1295))]
    parts = [K.loft('base', loops, red)]
    parts += [K.revolve(f'foot_{i}', [(0, 0), (.009, 0), (.009, .0041), (0, .0041)], black, 16) for i in range(4)]
    for i, p in enumerate(parts[1:]):
        K.move(p, (.080*(-1)**i, .080*(-1)**(i//2), 0))
    bowl = [(.0625, .130), (.090, .130), (.112, .137), (.126, .152), (.131, .176), (.1285, .176), (.1235, .1535),
            (.1105, .1396), (.090, .1328), (.0625, .1328)]
    parts.append(K.revolve('bowl', bowl, white, 72))
    parts.append(K.revolve('seam', [(.1284, .1761), (.1335, .1761), (.1335, .183), (.1284, .183)], black, 72))
    parts.append(K.revolve('guard', [(.1290, .1831), (.1315, .1831), (.1300, .213), (.1275, .213)], clear, 72))
    parts.append(K.revolve('housing', [(0, .1296), (.0624, .1296), (.0624, .150), (.0624, .170), (.0624, RIM-.0012),
            (.0618, RIM), (.0606, RIM), (.0600, RIM-.0012), (.0600, .180), (.0600, .170), (.0600, .160), (.0600, .1400),
            (.030, .1400), (.006, .1400), (0, .1400)], steel, 64))
    a = radians(rods)
    for s in (-1, 1):
        n = 11
        rod = K.sweep(f'rod_{s}', [(-.040+.080*k/(n-1), s*.017, .158) for k in range(n)], K.circle(.0045, 12), quartz, (0, 0, 1))
        parts.append(K.move(rod, rot=(0, 0, rods)))
        for e in (-1, 1):
            parts.append(K.move(K.box(f'holder_{s}_{e}', (min(e*.0402, e*.048), s*.017-.007, .1401),
                                      (max(e*.0402, e*.048), s*.017+.007, .165), white, .001, 2), rot=(0, 0, rods)))
    top = FOOT+.024
    shaft = K.revolve('shaft', [(0, .1399), (.0025, .1399)]+[(.0025, .1399+k*(top-.0008-.1399)/9) for k in range(1, 10)]+[(.0017, top), (0, top)], brass, 24)
    z = FOOT+SLOT-PIN
    K.join(shaft, K.move(K.sweep('pin', [(-.0046+.0092*k/6, 0, 0) for k in range(7)], K.circle(PIN, 10), brass, (0, 0, 1)), (0, 0, z), (0, 0, pin)))
    return parts+[shaft]


@K.model
def floss_disc():
    """Spinning disc of that machine: a black pan, 105 mm, with a silver rim; in its middle a brass cup with a nut, below it a hollow stem with a slot across its end (along x) that takes the cross pin.
    Origin in the middle of the upper face. Two white arrows on the face stand in the direction of the slot."""
    black, rim = K.material('floss_pan', (.045, .042, .045), .38, .2), K.material('floss_rim', (.80, .79, .77), .3, .7)
    brass = K.material('floss_brass', (.72, .56, .26), .28, .75)
    white = K.material('floss_white', (.88, .87, .84), .5)
    t, r = -THICK, .0525
    pan = K.revolve('pan', [(0, t), (.012, t), (.030, t), (.046, t), (.0495, t+.002), (.0502, t+.006), (.0502, -.002),
                            (.0502, 0), (.040, 0), (.030, 0), (.0197, 0), (.0190, -.004), (.015, -.0065), (.009, -.0070),
                            (0, -.0070)], black, 64)
    cup = K.revolve('cup', [(0, -.0069), (.009, -.0069), (.0149, -.0064), (.0188, -.0040), (.0196, .0005), (.0184, .0005),
                            (.0178, -.0036), (.0144, -.0055), (.009, -.0060), (0, -.0060)], brass, 48)
    edge = K.revolve('edge',
                     [(.0503, -.008), (.0520, -.008), (r, -.0072), (r, -.004), (r, -.0008), (.0520, 0.0004), (.0510, .0004), (.0503, -.0006)],
                     rim, 72)
    hexa = [(.0056*cos(pi*k/3), .0056*sin(pi*k/3)) for k in range(6)]
    nut = K.loft('nut', [[(x, y, z) for x, y in K.subdivide(hexa, .003)] for z in (-.0061, -.003, 0, .003, .007)], brass)
    stem = _stem(brass, t)
    marks = []
    for s in (-1, 1):
        marks.append(K.extrude(f'arrow_{s}', [(s*x, s*y) for x, y in ((.026, -.0035), (.036, 0), (.026, .0035), (.0285, 0))], -.0002, .0002, white))
    for k in range(4):
        a = pi/4+pi/2*k
        marks.append(K.revolve(f'dot_{k}', [(0, -.0002), (.0014, -.0002), (.0014, .0003), (0, .0003)], white, 12))
        K.move(marks[-1], (.0465*cos(a), .0465*sin(a), 0))
    return [pan, cup, edge, nut, stem]+marks


def _stem(brass, t):
    z = lambda h: t-STEM+h
    body = K.revolve('stem', [(0, z(0))]+[(.0040, z(0)),
            (.00425, z(.0004))]+[(.00425, z(h)) for h in (.003, .006, .010, .014, .018, .022, .0245)]+[(.0065, t-.005),
            (.0065, t+.0005), (0, t+.0005)], brass, 32)
    K.cut(body, K.revolve('bore', [(0, z(-.001)), (.0039, z(-.001)),
                                   (.0028, z(.0010))]+[(.0028, z(h)) for h in (.003, .006, .010, .014, .018, .022, .026)]+[(0, z(.026))], brass, 32))
    return K.cut(body, K.box('slot', (-.01, -.0013, z(-.001)), (.01, .0013, z(SLOT)), brass))


@K.model
def floss_counter(size=(1.2, 1.6)):
    """Oiled oak counter, plain. Origin on its top."""
    oak = K.material('floss_oak', (.62, .33, .15), .38)
    w, d = size
    return [K.box('counter', (-.25, -d/2, -.04), (w-.25, d/2, 0), oak, .004, 2)]
