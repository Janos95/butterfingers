"""A BNC plug and its jack: bayonet lugs, a ramp with a notch at its end and a wave washer. Nothing catches by a rule: the washer pulls the lugs into the notch.
Sizes in mm from the interface drawing of MIL-STD-348 fig. 301 as printed in Radiall's catalogue (BNC 50 ohm); its highest force to engage is 13.6 N and 0.286 Nm.
The path of the slot (straight 4.3, then 1.7 up over 71 degrees) and the washer (11 N/mm: the hand sinks by .25 mm when 2.8 N more press on it) from the robot's own hand and force sensor in REASSEMBLE, episode 9, 78.6-102 s (CC BY 4.0)."""
from math import cos, hypot, pi, sin, sqrt

from models import kit as K
from models.kit import model

mm = lambda pts: [(r/1e3, z/1e3) for r, z in pts]


@model
def bnc_jack(flange=17.5, thick=1.6):
    """The jack on its square flange: z = 0 is the under side of the flange, its mouth looks up. The reference plane is 3 mm over the flange."""
    nickel, ptfe, gold = K.material('nickel', (.62, .61, .58), .25, 1.), K.material('ptfe', (.86, .85, .80), .5), K.material('gold', (.80, .62, .28), .25, 1.)
    ref, f = thick+3., flange/2
    top, lug = ref+8.41, ref+8.41-5.23+.99
    parts = [K.box('flange', (-f/1e3, -f/1e3, 0), (f/1e3, f/1e3, thick/1e3), nickel, .0008, 2),
             K.revolve('tube', mm([(0, thick-.4), (4.825, thick-.4), (4.825, top-.25), (4.575, top), (4.46, top), (4.19, top-1.6), (4.06, ref+.8), (4.06, ref), (2.325, ref), (2.325, ref-.4), (0, ref-.4)]), nickel, 96),
             K.revolve('insulator', mm([(.72, ref-.5), (2.325, ref-.5), (2.325, ref+4.83), (2.125, ref+5.03), (.95, ref+5.03), (.72, ref+4.8)]), ptfe, 64)]
    for k in range(2):
        lug_ = K.extrude(f'lug_{k}', [(.99e-3*cos(2*pi*i/32), .99e-3*sin(2*pi*i/32)) for i in range(32)], .0044, .00551, nickel, .00012, 1)
        parts.append(K.move(K.move(lug_, rot=(90, 0, 90)), (0, 0, lug/1e3), (0, 0, 180*k)))
    for x in (-1, 1):
        for y in (-1, 1):
            parts.append(K.revolve(f'screw_{x}{y}', mm([(0, thick-.2), (1.6, thick-.2), (1.6, thick+.7), (1.2, thick+1.2), (0, thick+1.2)]), nickel, 24))
            K.move(parts[-1], (x*6.35e-3, y*6.35e-3, 0))
    return parts


def slot(R=5.4, z1=4.3, peak=6.0, hole=5.77, turn=71., wide=1.15, notch=1.195):
    """The slot of the nut unrolled: for a place s along the wall the lowest and the highest z it takes. The lug comes in at s = 0 from below."""
    s1 = R*turn*pi/180; path = [(0., -2+i*.05, wide) for i in range(round((z1+2)/.05)+1)]
    n = 120
    for i in range(1, n+1):
        u = i/n; path.append((s1*u, z1+(peak-z1)*u*u*(3-2*u), wide))
    path.append((s1+1.0, hole, notch))
    def at(s):
        z = [(c-sqrt(w*w-(s-x)**2), c+sqrt(w*w-(s-x)**2)) for x, c, w in path if abs(s-x) < w]
        return (min(a for a, _ in z), max(b for _, b in z)) if z else None
    return at, s1+1.0+notch


@model
def bnc_plug(knurl=13.0, long=15.5):
    """The plug, looking down: z = 0 is its reference plane, which comes to lie on that of the jack. `washer` slides on the body against a spring, `nut` turns on the washer."""
    nickel, ptfe, gold = K.material('nickel', (.62, .61, .58), .25, 1.), K.material('ptfe', (.86, .85, .80), .5), K.material('gold', (.80, .62, .28), .25, 1.)
    body = [K.revolve('body', mm([(2.45, .15), (3.55, 0), (3.85, 0), (4.0, .3), (4.0, 8.7), (4.6, 9.3), (4.6, 12.), (3.9, 12.4), (3.9, long+6.), (3.3, long+6.6), (0, long+6.6), (0, 5.6), (2.45, 5.6)]), nickel, 80),
            K.revolve('pin', mm([(0, .35), (.25, .35), (.67, 1.6), (.67, 5.8), (0, 5.8)]), gold, 32)]
    washer = K.revolve('washer', mm([(4.8, 9.7), (5.7, 9.7), (5.7, 10.1), (4.8, 10.1)]), nickel, 48)
    front, r0, r1 = -1.03, 4.9225, 5.95                  # the front edge of the nut, its bore, the outside of its wall
    at, end = slot(); R = 5.4; parts = []
    def piece(name, a0, a1, low, high, m=1.):
        n = max(2, round((a1-a0)/(m*pi/180)))
        loops = []
        for i in range(n+1):
            a = a0+(a1-a0)*i/n; lo, hi = low(a)+front, high(a)+front
            loops.append([(r*cos(a)/1e3, r*sin(a)/1e3, z/1e3) for r, z in ((r0, lo), (r1, lo), (r1, hi), (r0, hi))])
        parts.append(K.loft(name, loops, nickel))
    mid, w = 6.0, 1.15/R
    for k in range(2):
        b = pi*k; A = lambda a: (at((a-b)*R) or (mid-.02, mid+.02)); far = b+pi-w  # closed solids of their own, .04 mm apart where there is no slot
        piece(f'back_{k}', b-w, b+pi-w-.008, lambda a: A(a)[1], lambda a: 9.2)
        piece(f'front_{k}', b+w*1.0001, far, lambda a: 0., lambda a: A(a)[0])
    ring = K.revolve('knurl', mm([(5.75, front+7.4), (knurl/2-.3, front+7.4), (knurl/2, front+7.7), (knurl/2, front+13.7), (knurl/2-.3, front+14.), (4.75, front+14.), (4.75, front+11.4), (5.75, front+11.4)]), nickel, 72)
    nut = K.group('nut', [*parts, ring])
    return [*body, washer, nut], dict(washer=dict(joint='slide', axis=[0., 0., -1.], limits=[0., .0012], q0=0.), nut=dict(joint='hinge', axis=[0., 0., 1.], limits=[-60., 60.], q0=0., on='washer'))
