"""BNC plug and jack: bayonet lugs, ramped slot with notch, wave washer (REASSEMBLE ep 9, 78.6-102 s, CC BY 4.0).
Sizes in mm from MIL-STD-348 fig. 301 / Radiall BNC 50 ohm (13.6 N, 0.286 Nm); slot 4.3 mm straight + 1.7 mm over 71 deg; washer 11 N/mm."""
from math import cos, pi, sin, sqrt

from models import kit as K


@K.model
def bnc_jack(flange=17.5, thick=1.6):
    """Jack on square flange: z = 0 flange underside, mouth +z, reference plane 3 mm above flange."""
    nickel, ptfe = K.material('nickel', (.62, .61, .58), .25, 1.), K.material('ptfe', (.86, .85, .80), .5)
    ref, f = thick+3., flange/2
    top, lug = ref+8.41, ref+8.41-5.23+.99
    tube_p = [(0, thick-.4), (4.825, thick-.4), (4.825, top-.25), (4.575, top), (4.46, top), (4.19, top-1.6),
              (4.06, ref+.8), (4.06, ref), (2.325, ref), (2.325, ref-.4), (0, ref-.4)]
    ins_p = [(.72, ref-.5), (2.325, ref-.5), (2.325, ref+4.83), (2.125, ref+5.03), (.95, ref+5.03), (.72, ref+4.8)]
    parts = [K.box('flange', (-f/1e3, -f/1e3, 0), (f/1e3, f/1e3, thick/1e3), nickel, .0008, 2),
             K.revolve('tube', K.mm(tube_p), nickel, 96),
             K.revolve('insulator', K.mm(ins_p), ptfe, 64)]
    for k in range(2):
        lug_ = K.disc(f'lug_{k}', .99e-3, .0044, .00551, nickel, 32, bevel=.00012, segments=1)
        parts.append(K.move(K.move(lug_, rot=(90, 0, 90)), (0, 0, lug/1e3), (0, 0, 180*k)))
    screw_p = K.mm([(0, thick-.2), (1.6, thick-.2), (1.6, thick+.7), (1.2, thick+1.2), (0, thick+1.2)])
    for x in (-1, 1):
        for y in (-1, 1):
            parts.append(K.move(K.revolve(f'screw_{x}{y}', screw_p, nickel, 24), (x*6.35e-3, y*6.35e-3, 0)))
    return parts


def slot(R=5.4, z1=4.3, peak=6.0, hole=5.77, turn=71., wide=1.15, notch=1.195):
    """Unrolled nut slot: (z_lo, z_hi) at arc length s; lug enters from below at s = 0."""
    s1 = R*turn*pi/180
    path = [(0., -2+i*.05, wide) for i in range(round((z1+2)/.05)+1)]
    n = 120
    for i in range(1, n+1):
        u = i/n
        path.append((s1*u, z1+(peak-z1)*u*u*(3-2*u), wide))
    path.append((s1+1.0, hole, notch))

    def at(s):
        z = [(c-sqrt(w*w-(s-x)**2), c+sqrt(w*w-(s-x)**2)) for x, c, w in path if abs(s-x) < w]
        return (min(a for a, _ in z), max(b for _, b in z)) if z else None

    return at, s1+1.0+notch


@K.model
def bnc_plug(knurl=13.0, long=15.5):
    """Plug looking down: z = 0 reference plane; `washer` slides on body, `nut` turns on washer."""
    nickel, gold = K.material('nickel', (.62, .61, .58), .25, 1.), K.material('gold', (.80, .62, .28), .25, 1.)
    body_p = [(2.45, .15), (3.55, 0), (3.85, 0), (4.0, .3), (4.0, 8.7), (4.6, 9.3), (4.6, 12.),
              (3.9, 12.4), (3.9, long+6.), (3.3, long+6.6), (0, long+6.6), (0, 5.6), (2.45, 5.6)]
    body = [K.revolve('body', K.mm(body_p), nickel, 80),
            K.revolve('pin', K.mm([(0, .35), (.25, .35), (.67, 1.6), (.67, 5.8), (0, 5.8)]), gold, 32)]
    washer = K.tube('washer', .0048, .0057, .0097, .0101, nickel, 48)
    front, r0, r1 = -1.03, 4.9225, 5.95  # nut front edge, bore, outer wall
    at, _ = slot()
    R, parts = 5.4, []

    def piece(name, a0, a1, low, high, m=1.):
        n = max(2, round((a1-a0)/(m*pi/180)))
        loops = []
        for i in range(n+1):
            a = a0+(a1-a0)*i/n
            lo, hi = low(a)+front, high(a)+front
            loops.append([(r*cos(a)/1e3, r*sin(a)/1e3, z/1e3) for r, z in ((r0, lo), (r1, lo), (r1, hi), (r0, hi))])
        parts.append(K.loft(name, loops, nickel))

    mid, w = 6.0, 1.15/R
    for k in range(2):
        b, far = pi*k, pi*k+pi-w
        A = lambda a, b=b: at((a-b)*R) or (mid-.02, mid+.02)  # closed solids 0.04 mm apart where no slot
        piece(f'back_{k}', b-w, far-.008, lambda a, A=A: A(a)[1], lambda a: 9.2)
        piece(f'front_{k}', b+w*1.0001, far, lambda a: 0., lambda a, A=A: A(a)[0])
    knurl_p = [(5.75, front+7.4), (knurl/2-.3, front+7.4), (knurl/2, front+7.7), (knurl/2, front+13.7),
               (knurl/2-.3, front+14.), (4.75, front+14.), (4.75, front+11.4), (5.75, front+11.4)]
    nut = K.group('nut', [*parts, K.revolve('knurl', K.mm(knurl_p), nickel, 72)])
    return [*body, washer, nut], dict(
        washer=dict(joint='slide', axis=[0., 0., -1.], limits=[0., .0012], q0=0.),
        nut=dict(joint='hinge', axis=[0., 0., 1.], limits=[-60., 60.], q0=0., on='washer'))
