"""BNC plug and jack: bayonet lugs, ramped slot with notch, wave washer (REASSEMBLE ep 9, 78.6-102 s, CC BY 4.0).
Sizes in mm from MIL-STD-348 fig. 301 / Radiall BNC 50 ohm (13.6 N, 0.286 Nm); slot 4.3 mm straight + 1.7 mm over 71 deg; washer 11 N/mm."""
from math import pi, sqrt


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
