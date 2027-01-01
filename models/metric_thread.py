"""Right handed metric fasteners. Dimensions in metres, origin at the lower bearing face."""
from math import acos, ceil, cos, pi, sin, sqrt

from engine import threads
from models import kit as K


def auto_sectors(r_max, tol=9e-6):
    """Smallest multiple of 6 >= 24 whose circumferential chord sagitta is <= tol (< 0.02 mm)."""
    r = max(float(r_max), tol * 10.)
    n = ceil(pi / acos(1. - tol / r))
    return max(24, 6 * ceil(n / 6))


def _ring_us(turns, sectors, u_kink):
    """Uniform ring positions in [0, turns] plus exact fade-kink rings."""
    count = max(6, ceil(turns * sectors))
    us = [turns * i / count for i in range(count + 1)]
    for uk in (u_kink, turns - u_kink):
        if 1e-6 < uk < turns - 1e-6 and all(abs(u - uk) > 1e-5 for u in us):
            us.append(uk)
    us.sort()
    return us


def tooth(r, p, length, internal, mat, sectors=None, *, d=None, play=0., face=None, tol=9e-6):
    # Pitch line halfway up a symmetric truncated V. The nut crest is
    # half a pitch above the stud crest at the same azimuth.
    sectors = max(int(sectors or 0), auto_sectors(r + .25 * p, tol=tol))
    if sectors < 12 or sectors % 6 or length < 2*p or p <= 0 or r <= .28*p:
        raise ValueError("Use at least two pitches, positive root radius and sectors divisible by six")
    sign = -1 if internal else 1
    turns = length / p - 1.
    rings = []
    for u in _ring_us(turns, sectors, 1. / 6.):
        a = 2*pi*(u + .5*internal)
        z = .5*p + u*p
        tip = -.25 + .5*min(1., 6.*u, 6.*(turns - u))
        section = []
        for h, side in ((-.28, -1), (tip, -1), (tip, 1), (-.28, 1)):
            radius = r + sign*h*p
            section.append((radius*cos(a), radius*sin(a), z+side*p*(.25-h/sqrt(3))))
        rings.append(section)
    ob = K.loft('thread', rings, mat)
    d_nom = float(d) if d is not None else 2. * (r - (play if internal else 0.) + 3. * sqrt(3.) * p / 16.)
    K.set_thread(ob, threads.metric_spec(d_nom, p, length, internal=internal, play=play if internal else 0., face=face))
    return ob


@K.model
def metric_stud(d=.006, pitch=.001, length=.01, sectors=24, tol=9e-6):
    mat = K.material('steel', (.58, .59, .61), .34, .8)
    r = d/2-3*sqrt(3)*pitch/16
    root = r-.25*pitch
    sectors = max(int(sectors or 0), auto_sectors(r + .25 * pitch, tol=tol))
    return [K.revolve('shank', [(0, 0), (root, 0), (root, length), (0, length)], mat, sectors),
            tooth(r, pitch, length, False, mat, sectors, d=d, tol=tol)]


@K.model
def metric_nut(d=.006, pitch=.001, height=.005, flats=.010, play=.00015, sectors=24):
    """play is the radial clearance between the two pitch cylinders."""
    mat = K.material('steel', (.66, .67, .7), .34, .8)
    r = d/2-3*sqrt(3)*pitch/16+play
    bore = r+.25*pitch
    sectors = max(int(sectors or 0), auto_sectors(bore))
    if not 0 < play < pitch/2 or bore >= flats/2:
        raise ValueError("The teeth must overlap and fit inside the flats")
    # Each ray meets a flat. The sector boundaries include all six corners.
    rings = []
    for i in range(sectors):
        a = 2*pi*i/sectors
        outside = flats/2/cos(a % (pi/3)-pi/6)
        rings.append([(x*cos(a), x*sin(a), z) for x, z in
                      [(bore, 0), (outside, 0), (outside, height), (bore, height)]])
    bm = K.bmesh.new()
    loops = [[bm.verts.new(v) for v in ring] for ring in rings]
    for a, b in zip(loops, loops[1:]+loops[:1]):
        for i in range(4):
            bm.faces.new((a[i-1], a[i], b[i], b[i-1]))
    return [K._object('nut', bm, mat), tooth(r, pitch, height, True, mat, sectors, d=d, play=play)]
