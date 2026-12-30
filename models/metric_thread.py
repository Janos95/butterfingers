"""Right handed metric fasteners. Dimensions in metres, origin at the lower bearing face."""
from math import acos, ceil, cos, pi, sin, sqrt

from engine import threads
from models import kit as K
from models.kit import model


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


@model
def metric_stud(d=.006, pitch=.001, length=.01, sectors=24, tol=9e-6):
    mat = K.material('steel', (.58, .59, .61), .34, .8)
    r = d/2-3*sqrt(3)*pitch/16
    root = r-.25*pitch
    sectors = max(int(sectors or 0), auto_sectors(r + .25 * pitch, tol=tol))
    return [K.revolve('shank', [(0, 0), (root, 0), (root, length), (0, length)], mat, sectors),
            tooth(r, pitch, length, False, mat, sectors, d=d, tol=tol)]


@model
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


@model
def open_spanner(flats=.010, clearance=.00025, thick=.0035, reach=.085):
    """Centre of the mouth at the origin, handle along +x, jaws parallel to x."""
    mat = K.material('chrome', (.74, .75, .77), .26, .83)
    half = (flats+clearance)/2
    top = [(-.55*flats, half), (.64*flats, half), (.64*flats, -half), (-.55*flats, -half),
           (-.55*flats, -.78*flats), (-.2*flats, -.98*flats), (.7*flats, -.98*flats),
           (1.4*flats, -.46*flats), (reach, -.46*flats), (reach+.003, 0), (reach, .46*flats),
           (1.4*flats, .46*flats), (.7*flats, .98*flats), (-.2*flats, .98*flats), (-.55*flats, .78*flats)]
    return [K.extrude('spanner', K.subdivide(top, .003), -thick/2, thick/2, mat)]


@model
def sprayer_neck():
    """Bench bottle, dimensions estimated. 28 mm closure with a short guide."""
    from models.threads import ridge
    green = K.material('glass_green', (.17, .52, .36), .32)
    return [K.revolve('bottle', [(0, -.13), (.033, -.13), (.033, -.045), (.013, -.024),
                                  (.013, 0), (.011, 0), (.011, -.025), (.031, -.046),
                                  (.031, -.128), (0, -.128)], green, 48),
            ridge('thread', .013, .001, .0022, .004, 2.5, 0, -.014, green)]


@model
def sprayer_cap():
    from models.threads import ridge
    white = K.material('cap', (.87, .87, .81), .5)
    return [K.revolve('cap', [(.0144, -.017), (.017, -.017), (.017, .004), (0, .004),
                               (0, -.012), (.010, -.012), (.0104, -.011), (.0104, 0), (.0144, 0)], white, 48),
            ridge('thread', .0144, -.001, .0022, .004, 2, 0, -.012, white),
            K.box('nozzle', (-.007, -.007, .004), (.025, .007, .014), white, .001)]


def hexagon(flats):
    return [(flats/sqrt(3)*cos(i*pi/3), flats/sqrt(3)*sin(i*pi/3)) for i in range(6)]


@model
def socket_screw():
    """M6 bench screw, +z points from the head to the tip. Fit through a separate plate."""
    mat = K.material('head', (.46, .47, .5), .35, .8)
    head = K.revolve('head', [(0, -.006), (.0047, -.006), (.005, -.0057), (.005, 0), (0, 0)], mat, 36)
    recess = K.extrude('recess', hexagon(.00515), -.007, -.0027, mat)
    # The shank alone uses helical contacts. Keep the head in the
    # triangle search even against its nut with a zero-travel slide.
    return [*metric_stud(), K.cut(head, recess)], dict(head=dict(
        joint='slide', axis=[0, 0, 1], limits=[0., 0.], mass=.003, mu=.15))


@model
def hex_bit():
    """Straight 5 mm bit, origin at the inserted end."""
    mat = K.material('bit', (.31, .33, .37), .32, .84)
    return [K.extrude('bit', hexagon(.005), -.024, 0, mat, .00007, 1),
            K.revolve('handle', [(0, -.094), (.013, -.094), (.013, -.028), (.008, -.024), (0, -.024)], mat, 24)]


@model
def screw_plate():
    """Plate with a clearance hole for the M6 bench screw."""
    mat = K.material('plate', (.37, .46, .52), .4, .68)
    return [K.revolve('plate', [(.0034, -.002), (.013, -.002), (.013, 0), (.0034, 0)], mat, 36)]
