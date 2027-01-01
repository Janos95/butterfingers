"""Necks and lids with real threads: nothing but their shape holds them."""
from math import acos, ceil, cos, pi, sin

from engine import threads
from models import kit as K


def auto_per_turn(r_max, tol=9e-6):
    """Smallest multiple of 6 >= 48 whose circumferential chord sagitta is <= tol (< 0.02 mm)."""
    r = max(float(r_max), tol * 10.)
    n = ceil(pi / acos(1. - tol / r))
    return max(48, 6 * ceil(n / 6))


def _helix_us(turns, n_turn, u_fade, fade_sub=1):
    """Exact ring positions in [0, turns] with exact fade-kink rings (and optional fade refinement)."""
    n = max(12, ceil(turns * n_turn))
    us = [turns * i / n for i in range(n + 1)]
    if u_fade > 1e-6:
        extra = []
        for k in range(1, fade_sub + 1):
            extra.append(u_fade * k / fade_sub)
            extra.append(turns - u_fade * k / fade_sub)
        for uk in extra:
            if 1e-6 < uk < turns - 1e-6 and all(abs(u - uk) > 1e-5 for u in us):
                us.append(uk)
        us.sort()
    return us


def ridge(name, radius, out, width, pitch, turns, start, z0, mat, per_turn=48, foot=.0008,
          *, fade=None, down=False, xy=(0., 0.), grid=(0., 0.), face=0., pilot=0.):
    """A thread: a ridge of trapezoid section that winds up a wall. out > 0: outwards by so much from `radius`, < 0: inwards. width: of its foot; its ends taper off over `fade` metres."""
    fade_m = 4. * pitch / (per_turn or 48) if fade is None else float(fade)
    depth = abs(float(out))
    slope = .225 * width / (depth + foot)
    crest = .275 * width
    n_turn = max(int(per_turn or 0), auto_per_turn(max(radius, radius + out)))
    span = pitch * turns
    rings = []
    for u in _helix_us(turns, n_turn, fade_m / pitch if fade_m > 0 else 0.):
        a, z = start + 2*pi*u, z0 + pitch*u
        z_a, z_b = u * pitch, span - u * pitch
        t = max(0.005, min(1., z_a / fade_m, z_b / fade_m)) if fade_m > 0 else 1.
        h_foot = crest + slope * (depth * t + foot)
        s = [(-foot if out > 0 else foot, -h_foot), (out*t, -crest), (out*t, crest), (-foot if out > 0 else foot, h_foot)]
        rings.append([((radius+r)*cos(a), (radius+r)*sin(a), z+h) for r, h in s])
    ob = K.loft(name, rings, mat)
    K.set_thread(ob, threads.ridge_spec(radius, out, width, pitch, turns, z0,
                                      start=start, foot=foot, fade=fade_m,
                                      down=down, xy=xy, grid=grid, face=face, pilot=pilot))
    return ob


def arc_ridge(name, radius, out, arc, pitch, turns, start, z0, mat, *, fade=None, slope=None,
              down=False, xy=(0., 0.), grid=(0., 0.), face=0., pilot=0., foot=.0008):
    """Circular-arc helical ridge matched to threads.h (both chord & profile error < 0.018 mm)."""
    fade_m = pitch / 12. if fade is None else float(fade)
    depth = abs(float(out))
    sign = 1. if out > 0 else -1.
    r_max = max(radius, radius + out)
    n_turn = auto_per_turn(r_max, tol=8e-6)
    # Cross-section arc segments over [-phi_max, +phi_max] so profile chord sagitta <= 2e-6 m
    phi_full = acos(max(-.98, min(1., 1. - depth / max(arc, 1e-6))))
    n_arc = max(12, 2 * ceil(0.5 * phi_full / acos(1. - 2e-6 / max(arc, 2e-5))))
    span = pitch * turns
    rings = []
    for u in _helix_us(turns, n_turn, fade_m / pitch if fade_m > 0 else 0., fade_sub=8):
        a, z = start + 2. * pi * u, z0 + pitch * u
        z_a, z_b = u * pitch, span - u * pitch
        t = max(0.005, min(1., z_a / fade_m, z_b / fade_m)) if fade_m > 0 else 1.
        d = depth * t
        ca, sa = cos(a), sin(a)
        phi_max = acos(max(-.98, min(1., 1. - d / arc)))
        h_foot = arc * sin(phi_max)
        c_off = d - arc
        sec = [(-sign * foot, -h_foot)]
        for k in range(n_arc + 1):
            phi = -phi_max + 2. * phi_max * k / n_arc
            r_off = sign * (c_off + arc * cos(phi))
            sec.append((r_off, arc * sin(phi)))
        sec.append((-sign * foot, h_foot))
        rings.append([((radius + r_off) * ca, (radius + r_off) * sa, z + h) for r_off, h in sec])
    ob = K.loft(name, rings, mat)
    K.set_thread(ob, threads.arc_spec(radius, out, arc, pitch, turns, z0,
                                    start=start, fade=fade_m, slope=slope,
                                    down=down, xy=xy, grid=grid, face=face, pilot=pilot, foot=foot))
    return ob
