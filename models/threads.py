"""Necks and lids with real threads: nothing but their shape holds them."""
from math import acos, ceil, cos, pi, sin

from engine import threads
from models import kit as K
from models.kit import model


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


@model
def thermos_flask(r=.0213, wall=.0016, out=.0010, width=.0022, pitch=.0040, turns=1.5, first=.0075, foot=.0165, rgb=(.36, .55, .47)):
    """The flask of hifi4_twist_the_thermos_cup_lid_tight__0021_758, measured in the left wrist film: z = 0 is its rim, it stands on z = -.168. The upper half of the neck is smooth, the thread begins `first` below the rim."""
    steel, paint = K.material('flask_steel', (.62, .60, .57), .28, .9), K.material('flask_paint', rgb, .42, .35)
    parts = [K.revolve('neck', [(r-wall, -.140), (.0330, -.140), (.0330, -.0285), (.0307, -.0212), (.0300, -.0192), (r+.0014, -foot-.0010), (r, -foot), (r, -.0005), (r-.0005, 0), (r-wall+.0004, 0), (r-wall, -.0005)], steel, 96),
             K.revolve('body', [(0, -.168), (.0360, -.168), (.0374, -.1665), (.0389, -.124), (.0401, -.072), (.0404, -.052), (.0399, -.041), (.0375, -.0315), (.0341, -.0253), (.0311, -.0222), (0, -.1222)], paint, 96),
             ridge('thread', r, out, width, pitch, turns, 0., -first-pitch*turns, steel)]
    return parts


@model
def thermos_lid(r=.0213, wall=.0016, play=.0004, out=.0010, width=.0022, pitch=.0040, turns=1.25, skirt=.0165, high=.0260, above=.0047, deep=.0115, outer=.0281, tip=.0338, rgb=(.66, .64, .61)):
    """Its lid: a steel cup around a black plug with the thread inside, and a wire ring to hang it by, hinged on top. r, wall, out, pitch: those of the flask. z = 0 is where it comes to lie on the rim of the neck;
    the plug reaches `deep` into it. The real plug has a soft seal, this one .6 mm of play instead."""
    steel, black = K.material('lid_steel', rgb, .32, .9), K.material('lid_black', (.03, .03, .032), .5)
    R, plug = r+out+play, r-wall-.0006                   # its thread reaches in to `play` from the smooth neck: the two threads overlap by `out` less the play
    parts = [K.revolve('liner', [(R, -skirt+.0004), (outer-.0012, -skirt+.0004), (outer-.0012, .004), (0, .004), (0, -deep), (plug-.0025, -deep), (plug, -deep+.0025), (plug, 0), (R, 0)], black, 96),
             K.revolve('cup', [(outer-.0014, -skirt), (outer-.0003, -skirt), (outer, -skirt+.0004), (outer, high-.006), (outer-.0012, high-.0025), (outer-.0045, high), (0, high), (0, .0035), (outer-.0014, .0035)], steel, 96),
             ridge('thread', R, -out, width, pitch, turns, 0., -skirt+above, black), K.box('bracket', (-.0070, -.0022, high-.0005), (.0070, .0022, high+.0050), steel, .0006, 2)]
    loop = [(-.0085, 0, 0), (-.0155, .0050, 0), (-.0170, .0160, 0), (-.0125, tip-.0055, 0), (0, tip, 0), (.0125, tip-.0055, 0), (.0170, .0160, 0), (.0155, .0050, 0), (.0085, 0, 0)]
    ring = K.sweep('ring', K.smooth(loop, 5), K.circle(.0013, 8), steel, up=(0, 0, 1))
    ring.location = 0, 0, high+.0030
    return [*parts, ring], dict(ring=dict(joint='hinge', axis=[1., 0., 0.], limits=[-.05, 3.19], q0=0.))
