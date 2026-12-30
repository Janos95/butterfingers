"""Build, place and combine thread descriptions stored in model meshes."""
from math import cos, pi, radians, sin, sqrt


def metric_spec(d, pitch, length, *, internal=False, play=0., z=0., xy=(0., 0.),
                grid=(0., 0.), down=False, face=None):
    """Plain ISO 60-degree metric thread description (SI metres, no mesh counts)."""
    if min(d, pitch, length) <= 0:
        raise ValueError('Invalid metric thread dimensions')
    spec = dict(
        kind='metric',
        d=float(d),
        pitch=float(pitch),
        internal=bool(internal),
        length=float(length),
        play=float(play) if internal else 0.,
        z=float(z),
        xy=[float(xy[0]), float(xy[1])],
        grid=[float(grid[0]), float(grid[1])],
        down=bool(down),
    )
    if face is not None:
        spec['face'] = float(face)
    return spec


def ridge_spec(radius, out, width, pitch, turns, z, *, start=0., foot=.0008, fade=None,
               down=False, xy=(0., 0.), grid=(0., 0.), face=0., pilot=0.):
    """Plain trapezoidal helical ridge description (SI metres/radians, no mesh counts)."""
    span, depth = float(pitch) * float(turns), abs(float(out))
    if min(pitch, span, depth, radius, foot, width) <= 0 or not 0 < width < pitch:
        raise ValueError('Invalid ridge thread dimensions')
    fade_m = float(pitch) / 12. if fade is None else float(fade)
    return dict(
        kind='ridge',
        radius=float(radius),
        out=float(out),
        width=float(width),
        pitch=float(pitch),
        turns=float(turns),
        z=float(z),
        start=float(start) % (2. * pi),
        foot=float(foot),
        fade=fade_m,
        down=bool(down),
        xy=[float(xy[0]), float(xy[1])],
        grid=[float(grid[0]), float(grid[1])],
        face=float(face),
        pilot=float(pilot),
    )


def arc_spec(radius, out, arc, pitch, turns, z, *, start=0., fade=None, slope=None,
             down=False, xy=(0., 0.), grid=(0., 0.), face=0., pilot=0., foot=.0008):
    """Plain circular-arc helical ridge description (SI metres/radians, no mesh counts)."""
    span, depth = float(pitch) * float(turns), abs(float(out))
    if min(pitch, span, depth, radius, arc, foot) <= 0:
        raise ValueError('Invalid arc thread dimensions')
    fade_m = float(pitch) / 12. if fade is None else float(fade)
    if slope is None:
        slope = 1. / sqrt(3.)
    return dict(
        kind='arc',
        radius=float(radius),
        out=float(out),
        arc=float(arc),
        pitch=float(pitch),
        turns=float(turns),
        z=float(z),
        start=float(start) % (2. * pi),
        foot=float(foot),
        fade=fade_m,
        slope=float(slope),
        down=bool(down),
        xy=[float(xy[0]), float(xy[1])],
        grid=[float(grid[0]), float(grid[1])],
        face=float(face),
        pilot=float(pilot),
    )


def transform_spec(spec, xyz=(0., 0., 0.), rot=(0., 0., 0.)):
    """Transform a plain thread spec by K.move(xyz, rot) (degrees XYZ, then translate)."""
    s = dict(spec)
    tx, ty, tz = (float(v) for v in xyz)
    rx, ry, rz = (float(v) for v in rot)
    x0, y0 = float(s.get('xy', (0., 0.))[0]), float(s.get('xy', (0., 0.))[1])
    gx, gy = float(s.get('grid', (0., 0.))[0]), float(s.get('grid', (0., 0.))[1])
    # First rotate about Z, then Y, then X (matching K.move's m = T @ Rx @ Ry @ Rz)
    if abs(rz) > 1e-9:
        c, sn = cos(radians(rz)), sin(radians(rz))
        x0, y0 = c * x0 - sn * y0, sn * x0 + c * y0
        if s['kind'] in ('ridge', 'arc'):
            s['start'] = (float(s['start']) + radians(rz)) % (2. * pi)
        if gx or gy:
            if abs((rz % 180.) - 90.) < 1e-6:
                gx, gy = gy, gx
            elif abs(rz % 180.) > 1e-6:
                raise ValueError(f'Cannot rotate non-zero thread grid by {rz} deg')
    flip_y = abs((ry % 360.) - 180.) < 1e-6
    flip_x = abs((rx % 360.) - 180.) < 1e-6
    if (abs(ry % 360.) > 1e-6 and not flip_y) or (abs(rx % 360.) > 1e-6 and not flip_x):
        raise ValueError(f'Thread transform only supports axis-aligned rotations, got {rot}')
    if flip_y:
        x0 = -x0
        if s['kind'] == 'metric':
            s['z'] = -float(s['z'])
            s['down'] = not bool(s['down'])
            if 'face' in s:
                s['face'] = -float(s['face'])
        else:
            span = float(s['pitch']) * float(s['turns'])
            s['z'] = -float(s['z']) - span
            s['start'] = (pi - float(s['start']) - 2. * pi * float(s['turns'])) % (2. * pi)
            s['down'] = not bool(s['down'])
            s['face'] = -float(s.get('face', 0.))
    if flip_x:
        y0 = -y0
        if s['kind'] == 'metric':
            s['z'] = -float(s['z'])
            s['down'] = not bool(s['down'])
            if 'face' in s:
                s['face'] = -float(s['face'])
        else:
            span = float(s['pitch']) * float(s['turns'])
            s['z'] = -float(s['z']) - span
            s['start'] = (-float(s['start']) - 2. * pi * float(s['turns'])) % (2. * pi)
            s['down'] = not bool(s['down'])
            s['face'] = -float(s.get('face', 0.))
    s['xy'] = [x0 + tx, y0 + ty]
    s['grid'] = [gx, gy]
    s['z'] = float(s['z']) + tz
    if 'face' in s:
        s['face'] = float(s['face']) + tz
    return s


def merge_specs(specs):
    """Merge one or more identical thread specs on one body (1, 2, or 4 symmetric grid sites)."""
    if not specs:
        return None
    if len(specs) == 1:
        return dict(specs[0])
    base = {k: v for k, v in specs[0].items() if k not in ('xy', 'grid')}
    for sp in specs[1:]:
        other = {k: v for k, v in sp.items() if k not in ('xy', 'grid')}
        if other != base:
            raise ValueError(f'Incompatible threads on one body: {base} vs {other}')
        if any(sp.get('grid', (0., 0.))):
            raise ValueError('Cannot merge specs that already have a grid')
    xs = sorted({round(float(sp['xy'][0]), 7) for sp in specs})
    ys = sorted({round(float(sp['xy'][1]), 7) for sp in specs})
    if len(xs) * len(ys) != len(specs) or len(xs) > 2 or len(ys) > 2:
        raise ValueError(f'Thread sites do not form a 1x1, 1x2, 2x1, or 2x2 grid: {[(sp["xy"]) for sp in specs]}')
    cx = 0.5 * (xs[0] + xs[-1])
    cy = 0.5 * (ys[0] + ys[-1])
    gx = 0.5 * (xs[-1] - xs[0])
    gy = 0.5 * (ys[-1] - ys[0])
    out = dict(specs[0])
    out['xy'] = [float(cx), float(cy)]
    out['grid'] = [float(gx), float(gy)]
    return out


def to_engine(spec):
    """Convert a plain model extras['thread'] spec into contact parameters for the solver."""
    kind = spec['kind']
    if kind == 'metric':
        out = dict(
            d=float(spec['d']),
            pitch=float(spec['pitch']),
            internal=bool(spec['internal']),
            z=float(spec.get('z', 0.)),
            xy=tuple(float(v) for v in spec.get('xy', (0., 0.))),
            grid=tuple(float(v) for v in spec.get('grid', (0., 0.))),
            down=bool(spec.get('down', False)),
        )
        if out['internal']:
            out['height'] = float(spec['length'])
            out['play'] = float(spec.get('play', 0.00015))
        else:
            out['length'] = float(spec['length'])
        if 'face' in spec:
            zf, zs = float(spec['face']), out['z']
            out['face_z'] = (zs - zf) if out['down'] else (zf - zs)
        return out
    if kind in ('ridge', 'arc'):
        pitch = float(spec['pitch'])
        turns = float(spec['turns'])
        span = pitch * turns
        out_h = float(spec['out'])
        depth = abs(out_h)
        radius = float(spec['radius'])
        down = bool(spec.get('down', False))
        z = float(spec['z'])
        start = float(spec.get('start', 0.))
        face = float(spec.get('face', 0.))
        xy = tuple(float(v) for v in spec.get('xy', (0., 0.)))
        grid = tuple(float(v) for v in spec.get('grid', (0., 0.)))
        fade = float(spec['fade'])
        if down:
            z_e = z + span
            start_e = (-start - 2. * pi * turns) % (2. * pi)
            face_off = z_e - face
        else:
            z_e = z
            start_e = start % (2. * pi)
            face_off = face - z_e
        if kind == 'ridge':
            width = float(spec['width'])
            foot = float(spec.get('foot', .0008))
            slope = .225 * width / (depth + foot)
            crest = .275 * width
            arc = 0.
        else:
            slope = float(spec['slope'])
            crest = 0.
            arc = float(spec['arc'])
        res = dict(
            internal=out_h < 0,
            pitch=pitch,
            tip=radius + out_h,
            span=span,
            z=z_e,
            slope=slope,
            ridge=(xy[0], xy[1], float(down), start_e, depth, crest, arc, fade, face_off),
        )
        if grid != (0., 0.):
            res['grid'] = grid
        if float(spec.get('pilot', 0.)) > 0:
            res['pilot'] = float(spec['pilot'])
        return res
    raise ValueError(f'Unknown thread spec kind: {kind!r}')
