"""Match thread geometry to moving bodies and calculate clamping loads."""
from math import pi, sqrt

from .thread_geometry import arc_spec, merge_specs, metric_spec, ridge_spec, to_engine, transform_spec


def seat(radius, stiffness, friction=.2):
    """Seat contact parameters (radius, stiffness, friction) for a threaded pair; seat Z comes from the models."""
    if min(radius, stiffness) <= 0 or friction < 0:
        raise ValueError('Invalid seat')
    return dict(seat=dict(radius=float(radius), stiffness=float(stiffness), friction=float(friction)))


STEEL = 200e9
AREA_M6 = 20.1e-6


def stack(length, area=AREA_M6, modulus=STEEL, layers=(), radius=.004, friction=.15):
    """Axial series springs. Each clamped layer supplies (thickness, effective area, Young's modulus)."""
    kb = modulus*area/length
    ks = 1/sum(t/(a*e) for t,a,e in layers)
    if min(kb,ks,radius) <= 0 or friction < 0:
        raise ValueError('The bearing must have positive stiffness and radius and nonnegative friction')
    return (0.,radius,kb,ks,friction)


def load(turn, z, bearing, pitch=.001, play=.00015, slope=1/sqrt(3)):
    """Relative nut angle (radians), observed separation of thread origins (m). For aligned parts only."""
    face, _, bolt, seat, _ = bearing
    lead = pitch*turn/(2*pi)
    centre = lead + pitch*round((z-lead)/pitch)
    if abs(z-face) > .3*pitch:
        return 0.
    return max(0.,face-centre-play*slope)/(1/bolt+1/seat)


def facing(nut, at, axis, height):
    """Rotation and origin of a plain nut seen along the screw's axis. Put on with its other face first it is looked at from its other end, as the engine does (engine/cuda/screw.h). For a height of whole pitches."""
    return (nut, at) if nut[:, 2] @ axis >= 0 else (nut*[1, -1, -1], at+height*nut[:, 2])


# Steel M6 and an annular steel seat. The loose stool's hollow brace has
# additional bending compliance, which needs a measurement on that stool.
RIG = stack(.02, layers=[(.02,pi*(.005**2-.00325**2),STEEL)])

# Hollow brace spanning between two fixed edges, central force. Geometry
# inferred from the prepared 20 mm square stool brace, wall not measured.
STOOL = (0.,.004,STEEL*AREA_M6/.025,192*STEEL*(.020*.0012**3/12)/.0176**3,.15)


METRIC_MODELS = ('metric_stud', 'metric_nut', 'metric_stool', 'cross_screw',
                 'hex_bolt', 'socket_screw', 'shoulder_stud', 'clamp_screw')


def _body_of(engine, objects, obj, insert):
    if insert is not None:
        return insert
    if 'mass' in obj or obj.get('thread_fixed'):
        return engine.bodies[engine.names.index(obj['name'])]
    if len([o for o in objects if 'mass' not in o]) != 1 or any(obj['at']) or set(obj) - {'model', 'name', 'at', 'friction', 'thread_mu', 'bearing', 'seat'}:
        return None
    return engine.bodies[0]


def configure(engine):
    objects = engine.sim.scene['objects']
    diameters = {}
    pending_seats = []
    # A captive insert may move with a flexure. Its body frame, not the
    # assembly frame, places the thread. Keep the separate shoulder contact.
    parts = [(o, None) for o in objects]
    for owner in objects:
        for joint, spec in owner.get('joints', {}).items():
            name = f"{owner['name']}/{joint}"
            if name not in engine.names:
                continue
            jb = engine.bodies[engine.names.index(name)]
            if 'thread' not in spec and not jb.get('model_thread'):
                continue
            parts.append((spec, jb))

    for obj, insert in parts:
        b = _body_of(engine, objects, obj, insert)
        model_spec = b.get('model_thread') if b is not None else None
        spec_m = obj.get('model') if insert is None else None
        mname, mkw = ((spec_m, {}) if isinstance(spec_m, str) else spec_m) if spec_m is not None else (None, {})

        if 'thread' in obj and model_spec is not None:
            raise ValueError(f"{obj.get('name', '?')}: thread geometry lives in the model; remove duplicate thread= from the sim")

        if model_spec is not None:
            kw = to_engine(model_spec)
            if 'prevailing' in obj:
                kw['prevailing'] = obj['prevailing']
            name = 'metric_nut' if kw.get('internal') else 'metric_stud'
            if mname in ('metric_stool', 'shoulder_stud', 'clamp_screw', 'hex_bolt', 'cross_screw'):
                name = mname
            has_spec = True
        elif 'thread' in obj:
            kw = obj['thread']
            name = 'metric_nut' if kw.get('internal') else 'metric_stud'
            has_spec = True
        else:
            kw = mkw
            name = mname
            has_spec = False

        if name not in METRIC_MODELS:
            continue
        if insert is not None and (not kw.get('internal') or 'bearing' in obj or 'seat' in obj):
            raise ValueError('A joint insert requires an internal thread with a separate seat')
        if 'fit' in obj:
            raise ValueError('Specify the size on the metric model itself')
        if b is None:
            raise ValueError('Only a single fixed fastener at the world origin can share the static mesh')

        if 'thread_mu' in obj:
            b['thread_mu'] = obj['thread_mu']
        if has_spec:
            if 'prevailing' in kw:
                if kw.get('internal') or not 0 <= kw['prevailing'] < float('inf'):
                    raise ValueError('Prevailing torque needs a male thread and a finite nonnegative torque')
                b['prevailing'] = kw['prevailing']
            b['zthread'] = kw.get('z', 0.)
            b['thread_grid'] = kw.get('grid', (0., 0.))
            b['thread_xy'] = kw.get('xy', (0., 0.))
            b['thread_down'] = kw.get('down', False)
            b['slope'] = kw.get('slope', 1 / sqrt(3))
            if 'face_z' in kw:
                b['face_z'] = kw['face_z']
            if 'bearing' in obj:
                b['bearing'] = obj['bearing']
            elif 'seat' in obj:
                pending_seats.append((b, obj['seat']))

        if 'ridge' in kw:
            b['ridge'] = kw['ridge']
            if 'pilot' in kw:
                if kw['internal'] or not 0 < kw['pilot'] < float('inf'):
                    raise ValueError('A pilot extends the male thread core by a positive length')
                b['pilot'] = kw['pilot']
            b['screw'] = (-1 if kw['internal'] else 1) * kw['pitch'], kw['tip'], kw['span']
            continue

        p = kw.get('pitch', .001)
        d = kw.get('d', .006)
        if diameters.setdefault(p, d) != d:
            raise ValueError('Metric parts sharing a pitch must have the same nominal diameter')
        r = d / 2 - 3 * sqrt(3) * p / 16
        if name == 'metric_stool':
            b.update(screw=(p, r, kw.get('length', .008)), zthread=kw.get('z', .025), bearing=obj.get('bearing', STOOL))
            continue
        if name in ('shoulder_stud', 'clamp_screw', 'hex_bolt', 'cross_screw'):
            b['bearing'] = obj.get('bearing', RIG)
        if name != 'metric_nut':
            b['screw'] = p, r, kw.get('length', .01)
        else:
            b['screw'] = -p, r + kw.get('play', .00015), kw.get('height', .005)

    for b, st in pending_seats:
        if 'ridge' not in b or b['screw'][0] <= 0:
            raise ValueError(f"{b['name']}: seat= requires a male ridge/arc thread")
        mp = b['screw'][0]
        mdown = b['ridge'][2]
        mates = [x for x in engine.bodies if 'ridge' in x and 'screw' in x and x['screw'][0] < 0
                 and abs(abs(x['screw'][0]) - mp) < 1e-7 and x['ridge'][2] == mdown]
        if not mates:
            raise ValueError(f"{b['name']}: seat= found no matching female thread for pitch={mp}")
        faces = [x['ridge'][-1] for x in mates]
        if max(faces) - min(faces) > 1e-5:
            raise ValueError(f"{b['name']}: seat= found female mates with differing face offsets: {faces}")
        seat_z = b['ridge'][-1] - faces[0]
        k = float(st['stiffness'])
        b['bearing'] = (seat_z, float(st['radius']), 2. * k, 2. * k, float(st.get('friction', .2)))
