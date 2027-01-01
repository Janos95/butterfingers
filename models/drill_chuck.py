"""Vertical drill in a bench cradle. All lengths in mm."""
from math import pi

from models import kit as K
from models.computer_and_scales import lamp


def _paints():
    return [K.material('borer_'+n, c, .38, m) for n, c, m in (
        ('case', (.05, .45, .54), 0), ('rubber', (.115, .13, .15), 0), ('steel', (.74, .77, .81), .72),
        ('red', (.86, .17, .08), 0), ('brass', (.98, .68, .26), .52), ('white', (.91, .89, .85), 0),
        ('blue', (.09, .28, .56), 0))]


@K.model
def keyless_drill():
    a, b, c, d, _, w, _ = _paints()
    nose = [(9.75, 90), (12, 90), (12, 130), (11, 133), (9.75, 133)]
    sleeve = [(12.8, 91), (22, 91), (22, 121), (17, 128), (12.8, 128)]
    p = [K.disc('bumper', .029, 0, .011, b, 48, bevel=.002, segments=2),
         K.disc('motor', .028, .011, .069, a, 48, bevel=.003, segments=2),
         K.disc('gearbox', .025, .069, .084, b, 48, bevel=.001, segments=2),
         K.disc('band', .024, .084, .090, c, 48),
         K.revolve('nose', K.mm(nose), c, 48), K.revolve('sleeve', K.mm(sleeve), b, 64)]
    joints = dict(sleeve=dict(joint='hinge', axis=[0., 0., 1.], limits=[-3.3, 2.65]))
    tooth_p = K.mm([(4, -.94), (7.5, -3.5), (7.5, 3.5), (4, .94)])
    for i in range(3):
        n = f'tooth{i}'
        tooth = K.extrude(n, tooth_p, .0901, .1325, c, .00012, 2)
        tooth.rotation_euler.z = 2*pi*i/3
        p.append(tooth)
        joints[n] = dict(joint='slide', axis=[1., 0., 0.], limits=[-.0024, .00195])
    p += [K.box('grip', (.023, -.017, .020), (.118, .017, .056), a, .006, 2),
          K.box('rubber', (.043, -.0175, .019), (.103, .0175, .055), b, .005, 2),
          K.box('trigger', (.033, -.012, .055), (.055, .012, .067), d, .002, 2),
          K.box('foot', (.114, -.030, .002), (.135, .030, .086), a, .003, 2),
          K.box('stop', (.135, -.030, .001), (.152, .030, .006), b, .001, 2)]
    for s in (-1, 1):
        p += [K.box('guide', K.mm((135, s*28-2, 6)), K.mm((149, s*28+2, 86)), b, .0005, 2),
              K.box('lip', K.mm((145, s*23-3, 6)), K.mm((149, s*23+3, 86)), b, .0004, 2),
              K.box('label', K.mm((64, s*17.5-.3, 30)), K.mm((93, s*17.5+.3, 42)), w, .0002, 2)]
    # Sliding spring-loaded dog: upper ramp depressed by the pack edge.
    p.append(K.extrude('dog', K.mm([(135, 14), (142, 14), (142, 16), (135, 24)]), -.008, .008, d, .00035, 2, 'xzy'))
    joints['dog'] = dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .006])
    return p, joints


def _bit(r, h):
    _, b, c, _, g, *_ = _paints()
    return [K.disc('shank', r*.001, 0, .041, c, 48, bevel=.0002, segments=2),
            K.revolve('tip', K.mm([(0, 41), (r, 41), (r, h-2), (0, h)]), g if r < 3 else b, 32)]


@K.model
def keyless_old():
    return _bit(4, 99)


@K.model
def keyless_new():
    return _bit(2.5, 83)


@K.model
def keyless_bench():
    _, b, c, d, g, w, _ = _paints()
    p = [lamp(), K.box('top', (-.63, -.413, -.03), (.63, .42, 0), w, .003, 2),
         K.box('wall', (-1.2, .43, -.7), (1.2, .445, 1.2), w),
         K.box('bin', (-.244, -.222, 0), (-.085, .022, .003), g, .001, 2),
         K.box('shelf', (-.52, .263, 0), (.52, .41, .015), c, .002, 2),
         K.box('meter', (-.142, .27, .015), (.112, .406, .158), w, .004, 2),
         K.box('screen', (-.124, .267, .072), (.018, .27, .14), b, .001, 2)]
    for s in (-1, 1):
        p += [K.box('rim', K.mm((-164.5+s*77-2.5, -222, 3)), K.mm((-164.5+s*77+2.5, 22, 23)), g, .001, 2),
              K.box('rim', K.mm((-239, -100+s*119.5-2.5, 3)), K.mm((-90, -100+s*119.5+2.5, 23)), g, .001, 2)]
    p += [K.disc('dial', .015, 0, .014, b, 48, (x*.001, .27, .042), (90, 0, 0), .001, 2) for x in (-98, -44, 10, 64)]
    p += [K.disc('dial', .015, 0, .014, d, 48, (.067, .27, z*.001), (90, 0, 0), .001, 2) for z in (85, 126)]
    return p


@K.model
def keyless_pack():
    a, b, _, d, _, w, _ = _paints()
    return [K.box('cells', (-.010, -.029, 0), (.022, .029, .086), b, .002, 2),
            K.box('neck', (-.016, -.0188, 0), (-.010, .0188, .086), b, .0005, 2),
            K.box('tongue', (-.022, -.025, 0), (-.016, .025, .0058), a, .00045, 2),
            K.box('tongue', (-.022, -.025, .021), (-.016, .025, .086), a, .00045, 2),
            *[K.box('web', K.mm((-22, s*18-7, 5.8)), K.mm((-16, s*18+7, 21)), a, .00044, 2) for s in (-1, 1)],
            K.box('label', (.022, -.022, .020), (.0224, .022, .064), w, .0002, 2),
            K.box('stripe', (.0224, -.022, .048), (.0226, .022, .059), d),
            K.box('catch', (-.010, -.014, .086), (.009, .014, .090), d, .001, 2)]


@K.model
def keyless_rack():
    _, b, _, _, _, _, l = _paints()
    return [K.box('foot', (-.032, -.030, 0), (.032, .030, .005), l, .002, 2),
            K.tube('socket', .00285, .010, .005, .037, b, 32),
            *[K.tube('socket', .005, .009, .005, .037, b, 32, (x*.001, 0, 0)) for x in (-22, 22)]]
