"""Models for Dimensions in metres."""

from models import kit as K
from models.kit import model


def pin(name, radius, low, high, mat, at=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, [(0, low), (radius, low), (radius, high), (0, high)], mat, n), at, rot)



@model
def grip_pad():
    black = K.material('black', (.038, .041, .045))
    blue = K.material('blue', (.019, .61, .81))
    steel = K.material('track', (.26, .27, .28), .42, .45)
    parts = [K.box('spine', (-.049, -.040, .008), (.049, .036, .018), black, .003),
             K.box('bridge', (-.025, -.049, .017), (.023, .049, .037), black, .003),
             K.box('left', (-.060, -.051, .019), (-.025, .051, .035), blue, .007),
             pin('stick', .008, .034, .043, black, (-.044, .022, 0))]
    for i, s in enumerate([-1, 1]):
        parts.append(K.extrude(f'handle{i}', K.rounded_rect((s*.049-.019, -.061), (s*.049+.019, .039), .018),
                               0, .0189, black, .005))
    # C channel opens at +Y. Pocket in its back receives the sliding tooth.
    back = K.box('back', (.023, -.046, .022), (.025, .046, .032), steel)
    K.cut(back, K.box('pocket', (.022, .032, .025), (.026, .037, .029), steel))
    parts += [back, K.box('stop', (.025, -.046, .022), (.030, -.044, .032), steel)]
    for i, s in enumerate([-1, 1]):
        z = .027+s*.0045
        parts.append(K.box(f'edge{i}', (.025, -.044, z-.0005), (.030, .046, z+.0005), steel))
        z = .027+s*.0031
        parts.append(K.box(f'lip{i}', (.028, -.044, z-.0009), (.030, .046, z+.0009), steel))
    return parts


@model
def red_pad():
    red = K.material('red', (.99, .045, .11))
    black = K.material('charcoal', (.057, .059, .065))
    grey = K.material('runner', (.26, .26, .28), .39, .5)
    body = K.extrude('pad', K.subdivide(K.rounded_rect((-.017, -.051), (.017, .051), .008), .004), -.008, .008, red, .001)
    tongue = K.box('tongue', (-.0227, -.0438, -.0037), (-.0203, .044, .0037), grey)
    K.cut(tongue, K.box('window', (-.023, .0322, -.0019), (-.019, .0368, .0019), grey))
    neck = K.box('neck', (-.0203, -.0438, -.0019), (-.017, .044, .0019), grey)
    K.cut(neck, K.box('travel', (-.021, .0322, -.002), (-.0192, .0368, .002), grey))
    parts = [body, tongue, neck,
             pin('stick', .008, .008, .015, black, (0, -.010, 0))]
    for i, (x, y) in enumerate([(0, .034), (.008, .026), (0, .018), (-.008, .026), (-.007, -.032)]):
        parts.append(pin(f'button{i}', .0034, .008, .010, black, (x, y, 0), n=16))
    bolt = K.extrude('tooth', [(-.0216, .0325), (-.0209, .0325), (-.0209, .0365),
                               (-.0239, .0365), (-.0239, .035)], -.0016, .0016, grey)
    parts.append(bolt)
    return parts, dict(tooth=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .00145], q0=0.))


@model
def wrist_strap():
    return [K.box('slider', (-.049, -.006, 0), (.049, .006, .010), K.material('strap', (.034, .035, .04)), .003)]
