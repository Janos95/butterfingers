"""Kitchen scissors and slotted blade cover in HD-EPIC P03. Dimensions in mm."""
from models import kit as K
from models.computer_and_scales import lamp, palette


def _coral():
    return K.material('shears_coral', (.76, .126, .071), .44)


def _plate(name, points, z0, z1, mat, r=0):
    return K.extrude(name, K.mm(points), z0*.001, z1*.001, mat, r*.001, 2)


@K.model
def kitchen_shears():
    steel, black = K.material('edge', (.63, .66, .67), .24, .74), palette()[0]
    side = [(-39, -12), (-29, -15), (-8, -9), (0, -9), (36, -.3), (100, -.3),
            (100, 1), (85, 3.2), (39, 8.7), (0, 9.2), (-14, 4), (-39, -4)]
    neck_pts = [(-55, -16), (-39, -23), (-17, -11), (-13, -5), (-32, -.9), (-55, -3)]
    parts = []
    for s in (1, -1):
        # Cutting edges overlap in plan; blades pass on either side of z = 0.
        zs = (.015, 1.98) if s > 0 else (-1.98, -.015)
        blade = _plate('blade', [(x, y*s) for x, y in side[::s]], *zs, steel, .07)
        loop = K.extrude('handle', K.rounded_rect((-.117, -.044), (-.03, -.0015), .020), -.0057, .0057, _coral(), .002, 3)
        K.cut(loop, K.extrude('inside', K.rounded_rect((-.107, -.036), (-.041, -.009), .013), -.012, .012, black))
        neck = _plate('neck', neck_pts, -5.7, 5.7, _coral(), 1)
        if s < 0:
            K.move(loop, rot=(180, 0, 0))
            K.move(neck, rot=(180, 0, 0))
        head = (K.disc('pivot', .0055, .00198, .00398, steel, 48, bevel=.00065, segments=2) if s > 0
                else K.disc('nut', .005, -.004, -.00198, steel, 48, bevel=.0005, segments=2))
        parts.append(K.group('upper' if s > 0 else 'lower', [blade, loop, neck, head]))
    return parts, dict(upper=dict(joint='hinge', axis=[0, 0, 1], q0=0., limits=[0., 1.08]))


@K.model
def slotted_sheath():
    red = _coral()
    shape = [(0, -12), (31, -12), (82, -6.2), (95, -3), (95, 3), (82, 6.2), (31, 12), (0, 12)]
    void = [(-2, -10.15), (31, -10.15), (80, -4.34), (93, -2.1), (93, 2.1), (80, 4.34), (31, 10.15), (-2, 10.15)]
    guard = _plate('guard', shape, -4.7, 4.7, red, .6)
    K.cut(guard, _plate('throat', void, -2.58, 2.58, red))
    for x in (24, 42, 60):
        K.cut(guard, _plate('vent', [(x-6, -5), (x-2, -5), (x+6, 5), (x+2, 5)], -8, 8, red))
    return [guard]


@K.model
def kitchen_prep_area():
    black, _, _, _, white, _ = palette()
    oak, ivory = K.material('maple', (.53, .32, .192), .52), K.material('cream', (.82, .77, .70), .53)
    parts = [lamp(), K.box('top', (-.66, -.31, -.038), (.715, .36, 0), oak, .003, 2),
             K.box('splash', (-.7, .358, -.29), (.74, .39, .9), white),
             K.box('scale', (-.362, .104, 0), (-.178, .282, .023), white, .01, 2),
             K.box('display', (-.293, .106, .023), (-.247, .126, .024), black),
             K.box('glass', (.288, -.226, 0), (.66, .303, .009), black, .003, 2),
             K.box('handle', (.192, .058, .038), (.41, .088, .056), black, .008, 2)]
    bowl = K.revolve('bowl', K.mm([(0, 0), (62, 0), (102, 82), (104, 94), (99, 94), (97, 83), (58, 5), (0, 5)]), ivory, 48)
    pan = K.revolve('pan', K.mm([(0, 0), (95, 0), (124, 48), (120, 48), (91, 4), (0, 4)]), black, 48)
    parts += [K.move(bowl, (-.27, .201, .023)), K.move(pan, (.488, .073, .009)),
              K.disc('roll', .053, 0, .219, ivory, 48, (-.481, .231, 0), bevel=.002, segments=2)]
    parts += [K.box('tile', K.mm((-690, 354, j*101)), K.mm((725, 358, j*101+99)), ivory, .00075, 2) for j in range(4)]
    parts += [K.box('cabinet', K.mm((-680+350*j, 206, 408)), K.mm((-334+350*j, 355, 890)), ivory, .003, 2) for j in range(4)]
    return parts
