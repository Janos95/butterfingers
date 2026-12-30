"""Models for Dimensions in metres."""

from models import kit as K
from models.kit import model


def pin(name, radius, low, high, mat, at=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, [(0, low), (radius, low), (radius, high), (0, high)], mat, n), at, rot)



@model
def store_key():
    steel = K.material('nickel', (.70, .68, .62), .27, .6)
    head = K.extrude('bow', K.subdivide(K.rounded_rect((-.011, -.0665), (.011, -.028), .003, 5), .0035),
                     -.00125, .00125, steel)
    K.cut(head, K.box('hole', (-.008, -.063, -.002), (.002, -.060, .002), steel))
    outline = [(-.0045, -.029), (.0045, -.029), (.0045, -.011)]
    for y, depth in zip([-.008, -.003, .002, .007, .012], [.0006, .0012, .0007, .0011, .0006]):
        outline += [(.0045, y-.002), (.0045-depth, y-.00045), (.0045-depth, y+.00045), (.0045, y+.002)]
    outline += [(.0045, .015), (.003, .017), (-.003, .017), (-.0045, .015)]
    return [head, K.extrude('blade', outline, -.00125, .00125, steel)]


@model
def store_lock():
    """Door and lever dimensions from store_room.py. A removable horizontal key."""
    from models.doors import hinged
    white = K.material('door', (.76, .83, .785))
    steel = K.material('plate', (.55, .54, .49), .29, .58)
    brass = K.material('plug', (.57, .50, .39), .32, .56)
    leaf = K.box('leaf', (-.089, 0, -.982), (.798, .045, 1.047), white)
    plate = K.box('plate', (-.034, -.012, -.139), (.034, 0, .195), steel, .003)
    for part in [leaf, plate]:
        K.cut(part, pin('clearance', .0096, -.020, .026, steel, rot=(-90, 0, 0)))
    plug = pin('plug', .0095, -.0136, .022, brass, rot=(-90, 0, 0))
    K.cut(plug, K.box('keyway', (-.00475, -.016, -.00147), (.00475, .018, .00147), brass))
    lever = K.group('lever', [pin('neck', .0095, .012, .063, steel, rot=(90, 0, 0)),
                              K.box('bar', (-.010, -.069, -.008), (.123, -.054, .014), steel, .005)])
    parts = [leaf, plate, plug, lever, K.box('jamb', (-.235, -.026, -.99), (-.092, .060, 1.17), white, .005),
             K.box('wall', (-2, 0, -.99), (-.235, .060, 1.5), white)]
    joints = dict(lever=hinged(lever, (0, 0, .0662), (-.733, 0.), axis=(0., -1., 0.)))
    for i, (y, depth) in enumerate(zip([-.008, -.003, .002, .007, .012], [.0006, .0012, .0007, .0011, .0006])):
        K.cut(plug, K.box(f'guide{i}', (.003, y-.0012, -.0012), (.011, y+.0012, .0012), brass))
        plunger = K.move(K.revolve(f'pin{i}', [(0, 0), (.00035, 0), (.001, .0008), (.001, .004), (0, .004)], brass, 16),
                         rot=(0, 90, 0))
        plunger.location = .003, y, 0
        parts.append(plunger)
        joints[plunger.name] = dict(joint='slide', axis=[1., 0., 0.], limits=[0., .002], q0=.00155-depth)
    return parts, joints
