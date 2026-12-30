"""ATV linkage adapted from the ATV scene. Dimensions in metres."""
from math import pi

from models import kit as K
from models.kit import model


def pin(name, radius, low, high, mat, at=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, [(0, low), (radius, low), (radius, high), (0, high)], mat, n), at, rot)


@model
def shift_linkage():
    steel = K.material('galvanized', (.58, .56, .49), .35, .6)
    black = K.material('joint', (.055, .047, .04), .55)
    anchor = pin('anchor', .013, .009, .080, black, rot=(-90, 0, 0))
    swivel = pin('swivel', .009, -.010, .010, steel)
    rod = pin('rod', .005, .008, .413, steel, rot=(0, 90, 0))
    end = pin('end', .010, -.009, .009, black, rot=(-90, 0, 0))
    end.location = .420, 0, 0
    # Pin centre at rod end, lever on the engine side of the rod end.
    eye = K.move(K.revolve('eye', [(.00675, .010), (.012, .010), (.012, .022),
                                    (.00675, .022), (.00635, .0216), (.00635, .0104)], steel, 48),
                 (0, 0, -.056), (-90, 0, 0))
    web = K.extrude('web', K.subdivide(K.rounded_rect((-.008, -.047), (.008, .007), .003, 3), .004),
                    .011, .021, steel, axes='xzy')
    lever = K.group('lever', [eye, web, pin('axle', .004, -.012, .023, steel, rot=(-90, 0, 0))])
    lever.location = end.location
    def pivot(axis, limits, **kw):
        return dict(joint='hinge', axis=axis, limits=limits, **kw)
    return [anchor, swivel, rod, end, lever], dict(
        swivel=pivot([0, 0, 1], [-.20, .05], q0=-.09),
        rod=pivot([0, 1, 0], [-.22, .06], q0=.06, on='swivel'),
        end=pivot([1, 0, 0], [-.48, .48], on='rod'),
        lever=pivot([0, 1, 0], [-2*pi, 2*pi], on='end'))


@model
def atv_motor():
    alloy = K.material('casting', (.46, .44, .41), .43, .48)
    black = K.material('frame', (.03, .029, .032), .32, .35)
    steel = K.material('selector', (.29, .25, .19), .33, .7)
    parts = [K.move(K.revolve('shaft', [(0, .004), (.0055, .004), (.006, .0045), (.006, .026), (0, .026)], steel, 48),
                    (.420, 0, .204), (-90, 0, 0)),
             pin('boss', .021, .025, .060, alloy, (.420, 0, .204), (-90, 0, 0)),
             pin('case', .115, .034, .250, alloy, (.222, 0, .139), (-90, 0, 0), 56),
             pin('cover', .088, .022, .045, black, (.222, 0, .139), (-90, 0, 0), 48),
             K.box('gearbox', (.260, .053, .055), (.478, .25, .241), alloy, .023),
             K.box('mount', (-.04, .080, .084), (.135, .24, .22), black, .015)]
    for i in range(6):
        z = .075+i*.012
        parts.append(K.box(f'fin{i}', (.342, .037, z), (.464, .059, z+.004), alloy, .001))
    for i, line in enumerate([[(-.04, -.016, .005), (.49, -.016, .005), (.60, -.016, .15)],
                              [(.035, -.037, .374), (.325, -.037, .313), (.552, -.037, .203)],
                              [(.50, -.016, .018), (.555, -.016, .21), (.595, -.016, .39)]]):
        parts.append(K.sweep(f'rail{i}', line, K.circle(.014, 16), black, up=(0, 1, 0)))
    return [K.group('casting', parts)], dict(casting=dict(joint='slide',axis=[0,1,0],limits=[0.,0.]))

