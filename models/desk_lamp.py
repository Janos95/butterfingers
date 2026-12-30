"""Desk lamp. Dimensions in millimetres except at the kit boundary."""
from models import kit as K
from models.kit import model

def m(v):
    return tuple(x/1000 for x in v)


def box(name, lo, hi, mat, r=0):
    return K.box(name, m(lo), m(hi), mat, r/1000, 2)

@model
def lamp_bench():
    return [box('table', (-800,-600,-32), (800,600,0), K.material('maple', (.61,.45,.29))),
            box('light', (-480,-460,1050), (480,280,1070), K.material('lamp', (1,.98,.95), emit=14.)),
            box('wall', (-900,600,-800), (900,625,1300), K.material('wall', (.75,.74,.71)))]



def chair_part(name, source='chair'):
    """CLVR Lab @ KAIST FurnitureBench lamp OBJ data, MIT, see furniture_bench/LICENSE.
    Numeric vertex/triangle arrays in desk_lamp.npz. Fill missing tag faces.
    """
    import bmesh
    import numpy as np
    from pathlib import Path
    with np.load(Path(__file__).with_name('desk_lamp.npz')) as data:
        bm = bmesh.new()
        v = [bm.verts.new(p) for p in data[name]]
        for t in data[name+'Faces']:
            bm.faces.new([v[k] for k in t])
    bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=2e-5)
    bmesh.ops.holes_fill(bm,edges=[e for e in bm.edges if e.is_boundary],sides=0)
    return K._object(name,bm,K.material('print',(.85,.86,.84)))

@model
def desk_lamp(part='base'):
    from math import pi, sqrt
    from models.threads import arc_ridge
    ob = K.move(chair_part('lamp_'+part, 'lamp'), rot=(-90 if part != 'bulb' else 90, 0, 0))
    mat = ob.data.materials[0]
    p = .009375
    slope = .003125 / sqrt(.004125**2 - .003125**2)
    if part == 'base':
        # Drop the original CAD swept coil component (r in [11.2, 15.1], z in [18.9, 41.5])
        K.strip_components(ob, lambda vs: max((v.co.x**2 + v.co.y**2)**.5 for v in vs) < .016 and min(v.co.z for v in vs) > .018)
        th = arc_ridge('thread', .0125, -.0013125, .0019375, p, 2., -pi/2, .0208, mat,
                       fade=p/12., slope=slope, down=True, face=.0458, foot=.0008)
        return [ob, th]
    if part == 'bulb':
        # Drop the original CAD swept coil component (r in [7.8, 12.2], z in [-42.9, -19.8])
        K.strip_components(ob, lambda vs: max((v.co.x**2 + v.co.y**2)**.5 for v in vs) < .013 and max(v.co.z for v in vs) < -.018)
        th = arc_ridge('thread', .010, .0021875, .0021875, p, 2., pi/2, -.04075, mat,
                       fade=p/12., slope=slope, down=True, face=-.022, pilot=.00825, foot=.0008)
        return [ob, th]
    return [ob]


@model
def desk_fence():
    white = K.material('fence',(.9,.9,.89))
    return [box('front',(-295,-156,0),(295,-146,33),white),
            box('right',(195,-146,0),(205,-36,32),white),
            box('left',(-205,-146,0),(-195,-36,32),white)]

