"""The IRIS steel kitchenette, June 12."""
from math import radians
import numpy as np

from models import kit as K
from models.valve_and_sink import _bar_handle, _birch_wood


def _grid_box(name, lo, hi, mat, step=.008):
    import bmesh
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    nx, ny, nz = (max(1, int(np.ceil((b - a) / step))) for a, b in zip(lo, hi))
    xs, ys, zs = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1), np.linspace(z0, z1, nz + 1)
    bm, verts = bmesh.new(), {}
    def v(i, j, k):
        key = (i, j, k)
        if key not in verts:
            verts[key] = bm.verts.new((float(xs[i]), float(ys[j]), float(zs[k])))
        return verts[key]
    for i in range(nx):
        for j in range(ny):
            bm.faces.new((v(i, j, 0), v(i, j + 1, 0), v(i + 1, j + 1, 0), v(i + 1, j, 0)))
            bm.faces.new((v(i, j, nz), v(i + 1, j, nz), v(i + 1, j + 1, nz), v(i, j + 1, nz)))
    for i in range(nx):
        for k in range(nz):
            bm.faces.new((v(i, 0, k), v(i + 1, 0, k), v(i + 1, 0, k + 1), v(i, 0, k + 1)))
            bm.faces.new((v(i, ny, k), v(i, ny, k + 1), v(i + 1, ny, k + 1), v(i + 1, ny, k)))
    for j in range(ny):
        for k in range(nz):
            bm.faces.new((v(0, j, k), v(0, j, k + 1), v(0, j + 1, k + 1), v(0, j + 1, k)))
            bm.faces.new((v(nx, j, k), v(nx, j + 1, k), v(nx, j + 1, k + 1), v(nx, j, k + 1)))
    return K._object(name, bm, mat)


@K.model
def steel_sink():
    """Origin on the hinge at counter height. x along the fronts, y into cabinet."""
    steel = K.material('brushed', (.63,.63,.64), .36, .85)
    chrome = K.material('bar', (.76,.76,.78), .2, .94)
    birch = K.material('birch', image=_birch_wood(K.TEX/'window_sink_birch.jpg'))
    wall = K.material('plaster', (.84,.84,.82), .7)
    dark = K.material('black', (.07,.07,.08), .42)
    tile = K.material('tile', (.62,.61,.56), .58)
    light = K.material('lamp', (1,.99,.95), emit=15)
    parts = []

    def box(name, low, high, mat, bevel=.001):
        ob = K.box(name, low, high, mat, bevel, 2)
        if mat == birch:
            K.box_uv(ob, .65)
        parts.append(ob)

    top = K.box('counter', (-.04,-.026,-.033), (1.72,.63,0), steel, .002, 2)
    K.cut(top, K.extrude('bowl', K.rounded_rect((.074,.059), (.85,.526), .016), -.08,.05,steel))
    parts.append(top)
    box('lip', (-.04,.607,.0003), (1.72,.63,.108), steel)
    box('bottom', (.069,.054,-.238), (.855,.531,-.231), steel)
    for x in (.069,.85):
        box('end', (x,.054,-.2307), (x+.005,.531,-.0384), steel)
    for y in (.054,.526):
        box('side', (.0744,y,-.2307), (.8496,y+.005,-.0384), steel)
    tap = K.smooth([(.46,.568,.0005),(.46,.568,.22),(.46,.535,.295),
                    (.46,.445,.312),(.46,.38,.27),(.46,.365,.201)], 6)
    parts.append(K.sweep('tap', tap, K.circle(.011,16), chrome))
    box('floor', (-2,-2.5,-.96), (2.4,.65,-.90), tile, 0)
    box('wall', (-2,.631,-.899), (2.4,.68,1.7), wall)
    box('partition', (-.107,-.03,-.899), (-.043,.63,1.6), wall)
    box('ceiling', (-2,-2.5,1.701), (2.4,.68,1.76), wall)
    box('light', (.1,-.86,1.68), (1.25,-.38,1.7), light)
    box('leftwall', (-2,-2.5,-.899), (-1.9,.63,1.7), wall)
    box('room', (-1.899,-2.5,-.899), (2.4,-2.46,1.7), wall)
    box('rightwall', (2.34,-2.45,-.899), (2.4,.63,1.7), wall)
    box('rail', (-.02,.016,-.13), (.885,.042,-.034), wall)
    box('plinth', (-.02,.05,-.898), (1.71,.60,-.79), dark)
    box('base', (-.02,.018,-.789), (.885,.60,-.764), wall)
    box('jamb', (-.02,.016,-.763), (-.001,.60,-.131), wall)
    box('sidecase', (.888,.016,-.789), (1.71,.60,-.034), birch)
    for i,(a,b) in enumerate(((.439,.883),(.89,1.289),(1.295,1.71))):
        box('panel', (a,-.009,-.76), (b,.009,-.037), birch, .002)
        parts.append(_bar_handle(f'pull{i}', a+.036,a+.19,-.0105,-.092,chrome))
    box('dispenser', (.865,.44,.32), (1.15,.60,.63), dark, .012)
    box('towel', (.935,.435,.114), (1.10,.439,.34), wall)
    box('toaster', (1.252,.17,.0003), (1.702,.59,.278), steel, .009)
    box('glass', (1.27,.162,.042), (1.682,.169,.245), dark)
    door = _grid_box('front', (0,-.009,-.76), (.425,.009,-.037), birch, .008)
    K.box_uv(door, .65)
    bar = _bar_handle('handle', .235,.389,-.0105,-.092,chrome)
    return K.cut_up(parts)+[K.gather('door', [door, bar])], dict(
        door=dict(joint='hinge', axis=[0,0,-1], limits=[0.,radians(90)], q0=0.))


@K.model
def steel_sink_mixer():
    """May 24 IRIS kitchen. The lever pivots at the crown, toward the sink."""
    from models.valve_and_sink import white_sink_kitchen
    parts, _ = white_sink_kitchen(plate=False)
    parts = [p for p in parts if p.name not in ('tap_base', 'tap_lever', 'tap')]
    chrome = K.material('mixer', (.81,.82,.83), .17, .93)
    parts.append(K.revolve('valve', [(0,0),(.029,0),(.029,.008),(.024,.012),
        (.024,.103),(.021,.116),(.016,.12),(0,.12)], chrome, 32))
    line = K.smooth([(0,-.019,.067), (0,-.08,.085), (0,-.205,.116),
                     (0,-.249,.117), (0,-.261,.093)], 6)
    parts.append(K.move(K.sweep('spout', line, K.circle(.012, 18), chrome,
                               up=(0,0,1)), rot=(0,0,9)))
    cap = K.revolve('hub', [(0,0),(.024,0),(.026,.005),(.026,.020),
                            (.022,.023),(0,.023)], chrome, 32)
    grip = K.box('paddle', (-.018,-.104,.015),(.018,-.002,.023),chrome,.0038,3)
    lever = K.gather('lever', [cap, grip])
    return parts+[lever], dict(lever=K.hinged(lever, (0,0,.121),
        (0.,radians(21)), radians(21), (-1.,0.,0.)))
