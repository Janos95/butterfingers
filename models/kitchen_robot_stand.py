"""Furniture and rooms of the DROID recordings. Heights are those of the recording: z = 0 is where the arm stands."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.kit import TEX, model


def _strips(path, light, dark, rows=16, cuts=3, seed=5, streak=.5):
    """Boards or glued staves along u, each with its own tone."""
    n = 1536
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    row = y*rows//n
    u = (x/n+r.random(rows)[row]) % 1
    tone = r.random((rows, cuts))[row, (u*cuts).astype(int)]
    fine, long = T._noise(n, n, (260, 7), 3), T._noise(n, n, (60, 3), 4)
    rgb = T._mix(dark, light, np.clip(.65*tone+streak*(long-.5)+.30*(fine-.5)+.2, 0, 1))
    seam = np.minimum(y % (n/rows), u*cuts % 1*n/cuts*1.)
    return T._save(path, rgb*(1-.22*(seam < 1.6))[..., None])


def _maple(path):
    return _strips(path, [.90, .74, .50], [.78, .59, .36], 22, 3, 5)


def _oak_floor(path):
    return _strips(path, [.74, .52, .27], [.55, .35, .15], 18, 2, 8)


def _pine(path):
    return _strips(path, [.93, .79, .58], [.87, .69, .46], 5, 1, 9, .9)


def slab(name, lo, hi, mat, scale, r=.003, along=0):
    """A box with a tiled picture whose grain runs along x or y."""
    ob = K.box(name, lo, hi, mat, r, 2)
    K.box_uv(ob, scale)
    if along:
        for d in ob.data.uv_layers['UVMap'].data:
            d.uv = d.uv[1], d.uv[0]
    return ob


def handle(name, y0, y1, z, out, mat, r=.0055):
    """Bent rod in front (-x) of a drawer."""
    line = [(.002, y0, z), (-out+.012, y0, z), (-out+.004, y0+.003, z), (-out, y0+.012, z), (-out, y1-.012, z), (-out+.004, y1-.003, z), (-out+.012, y1, z), (.002, y1, z)]
    return K.sweep(name, K.smooth(line, 3), K.circle(r, 14), mat, (0, 0, 1))


def knife(name, x, y, z, yaw, blade=.17, grip=.115, wide=.030, teeth=False):
    """Kitchen knife lying flat, the handle towards -x."""
    steel, black = K.material('steel_blade', (.72, .73, .74), .25, .8), K.material('knife_black', (.045, .045, .05), .4)
    b = K.extrude(f'{name}_blade', [(0, -wide*.45), (blade*.75, -wide*.45), (blade, wide*.30), (blade*.6, wide*.5), (0, wide*.5)], 0, .0022, steel, .0004, 1)
    h = K.extrude(f'{name}_grip', [(-grip, -.011), (-grip+.012, -.015), (-.03, -.011), (.004, -.012), (.004, .012), (-grip+.006, .011)], -.0065, .0085, black, .003, 2)
    parts = [b, h]
    for i in range(3):
        parts.append(K.box(f'{name}_rivet_{i}', (-.026-.032*i-.003, -.003, .0084), (-.026-.032*i+.003, .003, .0092), steel, .0003, 1))
    for p in parts:
        K.move(p, rot=(0, 0, yaw))
        K.move(p, (x, y, z))
    return parts


def _tool(name, path, half, mat, up=(0, 0, 1)):
    """Rod with a changing oval section (half width, half thickness) along a 3D path."""
    P = K.smooth(path, 4)
    s = np.linspace(0, len(half)-1, len(P))
    W, H = (np.interp(s, range(len(half)), [h[k] for h in half]) for k in (0, 1))
    from mathutils import Vector
    loops = []
    for i, p in enumerate(P):
        t = (P[min(i+1, len(P)-1)]-P[max(i-1, 0)]).normalized()
        v = t.cross(Vector(up)).normalized()
        n = v.cross(t)
        loops.append([p+v*(W[i]*cos(a))+n*(H[i]*sin(a)) for a in (2*pi*k/20 for k in range(20))])
    return K.loft(name, loops, mat)


@model
def robot_stand(x0=-.75, x1=.096, half=.252, ground=-.7065):
    """The rolling table of the arm: aluminium profiles on a wooden top. The arm stands on it at z = 0."""
    alu, wood = K.material('profile', (.70, .71, .72), .35, .7), K.material('stand_top', (.60, .42, .25), .5)
    dark = K.material('stand_steel', (.05, .05, .055), .5)
    parts = [K.box('board', (x0-.02, -half-.05, -.072), (x1+.006, half+.030, -.0452), wood, .002, 2)]
    for i, y in enumerate((-half, -.14, -.045, .005, .100, half-.045)):
        parts.append(K.box(f'rail_{i}', (x0+.05, y, -.045), (x1-.0452, y+.045, -.0006), alu, .002, 1))
    parts += [K.box(f'cross_{i}', (x, -half, -.045), (x+.045, half, -.0006), alu, .002, 1) for i, x in enumerate((x0+.0048, x1-.045))]
    for i, (a, b) in enumerate(((x0+.04, -half), (x0+.04, half-.06), (x1-.06, -half), (x1-.06, half-.06))):
        parts.append(K.box(f'foot_{i}', (a, b, ground), (a+.05, b+.05, -.0721), dark, .002, 1))
    return parts


@model
def old_kitchen(ground=-.72, x0=-2.2, x1=2.3, y0=-2.15, y1=1.30, h=1.75):
    """Small old kitchen: oak floor, cream walls, a tiled counter with a sink under a window, painted cupboards and drawers."""
    floor = K.material('oak_boards', rough=.35, image=_oak_floor(TEX/'oak.jpg'))
    cream, paint = K.material('cream_wall', (.86, .84, .74), .8), K.material('cupboard_paint', (.80, .81, .72), .45)
    tile, knob, edge = K.material('counter_tile', (.90, .91, .90), .25), K.material('knob', (.55, .50, .42), .3, .7), K.material('counter_edge', (.80, .78, .56), .4)
    lamp, sky = K.material('tube', (1., .985, .95), .5, emit=22.), K.material('window_bright', (.93, .96, 1.), .3, emit=2.2)
    parts = [slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), floor, 1.15, 0),
             K.box('wall_left', (x0-.1, y0, ground), (x0, y1+.1, h), cream), K.box('wall_right', (x1, y0, ground), (x1+.1, y1+.1, h), cream),
             K.box('wall_front', (x0, y0-.1, ground), (x1, y0, h), cream), K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), cream),
             K.box('wall_back', (x0, y1, ground), (x1, y1+.1, h), cream),
             K.box('window', (-1.6, y1-.012, .42), (.35, y1-.0002, 1.35), sky), K.box('splash', (x0, y1-.010, .1802), (1.45, y1-.0002, .4198), tile)]
    f = .665                                             # face of the cupboards
    parts.append(K.box('cupboards', (x0+.001, f, ground+.0002), (1.40, y1-.0104, .1398), paint))
    parts.append(K.box('worktop', (x0+.001, f-.030, .140), (1.45, y1-.0104, .180), tile, .004, 2))
    parts.append(K.box('worktop_edge', (x0+.001, f-.036, .142), (1.45, f-.0301, .176), edge, .002, 1))
    for i, (z0, z1) in enumerate(((-.090, .095), (-.285, -.105), (-.480, -.300), (-.700, -.495))):
        parts.append(K.box(f'drawer_front_{i}', (.195, f-.018, z0), (.735, f-.0002, z1), paint, .005, 2))
        parts.append(K.move(K.revolve(f'knob_{i}', [(0, 0), (.006, 0), (.006, .012), (.015, .018), (.013, .027), (0, .030)], knob, 24), rot=(90, 0, 0)))
        K.move(parts[-1], (.465, f-.0182, (z0+z1)/2))
    parts.append(K.box('sink_door', (-.36, f-.018, -.55), (.16, f-.0002, .01), paint, .005, 2))
    parts += [K.box('wall_cupboard', (.42, y1-.34, .62), (1.40, y1-.0104, 1.60), paint, .004, 2), K.box('cupboard_door_a', (.43, y1-.358, .63), (.905, y1-.3402, 1.59), paint, .005, 2),
              K.box('cupboard_door_b', (.915, y1-.358, .63), (1.39, y1-.3402, 1.59), paint, .005, 2)]
    tub = K.box('storage_box', (.52, y1-.42, .1803), (1.05, y1-.08, .44), K.material('storage_clear', (.62, .65, .68), .2), .02, 3)
    parts += [tub, K.box('dish_rack', (.02, y1-.40, .1803), (.42, y1-.12, .30), K.material('rack_black', (.10, .10, .11), .5), .01, 2)]
    parts += [K.box('stool_top', (.86, y0+.10, -.27), (1.22, y0+.42, -.235), K.material('stool_black', (.05, .05, .055), .4), .003, 2)]
    parts += [K.box(f'stool_leg_{i}', (x, y, ground+.0002), (x+.035, y+.035, -.2702), K.material('stool_black', (.05, .05, .055), .4)) for i, (x, y) in enumerate(((.865, y0+.105), (1.18, y0+.105), (.865, y0+.38), (1.18, y0+.38)))]
    parts.append(K.box('low_box', (-.28, y0+.05, ground+.0002), (.22, y0+.36, ground+.20), K.material('storage_clear', (.62, .65, .68), .2), .015, 3))
    parts.append(K.move(K.revolve('dustbin', [(0, 0), (.13, 0), (.16, .02), (.18, .55), (.17, .60), (0, .61)], K.material('bin_black', (.05, .05, .055), .35), 48), (-.55, -1.45, ground+.0002)))
    parts += [K.box(f'tube_{i}', (x-.6, y-.05, h-.06), (x+.6, y+.05, h-.001), lamp, .008, 2) for i, (x, y) in enumerate(((-.9, -.6), (1.1, -.6)))]
    return parts
