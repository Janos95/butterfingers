"""Furniture of (DROID, drawers). Sizes from both room cameras; the sims say from which frames."""
from math import radians

import numpy as np
from mathutils import Matrix

from models import kit as K, textures as T
from models.doors import _maple as _grain
from models.lab_tableware import _weave
from models.valve_and_sink import valve_green_kitchen
from models.closet_and_drawers import _face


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


def _slab(name, lo, hi, mat, near, step=.0048, r=.0015):
    a, b = near
    ys = [lo[1], *np.linspace(a, b, round((b-a)/step)+1), hi[1]]
    line = K.subdivide([(x, z) for x, z in K.rounded_rect((lo[0], lo[2]), (hi[0], hi[2]), r, 2)], step)
    return K.loft(name, [[(x, y, z) for x, z in line] for y in ys], mat)


def _paper(path):
    """A printed sheet with two grey pictures of a machine."""
    a = np.full((256, 192, 3), .93)
    for x in (40, 110):
        a[90:170, x:x+34] = .62
        a[98:128, x+6:x+28] = .80
        a[140:150, x-22:x] = .45
    a[20:26, 40:150] = a[190:194, 30:160] = a[205:209, 30:130] = .35
    return T._save(path, a)


@K.model
def oak_lab_corner(ground=-.837, h=1.65):
    """The right end of the PennPAL lab kitchen in June 2023, beside the fridge: a cabinet with a drawer on top (`drawer`) and a door below, left of it an oven under a cooktop. x points to the wall, x = 0 is the
    plane of the shut fronts, y to the left, z = 0 the top of the counter. y = 0: the right foot of the drawer's handle."""
    from models.sink_basket import _sink_basket_oak, _pull, _speck_stone, _vinyl
    stone = K.material('speck_stone', rough=.35, image=_speck_stone(K.TEX/'speck_stone.jpg'))
    oak = K.material('sink_basket_oak', rough=.5, image=_sink_basket_oak(K.TEX/'sink_basket_oak.jpg'))
    steel, dark = K.material('sink_basket_steel', (.42, .42, .42), .35, .8), K.material('sink_basket_dark', (.05, .05, .055), .4)
    black = K.material('sink_basket_glass', (.03, .03, .035), .12)
    white, wall = K.material('sink_basket_white', (.88, .88, .86), .45), K.material('lab_wall', (.80, .81, .83), .9)
    chrome = K.material('sink_basket_chrome', (.72, .72, .72), .25, .9)
    fridge, gasket = K.material('oak_cupboards_fridge', (.60, .63, .62), .4), K.material('oak_cupboards_gasket', (.22, .23, .23), .7)
    oakbox = lambda name, lo, hi, r=.0015: K.box_uv(K.box(name, lo, hi, oak, r, 1), .7)
    left, right, back, zt, z0 = 1.90, -.1775, .600, -.0265, ground+.10
    y0, y1, t = -.1755, .2675, .018                      # the cabinet's fronts
    top = K.extrude('counter',
                    [(-.020, right), (back, right), (back, left), (-.020, left), *((-.020, y) for y in np.linspace(.20, -.10, 63))],
                    -.026, 0, stone, .003, 2)
    parts = [K.box_uv(top, .35), K.box_uv(K.box('splash', (back-.0133, right, .0002), (back, left-.0002, .105), stone, .002, 1), .35)]
    side = lambda i, a, b: K.box(f'side_{i}', (.020, a, ground+.0003), (back-.002, b, zt), oak)
    parts += [side(0, y0, y0+.0155), side(1, y1-.0155, y1+.0005), side(2, .356, .372), side(3, .966, .982), side(4, left-.017, left-.001)]
    parts += [oakbox('door', (0, y0, z0), (t, y1, -.1895)),
              _pull('door_pull', ((-.0002, y1-.027, -.238), (-.0002, y1-.027, -.345)), (-.028, 0, 0), chrome),
              K.box('shelf', (t+.004, y0+.0157, -.209), (back-.004, y1-.0157, -.194), white),
              oakbox('filler', (0, y1+.0025, z0), (t, .354, zt-.002))]
    d = [K.box_uv(_slab('drawer', (0, y0, -.1855), (t, y1, -.0350), oak, (-.09, .11)), .7)]
    bx0, bx1, by0, by1, bz0, bz1 = t-.001, .500, y0+.026, y1-.026, -.177, -.062
    ring = lambda q, z: [(bx0+q, by0+q, z), (bx1-q, by0+q, z), (bx1-q, by1-q, z), (bx0+q, by1-q, z)]
    d.append(K.loft('drawer_box', [ring(0, bz0), ring(0, bz1), ring(.013, bz1), ring(.013, bz0+.030)], white))
    d += [K.box(f'runner_{i}', (bx0+.01, y, -.171), (bx1-.01, y+.0085, -.143), chrome) for i, y in enumerate((by0-.0080, by1-.0005))]
    d.append(_pull('drawer_pull', ((.004, 0., -.107), (.004, .098, -.107)), (-.0320, 0, 0), chrome))
    d.append(K.move(K.slab('sheet', (-.105, -.075, 0), (.105, .075, .0015),
                           K.material('oak_cupboards_sheet', rough=.8, image=_paper(K.TEX/'oak_cupboards_sheet.png')), 1,
                           0), (.17, .05, bz0+.0303), (0, 0, 8)))
    # Oven with the panels round it, cooktop, the plain fronts left of it.
    parts += [K.box('oven', (-.002, .3745, z0), (.54, .9635, -.128), black, .004, 2),
              oakbox('oven_strip', (0, .3565, -.124), (t, .9815, zt-.002)),
              _pull('oven_pull', ((-.0022, .42, -.20), (-.0022, .92, -.20)), (-.055, 0, 0), chrome, .009)]
    parts += [K.move(K.revolve(f'oven_knob_{i}', [(0, 0), (.020, 0), (.018, .028), (0, .030)], chrome, 24),
                     (-.0022, y, -.155), (0, -90, 0)) for i, y in enumerate((.46, .88))]
    parts += [K.box('cooktop', (.055, .500, .0003), (.530, .800, .0055), black, .002, 1),
              oakbox('front_l', (0, .984, z0), (t, left-.001, zt-.002)),
              K.box('toe', (.07, y0+.016, ground+.0003), (.09, left-.02, z0-.002), dark)]
    # The fridge at the right end, taller than all cameras; the wall cabinets and the hood.
    parts += [K.box('fridge', (-.150, -.85, ground+.030), (back-.01, -.235, h-.25), fridge, .006, 2),
              K.box('fridge_seal', (-.162, -.844, ground+.036), (-.1503, -.241, h-.256), gasket),
              K.box('fridge_door', (-.205, -.85, ground+.030), (-.1623, -.235, h-.25), fridge, .008, 2),
              K.box('fridge_foot', (-.13, -.84, ground+.0003), (back-.02, -.245, ground+.0297), dark)]
    up = back-.33
    parts += [oakbox('upper_right', (up, -.233, .60), (back-.0002, .455, 1.30)),
              oakbox('upper_left', (up, 1.00, .60), (back-.0002, left, 1.30)),
              oakbox('upper_hood', (up, .463, .82), (back-.0002, .992, 1.30)),
              K.box('hood', (up-.12, .465, .62), (back-.0003, .990, .8195), steel, .004, 2)]
    parts += [_pull(f'upper_pull_{i}', ((up-.0002, y, .636), (up-.0002, y, .736)), (-.028, 0, 0), chrome) for i, y in enumerate((.06, .14, 1.42, 1.50))]
    X, Y0, Y1 = -2.6, -1.9, 2.7
    floor = K.box('floor', (X-.1, Y0-.1, ground-.08), (back+.1, Y1+.1, ground),
                  K.material('sink_basket_vinyl', rough=.6, image=_vinyl(K.TEX/'sink_basket_vinyl.jpg')))
    K.box_uv(floor,
                  .8)
    parts += [floor, K.box('wall_back', (back+.0003, Y0-.1, ground), (back+.1, Y1+.1, h), wall),
              K.box('wall_left', (X, Y1, ground), (back, Y1+.1, h), wall),
              K.box('wall_front', (X-.1, Y0-.1, ground), (X-.0003, Y1+.1, h), wall),
              K.box('wall_right', (X, Y0-.1, ground), (back, Y0, h), wall),
              K.box('ceiling', (X-.1, Y0-.1, h), (back+.1, Y1+.1, h+.08), K.material('lab_ceiling', (.85, .85, .85), .9))]
    lamp = K.material('lab_lamp', (1., .99, .97), .5, emit=15.)
    parts += [K.box(f'lamp_{i}', (x, y, h-.04), (x+.6, y+.6, h-.0005), lamp) for i, (x, y) in enumerate(((-1.0, -.3), (-1.0, 1.0), (-2.1, .4)))]
    return K.cut_up(parts)+[K.gather('drawer', d)], dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .45], q0=0.))


@K.model
def cupboards():
    """The kitchen of valve_green_kitchen (IRIS, three minutes earlier) with doors 715 mm high: the leftmost stands 53 degrees open and is fixed, the second, hinged on its right side, turns out of the front
    by its square bar handle. Frame as there: x along the counter to the right, y into the cupboards, z = 0 the upper edge of the doors, the fronts at y = -.018."""
    H, t, x0, x1, top = .715, .018, .3000, .5975, -.0015
    parts, _ = valve_green_kitchen(door_w=.297, door_h=H)
    first = K.move(parts.pop(), (.030, 0, 0), (0, 0, -52.8))
    first.name = 'open_door'
    parts = [p for p in parts if p.name not in ('door_2', 'handle_2', 'cab_rest')]+[first]
    white, bar = K.material('valve_cab_white', (.80, .81, .80), .50), K.material('valve_chrome', (.76, .77, .78), .22, .92)
    wood = K.material('valve_cupboard_wood', rough=.38, image=K.TEX/'valve_cupboard_wood.jpg')
    ground = -.92
    parts += [K.box('cab_rest', (.595, .004, -H-.015), (2.20, .589, .0035), white)]
    parts += [K.box(f'shelf_{i}', (.3134, .045, z), (.5948, .589, z+.017), white, .001, 1) for i, z in enumerate((-.265, -.485))]
    leaf = K.box_uv(_grid_box('door_high', (x0, -t, -.1102), (x1, -.001, top), wood, step=.01), .6)
    low = K.box_uv(K.box('door_low', (x0, -t, -H), (x1, -.001, -.110), wood, .0015, 1), .6)
    a, b, z, s, y = .3413, .5115, -.0517, .0055, -t-.0190
    along = [(a+s, y, z)]+[(a+s+(b-a-2*s)*k/32, y, z) for k in range(1, 33)]
    door = K.join(low, leaf)
    door = K.join(door, K.sweep('bar', [(a, y, z)]+along[1:-1]+[(b, y, z)], K.rounded_rect((-s, -s), (s, s), .0015, 3), bar, (0, 0, 1)))
    for x in (a, b-2*s):
        door = K.join(door, K.box('foot', (x+.0003, y+.002, z-s+.0004), (x+2*s-.0003, -t+.002, z+s-.0004), bar))
    pivot = (.6005, -.0175, 0)
    door.data.transform(Matrix.Translation((-pivot[0], -pivot[1], 0)))
    door.name = 'door'
    return parts+[door], dict(door=K.hinged(door, pivot, (0., radians(95.)), 0., (0., 0., 1.)))


def _heap(name, lo, hi, h, seed, mat, bump=.02):
    """Folded cloth: a low cushion with an uneven top, h high."""
    r, loops, n, m = np.random.default_rng(seed), [], 12, 13
    g = 1+r.uniform(-bump, bump, (n+1, m+1))
    for i in range(n+1):
        u = i/n
        row = []
        for j in range(m+1):
            q = 2*j/m-1
            row.append((lo[0]+(hi[0]-lo[0])*u, lo[1]+(hi[1]-lo[1])*j/m, lo[2]+min(h, .004+(h-.004)*(1-abs(2*u-1)**5)**.5*(1-abs(q)**6)**.5*g[i, j])))
        loops.append([(p[0], p[1], lo[2]) for p in row[::-1]]+row)
    return K.loft(name, loops, mat)


@K.model
def oak_chest(half=.3017, depth=.47, ground=-.800, tops=(.6930, .4389, .1911, -.0589, -.3130, -.5670),
              bottoms=(.4817, .2336, -.0155, -.2697, -.5220, -.7750), out=1):
    """oak_chest_flat with another drawer that slides: `out`, half full of clothes, far below its upper edge at the front. All others are shut. x points into the chest, x = 0 is the plane of the shut fronts."""
    oak = K.material('oak_cupboards_oak', rough=.38, image=_grain(K.TEX/'oak_cupboards_oak.jpg', (204, 168, 98), (11, 12, 11)))
    pale, dark = K.material('oak_box', (.80, .66, .40), .6), K.material('chest_gap', (.10, .07, .04), .9)
    rail = K.material('drawer_rail', (.86, .86, .80), .4)
    black, white = K.material('oak_cupboards_jumper', (.030, .030, .034), .97), K.material('oak_cupboards_shirt', (.80, .80, .74), .95)
    w, gap = half+.0170, .0055
    parts = [K.slab('side_l', (-.0005, half+.0015, ground), (depth, w, tops[0]+.0285), oak, .9, .002),
             K.slab('side_r', (-.0005, -w, ground), (depth, -half-.0015, tops[0]+.0285), oak, .9, .002),
             K.slab('top', (-.012, -w-.004, tops[0]+.0288), (depth, w+.004, tops[0]+.052), oak, .9, .003),
             K.box('back', (depth-.012, -half-.001, ground+.02), (depth, half+.001, tops[0]+.0283), pale),
             K.slab('top_rail', (.002, -half-.001, tops[0]+.0002), (.030, half+.001, tops[0]+.0283), oak, .9, .001)]
    parts += [K.slab(f'rail_{i}', (.001, -half-.001, (tops+(ground,))[i+1]+.0003), (.045, half+.001, z-.0003), oak, .9, .001) for i, z in enumerate(bottoms)]
    for i, z in enumerate(tops):
        if i != out:
            parts += [_face(f'front_{i}', half-.001, z-gap, bottoms[i]+.0018, oak),
                      K.box(f'body_{i}', (.0300, -half+.012, bottoms[i]+.014), (depth-.03, half-.012, z-.05), dark)]
    a, b, t, e, z, z1 = .0202, depth-.045, .012, half-.014, tops[out]-gap, bottoms[out]+.0018
    k = [('l', (a, e-t, z1+.018), (b, e, z-.022), pale), ('r', (a, -e, z1+.018), (b, -e+t, z-.022), pale),
         ('back', (b-t, -e+t+.0002, z1+.018), (b, e-t-.0002, z-.022), pale),
         ('floor', (a, -e+t+.0002, z1+.018), (b-t-.0002, e-t-.0002, z1+.028), pale),
         ('rail_l', (a+.004, e+.0002, z1+.012), (b, e+.008, z1+.026), rail),
         ('rail_r', (a+.004, -e-.008, z1+.012), (b, -e-.0002, z1+.026), rail)]
    zb = z1+.0283
    d = [_face('front', half-.001, z, z1, oak)]+[K.box(f'box_{n}', p, q, m, .001, 1) for n, p, q, m in k]
    d += [_heap('shirt', (a+.075, -e+t+.006, zb), (b-t-.02, .060, zb), z-zb-.045, 1, white),
          _heap('jumper', (a+.030, .068, zb), (b-t-.02, e-t-.006, zb), z-zb-.075, 2, black)]
    return parts+[K.gather('drawer', d)], dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .42], q0=0.))
