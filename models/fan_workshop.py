"""White table fan and repair corner in Toloka HomER v2, 724, 680–901 s (CC BY 4.0).

Original meshes and prints. Dimensions in mm. In the film the motor is held
in one hand, detached from the pedestal. Here the neck carries it at 30°.
"""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
from models.kit import model


def _print(name, image, rough, metal=0):
    path = K.TEX / f'assembly_{name}.png'
    image.save(path)
    return K.material(name, (1, 1, 1), rough, metal, image=path)


def _noise(rng, w, h, scale):
    a = rng.normal(size=(max(2, h//scale), max(2, w//scale))).astype('f')
    return np.asarray(Image.fromarray(a).resize((w, h), Image.Resampling.BICUBIC))


def _rgb(a):
    return Image.fromarray(np.uint8(np.clip(a, 0, 255)))


def blade_paint():
    """Worn sprayed enamel. The colour thins out at the root and along both edges."""
    w, h = 512, 192
    rng = np.random.default_rng(724)
    fine, fleck, cloud = [_noise(rng, w, h, s) for s in (1, 5, 23)]
    y, x = np.mgrid[:h, :w]
    r = x/3 + cloud*2 + fleck*.76
    span = abs(y-h/2)
    blue = np.stack([np.interp(r, [65, 107, 136, 153, 158, 172], c) for c in (
        [42, 21, 29, 52, 220, 230], [99, 73, 91, 105, 185, 209], [153, 136, 128, 86, 105, 149])], 2)
    worn = (r < 79+span*.13) | (fleck+cloud*.64+fine*.18 > 2.92-np.maximum(0, 105-r)*.052)
    pigment = np.where(worn[:, :, None], [232, 233, 232], blue)
    return _print('fan_enamel', _rgb(pigment+(cloud*8+fleck*4+fine*3)[:, :, None]), .32, .16)


def blade_uv(ob, i):
    # Project by radius and by distance from the swept centre line.
    uv = ob.data.uv_layers.new(name='UVMap').data
    for loop in ob.data.loops:
        x, y, _ = ob.data.vertices[loop.vertex_index].co
        r = np.hypot(x, y)*1000
        a = radians(i*72 + np.interp(r, [35, 50, 80, 115, 145, 160, 165], [0, 1, 5, 12, 21, 27, 30]))
        uv[loop.index].uv = r*3/512, .5+(-x*sin(a)+y*cos(a))*14 + (i-2)*.025


def round_outer(ob, radius):
    """Bisect the circumferential edges of the outer barrel only.

    The cap foot, hub seat, bores and the complete cross-pin slot keep their
    original triangulation. The new vertices lie on the original design radius.
    """
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)

    def on_barrel(v):
        return abs(v.co.xy.length - radius) < 1.e-7

    edges = [e for e in bm.edges if all(map(on_barrel, e.verts))
             and abs(e.verts[0].co.z-e.verts[1].co.z) < 1.e-7]
    for e in edges:
        _, v = bmesh.utils.edge_split(e, e.verts[0], .5)
        v.co.xy = v.co.xy.normalized()*radius
    # Join each pair of arc midpoints before automatic triangulation.
    for f in list(bm.faces):
        if len(f.verts) == 6 and all(map(on_barrel, f.verts)):
            a, b = [v for v in f.verts if len(v.link_edges) == 2]
            bmesh.utils.face_split(f, a, b)
    bm.to_mesh(ob.data)
    bm.free()


def camber(ob):
    """Sample the curved upper blade skin across the chord. Keep the lower
    contact edges, the outline and the root section where the blade joins the hub.
    """
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    # Split the original triangles, retaining even the original diagonal of
    # each slightly twisted quad. No change to the resting and gripping surfaces.
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    points = list(bm.verts)
    # The cross sections in stool_and_tools.py have h = .4, 1.1, 1.3, 1.1, .4 mm.
    # Through adjacent triples, parabolic midpoint rises are .5/8 and .4/8 mm.
    for j in range(1, 6):
        ring = [points[j*10+k] for k in range(5)]
        normal = ((ring[2].co-ring[0].co)+(ring[2].co-ring[4].co)).normalized()
        for k, rise in enumerate((.0625, .05, .05, .0625)):
            e = bm.edges.get((ring[k], ring[k+1]))
            _, v = bmesh.utils.edge_split(e, ring[k], .5)
            for face in list(v.link_faces):
                opposite = next(q for q in face.verts if q not in (ring[k], v, ring[k+1]))
                bmesh.utils.face_split(face, v, opposite)
            v.co += normal*(rise*.001)
    bm.to_mesh(ob.data)
    bm.free()


def _v(p):
    return tuple(x*.001 for x in p)


def _put(ob, p, rot=(0, 0, 0)):
    return K.move(ob, _v(p), rot)


def _box(name, lo, hi, mat, bevel=0, n=2):
    return K.box(name, _v(lo), _v(hi), mat, bevel*.001, n)


def _turn(name, rz, mat, n=32):
    return K.revolve(name, [_v(q) for q in rz], mat, n)


def _disk(name, r, z0, z1, mat, n=24):
    return _turn(name, [(0, z0), (r, z0), (r, z1), (0, z1)], mat, n)


def _pod(name, rows, mat, n=5):
    rings = []
    for x, w, d, radius, z in rows:
        ring = K.rounded_rect((x-w/2, -d/2), (x+w/2, d/2), radius, n)
        rings.append([_v((a, b, z)) for a, b in ring])
    return K.loft(name, rings, mat)


def _screw(p, rot, metal, dark):
    # Cross recess in a low domed head
    head = _turn('screw', [(0, -1), (2.4, -1), (2.4, 0), (1.8, .55), (0, .65)], metal, 16)
    for a in (0, 90):
        K.cut(head, K.move(_box('cut', (-1.43, -.32, -.26), (1.43, .32, 1), dark), rot=(0, 0, a)))
    return _put(head, p, rot)


def _motor(white, shadow, steel):
    """Back of motor, in shaft coordinates. The mating face and recess are part of body."""
    p = [_turn('split', [(48, -21), (52.2, -21), (52.2, -19), (48, -19)], shadow, 48),
         _turn('cowl', [(0, -105), (32, -105), (39, -103), (44, -100), (48, -96),
                         (50.8, -90), (52, -82), (52.8, -24), (52.8, -21),
                         (52.4, -20.3), (51.8, -20), (0, -20)], white, 64)]
    # Short open slots round the front barrel, with a recessed inner barrel.
    p.append(_turn('stator', [(47, -14), (49.8, -14), (49.8, -7), (47, -7)], shadow, 48))
    for i in range(32):
        section = [[_v((r*cos(a), r*sin(a), z)) for r, z in
                    [(49, -14), (53, -14), (52.6, -8), (49, -8)]]
                   for a in (-.039, 0, .039)]
        bar = K.loft('vent', section, white)
        p.append(K.move(bar, rot=(0, 0, i*360/32)))
    # Rear cap, radial open louvers over a dark inset.
    p.append(_disk('motor_back', 36, -106, -104, shadow, 40))
    p.append(_turn('vent_surround', [(34, -105), (34, -107), (35, -107.5),
                                     (38, -105), (39, -103), (35, -103)], white, 48))
    p.append(_turn('cover', [(0, -109), (13, -109), (15, -108), (15, -105), (0, -105)], white))
    for i in range(28):
        b = _box('louvre', (14.7, -1.4, -107.8), (34.5, 1.4, -105.9), white, .36, 1)
        p.append(K.move(b, rot=(0, 0, 360*i/28)))
    p.append(_turn('vent_band', [(24, -108), (26, -108), (26, -106), (24, -106)], white, 40))
    p.append(_screw((0, 0, -109), (0, 180, 12), steel, shadow))
    # Flat moulded handle with a generous inside corner at each end.
    profile = [(y, -x) for x, y in K.rounded_rect((20, -45), (83, 45), 16, 6)]
    handle = K.extrude('handle', [_v(q) for q in profile], -.047, -.030, white, axes='yxz')
    hole = K.rounded_rect((-37, -75), (37, -10), 11, 5)
    K.cut(handle, K.extrude('opening', [_v(q) for q in hole], -.049, -.028, white, axes='yxz'))
    p.append(K.bevel(handle, .0015, 3))
    for side in (-1, 1):
        p.append(_screw((-57, side*45, -39), (90 if side < 0 else -90, 0, 0), steel, shadow))
    for name, prof, m in (
        ('socket', [(0, 48), (9, 48), (8, 53), (7.5, 54), (0, 54)], white),
        ('bush', [(0, 53), (6.7, 53), (6.7, 54.2), (0, 54.2)], shadow),
        ('oscillator', [(0, 54), (4, 54), (4, 62), (7.6, 62.5), (8, 63.4),
                        (8, 68), (7, 69), (5, 69.4), (0, 69.4)], white)):
        p.append(_put(_turn(name, prof, m, 24), (0, 0, -78), (0, -90, 0)))
    return p


def _controls(white, shadow, steel):
    face = Image.new('RGB', (760, 350), (13, 103, 159))
    ink = ImageDraw.Draw(face)
    ink.rounded_rectangle((13, 13, 747, 337), radius=62, outline=(113, 179, 205), width=3)
    for i in range(4):
        cx = 160+140*i
        ink.ellipse((cx-63, 112, cx+63, 238), outline=(194, 222, 229), width=3)
        for j in range(3-i):
            y = 277+11*j
            ink.line((cx-13, y, cx+13, y), fill='white', width=5)
    ink.arc((562, 268, 598, 304), -55, 235, fill='white', width=5)
    ink.line((580, 264, 580, 285), fill='white', width=5)
    blue = _print('blue_foil', face, .26, .33)
    green = K.material('indicator', (.15, .53, .29), .23)
    p = [_pod('bezel', [(0, 83, 42, 9, -8), (0, 82, 42, 9, 0),
                         (0, 80, 40, 8, 1)], white),
         _pod('gasket', [(0, 77, 36, 7, .8), (0, 77, 36, 7, 1.3)], shadow),
         _pod('panel', [(0, 76, 35, 7, 1.2), (0, 75, 34, 7, 1.65)], blue)]
    K.fit_uv(p[-1], (-.038, -.0175), (.038, .0175))
    for i in range(4):
        x = 14*i-22
        p.append(_put(_disk('key_well', 5.9, 1.5, 1.8, shadow), (x, 0, 0)))
        key = _turn('button', [(0, 1.7), (5, 1.7), (5, 3.7), (4.7, 4.4),
                               (3.8, 4.9), (2, 5.25), (0, 5.3)], steel, 20)
        p.append(_put(key, (x, 0, 0)))
    for y in (-8, 8):
        p.append(_put(_disk('light', 2.2, 1.5, 2.3, green, 12), (-32, y, 0)))
    p.append(_put(_disk('receiver', 2.7, 1.5, 2, shadow, 16), (31, 0, 0)))
    return [_put(o, (-9, 0, 79), (0, 68, 0)) for o in p]


def support(white):
    shade = K.material('pivot_seam', (.22, .23, .24), .59)
    rubber = K.material('rubber', (.14, .13, .125), .68)
    steel = K.material('polished_keys', (.78, .8, .82), .21, .84)
    base = K.material('old_abs', (.88, .865, .81), .34)
    p = [_put(o, (0, 0, 235), (0, 60, 0)) for o in _motor(white, shade, steel)]
    for i in range(4):
        a = radians(i*90+45)
        p.append(_put(_disk('pad', 9, 0, 4, rubber, 16), (-52+83*cos(a), 83*sin(a), 0)))
    for name, m, prof in (
        ('pan', base, [(0, 3), (94, 3), (98, 4), (99, 6), (99, 7), (0, 7)]),
        ('joint', shade, [(0, 7), (98.4, 7), (98.4, 7.8), (0, 7.8)]),
        ('foot', white, [(0, 7.8), (99, 7.8), (99.7, 8.3), (99, 11), (97, 14),
                         (92, 17), (80, 20), (65, 22.5), (44, 24), (0, 24)])):
        p.append(_put(_turn(name, prof, m, 64), (-52, 0, 0)))
    p.append(_pod('plinth', [(-42, 99, 75, 32, 20), (-42, 98, 75, 32, 25),
                              (-42, 94, 71, 31, 29), (-42, 85, 66, 30, 32)], base))
    p.append(_pod('neck', [(-41, 85, 65, 29, 31), (-40, 88, 64, 28, 35),
                           (-49, 84, 61, 25, 69), (-55, 70, 56, 22, 102),
                           (-55, 55, 51, 21, 120), (-54, 57, 51, 22, 134),
                           (-54, 53, 49, 22, 139)], white))
    p.extend(_controls(white, shade, steel))
    p.append(_put(_disk('neck_seam', 23, 138, 141, shade), (-54, 0, 0)))
    p.append(_put(_disk('swivel', 24, 140, 155, base), (-54, 0, 0)))
    for name, radius, depth, m in [('hinge', 20, 24, white), ('washer', 11, 25, shade),
                                    ('knob', 10, 28, base), ('button_cap', 6, 28.6, steel)]:
        p.append(_put(_disk(name, radius, -depth, depth, m), (-54, 0, 155), (90, 0, 0)))
    return p


def _covering():
    """Wax print around a cream work board, both flush with the old contact plane."""
    w, h = 1450, 1140
    rng = np.random.default_rng(384)
    y, x = np.mgrid[:h, :w].astype('f')
    cloud = _noise(rng, w, h, 70)
    grain = _noise(rng, w, h, 1)
    u = x + 1.3*cloud
    v = y + 1.7*_noise(rng, w, h, 48)
    a, b = u*.8+v*.6, v*.8-u*.6
    lattice = np.minimum(a % 13, b % 13)
    circles = np.hypot((u+50+105*(v//165 % 2)) % 213-106, v % 165-77)
    small = np.hypot((u-47+105*(v//165 % 2)) % 213-106, v % 165-38)
    red = np.hypot((u-41+105*(v//165 % 2)) % 213-106, v % 165-117)
    cloth = np.zeros((h, w, 3), 'f') + [240, 217, 187]
    cloth[(circles < 77) | (red < 55) | (small < 27)] = [94, 49, 38]
    cloth[small < 25] = [183, 60, 42]
    cloth[red < 53] = [172, 45, 36]
    ochre = circles < 75
    cloth[ochre] = [213, 178, 71]
    cloth[ochre & (lattice < 1)] = [164, 119, 56]
    cloth[ochre & (np.hypot((a+6.5) % 13-6.5, (b+6.5) % 13-6.5) < 1.7)] = [82, 53, 31]
    cloth += (grain*6+cloud*5+2*np.sin(x*2.5)+2*np.sin(y*2.8))[:, :, None]
    # Bound edge, yellowed resin, mitred corners and faint scuffs on the work area.
    r = np.minimum(np.minimum(x-309, 1040-x), np.minimum(y-8, 1010-y))
    for d, c in [(0, [115, 89, 57]), (2, [225, 207, 165]), (4, [214, 193, 148]),
                 (12, [203, 187, 146]), (14, [196, 193, 185])]:
        mask = r > d
        cloth[mask] = c+(grain[mask]*2 + cloud[mask]*2)[:, None]
    im = _rgb(cloth)
    draw = ImageDraw.Draw(im, 'RGBA')
    for _ in range(270):
        x, y = rng.integers([328, 25], [1016, 989])
        draw.line((x, y, x+rng.normal()*12, y+rng.normal()*5), (103, 79, 56, int(rng.integers(4, 28))))
    return _print('wax_print', im, .56)


def _guard():
    """Front wire basket propped at the back of the bench, open side out."""
    wire = K.material('old_wire', (.77, .745, .68), .49, .23)
    rim = K.material('guard_rim', (.86, .84, .805), .37)
    dark = K.material('guard_clips', (.31, .28, .235), .54, .6)
    path = [(42, 0, 0), (95, 0, 1), (143, 0, 6), (171, 0, 14), (188, 0, 26),
            (196, 0, 39), (198, 0, 51)]
    p = []
    for i in range(88):
        ob = K.sweep('spoke', [_v(q) for q in path], K.circle(.00095, 4), wire, up=(0, 1, 0))
        p.append(K.move(ob, rot=(0, 0, 360*i/88)))
    for r, z, t, m in [(199, 51, 2.1, rim), (105, 3.6, 1.6, dark), (178, 21, 1.2, wire)]:
        p.append(_turn('hoop', [(r+t*cos(a*pi/3), z+t*sin(a*pi/3)) for a in range(6)], m, 72))
    p.append(_turn('medallion', [(0, -4), (39, -3), (45, -1), (45, 4), (39, 4),
                                  (37, 1), (0, 1)], rim, 40))
    for i in range(10):
        a = i*pi/5
        p.append(_put(_disk('rivet', 1.6, 3.9, 4.3, dark, 8), (41*cos(a), 41*sin(a), 0)))
    # Lowest point is the near edge of the hoop. A 17° lean leaves the arm's path free.
    return [_put(o, (-262, -822.43, 177.42), (-73, 0, 0)) for o in p]


def _power():
    ivory = K.material('socket_abs', (.76, .72, .66), .51)
    dark = K.material('lead', (.105, .095, .09), .46)
    socket = K.material('socket_inset', (.335, .302, .288), .56)
    orange = K.material('safety_plug', (.94, .35, .07), .38)
    p = [_box('socket_box', (-51, -73, 0), (51, 73, 32), ivory, 5),
         _box('switch_plate', (-44, -65, 31), (44, 65, 34), socket, 3),
         _box('adapter', (-30, -51, 33), (30, -15, 74), ivory, 4),
         _box('plug', (-36, 5, 33), (36, 46, 59), orange, 6),
         _box('plug_seam', (-36, 5, 43), (36, 46, 44), socket, .4)]
    for y in (-59, 59):
        p.append(_put(_disk('fastener', 2.3, 34, 34.4, dark, 12), (0, y, 0)))
    p.append(_put(_turn('boot', [(0, 58), (7, 58), (5, 68), (4, 77), (0, 77)], dark, 12), (0, 25, 0)))
    p = [_put(o, (-370, -222, 0), (0, 0, -12)) for o in p]
    points = [(-154, 0, 11), (-172, -1, 7), (-212, -8, 3), (-266, -28, 3),
              (-284, -78, 3), (-267, -154, 3), (-210, -180, 3), (-185, -126, 3),
              (-227, -78, 3), (-289, -63, 11), (-324, -90, 24), (-364, -146, 68),
              (-365, -186, 93), (-365, -197, 77)]
    route = [(x, y, max(.003, z)) for x, y, z in K.smooth([_v(q) for q in points], 5)]
    p.append(K.sweep('mains', route, K.circle(.003, 8), dark, up=(0, 0, 1)))
    p.append(_put(_turn('relief', [(0, 0), (6, 0), (4.2, 20), (0, 20)], dark, 12), (-151.75, 0, 11), (0, -90, 0)))
    return p


def _rag():
    rose = K.material('dustcloth', (.56, .255, .36), .91)
    p = []
    for k in range(3):
        ob = _box('fold', (-76, -50, 0), (76, 50, 8), rose, 3.8, 3)
        for v in ob.data.vertices:
            x, y, z = v.co
            v.co.z += .003*sin(40*x+18*y)+.002*cos(67*y-31*x)
            v.co.y += .007*cos(42*x+k*.6)
        p.append(_put(ob, (-308+5*k, 119, 1.5+k*7), (0, 0, 14-6*k)))
    return p


@model
def fan_bench():
    cloth = _covering()
    top = K.box('table', (-.5, -.78, -.03), (.95, .36, 0), cloth)
    K.fit_uv(top, (-.50, -.78), (.95, .36))
    wood = K.material('bench_legs', (.41, .245, .15), .49)
    skirt = K.material('hem', (.73, .53, .18), .68)
    p = [top]
    for x in (-450, 900):
        for y in (-730, 310):
            p.append(_box('leg', (x-21, y-21, -750), (x+21, y+21, -30), wood, 3, 1))
    for y, sign in ((360, 1), (-780, -1)):
        loops = []
        for x in range(-500, 951, 25):
            bottom = -126+12*sin(.046*x)+7*sin(.02*x)
            dy = sign*(10+7*cos(.044*x))
            loops.append([_v((x, y+d, z)) for d, z in [(0, 0), (dy, bottom), (dy-sign*2, bottom), (-sign*2, -2)]])
        hem = K.loft('valance', loops, skirt)
        K.paint(hem, cloth, lambda c, n: abs(n.y) > .3)
        p.append(K.fit_uv(hem, (-.5, -.68), (.95, .46), axes=(0, 2)))
    return p + _power() + _rag() + _guard()


@model
def fan_room():
    rng = np.random.default_rng(11)
    wall = _print('plaster', _rgb([230, 214, 192] + (
        _noise(rng, 384, 384, 28)*2 + _noise(rng, 384, 384, 1)*3)[:, :, None]), .87)
    y, x = np.mgrid[:512, :512]
    tile = np.minimum(x % 256, y % 256)
    floor = _print('tile', _rgb([185, 181, 175]+(_noise(rng, 512, 512, 30)*6+
        _noise(rng, 512, 512, 1)*3-62*(tile < 4))[:, :, None]), .52)
    trim = K.material('skirting', (.41, .32, .27), .55)
    day = K.material('window_light', (.83, .91, 1.), .6, emit=15)
    lamp = K.material('ceiling_light', (.90, .945, 1.), .5, emit=10)
    b = K.box
    return [K.box_uv(b('floor', (-.61, -.86, -.8), (2.5, 2.5, -.75), floor), .68),
            b('ceiling', (-.61, -.86, 1.92), (2.5, 2.5, 1.98), wall),
            b('left', (-.66, -.86, -.75), (-.61, 2.5, 1.92), wall),
            b('right', (2.5, -.86, -.75), (2.57, 2.5, 1.92), wall),
            b('rear', (-.61, -.91, -.75), (2.5, -.86, 1.92), wall),
            b('front', (-.61, 2.5, -.75), (2.5, 2.56, 1.92), wall),
            b('baseboard', (-.61, -.86, -.75), (2.5, -.845, -.66), trim),
            b('daylight', (.58, 2.46, .05), (1.88, 2.48, 1.64), day),
            b('diffuser', (-.53, -.32, 1.87), (.63, .52, 1.91), lamp)]
