"""Models (tact_6.2): canvas fleece-lined shoe and lab table.

Measured from Xense/shoe_insole_retrieval_and_packing0515 episode 3 (Apache-2.0),
adapted from the measured dimensions (size 225 -> insole 232 x 80 x 5 mm, shoe interior ~235 mm).
Units in metres; y runs heel (0) -> toe (+0.232), x to outer side of foot, z = 0 table.
"""
from math import pi
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models.lab_tableware import cut_up
from models.kit import model

# Outline of size 225 right insole (mm), y from heel (0) to toe (232), x to outer side
INSOLE_MM = [
    (0, 0), (14, 3), (24, 14), (27.5, 32), (28.5, 55), (31, 90), (35, 120), (38, 146),
    (37, 170), (31.5, 192), (20, 212), (6, 226), (-11, 232), (-27, 226), (-38, 211),
    (-43, 190), (-42, 168), (-36, 146), (-27, 120), (-24, 92), (-26, 55), (-26.5, 32),
    (-23, 14), (-13, 3),
]
INSIDE, WALL, BED = 2.0, 5.0, 24.0  # mm: radial play around insole, wall thickness, sole bed height
COLLAR_LINE = [(-20, 96), (4, 95), (22, 88), (48, 80), (78, 80), (104, 88), (128, 102), (138, 118)]
ROOF = [(-20, 98), (120, 110), (142, 102), (165, 90), (188, 76), (212, 64), (232, 55), (252, 45)]


def insole_sides(grow=0.0):
    """Smooth insole outline grown outward by `grow` mm; returns (f(y) -> (x_in, x_out), y0, y1)."""
    P = np.array([tuple(p)[:2] for p in K.smooth([(x, y, 0) for x, y in INSOLE_MM], 8, closed=True)])
    d = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    P = P + grow * n
    a, b = int(P[:, 1].argmin()), int(P[:, 1].argmax())
    P = np.roll(P, -a, 0)
    b = (b - a) % len(P)
    out, inn = P[:b + 1], np.concatenate([P[b:], P[:1]])[::-1]
    return lambda y: (float(np.interp(y, inn[:, 1], inn[:, 0])), float(np.interp(y, out[:, 1], out[:, 0]))), float(P[0, 1]), float(P[b, 1])


def _hull(name, grow, low, roof, mat, side, n=14, ny=38):
    f, y0, y1 = insole_sides(grow)
    s = (1 - np.cos(np.linspace(0, pi, ny))) / 2
    loops = []
    for y in y0 + (y1 - y0) * (0.004 + 0.992 * s):
        l, r = f(y)
        top = roof(y)
        zs = min(side, low + 0.6 * (top - low))
        c, a = (l + r) / 2, (r - l) / 2
        arch = [
            (c + a * np.cos(t) ** 0.8 if t <= pi / 2 else c - a * abs(np.cos(t)) ** 0.8, zs + (top - zs) * np.sin(t))
            for t in np.linspace(0, pi, n)
        ]
        loops.append([(x / 1e3, y / 1e3, z / 1e3) for x, z in [(l, low), (r, low), (r, (low + zs) / 2)] + arch + [(l, (low + zs) / 2)]])
    return K.loft(name, loops, mat)


def _finish(name, img, rough, grain=4, weave=False):
    """Original sRGB maps for the model. All drafting dimensions below are mm."""
    rng = np.random.default_rng(225)
    h, w = img.height, img.width
    noise = rng.normal(0, grain, (h, w)).astype(np.float32)
    if weave:
        noise[::3] -= 7
        noise[:, ::3] += 6
    rgb = np.clip(np.asarray(img) + noise[..., None], 0, 255)
    path = K.TEX / f'ambulance_{name}.jpg'
    Image.fromarray(rgb.astype(np.uint8)).save(path, quality=93, subsampling=0)
    return K.material(f'ambulance_{name}', rough=rough, image=path)


def _uv(ob, project):
    layer = ob.data.uv_layers.new(name='UVMap').data
    for face in ob.data.polygons:
        for li in face.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            u, v = project(face, *(1000 * a for a in p))
            layer[li].uv = u, 1 - v


def _stitch(draw, points, width, pitch, thread=(236, 233, 219)):
    """Lockstitch with individual stitches following a spline at constant pitch."""
    xy = np.array(K.smooth(points, 10))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    ticks = np.arange(0, s[-1], pitch)
    ends = (ticks[:, None] + np.array([0, .72]) * pitch).ravel()
    path = np.stack([np.interp(ends, s, z) for z in xy.T], 1)
    for a, b in path.reshape(-1, 2, 2):
        draw.line([tuple(a), tuple(b)], fill=thread, width=width)


def _trim(draw, points, width, rng):
    """Shearling, with curls a little longer at the cut edge."""
    xy = np.array(K.smooth(points, 20))
    draw.line(list(map(tuple, xy)), fill=(209, 200, 171), width=width, joint='curve')
    for a, b in zip(xy, xy[1:]):
        for _ in range(int(1.6 * np.linalg.norm(b - a))):
            x, y = a + rng.random() * (b - a) + rng.uniform(-.42, .42, 2) * width
            v = int(rng.integers(174, 241))
            r = rng.uniform(1, 6)
            draw.arc((x-r, y-r, x+r, y+r), 0, 260, (v+12, v+5, v-20), 2)
            draw.line((x, y, x+r, y-r*2), (v+15, v+12, v-7), 2)


def _upper_print():
    """Each quarter is unrolled from the centre of the vamp down to the welt."""
    k = 6
    canvas = (19, 21, 27)
    img = Image.new('RGB', (256*k, 256*k), canvas)
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(115)
    def atlas(y, s):
        return round((y+12)*k), round((128+s)*k)

    for sign in (-1, 1):
        def px(y, s):
            return atlas(y, sign*s)

        def seam(path, offset):
            _stitch(d, [px(y, s+offset) for y, s in path], 3, 15)

        lip = [(-10, 4), (0, 13), (11, 28), (25, 35), (50, 44), (78, 45),
               (95, 42), (110, 41), (122, 43), (130, 45), (134, 35), (134, 19)]
        edge = [(-10, 36), (0, 43), (16, 58), (38, 67), (76, 76), (103, 74),
                (128, 72), (157, 70), (179, 62), (194, 51), (201, 44)]
        seam(lip[:-2], 6.6)
        seam(lip[:-2], 9.0)
        _trim(d, [px(y, s+1) for y, s in lip], 43, rng)
        _trim(d, [px(y, s) for y, s in edge[4:]], 34, rng)
        # Backstay seam.
        seam([(15, 37), (10, 51), (7, 63), (9, 88)], 0)
        seam([(18, 38), (13, 51), (10, 63), (12, 88)], 0)
        seam(edge, 6.2)
        seam(edge, 8.8)
        # White woven quarter label, turned on the opposite side so the type reads outwards.
        patch = Image.new('RGB', (257, 202), (237, 237, 224))
        pen = ImageDraw.Draw(patch)
        pen.rectangle((5, 4, 251, 197), outline=(196, 192, 177), width=2)
        pen.polygon([(22, 62), (74, 79), (138, 93), (138, 65), (158, 65),
                     (158, 96), (175, 99), (175, 59), (199, 59), (209, 113),
                     (152, 111), (92, 98), (21, 72)], canvas)
        pen.text((129, 150), 'WARRIOR', fill=canvas, anchor='mm', font=ImageFont.load_default(42), stroke_width=1)
        patch = patch.resize((273, 223)).convert('RGBA').rotate(21, expand=True, resample=Image.Resampling.BICUBIC)
        if sign < 0:
            patch = patch.rotate(180)
        x, y = px(82, 69)
        img.paste(patch, (x-patch.width//2, y-patch.height//2), patch)

        # Stitched facing and its two empty top eyelets, as in the right wrist at 31 s.
        facing = [(111, 43), (109, 54), (113, 62), (121, 65), (140, 61),
                  (162, 52), (184, 42), (193, 34), (194, 23), (190, 18), (139, 18), (133, 25), (128, 43)]
        d.polygon([px(*p) for p in facing], (13, 15, 21))
        _trim(d, [px(*p) for p in facing[:9]], 31, rng)
        seam([(114, 46), (115, 55), (122, 60), (140, 56), (161, 48), (186, 36), (189, 26)], 0)
        seam([(117, 46), (118, 54), (123, 57), (140, 53), (161, 45), (184, 34), (186, 26)], 0)
        _trim(d, [px(131, 19), px(158, 18), px(184, 16)], 24, rng)
        eyelets = [(124, 48), (141, 39), (157, 33), (171, 29), (184, 25)]
        for pos in eyelets:
            x, y = px(*pos)
            for r, color in [(38, '#09090a'), (33, '#727878'), (31, '#e0e3df'), (27, '#a7aea9'),
                             (24, '#636b71'), (22, '#deded5'), (19, '#05080c')]:
                d.ellipse((x-r, y-r, x+r, y+r), color)
            d.arc((x-29, y-29, x+29, y+29), 196, 310, '#fffef7', 6)
            d.arc((x-25, y-25, x+25, y+25), 35, 128, '#f9f8f4', 4)

        # Rubber toe cap and the small ribbed guard just below the twin toe seams.
        cap = [(211, 0), (210, 12), (205, 32), (201, 51), (199, 71)]
        seam([(y-4, s) for y, s in cap], 0)
        seam([(y-6, s) for y, s in cap], 0)
        d.polygon([px(*p) for p in cap+[(243, 72), (243, 0)]], '#eeeae0')
        d.line([px(*p) for p in cap], '#bdbbac', 7)
        d.line([px(y+1.5, s) for y, s in cap], '#fffdf0', 6)

    # Three courses of ivory braided lace across the dark tongue.
    for i, (y, s) in enumerate(eyelets[2:]):
        for side in (1, -1):
            start = atlas(y, s*side)
            ey, es = eyelets[min(i+3, 4)]
            end = atlas(ey, -side*es)
            if i == 2 and side < 0:
                continue
            for width, color in [(56, '#080a0e'), (51, '#948971'), (46, '#c9bfa0'), (37, '#ede7cd'), (23, '#fff9e6')]:
                d.line([start, end], color, width)
            for x, v in np.linspace(start, end, 34):
                d.line((x-16, v-4, x, v+2, x+16, v-4), '#d3cbb1', 2)
    return _finish('canvas', img, .88, 5, True)


def _lining():
    """The quilted bed and its dark inspection mark share a map with the pile."""
    img = Image.new('RGB', (1024, 768), '#ede7cf')
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 1023, 462), '#edece2')
    for y in range(65, 1000, 79):
        for j in range(3):
            _stitch(d, [(y+j*7, 8), (y+j*7+1, 451)], 2, 15, (159, 155, 141))
    d.ellipse((290, 198, 364, 258), outline='#646055', width=7)
    d.arc((277, 201, 365, 263), 80, 226, '#757165', 4)
    rng = np.random.default_rng(746)
    for _ in range(16000):
        x, y = rng.integers((0, 462), (1024, 768))
        v = int(rng.integers(188, 237))
        d.arc((x, y, x+8, y+7), 0, 290, (v+13, v+6, v-15), 2)
    return _finish('lining', img, .96, 8, True)


def _dress(upper, tongue):
    bounds, _, _ = insole_sides(INSIDE + WALL)

    def wrap(face, x, y, z):
        if face.material_index:
            if face.normal.z > .99 and face.center.z < .025:
                return (y+12)/256, (x+58)/192
            u = (x+55)/128 if abs(face.normal.y) > .7 else (y+12)/256
            return u, (490 + ((z-20)*2.5 if abs(face.normal.z) < .8 else (x+50)*2.4))/768
        # Arc length around the same transverse section used by _hull.
        l, r = bounds(y)
        a = (r-l)/2
        top = np.interp(y, *zip(*ROOF))
        zs = min(62, 12+.6*(top-12))
        t = np.linspace(0, pi/2, 40)
        arc = np.r_[0, np.cumsum(np.hypot(a*np.diff(np.sin(t)**.8), (top-zs)*np.diff(np.cos(t))))]
        dx = x-(l+r)/2
        angle = np.arcsin(min(1, abs(dx)/max(a, .01))**1.25)
        s = np.interp(angle, t, arc) if z > zs else arc[-1]+zs-z
        return (y+12)/256, .5 + np.copysign(s, dx)/256

    _uv(upper, wrap)
    img = Image.new('RGB', (512, 512), '#ebe4ca')
    d = ImageDraw.Draw(img)
    edge = [(67, 395), (48, 183), (65, 94), (111, 41), (394, 41), (448, 94), (464, 180), (445, 395)]
    d.polygon(list(map(tuple, K.smooth(edge))), '#181a20')
    for inset in (12, 28):
        _stitch(d, [(x+inset if x < 256 else x-inset, y+inset) for x, y in edge], 4, 20)
    _trim(d, edge, 43, np.random.default_rng(156))
    tongue.data.materials[0] = _finish('tongue', img, .91, 6, True)
    _uv(tongue, lambda f, x, y, z: ((x+34)/64, (156-z)/80) if f.normal.y > .9
        else ((x+34+(y-140)*.4)/64, .82+(z-93)/400))


def _rubber():
    """Mould lines in the white foxing. Tread pattern inferred, underside hidden in the film."""
    k = 5
    h, w = 160*k, 264*k
    v, u = np.indices((h, w), dtype=np.float32) / k
    x, y = v-58, u-14
    # The tread imprint is bounded by two concentric mould lines following the last.
    tread = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(tread)
    for grow, color in [(8, 185), (6.6, 0), (5, 150), (3.5, 0), (1, 255)]:
        bounds, y0, y1 = insole_sides(grow)
        ys = np.linspace(y0, y1, 150)
        path = [((a+14)*k, (bounds(a)[i]+58)*k) for i in (0, 1) for a in (ys if i else ys[::-1])]
        d.polygon(path, color)
    ribs = np.minimum(np.abs((y+.65*x)%12-6), np.abs((y-.65*x)%12-6))
    block = np.minimum(ribs, np.abs((y+.002*x*x)%36-18)*.56)
    inside = np.asarray(tread)
    height = np.where(inside == 255, np.clip((block-.36)*1.6, 0, 1), 1-inside/255.)
    # Circular pivot area and moulded size lozenge.
    rad = np.hypot(y-163, x+5)
    height = np.where(rad < 32, np.clip((abs(rad%5-2.5)-.34)*1.5, 0, 1), height)
    mask = Image.new('L', (w, h), 0)
    pen = ImageDraw.Draw(mask)
    pen.rounded_rectangle((410, 236, 627, 346), radius=46, fill=255, outline=120, width=8)
    pen.text((519, 289), '225', font=ImageFont.load_default(60), anchor='mm', fill=100, stroke_width=2)
    mark = np.array(mask)
    mark[:, 410:628] = mark[:, 410:628][:, ::-1]
    height = np.where(mark > 0, mark/255., height)
    dy, dx = np.gradient(height)
    value = 225 - 72*(1-height) + 52*dy + 38*dx
    z = 157-v
    side = 232 + 5*np.cos(z*.6) - 10*np.exp(-z*.25)
    for seam in (3, 13, 24):
        side -= 49*np.exp(-((z-seam)/.95)**2)
        side += 12*np.exp(-((z-seam-1.6)/1.1)**2)
    side -= (z < 12) * (6+6*np.sin(4*u) + 6*np.cos(.82*u)*np.cos(.89*z))
    value = np.where(v > 114, side, value)
    rubber = np.clip(value[..., None]+np.array([4, 2, -9]), 0, 255)
    return _finish('rubber', Image.fromarray(rubber.astype(np.uint8)), .56)


def _foxing(face, x, y, z):
    if face.normal.z < -.99 and face.center.z < .001:
        return (y+14)/264, (x+58)/160
    return (y+14)/264, (157-z)/160


def _heel_stamp():
    """Ship the small ink mask with the sheet so replay machines need no fonts."""
    mask = Image.new('L', (368, 86), 0)
    d = ImageDraw.Draw(mask)
    d.text((4, 2), 'WARRIOR', font=ImageFont.load_default(44), fill=255, stroke_width=2, anchor='lt')
    font = ImageFont.truetype('DroidSansFallbackFull.ttf', 21)
    d.text((4, 47), '上海回力鞋业有限公司', font=font, fill=255, anchor='lt')
    size = Image.new('L', (128, 80), 0)
    pen = ImageDraw.Draw(size)
    pen.ellipse((2, 2, 125, 77), outline=255, width=5)
    pen.text((64, 40), '225(2.5)', font=ImageFont.load_default(24), anchor='mm', fill=255, stroke_width=1)
    mask.paste(size, (229, 1))
    mask.save(K.TEX.parent / 'insole_print.png')


def _round_toe(upper):
    """Refine only the exposed arch over the toes, after cutting the lining.

    Split transverse chords and their diagonals together. The new point moves
    towards the half-angle point on the arch in _hull, by at most 0.09 mm.
    """
    import bmesh
    from mathutils import Vector

    mesh = bmesh.new()
    mesh.from_mesh(upper.data)

    def triangulate_cap():
        cap = [face for face in mesh.faces if not face.material_index and
               len(face.verts) > 3 and all(v.co.y > .19 for v in face.verts)]
        bmesh.ops.triangulate(mesh, faces=cap)

    triangulate_cap()
    bounds, _, _ = insole_sides(INSIDE + WALL)

    def section(p):
        x, y, z = np.array(p)*1000
        l, r = bounds(y)
        a = (r-l)/2
        top = np.interp(y, *zip(*ROOF))
        h = top-min(62, 12+.6*(top-12))
        u = np.clip((x-(l+r)/2)/a, -1, 1)
        return np.arccos(np.sign(u)*abs(u)**1.25), np.array([a, h])

    def arch(t):
        return np.array([np.sign(np.cos(t))*abs(np.cos(t))**.8, np.sin(t)])

    offsets = {}
    for edge in mesh.edges:
        a, b = (v.co for v in edge.verts)
        if min(a.y, b.y) < .200 or min(a.z, b.z) < .036 or min(a.y, b.y) > .2379:
            continue
        if any(f.material_index != 0 for f in edge.link_faces):
            continue
        ta, ra = section(a)
        tb, rb = section(b)
        if abs(ta-tb) < .1:
            continue  # along the shoe, not across a chord
        sag = (arch((ta+tb)/2) - (arch(ta)+arch(tb))/2) * (ra+rb)/2
        dx, dz = sag*min(1., .09/np.linalg.norm(sag))
        offsets[edge] = (dx/1000, 0, dz/1000)

    for edge, delta in offsets.items():
        _, mid = bmesh.utils.edge_split(edge, edge.verts[0], .5)
        mid.co += Vector(delta)
    triangulate_cap()
    mesh.to_mesh(upper.data)
    mesh.free()


@model
def canvas_shoe():
    """Canvas fleece-lined shoe (size 225, rigid body stand-in for giving upper).
    y=0 heel to y=0.232 toe, sole bed at z=0.024 m, open mouth y=0..0.130 m, opaque toe box y=0.130..0.234 m."""
    _heel_stamp()
    white, black, fleece = _rubber(), _upper_print(), _lining()
    roof = lambda y: float(np.interp(y, *zip(*ROOF)))
    upper = _hull('upper', INSIDE + WALL, 12.0, roof, black, 62.0)
    # Cut collar contour along y <= 136 mm
    collar = K.extrude('collar', [(y / 1e3, z / 1e3) for y, z in COLLAR_LINE] + [(.138, .22), (-.02, .22)], -.09, .09, fleece, axes='yzx')
    K.cut(upper, collar)
    # Cut full inner foot cavity from BED (24 mm) up to roof-WALL
    K.cut(upper, _hull('cavity', INSIDE, BED, lambda y: roof(y) - WALL, fleece, 58.0))
    # Cut open mouth well down into cavity (y from heel+2 mm to 132 mm, wide enough for flexible insole to flex through)
    f, y0, _ = insole_sides(INSIDE)
    ys = np.linspace(y0 + 2.0, 132.0, 20)
    well = [(f(y)[1] / 1e3 - 0.0005, y / 1e3) for y in ys] + [(f(y)[0] / 1e3 + 0.0005, y / 1e3) for y in ys[::-1]]
    K.cut(upper, K.extrude('well', well, 0.052, 0.22, fleece))
    # White rubber sole band (z = 0..38 mm)
    band = _hull('band', INSIDE + WALL + 4.5, 0.0, lambda y: 38.0, white, 37.0)
    K.cut(band, _hull('seat', INSIDE + WALL + 0.15, 11.8, lambda y: 90.0, white, 80.0))
    # Open folded-forward canvas/fleece tongue rooted cleanly into the front vamp
    tongue = K.loft(
        'tongue',
        [
            [
                (x * w - 0.002, y + 0.0025 * sgn, z)
                for sgn, xs in ((-1, (-1, -.5, 0, .5, 1)), (1, (1, .5, 0, -.5, -1)))
                for x in xs
            ]
            for y, z, w in (
                (0.134, 0.095, 0.022),
                (0.137, 0.112, 0.025),
                (0.141, 0.128, 0.026),
                (0.145, 0.142, 0.024),
                (0.148, 0.153, 0.018),
            )
        ],
        fleece,
    )
    _round_toe(upper)
    _dress(upper, tongue)
    _uv(band, _foxing)
    return [upper, band, tongue]


def _mat():
    """Blue-black bench covering with a pressed grain, rubbed centre and a few lint fibres."""
    rng = np.random.default_rng(53)
    y, x = np.indices((1024, 1024), dtype=np.float32)/1024
    wear = 4*np.exp(-((x-.46)**2 + (y-.52)**2)*15)
    for size, weight in [(9, 2), (160, 1.6), (900, 3)]:
        grain = Image.fromarray(rng.normal(size=(size, size)).astype(np.float32))
        wear += weight*np.asarray(grain.resize((1024, 1024), Image.Resampling.BICUBIC))
    im = Image.fromarray(np.clip(wear[..., None]+[20, 28, 30], 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(140):
        a, b = rng.integers(1024, size=2)
        d.line((a, b, a+rng.integers(-2, 3), b+1), '#79786f' if rng.random() < .15 else '#414d4e')
    return _finish('bench', im, .9, 3)


def _packing():
    """Open retail carton on the rear left. Printed panels and folded ends, kraft insert and packing slip."""
    aqua = (5, 188, 192)
    ink = (12, 28, 37)
    img = Image.new('RGB', (1024, 512), aqua)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype('DroidSansFallbackFull.ttf', 57)
    d.rounded_rectangle((193, 203, 355, 354), 12, ink)
    d.text((273, 279), '得物', fill='white', anchor='mm', font=font, stroke_width=1)
    d.text((393, 205), '运动潮流好物', font=font, fill=ink, anchor='lt', stroke_width=1)
    d.text((393, 290), '上得物先鉴别', font=font, fill=ink, anchor='lt', stroke_width=1)
    front = _finish('carton', img, .65)
    img = Image.new('RGB', (720, 480), aqua)
    strip = Image.new('RGB', (530, 114), ink)
    ImageDraw.Draw(strip).text((268, 52), 'IZON   POI', font=ImageFont.load_default(100), fill='white', anchor='mm')
    img.paste(strip.rotate(90, expand=True), (383, -17))
    d = ImageDraw.Draw(img)
    rng = np.random.default_rng(16)
    for n in range(16):
        d.line((46, 96+n*16, int(rng.integers(193, 325)), 96+n*16), ink, 9 if n < 3 else 3)
    side = _finish('carton_side', img, .56)
    aqua_mat = K.material('ambulance_aqua', np.array(aqua)/255., .68)
    kraft = K.material('ambulance_kraft', (.72, .55, .35), .86)
    x0, x1, y0, y1, h, t = -.426, -.122, .296, .493, .116, .003
    parts = [K.box('carton_base', (x0, y0, 0), (x1, y1, t), aqua_mat, .0007, 2),
             K.box('kraft', (x0+.007, y0+.005, t), (x1-.007, y1-.005, t+.002), kraft, .0005, 2)]
    for y in [y0, y1-t]:
        wall = K.box('long_panel', (x0, y, t), (x1, y+t, h), aqua_mat, .0007, 2)
        K.paint(wall, front, lambda p, n: n.y < -.99 and y == y0)
        parts.append(K.fit_uv(wall, (x0, t), (x1, h), (0, 2)))
    for x in [x0, x1-t]:
        wall = K.box('end_panel', (x, y0+t, t), (x+t, y1-t, h), aqua_mat, .0008, 2)
        K.paint(wall, side, lambda p, n: abs(n.x) > .99)
        parts.append(K.fit_uv(wall, (y0+t, t), (y1-t, h), (1, 2)))
        a = x+t if x == x0 else x-.002
        parts.append(K.box('return', (a, y0+.004, t), (a+.002, y1-.004, h-.001), aqua_mat, .0007, 2))
    img = Image.new('RGB', (512, 320), '#eeeae0')
    d = ImageDraw.Draw(img)
    for x in range(33, 213, 5):
        d.line((x, 32, x, 92), ink, int(rng.integers(1, 5)))
    for col in [30, 270]:
        for row in range(126 if col == 30 else 40, 286, 12):
            d.line((col, row, col+int(rng.integers(110, 210)), row), '#596060', 3)
    slip = K.box('packing_slip', (-.301, y1-t-.0004, .023), (-.177, y1-t, .102), _finish('slip', img, .82))
    parts.append(K.fit_uv(slip, (-.301, .023), (-.177, .102), (0, 2)))
    return parts


def _stores(ground, steel):
    """Packing bench, carton stack, white tote and storage shelving seen beyond the mat."""
    parts = []
    carton = Image.new('RGB', (640, 464), '#b98a56')
    d = ImageDraw.Draw(carton)
    d.rectangle((281, 0, 364, 464), '#c5965d')
    d.rectangle((382, 38, 581, 346), '#efeae1')
    d.rectangle((60, 66, 215, 201), '#e3af52')
    d.text((82, 109), '↑ ↑', font=ImageFont.truetype('DejaVuSans-Bold.ttf', 59), fill='#352820')
    rng = np.random.default_rng(339)
    for base in [60, 164, 260]:
        for x in range(403, 561, 5):
            d.line((x, base, x, base+40), '#373539', int(rng.integers(1, 5)))
        d.line((402, base+52, 500, base+52), '#686469', 5)
    board = _finish('shipping_label', carton, .84)
    paper = K.material('ambulance_shipping', (.68, .5, .31), .85)
    bins = K.material('ambulance_bins', (.20, .35, .54), .57)
    milk = K.material('ambulance_tote', (.87, .91, .94), .44)

    def add_box(x, y, z, w, h):
        ob = K.box('shipping_case', (x, y, z), (x+w, y+.33, z+h), paper, .003, 2)
        K.paint(ob, board, lambda p, n: n.y < -.99)
        parts.append(K.fit_uv(ob, (x, z), (x+w, z+h), (0, 2)))

    for j in range(2):
        add_box(-.427+j*.016, .678+j*.009, ground+j*.397, .444, .397)
    # Packing tape over the top seam.
    tape = K.material('ambulance_tape', (.76, .61, .40), .33)
    parts.append(K.box('tape', (-.216, .688, ground+.794), (-.158, 1.016, ground+.7943), tape))
    add_box(-.256, -.288, ground, .39, .25)
    # A tapered plastic tote on two cartons.
    for j in range(2):
        add_box(.138+j*.01, .73, ground+j*.243, .383, .243)
    z = ground+.486
    sections = [(.119, .108, 0), (.14, .13, .185), (.144, .134, .186), (.144, .134, .192),
                (.135, .125, .192), (.115, .104, .005)]
    rings = [[(.34+x, .883+y, z+h) for x, y in K.rounded_rect((-a, -b), (a, b), .026, 5)]
             for a, b, h in sections]
    parts.append(K.loft('sorting_tote', rings, milk))
    for x in [-1.31, -.506]:
        for y in [.928, 1.335]:
            parts.append(K.box('stanchion', (x, y, ground), (x+.031, y+.03, .92), steel, .002, 1))
    for j in range(4):
        z = ground+.058+.423*j
        parts.append(K.box('shelf', (-1.277, .94, z-.028), (-.508, 1.351, z), steel, .003, 1))
        add_box(-1.248, .985, z, .39, .272)
        for i in range(2 if j != 2 else 1):
            level = z+.154*i
            parts.append(K.box('bin', (-.819, .982, level), (-.551, 1.322, level+.138), bins, .012, 2))
            parts.append(K.box('lid', (-.825, .976, level+.138), (-.545, 1.33, level+.154), milk, .005, 2))
    return parts


@model
def shoe_lab(ground=-0.75):
    """Xense packing station. Table footprint unchanged. Off-camera walls and storage estimated."""
    from models.room import ceiling
    wall = K.material('ambulance_lab_wall', (.81, .83, .83), .86)
    steel = K.material('ambulance_powder_coat', (.78, .81, .83), .38, .18)
    img = Image.new('RGB', (512, 512), '#9e9a91')
    ImageDraw.Draw(img).rectangle((0, 0, 511, 511), outline='#77746f', width=1)
    floor = _finish('tile', img, .42, 6)
    x0, x1, y0, y1, h = -1.6, 1.6, -1.8, 1.8, 1.8
    parts = [
        K.box('top', (-.44, -.45, -.03), (.44, .52, 0), _mat(), .003, 2),
        K.box('wall_back', (x0 - .2, y1, ground), (x1 + .2, y1 + .2, h), wall),
        K.box('wall_front', (x0 - .2, y0 - .2, ground), (x1 + .2, y0 - .0005, h), wall),
        K.box('wall_left', (x0 - .2, y0, ground), (x0 - .0005, y1 - .0005, h), wall),
        K.box('wall_right', (x1 + .0005, y0, ground), (x1 + .2, y1 - .0005, h), wall),
        K.box('floor', (x0 - .2, y0 - .2, ground - .1), (x1 + .2, y1 + .2, ground), floor),
        ceiling(x0, x1, y0, y1, h),
    ]
    for x in (-.366, .323):
        for y in (-.401, .439):
            parts.append(K.box('square_tube', (x, y, ground), (x+.043, y+.043, -.03), steel, .003, 2))
    for y in (-.401, .439):
        parts.append(K.box('rail', (-.323, y, ground+.121), (.323, y+.043, ground+.16), steel, .002, 2))
    cut_up(parts)
    K.fit_uv(parts[0], (-.45, -.46), (.45, .53))
    K.box_uv(parts[5], .61)
    light = K.material('ambulance_diffuser', (.96, .987, 1.), .48, emit=24.)
    for x, y in [(-.55, -.46), (.72, -.4), (.11, .85)]:
        parts.append(K.box('housing', (x-.092, y-.615, h-.08), (x+.092, y+.615, h-.05), steel, .004, 2))
        parts.append(K.box('lamp', (x-.081, y-.60, h-.09), (x+.081, y+.60, h-.08), light, .003, 2))
    return parts + _packing() + _stores(ground, steel)
