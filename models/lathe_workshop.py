"""Quick-change tool post on a bench lathe. PeerTube a2LhkWxg6TDunijHNKd5eV, 40–60 s.
All maps drawn here. Machine dimensions in mm. The fitting parts are in trolley_and_umbrella.py.
"""

from math import atan2, cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K


def _grain(size, rgb, seed, wear=1, turned=False):
    """Pitting, grinding tracks, oil stain and isolated scratches, in sRGB."""
    rng = np.random.default_rng(seed)
    w, h = size

    def field(n, m):
        a = rng.normal(size=(m, n)).astype('f')
        return np.asarray(Image.fromarray(a).resize(size, Image.Resampling.BICUBIC))

    x, y = np.meshgrid(np.arange(w) - w / 2, np.arange(h) - h / 2)
    stain = field(8, 8) + 0.55 * field(30, 30) + 0.35 * field(84, 84)
    grain = field(w, h)
    if turned:
        tracks = rng.normal(size=w + h)[np.rint(2 * np.hypot(x, y)).astype(int)]
    else:
        tracks = field(5, h)
    lum = wear * (7 * stain + 6 * grain + 4 * tracks + 3 * field(w // 4, h // 4))
    lum -= wear * 26 * np.maximum(0, grain + stain * 0.61 - 2.2)
    pixels = rgb + lum[..., None] + np.maximum(0, -stain[..., None]) * [3.0, 0.5, -6.0]
    im = Image.fromarray(pixels.clip(0, 255).astype('uint8'))
    d = ImageDraw.Draw(im, 'RGBA')
    for i in range(int(w * h * wear / 850)):
        x, y = rng.random(2) * [w, h]
        a = rng.normal(0, 0.26) + rng.choice([0, 0, 0, 1.2, rng.uniform(-1.5, 1.5)])
        r = rng.exponential(w / 38)
        d.line((x, y, x + r * cos(a), y + r * sin(a)), ((31, 24, 18, 49) if i % 2 else (255, 250, 230, 62)))
    return im


def _mat(name, im, rough=0.36, metal=0.76):
    path = K.TEX / f'trolley_lathe_{name}.jpg'
    im.save(path, quality=95, subsampling=0)
    return K.material('lathe_' + name, rough=rough, metal=metal, image=path)


def _stock(name, rgb, rough=0.36, metal=0.76, wear=1):
    existing = K.bpy.data.materials.get('lathe_' + name)
    return existing or _mat(name, _grain((384, 384), rgb, 244, wear), rough, metal)


def _face(ob, mat, lo, hi, test=lambda p, n: n.z > 0.99, axes=(0, 1)):
    """A print on selected faces only. Keep the original projection elsewhere."""
    uv = ob.data.uv_layers.active.data
    ob.data.materials.append(mat)
    for f in ob.data.polygons:
        if test(f.center, f.normal):
            f.material_index = len(ob.data.materials) - 1
            for i in f.loop_indices:
                p = ob.data.vertices[ob.data.loops[i].vertex_index].co
                uv[i].uv = [(p[a] * 1000 - l) / (h - l) for l, h, a in zip(lo, hi, axes)]
    return ob


def _rings(name, diameter, colours, base=(162, 167, 174)):
    im = _grain((512, 512), base, 10, turned=True)
    d = ImageDraw.Draw(im, 'RGBA')
    for r, width, colour in colours:
        a = 512 * r / diameter
        d.ellipse((256 - a, 256 - a, 256 + a, 256 + a), outline=colour, width=max(1, round(512 * width / diameter)))
    return _mat(name, im, 0.31, 0.83)


def turret(post, collar, hole, bolt):
    # Bright index marks sit just inside the forty teeth. Bluing survives in the flutes.
    im = _grain((768, 768), (201, 205, 209), 61, turned=True)
    d = ImageDraw.Draw(im, 'RGBA')

    def point(i, r):
        a = pi * i / 20
        return 384 + 9.6 * r * cos(a), 384 - 9.6 * r * sin(a)

    for i in range(40):
        x, y = point(i, 35.6)
        d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=(253, 248, 229, 208), outline=(45, 42, 38, 105), width=2)
        if i % 5 == 0:
            d.line((point(i, 31.5), point(i, 34)), (35, 32, 26, 171), width=4)
    for r, c in [(37, 60), (36.8, 245), (18, 68), (17.5, 60), (17.2, 243)]:
        a = 9.6 * r
        d.ellipse((384 - a, 384 - a, 384 + a, 384 + a), outline=(c, c, c, 180), width=2)
    post.data.materials[0] = _stock('splines', (139, 144, 154), 0.29, 0.84)
    K.box_uv(post, 0.054)
    K.paint(post, _stock('flutes', (65, 67, 70), 0.41), lambda p, n: p.xy.length < 0.0382 and abs(n.z) < 0.5)
    _face(post, _mat('index', im, 0.31, 0.8), (-40, -40), (40, 40), lambda p, n: n.z > 0.99 and p.z > 0.0649)
    hole.data.materials[0] = K.material('oiler', (0.025, 0.021, 0.018), 0.59, 0.2)
    collar.data.materials[0] = _stock('sleeve', (112, 117, 123), 0.28, 0.86)
    rings = _rings(
        'washer',
        34,
        [
            (16.4, 0.3, 'white'),
            (15.8, 0.8, '#4e4944'),
            (14.9, 0.3, 'white'),
            (13.2, 0.6, '#605749'),
            (12.4, 0.2, 'white'),
            (7, 1, '#382e25'),
        ],
    )
    _face(collar, rings, (-17, -17), (17, 17))
    bolt.data.materials[0] = _stock('forged', (71, 75, 83), 0.36, 0.75)
    K.box_uv(bolt, 0.026)
    K.paint(bolt, _stock('nut_chamfer', (201, 202, 203), 0.28, 0.88), lambda p, n: p.z > 0.075 and n.z > 0.3)
    stud = _rings('centre', 12, [(5.4, 0.32, '#faf6e7'), (4.9, 0.8, '#353231'), (3.75, 0.32, '#ebe5d6'), (2.3, 2.3, '#141417')])
    _face(bolt, stud, (-6, -6), (6, 6), lambda p, n: p.z > 0.0898)
    return [post, collar, hole, bolt]


def clamp(parts):
    band, rod0, rod1, knob, dot = parts
    band.data.materials[0] = _stock('band', (39, 41, 47), 0.43, 0.58, 1.1)
    K.box_uv(band, 0.09)
    _face(band, _stock('worn_rim', (134, 130, 123), 0.38, 0.68, 1.6), (-63, -45), (46, 45))
    for ob in (rod0, rod1, knob):
        ob.data.materials[0] = _stock('oxide', (47, 49, 56), 0.26, 0.72)
        K.paint(ob, _stock('pins', (160, 158, 151), 0.25, 0.85), lambda p, n: n.z > 0.4)
    dot.data.materials[0] = _rings('brass', 6, [(2.9, 0.4, '#aa792c'), (1.1, 1.1, '#2b2212')], (240, 197, 89))
    _face(dot, dot.data.materials[0], (-55, -3), (-49, 3))
    return parts


def adjustment_head(name, profile, mat):
    """Turn the visible head more finely, keeping the embedded 24-sided base."""
    r = profile[1][0]
    rim = 0.067  # top of the height arm
    head = K.revolve(name, [*profile[:2], (r, rim), (r, rim + 0.00025), *profile[2:]], mat, 48)
    # Below the rim the new points lie halfway along the old chords.
    # Above it the largest displacement is 7.8 mm * (1 - cos(pi / 24)).
    for v in head.data.vertices:
        p = v.co
        if p.z <= rim + 1e-8 and round(atan2(p.y, p.x) * 24 / pi) % 2:
            p.xy = p.xy * cos(pi / 24)
    return head


def holder(parts):
    body, *screws, foot, nut, slotted = parts
    body.data.materials[0] = _stock('holder', (55, 59, 66), 0.37, 0.74)
    K.box_uv(body, 0.085)
    for loop in body.data.uv_layers.active.data:
        loop.uv.x += 0.5
    im = _grain((750, 500), (171, 175, 180), 71, 1.28)
    d = ImageDraw.Draw(im, 'RGBA')
    for u in (115, 395, 655):
        d.ellipse((u - 68, 22, u + 68, 158), outline=(44, 38, 32, 206), width=7)
    font = ImageFont.truetype('DejaVuSans.ttf', 36)
    for dx, dy, colour in ((2, 3, '#e6e1d3'), (0, 0, '#393531')):
        d.text((538 + dx, 174 + dy), 'AD 2075', fill=colour, anchor='mm', font=font)
    _face(body, _mat('stamp', im, 0.34, 0.77), (37.5, 20), (-37.5, 70), lambda p, n: n.z > 0.99 and p.z > 0.0599, (1, 0))
    for ob in screws:
        ob.data.materials[0] = _stock('square', (68, 69, 74), 0.37, 0.71)
        K.box_uv(ob, 0.027)
        K.paint(ob, _stock('square_tip', (174, 177, 181), 0.28, 0.85), lambda p, n: n.z > 0.35)
    foot.data.materials[0] = _stock('arm', (38, 40, 46), 0.42, 0.54)
    K.box_uv(foot, 0.028)
    nut.data.materials[0] = _stock('adjust', (72, 76, 83), 0.31, 0.77)
    _face(nut, _rings('stop', 16, [(7, 0.4, 'white'), (6.4, 0.4, '#484848'), (4, 0.5, '#202020')]), (37, -3), (53, 13))
    im = _grain((196, 196), (153, 157, 165), 19, turned=True)
    d = ImageDraw.Draw(im)
    d.ellipse((2, 2, 194, 194), outline='#49423f', width=6)
    d.line((4, 65, 192, 138), '#efeadd', width=29)
    d.line((4, 62, 192, 135), '#272221', width=23)
    _face(slotted, _mat('drive', im, 0.34, 0.73), (26.5, -19), (35.5, -10))
    return parts


# Fixed machine. Coordinates below are relative to the work plane, in the
# player's frame. Two feed screws are perpendicular to one another.
def _mm(v):
    return tuple(x * 0.001 for x in v)


def _box(name, lo, hi, mat, r=0, scale=170, segments=1):
    return K.box_uv(K.box(name, _mm(lo), _mm(hi), mat, r * 0.001, segments), scale * 0.001)


def _turn(name, p, profile, mat, n=32, rot=(0, 0, 0)):
    return K.move(K.revolve(name, [_mm(q) for q in profile], mat, n), _mm(p), rot)


def _ball(name, p, r, mat):
    return _turn(name, p, [(r * sin(i * pi / 9), -r * cos(i * pi / 9)) for i in range(10)], mat, 20)


def _metals():
    return (
        _stock('iron', (43, 47, 53), 0.44, 0.57, 1.25),
        _stock('ground', (136, 140, 146), 0.32, 0.78, 1.18),
        K.material('lathe_nickel', (0.72, 0.73, 0.76), 0.255, 0.88),
        K.material('lathe_grease', (0.115, 0.11, 0.105), 0.4, 0.38),
    )


def _dial(name, at, rot, angle, stock):
    iron, ground, nickel, _black = stock
    # Micrometer drum, knurled grip and ball crank on a square-ended spindle.
    im = _grain((1200, 160), (201, 201, 192), 43, 0.56)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype('DejaVuSans.ttf', 38)
    for i in range(-3, 97):
        x = 12 * i + 41
        d.line((x, 159, x, 94 if i % 10 == 0 else 110 if i % 5 == 0 else 129), '#29231f', width=3)
        if i % 10 == 0:
            d.text((x, 57), str(i), font=font, anchor='mm', fill='#241f1b')
    drum = _turn('drum', (0, 0, 0), [(0, 4), (19, 4), (20, 5), (20, 20), (19, 21), (0, 21)], _mat('division', im, 0.31, 0.69), 48)
    uv = drum.data.uv_layers.active.data
    for loop in drum.data.loops:
        v = drum.data.vertices[loop.vertex_index].co
        uv[loop.index].uv.y = np.clip((v.z - 0.005) / 0.015, 0.005, 0.995)
    K.paint(drum, ground, lambda p, n: abs(n.z) > 0.2)
    im = _grain((768, 64), (125, 120, 113), 52)
    d = ImageDraw.Draw(im, 'RGBA')
    for k in range(-64, 850, 8):
        d.line((k, 0, k + 31, 64), (25, 22, 18, 202), width=3)
        d.line((k, 0, k - 31, 64), (242, 242, 232, 199), width=3)
    grip = _turn('grip', (0, 0, 0), [(0, 21), (19, 21), (20, 22), (20, 27), (19, 28), (0, 28)], _mat('knurl', im, 0.38, 0.7), 40)
    K.paint(grip, ground, lambda p, n: abs(n.z) > 0.2)
    parts = [
        _turn('gland', (0, 0, 0), [(0, -2), (18, -2), (19, 1), (19, 3), (16, 4.2), (0, 4.2)], iron),
        drum,
        grip,
        _turn('spigot', (0, 0, 0), [(0, 28), (13, 28), (12, 29), (8, 30), (7, 39), (0, 39)], nickel, 24),
        _ball('boss', (0, 0, 43), 11, nickel),
    ]
    x, y = cos(radians(angle)), sin(radians(angle))
    for r in (-21, 41):
        parts.append(_ball('weight', (x * r, y * r, 43), 8 if r < 0 else 9, nickel))
    rod = _turn('crank', (0, 0, 43), [(0, -21), (4, -21), (3.3, 15), (4.8, 39), (0, 39)], nickel, 16, (0, 90, 0))
    parts.append(K.move(rod, rot=(0, 0, angle)))
    drum.name = name + '_drum'
    return [K.move(ob, _mm(at), rot) for ob in parts]


def slide(top):
    stock = _metals()
    iron, ground, nickel, black = stock
    top.data.materials[0] = iron
    top.data.materials[1] = black
    K.box_uv(top, 0.15)
    im = _grain((1250, 620), (116, 121, 128), 15, 1.22)
    d = ImageDraw.Draw(im, 'RGBA')
    for y in (360, 160):
        d.ellipse((225, y - 75, 375, y + 75), outline=(233, 231, 211, 197), width=6)
        d.ellipse((228, y - 72, 372, y + 72), outline=(59, 53, 45, 210), width=2)
        for s in (-1, 1):
            d.line((363, y + s * 32, 1250, y + s * 32), (249, 240, 222, 211), width=5)
    d.rectangle((6, 6, 1244, 614), outline=(217, 212, 196, 160), width=4)
    _face(top, _mat('plate', im, 0.315, 0.79), (-200, -52), (50, 72), lambda p, n: n.z > 0.98 and p.z > -0.001)
    _face(top, _stock('oiled', (160, 145, 109), 0.37, 0.58, 1.3), (-200, -52), (50, 72), lambda p, n: n.z > 0.98 and p.z < -0.014)
    # Dovetail, gib strip, swivelling compound, saddle and cross slide.
    parts = [
        _box('saddle', (-121, -17, 4), (129, 98, 14), iron, 2),
        _box('cross', (-124, -15, 14), (129, 96, 19), ground, 0.8),
        _box('gib', (-124, -16, 12), (128, -14, 16), black, 0.6),
        _box('feed', (102, -14, 1), (134, 94, 22), iron, 1.5),
        _turn('swivel', (10, 44, 19), [(0, 0), (75, 0), (76, 1), (76, 8), (75, 9), (0, 9)], iron, 64),
        _box('compound', (-39, -35, 28), (59, 196, 34.2), iron, 1),
        _box('bearing', (-19, 177, 14), (39, 202, 34), iron, 2),
        _box('dovetail', (-42, -32, 30), (62, 182, 34.2), ground, 0.6),
        _box('gib_strip', (61, -32, 31), (65, 183, 34.2), black, 0.5),
    ]
    im = _grain((800, 800), (138, 140, 145), 11, turned=True)
    d = ImageDraw.Draw(im)
    for i in range(180):
        a = i * pi / 90

        def xy(r, a=a):
            return 400 + 5.25 * r * cos(a), 400 + 5.25 * r * sin(a)

        d.line((xy(75), xy(68 if i % 5 == 0 else 71)), fill='#25201a', width=2)
        if i % 15 == 0:
            d.text(xy(63), str((i * 2) % 90), font=ImageFont.truetype('DejaVuSans.ttf', 24), fill='#24211c', anchor='mm')
    _face(parts[4], _mat('swivel', im), (-66, -32), (86, 120))
    for x in (-51, 71):
        parts += [
            _turn('washer', (x, 44, 28), [(0, 0), (10, 0), (10, 1.7), (0, 1.7)], black, 24),
            _turn('hex', (x, 44, 29.7), [(0, 0), (8, 0), (8, 6), (7, 7), (0, 7)], ground, 6),
            _turn('stud', (x, 44, 36.7), [(0, 0), (4, 0), (4, 1), (3.6, 1.4), (0, 1.4)], nickel, 16),
        ]
    for x in (-117, -89, 96, 119):
        parts.append(
            _turn('plug', (x, -16, 10), [(0, -1), (3.2, -1), (3.2, 1.5), (1.7, 1.5), (1.7, 0), (0, 0)], ground, 10, (90, 0, 0))
        )
    parts += _dial('cross', (134, 7, 21), (0, 90, 0), 125, stock)
    parts += _dial('top', (10, 202, 36), (-90, 0, 0), -29, stock)
    return [top] + [K.move(ob, (0, 0, -0.0602), (0, 0, 90)) for ob in parts]


def _headstock(parts, stock, enamel):
    iron, ground, nickel, black = stock
    blue = _stock('hood', (41, 83, 116), 0.44, 0.2, 0.72)
    parts.extend(
        [
            _box('plinth', (-273, 177, 0), (-61, 421, 17), iron, 4, segments=2),
            _box('headstock', (-262, 187, 17), (-61, 424, 166), enamel, 13, segments=4),
            _box('hood_seal', (-263, 186, 157), (-60, 425, 164), black, 3),
            _box('hood', (-265, 184, 162), (-58, 427, 185), blue, 7, segments=3),
            _box('plate', (-245, 184, 49), (-177, 187.5, 135), iron, 1.4),
        ]
    )
    # The blue paint on the belt cover has worn through along its rolled edge.
    lid = _grain((768, 890), (48, 83, 107), 46, 0.66)
    d = ImageDraw.Draw(lid, 'RGBA')
    rng = np.random.default_rng(119)
    for i in range(170):
        x, y = rng.choice([17, 750]), rng.uniform(14, 880)
        if i % 2:
            x, y = rng.uniform(10, 750), rng.choice([17, 873])
        r = rng.exponential(4)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(52, 46, 38, 202))
        d.ellipse((x - r * 0.81, y - r * 0.77, x + r * 0.94, y + r * 0.78), fill=(164, 154, 130, 205))
    _face(parts[-2], _mat('cover', lid, 0.45, 0.26), (-265, 184), (-58, 427))
    # Speed chart and the two selector positions.
    im = _grain((340, 430), (200, 194, 177), 20, 0.62)
    d = ImageDraw.Draw(im)
    d.rectangle((8, 8, 331, 421), outline='#332d23', width=5)
    d.rectangle((20, 20, 320, 90), fill='#843027')
    font = ImageFont.truetype('DejaVuSans-Bold.ttf', 31)
    d.text((170, 54), 'tr / min', fill='#efeada', font=font, anchor='mm')
    for j, row in enumerate(['I       II', '125     500', '200     800', '315    1250', '500    2000', '800    3150']):
        d.text((170, 122 + 50 * j), row, font=font, fill='#272522', anchor='mm')
        d.line((20, 147 + 50 * j, 320, 147 + 50 * j), '#423c30', width=2)
    _face(parts[-1], _mat('speeds', im, 0.46, 0.39), (-245, 49), (-177, 135), lambda p, n: n.y < -0.99, (0, 2))
    for x in (-240, -182):
        for z in (54, 130):
            parts.append(_turn('rivet', (x, 184, z), [(0, 0), (2.3, 0), (2, 1), (0, 1.5)], nickel, 10, (90, 0, 0)))
    parts += [
        _turn('selector', (-209, 187, 31), [(0, -1), (15, -1), (15, 9), (13, 11), (0, 11)], ground, 24, (90, 0, 0)),
        _turn('lever', (-209, 181, 31), [(0, 0), (3, 0), (3, 43), (0, 43)], nickel, 14, (0, 110, 0)),
        _ball('bakelite', (-169, 181, 16), 10, black),
    ]
    for x in (-244, -80):
        for y in (205, 405):
            parts.append(_turn('cover_screw', (x, y, 185), [(0, -0.5), (5, -0.5), (5, 0.8), (2.2, 0.8), (2.2, 0), (0, 0)], ground, 16))
    for y in range(244, 382, 19):
        parts.append(_box('louvre', (-65, y, 63), (-56, y + 9, 133), iron, 3))
    # The spindle faces the operator's camera here. All three jaws have steps.
    centre = (-107, 188, 96)

    def spindle(name, profile, mat, n=48):
        return _turn(name, centre, profile, mat, n, (90, 0, 0))

    parts += [
        spindle('mount', [(0, -4), (57, -4), (57, 4), (53, 8), (42, 8), (42, 18), (0, 18)], iron),
        spindle('spindle', [(0, 16), (39, 16), (39, 22), (37, 24), (0, 24)], nickel),
        spindle('backplate', [(0, 24), (48, 24), (51, 27), (51, 34), (49, 35), (0, 35)], black),
        spindle('scroll', [(14, 35), (50, 35), (51, 37), (51, 62), (50, 64), (15, 64), (14, 63)], ground, 64),
        spindle('bore', [(0, 35), (14, 35), (14, 42), (0, 42)], black, 32),
        spindle('band', [(50.9, 40), (51.2, 40), (51.2, 42), (50.9, 42)], black),
    ]
    face = _rings('chuck', 102, [(r, 0.7, '#373636') for r in (16, 23, 36, 44, 49)] + [(r, 0.4, '#eee8dc') for r in (17, 24, 37, 45)])
    _face(parts[-3], face, (-158, 45), (-56, 147), lambda p, n: n.y < -0.99, (0, 2))
    for i in range(3):
        a = radians(120 * i + 10)

        def front(ob, i=i):
            parts.append(K.move(ob, _mm(centre), (90, 0, 120 * i + 10)))

        front(_box('jaw_way', (13, -9, 63.9), (50, 9, 65), black, 0.5))
        profile = [(11, 64), (49, 64), (49, 71), (37, 71), (37, 77), (25, 77), (25, 84), (11, 84)]
        front(K.extrude('jaw', [_mm(q) for q in profile], -0.0065, 0.0065, iron, 0.00075, 1, 'xzy'))
        for x, z in ((18, 84), (30, 77), (42, 71)):
            front(_box('land', (x - 4.8, -6, z - 0.2), (x + 4.8, 6, z + 0.3), ground, 0.2))
        x, z = -107 + 32 * cos(a + pi / 3), 96 + 32 * sin(a + pi / 3)
        parts.append(
            _turn('capscrew', (x, 124, z), [(0, -0.5), (5, -0.5), (5, 0.7), (2.6, 0.7), (2.6, 0), (0, 0)], black, 16, (90, 0, 0))
        )
        front(_turn('key_socket', (23, 43, 52), [(0, 0), (8, 0), (8, 2), (4, 2), (4, 1), (0, 1)], iron, 18, (-90, 30, 0)))


def _tools(parts, stock):
    iron, _ground, nickel, black = stock
    # Combination wrench and the removable ball-ended locking key on the tray.
    outline = [
        (-12, -10),
        (-17, -15),
        (-16, -19),
        (-6, -22),
        (6, -21),
        (13, -16),
        (18, -11),
        (26, -9),
        (160, -9),
        (170, -14),
        (181, -15),
        (188, -10),
        (192, -3),
        (192, 4),
        (189, 10),
        (182, 15),
        (171, 15),
        (160, 9),
        (26, 9),
        (16, 12),
        (8, 19),
        (0, 22),
        (-10, 22),
        (-19, 17),
        (-21, 13),
        (-20, 10),
        (3, 10),
        (7, 6),
        (7, -7),
    ]
    key = K.extrude('spanner', [_mm(q) for q in outline], 0, 0.007, nickel)
    K.cut(key, _turn('ring', (176, 0, 0), [(0, -2), (10, -2), (10, 10), (0, 10)], iron, 12))
    K.bevel(key, 0.0012, 2)
    K.box_uv(key, 0.08)
    im = _grain((1000, 210), (199, 199, 193), 18, 0.56)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((234, 73, 829, 137), 20, fill='#a5a4a0', outline='#747371', width=3)
    for x, mark in [(185, '22'), (530, 'CHROME VANADIUM'), (873, '22')]:
        for j, c in [(2, '#e9e8e3'), (0, '#484849')]:
            d.text((x + j, 104 + j), mark, font=ImageFont.truetype('DejaVuSans-Bold.ttf', 35), fill=c, anchor='mm')
    _face(key, _mat('spanner', im, 0.29, 0.81), (-24, -23), (195, 23))
    parts.append(K.move(key, (-0.257, -0.050, 0), (0, 0, 103)))
    key = _turn('socket', (0, 0, 0), [(5, -9), (11, -9), (11, 8), (10, 9), (6, 9), (5, 8)], iron, 24)
    bar = _turn('extension', (0, 0, 0), [(0, 8), (5, 8), (4, 22), (4, 124), (6, 126), (0, 126)], nickel, 14, (0, 90, 0))
    knob = _ball('handle', (129, 0, 0), 12, black)
    for ob in (key, bar, knob):
        # Tilt about the handle first, so the larger ball and socket both rest on the steel.
        K.move(ob, rot=(0, -1.228, 0))
        parts.append(K.move(ob, (0.280, 0.032, 0.009234), (0, 0, 76)))


def _tray():
    """Galvanized sheet, rubbed smooth where tools lie, with coolant and old oil rings."""
    im = _grain((1600, 1024), (97, 98, 89), 712, 1.37)
    d = ImageDraw.Draw(im, 'RGBA')
    rng = np.random.default_rng(195)
    for i in range(1150):
        x, y = rng.random(2) * im.size
        r = rng.exponential(1.04)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(32, 25, 17, 84) if i % 3 else (238, 219, 151, 86))
    for x, y, r in [(540, 613, 65), (997, 312, 69), (1190, 843, 53), (1162, 830, 47), (282, 740, 91), (477, 740, 22)]:
        for i in range(14):
            a = rng.integers(360)
            b = r - rng.normal(0, 2)
            d.arc((x - b, y - b, x + b, y + b), a, a + rng.integers(60, 236), (65, 41, 18, 22), width=2)
    return _mat('tray', im, 0.64, 0.31)


@K.model
def lathe_bench():
    """Chip tray on the green tool cabinet, ground bed, headstock and change tools."""
    stock = _metals()
    iron, _ground, nickel, black = stock
    enamel = _stock('enamel', (78, 101, 110), 0.57, 0.26, 0.76)
    green = K.material('lathe_cabinet', (0.37, 0.48, 0.43), 0.46, 0.18)
    parts = [
        _box('cabinet', (-611, -233, -699), (651, 429, -30), green, 9, segments=2),
        _box('kick', (-584, -200, -739.8), (624, 386, -699), black, 4),
        _box('rim', (-630, -250, -30), (670, 450, -2), iron, 3, segments=2),
        _box('pan', (-628, -248, -2), (668, 448, 0), _tray(), 0.7, 940),
    ]
    for x in (-620, 660):
        parts.append(_box('lip', (x - 8, -248, -3), (x + 8, 448, 18), green, 3))
    for x in (-403, 20, 443):
        for z in (-189, -351, -513, -675):
            parts += [
                _box('drawer', (x - 208, -246, z), (x + 208, -233, z + 154), green, 4),
                _box('pull', (x - 72, -269, z + 90), (x + 72, -246, z + 115), black, 4),
            ]
    # Coolant trough between the ways. The uncut tray remains under the loose parts.
    for sheet in parts[2:4]:
        K.cut(sheet, _box('recess', (-118, -239, -24), (-21, 178, 3), iron, 2))
    parts.append(_box('bed', (-118, -239, -24), (-21, 178, -19), black, 0.5))
    for x, w in ((-115, 30), (-69, 26), (-41, 17)):
        parts.append(_box('way', (x, -232, -19), (x + w, 177, 4), iron, 0.6, 410))
        K.paint(parts[-1], nickel, lambda p, n: n.z > 0.6)
    parts.append(_box('end_cap', (-117, -239, -21), (-22, -232, 1), iron, 0.8))
    for x in (-100, -53):
        parts.append(_turn('lock', (x, -221, 4), [(0, -0.25), (5, -0.25), (5, 0.4), (2.5, 0.4), (2.5, 0.1), (0, 0.1)], iron, 12))
    for y in (-120, 137):
        parts.append(_box('tie', (-117, y, -19), (-22, y + 18, -11), iron, 1))
    _headstock(parts, stock, enamel)
    _tools(parts, stock)
    _guard(parts, stock, enamel)
    return [K.move(ob, (-0.02, -0.10, 0)) for ob in parts]


def _guard(parts, stock, enamel):
    iron, ground, nickel, black = stock
    # Folding seam, stiffeners, mounting screws and a flexible work light.
    parts += [
        _box('backstop', (-624, 424, 0), (661, 438, 27), enamel, 2),
        _box('splash', (-552, -225, 0), (-541, 423, 280), enamel, 3, 677),
        _box('fold', (-545, -225, 267), (-519, 423, 280), enamel, 3),
        _box('return', (-546, 415, 25), (-310, 424, 279), enamel, 2, 494),
        _box('rear_lip', (98, 423, 0), (658, 433, 158), enamel, 2, 630),
        _box('rolled_edge', (97, 414, 155), (658, 434, 162), iron, 2),
    ]
    for x in (118, 333, 645):
        for z in (31, 140):
            parts.append(_turn('fastener', (x, 423, z), [(0, 0), (5, 0), (5, 2), (0, 2)], ground, 10, (90, 0, 0)))
    parts.append(_turn('lamp_base', (-401, 235, 0), [(0, 0), (35, 0), (36, 4), (33, 12), (14, 17), (12, 29), (0, 29)], black))
    path = [(-401, 235, 28), (-401, 235, 300), (-400, 224, 365), (-409, 179, 443), (-419, 92, 492), (-421, 20, 510)]
    parts.append(K.sweep('gooseneck', K.smooth([_mm(p) for p in path], 4), K.circle(0.009, 10), black, (1, 0, 0)))
    parts += [
        _turn(
            'shade',
            path[-1],
            [(0, -30), (24, -30), (27, -22), (27, 19), (31, 25), (66, 65), (67, 69), (0, 69)],
            enamel,
            36,
            (180, 25, 0),
        ),
        _turn(
            'light',
            path[-1],
            [(0, 69), (60, 69), (59, 71), (0, 71)],
            K.material('lathe_opal', (0.98, 0.993, 1.0), 0.34, emit=30),
            32,
            (180, 25, 0),
        ),
    ]
    # A few curls of swarf, confined to the far ends of the ways and tray.
    rng = np.random.default_rng(761)
    for cx, cy in [(-163, -192), (-206, 126), (57, -203), (292, 248)]:
        for i in range(3):
            x, y = rng.normal((cx, cy), (16, 11))
            if cx == 292 and i == 2:
                x += 13
            r = rng.uniform(1.35, 2.9)
            path = [_mm((x + k * 0.32, y + r * sin(k * 0.56), r + 0.22 - r * cos(k * 0.56))) for k in range(18)]
            parts.append(
                K.sweep(
                    'swarf',
                    path,
                    [(-0.00065, -0.00015), (0.00065, -0.00015), (0.00065, 0.00015), (-0.00065, 0.00015)],
                    (ground, nickel, iron)[i % 3],
                    (1, 0, 0),
                )
            )
            K.move(parts[-1], (0, 0, -min(v.co.z for v in parts[-1].data.vertices)))


@K.model
def lathe_room():
    """Workshop beyond the chip tray. Beige tile, painted wall and tool storage."""
    floor = _grain((512, 512), (172, 157, 134), 61, 0.56)
    d = ImageDraw.Draw(floor)
    d.rectangle((0, 0, 511, 511), outline='#716857', width=2)
    d.rectangle((3, 3, 508, 508), outline='#baad91', width=2)
    plaster = K.material('lathe_wall', (0.78, 0.773, 0.715), 0.83)
    cabinet = K.material('workshop_green', (0.345, 0.424, 0.397), 0.55, 0.16)
    frame = K.material('workshop_grey', (0.18, 0.19, 0.18), 0.44, 0.27)
    satin = K.material('lathe_alu', (0.57, 0.57, 0.54), 0.32, 0.66)
    parts = [
        _box('floor', (-2800, -2800, -100), (2800, 1600, 0), _mat('tiles', floor, 0.61, 0.04), scale=333),
        _box('ceiling', (-2800, -2800, 3000), (2800, 1600, 3100), plaster),
        _box('back', (-2600, 1400, 0), (2600, 1500, 3000), plaster),
        _box('front', (-2600, -2700, 0), (2600, -2600, 3000), plaster),
    ]
    for x in (-2650, 2650):
        parts.append(_box('wall', (x - 50, -2700, 0), (x + 50, 1500, 3000), plaster))
    parts += [
        _box('case', (-1550, 886, 55), (1550, 1390, 844), frame, 4),
        _box('top', (-1572, 859, 844), (1572, 1392, 888), cabinet, 6),
        _box('toe', (-1500, 940, 0), (1500, 1340, 55), frame),
    ]
    for x in range(-1240, 1250, 620):
        for z in range(67, 840, 155):
            parts += [
                _box('chest', (x - 305, 875, z), (x + 305, 888, z + 146), cabinet, 3),
                _box('edge_pull', (x - 237, 851, z + 100), (x + 237, 875, z + 129), satin, 2),
            ]
    light = K.material('lathe_strip', (1, 0.993, 0.985), 0.4, emit=20)
    # One long ceiling panel, with the flexible bench lamp as the local light.
    parts += [
        _box('batten', (544, -915, 2900), (1035, 365, 2990), plaster),
        _box('strip', (572, -886, 2881), (1007, 336, 2900), light),
    ]
    return parts
