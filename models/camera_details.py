"""IndEgo task 15. Camera trim and print, drawn in millimetres on the parts themselves."""

from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K

INK = (224, 226, 223)
DARK = (8, 9, 11)
RED = (195, 48, 28)


def mat(name, rgb, rough=0.45, metal=0):
    return K.material('camera_' + name, tuple(c / 255 for c in rgb), rough, metal)


def finish(name, im, rough, metal=0, grain=0):
    path = K.TEX / ('camera_' + name + '.jpg')
    if grain:
        rng = np.random.default_rng(15)
        noise = rng.normal(0, grain, (im.height, im.width, 1))
        im = Image.fromarray(np.clip(np.asarray(im) + noise, 0, 255).astype('uint8'))
    im.save(path, quality=93, subsampling=0)
    return K.material('camera_' + name, rough=rough, metal=metal, image=path)


def text(im, xy, label, size, color=INK, angle=0):
    font = ImageFont.truetype('DejaVuSans-Bold.ttf', size)
    field = Image.new('RGBA', (round(font.getlength(label)) + size, 2 * size))
    ImageDraw.Draw(field).text((field.width / 2, size), label, font=font, fill=color, anchor='mm')
    if angle:
        field = field.rotate(angle, Image.Resampling.BICUBIC, expand=True)
    im.paste(field, (round(xy[0] - field.width / 2), round(xy[1] - field.height / 2)), field)


def dot(d, x, y, r, fill, line=None, width=1):
    d.ellipse((x - r, y - r, x + r, y + r), fill, line, width)


def screw(d, x, y, r, color=(78, 78, 80)):
    dot(d, x, y, r, DARK)
    dot(d, x, y, 0.83 * r, color, (163, 166, 166), max(1, int(r * 0.09)))
    for a in (0.42, 0.42 + pi / 2):
        u, v = 0.55 * r * cos(a), 0.55 * r * sin(a)
        d.line((x - u, y - v, x + u, y + v), DARK, max(1, int(0.26 * r)))


def project(ob, material, axes, bounds, where=None, flip=False):
    """Project onto selected faces, preserving any UVs on the rest."""
    data = ob.data
    if where is None:
        data.materials[0] = material
    else:
        K.paint(ob, material, where)
    layer = (data.uv_layers.get('UVMap') or data.uv_layers.new(name='UVMap')).data
    x, y, w, h = bounds
    for f in data.polygons:
        if data.materials[f.material_index] != material:
            continue
        for i in f.loop_indices:
            p = data.vertices[data.loops[i].vertex_index].co * 1000
            u = (p[axes[0]] - x) / w
            layer[i].uv = 1 - u if flip else u, (p[axes[1]] - y) / h
    return ob


def leather():
    # Broken pebble grain, with the edges catching a little more light.
    rng = np.random.default_rng(15)
    im = Image.new('RGB', (256, 256), (14, 15, 16))
    d = ImageDraw.Draw(im)
    for x, y, r, c in rng.uniform(size=(1800, 4)):
        v = int(21 + 12 * c)
        dot(d, int(256 * x), int(256 * y), 1 + 4 * r, (v, v + 1, v + 3), (16, 16, 18))
    return finish('leather', im, 0.68, grain=4)


def housing(ob):
    # The top must still rest flat when the robot turns the body upside down.
    im = Image.new('RGB', (1200, 350), (42, 43, 46))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((368, 27, 585, 318), 12, (36, 37, 39), DARK, 3)
    d.line((850, 13, 850, 327), DARK, 3)
    d.rounded_rectangle((874, 50, 1155, 230), 14, (31, 32, 34), DARK, 4)
    d.rectangle((899, 80, 1127, 198), (23, 23, 24))
    for x in (83, 609, 926, 1110):
        screw(d, x, 290, 13)
    for x in (581, 919):
        for k in range(5):
            dot(d, x + 9 * k, 75, 3, DARK)
    for x, y, r, labels in [
        (198, 133, 109, ['M', 'S', 'A', 'P', 'AUTO', 'SCN', '1', '2', '▶', 'S&Q']),
        (477, 161, 89, ['0', '1', '2', '3', '−', '3', '2', '1']),
    ]:
        dot(d, x, y, r + 6, DARK)
        for i in range(66):
            a = i * 2 * pi / 66
            d.line((x + 0.85 * r * sin(a), y + 0.85 * r * cos(a), x + r * sin(a), y + r * cos(a)), (97, 98, 102), 4)
        dot(d, x, y, r * 0.91, (32, 32, 35), (76, 77, 78), 3)
        dot(d, x, y, r * 0.46, (27, 27, 30), DARK, 2)
        for j, label in enumerate(labels):
            a = j * 2 * pi / len(labels)
            text(
                im,
                (x + 0.68 * r * sin(a), y + 0.68 * r * cos(a)),
                label,
                15 if len(label) > 1 else 23,
                (97, 205, 152) if label == 'AUTO' else INK,
                a * 180 / pi + 180,
            )
        d.polygon([(x - 8, y + r + 21), (x + 8, y + r + 21), (x, y + r + 9)], INK)
    dot(d, 337, 247, 23, DARK, (86, 86, 88), 3)
    text(im, (337, 247), 'C1', 16, angle=180)
    project(ob, finish('shoulders', im, 0.39, 0.24, 3), (0, 1), (-75, -14, 120, 35), lambda c, n: n.z > 0.99)

    im = Image.new('RGB', (1200, 670), (37, 38, 41))
    d = ImageDraw.Draw(im)
    for y in (122, 599):
        d.line((0, y, 1200, y), DARK, 5)
        d.line((0, y + 4, 1200, y + 4), (63, 64, 66), 2)
    d.rounded_rectangle((404, 162, 1091, 602), 29, (28, 29, 32), DARK, 4)
    for x, y in [(389, 87), (1137, 556), (1095, 88)]:
        screw(d, x, y, 12)
    text(im, (1118, 175), 'APS-C', 21)
    text(im, (1118, 209), '24.2', 24, (166, 170, 173))
    text(im, (1118, 232), 'MEGA PIXELS', 10, (166, 170, 173))
    for i in range(4):
        for j in range(3):
            dot(d, 403 + 11 * i, 209 + 11 * j, 3, DARK)
    project(ob, finish('fascia', im, 0.45, 0.25, 4), (0, 2), (-75, 0, 120, 67), lambda c, n: n.y < -0.99 and c.y < -0.0139)

    im = Image.new('RGB', (1200, 670), (32, 33, 36))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((24, 77, 799, 583), 14, (22, 23, 25), DARK, 5)
    for x, y, s in [
        (400, 45, 'MENU'),
        (737, 46, 'AEL'),
        (919, 239, 'Fn'),
        (852, 318, 'DISP'),
        (958, 413, 'ISO'),
        (792, 547, '▷'),
        (1108, 545, 'C2'),
        (1025, 154, 'AF/MF'),
    ]:
        text(im, (x, y), s, 18)
    for x, y in [(296, 42), (1120, 583), (45, 611)]:
        screw(d, x, y, 12)
    project(ob, finish('back_panel', im, 0.5, 0.16, 3), (0, 2), (-75, 0, 120, 67), lambda c, n: n.y > 0.99 and c.y > 0.0209, True)

    im = Image.new('RGB', (1200, 350), (30, 31, 33))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((43, 26, 336, 322), 25, (38, 39, 40), DARK, 5)
    d.rounded_rectangle((65, 42, 166, 79), 10, (19, 19, 21), DARK, 3)
    text(im, (240, 60), 'OPEN ▸', 17)
    d.rectangle((850, 56, 1111, 274), (15, 15, 17), (56, 57, 58), 3)
    text(im, (980, 87), 'DIGITAL CAMERA', 21)
    text(im, (980, 119), '7.2 V    ⎓    2.4 W', 15)
    text(im, (980, 156), 'CE   0516   EAC', 24)
    d.rectangle((884, 189, 1079, 251), (203, 204, 201))
    for x, w in zip(range(897, 1071, 5), np.random.default_rng(3).integers(1, 5, 35)):
        d.line((x, 194, x, 225), DARK, int(w))
    text(im, (980, 236), '1035862', 14, DARK)
    for x, y in [(371, 49), (540, 304), (812, 50), (1140, 298), (1140, 41), (367, 293)]:
        screw(d, x, y, 14)
    project(ob, finish('base', im, 0.48, 0.15, 3), (0, 1), (-75, -14, 120, 35), lambda c, n: n.z < -0.99 and c.z < 0.0001, True)


def mount(parts):
    im = Image.new('RGB', (640, 640), (14, 15, 18))
    d = ImageDraw.Draw(im)
    for j in range(5):
        r = 301 - j * 16
        dot(d, 320, 320, r, None, (40, 42, 45), 4)
    for i in range(10):
        a = (i - 4.5) * 0.102
        dot(d, 320 + 267 * sin(a), 320 + 267 * cos(a), 9, (187, 143, 62), (245, 197, 119), 2)
    d.rectangle((138, 185, 502, 455), DARK, (55, 56, 57), 6)
    d.rectangle((160, 206, 480, 434), (44, 39, 55), (18, 17, 22), 6)
    for y in range(220, 420):
        t = (y - 220) / 200
        d.line((169, y, 470, y), (int(37 + 21 * t), int(106 - 61 * t), int(108 - 25 * t)))
    project(parts['sensor'], finish('cmos', im, 0.22, 0.25), (0, 2), (-25.1, 8.4, 50.2, 50.2))
    im = Image.new('RGB', (768, 768), (182, 183, 182))
    d = ImageDraw.Draw(im)
    for r, c in [(366, 118), (359, 206), (316, 115), (312, 223)]:
        dot(d, 384, 384, r, None, (c, c, c), 2)
    for a in np.radians([19, 82, 151, 222, 292]):
        screw(d, 384 + 337 * cos(a), 384 + 337 * sin(a), 18, (139, 140, 141))
    project(parts['ring'], finish('flange', im, 0.33, 0.8, 4), (0, 2), (-32, 1.5, 64, 64), lambda c, n: n.y < -0.99)

    im = Image.new('RGB', (240, 240), (31, 32, 33))
    d = ImageDraw.Draw(im)
    for x in (4, 192):
        d.rectangle((x, 0, x + 44, 239), (156, 158, 160))
        d.line((x + 19, 0, x + 19, 240), (95, 96, 98), 4)
    for x in (71, 169):
        for y in (49, 172):
            screw(d, x, y, 14)
    for x in range(55, 190, 9):
        d.rectangle((x, 193, x + 4, 223), (185, 147, 69))
    dot(d, 120, 110, 18, (164, 164, 165), DARK, 3)
    project(parts['shoe'], finish('hotshoe', im, 0.38, 0.45), (0, 1), (-9, -6, 18, 18))


def dial(name, r, h, teeth, m):
    outline = [
        ((r - k) * cos(a) / 1000, (r - k) * sin(a) / 1000)
        for i in range(teeth)
        for t, k in ((0, 0.22), (0.32, 0), (0.68, 0))
        for a in [(i + t) * 2 * pi / teeth]
    ]
    return K.extrude(name, outline, 0, h / 1000, m)


def camera(parts):
    p = {ob.name: ob for ob in parts}
    housing(p['body'])
    mount(p)
    p['grip'].data.materials[0] = leather()
    K.box_uv(p['grip'], 0.017)
    graphite = mat('magnesium', (46, 47, 50), 0.36, 0.48)
    ebony = mat('buttons', (25, 26, 28), 0.4, 0.24)
    dark = mat('shade', (11, 12, 13), 0.67)
    rim = mat('turned', (116, 117, 119), 0.31, 0.76)

    def button(name, x, y, z, r, h, m, rot=0):
        ob = K.revolve(name, [(0, 0), (r / 1e3, 0), (r / 1e3, (h - 0.24) / 1e3), ((r - 0.25) / 1e3, h / 1e3), (0, h / 1e3)], m, 24)
        parts.append(K.move(ob, (x / 1e3, y / 1e3, z / 1e3), (rot, 0, 0)))

    # Controls along the overhanging grip stay below the top and ahead of the finger pad.
    parts.append(K.move(dial('power', 7.5, 2.2, 40, graphite), (-0.060, -0.021, 0.0609)))
    button('release_rim', -60, -21, 63, 5.5, 0.6, rim)
    button('release', -60, -21, 63.5, 4.9, 1.4, ebony)
    parts.append(K.box('switch', (-0.062, -0.031, 0.061), (-0.058, -0.027, 0.063), graphite, 0.0006, 2))
    button('af_bezel', -36.5, -13.9, 51, 3.05, 0.86, dark, 90)
    button('assist', -36.5, -14.6, 51, 2.25, 0.66, mat('assist', (95, 44, 28), 0.2, 0.24), 90)
    button('lens_release', 35, -13.9, 22, 4.25, 1.4, graphite, 90)
    # Leave the back flat for the jaw at x = -58, z = 33.5. Wheel ends at x = -46.4.
    parts.append(K.move(dial('wheel', 6.4, 1.3, 36, graphite), (-0.040, 0.0209, 0.026), (-90, 0, 0)))
    for x, z, r, m in [
        (-40, 26, 3.2, ebony),
        (-35, 61.5, 2.1, graphite),
        (-49, 58, 2.1, mat('record', RED)),
        (-41, 12, 2.5, graphite),
        (-60, 12, 2.5, graphite),
        (-40, 43, 2.6, graphite),
    ]:
        button('key', x, 21, z, r, 1.5, m, -90)
    eye = K.extrude(
        'eyecup', [(x / 1e3, z / 1e3) for x, z in K.rounded_rect((16, 48), (43, 66), 4, 4)], 0.0209, 0.025, dark, 0.00085, 2, 'xzy'
    )
    K.cut(eye, K.box('window', (0.021, 0.020, 0.0525), (0.038, 0.027, 0.0615), dark, 0.0006, 2))
    parts += [
        eye,
        K.box('finder', (0.0208, 0.021, 0.0523), (0.0382, 0.0215, 0.0617), mat('eyepiece', (21, 30, 37), 0.14, 0.3), 0.00018, 1),
    ]


def wrap(ob, material, lo, hi):
    """Keep the seam of the lathe UV, map height in mm instead of profile length."""
    ob.data.materials[0] = material
    uv = ob.data.uv_layers.active.data
    for loop in ob.data.loops:
        z = ob.data.vertices[loop.vertex_index].co.z * 1000
        uv[loop.index].uv.y = (z - lo) / (hi - lo)


def lens(parts):
    p = {ob.name: ob for ob in parts}
    im = Image.new('RGB', (2048, 640), (33, 34, 37))
    d = ImageDraw.Draw(im)
    for y, h, pitch in [(102, 123, 10), (319, 217, 16)]:
        d.rectangle((0, y, 2047, y + h), (15, 16, 17))
        for x in range(0, 2048, pitch):
            d.rectangle((x, y + 3, x + pitch - 4, y + h - 3), (38, 39, 42))
            d.line((x, y + 4, x, y + h - 4), (59, 60, 62), 2)
            d.line((x + pitch - 3, y + 4, x + pitch - 3, y + h - 4), (24, 25, 26), 2)
    for y in (44, 68, 92, 232, 245, 308, 542, 554, 594):
        d.rectangle((0, y, 2047, y + 5), DARK)
        d.line((0, y + 6, 2047, y + 6), (71, 72, 74), 2)
    for x in (255, 1279):
        text(im, (x, 270), 'E   3.5–5.6 / 18–55   OSS', 26)
        text(im, (x + 525, 268), 'Ø49   0.25m / 0.82ft', 23, (193, 194, 196))
        for i, label in enumerate(('18', '24', '28', '35', '50', '55')):
            u = x + 269 + 82 * i
            text(im, (u, 570), label, 24)
            d.line((u, 535, u, 550), INK, 3)
        d.rectangle((x + 262, 595, x + 276, 607), INK)
    tube = p['tube']
    wrap(tube, finish('zoom', im, 0.52, 0.15, 3), 14, 78)
    im = Image.new('RGB', (840, 840), (20, 21, 24))
    d = ImageDraw.Draw(im)
    for r, c in [(406, 68), (382, 10), (375, 55), (365, 8), (354, 36), (295, 54), (289, 9), (278, 40), (272, 9)]:
        dot(d, 420, 420, r, None, (c, c, c), 4)
    for mid, label in [(0, 'E   3.5–5.6 / 18–55   OSS'), (180, 'OPTICAL STEADY SHOT   •   Ø49')]:
        for i, char in enumerate(label):
            a = mid + (i - (len(label) - 1) / 2) * 4.2
            text(im, (420 + 326 * sin(radians(a)), 420 - 326 * cos(radians(a))), char, 31, INK, -a)
    project(
        tube,
        finish('filter', im, 0.39, 0.33, 2),
        (0, 1),
        (-35, -35, 70, 70),
        lambda c, n: c.z > 0.067 and (n.z > 0.25 or c.x * n.x + c.y * n.y < 0),
    )
    im = Image.new('RGB', (1280, 100), (35, 36, 38))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 73, 1279, 79), (96, 97, 98))
    d.rectangle((0, 84, 1279, 88), DARK)
    for x in (160, 800):
        text(im, (x + 260, 42), 'E–mount', 21)
        text(im, (x + 387, 43), '•  0185528', 17, (136, 138, 141))
    wrap(p['ring'], finish('adapter', im, 0.34, 0.48, 2), 1, 17)

    # Green and violet coatings over a dark stop. Specular reflections come from the room.
    y, x = np.mgrid[-1:1:512j, -1:1:512j]
    r = np.hypot(x, y)

    def band(x0, y0, r0, w):
        return np.exp(-(((np.hypot(x - x0, y - y0) - r0) / w) ** 2))

    rgb = np.zeros((512, 512, 3)) + [6, 8, 11]
    for c, field in [
        ((18, 13, 28), np.clip(1 - r, 0, 1)),
        ((25, 15, 44), band(0, 0, 0.74, 0.14)),
        ((14, 28, 23), band(-0.08, 0.05, 0.53, 0.045)),
        ((6, 18, 18), band(0.2, -0.24, 0.48, 0.08)),
        ((18, 13, 26), band(0.09, -0.09, 0.34, 0.019)),
        ((47, 62, 68), band(0.45, -0.45, 0.0, 0.105)),
    ]:
        rgb += np.array(c) * field[:, :, None]
    im = Image.fromarray(rgb.astype('uint8'))
    d = ImageDraw.Draw(im)
    dot(d, 256, 256, 59, (5, 7, 10), (24, 27, 29), 3)
    for i in range(7):
        a = pi * 2 * i / 7
        d.line((256 + 59 * cos(a), 256 + 59 * sin(a), 256 + 125 * cos(a + 0.98), 256 + 125 * sin(a + 0.98)), (6, 9, 10), 3)
    project(p['front'], finish('coating', im, 0.12, 0.32), (0, 1), (-24, -24, 48, 48))


def plate(ob):
    im = Image.new('RGB', (624, 504), (30, 31, 33))
    d = ImageDraw.Draw(im)
    for x in (32, 96, 517, 581):
        for i in range(11):
            y = 30 + 40 * i
            d.rounded_rectangle((x - 7, y, x + 7, y + 32), 7, DARK, (52, 53, 54), 2)
    text(im, (89, 245), 'VIDEO', 29, angle=90)
    text(im, (89, 380), 'QR', 23, angle=90)
    for x in (52, 568):
        screw(d, x, 455, 19)
    project(ob, finish('baseplate', im, 0.46, 0.34, 4), (0, 1), (-26, -21, 52, 42), lambda c, n: n.z < -0.99 and c.z < -0.011, True)


def screw_head(ob):
    im = Image.new('RGB', (320, 320), (144, 144, 142))
    d = ImageDraw.Draw(im)
    for r in (143, 134, 78, 71):
        dot(d, 160, 160, r, None, (95, 96, 93), 2)
    d.rounded_rectangle((46, 144, 274, 176), 9, (53, 54, 55), (192, 194, 196), 3)
    project(ob, finish('coin_slot', im, 0.32, 0.85, 6), (0, 1), (-8.5, -8.5, 17, 17), lambda c, n: n.z < -0.99)


def head(floor, lever):
    im = Image.new('RGB', (850, 440), (39, 40, 42))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((176, 49, 517, 395), 16, (31, 32, 34), DARK, 4)
    for x in (208, 492):
        for y in range(75, 380, 20):
            d.line((x - 18, y, x + 18, y), DARK, 7)
    for x, y in [(93, 61), (93, 381), (620, 57), (620, 386), (350, 221)]:
        screw(d, x, y, 23)
    d.polygon([(333, 156), (350, 190), (367, 156)], INK)
    text(im, (350, 106), 'LENS', 21)
    text(im, (351, 324), 'QR • 52', 22, (164, 166, 166))
    project(floor, finish('seat', im, 0.54, 0.16, 3), (0, 1), (-35, -22, 85, 44), lambda c, n: n.z > 0.99)
    im = Image.new('RGB', (400, 400), (77, 78, 80))
    d = ImageDraw.Draw(im)
    for r in (152, 146, 98, 91):
        dot(d, 200, 200, r, None, (40, 41, 42), 4)
    screw(d, 200, 200, 52)
    d.arc((65, 65, 335, 335), 215, 319, INK, 6)
    d.polygon([(289, 86), (315, 119), (279, 112)], INK)
    text(im, (202, 313), 'LOCK', 27)
    project(lever, finish('eccentric', im, 0.36, 0.64, 4), (0, 1), (-20, -20, 40, 40), lambda c, n: n.z > 0.99 and c.z > 0.008)


def stand(h):
    """Compact version of the film's silver telescopic legs and black pan/tilt head."""
    black = mat('cast', (39, 40, 44), 0.46, 0.32)
    grey = mat('alloy', (62, 64, 69), 0.33, 0.62)
    alu = mat('aluminium', (158, 160, 161), 0.34, 0.72)
    rubber = mat('boot', (20, 21, 23), 0.73)
    red = mat('safety', (186, 36, 27), 0.41, 0.17)
    parts = []

    def lathe(name, profile, m, n=32, xyz=(0, 0, 0), rot=(0, 0, 0)):
        ob = K.revolve(name, [(r / 1000, z / 1000) for r, z in profile], m, n)
        parts.append(K.move(ob, np.array(xyz) / 1000, rot))
        return ob

    lathe('tilt', [(0, -25), (8, -25), (9, -23), (9, -14), (19, -12), (20, -11), (20, -9), (0, -9)], grey, 40, (0, 0, h))
    lathe('tilt_case', [(0, -16), (11, -16), (13, -14), (13, 14), (11, 16), (0, 16)], black, 36, (0, 0, h - 24), (0, 90, 0))
    for s in (-1, 1):
        lathe('bearing', [(0, 15), (10, 15), (10, 17), (9, 18), (0, 18)], grey, 28, (0, 0, h - 24), (0, 90 * s, 0))
        lathe('tilt_bolt', [(0, 18), (4.2, 18), (4.2, 19), (3.5, 19.5), (0, 19.5)], alu, 6, (0, 0, h - 24), (0, 90 * s, 0))

    lathe(
        'pan',
        [
            (0, -52),
            (17, -52),
            (19, -51),
            (19, -46),
            (16, -46),
            (16, -45),
            (18.5, -45),
            (18.5, -33),
            (17, -31),
            (10, -30),
            (10, -25),
            (0, -25),
        ],
        black,
        40,
        (0, 0, h),
    )
    im = Image.new('RGB', (1536, 102), (48, 50, 53))
    d = ImageDraw.Draw(im)
    for i in range(72):
        x = round((i + 0.5) * 1536 / 72)
        d.line((x, 101, x, 63 if i % 3 == 0 else 80), INK, 3)
        if i % 6 == 0:
            text(im, (x, 34), str(i * 5), 25)
    pan = lathe('scale', [(18.3, -44), (18.65, -44), (18.65, -36), (18.3, -36)], grey, 40, (0, 0, h))
    wrap(pan, finish('azimuth', im, 0.38, 0.46), h - 44, h - 36)
    lathe('pan_rim', [(15, -46), (18, -46), (18, -45), (15, -45)], alu, 40, (0, 0, h))
    lathe('lock_axle', [(0, 15), (4, 15), (4, 28), (0, 28)], grey, 18, (0, 0, h - 40), (90, 0, 0))
    parts.append(K.move(dial('pan_brake', 8, 9, 24, black), (0, -0.024, (h - 40) / 1000), (90, 0, 0)))
    lathe('brake_cap', [(0, 33), (6.6, 33), (6, 33.6), (0, 33.6)], grey, 24, (0, 0, h - 40), (90, 0, 0))
    lathe('button', [(0, 33.6), (4, 33.6), (3.5, 34.1), (0, 34.1)], red, 24, (0, 0, h - 40), (90, 0, 0))

    lathe('column', [(0, 47), (10, 47), (10, h - 52), (0, h - 52)], alu, 32)
    lathe('collar', [(0, 58), (14, 58), (14, 61), (13, 62), (13, 69), (12, 70), (0, 70)], grey)
    lathe('hub', [(0, 29), (12, 29), (17, 33), (18, 36), (18, 52), (20, 53), (20, 57), (18, 59), (0, 59)], black)
    lathe('clamp', [(0, 9), (4, 9), (4, 19), (0, 19)], grey, 16, (0, 0, 64), (90, 0, 0))
    parts.append(K.move(dial('height_lock', 6.5, 8, 19, black), (0, -0.018, 0.064), (90, 0, 0)))
    lathe('clamp_bolt', [(0, 26), (3, 26), (3, 26.7), (0, 26.7)], alu, 6, (0, 0, 64), (90, 0, 0))

    for a in (90, 210, 330):
        start = len(parts)
        # Each local x-axis points outwards. Legs rake 28 degrees down from the crown.
        for s in (-1, 1):
            parts.append(
                K.box('fork', (0.010, 0.001 * s * 9 - 0.002, 0.035), (0.028, 0.001 * s * 9 + 0.002, 0.052), black, 0.0018, 2)
            )
            lathe('hinge', [(0, 11), (6.1, 11), (6.1, 11.6), (5.5, 12), (0, 12)], grey, 18, (22, 0, 43), (-90 * s, 0, 0))
            lathe('bolt', [(0, 12), (3.7, 12), (3.7, 12.9), (3, 13.2), (0, 13.2)], alu, 6, (22, 0, 43), (-90 * s, 0, 0))
        for name, profile, m in [
            ('socket', [(0, -6), (6, -6), (7, -4), (7, 17), (7.8, 18), (7.8, 21), (0, 21)], black),
            ('leg', [(0, 20), (6.7, 20), (6.7, 51), (0, 51)], alu),
            ('ferrule', [(0, 49), (7.5, 49), (7.9, 50), (7.9, 59), (7, 60), (0, 60)], black),
            ('slide', [(0, 59), (5.4, 59), (5.4, 80), (0, 80)], alu),
        ]:
            lathe(name, profile, m, 18, (22, 0, 43), (0, 116.2, 0))
        parts.append(
            K.move(
                K.box('tab', (-0.004, -0.004, 0.047), (-0.001, 0.004, 0.063), grey, 0.001, 1), (0.022, 0.006, 0.043), (0, 116.2, 0)
            )
        )
        lathe(
            'foot',
            [(0, 0), (8.2, 0), (9, 1), (9, 3), (8.5, 3.6), (9, 4), (9, 7.5), (7.5, 11), (5.8, 13), (0, 13)],
            rubber,
            20,
            (94, 0, 0),
        )
        for ob in parts[start:]:
            K.move(ob, rot=(0, 0, a))
    return parts
