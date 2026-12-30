"""The rolling white desk and parts stores in the IndEgo tripod recording. Dimensions in metres."""

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
from models.camera_details import DARK, INK, dial, dot, finish, mat, project, screw, text
from models.room import ceiling


def surface():
    rng = np.random.default_rng(15)
    im = Image.new('RGB', (1246, 1200), (226, 226, 224))
    d = ImageDraw.Draw(im)
    for _ in range(400):
        x, y = rng.uniform((0, 0), im.size)
        u, v = rng.normal(size=2) * 6
        d.line((x, y, x + u, y + v), (209, 209, 206))
    for _ in range(95):
        x, y = rng.uniform((0, 0), im.size)
        dot(d, x, y, rng.uniform(0.4, 2), (190, 188, 182))
    for x, y in [(32, 32), (1214, 32), (1214, 1168), (32, 1168)]:
        screw(d, x, y, 7, (177, 177, 178))
    d.rounded_rectangle((1112, 19, 1190, 44), 3, (239, 237, 229), (135, 135, 135))
    text(im, (1151, 31), 'INV  0215', 11, (62, 62, 62))
    return finish('melamine', im, 0.43, grain=2)


def bench():
    steel = mat('bench_frame', (66, 69, 75), 0.37, 0.54)
    dark = mat('bench_rubber', (28, 29, 33), 0.68)
    alu = mat('bright', (166, 167, 168), 0.35, 0.66)
    red = mat('kit', (159, 37, 50), 0.49)
    top = K.box('top', (-0.203, -0.30, -0.022), (0.42, 0.30, 0), mat('edge', (212, 211, 210)), 0.003, 2)
    project(top, surface(), (0, 1), (-203, -300, 623, 600), lambda c, n: n.z > 0.99)
    parts = [
        top,
        K.box('carrier', (-0.12, -0.22, -0.042), (0.34, 0.22, -0.022), steel, 0.004, 2),
        K.box('stem', (0.07, -0.04, -0.62), (0.15, 0.04, -0.042), steel, 0.009, 2),
        K.box('shelf', (-0.17, -0.26, -0.174), (0.39, 0.26, -0.157), steel, 0.006, 2),
        K.box('case', (-0.126, -0.227, -0.157), (0.157, -0.081, -0.098), red, 0.008, 2),
        K.box('join', (-0.127, -0.228, -0.132), (0.158, -0.08, -0.127), dark, 0.002, 1),
    ]
    for x in (-0.082, 0.104):
        parts.append(K.box('catch', (x - 0.016, -0.233, -0.143), (x + 0.016, -0.226, -0.116), alu, 0.002, 1))
    for i in range(5):
        for ob in [
            K.box('spoke', (0.019, -0.019, -0.659), (0.295, 0.019, -0.62), steel, 0.008, 2),
            K.box('castor', (0.262, -0.016, -0.709), (0.304, 0.016, -0.657), steel, 0.005, 1),
            K.move(
                K.revolve(
                    'tyre', [(0, -0.023), (0.029, -0.023), (0.034, -0.018), (0.034, 0.018), (0.029, 0.023), (0, 0.023)], dark, 18
                ),
                (0.299, 0, -0.706),
                (90, 0, 0),
            ),
        ]:
            parts.append(K.move(ob, (0.11, 0, 0), (0, 0, 72 * i)))
    parts.append(
        K.move(K.revolve('base', [(0, -0.671), (0.06, -0.671), (0.068, -0.62), (0.06, -0.60), (0, -0.60)], steel, 24), (0.11, 0, 0))
    )
    # Caps set aside at the far corner as in the source. Keep the middle clear for the lens.
    for x, y, r in [(0.302, 0.217, 0.033), (0.37, 0.162, 0.028)]:
        profile = [
            (r - 0.004, 0),
            (r, 0),
            (r, 0.009),
            (r - 0.002, 0.011),
            (r - 0.005, 0.011),
            (r - 0.005, 0.009),
            (0, 0.009),
            (0, 0.006),
            (r - 0.004, 0.006),
        ]
        parts.append(K.move(K.revolve('cap', profile, dark, 40), (x, y, 0)))
        if r < 0.03:
            parts.append(K.move(dial('rear_cap', 25, 4, 56, dark), (x, y, 0.009)))
            parts.append(K.move(K.revolve('cap_end', [(0, 0.013), (0.021, 0.013), (0.020, 0.014), (0, 0.014)], steel, 36), (x, y, 0)))
            continue
        for s in (-1, 1):
            b = K.box('pinch', (-0.014, -0.005, 0.009), (0.014, 0.005, 0.012), steel, 0.001, 2)
            parts.append(K.move(b, (x + s * 0.005, y + s * 0.011, 0), (0, 0, -24)))
    return parts


def floor():
    # Pale, worn, flecked sheet flooring with scattered dark chips.
    n = 1024
    rng = np.random.default_rng(51)
    a = np.zeros((n, n))
    for count, scale in ((9, 4), (76, 5), (300, 8), (1024, 8)):
        layer = Image.fromarray(rng.normal(0, scale, (count, count)).astype('f'))
        a += np.asarray(layer.resize((n, n), Image.Resampling.BILINEAR))
    im = Image.fromarray(np.clip(a[:, :, None] + [157, 155, 149], 0, 255).astype('uint8'))
    d = ImageDraw.Draw(im)
    for x, y, r, v in rng.uniform(size=(32000, 4)):
        u = int(54 + v * 153)
        d.line((n * x, n * y, n * x + 4 * r - 1, n * y + 1.8 - 3 * v), (u, u, u - 3), 1 + int(2 * r))
    d.line((0, 0, 0, n - 1), (124, 124, 120), 2)
    return finish('vinyl', im, 0.43)


def workshop():
    shell = mat('wall', (210, 210, 204), 0.76)
    frame = mat('paint', (131, 143, 143), 0.46, 0.25)
    panel = mat('enamel', (207, 210, 203), 0.44, 0.13)
    edge = mat('pull', (178, 183, 183), 0.34, 0.46)
    charcoal = mat('trim', (52, 56, 60), 0.56)
    blue = mat('bins', (27, 48, 109), 0.44)
    navy = mat('crate', (27, 33, 66), 0.52)
    kraft = mat('box', (185, 144, 98), 0.71)
    label = mat('paper', (227, 223, 213), 0.73)
    red = mat('plastic', (148, 41, 44), 0.5)
    parts = [
        K.box_uv(K.box('floor', (-2.4, -2.8, -0.1), (2.6, 1.8, 0), floor()), 0.92),
        K.box('back', (-2.2, 1.6, 0), (2.4, 1.7, 3), shell),
        K.box('front', (-2.2, -2.7, 0), (2.4, -2.6, 3), shell),
        K.box('left', (-2.3, -2.6, 0), (-2.2, 1.6, 3), shell),
        K.box('right', (2.4, -2.6, 0), (2.5, 1.6, 3), shell),
        ceiling(-2.2, 2.4, -2.6, 1.6, 3),
    ]

    def box(name, lo, hi, m, b=0):
        parts.append(K.box(name, lo, hi, m, b, 1))
        return parts[-1]

    light = K.material('camera_diffuser', (0.974, 0.986, 1.0), 0.45, emit=26.0)
    for x, y in [(-1.26, -1.34), (-0.52, -0.28), (0.67, 0.32), (1.74, -0.81)]:
        box('batten', (x - 0.09, y - 0.63, 2.90), (x + 0.09, y + 0.63, 2.98), panel, 0.01)
        box('diffuser', (x - 0.064, y - 0.61, 2.89), (x + 0.064, y + 0.61, 2.90), light, 0.003)

    # Punched uprights, long folded drawer pulls and two open shelves.
    im = Image.new('RGB', (64, 256), (129, 139, 140))
    d = ImageDraw.Draw(im)
    for i in range(4):
        d.rounded_rectangle((25, 64 * i + 20, 39, 64 * i + 45), 5, (46, 52, 54), (158, 167, 167), 2)
    post = finish('upright', im, 0.48, 0.24)
    for x in (-1.28, -0.48, 0.32, 1.12):
        p = box('post', (x - 0.018, 0.912, 0.012), (x + 0.018, 0.973, 2.05), frame, 0.003)
        project(p, post, (0, 2), (x * 1000 - 18, 0, 36, 144), lambda c, n: n.y < -0.99)
        box('post_foot', (x - 0.03, 0.902, 0), (x + 0.03, 0.99, 0.03), charcoal, 0.003)
    # Location codes on the removable bin labels.
    im = Image.new('RGB', (160, 640), INK)
    d = ImageDraw.Draw(im)
    for i in range(8):
        text(im, (80, i * 80 + 26), f'B{i+1:02d}   /   {4+i:02d}', 22, DARK)
        for k in range(24):
            u = 22 + 5 * k
            d.line((u, i * 80 + 46, u, i * 80 + 64), DARK, 1 + ((k * k + i) % 3))
    codes = finish('location', im, 0.59)
    sage = mat('store', (161, 164, 147), 0.53)
    for x in (-0.88, -0.08, 0.72):
        box('rack_back', (x - 0.395, 1.373, 0.035), (x + 0.395, 1.40, 2.04), frame)
        for z in (0.051, 0.714, 1.004, 1.32, 1.64, 2.02):
            box('shelf', (x - 0.39, 0.944, z - 0.03), (x + 0.39, 1.372, z), frame, 0.003)
        if x == -0.88:
            for i in range(5):
                z = 0.051 + i * 0.132
                box('tools', (x - 0.003, 0.968, z), (x + 0.34, 1.33, z + 0.114), charcoal, 0.008)
                box('handle', (x + 0.089, 0.952, z + 0.062), (x + 0.25, 0.972, z + 0.088), blue, 0.006)
            box('carton', (x - 0.361, 0.959, 0.051), (x - 0.026, 1.3, 0.347), kraft, 0.005)
            box('slot', (x - 0.235, 0.958, 0.26), (x - 0.151, 0.96, 0.29), charcoal, 0.005)
            for i in range(4):
                box(
                    'manual',
                    (x - 0.34, 0.97 + 0.01 * i, 0.347 + 0.045 * i),
                    (x - 0.03, 1.29, 0.391 + 0.045 * i),
                    [panel, red, navy, label][i],
                    0.003,
                )
        else:
            box('carcass', (x - 0.375, 0.967, 0.053), (x + 0.375, 1.35, 0.684), charcoal)
            for i in range(5):
                z = 0.055 + 0.125 * i
                box('drawer', (x - 0.373, 0.939, z), (x + 0.373, 0.968, z + 0.122), panel, 0.003)
                box('pull', (x - 0.368, 0.918, z + 0.098), (x + 0.368, 0.94, z + 0.121), edge, 0.003)
                box('hem', (x - 0.367, 0.914, z + 0.09), (x + 0.367, 0.92, z + 0.121), panel, 0.002)
        # The first shelf in the recording has paper, a long grey tote and a half-full carton.
        if x == -0.08:
            for k in range(5):
                box(
                    'ream',
                    (x - 0.363, 0.959 + 0.009 * (k % 2), 0.714 + 0.041 * k),
                    (x - 0.143, 1.269, 0.754 + 0.041 * k),
                    [label, panel, charcoal, red, navy][k],
                    0.004,
                )
            box('tote', (x - 0.116, 0.976, 0.714), (x + 0.339, 1.29, 0.84), sage, 0.007)
            box('flange', (x - 0.124, 0.964, 0.826), (x + 0.347, 1.303, 0.846), edge, 0.003)
            for k in range(5):
                u = x - 0.105 + k * 0.108
                box('rib', (u, 0.97, 0.725), (u + 0.006, 0.98, 0.826), sage)
            for k in range(4):
                box(
                    'folder',
                    (x - 0.088 + 0.02 * k, 1.012, 0.846 + 0.021 * k),
                    (x + 0.227, 1.241, 0.866 + 0.021 * k),
                    [navy, edge, panel, label][k],
                    0.002,
                )
        if x == 0.72:
            box('carton', (x - 0.35, 0.961, 0.714), (x - 0.10, 1.216, 0.833), kraft, 0.002)
            for k in range(3):
                box(
                    'pack',
                    (x - 0.33 + 0.074 * k, 0.996, 0.833),
                    (x - 0.265 + 0.074 * k, 1.148, 0.877 + 0.02 * k),
                    [label, charcoal, navy][k],
                    0.008,
                )
            box('small_case', (x + 0.142, 0.967, 0.714), (x + 0.367, 1.28, 0.949), frame, 0.006)
            box('recess', (x + 0.19, 0.962, 0.873), (x + 0.316, 0.967, 0.903), charcoal, 0.002)
        for i in range(3):
            for j in range(3):
                if i == 0 and (x == -0.08 or (x == 0.72 and j != 1)):
                    continue
                u = x + (j - 1) * 0.247
                z = (0.714, 1.004, 1.32)[i]
                v = 0.951 + ((i * 13 + j * 7) % 5) * 0.012
                m = [blue, navy, blue, frame, blue, navy][(i * 3 + j + round(x * 5)) % 6]
                if (x == -0.88 and i == 2 and j == 1) or (x == 0.72 and i == 1 and j == 2):
                    box('carton', (u - 0.116, v, z), (u + 0.116, 1.29, z + 0.188), kraft, 0.003)
                    box('packing_tape', (u - 0.021, v - 0.001, z + 0.018), (u + 0.021, v + 0.32, z + 0.189), label)
                    continue
                # Injection-moulded bin with a low front wall for reaching into it.
                box('tray', (u - 0.111, v, z), (u + 0.111, 1.32, z + 0.012), m)
                for s in (-1, 1):
                    r = u + s * 0.106
                    box('side', (r - 0.005, v, z + 0.012), (r + 0.005, 1.32, z + 0.176), m)
                box('rear', (u - 0.102, 1.309, z + 0.012), (u + 0.102, 1.32, z + 0.176), m)
                box('bin', (u - 0.104, v, z + 0.012), (u + 0.104, v + 0.011, z + 0.117), m, 0.002)
                box('rim', (u - 0.111, v - 0.006, z + 0.108), (u + 0.111, v + 0.011, z + 0.122), m, 0.002)
                tag = box('tag', (u - 0.033, v - 0.001, z + 0.05), (u + 0.033, v, z + 0.081), label)
                row = (3 * i + j + round(5 * x)) % 8
                project(tag, codes, (0, 2), (u * 1000 - 33, z * 1000 + 50 - row * 31, 66, 248), lambda c, n: n.y < -0.99)
                if (i + j) % 3:
                    box('supplies', (u - 0.083, v + 0.04, z + 0.012), (u + 0.091, 1.26, z + 0.143), [red, label, charcoal][j], 0.009)
        box('archive', (x - 0.315, 1.003, 1.64), (x + 0.071, 1.334, 1.933), kraft, 0.003)
        box('lid', (x - 0.32, 0.998, 1.907), (x + 0.076, 1.339, 1.948), kraft, 0.004)
    # Floor strip and its cord along the left end of the rack.
    strip = box('power_strip', (-0.86, 0.428, 0), (-0.777, 0.86, 0.042), panel, 0.007)
    im = Image.new('RGB', (112, 588), INK)
    d = ImageDraw.Draw(im)
    for k in range(5):
        y = 52 + k * 98
        dot(d, 56, y, 37, (85, 86, 84), DARK, 5)
        for s in (-1, 1):
            dot(d, 56 + s * 14, y + s * 12, 5, DARK)
    d.rectangle((26, 512, 86, 564), (167, 30, 28), DARK, 5)
    project(strip, finish('outlets', im, 0.46), (0, 1), (-860, 428, 83, 432), lambda c, n: n.z > 0.99)
    parts.append(
        K.sweep(
            'cord',
            K.smooth(
                [
                    (-0.82, 0.86, 0.024),
                    (-0.85, 0.878, 0.007),
                    (-1, 0.83, 0.006),
                    (-1.41, 0.86, 0.006),
                    (-1.48, 1.2, 0.006),
                    (-1.54, 1.6, 0.03),
                ],
                4,
            ),
            K.circle(0.005, 8),
            charcoal,
            (0, 0, 1),
        )
    )
    return parts
