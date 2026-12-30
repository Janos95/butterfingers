"""Original maps for the KNARREVIK and its assembly station."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K


def grain(size, base, grit, seed, patches=3):
    rng = np.random.default_rng(seed)
    w, h = size
    grey = rng.normal(0, grit, (h, w))
    # Irregular low-frequency variation from spraying / handling.
    for scale in (13, 57, 170):
        grid = rng.normal(0, patches, (h//scale+2, w//scale+2)).astype('f')
        grey += np.array(Image.fromarray(grid).resize(size, Image.Resampling.BICUBIC))
    return Image.fromarray(np.clip(grey[:, :, None]+base, 0, 255).astype('uint8'))


def finish(name, im, rough, metal=0):
    path = K.TEX / f'nightstand_{name}.jpg'
    im.save(path, quality=94, subsampling=0)
    return K.material('nightstand_'+name, rough=rough, metal=metal, image=path)


def font(size):
    return ImageFont.truetype('DejaVuSans-Bold.ttf', size)


def coat(kind, holes=()):
    """Light rubs in the paint along the bends and at the punched edges."""
    w, h = (1800, 96) if kind.startswith('rail') else (768, 960)
    im = grain((w, h), (29, 29, 30), 10, 192+w+len(holes), 1.4)
    rng = np.random.default_rng(17+h)
    d = ImageDraw.Draw(im)
    for y in ((0, h-1) if holes else ()):
        d.line((0, y, w, y), fill=(79, 78, 76))
        for x in rng.integers(0, w, w//20):
            v = int(rng.integers(53, 136))
            d.line((x, y, x+rng.integers(1, 12), y), fill=(v, v, v))
    for _ in range(w*h//12500):
        x, y = rng.integers((w, h))
        d.line((x, y, x+rng.integers(4, 36), y+rng.integers(-7, 8)), (67, 66, 65))
    for centre in holes:
        x = round((centre+.272)*4000)
        d.ellipse((x-16, 32, x+16, 64), outline=(87, 85, 81), width=2)
        d.arc((x-22, 26, x+22, 70), 35, 162, (52, 51, 51))
    if kind == 'shelf':
        # Small stock sticker visible on the underside at 209 s.
        d.rectangle((288, 140, 480, 190), (215, 214, 205))
        d.text((294, 142), 'KNARREVIK', font=font(16), fill='#292826')
        d.text((294, 166), '37×28', font=font(12), fill='#292826')
        for x in range(360, 474, 4):
            d.line((x, 165, x, 185), '#282726', int(rng.integers(1, 4)))
    return finish(kind, im, .425 if kind.startswith('rail') else .47, .19)


def painted(parts, holes=(), y=0., sticker=False):
    base = K.bpy.data.materials.get('nightstand_satin') or coat('satin')
    for part in parts:
        name = part.name.split('.')[0]
        if name in ('nut', 'thread'):
            continue
        part.data.materials[0] = base
        if name == 'flange' and holes:
            part.data.materials[0] = coat('rail'+str(len(holes)), holes)
            K.fit_uv(part, (-.272, y-.012), (.178, y+.012))
        elif name == 'panel' and sticker:
            part.data.materials[0] = coat('shelf')
            K.fit_uv(part, (-.136, .0025), (.136, .356), axes=(1, 2), flip=True)
            # Only the underside carries the label. Sample the plain area
            # below it for the opposite face, preserving the triangle order.
            uv = part.data.uv_layers.active.data
            for face in part.data.polygons:
                if face.normal.x >= -.99:
                    for i in face.loop_indices:
                        uv[i].uv.y *= .78
        else:
            K.box_uv(part, .221)
    return parts


def oxide(head):
    im = grain((256, 256), (40, 39, 37), 7, 636, 2)
    d = ImageDraw.Draw(im)
    for r, v in [(125, 132), (119, 92), (115, 61)]:
        d.ellipse((128-r, 128-r, 128+r, 128+r), outline=(v, v, v), width=3)
    d.regular_polygon((128, 128, 50), 6, rotation=30, outline='#89857f', width=3)
    head.data.materials[0] = finish('oxide', im, .335, .55)
    return K.fit_uv(head, (-.006, -.006), (.006, .006))


def holder(cup):
    # One wrap, with a size band screen printed just below the flared mouth.
    im = grain((288, 1440), (145, 142, 136), 4, 716, 2)
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(458)
    for x in range(0, 288, 3):
        v = int(rng.integers(117, 166))
        d.line((x, 0, x, 1440), (v, v, v), 1)
    d.rectangle((0, 27, 288, 87), '#373735')
    d.rectangle((0, 29, 288, 34), '#e1a453')
    for x in (48, 144, 240):
        d.text((x, 61), 'M6', font=font(27), anchor='mm', fill='#f3eada')
    cup.data.materials[0] = finish('anodised', im, .39, .57)
    for loop, uv in zip(cup.data.loops, cup.data.uv_layers.active.data):
        uv.uv.y = (cup.data.vertices[loop.vertex_index].co.z-.010)/.345
    K.paint(cup, K.material('rubber', (.19, .18, .17), .64), lambda c, n: c.z < .01)
    K.paint(cup, K.material('bushing', (.64, .62, .575), .43, .42), lambda c, n: c.z > .355)
    return cup
