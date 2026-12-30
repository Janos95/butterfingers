"""Original veneer, bench and assembly drawings for the BitBastelei kit."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K


def _print(name, im, rough=.6):
    path = K.TEX/f'plotter_plot_{name}.jpg'
    im.save(path, quality=94, subsampling=0)
    return K.material('plotter_'+name, image=path, rough=rough)


def _cloud(rng, w, h, a, b):
    tile = Image.fromarray(rng.normal(size=(b, a)).astype('f'))
    return np.asarray(tile.resize((w, h), Image.Resampling.BICUBIC))


def _rgb(base, field):
    return Image.fromarray(np.clip(base+field[..., None], 0, 255).astype('uint8'))


def veneer(part):
    """Sliced poplar with long, wavering pores. Scorch on cut faces, lighter glue lines."""
    rng = np.random.default_rng(151)
    w, h = 1024, 704
    y, x = np.mgrid[:h, :w]
    lines = y + 15*np.sin(x/295+y/81) + 4*_cloud(rng, w, h, 5, 6)
    early = np.sin(lines*.32 + 1.7*np.sin(lines*.17))
    shade = 3*_cloud(rng, w, h, 6, 16) + 3.1*_cloud(rng, w, h, 9, 230)
    shade += 2*early - 4*np.maximum(0, early)**9 + 2.6*_cloud(rng, w, h, 180, h)
    shade += 1.8*rng.standard_normal((h, w))
    if part == 'deck':
        # Dark end grain of the leg tabs, and the marks from the laser around them.
        for i in (-1, 1):
            for j in (-1, 1):
                dx, dy = x-512-i*462, y-352-j*300
                u, v = .707*(dx+i*j*dy), .707*(dy-i*j*dx)
                d = np.maximum(abs(u)-17, abs(v)-6)
                shade -= 32*np.exp(-abs(d)/6) + (d < 0)*(100+35*np.cos(u*.3))
    elif part == 'plate':
        radius = np.hypot(x-512, y-352)
        shade -= 32*np.exp(-abs(radius-312)/3)
        shade -= 52*np.exp(-((x-262)/6)**2-((y-481)/2)**2)
    face = _print(part+'_grain', _rgb([245, 227, 178], shade))
    edge = _rgb([111, 60, 23], 12*_cloud(rng, 256, 64, 180, 6) +
                37*(abs(np.arange(64)[:, None]-32) < 10))
    return face, _print('kerf', edge, .82)


def plywood(ob):
    face, edge = veneer('leg' if ob.name.startswith('leg') else ob.name)
    leg = ob.name.startswith('leg')
    normal = 1 if leg else 2
    width = dict(deck=.17067, plate=.2048).get(ob.name, .176)
    centre = .004 if ob.name == 'deck' else 0
    ob.data.materials[0] = face
    K.paint(ob, edge, lambda p, n: abs(n[normal]) < .8)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        for li in f.loop_indices:
            x, y, z = ob.data.vertices[ob.data.loops[li].vertex_index].co
            if f.material_index:
                depth = y if leg else z - (.001 if ob.name in ('plate', 'deck') else 0)
                uv[li].uv = (x+y+z)/.043, depth/.003
            else:
                uv[li].uv = .5+((z if leg else x)-centre)/width, .5+(x if leg else y)/(.6875*width)
    return ob


def laminate():
    rng = np.random.default_rng(819)
    n = 1536
    grey = sum(k*_cloud(rng, n, n, m, m) for m, k in [(6, 2), (27, 1.3), (440, 1.8), (n, 3)])
    im = _rgb([154, 157, 174], grey)
    d = ImageDraw.Draw(im, 'RGBA')
    for _ in range(295):
        x, y = rng.integers(0, n, 2)
        dx, dy = rng.normal(size=2)*rng.exponential(32)
        d.line([x, y, x+dx, y+dy], (73, 67, 70, 31))
        d.line([x, y+1, x+dx, y+dy+1], (255, 252, 220, 40))
    for _ in range(110):
        x, y = rng.integers(0, n, 2)
        d.ellipse((x, y, x+2, y+2), (54, 42, 24, 63))
    return _print('bench', im, .42)


def _font(size):
    return ImageFont.truetype('DejaVuSans-Bold.ttf', size)


def diagram(d, x, y, step):
    """Oblique assembly views, building up the same kit over twelve panels."""
    edge, wood, dark, yellow = '#986b42', '#fff8df', '#303143', '#ffeb18'

    def xy(u, v, h=0):
        return x+153+u-.57*v, y+127-.21*u-.62*v-h

    def box(u, v, w, l, z, h, color):
        def corners(t):
            return [xy(u+a*w, v+b*l, t) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
        a, b = corners(z), corners(z+h)
        d.polygon([a[3], a[0], a[1], b[1], b[0], b[3]], edge)
        d.polygon(b, color, edge, 2)

    def pulley(u, v, r, z, color):
        a, b = xy(u, v, z)
        for dz in [4, 0]:
            d.ellipse((a-r, b-r*.62+dz, a+r, b+r*.62+dz), edge if dz else color, edge, 2)
        d.ellipse((a-3, b-3, a+3, b+3), dark)

    if step in (5, 6, 7):
        pulley(0, 0, 92 if step != 7 else 58, 18, yellow if step == 7 else wood)
        if step > 5:
            d.line([xy(0, 0, 18), xy(-34, 0, 83)], dark, 5)
        return
    for u in (-84, 77):
        for v in (40, -49):
            box(u, v, 11, 5, -40, 40, wood)
    box(-91, -53, 187, 106, 0, 4, wood)
    if step >= 2:
        box(10, -12, 61, 24, 4, 20, yellow)
        box(68, -10, 15, 20, 4, 17, '#b7beda')
    if step >= 3:
        box(36, 16, 53, 32, 4, 16, dark)
        d.line([xy(36, 36, 16), xy(23, 23, 15), xy(78, 6, 19)], '#ce333c', 4)
    if step >= 4:
        box(-84, -5, 50, 10, 4, 10, '#ff9b06')
    if step >= 8:
        pulley(-51, 0, 67, 19, wood)
    if step >= 9:
        pulley(33, 0, 20, 30, yellow)
    if step >= 10:
        box(-39, 1, 154, 13, 32, 4, wood)
        d.line([xy(70, 7, 37), xy(102, 7, 37)], dark, 3)
    if step == 12:
        d.line([xy(-34, 9, 22), xy(-39, 9, 98)], '#df4749', 9)


def instructions():
    im = Image.new('RGB', (1280, 872), '#fffdf9')
    d = ImageDraw.Draw(im)
    labels = ['Füße einsetzen', 'Motor befestigen', 'Batteriefach', 'Halter montieren',
              'Drehteller', 'Achse einsetzen', 'Riemenrad', 'Teller aufsetzen',
              'Kurbelrad', 'Zeichenarm', 'Führung', 'Stift einsetzen']
    panel = _rgb([182, 203, 234], np.broadcast_to(np.linspace(19, -17, 202)[:, None], (202, 294)))
    for i, label in enumerate(labels):
        x, y = 19+i%4*315, 17+i//4*282
        im.paste(panel, (x, y))
        diagram(d, x, y, i+1)
        d.ellipse((x+5, y+6, x+42, y+43), '#6f89bd')
        d.text((x+24, y+24), str(i+1), font=_font(20), fill='white', anchor='mm')
        d.text((x+1, y+212), label, fill='#303046', font=_font(19))
        d.text((x+1, y+237), 'KREISZEICHNER    /    MONTAGE', fill='#565878', font=_font(12))
    return _print('guide', im)


def carton():
    rng = np.random.default_rng(104)
    card = _rgb([183, 138, 91], 4*_cloud(rng, 640, 512, 640, 512) +
                4*np.cos(np.arange(640)[None, :]*.59))
    im = Image.new('RGB', (1024, 284), '#edf1ef')
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1024, 52), '#1e395e')
    d.text((19, 9), 'BAUSATZ    /    12', font=_font(27), fill='white')
    d.text((17, 76), 'Kreiszeichner', font=_font(66), fill='#193c66')
    d.text((20, 178), 'HOLZ   +   ELEKTRONIK', font=_font(23), fill='#ae5119')
    for i in range(180):
        t = i*pi/45
        d.line([(850+103*cos(a)+34*cos(4.5*a), 166+72*sin(a)-28*sin(4.5*a))
                for a in (t, t+pi/45)], '#317494', 3)
    return _print('kraft', card), _print('sticker', im)


def injection(ob):
    """Hairline parting marks and ejector marks in the injection moulding."""
    im = Image.new('RGB', (640, 640), '#f6f30d')
    d = ImageDraw.Draw(im)
    if ob.name == 'motor':
        # The gearbox halves meet halfway up the side walls.
        d.line((0, 320, 640, 320), '#bdab09', 3)
        d.line((0, 323, 640, 323), '#fff644', 2)
        K.fit_uv(ob, (.006, .0224), (.066, .0824), (0, 2))
        K.paint(ob, _print('parting', im, .33), lambda c, n: abs(n.z) < .01)
    else:
        for i in range(4):
            a = i*pi/2
            for r in (150, 220):
                x, y = 320+r*cos(a), 320+r*sin(a)
                d.ellipse((x-22, y-22, x+22, y+22), outline='#dbcd1a', width=3)
        K.fit_uv(ob, (-.018, -.018), (.018, .018))
        K.paint(ob, _print('ejector', im, .36), lambda c, n: abs(n.z) > .999)
    return ob


def reel_label():
    im = Image.new('RGB', (512, 512), '#133775')
    d = ImageDraw.Draw(im)
    d.ellipse((30, 30, 482, 482), '#ece6d6')
    d.ellipse((47, 47, 465, 465), outline='#23293e', width=5)
    d.ellipse((170, 170, 342, 342), '#133775')
    for y, pt, value in [(105, 34, 'LÖTDRAHT'), (142, 18, 'Sn 99,3   Cu 0,7'), (375, 29, 'Ø 1,4 mm'), (409, 19, '250 g')]:
        d.text((256, y), value, fill='#23293e', font=_font(pt), anchor='mm')
    return _print('solder_label', im, .42)
