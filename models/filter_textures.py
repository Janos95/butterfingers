"""Surface maps for the HomER 730 filter. All artwork generated here, including the carton."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K


def _paper(name, im, rough=.46, metal=0.):
    file = K.TEX/f'water_filter_{name}.jpg'
    im.save(file, quality=94, subsampling=0)
    return K.material(file.stem, rough=rough, metal=metal, image=file)


def _grain(im, rng, amount):
    pixels = np.asarray(im)
    return Image.fromarray(np.clip(pixels+rng.normal(0, amount, (*pixels.shape[:2], 1)), 0, 255).astype('uint8'))


def _noise(rng, w, h, nx, ny):
    field = Image.fromarray(rng.standard_normal((ny, nx)).astype('f'))
    return np.asarray(field.resize((w, h), Image.Resampling.BICUBIC))


def veneer():
    """Longitudinal sawn grain. Bend the fibres separately around each eye in the wood."""
    w, h = 1536, 1152
    rng = np.random.default_rng(730)
    y, x = np.mgrid[:h, :w].astype('f')
    noise = lambda nx, ny: _noise(rng, w, h, nx, ny)
    warp = x+11*noise(13, 4)+2*noise(25, 7)+.7*noise(65, 12)
    density = 13*noise(20, 3)+8*noise(110, 4)+6*noise(270, 11)
    for cx, cy, size in [(85, 780, 28), (406, 160, 35), (862, 603, 23), (1275, 890, 39), (1460, 210, 16)]:
        u, v = (x-cx)/size, (y-cy)/size
        d = np.hypot(u, .38*v)
        warp -= 1.55*size*u*np.exp(-.42*d*d)
        density -= (11*np.sin(19*d)+70*np.exp(-8*d*d))*np.exp(-.6*d*d)
    late = (.5+.5*np.cos(warp*.48+noise(70, 12)))**5
    density += 6*noise(600, 20)-18*late-21*np.maximum(noise(970, 56)-.9, 0)
    density += 3*noise(80, 60)+5*noise(w, h)
    rgb = [167, 95, 51]+density[..., None]*[1., .93, .69]
    return _paper('sapele', Image.fromarray(rgb.clip(0, 255).astype('uint8')), .34)


def terrazzo():
    rng = np.random.default_rng(268)
    im = Image.new('RGB', (768, 768), '#cabb9f')
    d = ImageDraw.Draw(im)
    for _ in range(11000):
        x, y = rng.uniform(0, 768, 2)
        radius = rng.uniform(.7, 3.3)**1.6
        tint = rng.choice(['#806856', '#d7c8b7', '#6c5e56', '#afa090', '#eadfc9', '#574d47', '#b89e83'])
        angles = rng.random()+np.arange(5)*(2*pi/5)
        d.polygon([(x+r*cos(a), y+.74*r*sin(a)) for a, r in zip(angles, radius*rng.uniform(.5, 1.4, 5))], tint)
    d.rectangle((0, 0, 767, 767), outline='#85745f', width=1)
    return _paper('chips', _grain(im, rng, 8), .46)


def nap(name, color):
    rng = np.random.default_rng(38)
    noise = lambda n: _noise(rng, 384, 384, n, n)
    nap = 4*noise(6)+3*noise(35)+7*noise(350)
    rgb = np.clip(color+nap[..., None], 0, 255).astype('uint8')
    return _paper(name, Image.fromarray(rgb), .91)


def _font(size):
    return ImageFont.truetype('DejaVuSans-Bold.ttf', size)


def _grille(d, center, r, pitch):
    x, y = center
    for j in range(-r, r, pitch):
        for i in range(-r+(j//pitch % 2)*pitch//2, r, pitch):
            if i*i+j*j < r*r:
                u, v = x+i, y+j
                a = .35*pitch
                d.ellipse((u-a, v-a, u+a, v+a), '#5d5860', outline='#a9a6a9', width=2)


def dish():
    im = Image.new('RGB', (640, 640), '#faf7f1')
    d = ImageDraw.Draw(im)
    for r in (294, 219, 210, 55, 49):
        d.ellipse((320-r, 320-r, 320+r, 320+r), outline='#c4bcbc', width=3)
    for r in range(68, 207, 15):
        for a in range(0, 360, 30):
            d.arc((320-r, 320-r, 320+r, 320+r), a+3, a+27, '#8e878a', width=7)
    _grille(d, (320, 320), 39, 12)
    return _paper('sieve', im, .27)


def carbon():
    """Mesh, mineral bed and activated carbon behind the sleeve."""
    rng = np.random.default_rng(16)
    im = Image.new('RGB', (768, 384), '#232329')
    d = ImageDraw.Draw(im)
    for row, col in [(0, '#dedcd8'), (22, '#a9a6a6'), (58, '#29252b'), (240, '#dbdadd'),
                     (247, '#9b9592'), (288, '#69483e'), (337, '#e6e3de')]:
        d.rectangle((0, row, 767, 383), col)
    for j in range(8000):
        x, y = rng.integers(0, 768), rng.integers(59, 238)
        c = int(rng.integers(17, 69))
        d.ellipse((x, y, x+6, y+4), (c, c, c+4))
    for j in range(1200):
        x, y = rng.integers(0, 768), rng.integers(248, 331)
        c = int(rng.integers(85, 210))
        d.ellipse((x, y, x+10, y+7), (c, int(.85*c), int(.74*c)))
    for y in (22, 57, 240, 286, 337, 357):
        d.line((0, y, 768, y), '#ece9e6', 4)
        d.line((0, y+5, 768, y+5), '#8c898d', 2)
    for x in range(0, 768, 7):
        d.line((x, 248, x, 336), '#c5bdb4', 2)
    return _paper('media', _grain(im, rng, 6), .26)


def cartridge(ob, band):
    sleeve = carbon()
    for part in (ob, band):
        K.paint(part, sleeve, lambda p, n: p.z < 0 and n.x*p.x+n.y*p.y > .01)
        uv = part.data.uv_layers.active.data
        for loop in part.data.loops:
            z = part.data.vertices[loop.vertex_index].co.z
            uv[loop.index].uv.y = 1.+z/.060
    im = Image.new('RGB', (480, 480), '#e1dedb')
    d = ImageDraw.Draw(im)
    _grille(d, (240, 240), 204, 16)
    for r in (219, 207, 86):
        d.ellipse((240-r, 240-r, 240+r, 240+r), outline='#a59fa1', width=4)
    K.paint(ob, _paper('inlet', im, .32), lambda p, n: p.z > .0029 and n.z > .95)
    uv = ob.data.uv_layers.active.data
    for f in ob.data.polygons:
        if f.material_index == 2:
            for li in f.loop_indices:
                p = ob.data.vertices[ob.data.loops[li].vertex_index].co
                uv[li].uv = .5+p.x/.064, .5+p.y/.064
    return [ob, band]


def carton():
    """Fold lines, batch label and pictograms on three pairs of faces. Print is inferred."""
    rng = np.random.default_rng(824)
    im = Image.new('RGB', (1024, 1024), '#c32b29')
    d = ImageDraw.Draw(im)
    pale, ink = '#fff9ee', '#30262c'
    def text(x, y, s, size, color=pale):
        d.text((x, y), s, color, font=_font(size))
    # End panels and an inset stock sticker.
    text(30, 30, 'GRAVITY', 58)
    text(33, 100, 'WATER FILTER    /    01', 25)
    text(31, 420, 'CERAMIC   +   CARBON', 25)
    d.rectangle((512, 0, 1023, 511), '#ede6d6')
    text(530, 38, 'FILTER KIT', 57, ink)
    text(532, 131, 'LOT   0730   •   01', 33, ink)
    x = 541
    while x < 987:
        w = int(rng.integers(2, 8))
        d.rectangle((x, 215, x+w, 410), ink)
        x += w+int(rng.integers(2, 7))
    text(534, 425, '7  3  0  8    5  0  4  6    1  2', 22, ink)
    # Long face with a line drawing of the dispenser.
    d.rectangle((0, 871, 1023, 1023), '#a51d24')
    text(46, 571, 'GRAVITY', 84)
    text(51, 681, 'WATER FILTER', 49)
    text(51, 770, 'TWO STAGE   /   COUNTERTOP', 25)
    text(51, 910, '01    KEEP DRY      ↑  ↑', 29)
    for y in (599, 715):
        d.rounded_rectangle((691, y, 889, y+123), 18, outline=pale, width=6)
    for y in (577, 706, 835):
        d.rounded_rectangle((678, y, 902, y+23), 9, '#c32b29', outline=pale, width=6)
    d.rounded_rectangle((774, 559, 806, 580), 6, pale)
    d.rounded_rectangle((689, 858, 891, 923), 9, outline=pale, width=6)
    d.rectangle((779, 787, 801, 826), pale)
    for x in (17, 1005):
        d.line((x, 512, x, 1023), '#8e2425', 3)
        d.line((x+4, 512, x+4, 1023), '#e65643', 2)
    for y in (10, 500, 526, 1012):
        d.line((0, y, 1024, y), '#842228', 3)
    mat = _paper('carton', _grain(im, rng, 5), .57)
    box = K.box('carton', (-.047, -.080, 0), (.047, .080, .080), mat, .0012, 2)
    uv = box.data.uv_layers.new().data
    for f in box.data.polygons:
        for li in f.loop_indices:
            p = box.data.vertices[box.data.loops[li].vertex_index].co
            if abs(f.normal.y) > .7:
                u, v = .25-np.sign(f.normal.y)*p.x/.190, .505+.49*p.z/.080
            elif abs(f.normal.x) > .7:
                u, v = .5+np.sign(f.normal.x)*p.y/.162, .005+.49*p.z/.080
            else:
                u, v = .5+p.y/.162, .25-p.x/.192
            uv[li].uv = u, v
    label = K.box('print', (-.030, -.0803, .030), (.030, -.0795, .052), mat)
    K.fit_uv(label, (-.030, .030), (.030, .052), axes=(0, 2))
    for loop in label.data.uv_layers.active.data:
        loop.uv = .502+.495*loop.uv.x, .505+.49*loop.uv.y
    return [box, label]


def badge(parts):
    """Use the existing six moulded blocks on the front of the base."""
    im = Image.new('RGB', (768, 160), '#f8f4ed')
    d = ImageDraw.Draw(im)
    for i, c in enumerate('FILTER'):
        d.text((128*i+64, 79), c, '#a23031', font=_font(122), anchor='mm')
    mat = _paper('badge', im, .27)
    for i, part in enumerate(parts):
        K.paint(part, mat, lambda p, n: n.y < -.9)
        K.fit_uv(part, ((5*i-14)*.001, .033), ((5*i-11)*.001, .038), axes=(0, 2))
        for loop in part.data.uv_layers.active.data:
            loop.uv.x = (i+loop.uv.x)/6
    return parts


def tank(ob, top):
    """A bluer cut edge and pressed vertical panels down either side."""
    rim = K.material('water_filter_edge', (.68, .58, .87), .095, clear=.87)
    flute = K.material('water_filter_panel', (.875, .83, .99), .11, clear=.945)
    K.paint(ob, rim, lambda p, n: p.z > top-.0006)
    K.paint(ob, flute, lambda p, n: abs(p.x) > .0778 and p.z > .001 and
            p.z < top-.0006 and (p.y < -.020 or -.006 < p.y < .008 or .022 < p.y < .036))
    return ob


def lid(ob):
    im = Image.new('RGB', (512, 512), '#f7f5ee')
    d = ImageDraw.Draw(im)
    for r, color, width in [(160, '#ebe5db', 5), (156, '#cec8c1', 2), (153, '#fffefa', 5)]:
        d.rounded_rectangle((256-r, 256-r, 256+r, 256+r), 55, outline=color, width=width)
    K.paint(ob, _paper('step', im, .23), lambda p, n: n.z > .98)
    return K.fit_uv(ob, (-.06, -.06), (.06, .06))


def ceramic():
    rng = np.random.default_rng(11)
    im = _grain(Image.new('RGB', (448, 448), '#f3ede4'), rng, 7)
    d = ImageDraw.Draw(im)
    for x, y in rng.integers(0, 448, (3200, 2)):
        d.point((x, y), '#aa9e93')
    return _paper('ceramic', im, .82)


def moulding(ob, low, high, lines, color='#faf6f0'):
    """Fine parting lines on the injection mouldings, heights in mm."""
    im = Image.new('RGB', (32, 512), color)
    d = ImageDraw.Draw(im)
    for z in lines:
        y = round(512*(high-z)/(high-low))
        for dy, w, c in [(-5, 6, '#eee9e3'), (0, 4, '#aca3a1'), (4, 3, '#fffdfa')]:
            d.line((0, y+dy, 31, y+dy), c, width=w)
    K.paint(ob, _paper(ob.name+'_seams', im, .22), lambda p, n: abs(n.z) < .5)
    return K.fit_uv(ob, (-.10, low*.001), (.10, high*.001), axes=(0, 2))


def lever(ob):
    im = Image.new('RGB', (128, 512), '#d6d6da')
    d = ImageDraw.Draw(im)
    for x in range(15, 125, 14):
        d.rounded_rectangle((x, 23, x+8, 223), 4, '#5c6063')
        d.line((x, 28, x, 217), '#fbfbf8', 3)
    for r, c in [(39, '#595559'), (34, '#ebebec'), (27, '#a5a4a6')]:
        d.ellipse((64-r, 404-r, 64+r, 404+r), c)
    d.line((52, 416, 76, 392), '#56585c', 5)
    K.paint(ob, _paper('lever', im, .21, .83), lambda p, n: n.z > .96)
    return K.fit_uv(ob, (-.004, .008), (.004, -.026), axes=(1, 0))
