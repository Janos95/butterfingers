"""Original surface art for the mosquito plug, from the Unitree wrist and head views.

The inscriptions below are representative. Only the large product name is legible.
Use the SC face of Noto CJK (SIL OFL), if installed, for the small Chinese type.
"""
from models import kit as K
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter



def _save(image, name, quality=94):
    file = K.TEX/f'plotter_{name}.jpg'
    image.save(file, quality=quality, subsampling=0)
    return file


def _font(size, weight='Regular'):
    path = Path(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc')
    if path.exists():
        return ImageFont.truetype(str(path), size, index=2)
    return ImageFont.truetype('DejaVuSans.ttf', size)


def refill():
    """16 mm wrap. Repeat the title around the green band above the red keyline."""
    im = Image.new('RGB', (2048, 240), '#f5f3eb')
    d = ImageDraw.Draw(im)
    for y in range(107):
        d.line((0, y, 2048, y), fill=(30+y//3, 109+y//4, 60-y//11))
    d.line((0, 108, 2047, 108), '#f6d796', 4)
    d.line((0, 113, 2047, 113), '#b94228', 5)
    d.line((0, 236, 2047, 236), '#336043', 4)
    ink = '#282928'
    rng = np.random.default_rng(324)
    for start in (0, 1024):
        for x in range(start+12, start+300, 12):
            d.arc((x, -60, x+170, 90), 56, 174, '#579455', 2)
        d.text((start+609, 36), '电 热 蚊 香 液', anchor='mm', font=_font(53, 'Bold'), fill='#fffff0')
        d.text((start+610, 86), '无 香 型      ·      净含量  45 mL', anchor='mm', font=_font(22), fill='#ffedbc')
        d.text((start+913, 38), '补充装', anchor='mm', font=_font(29, 'Bold'), fill='#f5f8e5')
        d.rounded_rectangle((start+852, 14, start+974, 66), 20, outline='#fff6ca', width=3)
        d.text((start+914, 86), 'REFILL', anchor='mm', font=_font(18), fill='#fff6da')
        # The matrix and bar marks are illustrative, with no encoded URL or product ID.
        bits = rng.integers(2, size=(25, 25))
        for u, v in [(0, 0), (0, 18), (18, 0)]:
            bits[u:u+7, v:v+7] = 1
            bits[u+1:u+6, v+1:v+6] = 0
            bits[u+2:u+5, v+2:v+5] = 1
        for i, j in zip(*np.where(bits)):
            x, y = int(start+378+4*j), int(124+4*i)
            d.rectangle((x, y, x+3, y+3), ink)
        x = start+38
        while x < start+325:
            w = int(rng.choice([2, 2, 3, 5, 7]))
            d.rectangle((x, 125, x+w-1, 197), ink)
            x += w+int(rng.choice([2, 4, 5]))
        d.text((start+37, 195), '6   9 2 0  3 8 4      0 0 1 4  5 5', font=_font(20), fill=ink)
        for j, line in enumerate(('品名：电热蚊香液       规格：45毫升', '使用方法：旋开瓶盖，拧入加热器。',
                                  '注意事项：使用时请保持瓶身直立。', '请放在儿童接触不到的地方。')):
            d.text((start+509, 129+27*j), line, font=_font(22), anchor='lm', fill=ink)
        d.line((start+499, 124, start+499, 227), '#928d75', 2)
        d.text((start+938, 157), '微毒', anchor='mm', font=_font(25, 'Bold'), fill='#994633')
        d.text((start+937, 200), '批次  0526', anchor='mm', font=_font(16), fill=ink)
    return _save(im, 'wrap', 97)


def hook():
    """Printed sticky pad above the strip. Red cartoon fish and bubbles on blue."""
    im = Image.new('RGB', (480, 540), '#118aaf')
    d = ImageDraw.Draw(im)
    for x, y, r in [(72, 95, 17), (115, 130, 11), (75, 170, 7), (355, 95, 7), (290, 422, 21)]:
        d.ellipse((x-r, y-r, x+r, y+r), outline='#8bdeeb', width=5)
    d.polygon([(193, 175), (175, 62), (303, 150)], '#c42b50')
    d.polygon([(306, 236), (427, 172), (402, 238), (445, 316), (303, 287)], '#c42b50')
    d.ellipse((61, 130, 337, 379), '#ed3453')
    d.ellipse((118, 183, 238, 302), '#fff6ec')
    d.ellipse((132, 202, 213, 283), '#29354b')
    d.ellipse((149, 213, 171, 236), '#fff6ec')
    d.arc((61, 247, 143, 328), 20, 129, '#66273a', 7)
    d.polygon([(256, 268), (324, 280), (313, 315)], '#f59283')
    d.arc((224, 173, 338, 290), 280, 344, '#ff95a1', 6)
    return _save(im, 'hook_print')


def _noise(rng, size, cells):
    field = rng.normal(0, 1, cells[::-1]).astype('f')
    return np.asarray(Image.fromarray(field).resize(size, Image.Resampling.BICUBIC))


def wood():
    """Long glued staves, slightly wandering growth lines, fine pores and filled scratches."""
    size = (2560, 1024)
    rng = np.random.default_rng(345)
    y = np.arange(size[1], dtype='f')[:, None]
    grain = y + 4*_noise(rng, size, (6, 22)) + .8*_noise(rng, size, (22, 70))
    phase = .53*grain + .48*_noise(rng, size, (12, 183))
    streaks = _noise(rng, size, (28, 880))
    boards = np.searchsorted([66, 191, 279, 393, 464, 532, 674, 769, 911], y)
    tone = np.array([6, -6, -14, 2, 12, -4, 4, -23, -8, 6], 'f')[boards]
    tone = np.repeat(tone, size[0], axis=1)
    tone += 6.4*_noise(rng, size, (9, 76)) + 2*streaks + 2*_noise(rng, size, (19, 310))
    tone -= 6*np.maximum(0, np.sin(phase))**5 + 7*np.maximum(0, streaks-1.45)
    tone += rng.normal(0, 2, tone.shape)
    rgb = [203, 171, 106]+tone[..., None]*[.96, 1., .91]
    im = Image.fromarray(rgb.clip(0, 255).astype('uint8'))
    d = ImageDraw.Draw(im, 'RGBA')
    for _ in range(90):
        x, y = rng.integers(size)
        d.line((x, y, x+rng.normal()*27, y+rng.normal()*6), (255, 244, 201, 53))
    return _save(im, 'staves', 91)


def plaster():
    size = (1536, 1024)
    rng = np.random.default_rng(379)
    value = 2*_noise(rng, size, (20, 18)) + rng.normal(0, 2.4, size[::-1])
    im = Image.fromarray(np.uint8([225, 229, 230]+value[..., None]))
    d = ImageDraw.Draw(im, 'RGBA')
    # Small scuffs low on the wall on either side of the hanging lead.
    for x, y in [(430, 956), (725, 969), (861, 927), (1120, 870), (554, 800)]:
        for _ in range(5):
            u, v = rng.normal([x, y], [24, 15])
            d.line((u, v, u+rng.normal()*15, v+rng.normal()*8), (63, 66, 74, int(rng.integers(10, 52))))
    return _save(im.filter(ImageFilter.GaussianBlur(.56)), 'paint')


def felt():
    rng = np.random.default_rng(70)
    grey = _noise(rng, (240, 640), (109, 38))*13 + rng.normal(0, 8, (640, 240))
    return _save(Image.fromarray(np.uint8([99, 78, 64]+grey[..., None])), 'wick')


def strip():
    """Pale raised electrical legend and polished surrounds on the white face."""
    im = Image.new('RGB', (680, 2000), '#eeedeb')
    d = ImageDraw.Draw(im)
    for row in (500, 880, 1260, 1640):
        for s in (-1, 1):
            for k in (-1, 0, 1):
                x, y = 340+s*115, 2000-row-63.5*k
                d.rounded_rectangle((x-42, y-15, x+42, y+16), 6, outline='#fffefc', width=4)
                d.rectangle((x-37, y-12, x+37, y+12), '#bab7b6')
    for shift, color in [(3, '#b0afad'), (0, '#ffffff')]:
        d.text((340, 1918+shift), '10A   250V~', font=_font(26, 'Bold'), anchor='mm', fill=color)
        d.text((340, 1954+shift), 'MAX  2500W', font=_font(20, 'Bold'), anchor='mm', fill=color)
    return _save(im, 'power')


def side():
    """ABS at the sides of the heater, scuffed just under the parting line."""
    im = Image.new('RGB', (1080, 800), '#eeedec')
    d = ImageDraw.Draw(im, 'RGBA')
    d.rectangle((0, 433, 1080, 441), '#b0ada7')
    d.rectangle((0, 442, 1080, 449), '#ffffff')
    rng = np.random.default_rng(394)
    for _ in range(61):
        x, y = rng.normal([562, 518], [68, 45])
        d.line((x, y, x+rng.normal()*33, y+rng.normal()*21), (52, 42, 45, int(rng.integers(9, 47))), int(rng.integers(1, 7)))
    for x in range(0, 1080, 32):
        d.rounded_rectangle((x, 100, x+11, 413), 5, fill='#d7d5d4')
        d.rounded_rectangle((x+10, 99, x+18, 411), 5, fill='#fffefd')
    return _save(im.filter(ImageFilter.GaussianBlur(1.3)), 'plug_abs')


def keyboard():
    im = Image.new('RGB', (800, 300), '#363940')
    d = ImageDraw.Draw(im)
    for r, keys in enumerate(('1234567890-=', 'QWERTYUIOP[]', 'ASDFGHJKL;', 'ZXCVBNM,./')):
        for j, key in enumerate(keys):
            x, y = 45+17*r+56*j, 12+58*r
            d.rounded_rectangle((x, y, x+50, y+51), 6, '#1d2024')
            d.text((x+6, y+4), key, fill='#b2b4b7', font=_font(15))
    d.rounded_rectangle((210, 244, 590, 290), 6, '#1d2024')
    return _save(im, 'keys')
