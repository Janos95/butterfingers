"""Own drawings of playing cards, for the boards (playing_cards.py) and as `faces` of the sheets in turn_onto_ten. No Blender needed here."""
import numpy as np

INK = dict(red='#b81f33', black='#15151f')
SUITS = dict(six='black', two='red', ten='black', king='black', heart='red', nine='red')


def _pip(d, kind, x, y, s, fill):
    """A heart, a spade or a club drawn from circles and corners, s its half width."""
    if kind == 'heart':
        d.polygon([(x-s, y-.25*s), (x+s, y-.25*s), (x, y+1.1*s)], fill=fill)
        for q in (-.5, .5): d.ellipse((x+q*s-.54*s, y-.95*s, x+q*s+.54*s, y+.13*s), fill=fill)
    elif kind == 'spade':
        d.polygon([(x-s, y+.25*s), (x+s, y+.25*s), (x, y-1.1*s)], fill=fill)
        for q in (-.5, .5): d.ellipse((x+q*s-.54*s, y-.13*s, x+q*s+.54*s, y+.95*s), fill=fill)
        d.polygon([(x-.35*s, y+1.25*s), (x+.35*s, y+1.25*s), (x, y)], fill=fill)
    else:
        for a, b in ((0, -.55), (-.52, .22), (.52, .22)): d.ellipse((x+a*s-.5*s, y+b*s-.5*s, x+a*s+.5*s, y+b*s+.5*s), fill=fill)
        d.polygon([(x-.35*s, y+1.2*s), (x+.35*s, y+1.2*s), (x, y-.2*s)], fill=fill)


def picture(kind, square=False):
    """The card upright, 252 x 352; square: on its side in the middle of 352 x 352, as `faces` wants it (the long way of the card is x of the sheet)."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (252, 352), 'white')
    d = ImageDraw.Draw(im)
    if kind == 'back':
        d.rectangle((14, 14, 238, 338), '#22397c')
        for y in range(28, 339, 18):
            for x in range(27, 239, 18): d.line([(x-8, y), (x, y-8), (x+8, y), (x, y+8), (x-8, y)], '#c3d1ec', 2)
        for r in (34, 26, 18): d.ellipse((126-r, 176-r, 126+r, 176+r), fill='#22397c', outline='#dbe4f5', width=3)
    else:
        ink, suit = INK[SUITS[kind]], dict(ten='spade', king='club', heart='heart', nine='heart', six='club', two='heart')[kind]
        font = ImageFont.load_default(38)
        half = Image.new('RGBA', (252, 352))
        h = ImageDraw.Draw(half)
        h.text((27, 30), dict(ten='10', king='K', heart='5', nine='9', six='6', two='2')[kind], font=font, fill=ink,
               anchor='mm')
        _pip(h, suit, 27, 66, 12, ink)
        im.paste(half, (0, 0), half)
        turned = half.rotate(180)
        im.paste(turned, (0, 0), turned)
        spots = dict(ten=[(x, y) for x in (82, 170) for y in (62, 138, 214, 290)]+[(126, 100), (126, 252)],
                     heart=[(82, 80), (170, 80), (126, 176), (82, 272), (170, 272)],
                     nine=[(x, y) for x in (82, 170) for y in (62, 138, 214, 290)]+[(126, 176)],
                     six=[(x, y) for x in (82, 170) for y in (80, 176, 272)], two=[(126, 80), (126, 272)], king=[])[kind]
        for x, y in spots:
            if y <= 176: _pip(d, suit, x, y, 21, ink)
            else:
                t = Image.new('RGBA', (60, 60))
                _pip(ImageDraw.Draw(t), suit, 30, 30, 21, ink)
                t = t.rotate(180)
                im.paste(t, (x-30, y-30), t)
        if kind == 'king':                              # a plain crown over a robe, mirrored below
            d.rectangle((58, 40, 194, 312), outline='#2b3f8f', width=3)
            t = Image.new('RGBA', (252, 176))
            q = ImageDraw.Draw(t)
            q.polygon([(80, 176), (98, 118), (154, 118), (172, 176)],
                      fill='#b81f33')
            q.polygon([(118, 118), (134, 118), (134, 176), (118, 176)], fill='#e6b830')
            q.ellipse((104, 78, 148, 128), fill='#f2dcc0')
            q.polygon([(104, 108), (148, 108), (126, 138)], fill='#8a6a33')
            q.polygon([(98, 84), (94, 52), (110, 68), (126, 46), (142, 68), (158, 52), (154, 84)], fill='#e6b830')
            im.paste(t, (0, 0), t)
            t = t.rotate(180)
            im.paste(t, (0, 176), t)
            d.line((60, 176, 192, 176), '#2b3f8f', 3)
            for x, y in ((76, 62), (176, 290)): _pip(d, suit, x, y, 12, ink)
    if not square: return im
    s = Image.new('RGB', (352, 352), 'white')
    s.paste(im.rotate(-90, expand=True), (0, 50))
    return s


def faces(kind):
    """For a sheet that starts with its back up: (upper, under, width)."""
    return np.asarray(picture('back', True)), np.asarray(picture(kind, True))[::-1].copy(), .088
