"""Procedural base-colour images (sRGB). Deterministic."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

rng = np.random.default_rng(3)


def _noise(h, w, cells, octaves=5):
    """Tileable value noise in 0..1. cells = (rows, columns) of the first octave."""
    out, amp, total = np.zeros((h, w)), 1., 0.
    for o in range(octaves):
        r, c = min(cells[0]*2**o, h), min(cells[1]*2**o, w)
        g = np.pad(rng.random((r, c)), ((0, 1), (0, 1)), mode='wrap')
        y, x = np.linspace(0, r, h, endpoint=False), np.linspace(0, c, w, endpoint=False)
        i, j = y.astype(int), x.astype(int)
        a, b = (y-i)[:, None], (x-j)[None]
        a, b = a*a*(3-2*a), b*b*(3-2*b)
        out += amp*((1-a)*(1-b)*g[i][:, j]+(1-a)*b*g[i][:, j+1]+a*(1-b)*g[i+1][:, j]+a*b*g[i+1][:, j+1])
        total += amp
        amp *= .5
    return out/total


def _save(path, rgb):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(rgb, 0, 1)*255+.5).astype(np.uint8)).save(path, quality=92)
    return path


def _mix(a, b, t):
    return np.asarray(a)*(1-t[..., None])+np.asarray(b)*t[..., None]


def grain(path, lo, hi, layers, n=1024):
    """Tileable two-colour texture mixed by weighted `_noise` layers `((weight, cells, octaves), ...)`."""
    t = None
    for w, cells, octaves in layers:
        layer = _noise(n, n, cells, octaves)
        layer = layer if w == 1 else w*layer
        t = layer if t is None else t+layer
    return _save(path, _mix(lo, hi, np.clip(t, 0, 1)))


def wood(path):
    """Light birch laminate. Grain runs along u."""
    n = 2048
    warp = _noise(n, n, (6, 2), 4)
    v = np.linspace(0, 1, n, endpoint=False)[:, None]+.035*warp
    rings = .5+.5*np.sin(2*np.pi*22*v+5*_noise(n, n, (5, 1), 3))
    pores = _noise(n, n, (512, 12), 2)
    t = .45*rings+.35*_noise(n, n, (90, 3), 4)
    rgb = _mix([.885, .785, .625], [.82, .705, .53], np.clip(t, 0, 1))
    rgb *= (1-.10*np.clip((pores-.62)*5, 0, 1))[..., None]
    return _save(path, rgb*(.97+.06*_noise(n, n, (3, 2), 3))[..., None])


def concrete(path):
    n = 1024
    t = _noise(n, n, (4, 4), 7)
    s = _noise(n, n, (160, 160), 2)
    return _save(path, _mix([.60, .60, .59], [.47, .475, .475], np.clip((t-.25)*1.6, 0, 1))*(.96+.08*s)[..., None])


def brick(path):
    h, w, rows, cols = 1024, 1024, 12, 4
    y, x = np.mgrid[0:h, 0:w]
    r = y*rows//h
    fx = (x/w*cols+.5*(r % 2)) % cols
    c = fx.astype(int)
    tone = rng.random((rows, cols))[r, c]
    n1, n2 = _noise(h, w, (10, 10), 6), _noise(h, w, (90, 90), 3)
    fy = y/h*rows % 1
    edge = np.minimum(np.minimum(fx % 1, 1-fx % 1)*w/cols, np.minimum(fy, 1-fy)*h/rows)+(n2-.5)*7
    b = _mix([.45, .28, .23], [.60, .42, .34], np.clip(.75*tone+.5*(n1-.3), 0, 1))*(.82+.36*n2)[..., None]
    m = np.clip((edge-4)/3, 0, 1)
    return _save(path, _mix([.60, .56, .52], b, m)*(.9+.1*n1)[..., None])


def holes(path, base=(.93, .94, .94), n=16, r=.31):
    """Staggered punched holes, one tile = n x n holes."""
    s = 1024
    y, x = (np.mgrid[0:s, 0:s]+.5)/s*n
    row = np.floor(y)
    dx, dy = (x+.5*(row % 2)) % 1-.5, y % 1-.5
    d = np.hypot(dx, dy)
    t = np.clip((r-d)*s/n/1.5+.5, 0, 1)
    return _save(path, _mix(base, [.035, .04, .045], t))


def mesh_fabric(path):
    s = 512
    y, x = (np.mgrid[0:s, 0:s]+.5)/s*32
    t = (.5+.5*np.cos(2*np.pi*x))*(.5+.5*np.cos(2*np.pi*y))
    return _save(path, _mix([.10, .10, .11], [.025, .025, .03], t))


def mug(path, bottom, top, rim):
    """u = angle, v = arc length along the section. Brown rim, blue flowers on the outside."""
    w, h, ss = 2048, 1024, 2
    im = Image.new('RGB', (w*ss, h*ss), (246, 244, 236))
    d = ImageDraw.Draw(im)
    Y = lambda v: int((1-v)*h*ss)
    d.rectangle([0, Y(rim[1]), w*ss, Y(rim[0])], fill=(74, 34, 26))
    d.line([0, Y(bottom+.012), w*ss, Y(bottom+.012)], fill=(74, 34, 26), width=7*ss)
    # Scale so that a circle on the surface stays round.
    asp = (w/(2*np.pi*.032))/(h/.215)

    def petal(cx, cy, r, a, col):
        t = np.linspace(0, 2*np.pi, 40)
        px, py = r*.62*(1+np.cos(t)), r*.40*np.sin(t)*(1+.25*np.cos(t))
        X, Z = px*np.cos(a)-py*np.sin(a), px*np.sin(a)+py*np.cos(a)
        d.polygon(list(zip(cx+X*asp, cy+Z)), fill=col)
    for u, v, r in ((.935, .50, 88), (.05, .62, 62), (.03, .30, 52), (.45, .52, 80), (.56, .36, 56)):
        cx, cy = u*w*ss, Y(bottom+(top-bottom)*v)
        for k in range(3):
            petal(cx, cy, r*1.25*ss, 2.2+k*2.3, (92, 122, 98))
        for k in range(5):
            petal(cx, cy, r*ss, k*2*np.pi/5+u*9, (58, 82, 148))
            petal(cx, cy, r*.62*ss, k*2*np.pi/5+u*9, (104, 132, 192))
        q = r*.24*ss
        d.ellipse([cx-q*asp, cy-q, cx+q*asp, cy+q], fill=(232, 196, 92))
    im = im.resize((w, h), Image.LANCZOS)
    im.save(path, quality=94)
    return path


def label(path, kind):
    """Small printed plates on the microwave."""
    w, h = dict(scale=(512, 512), warn=(256, 420))[kind]
    im = Image.new('RGB', (w*2, h*2), (240, 241, 241))
    d = ImageDraw.Draw(im)
    dark = (70, 74, 78)
    if kind == 'warn':
        d.polygon([(256, 60), (470, 430), (42, 430)], outline=dark, width=22)
        d.line([256, 190, 256, 320], fill=dark, width=26)
        d.ellipse([240, 350, 272, 382], fill=dark)
        for k in range(5):
            d.rectangle([60, 500+k*58, 452-(k % 3)*70, 522+k*58], fill=(130, 134, 138))
    else:
        for k in range(24):
            a = np.radians(-225+k*270/23)
            r0, r1 = (400, 470) if k % 4 == 0 else (425, 465)
            d.line([512+r0*np.cos(a), 512+r0*np.sin(a), 512+r1*np.cos(a), 512+r1*np.sin(a)], fill=dark,
                   width=16 if k % 4 == 0 else 8)
    im.resize((w, h), Image.LANCZOS).save(path, quality=94)
    return path


def planks(path, rows=12):
    """Weathered wood strips along u, mixed light and dark."""
    n = 2048
    r = np.random.default_rng(11)
    y, x = np.mgrid[0:n, 0:n]
    row = y*rows//n
    u = (x/n+r.random(rows)[row]) % 1
    board = row*2+(u*2).astype(int)
    tone = r.random(rows*2)[board]
    fine, streak = _noise(n, n, (300, 6), 3), _noise(n, n, (70, 3), 4)
    t = np.clip(.75*tone+.55*(streak-.5)+.35*(fine-.5)+.10, 0, 1)
    rgb = _mix([.25, .19, .15], [.60, .51, .43], t)
    rgb *= (1-.35*np.clip((.40-fine)*6, 0, 1))[..., None]      # open grain
    h = n/rows
    edge = np.minimum(y % h, h-1-y % h)
    gap = np.minimum(np.clip(edge/3, 0, 1), np.clip(np.minimum(u % .5, .5-u % .5)*n/3, 0, 1))
    return _save(path, rgb*(.35+.65*gap)[..., None])


def marble(path, tiles=2):
    """Grey polished stone tiles with thin joints. One image covers tiles x tiles."""
    n = 2048
    cell = n//tiles
    y, x = np.mgrid[0:n, 0:n]
    k = (y//cell)*tiles+x//cell
    tone = np.random.default_rng(5).random(tiles*tiles)[k]
    a, b, c = _noise(n, n, (9, 9), 7), _noise(n, n, (5, 6), 7), _noise(n, n, (30, 30), 5)
    vein = .55*np.exp(-(np.abs(a-.5)*70)**1.2)*np.clip((b-.35)*3, 0, 1)+.35*np.exp(-(np.abs(b-.52)*90)**1.2)
    rgb = _mix([.40, .40, .405], [.60, .60, .60], np.clip(.8*b+.5*c-.25+.12*(tone-.5), 0, 1))
    rgb = _mix(rgb, np.broadcast_to([.82, .82, .81], rgb.shape), np.clip(vein, 0, .75))
    edge = np.minimum(np.minimum(x % cell, cell-1-x % cell), np.minimum(y % cell, cell-1-y % cell))
    return _save(path, rgb*(.62+.38*np.clip(edge/3, 0, 1))[..., None])


def apple(path):
    """u = angle, v = along the profile from the bottom to the stem. Red with yellow streaks and freckles near the stem."""
    w, h = 1024, 1024
    y, x = np.mgrid[0:h, 0:w]
    v = 1-y/h
    streak = _noise(h, w, (3, 90), 4)
    patch = _noise(h, w, (4, 5), 5)
    red = _mix([.47, .03, .04], [.70, .10, .08], np.clip(1.6*streak-.3, 0, 1))
    pale = np.clip((v-.72)*4.5+1.4*(streak-.5)+1.3*(patch-.5), 0, .85)*np.clip((v-.55)*5, 0, 1)
    rgb = _mix(red, np.broadcast_to([.86, .70, .42], red.shape), pale)
    dots = np.zeros((h, w), bool)
    r = np.random.default_rng(2)
    for cx, cy in zip(r.random(500)*w, r.random(500)**1.4*h):
        dots |= ((x-cx)/(2.2/np.maximum(np.sin(np.pi*np.clip(v, .05, .95)), .2)))**2+((y-cy)/2.6)**2 < 1
    return _save(path, _mix(rgb, np.broadcast_to([.90, .74, .55], rgb.shape), .6*dots))


def sleeve(path, base=(242, 205, 60), ink=(96, 58, 22), name='TEA'):
    """Printed sleeve of a drink bottle, u around and v up."""
    w, h = 1024, 768
    im = Image.new('RGB', (w, h), base)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 60], fill=(250, 240, 200))
    d.rectangle([0, h-70, w, h], fill=ink)
    font = ImageFont.load_default(150)
    for k in range(2):
        x = 150+k*512
        d.ellipse([x-70, 130, x+250, 450], fill=(250, 240, 200))
        d.text((x+90, 285), name, fill=ink, font=font, anchor='mm')
        for i in range(5):
            d.rectangle([x-60, 500+i*32, x+230-(i*53) % 120, 512+i*32], fill=ink)
    im.save(path, quality=94)
    return path


def carton(path, name='BATHROOM SUITE'):
    """Printed side of a cardboard box."""
    w, h = 1024, 1024
    t, f = _noise(h, w, (4, 5), 5), _noise(h, w, (200, 40), 3)
    rgb = _mix([.62, .45, .28], [.71, .54, .35], np.clip(t, 0, 1))*(.93+.12*f)[..., None]
    im = Image.fromarray((np.clip(rgb, 0, 1)*255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    ink = (62, 44, 30)
    d.text((w/2, 330), name, fill=ink, font=ImageFont.load_default(92), anchor='mm')
    d.text((w/2, 420), 'handle with care', fill=ink, font=ImageFont.load_default(40), anchor='mm')
    d.ellipse([120, 620, 300, 800], outline=ink, width=8)
    for k in range(5):
        d.rectangle([380, 640+k*36, 860-(k*97) % 220, 652+k*36], fill=ink)
    im.save(path, quality=94)
    return path


def tablecloth(path, size, runner, flower, square=.030):
    """Checked cloth, size in metres, with a printed runner along v centred at u = runner."""
    k = 1100
    w, h = round(size[0]*k), round(size[1]*k)
    y, x = np.mgrid[0:h, 0:w]/k
    t = ((x/square % 2) < 1)*.5+((y/square % 2) < 1)*.5
    weave = .5+.25*np.sin(2*np.pi*x*k/4)+.25*np.sin(2*np.pi*y*k/4)
    rgb = _mix([.955, .950, .925], [.845, .815, .700], t)*(.955+.045*weave)[..., None]
    im = Image.fromarray((rgb*255).astype(np.uint8))
    band = Image.fromarray((np.clip(_mix([.845, .690, .510], [.800, .640, .460], _noise(h, round(.30*k), (60, 24), 3))*255, 0, 255)).astype(np.uint8))
    d = ImageDraw.Draw(band)
    b = band.width
    for e in (.012, .028):
        d.line([(e*k, 0), (e*k, h)], fill=(246, 238, 220), width=3); d.line([(b-e*k, 0), (b-e*k, h)], fill=(246, 238, 220), width=3)

    def daisy(cx, cy, r, turn=0.):
        for j in range(5):
            a = 2*np.pi*j/5+turn
            u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            s = np.linspace(0, 1, 40)
            half = .36*r*np.sin(np.pi*s**.8)**.7*(1-.10*np.exp(-((s-1)/.06)**2))
            mid = np.array([cx, cy])+r*(.12+.88*s)[:, None]*u
            d.polygon([tuple(p) for p in np.vstack([mid+half[:, None]*v, (mid-half[:, None]*v)[::-1]])], fill=(250, 249, 244))
        d.ellipse([cx-.21*r, cy-.21*r, cx+.21*r, cy+.21*r], fill=(226, 164, 62))
        for j in range(14):
            a = 2*np.pi*j/14
            d.ellipse([cx+.28*r*np.cos(a)-3, cy+.28*r*np.sin(a)-3, cx+.28*r*np.cos(a)+3, cy+.28*r*np.sin(a)+3], fill=(226, 164, 62))
    fy = h-flower*k                                      # images run downwards
    daisy(.115*k, fy, .092*k, .3)
    daisy(.200*k, fy-.60*k, .050*k, .9)
    word = Image.new('L', (round(.34*k), round(.12*k)))
    ImageDraw.Draw(word).text((word.width/2, word.height/2), 'Jasmine', fill=255, font=ImageFont.load_default(round(.075*k)), anchor='mm')
    word = word.transform(word.size, Image.AFFINE, (1, .28, -.28*word.height/2, 0, 1, 0), Image.BICUBIC).rotate(90, expand=True)
    band.paste((250, 246, 236), (round(.12*k), round(fy-.28*k-word.height/2)), word)
    im.paste(band, (round(runner*k-b/2), 0))
    im.save(path, quality=93)
    return path
