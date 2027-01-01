"""Models for the recordings of a white hotel telephone and the blue table it stands on."""
from math import cos, pi, radians, sin, tan

import numpy as np

from models import kit as K
from models.doors import _phone_plate


@K.model
def cradle_phone(width=.165, depth=.210, front=.020, slope=12., split=.0645, rgb=(.90, .90, .885)):
    """White desk telephone without its handset; its face rises to the back by `slope` degrees. The origin is on the table under the front left corner, x to the right, y to the back.
    Left of `split` the face lies 4 mm lower with two wells, another 3 mm deep, for the handset's cups; the keys are on the right."""
    white, plate = K.material('hotel_white', rgb, .38), K.material('phone_plate', rough=.4, image=_phone_plate(K.TEX/'phone_plate.png'))
    up = tan(radians(slope))
    b = depth*cos(radians(slope))
    side = [(.010, .0004), (b-.006, .0004), (b, .006), (b, front+up*b-.004), (b-.004, front+up*(b-.004)),
            (.003, front+up*.003), (0, front-.004), (.0015, .0105), (.010, .0095)]
    body = K.extrude('phone', side, 0, width, white, .0028, 3, axes='yzx')
    tilt = lambda ob: K.move(ob, (0, 0, front), (slope, 0, 0))
    K.cut(body, tilt(K.box('bed', (-.02, -.02, -.004), (split, depth+.03, .05), white)))
    for i, (y0, y1) in enumerate(((.0025, .0520), (depth-.056, depth-.0025))):
        K.cut(body, tilt(K.extrude(f'well_{i}', K.rounded_rect((.0018, y0), (split-.0022, y1), .008, 6), -.007, .05, white)))
    parts = [body]
    k = (width-split)/.0935                              # the key plate of `phone_base`, stretched to this one
    x0, x1 = split+.006, width-.008
    parts.append(tilt(K.fit_uv(K.extrude('plate', K.rounded_rect((x0, .004), (x1, depth-.018), .004, 4), -.0004, .0006, plate),
                               (x0, .004), (x1, depth-.018))))
    for i in range(12):
        x, y = x0+(.0215+(i % 3)*.0235)/.084*(x1-x0), .004+(.110-(i//3)*.020)/.190*(depth-.022)
        key = K.extrude(f'key_{i}', K.rounded_rect((x-.0088*k, y-.0062), (x+.0088*k, y+.0062), .0058, 6), .0004, .0016, white, .0003, 1)
        K.cut(key, K.extrude('in', K.rounded_rect((x-.0078*k, y-.0052), (x+.0078*k, y+.0052), .0049, 6), -.01, .01, white))
        parts.append(tilt(key))
    parts.append(tilt(K.box('badge', (.095, depth-.0125, -.002), (.130, depth-.0045, .0006), K.material('phone_badge', (.16, .02, .02), .3), .0004, 1)))
    return parts


@K.model
def blue_table(half=(.395, .550), bow=(.020, .030), height=.74):
    """Office table with a light blue top, all four sides slightly bowed, and white steel legs. The origin is in the middle of the top."""
    top, steel, (a, b) = K.material('blue_laminate', (.50, .70, .75), .42), K.material('table_steel', (.88, .89, .89), .4), half
    ring = [((a+bow[0]*(1-(y/b)**2))*(x/a), (b+bow[1]*(1-(x/a)**2))*(y/b)) for x, y in K.oval(0, 0, a, b, b, 14, 128)]
    parts = [K.extrude('top', ring, -.030, 0, top, .002, 2)]
    for i in (-1, 1):
        for j in (-1, 1):
            parts.append(K.box(f'leg_{i}_{j}', (i*(a-.07)-.02, j*(b-.08)-.02, -height), (i*(a-.07)+.02, j*(b-.08)+.02, -.0302), steel, .003, 2))
    return parts


@K.model
def slim_handset(length=.1985, wide=.0548, high=.038, back=3., rgb=(.90, .90, .885)):
    """White telephone handset, its two cups down, its back rounded across (the larger `back`, the squarer). The origin is under the near end in the plane of the cups' rims; it reaches to +y. The grip between the cups is hollow below."""
    white, l = K.material('hotel_white', rgb, .38), length
    lo = [(0, .009), (.004, .002), (.008, 0), (.036, 0), (.043, .003), (.054, .0135), (.062, .0160)]
    hi = [(0, .7), (.004, .82), (.012, .90), (.030, .955), (.055, .985), (.090, 1.)]
    fat = [(0, .80), (.003, .89), (.009, .955), (.020, .985), (.040, 1.), (.090, 1.)]
    ys = np.unique(np.round(np.r_[0, .0015, .003, .006, .009, .013, .018, np.arange(.024, l/2, .006), l/2], 5))
    ys = np.unique(np.round(np.r_[ys, l-ys], 5))
    f = lambda t, y: float(np.interp(min(y, l-y), *zip(*t)))
    loops = []
    for y in ys:
        a, b, w = f(lo, y), high*f(hi, y), wide/2*f(fat, y)
        m = (a+b)/2
        loop = []
        for k in range(48):
            c, s = cos(2*pi*(k+.5)/48), sin(2*pi*(k+.5)/48)
            p = back if s > 0 else 7.
            r = (abs(c)**p+abs(s)**p)**(-1/p)
            loop.append((w*r*c, float(y), m+(b-a)/2*r*s))
        loops.append(loop)
    ob = K.loft('handset', loops, white)
    return [K.join(ob, K.move(K.revolve('strain', [(0, -.002), (.0050, -.002), (.0042, .010), (0, .010)], white, 20), (0, 0, .016), (90, 0, 0))) or ob]


@K.model
def drink_carton(size=(.042, .060, .105), rgb=(.05, .42, .36)):
    """Small green drink carton with a slanted top and a green cap; the origin is under its middle."""
    (w, d, h), green = size, K.material('carton_green', rgb, .4)
    body = K.extrude('carton', [(-d/2, 0), (d/2, 0), (d/2, h), (-d/2, h-.022)], -w/2, w/2, green, .0015, 2, axes='yzx')
    K.paint(body, K.material('carton_side', (.80, .84, .80), .45), lambda c, n: n.x < -.9 or n.z > .5)
    cap = K.move(K.revolve('carton_cap', [(0, 0), (.011, 0), (.011, .013), (.010, .014), (0, .014)], green, 32), (0, 0, h-.0105), (20, 0, 0))
    return [body, cap]


FRONT, WELL = .034, (.16, .046)                          # the fittings stand this far behind the front edge; where the hose hangs in the tub's hollow front


@K.model
def shower_tub(left=.53, right=.82, width=.65, height=.60, fittings=(.098, .192, .288, .380), turn=0., hole=.0100, knobs=(.062, .062, .052), spout=(1., 0.)):
    """White freestanding tub with a straight front, seen in three recordings. Along its front rim, from the left: the black socket of the hand shower, a gooseneck spout
    (turned by `turn` degrees, 0 = straight in), two knobs, a lever. z = 0 is the rim, the origin the middle of the socket, +x along the rim, +y into the tub.
    The front is hollow, so that the shower's hose can hang in it; the socket is open downwards, `hole` is its radius.
    `knobs`: their heights; `spout`: the gooseneck reaches so many times as far, and is so much taller."""
    white, black = K.material('sanitary_tub', (.90, .92, .92), .10), K.material('tap_matt', (.026, .027, .030), .42)
    steel, dark = K.material('drain_chrome', (.75, .76, .77), .15, 1.), K.material('hollow_dark', (.03, .03, .03), .9)

    def loop(z, l, r, f, b, q=0., big=0.):
        x0, x1, y0, y1, out = -left+l, right-r, -FRONT+f, width-FRONT-b, []
        for cx, cy, a, c, t in ((x0, y0, .030+q, .030+q, 180), (x1, y0, .030+q, .030+q, 270), (x1, y1, .30-big, .24-big, 0), (x0, y1, .070+q, .070+q, 90)):
            mx, my = cx+(a if cx == x0 else -a), cy+(c if cy == y0 else -c)
            out += [(mx+a*cos(radians(t+90*i/14)), my+c*sin(radians(t+90*i/14)), z) for i in range(15)]
        return out
    same = lambda z, d, q=0.: loop(z, d, d, d*.4, d, q)
    body = K.loft('tub',
                  [same(-height, .050), same(-height+.004, .046), same(-.060, .006), same(-.030, .001), same(-.008, 0), same(-.002, .002), same(0, .006)],
                  white)
    ins = lambda z, d, q=0.: loop(z, .050+d*1.6, .050+d*1.2, .074+d*.55, .040+d*.7, .05+q, d*.9)
    K.cut(body, K.loft('bowl', [ins(-.440, .150, .06), ins(-.437, .125, .05), ins(-.420, .105, .04), ins(-.360, .090, .03),
                                ins(-.080, .012), ins(-.016, 0), ins(-.004, -.004), ins(.001, -.012)], white))
    K.cut(body, K.box('hollow', (-.10, -FRONT+.022, -height+.03), (.26, -FRONT+.066, -.012), dark))
    K.cut(body, K.move(K.revolve('bore', [(0, -.03), (hole+.004, -.03), (hole+.004, .02), (0, .02)], dark, 32), (0, 0, 0)))
    for i, x in enumerate((.100, .285)):                 # two oval openings in the front, below the spout and the knobs
        K.cut(body, K.extrude(f'opening_{i}',
                              [(x+.046*cos(t), -.125+.020*sin(t)) for t in np.linspace(0, 2*pi, 40, endpoint=False)], -.06,
                              -FRONT+.0225, dark, axes='xzy'))
    parts = [body, K.move(K.revolve('tub_drain', [(0, 0), (.030, 0), (.034, .002), (.030, .004), (.012, .003), (0, .003)], steel, 40), (.15, .27, -.4398))]
    parts.append(K.revolve('socket', [(hole, -.011), (hole+.0035, -.011), (hole+.0035, .0002), (.0190, .0002),
            (.0190, .0045), (.0175, .0060), (hole+.0008, .0060), (hole, .0052)], black, 48))
    foot = lambda x, r: K.move(K.revolve('foot', [(0, .0002), (r, .0002), (r, .006), (r-.003, .009), (0, .009)], black, 36), (x, 0, 0))
    f, k1, k2, k3 = fittings
    for i, (x, h, r) in enumerate(((k1, knobs[0], .0165), (k2, knobs[1], .0165), (k3, knobs[2], .0150))):
        parts += [K.join(K.move(K.revolve(f'knob_{i}', [(0, .005), (r, .005), (r, h-.002), (r-.002, h), (0, h)], black, 36), (x, 0, 0)), foot(x, .022))]
        parts.append(K.box(f'pin_{i}', (x-.003, -r-.014, h-.018), (x+.003, -r-.0002, h-.012), black, .002, 2))
    a = radians(90-turn)
    path = [(0, .008), (0, .10), (.003, .150), (.022, .198), (.065, .226), (.112, .218), (.143, .184), (.150, .156)]
    path = [(u*spout[0], z+(z > .05)*spout[1]) for u, z in path]
    parts.append(K.join(K.sweep('gooseneck', K.smooth([(f+u*cos(a), u*sin(a), z) for u, z in path], 6), K.circle(.0120, 18), black, (-sin(a), cos(a), 0)),
                        foot(f, .025)))
    return parts


def _nozzles(path, nx=5, ny=13):
    """Grey rubber strip with rows of nozzles."""
    from PIL import Image, ImageDraw, ImageFilter
    w, h = 240, 1040
    im = Image.new('RGB', (w, h), (92, 98, 98))
    d = ImageDraw.Draw(im)
    for j in range(ny):
        for i in range(nx):
            x, y = (i+.5+.25*(-1)**j)*w/(nx+.2), (j+.5)*h/ny
            for r, dx, c in ((19, 3, (58, 62, 62)), (16, 0, (150, 157, 156)), (6, 0, (62, 66, 66))):
                d.ellipse((x-r+dx, y-r+dx, x+r+dx, y+r+dx), fill=c)
    im.filter(ImageFilter.GaussianBlur(1.2)).save(path)
    return path
