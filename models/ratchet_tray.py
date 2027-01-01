"""Ratchet tray."""
import numpy as np
from PIL import Image

from models import kit as K


def _specks(path, rgb, spread=16, n=512, seed=1, grain=1):
    rng = np.random.default_rng(seed)
    a = np.repeat(np.repeat(rng.normal(size=(n//grain, n//grain, 1)), grain, 0), grain, 1)[:n, :n]
    Image.fromarray(np.clip(np.array(rgb)+spread*a, 0, 255).astype(np.uint8)).save(path)
    return path


def _ribs(path, dark=(22, 23, 25), light=(62, 65, 70), n=512, k=32):
    y, x = np.mgrid[:n, :n]
    a = (((x+y)*k/n) % 1 < .3) | (((x-y)*k/n) % 1 < .3)
    Image.fromarray(np.where(a[..., None], light, dark).astype(np.uint8)).save(path)
    return path


# --- tool trolley with foam (HoloAssist R061-15July-ATV, 142.6 s). World: x along the trolley's front, y to the back, z = 0 the rubber mat under the foam; origin at the middle of the ratchet cut-out's right end.
FOAM = .0145                                             # thickness; the cut-outs go right through
WIDE, NARROW = (.130, .050), (.226, .0170)               # the ratchet's cut-out: wide part (length, width), and the slot for the handle (length of all, width)
UPPER = .0935, .0410, .0125                              # the similar one behind it: how far behind, width of its wide part, of its slot
NECK, TAIL, HEAD = .0100, .0120, .034                    # widths of the ratchet
LONG, THICK = .183, .014


def _pocket(name, wide, slot, y, x=0., mat=None):
    (a, w), (l, s) = wide, slot
    o = [(x, y-w/2), (x, y+w/2), (x-a, y+w/2), (x-a, y+s/2), (x-l, y+s/2), (x-l, y-s/2), (x-a, y-s/2), (x-a, y-w/2)]
    return K.extrude(name, o[::-1], -.01, .06, mat)


@K.model
def ratchet_foam(lo=(-.60, -.068), hi=(.050, .450)):
    """Grey-brown foam sheet on the trolley, with the cut-outs of the ratchets, the flash light, the driver, wrenches, pliers and sockets."""
    mat = K.material('ratchet_foam', rough=.95, image=_specks(K.TEX/'ratchet_foam.png', (128, 119, 98), 13))
    foam = K.extrude('foam', K.subdivide([(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])], .12), 0, FOAM, mat)
    cut = lambda n, *o: K.cut(foam, K.extrude(n, list(o), -.01, .06, mat))
    K.cut(foam, _pocket('a', WIDE, NARROW, 0, mat=mat))
    K.cut(foam, _pocket('b', (.127, UPPER[1]), (.224, UPPER[2]), UPPER[0], mat=mat))
    rect = lambda n, x0, x1, y0, y1: cut(n, (x0, y0), (x1, y0), (x1, y1), (x0, y1))
    rect('light', -.422, -.297, -.002, .062)
    rect('driver', -.237, -.080, .170, .225)
    rect('bit', -.0801, -.003, .184, .208)
    for k, (y, l) in enumerate(((.135, .20), (.215, .175), (.265, .15), (.315, .135))):
        x1 = -.330
        rect(f'w{k}', x1-l, x1, y-.0065, y+.0065)
        rect(f'wa{k}', x1-.032, x1+.001, y-.014, y+.014)
        rect(f'wb{k}', x1-l-.001, x1-l+.028, y-.013, y+.013)
    rect('sock1', -.040, .008, .375, .398)
    rect('sock2', -.030, .000, .320, .335)
    return [K.box_uv(foam, .12)]


@K.model
def red_trolley(lo=(-.63, -.084), hi=(.125, .465), height=.86):
    """Red tool trolley with drawers, a rim round its top and a dark rubber mat on it. z = 0 is the mat."""
    red, steel = K.material('printer_red', (.62, .035, .045), .28), K.material('printer_alu', (.78, .79, .80), .3, .6)
    dark = K.material('printer_black', (.03, .03, .032), .5)
    body = K.box('trolley', (lo[0], lo[1], -height+.13), (hi[0], hi[1], -.003), red, .006, 2)
    parts = [body]
    for n, a, b in (('front', (lo[0], lo[1], -.0031), (hi[0], lo[1]+.012, .009)), ('back', (lo[0], hi[1]-.010, -.0031), (hi[0], hi[1], .012)),
                    ('left', (lo[0], lo[1]+.0121, -.0031), (lo[0]+.010, hi[1]-.0101, .012)),
                    ('right', (hi[0]-.010, lo[1]+.0121, -.0031), (hi[0], hi[1]-.0101, .012))):
        parts.append(K.box('rim_'+n, a, b, red, .002, 2))
    parts.append(K.box_uv(K.box('rubber', (lo[0]+.0102, lo[1]+.0122, -.0030), (hi[0]-.0102, hi[1]-.0102, 0),
                                K.material('printer_ribs', rough=.7, image=_ribs(K.TEX/'printer_ribs.png'))), .10))
    for k in range(5):
        z = -.075-k*.115
        parts.append(K.box(f'drawer_{k}', (lo[0]+.03, lo[1]-.008, z-.05), (hi[0]-.05, lo[1]-.0001, z+.040), red, .003, 2))
        parts.append(K.box(f'grip_{k}', (lo[0]+.03, lo[1]-.018, z+.022), (hi[0]-.05, lo[1]-.0081, z+.040), steel, .003, 2))
    bar = K.sweep('bar', [(hi[0]+.001, lo[1]+.05, -.05), (hi[0]+.05, lo[1]+.06, -.03), (hi[0]+.055, lo[1]+.10, -.02),
                          (hi[0]+.055, hi[1]-.10, -.02), (hi[0]+.05, hi[1]-.06, -.03),
                          (hi[0]+.001, hi[1]-.05, -.05)], K.circle(.011, 12), red, up=(0, 0, 1))
    parts.append(bar)
    for i, (x, y) in enumerate(((lo[0]+.07, lo[1]+.07), (hi[0]-.07, lo[1]+.07), (lo[0]+.07, hi[1]-.07), (hi[0]-.07, hi[1]-.07))):
        parts.append(K.box(f'wheel_{i}', (x-.02, y-.05, -height), (x+.02, y+.05, -height+.129), dark, .01, 2))
    return parts


@K.model
def ratchet(long=LONG, thick=THICK, socket=(.0090, .030)):
    """Polished 3/8 inch ratchet with a socket on it, lying on its back: z = 0 is the flat of the head, the socket points up. The tip of the head at x = 0, the handle towards -x."""
    chrome, dark = K.material('printer_chrome', (.80, .81, .83), .16, .95), K.material('printer_plate', (.12, .125, .13), .3, .6)
    w = HEAD/2
    o = [(-w+w*np.cos(a), w*np.sin(a)) for a in np.linspace(-np.pi/2, np.pi/2, 17)]
    side = [(-.024, w), (-.032, w*.93), (-.040, w*.76), (-.048, w*.53), (-.056, NECK/2+.0004), (-.060, NECK/2)]
    head = K.extrude('ratchet', [(float(x), float(y)) for x, y in o+side+[(x, -y) for x, y in side[::-1]]], 0, thick, chrome, .0025, 3)
    loops = []
    for x in [-.0585]+list(np.arange(-.065, -long+.0061, -.005))+[-long+.006, -long+.0025, -long+.0006, -long]:
        s = np.clip((-x-.095)/.040, 0, 1)
        s = s*s*(3-2*s)
        a, b = (NECK+(TAIL-NECK)*s)/2, (.0090+(.0110-.0090)*s)/2
        e = np.sqrt(max(.02, 1-max(0, (-x-long+.006)/.006)**2))
        a, b = a*e, b*e
        loops.append([(float(x), y, thick/2+z) for y, z in ((a*abs(np.cos(t))**.75*np.sign(np.cos(t)),
                b*abs(np.sin(t))**.75*np.sign(np.sin(t))) for t in np.arange(16)*np.pi/8+.0001)])
    body = K.join(head, K.loft('handle', loops, chrome))
    r, h = socket
    sock = K.revolve('socket', [(0, thick-.001), (r-.001, thick-.001), (r-.0010, thick+.004), (r, thick+.0045),
                                (r, thick+.013), (r, thick+h-.001), (r-.001, thick+h), (r-.0022, thick+h),
                                (r-.0022, thick+h-.012), (0, thick+h-.012)], chrome, 24)
    K.join(body, K.move(sock, (-.021, 0, 0)))
    K.paint(body, dark, lambda c, n: n[2] > .9 and abs(c[2]-thick) < 1e-4 and -.040 < c[0] < -.007)
    return [body]


@K.model
def red_driver():
    """Red and black impact driver lying on its side, bit towards +x. Origin on the foam under the middle of its body."""
    red, black = K.material('printer_drv_red', (.75, .05, .05), .4), K.material('printer_drv_black', (.035, .035, .04), .5)
    grey = K.material('printer_drv_grey', (.62, .62, .61), .35, .3)
    turn = lambda ob, x: K.move(ob, (x, 0, .034), (0, 90, 0))
    parts = [turn(K.revolve('driver', [(0, 0), (.024, 0), (.030, .006), (.032, .02), (.032, .085), (.030, .088), (0, .088)], black, 32), -.085),
             turn(K.revolve('nose', [(0, 0), (.0305, 0), (.027, .020), (.018, .042), (.012, .046), (0, .046)], grey, 32), .0032),
             turn(K.revolve('chuck', [(0, 0), (.010, 0), (.010, .014), (.0045, .0145), (.0045, .055), (0, .055)], black, 20), .0494)]
    for i, (a, b) in enumerate(((-.078, -.045), (-.030, -.002))):
        parts.append(turn(K.revolve(f'band_{i}', [(.0321, 0), (.0327, 0), (.0327, b-a), (.0321, b-a)], red, 32), a))
    parts.append(K.box('handle', (-.060, .0335, .0167), (-.022, .125, .052), red, .012, 3))
    parts.append(K.box('battery', (-.090, .1252, .0167), (.020, .195, .080), black, .010, 3))
    return parts


@K.model
def flat_flashlight():
    """Flat black flash light."""
    black = K.material('printer_drv_black', (.035, .035, .04), .5)
    return [K.box('light', (-.052, -.018, 0), (.030, .018, .022), black, .008, 3), K.box('clip', (.0302, -.014, .002), (.052, .014, .018), black, .003, 2)]


@K.model
def wrench(long=.19, open_=.012):
    """Combination spanner lying flat, ring end towards -x. Origin under its middle."""
    chrome = K.material('printer_chrome', (.80, .81, .83), .16, .95)
    h, r = .005, open_
    w = K.box('wrench', (-long/2+r*.6, -.004, .0008), (long/2-r*.6, .004, h-.0008), chrome, .001, 2)
    K.join(w, K.revolve('ring', [(r*.62, 0), (r, 0), (r, h*1.2), (r*.62, h*1.2)], chrome,
                        32) if False else K.move(K.revolve('ring', [(r*.62, 0), (r, 0), (r, h*1.2), (r*.62, h*1.2)], chrome, 32),
                        (-long/2+r, 0, 0)))
    j = K.extrude('jaw', K.circle(r*1.05, 28), 0, h, chrome)
    K.cut(j, K.box('mouth', (0, -r*.5, -.01), (r*2, r*.5, .02), chrome))
    return [K.join(w, K.move(j, (long/2-r, 0, 0), (0, 0, 15)))]
