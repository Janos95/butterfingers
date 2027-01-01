"""The store-room door of the glove recordings turn_the_storeroom_door_key: a white door in a white casing, a long steel plate with a lever handle, and below the lever a lock with its key in it.

All places are measured in the wrist video of hifi4_turn_the_storeroom_door_key__0325_942: one fit of camera, door and lock over 19 frames, 1 to 4 px, that is 1 to 4 mm at the lock and 1 to 2 cm at the door's top."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K

M = K.material
CJK = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'


def _notice(path):
    """The paper on the door: two lines in dark red, 30 x 22 cm."""
    im = Image.new('RGB', (1200, 880), (214, 226, 228))
    d = ImageDraw.Draw(im)
    for y, line in ((330, '库房重地'), (610, '非请勿入')):
        d.text((560, y), line, fill=(150, 52, 66), font=ImageFont.truetype(CJK, 190), anchor='mm')
    im.save(path)
    return path


def _sign(path):
    """The plate above it: grey green, a slanted edge, dark blue."""
    im = Image.new('RGB', (1128, 448), (30, 44, 138))
    d = ImageDraw.Draw(im)
    d.polygon([(0, 0), (385, 0), (215, 448), (0, 448)], fill=(112, 134, 118))
    d.ellipse([420, 60, 450, 90], fill=(150, 160, 190))
    d.ellipse([1040, 330, 1070, 360], fill=(150, 160, 190))
    d.text((1056, 150), 'store', fill=(200, 208, 226), font=ImageFont.load_default(46), anchor='mm')
    im.save(path)
    return path


def _key(steel, w=.0110, w0=.0105, neck=.0045, t=.00125, face=-.0135, shoulder=-.029, end=-.0665):
    """The key and the plug it sticks in, one closed piece, flat in x and y. Points every 4 mm where the jaws hold it."""
    ys = [(-.0118, neck), (-.0180, neck), (-.0240, neck), (-.0270, neck+.0008), (-.0282, w0-.0022), (shoulder, w0-.0006)]
    n = 9
    ys += [(shoulder-.0010+(end+.0022-shoulder+.0010)*k/n, w0+(w-w0)*k/n) for k in range(n+1)]
    ys += [(end+.0006, w-.0010), (end, w-.0026)]
    rings = []
    for y, h in ys:
        xs = np.linspace(-h, h, 7)
        rings.append([(-h-.0000, y, t-.0004)]+[(x*(1-.0004/h), y, t) for x in xs]+[(h, y, t-.0004),
                (h, y, -t+.0004)]+[(x*(1-.0004/h), y, -t) for x in xs[::-1]]+[(-h, y, -t+.0004)])
    key = K.loft('key', rings, steel)
    key = K.cut(key, K.box('slot', (-.0085, end+.0035, -.01), (.0010, end+.0063, .01), steel))
    plug = K.move(K.revolve('plug', [(0, .0020), (.0066, .0020), (.0066, .0131), (.0061, .0136), (0, .0136)], M('store_brass', (.60, .57, .48), .3, .9), 40),
                  rot=(90, 0, 0))
    return K.join(key, plug)


@K.model
def store_room_door(start=5., turn=180., low=-.990, high=1.65, left=-2.2, right=2.33):
    """Origin: the key's axis on the face of the door; x to the right as seen by who faces it, y into the wall, z up; the floor is at `low`. `key` lies flat, its right side `start` degrees down, and turns
    counterclockwise by up to `turn` degrees. `lever` can be pressed down and springs back; door and lock are shut and stay shut."""
    white, trim, wall = M('store_door', (.76, .83, .785), .30), M('store_trim', (.86, .89, .87), .35), M('store_wall', (.80, .84, .845), .8)
    dark, steel, mirror = M('store_gap', (.05, .055, .05), .7), M('store_steel', (.55, .54, .49), .28, .9), M('store_polished', (.50, .49, .44), .16, .95)
    B = lambda n, lo, hi, m, r=0., s=2: K.box(n, lo, hi, m, r, s)
    xl, xr, top = -.0885, .7985, 1.0475
    # the leaf in four strips with 3 mm grooves between them
    cuts = [xl, .481, .561, .638, xr]
    parts = [B('leaf', (xl, .0032, low+.008), (xr, .045, top), white)]
    parts += [B(f'strip_{i}', (a+(.0015 if i else 0), 0, low+.008), (b-(.0015 if i < 3 else 0), .0030, top),
                white) for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]
    parts += [B('behind', (xl-.02, .0455, low), (xr+.02, .060, top+.02), dark)]
    # casing: three steps, as wide as in the video (14 cm)
    for name, a, b, out in (('a', .0020, .0300, -.0080), ('b', .0302, .0500, -.0150), ('c', .0502, .1180, -.0190), ('d', .1182, .1420, -.0270)):
        parts += [B(f'case_{name}_l', (xl-b, out, low), (xl-a, .0600, top+a-.0002), trim, .002),
                  B(f'case_{name}_r', (xr+a, out, low), (xr+b, .0600, top+a-.0002), trim, .002),
                  B(f'case_{name}_t', (xl-b, out, top+a), (xr+b, .0600, top+b), trim, .002)]
    w = .1424
    parts += [B('wall_left', (left, 0, low), (xl-w, .10, high), wall),
              B('wall_right', (xr+w, 0, low), (right, .10, high), wall),
              B('wall_top', (xl-w+.0002, 0, top+w), (xr+w-.0002, .10, high), wall)]
    # two thermostats on the wall, sign and paper on the door
    for i, x in enumerate((-.4375, -.3275)):
        parts += [B(f'thermostat_{i}', (x-.046, -.0125, .474), (x+.046, -.0003, .566), M('store_plastic', (.86, .88, .86), .4), .003),
                  B(f'screen_{i}', (x-.034, -.0140, .512), (x+.034, -.0127, .558), M('store_screen', (.10, .15, .13), .25), .0005)]
    sign = B('sign', (.047, -.0100, .774), (.3285, -.0003, .886), M('store_sign', rough=.3, image=_sign(K.TEX/'store_sign.png')))
    paper = B('notice', (.065, -.0013, .462), (.365, -.0002, .682), M('store_notice', rough=.8, image=_notice(K.TEX/'store_notice.png')))
    parts += [K.fit_uv(sign, (.047, .774), (.3285, .886), (0, 2)), K.fit_uv(paper, (.065, .462), (.365, .682), (0, 2))]
    # the lock's plate: a dark gasket, the plate with sloping sides and rounded ends, the raised boss under the lever
    z0, z1 = -.1390, .1950
    parts += [B('gasket', (-.0342, -.0020, z0-.0004), (.0342, -.0002, z1+.0004), dark)]
    prof = [(-.0022, z0), (-.0060, z0+.0006), (-.0092, z0+.0026), (-.0112, z0+.0056), (-.0120, z0+.0100)]
    prof = prof+[(y, z1-(z-z0)) for y, z in prof[::-1]]
    plate = K.loft('plate', [[(s*(.0338-.0030*max(0, (-y-.0022))/.0098) if s else 0., y, z) for y, z in prof] for s in (-1, 1)], steel)
    # the lock's hole goes through the plate from the front: round for the plug, a web below
    oval = lambda r, zb, n=20: [(r*cos(pi*k/n), r*sin(pi*k/n)) for k in range(n+1)]+[(r*cos(pi+pi*k/n), zb+r*sin(pi+pi*k/n)) for k in range(n+1)]
    pocket = K.extrude('pocket', oval(.0098, -.0150), -.02, -.0024, steel, axes='xzy')
    plate = K.cut(plate, pocket)
    rim = K.cut(K.extrude('rim', oval(.0110, -.0150), -.0131, -.0121, mirror, axes='xzy'),
                K.extrude('rim_in', oval(.0096, -.0150), -.02, 0., mirror, axes='xzy'))
    body = K.cut(K.extrude('cylinder', oval(.0094, -.0150), -.0122, -.0026, mirror, axes='xzy'),
                 K.move(K.revolve('bore', [(0, .0010), (.0069, .0010), (.0069, .03), (0, .03)], mirror, 40), rot=(90, 0, 0)))
    parts += [plate, rim, body, B('boss', (-.0305, -.0165, .0412), (.0305, -.0122, .0915), steel, .0006, 2)]
    # the lever: a round neck, a flat bar with a ridge along its front, cut off at a slant where it begins
    z, up = .0662, .0032                                                    # the bar lies 3 mm above the middle of its neck
    neck = K.move(K.revolve('lever', [(0, .0168), (.0125, .0168), (.0125, .0195), (.0095, .0215), (.0090, .0470), (0, .0470)], mirror, 30),
                  (0, 0, 0), (90, 0, 0))
    bar = [(-.0110, -.0480, .0080), (-.0060, -.0535, .0100), (.0060, -.0570, .0106), (.0300, -.0595, .0108),
           (.0600, -.0625, .0110), (.0900, -.0655, .0110), (.1130, -.0675, .0100), (.1230, -.0680, .0040)]
    rings = [[(x, y+.0140-.0045*(x < -.0055), up-h+.0015), (x, y+.0140-.0045*(x < -.0055), up+h-.0015), (x, y+.0095, up+h),
              (x, y+.0045, up+h), (x, y, up+.0010), (x, y, up-.0010), (x, y+.0045, up-h),
              (x, y+.0095, up-h)] for x, y, h in bar]
    lever = K.join(neck, K.loft('lever_bar', rings, mirror))
    lever.name = 'lever'
    key = _key(steel)
    key.name = 'key'
    K.move(key, rot=(0, start, 0))
    joints = dict(key=K.hinged(key, (0, 0, 0), (0., radians(turn)), axis=(0., -1., 0.)),
                  lever=K.hinged(lever, (0, 0, z), (radians(-42), 0.), axis=(0., -1., 0.)))
    return parts+[key, lever], joints
