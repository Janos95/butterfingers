"""Washing machine door tasks (Midea 10 kg front loader, left/right hinge, wrapped washer, stairs)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.doors import _washer_panel


def _turned(name, profile, mat, at, n=64):
    return K.move(K.revolve(name, profile, mat, n), at, (90, 0, 0))


@K.model
def midea_washer(side='right', R=.245, zc=.480, q0=0., lip=None):
    """Dark Midea front loader, 595 x 540 x 850 mm; origin on the floor under the middle of its front, facing -y.
    Door radius R (default 245 mm, 490 mm outer diameter) with a beveled rim hinged on the right (side='right', axis +z)
    or left (side='left', axis -z) so positive angle opens."""
    grey = K.material('midea_body', (.125, .13, .137), .24, .15)
    gloss = K.material('midea_gloss', (.030, .032, .036), .07)
    chrome = K.material('midea_chrome', (.80, .81, .82), .16, 1.)
    steel = K.material('midea_drum', rough=.35, metal=.25, image=T.holes(K.TEX/'drum.png', (.74, .76, .77), 16, .20))
    rubber = K.material('midea_gasket', (.10, .105, .11), .6)
    W, D, H, hy = .2975, .540, .850, -.033
    sgn = 1. if side == 'right' else -1.
    hx = sgn * R
    body = K.extrude('washer_body', K.rounded_rect((-W, 0), (W, D), .012, 5), .018, H, grey, .005, 3)
    K.cut(body, _turned('mouth', [(0, .02), (.176, .02), (.176, -.050), (.235, -.075), (.235, -.400), (0, -.400)], steel, (0, 0, zc)))
    K.cut(body, K.box('groove', (-W-.01, -.02, H-.1235), (W+.01, .0025, H-.1210), rubber))
    K.box_uv(body, .20)
    parts = [body]
    panel = K.box('washer_panel', (-W+.001, -.0045, H-.1205), (W-.001, .002, H-.004), gloss, .0018, 2)
    K.paint(panel, K.material('midea_print', rough=.07, image=_washer_panel(K.TEX/'washer_panel.jpg')), lambda c, n: n.y < -.9)
    K.fit_uv(panel, (-W, H-.1205), (W, H-.004), (0, 2))
    parts.append(panel)
    parts.append(K.box('drawer_pull', (-W+.004, -.0100, H-.1330), (-W+.170, -.0002, H-.1240), gloss, .003, 2))
    ribs = [(.0285+(.0008 if k % 2 else 0), a) for k, a in enumerate(np.linspace(0, 2*pi, 96, endpoint=False))]
    dial = K.extrude('dial', [(r*cos(a), r*sin(a)) for r, a in ribs], .0002, .0240, chrome, .0008, 1)
    parts.append(K.move(dial, (.205, -.0045, H-.062), (90, 0, 0)))
    parts.append(K.box('washer_label', (.232, -.0006, H-.180), (.272, .001, H-.140), K.material('midea_paper', (.86, .86, .84), .6), .0002, 1))
    fold = [(.1755, .003), (.1755, -.045), (.150, -.047), (.147, -.038), (.152, -.030), (.149, -.020), (.158, -.012), (.158, -.004), (.168, .004)]
    parts.append(_turned('bellows', fold, rubber, (0, 0, zc), 72))
    for k in range(3):
        a = 2*pi*k/3+.5
        fin = K.extrude('fin', [(-.034, .2350), (.034, .2350), (.016, .186), (-.016, .186)], -.385, -.095,
                        K.material('midea_fin', (.50, .52, .53), .35, .4), .008, 2)
        parts.append(K.move(K.move(fin, rot=(0, 0, a*180/pi)), (0, 0, zc), (90, 0, 0)))
        fin.name = f'paddle_{k}'
    for i, (x, y) in enumerate(((-W+.05, .05), (W-.05, .05), (-W+.05, D-.05), (W-.05, D-.05))):
        parts.append(K.move(K.revolve(f'foot_{i}', [(0, 0), (.022, 0), (.024, .003), (.024, .010), (.010, .012), (.010, .0178), (0, .0178)], rubber, 28),
                            (x, y, 0)))
    for i, s in enumerate((-1, 1)):
        parts.append(K.box(f'lug_{i}', (hx-.013, hy-.013, zc+s*.066-.014), (hx+.013, -.0002, zc+s*.066+.014), rubber, .003, 2))
    # Round door around its hinge: beveled outer lip with clear undercut behind it.
    c = (-hx, 0, 0)
    if lip is None:
        ring = [
            (0, -.082), (.080, -.080), (.120, -.068), (.140, -.045), (.146, -.027), (.186, -.0265),
            (.192, -.020), (.192, .007), (.205, .010), (R-.018, .012), (R-.003, .013), (R-.0005, .015),
            (R, .0185), (R, .0215), (R-.001, .024), (R-.004, .0255), (R-.018, .0275), (.205, .029),
            (.180, .0285), (.155, .0315), (.115, .0360), (.060, .0390), (0, .0400),
        ]
    else:
        a, b = lip                                       # thin beveled outer lip from depth a to b (e.g. .009 to .020)
        m = (a+b)/2
        ring = [
            (0, -.082), (.080, -.080), (.120, -.068), (.140, -.045), (.146, -.027), (.180, -.0265),
            (.185, -.020), (.185, a-.002), (.195, a), (R-.003, a+.0005), (R-.0005, a+.0025),
            (R, m-.0015), (R, m+.0015), (R-.001, b-.002), (R-.004, b-.0005), (.195, b),
            (.180, b+.004), (.155, .0300), (.115, .0350), (.060, .0385), (0, .0395),
        ]
    door = _turned('door', ring, gloss, c, 128)
    glass = K.material('midea_glass', (.045, .052, .058), .03)
    K.paint(door, glass, lambda f, n: (f.x+hx)**2+f.z**2 < .185**2 and f.y < -.024)
    K.paint(door, K.material('midea_bowl', (.20, .22, .23), .08), lambda f, n: (f.x+hx)**2+f.z**2 < .150**2 and f.y > .02)
    arm_x0, arm_x1 = (-.060, 0) if sgn > 0 else (0, .060)
    K.join(door, K.box('arm', (arm_x0, -.0110, -.0450), (arm_x1, .0110, .0450), rubber, .003, 2))
    K.join(door, K.revolve('pin', [(0, -.0515), (.0120, -.0515), (.0120, .0515), (0, .0515)], rubber, 32))
    return parts+[door], {'door': K.hinged(door, (hx, hy, zc), (0., 2.2), q0, axis=(0., 0., sgn))}


@K.model
def wrapped_washer():
    """Plastic-wrapped washing machine sitting beside the black washer under the wooden stairs, with a red-cap bottle on top."""
    wrap = K.material('plastic_wrap', (.68, .72, .73), .18, .05)
    dark = K.material('wrap_base', (.16, .17, .18), .45)
    bottle = K.material('pet_bottle', (.82, .86, .87), .08)
    red = K.material('bottle_red', (.76, .12, .12), .35)
    W, D, H = .30, .55, .85
    parts = [
        K.extrude('wrapped_base', K.rounded_rect((-W, 0), (W, D), .02, 5), 0., .06, dark, .005, 2),
        K.extrude('wrapped_body', K.rounded_rect((-W-.008, -.008), (W+.008, D+.008), .035, 6), .06, H, wrap, .018, 3),
    ]
    prof = [(0, 0), (.033, 0), (.035, .005), (.035, .155), (.028, .180), (.014, .195), (.014, .212), (0, .212)]
    b = K.move(K.revolve('top_bottle', prof, bottle, 32), (.04, .26, H+.0002))
    K.paint(b, red, lambda c, n: .07 < c.z-H < .125 or c.z-H > .195)
    parts.append(b)
    return parts


@K.model
def stairs_nook(x0=-2.6, x1=2.6, y0=-2.6, y1=1.4, h=3.0):
    """White hall with grey epoxy floor and a curved brown wooden staircase curving overhead behind the washing machines."""
    from models.doors import _epoxy
    from models.room import ceiling, lamps
    floor = K.material('nook_floor', rough=.22, image=_epoxy(K.TEX/'nook_epoxy.jpg', (.52, .56, .55)))
    paint = K.material('nook_wall', (.86, .88, .875), .85)
    wood = K.material('nook_wood', rough=.45, image=T.wood(K.TEX/'wood.jpg'))
    parts = [
        K.box_uv(K.box('floor', (x0-.2, y0-.2, -.1), (x1+.2, y1+.2, 0), floor), 1.5),
        K.box('wall_front', (x0, y0-.2, 0), (x1, y0, h), paint),
        K.box('wall_back', (x0, y1, 0), (x1, y1+.2, h), paint),
        K.box('wall_left', (x0-.2, y0, 0), (x0, y1, h), paint),
        K.box('wall_right', (x1, y0, 0), (x1+.2, y1, h), paint),
    ]
    # Curved wooden stair treads sweeping overhead behind/left of the machines (y > 0.65, z > 1.3)
    for k in range(10):
        ang = -0.35 + k * 0.14
        z = 1.25 + k * 0.16
        cx, cy = -0.8 + 0.9 * cos(ang), 0.75 + 0.65 * sin(ang)
        tread = K.box(f'tread_{k}', (-.45, -.14, -.025), (.45, .14, .025), wood, .004, 2)
        parts.append(K.move(tread, (cx, cy, z), (0, 0, np.degrees(ang) + 65)))
    parts.append(ceiling(x0, x1, y0, y1, h))
    return parts + lamps([(x0+(x1-x0)*u, y0+(y1-y0)*v) for u, v in ((.25, .30), (.65, .30), (.35, .75), (.70, .75))], h)
