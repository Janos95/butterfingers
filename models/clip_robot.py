"""Snap-together robot of white balls (scene robot_arm_snapped): joint, limb, head, base. Lengths in metres. Every part stands on its lower face, z = 0, the plug below it; its upper face has the socket.
Plug and socket: a core of 17 mm in a hole of 22.4 mm, four ribs 5.8 mm wide in four slots of 7.4 mm, 6.6 mm deep, so four turns fit. Two opposite ribs carry a sprung catch that stands out 1.15 mm and hooks under
a lip 3.2 mm below the socket's face; pressed in by half a millimetre from there on, the last .45 mm go by themselves. Local +x: the side connector of a joint, the black slot of the limb, the screen of the head."""
from math import cos, sin

import numpy as np

from models import kit as K


def white():
    return K.material('pipette_clic_white', (.90, .90, .92), .35)


def dark():
    return K.material('pipette_clic_dark', (.05, .05, .06), .45)


def turned(ob, a):
    return K.move(ob, rot=(0, 0, a))


def plug():
    """Core, ribs, and the two catches (slides `left`, `right` along x)."""
    w, d = white(), dark()
    parts = [K.revolve('core', [(0, -.0066), (.0080, -.0066), (.0086, -.0060), (.0086, .0010), (0, .0010)], w, 16)]
    for k in range(4):
        loop = lambda z, x1, y: [(.0070, -y, z), (x1, -y, z), (x1, y, z), (.0070, y, z)]
        rib = K.loft(f'rib{k}', [loop(-.0066, .0124, .0019), loop(-.0056, .0133, .0029), loop(.0005, .0133, .0029)], w)
        if k % 2 == 0:
            K.cut(rib, K.box('room', (.0095, -.0021, -.00525), (.0150, .0021, -.00255), w))
        parts.append(turned(rib, 90*k))
    for k, name in enumerate(('right', 'left')):
        c = K.extrude(name,
                      [(.0104, -.00505), (.01375, -.00505), (.01465, -.00415), (.01465, -.00365), (.01375, -.00275), (.0104, -.00275)],
                      -.0019, .0019, d, axes='xzy')
        parts.append(turned(c, 180*k))
    lim = dict(joint='slide', limits=[-.0014, 0.], q0=0.)
    return parts, dict(right=dict(axis=[1., 0., 0.], **lim), left=dict(axis=[-1., 0., 0.], **lim))


def socket(ob, top):
    """Cuts the hole, four slots and the grooves behind their lips into the upper face, `top` high."""
    d = dark()
    K.cut(ob, K.move(K.revolve('hole', [(0, -.0088), (.0112, -.0088), (.0112, -.0006), (.0120, .0002), (.0120, .0020), (0, .0020)], d, 20), (0, 0, top)))
    for k in range(4):
        loop = lambda z, x1, y: [(.0050, -y, z), (x1, -y, z), (x1, y, z), (.0050, y, z)]
        K.cut(ob, K.move(turned(K.loft('slot',
                                       [loop(-.0087, .01405, .00370), loop(-.0006, .01405, .00370), loop(.0004, .0151, .00475), loop(.0030, .0151, .00475)],
                                       d), 90*k), (0, 0, top)))
        K.cut(ob, K.move(turned(K.box('groove', (.0120, -.0034, -.0065), (.0155, .0034, -.0032), d), 90*k), (0, 0, top)))
    return ob


JOINT, LIMB, R = .0394, .130, .026


@K.model
def robot_joint():
    """White ball, 52 mm, flat below and above: 39.4 mm from face to face. A third, closed connector at the side (+x)."""
    w, d, m = white(), dark(), JOINT/2
    a0 = np.arcsin(m/R)
    ball = K.revolve('ball', [(0, 0), (.0155, 0)]+[(R*cos(a), m+R*sin(a)) for a in np.linspace(-a0+.02, a0, 17)]+[(0, JOINT)], w, 56)
    socket(ball, JOINT)
    K.cut(ball, K.box('flat', (.0225, -.03, -.01), (.04, .03, .06), d))
    parts = [ball]
    for k in range(4):
        a = np.radians(np.linspace(90*k+14, 90*k+76, 8))
        arc = [(.0112*cos(x), .0112*sin(x)) for x in a]+[(.0082*cos(x), .0082*sin(x)) for x in a[::-1]]
        parts.append(K.move(K.extrude(f'arc{k}', arc, -.0010, .0004, w), (.0225, 0, m), (0, 90, 0)))
    p, j = plug()
    return parts+p, j


@K.model
def robot_limb():
    """Long limb, 130 mm from face to face, 44 x 34 mm; a black slot runs along its narrow side (+x)."""
    w, d = white(), dark()
    full = np.array(K.rounded_rect((-.022, -.017), (.022, .017), .010, 6))
    ends = full/np.linalg.norm(full, axis=1)[:, None]*.017
    zs = [0, .002, .006, .011, .017]+[.017+.0060*i for i in range(1, 16)]+[.113, .119, .124, .128, .130]
    def loop(z):
        t = min(z, LIMB-z)/.017
        k = 1. if t >= 1 else (1-(1-t)**2)**.5
        return [(*(e+(f-e)*k), z) for e, f in zip(ends, full)]
    bar = K.loft('bar', [loop(z) for z in zs], w)
    socket(bar, LIMB)
    K.cut(bar, K.box('slot', (.0212, -.0030, .024), (.03, .0030, .106), d, 0))
    p, j = plug()
    return [bar]+p, j


@K.model
def robot_head():
    """Head: white bowl below, a red line, olive grey above, 108 mm high; the round black screen in its white frame looks to +x."""
    w, d = white(), dark()
    red, grey = K.material('pipette_clic_red', (.72, .10, .10), .4), K.material('pipette_clic_grey', (.47, .47, .42), .5)
    a0 = np.arcsin(JOINT/2/R)
    low = [(R*cos(a), JOINT/2+R*sin(a)) for a in np.linspace(-a0+.02, 0, 9)]
    parts = [K.revolve('bowl', [(0, 0), (.0155, 0)]+low+[(R, .026), (0, .026)], w, 56),
             K.revolve('line', [(0, .02595), (.0261, .02595), (.0261, .0275), (0, .0275)], red, 56)]
    side = [(R, z) for z in np.arange(.02745, .0830, .0055)]
    parts.append(K.revolve('shell', [(0, .02745)]+side+[(R*cos(a), .082+R*sin(a)) for a in np.radians(np.arange(6, 90, 7))]+[(0, .108)], grey, 56))
    parts.append(K.move(K.revolve('frame', [(0, .010), (.0215, .010), (.0265, .024), (.0265, .0325), (.0255, .0335), (0, .0335)], w, 48),
                        (0, 0, .060), (0, 90, 0)))
    parts.append(K.move(K.revolve('screen', [(0, .0300), (.0240, .0300), (.0240, .0339), (0, .0339)], d, 48), (0, 0, .060), (0, 90, 0)))
    p, j = plug()
    return parts+p, j


@K.model
def robot_base():
    """Round white foot, 62 mm wide and 35 mm high, stuck to the table; a red mark on its side at -y."""
    foot = K.revolve('foot', [(0, 0), (.0300, 0), (.0310, .001), (.0310, .026), (.0300, .029), (.0190, .035), (0, .035)], white(), 64)
    socket(foot, .035)
    return [foot, K.box('mark', (-.004, -.0317, .004), (.004, -.026, .0275), K.material('pipette_clic_mark', (.85, .05, .04), .5))]


@K.model
def robot_desk():
    """Table of dark glass, an orange booklet, the white lid of the box with its black foam, a grey wall, light."""
    glass, foam = K.material('pipette_clic_glass', (.13, .16, .18), .12), K.material('pipette_clic_foam', (.045, .045, .05), .9)
    lid = K.box('lid', (-.16, .30, 0), (.20, .56, .030), K.material('pipette_clic_card', (.86, .86, .87), .6), .003)
    K.cut(lid, K.box('in', (-.145, .315, .018), (.185, .545, .05), foam))
    return [K.box('top', (-.75, -.65, -.03), (.75, .75, 0), glass, .004), lid,
            K.box('booklet', (.26, -.12, 0), (.40, .09, .003), K.material('pipette_clic_orange', (.93, .50, .08), .5), .001),
            K.box('wall', (-1.4, .95, -.75), (1.4, .98, 1.6), K.material('pipette_clic_wall', (.40, .41, .43), .8)),
            K.box('light', (-.55, -.45, 1.45), (.55, .40, 1.46), K.material('pipette_clic_light', (1, 1, 1), emit=15))]
