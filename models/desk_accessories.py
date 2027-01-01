"""Things that only the test-only sims (held-out recordings) use."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


@K.model
def silver_mouse(width=.066, length=.112, height=.037):
    """Grey wireless office mouse, +y to the front, where a seam between the two keys runs back from the wheel. Origin on the table under its middle."""
    grey, dark = K.material('mouse_grey', (.40, .42, .42), .42, .15), K.material('mouse_dark', (.012, .013, .014), .35)
    mark = K.material('mouse_mark', (.72, .74, .74), .4)
    plan = np.array([(-56, 4), (-55, 11), (-52, 18), (-47, 24), (-40, 29), (-31, 32), (-21, 33), (0, 33), (20, 33),
                     (30, 32.8), (37, 31.4), (43, 28), (48, 23), (52, 17), (55, 10), (56, 4)], float)
    top = np.array([(-56, 13), (-52, 20), (-45, 27), (-34, 33.5), (-20, 36.6), (-8, 37), (8, 35.6), (22, 32.4), (36, 27.6),
                    (47, 22.5), (53, 18), (56, 13)], float)
    loops = []
    for y in np.concatenate([[-56, -55, -53.5, -52, -49.5, -47, -43.5, -40, -35.5, -31, -26], np.linspace(-21, 30, 18),
                             [33.5, 37, 40, 43, 45.5, 48, 50, 52, 53.5, 55, 56]]):
        w, h = np.interp(y, *plan.T)*width/66, np.interp(y, *top.T)*height/37
        z0 = .52*h
        round_ = lambda z: 1-(z-.0120)**2/.066/max(w, .020)       # sides as round as the mouse is wide: a jaw may lean a little without the grip changing
        side = [(round_(0)-.02, 0)]+[(round_(z0*k), z0*k) for k in (.06, .2, .36, .5, .64, .8, 1.)]
        dome = [(round_(z0)*cos(a)**.55, z0+(h-z0)*sin(a)**.95) for a in np.linspace(0, pi/2, 11)[1:-1]]
        right = [(w*a, .0008+b*(1 if h > .02 else .8)) for a, b in side+dome]
        lid = [(.0005, .0008+h), (0, .0008+h-(.0009 if y > 2 else 0)), (-.0005, .0008+h)]       # the seam is a groove down the middle
        loops.append([(x, y*length/112, z) for x, z in right+lid+[(-x, z) for x, z in right[::-1]]])
    body = K.loft('silver_mouse', loops, grey)
    K.paint(body, dark, lambda c, n: abs(c.x) < .0004 and c.y > .002 and c.z > .012)
    K.cut(body, K.box('slot', (-.0036, .0265, .015), (.0036, .0435, .06), dark, .001, 2))
    wheel = K.move(K.revolve('wheel', [(0, -.0026), (.0090, -.0026), (.0100, -.0016), (.0100, .0016), (.0090, .0026), (0, .0026)], dark, 40),
                   (0, .0350, .0195), (0, 90, 0))
    K.paint(body, mark, lambda c, n: np.hypot(c.x, c.y+.030) < .0048 and n.z > .8)
    feet = [K.box(f'foot_{i}', (-.012, y-.003, 0), (.012, y+.003, .0012), dark, .0003, 1) for i, y in enumerate((.038, -.040))]
    return [body, wheel, *feet]


@K.model
def column_lamp(r=.075, height=.46):
    """Desk lamp of brushed steel: a stepped round foot, a thick upright column and a thin bent neck that carries a small bell shade to -x."""
    steel, neck = K.material('column_steel', (.74, .73, .70), .28, .9), K.material('column_neck', (.80, .80, .79), .2, .9)
    foot = K.revolve('foot', [(0, 0), (r-.001, 0), (r, .001), (r, .017), (r-.003, .020), (.030, .023), (.0225, .027),
                              (.0215, .034), (.0205, height*.62), (.017, height*.66), (0, height*.67)], steel, 80)
    arm = K.sweep('arm', K.smooth([(0, 0, height*.665), (0, 0, height*.85), (-.035, 0, height*.97), (-.095, 0, height),
                                   (-.150, 0, height*.95),
                                   (-.178, 0, height*.86)], 8), K.circle(.0055, 16), neck, (0, 1, 0))
    shade = K.revolve('shade',
                      [(0, .040), (.012, .040), (.016, .036), (.022, .018), (.040, -.030), (.0385, -.030), (.0205, .016), (.0145, .033), (0, .0335)],
                      steel, 56)
    return [foot, arm, K.move(shade, (-.186, 0, height*.86-.041), (0, 14, 0))]


@K.model
def oval_soap(width=.0612, length=.100, height=.030, rgb=(.87, .80, .67)):
    """Cream bar of soap with rounded ends and edges, lying on z = 0, long along y."""
    cream = K.material('soap_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .40)
    a = np.linspace(0, 2*pi, 73)[:-1]
    plan = [(width/2*np.sign(cos(t))*abs(cos(t))**.55, length/2*np.sign(sin(t))*abs(sin(t))**.62) for t in a]
    return [K.loft('oval_soap', [[(x*k, y*(1-(1-k)*width/length), z*height) for x, y in plan] for k, z in ((.62, 0),
            (.80, .035), (.93, .14), (.99, .32), (1, .42), (1, .58), (.99, .68), (.93, .86), (.80, .965),
            (.62, 1))], cream)]


@K.model
def pig_dish():
    """White china soap dish: a small pig on four legs, head to -y with two ears, a curled tail at +y. The soap lies in a flat place on its back, .053 above the table, between the raised head and rump."""
    china = K.material('pig_china', (.87, .875, .87), .16)
    a = np.linspace(0, 2*pi, 65)[:-1]

    def egg(x, y, z, n=.75):
        return [(x*np.sign(cos(t))*abs(cos(t))**n, y*np.sign(sin(t))*abs(sin(t))**n, z) for t in a]
    body = K.loft('pig_dish', [egg(.012, .034, .0140), egg(.026, .050, .0170), egg(.036, .060, .0260),
                               egg(.0410, .0655, .0400), egg(.0420, .0670, .0560), egg(.0400, .0655, .0680),
                               egg(.0350, .0600, .0770), egg(.0220, .0460, .0810)], china)
    ball = [(.0260*sin(t), -.0260*cos(t)) for t in np.linspace(0, pi, 18)]
    head = K.revolve('head', [(max(r, 0) if 0 < i < 17 else 0, z) for i, (r, z) in enumerate(ball)], china, 40)
    for v in head.data.vertices:
        v.co.x *= 1.14
    K.join(body, K.move(head, (0, -.0690, .0530)))
    K.join(body, K.move(K.revolve('snout', [(0, 0), (.0105, 0), (.0118, .0015), (.0125, .014), (0, .014)], china, 28), (0, -.1010, .0470), (-90, 0, 0)))
    for s in (1, -1):
        K.join(body, K.move(K.revolve('ear', [(0, 0), (.0090, 0), (.0078, .008), (.0040, .0165), (.0012, .0195), (0, .0200)], china, 20),
                            (s*.0165, -.0700, .0700), (12, s*22, 0)))
        for y in (.041, -.049):
            K.join(body, K.move(K.revolve('leg', [(0, 0), (.0088, 0), (.0102, .0012), (.0108, .008), (.0125, .034), (0, .034)], china, 28), (s*.0225, y, 0)))
    K.cut(body, K.move(K.revolve('saddle', [(0, -.06), (.090, -.06), (.090, .06), (0, .06)], china, 160), (0, .003, .1455), (0, 90, 0)))
    K.cut(body, K.loft('bed', [[(x*k, y*k+.003, z) for x, y, _ in egg(.0345, .0535, 0, .62)] for k, z in ((.97, .0530), (1, .0545), (1.02, .100))], china))
    tail = K.smooth([(0, .0600, .064), (0, .0700, .068), (.004, .0760, .0730), (.0035, .0745, .0785), (-.0010, .0760, .0830), (-.0030, .0800, .0860)], 5)
    return [K.join(body, K.sweep('tail', tail, K.circle(.0024, 12), china))]


@K.model
def low_cup(r=.0395, foot=.0365, height=.060, wall=.0028, rgb=(.60, .61, .62), rough=.5):
    """Low matt drinking cup with almost straight walls, standing on z = 0."""
    m = K.material('low_cup', rgb, rough)
    side = lambda z: foot+(r-foot)*z/height
    out = [(0, .0014), (foot-.0055, .0014), (foot-.0040, 0), (foot-.0015, .0005), (side(.0040), .0040),
           (side(height/2), height/2), (r-.0001, height-.0020), (r-.0004, height-.0005), (r-wall/2, height)]
    inner = [(r-wall+.0004, height-.0005), (r-wall, height-.0020), (side(height/2)-wall, height/2), (side(.010)-wall, .010), (foot-.0080, .0050), (0, .0045)]
    return [K.revolve('low_cup', K.smooth(out, 2)[:-1]+K.smooth(inner, 2), m, 96)]
