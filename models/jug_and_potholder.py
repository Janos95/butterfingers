"""Models from DROID recordings of 24 December 2023. Names start with jug_."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.microwave_and_mugs import _pine


@K.model
def jug(a=.0515, b=.0640, height=.119, wall=.0022, n=80):
    """Measuring jug of milky plastic, one litre: a spout at -y, a broad strap handle at +y that runs out from the rim and then slants down to the height of the foot, red marks. Origin under its middle, stands on z = 0.
    Mesh points every 5 mm in the upper 5 cm, where jaws take the rim. Our pictures know no clear things: drawn milky."""
    milk, mark = K.material('jug_jug_milk', (.72, .73, .72), .3), K.material('jug_jug_marks', (.62, .10, .07), .5)

    def ring(r, z, lip=0.):
        s = [max(0., 1-abs((2*pi*i/n-1.5*pi)/.32))**1.5*lip for i in range(n)]
        return [((r+q)*cos(2*pi*i/n), (r+q)*sin(2*pi*i/n), z) for i, q in enumerate(s)]

    def lip(z):
        return .012*max(0., (z/height-.75)/.25)
    radius = lambda z: a+(b-a)*z/height
    zs = np.r_[np.linspace(.008, .065, 6), np.arange(.070, height-.003, .005)]
    loops = [ring(a-.004, 0), ring(a-.0008, .0012), ring(radius(.004), .004)]+[ring(radius(z), z, lip(z)) for z in zs]
    loops += [ring(b+.0012, height-.0022, .012), ring(b+.0012, height, .012),
              ring(b-wall, height, .012)]+[ring(radius(z)-wall, z, lip(z)) for z in zs[::-1]]+[ring(a-.005, .0025)]
    jug = K.loft('jug', loops, milk)
    path = [(0, b-.0008, height-.0050), (0, b+.012, height-.0042), (0, b+.024, height-.0048), (0, b+.030, height-.013),
            (0, b+.036, height-.045), (0, b+.043, height-.078), (0, b+.048, .020)]
    handle = K.sweep('handle', K.smooth(path, 5), [(x, y) for x, y in K.rounded_rect((-.016, -.0016), (.016, .0016), .0012, 2)], milk, (1, 0, 0))
    marks = [K.move(K.box(f'mark_{i}_{s}', (radius(z)-.0010, -.007+.003*(i % 2), z), (radius(z)+.0006, .007, z+.0012), mark),
                    (0, 0, 0), (0, 0, s)) for s in (25, 205) for i, z in enumerate(np.arange(.020, .062, .0095))]
    return [jug, handle]+marks


@K.model
def pine_top(width=1.80, depth=.497, board=(-1.232, -.336), back=.403, ground=-.94):
    """The lacquered pine chest of counter_homes.pine_chest seen from its left end, drawn plainly: top, drawers shut, door, and the framed brown board that stands on it. z = 0 is its top, the origin the front right corner of the top, x < 0 along the
    front, y to the wall. board: from x to x; back: its distance from the front edge."""
    pine, side = (K.material(f'jug_pine_{k}', c, .32, image=_pine(K.TEX/'microwave_pine.jpg')) for k, c in (('top', (1, 1, 1)), ('side', (1, 1, 1))))
    knobs, wood = K.material('pine_knob', (.70, .44, .19), .3), K.material('pine_frame', (.66, .47, .24), .5)
    brown = K.material('board_brown', (.40, .345, .26), .75)
    t, (l, r) = .034, board
    parts = [K.slab('top', (-width, 0, -t), (0, depth, 0), pine, .8, .007),
             K.slab('body', (-width+.03, .030, ground), (-.03, depth-.002, -t-.0002), side, .8, .003)]
    for i, (p, q) in enumerate(((-.106, -.276), (-.296, -.478), (-.500, -.690))):
        parts.append(K.slab(f'drawer_{i}', (-.664, .012, q), (-.127, .0298, p), side, .8, .004))
        parts.append(K.move(K.revolve(f'knob_{i}',
                                      [(0, 0), (.0085, 0), (.0080, .0090), (.0185, .0190), (.0205, .0245), (.0185, .0300), (0, .0345)],
                                      knobs, 24), (-.394, .0118, (p+q)/2), (90, 0, 0)))
    parts += [K.slab('door', (-width+.105, .012, -.80), (-.760, .0298, -.106), side, .8, .004, 1)]
    parts += [K.box('board', (l+.049, back+.012, .0462), (r-.049, back+.024, .85), brown),
              K.box('board_rail', (l+.0492, back, .0002), (r-.0492, back+.030, .046), wood, .003, 1)]
    parts += [K.box(f'board_post_{i}', (x, back, .0002), (x+.048, back+.030, .85), wood, .003, 1) for i, x in enumerate((l, r-.048))]
    return K.cut_up(parts)


@K.model
def square_pot_holder(size=.200, thick=.0132, corner=.022):
    """Square grey quilted pot holder, as one stiff flat pad. Origin under its middle."""
    grey, seam = K.material('jug_quilt', (.185, .190, .185), .9), K.material('jug_quilt_seam', (.12, .125, .12), .9)
    h = size/2
    pad = K.extrude('pad', K.rounded_rect((-h, -h), (h, h), corner, 5), 0., thick, grey)
    K.paint(pad, seam, lambda c, m: abs(m.z) < .5)
    return [pad]


@K.model
def chest_things():
    """What stands at the back of the pine chest for good, in the chest's own frame (origin the front right corner of the top): a clear box of puffed corn, a stemless glass, a blue box of tissues. Drawn solid."""
    corn, clear = K.material('jug_corn', (.78, .74, .62), .8), K.material('jug_glass', (.45, .42, .36), .06)
    blue, white = K.material('jug_tissue', (.20, .48, .52), .6), K.material('jug_tissue_hole', (.12, .11, .10), .8)
    glass = K.revolve('glass', [(0, 0), (.026, 0), (.037, .020), (.041, .042), (.036, .075), (.031, .095), (0, .095)], clear, 32)
    return [K.box('corn', (-1.150, .285, .0002), (-1.030, .385, .045), corn, .010, 2), K.move(glass, (-1.196, .215, .0002)),
            K.box('tissues', (-.620, .200, .0002), (-.500, .320, .128), blue, .002, 1),
            K.box('tissue_hole', (-.590, .225, .1282), (-.530, .295, .1286), white)]
