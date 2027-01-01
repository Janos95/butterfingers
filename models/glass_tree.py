"""Wine glasses and the wire tree they hang on."""
from math import cos, pi, radians, sin

from models import kit as K


@K.model
def stemmed_glass(rgb=(.10, .55, .65)):
    """Matt coloured plastic wine glass, 178 mm tall, bowl 76, foot 72, stem 8 mm. Its foot stands at z = 0."""
    m = [(0, 0), (.034, 0), (.0358, .0008), (.036, .0018), (.0345, .0028), (.022, .0038), (.010, .0050), (.0055, .0075), (.0042, .0115)]
    m += [(.0040, .0115+.005*k) for k in range(1, 9)]
    m += [(.0044, .0560), (.0070, .0610), (.0140, .0665), (.0240, .0740), (.0320, .0840), (.0365, .0980), (.0380, .1140),
          (.0378, .1300), (.0372, .1460), (.0365, .1620), (.0358, .1772), (.0352, .1780)]
    m += [(.0343, .1772), (.0345, .1620), (.0352, .1460), (.0358, .1300), (.0360, .1140), (.0346, .0990), (.0304, .0862),
          (.0228, .0766), (.0120, .0700), (0, .0680)]
    return [K.revolve('glass', m, K.material(f'grinder_plastic_{"_".join(f"{100*c:.0f}" for c in rgb)}', rgb, .45), 28)]


# One wire arm in the plane, seen from above, x out from the hub: it leads out, turns back to the left and ends in a small knob inside its own loop (measured in the top camera's picture)
HOOK = [(.004, 0), (.028, -.012), (.065, -.027), (.100, -.035), (.121, -.027), (.129, -.005), (.123, .013), (.108, .022),
        (.093, .019), (.0865, .008), (.091, -.002), (.101, -.005)]
HOOKS = (-80, -25, 24, 87, 138, 204)                     # where the six point, degrees from the board's long side
HUB = .345


@K.model
def glass_tree():
    """Gold wire tree with six curled arms on a small wooden board. Origin under the hub, on the table; the board's long side along x."""
    gold, wood = K.material('grinder_gold', (.86, .66, .26), .22, .9), K.material('grinder_board', (.62, .33, .10), .45)
    parts = [K.box('board', (-.105, -.0675, 0), (.105, .0675, .020), wood, .0015, 2)]
    ring = lambda r, n: K.circle(r, n)
    trunk = K.smooth([(.010, .030, .012), (.010, .036, .055), (.008, .032, .110), (.004, .004, .160), (0, -.022, .210),
                      (0, -.020, .262), (0, -.004, .305), (0, 0, .333), (0, 0, .352)], 5)
    parts.append(K.sweep('trunk', trunk, ring(.004, 10), gold))
    parts.append(K.revolve('hub', [(0, .334), (.007, .334), (.008, .335), (.008, .355), (.007, .356), (0, .356)], gold, 20))
    for k, (y, z, s, r) in enumerate(((.035, .062, 1, .012), (-.022, .222, -1, .015))):           # the two small scrolls at the trunk's bends
        p = [(.004, y-s*(r+r*(1-.055*i)*cos(2*pi*i/12+pi)), z+r*(1-.055*i)*sin(2*pi*i/12)) for i in range(16)]
        parts.append(K.sweep(f'scroll_{k}', p, ring(.0014, 6), gold, up=(1, 0, 0)))
    for k, a in enumerate(HOOKS):
        c, s = cos(radians(a)), sin(radians(a))
        p = [(c*x-s*y, s*x+c*y, HUB) for x, y in ((q[0], q[1]) for q in K.smooth([(*q, 0) for q in HOOK], 5))]
        parts.append(K.sweep(f'arm_{k}', p, ring(.002, 8), gold, up=(0, 0, 1)))
        b = K.revolve(f'knob_{k}', [(.0032*sin(pi*i/8), -.0032*cos(pi*i/8)) for i in range(9)], gold, 12)
        parts.append(K.move(b, p[-1]))
    return parts


@K.model
def white_booth(x=.80, y0=-.33, y1=.50, high=.75):
    """White table top in a booth of three grey walls. The table's top is z = 0."""
    top, wall, leg = K.material('grinder_top', (.90, .90, .88), .5), K.material('grinder_grey', (.66, .66, .70), .8), K.material('grinder_leg', (.10, .10, .11), .5)
    parts = [K.box('top', (-x, y0, -.03), (x, y1, 0), top, .002, 1), K.box('back', (-x-.02, y1+.001, -.03), (x+.02, y1+.021, high), wall),
             K.box('left', (-x-.021, -.10, -.03), (-x-.001, y1, high), wall), K.box('right', (x+.001, -.10, -.03), (x+.021, y1, high), wall)]
    return parts+[K.box(f'leg_{i}{j}', (a-.025, b-.025, -.7497), (a+.025, b+.025, -.0301), leg) for i, a in enumerate((-x+.05, x-.05)) for j, b in enumerate((y0+.05, y1-.05))]
