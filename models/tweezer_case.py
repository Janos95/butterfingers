"""Open tool roll and coated precision tweezers. Dimensions in mm."""
import numpy as np

from models import kit as K
from models.computer_and_scales import box, palette


@K.model
def precision_pair():
    """Adapted from roll_tweezers. Broad parallel grip and sprung tips, shown open."""
    black = K.material('charcoal', (.105, .12, .16), .45)
    steel = palette()[1]
    parts = [box('weld', (-4.5, 42, 0), (4.5, 60, 2.4), black, .45)]
    for s in (-1, 1):
        sections = []
        for y, w, gap in [(42, 9, .4), (15, 9, 2), (-30, 9, 4.8),
                          (-40, 6, 5.4), (-50, 2.5, 6), (-60, .8, 6.5)]:
            z = .5 if s == -1 else 1.5 + gap
            sections.append([(.001*x, .001*y, .001*(z+q))
                             for x, q in [(-w/2, -.5), (w/2, -.5), (w/2, .5), (-w/2, .5)]])
        part = K.loft('arm', sections, black)
        K.paint(part, steel, lambda c, n: c.y < -.040)
        parts.append(part)
    return parts


@K.model
def open_tweezer_case():
    """The held-open case and the tools already stowed. Two bays for the live strip."""
    navy = K.material('canvas', (.16, .17, .225), .92)
    orange = K.material('binding', (.95, .35, .08))
    parts = [box('binding', (-130, -99, 0), (130, 99, 1.6), orange, .7),
             box('liner', (-125, -94, 1.6), (125, 94, 2), navy)]
    for i in range(10):
        if i in (5, 6):
            continue
        x = (i-4.5)*24
        parts.extend(K.move(part, (.001*x, -.018, .002)) for part in precision_pair())
        top = [(-12, 2), (-6, 6.2), (6, 6.2), (12, 2)]
        edge = top + [(u, z+1.2) for u, z in top[::-1]]
        parts.append(K.move(K.extrude('band', .001*np.array(edge), -.006, .006,
                                     orange, axes='xzy'), (.001*x, 0, 0)))
    return parts
