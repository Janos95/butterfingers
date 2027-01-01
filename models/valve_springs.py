"""Dual valve springs, retainer and cylinder head. Dimensions in mm."""
import numpy as np

from models import kit as K
from models.valve_parts import colours, rev, ring


@K.model
def head_coil(radius, wire, winding):
    """Six active turns with flat ground ends. Like valve_spring, split for axial compliance."""
    steel = K.material('tempered', (.32, .35, .40) if winding == 1 else (.58, .57, .52), .32, .72)
    w, q = wire/2, radius-wire/2
    parts = []
    for k in range(2):
        loops = []
        for i in range(61):
            a = winding*2*np.pi*i/20
            z = (1-k)*w + (27-w)*i/60
            loops.append([((q+w*np.cos(t))*np.cos(a)*.001, (q+w*np.cos(t))*np.sin(a)*.001,
                           (z+w*np.sin(t))*.001) for t in np.arange(8)*np.pi/4])
        z0 = 27-wire if k else 0
        end = rev('ground', ring(radius-wire, radius, z0, z0+wire, .45), steel, 20)
        g = K.group('upper' if k else 'base', [end, K.loft('helix', loops, steel)])
        g.location = (0, 0, k*.027)
        parts.append(g)
    return parts, dict(upper=dict(joint='slide', axis=[0., 0., 1.], limits=[-.004, 0.], q0=0.))


@K.model
def spring_retainer():
    return [rev('plate', [(7, 0), (18.5, 0), (19.5, 1), (19.5, 6), (18.5, 7), (11, 7),
                          (10, 8), (8.5, 8), (6.7, 1)], colours()['steel'])]


@K.model
def cylinder_head():
    c = colours()
    iron = K.material('cast', (.14, .15, .17), .48, .6)
    rim = K.rounded_rect((-.038, -.041), (.112, .041), .023)
    p = [K.extrude('casting', rim, .011, .078, iron, .003, 2),
         K.extrude('foot', rim, 0, .012, c['black'], .002, 2),
         K.extrude('deck', rim, .078, .080, c['steel']),
         rev('stem', [(0, 80), (5, 80), (5, 129), (4.2, 130), (4.2, 132),
                      (5, 133), (5, 137), (4, 138), (0, 138)], c['steel'])]
    for k in range(6):
        p.append(K.extrude('fin%d' % k, K.rounded_rect((-.043, -.046), (.117, .046), .026),
                           .016+k*.009, .019+k*.009, iron, .0006, 1))
    for i, y in enumerate((-.021, .021)):
        p.append(K.move(rev('rocker%d' % i, [(0, 80), (12, 80), (12, 105), (10, 107),
                                             (6, 107), (6, 116), (5, 117), (0, 117)], iron), (.053, y, 0)))
    for i, x in enumerate((-.024, .097)):
        for j, y in enumerate((-.027, .027)):
            p.append(K.move(rev(f'bolt{i}{j}', [(0, 80), (5, 80), (5, 85), (4, 86), (0, 86)], iron, 6), (x, y, 0)))
    return p
