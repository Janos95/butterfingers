"""Store lock and key."""
import numpy as np
from models import kit as K


@K.model
def keyway():
    from models.store_room import store_room_door
    parts, joints = store_room_door()
    del joints['key']
    parts = [p for p in parts if p.name != 'key']
    brass = K.material('lock', (.65, .55, .35), .33, .82)
    parts.append(K.tube('plug', 0, .0066, 0, .0116, brass, 24, (0, -.0136, 0), (-90, 0, 0)))
    for ob in parts:
        if ob.name in ('leaf', 'strip_0', 'gasket', 'plate', 'plug'):
            K.cut(ob, K.box('keyway', (-.00475, -.016, -.00147), (.00475, .016, .00147), brass))
    return parts, joints


@K.model
def store_lock_key():
    steel = K.material('nickel', (.67, .66, .63), .3, .78)
    rings = []
    for y, w in [(0, 3.4), (-1.5, 4.5), (-10, 4.5), (-26, 4.5), (-37, 4.5),
                 (-40, 10), *[(y, 11) for y in range(-42, -77, -4)], (-78, 9)]:
        rings.append(K.mm([(x, y, 1.25) for x in np.linspace(-w, w, 7)] +
                          [(x, y, -1.25) for x in np.linspace(w, -w, 7)]))
    return [K.cut(K.loft('blade', rings, steel), K.box('eye', (-.008, -.074, -.002), (.001, -.071, .002), steel))]


@K.model
def store_lamps():
    from models.room import lamps
    return lamps([(-.55, -.65), (.55, -.65)], 1.55)
