"""Store lock. Dimensions in mm throughout."""
import numpy as np
from models import kit as K
from models.kit import model


def mm(x):
    return np.asarray(x, float)/1000


def block(name, a, b, mat, r=0):
    return K.box(name, mm(a), mm(b), mat, r/1000)


def spin(name, profile, mat, at=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, mm(profile), mat, n), mm(at), rot)


def rod(name, r, h, mat, at, rot=(0, 0, 0)):
    return spin(name, [(0, 0), (r, 0), (r, h), (0, h)], mat, at, rot, 24)

@model
def keyway():
    from models.store_room import store_room_door
    parts, joints = store_room_door()
    del joints['key']
    parts = [p for p in parts if p.name != 'key']
    brass = K.material('lock', (.65, .55, .35), .33, .82)
    parts.append(rod('plug', 6.6, 11.6, brass, (0, -13.6, 0), (-90, 0, 0)))
    for ob in parts:
        if ob.name in ('leaf', 'strip_0', 'gasket', 'plate', 'plug'):
            K.cut(ob, block('keyway', (-4.75, -16, -1.47), (4.75, 16, 1.47), brass))
    return parts, joints


@model
def store_lock_key():
    steel = K.material('nickel', (.67, .66, .63), .3, .78)
    rings = []
    for y, w in [(0, 3.4), (-1.5, 4.5), (-10, 4.5), (-26, 4.5), (-37, 4.5),
                 (-40, 10), *[(y, 11) for y in range(-42, -77, -4)], (-78, 9)]:
        rings.append(mm([(x, y, 1.25) for x in np.linspace(-w, w, 7)] +
                        [(x, y, -1.25) for x in np.linspace(w, -w, 7)]))
    return [K.cut(K.loft('blade', rings, steel), block('eye', (-8, -74, -2), (1, -71, 2), steel))]

@model
def store_lamps():
    from models.room import lamps
    return lamps([(-.55, -.65), (.55, -.65)], 1.55)

