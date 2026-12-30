"""Things of the flat of DROID's ILIAD 5e938e3b recordings (night table by the window) that models/motions.py lacks."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.lab_tableware import cut_up
from models.kit import model


@model
def short_screwdriver(r=.0150, handle=.0995, shaft=.078, collar=.0168, rgb=(.80, .16, .06)):
    """Short thick screwdriver lying along x with its tip towards +x: a red clear plastic handle with six flat flutes, hollow at its end, a collar at its front, a thin steel shaft with a bit.
    The origin is on its axis in the middle of the handle."""
    red, steel = K.material(f'corner_red_{rgb[1]:.2f}', rgb, .22), K.material('corner_steel', (.72, .73, .74), .28, .9)
    n, a = 72, -handle/2

    def ring(x, f, flute=0.):
        return [(x, (f-flute*max(0., cos(6*t))**3)*cos(t), (f-flute*max(0., cos(6*t))**3)*sin(t)) for t in (2*pi*j/n for j in range(n))]
    rows = [ring(a+.012, .0070), ring(a+.0015, .0088), ring(a, .0105), ring(a+.0012, r-.0022), ring(a+.005, r-.0004), ring(a+.012, r, .0008), ring(a+.060, r, .0012), ring(a+.080, r-.0006, .0010),
            ring(-a-.0140, r-.0020, .0004), ring(-a-.0105, r-.0016), ring(-a-.0085, collar), ring(-a-.0025, collar), ring(-a, collar-.0022), ring(-a+.0002, .0036)]
    rod = [(0, handle/2+.0004), (.0031, handle/2+.0004), (.0031, handle/2+shaft*.52), (.0026, handle/2+shaft*.53), (.0026, handle/2+shaft*.55), (.0034, handle/2+shaft*.56), (.0034, handle/2+shaft-.006),
           (.0018, handle/2+shaft), (0, handle/2+shaft)]
    return [K.join(K.loft('driver', rows, red), K.move(K.revolve('shaft', rod, steel, 20), (0, 0, 0), (0, 90, 0)))]


@model
def corner(up=0., step=.4):
    """window_corner of motions.py without the two keys on its sill; up: how much higher sill, heater and all that hangs there stand against the floor;
    step: size of the pieces its large faces are cut into (at .4 the hand, the arm and a mug in front of one wall gave more candidates than the search for contacts can hold: `overflow`)."""
    from models import motions
    keep, gone = [], []
    for p in motions.window_corner():
        (gone if p.name.startswith('key') else keep).append(p)
    for p in gone:
        K.bpy.data.objects.remove(p, do_unlink=True)
    for p in keep:
        if p.name in ('sill', 'daylight', 'blind', 'cap', 'peak') and up:
            K.move(p, (0, 0, up))
    return cut_up(keep, step)                            # the room stands at an angle


@model
def flat_dish(r=.139, height=.0205, foot=.082, n=112):
    """Flat white dinner plate without a step: the middle is level, the rest rises in one gentle curve to a thin rim. Measured on the plate of the night table, whose rim stands higher than
    that of coupe_dish. n: corners of its circles; fewer where the search for contacts has too many edges near each other (`overflow`)."""
    glaze = K.material('corner_dish_white', (.94, .955, .95), .14)
    k = height-.0205
    top = [(0, .0040), (foot+.004, .0042), (.104, .0082), (.119, .0125+k*.6), (.130, .0168+k*.85), (r-.003, height-.0007), (r-.0015, height)]
    low = [(r-.0002, height-.0008), (r, height-.0020), (.131, .0130+k*.85), (.120, .0086+k*.6), (.105, .0045), (foot+.008, .0012), (foot, 0), (foot-.006, 0), (foot-.009, .0014), (0, .0014)]
    return [K.revolve('flat_dish', K.smooth(top, 3)[:-1]+[tuple(p) for p in top[-1:]]+low, glaze, n)]


@model
def corner_table():
    """bedside_table of motions.py with its large faces cut into pieces of about 12 cm: it stands at an angle, and the search for contacts lost some between it and a mug (`overflow`)."""
    from models import motions
    from models.furniture import _dense
    parts, joints = motions.bedside_table()
    for p in parts:
        v = np.array([v.co for v in p.data.vertices])
        if np.sort(np.ptp(v, axis=0))[1] > .12:
            _dense(p, v.min(0), v.max(0), .12)
    return parts, joints
