"""Things of DROID's IPRL recordings of 14 November 2023, 00h-01m and 00h-04m, in the dark kitchen of models/dark_kitchen.py (same frame): the stove as it stood that night and the covered frying pan."""
from math import pi

import numpy as np

from models import kit as K
from models.kit import model


@model
def frying_pan(r=.1330, height=.0690, foot=.095):
    """Black frying pan, 26 cm, its soft grey handle along +x: bent up like an S, broad at the pan, narrow at 20 cm, 34 mm wide at its end with a long hole. Mesh points every 4 mm along the handle."""
    black, grip = K.material('dark_kitchen_skillet', (.030, .030, .032), .35), K.material('dark_kitchen_pan_handle', (.20, .22, .25), .55)
    out = [(0, 0), (.045, 0), (foot-.008, 0), (foot-.002, .0015), (foot+.004, .007)]
    out += [(foot+.004+(r-.0012-foot-.004)*np.sin(u*pi/2), .007+(height-.012)*u) for u in np.linspace(.15, 1, 7)]+[(r, height-.0035), (r, height-.0010), (r-.0010, height)]
    inn = [(r-.0022, height), (r-.0032, height-.0010)]+[(foot+.0010+(r-.0040-foot-.0010)*np.sin(u*pi/2), .010+(height-.015)*u) for u in np.linspace(1, .15, 7)]+[(foot-.004, .0050), (.045, .0045), (0, .0045)]
    pan = K.revolve('pan', out+inn, black, 64)
    # distance from the pan's middle, lower and upper face above the pan's foot (measured on the outline seen by the room camera, coil top at .048), half width
    row = np.array([(.1255, .030, .0495, .0300), (.140, .033, .0510, .0290), (.155, .035, .0530, .0235), (.180, .040, .0570, .0150), (.204, .048, .0660, .0130), (.227, .057, .0740, .0132), (.248, .064, .0800, .0145),
                    (.268, .067, .0850, .0158), (.288, .0695, .0875, .0168), (.306, .071, .0880, .0165), (.318, .072, .0870, .0130), (.324, .0735, .0855, .0085)])
    loops = []
    for x in [*np.linspace(.1255, .318, 48), .3215, .3240]:
        lo, hi, w = (np.interp(x, row[:, 0], row[:, k]) for k in (1, 2, 3))
        loops.append([(x, w*np.sign(c)*abs(c)**.7, (lo+hi)/2+(hi-lo)/2*np.sign(s)*abs(s)**.8) for c, s in K.circle(1., 24)])
    handle = K.loft('handle', loops, grip)
    hole = [(x+.0060*np.cos(t), .0060*np.sin(t)) for x, a in ((.3105, -pi/2), (.2975, pi/2)) for t in np.linspace(a, a+pi, 9)]
    handle = K.cut(handle, K.extrude('hole', hole, .050, .110, grip))
    return [K.join(pan, handle)]
