"""Wire rail. Dimensions in mm."""
from math import cos, pi, sin

from models import kit as K


@K.model
def wire_bench(upright=False):
    parts = [K.box('table', (-.8, -.6, -.032), (.8, .6, 0), K.material('maple', (.61, .45, .29))),
             K.box('light', (-.48, -.46, 1.05), (.48, .28, 1.07), K.material('lamp', (1, .98, .95), emit=14.)),
             K.box('wall', (-.9, .6, -.8), (.9, .625, 1.3), K.material('wall', (.75, .74, .71)))]
    if upright:
        # End of the 24 mm rail seats 3 mm into the side of the post.
        parts.append(K.box('upright', (.344, -.350, 0), (.394, -.260, .428), K.material('wood', (.71, .46, .24))))
    return parts


@K.model
def wire():
    blue = K.material('blue enamel', (.055, .30, .64))
    arc = [(34*cos(i*pi/36), 175+29*sin(i*pi/36), 0) for i in range(-10, 39)]
    path = [(0, 108, 0), (0, 135, 0), (0, 141, 0), (14, 148, 0), *arc]
    body = [(0, 108, 0), (23, 102, 0), (190, 46, 0), (201, 39, 0), (205, 27, 0), (203, 13, 0), (195, 4, 0),
            (181, 0, 0), (-181, 0, 0), (-195, 4, 0), (-203, 13, 0), (-205, 27, 0), (-201, 39, 0),
            (-190, 46, 0), (-23, 102, 0), (0, 108, 0)]
    return [K.sweep(n, K.mm(p), K.circle(.0015, 10), blue, up=(0, 0, 1)) for n, p in (('hook', path), ('frame', body))]


@K.model
def wire_rail():
    return [K.sweep('bar', [(.335, -.310, .405), (.335, .310, .405)], K.circle(.012, 32), K.material('wood', (.71, .46, .24)))]
