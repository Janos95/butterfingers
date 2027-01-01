"""Wooden chopsticks and an open utensil crock."""
from math import cos, pi, sin

from models import kit as K


@K.model
def chopstick(dark=False):
    wood = K.material('walnut' if dark else 'bamboo', (.25, .12, .065) if dark else (.84, .62, .36), .42)
    # Close rings along the shaft so the fingers can close on any part of it.
    section = [(cos(a), sin(a)) for a in [(i+.5)*pi/4 for i in range(8)]]
    profile = [(-110, 2.2), (-109, 2.6)] + [(x, min(4, 2.6+(x+109)*.022)) for x in range(-106, 110, 3)] + [(110, 3.5)]
    loops = [[(x*.001, y*r*.001/cos(pi/8), z*r*.001/cos(pi/8)) for y, z in section] for x, r in profile]
    return [K.loft('stick', loops, wood)]


@K.model
def chopstick_crock():
    white = K.material('ivory', (.91, .91, .89), .3)
    def part(name, a, b):
        return K.box(name, a, b, white, .001, 2)
    return [part('base', (-.078, -.043, 0), (.078, .043, .007)),
            part('near', (-.078, -.043, .007), (.078, -.038, .122)),
            part('far', (-.078, .038, .007), (.078, .043, .122)),
            part('left', (-.078, -.038, .007), (-.073, .038, .122)),
            part('right', (.073, -.038, .007), (.078, .038, .122))]
