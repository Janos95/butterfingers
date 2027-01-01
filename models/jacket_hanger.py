"""Moulded hanger lying flat with the hook towards +y."""
from math import cos, sin, pi
from models import kit as K


@K.model
def jacket_hanger():
    white = K.material('warm_white', (.97, .955, .92), .34)
    def rail(name, points, w, h):
        cross = [(h*cos(a*pi/4)/1000, w*sin(a*pi/4)/1000) for a in range(8)]
        return K.sweep(name, [(x/1000, y/1000, 0) for x, y in points], cross, white, up=(0, 0, 1))

    side = [(40, -3), (85, -12), (127, -26), (161, -43), (174, -54),
            (179, -64), (180, -74), (177, -82), (170, -88), (160, -90)]
    frame = [(-x, y) for x, y in reversed(side)] + [(0, 0)] + side
    hook = [(0, 0), (0, 33), (3, 40), (16, 50)]
    hook += [(25*cos(i*pi/12), 70+25*sin(i*pi/12)) for i in range(-2, 14)]
    return [rail('shoulders', frame, 5, 7), rail('bar', [(-161, -90), (161, -90)], 4, 6),
            rail('hook', hook, 4, 5)]
