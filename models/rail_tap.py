"""Toys on the wooden worktop of DROID's RAIL toy kitchen, June 2023 (recordings of 2023-06-30)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


@K.model
def rail_red_plate(r=.0924, height=.0180, floor=.0520):
    """Red plastic play plate: a flat floor and a round, sloping side. Stands on z = 0. floor: how far out it is flat; .0755 in the wrist camera's pictures, .0520 was a first guess."""
    red = K.material('flower_plate_red', (.86, .035, .008), .35)
    return [K.revolve('plate', [(0, 0), (floor, 0), (floor+.0040, .0010), (r-.0012, height-.0012), (r, height),
                                (r-.0022, height), (floor+.0030, .0034), (floor-.0010, .0022), (0, .0022)], red, 72)]


@K.model
def flower(r=.0110):
    """White plush flower with an orange heart and a brown shell behind it, lying on its back. Stands on z = 0."""
    white, heart = K.material('flower_plush_white', (.85, .82, .74), .95), K.material('flower_plush_heart', (.90, .42, .05), .95)
    shell = K.material('flower_plush_shell', (.42, .27, .11), .9)
    ball = lambda name, r, tall, mat: K.revolve(name, [(0, -tall)]+[(r*cos(q), tall*sin(q)) for q in np.linspace(-1.35, 1.35, 13)]+[(0, tall)], mat, 24)
    ob = K.move(ball('flower', 1.25*r, 1.1*r, white), (0, 0, 1.3*r))
    for i in range(5):
        a = 2*pi*i/5
        K.join(ob, K.move(ball(f'petal_{i}', r, .85*r, white), (1.35*r*cos(a), 1.35*r*sin(a), (1.05+.35*(i % 2))*r)))
    K.join(ob, K.move(ball('heart', .75*r, .3*r, heart), (0, 0, 2.45*r)))
    return [K.join(ob, K.move(ball('shell', 1.3*r, .9*r, shell), (-.4*r, 2.4*r, .92*r)))]
