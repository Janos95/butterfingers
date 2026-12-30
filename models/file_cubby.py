"""File cubby. Dimensions in mm throughout."""
import numpy as np
from models import kit as K
from models.kit import model


def mm(x):
    return np.asarray(x, float)/1000


def block(name, a, b, mat, r=0):
    return K.box(name, mm(a), mm(b), mat, r/1000)


def spin(name, profile, mat, at=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, mm(profile), mat, n), mm(at), rot)


@model
def cubby():
    grey = K.material('grey', (.58, .54, .51))
    red = K.material('veneer', (.44, .21, .15))
    return [block('base', (-515, -305, -25), (515, 305, 0), grey),
            block('back', (-438, 279, 0), (438, 297, 625), grey),
            block('left', (-438, 62, 0), (-420, 279, 625), grey),
            block('right', (270, 62, 0), (288, 279, 625), grey),
            block('shelf', (-420, 62, 328), (270, 279, 346), red),
            block('partition', (-75, 62, 346), (-57, 279, 625), grey),
            block('top', (-438, 62, 625), (438, 279, 643), grey),
            spin('vase', [(0, 0), (36, 0), (36, 167), (32, 167), (32, 6), (0, 6)],
                 K.material('ceramic', (.91, .9, .82)), (364, 94, 0))]

