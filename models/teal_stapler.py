"""Teal stapler. Dimensions in mm throughout."""
import numpy as np
from models import kit as K
from models.kit import model


def mm(x):
    return np.asarray(x, float)/1000


def block(name, a, b, mat, r=0):
    return K.box(name, mm(a), mm(b), mat, r/1000)

@model
def stapling_bench():
    m = K.material('laminate', (.79, .80, .80))
    return [block('desk', (-600, -420, -32), (600, 500, 0), m),
            block('wall', (-1600, 510, -750), (1600, 540, 1600), m)]


@model
def stapling_teal_stapler():
    teal = K.material('teal', (.07, .36, .39))
    steel = K.material('steel', (.63, .65, .66), .25, .76)
    base = block('foot', (-71, -16, 0), (71, 16, 12), teal, 2)
    plate = block('anvil', (45, -10, 12), (65, 10, 13.5), steel)
    post = block('pivot', (-71, -15, 12), (-44, 15, 27), teal, 1)
    outline = K.subdivide(K.rounded_rect((-.012, -.015), (.13, .015), .003), .005)
    top = K.extrude('cap', outline, -.006, .019, teal, .001)
    bar = block('driver', (23, -7, -13.5), (126, 7, -6), teal)
    arm = K.group('arm', [top, bar])
    arm.location = (-.059, 0, .027)
    return [base, plate, post, arm], dict(arm=dict(joint='hinge', axis=[0., -1., 0.],
                                                limits=[0., .145], q0=.145))
