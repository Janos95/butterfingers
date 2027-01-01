"""Teal stapler. Dimensions in mm throughout."""
from models import kit as K



@K.model
def stapling_bench():
    m = K.material('laminate', (.79, .80, .80))
    return [K.box('desk', K.mm((-600, -420, -32)), K.mm((600, 500, 0)), m),
            K.box('wall', K.mm((-1600, 510, -750)), K.mm((1600, 540, 1600)), m)]


@K.model
def stapling_teal_stapler():
    teal = K.material('teal', (.07, .36, .39))
    steel = K.material('steel', (.63, .65, .66), .25, .76)
    base = K.box('foot', K.mm((-71, -16, 0)), K.mm((71, 16, 12)), teal, .002)
    plate = K.box('anvil', K.mm((45, -10, 12)), K.mm((65, 10, 13.5)), steel)
    post = K.box('pivot', K.mm((-71, -15, 12)), K.mm((-44, 15, 27)), teal, .001)
    outline = K.subdivide(K.rounded_rect((-.012, -.015), (.13, .015), .003), .005)
    top = K.extrude('cap', outline, -.006, .019, teal, .001)
    bar = K.box('driver', K.mm((23, -7, -13.5)), K.mm((126, 7, -6)), teal)
    arm = K.group('arm', [top, bar])
    arm.location = (-.059, 0, .027)
    return [base, plate, post, arm], dict(arm=dict(joint='hinge', axis=[0., -1., 0.],
                                                limits=[0., .145], q0=.145))
