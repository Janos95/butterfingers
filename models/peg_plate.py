"""RH20T 53/4 cfg5. Width across a handle from 9702. Spring and rim inferred."""
from models import kit as K
from models.kit import model


@model
def peg_rim_plate(rgb, rise=0.):
    # At the teeth, slope inferred from the closing direction of the recorded jaws.
    mat = K.material('dish', rgb, .26)
    return [K.revolve('plate', [(0, .002), (.052, .002), (.053, 0), (.056, 0), (.057, .002),
                                (.066, .003), (.077, .005+rise), (.0842, .0115+rise),
                                (.0912, .03075+rise), (.0908, .0315+rise), (.0892, .0315+rise),
                                (.0888, .031+rise), (.0818, .01175+rise), (.076, .008+rise),
                                (.065, .006), (.056, .005), (0, .005)], mat, 96)]


@model
def spring_peg():
    red = K.material('red', (.82, .068, .115), .42)
    steel = K.material('wire', (.53, .5, .46), .39, .67)
    profile = [(-.024, .0006), (-.0234, 0), (-.0215, 0), (-.020, .0015), (-.018, .0021),
               (-.012, .0028), (-.006, .003), (0, .002), (.009, .003), (.023, .005),
               (.029, .006), (.031, .0065), (.031, .008), (.029, .0085), (.022, .0075),
               (.012, .0059), (.004, .005), (-.005, .006), (-.014, .0055), (-.023, .0045), (-.024, .004)]
    halves = []
    for side in [-1, 1]:
        arm = K.extrude('top' if side == 1 else 'bottom', K.subdivide(profile, .003), -.0055, .0055, red, axes='xzy')
        for i, x in enumerate([.026, .015, -.013]):
            K.cut(arm, K.move(K.revolve(f'slot{i}', [(0, 0), (.0021, 0), (.0021, .013), (0, .013)], red, 14), (x, 0, 0)))
        if side < 0:
            K.move(arm, rot=(180, 0, 0))
        halves.append(arm)
    pin = K.move(K.revolve('spring', [(0, -.0057), (.0026, -.0057), (.0026, .0057), (0, .0057)], steel, 20), rot=(90, 0, 0))
    return [*halves, pin], dict(top=dict(joint='hinge', axis=[0., 1., 0.], limits=[0., .395], q0=.111))


@model
def peg_table():
    return [K.box('cloth', (-.35, -.39, -.032), (.49, .39, 0), K.material('linen', (.72, .68, .61)), .003)]
