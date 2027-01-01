"""A folding chair in its open pose. Origin at the rear seat pivot, facing +X."""
from math import radians
from models import kit as K


@K.model
def black_folding_chair():
    vinyl = K.material('midnight_vinyl', (.135, .15, .17), .39)
    tube = K.material('chair_enamel', (.095, .105, .12), .32, .38)
    rivet = K.material('chair_rivet', (.48, .49, .52), .25, .75)

    def pipe(name, a, b, radius=.012, mat=tube):
        return K.sweep(name, [a, b], K.circle(radius, 16), mat, (1, 0, 0))

    back = K.extrude('back', K.rounded_rect((-.211, .185), (.211, .384), .048, 8),
                     -.014, .014, vinyl, .006, 3, axes='yzx')
    frame = [K.move(back, (-.026, 0, 0), (0, -8, 0)),
             pipe('rail', (-.012, -.21, -.33), (-.012, .21, -.33))]
    cushion = K.extrude('pad', K.rounded_rect((-.012, -.195), (.38, .195), .048, 8),
                        -.016, .016, vinyl, .007, 3)
    deck = [cushion]
    legs = [pipe('brace', (0, -.17, -.30), (0, .17, -.30))]
    for s in (-1, 1):
        y = s*.21
        frame.extend([
            K.sweep('stile', [(-.015, y, -.423), (0, y, 0), (-.05, y, .20), (-.073, y, .342)],
                    K.circle(.012, 16), tube, (0, 1, 0)),
            K.box('shoe', (-.063, y-.016, -.437), (.091, y+.016, -.415), tube, .008),
            pipe('pivot', (0, s*.18, 0), (0, s*.226, 0), .008, rivet)])
        deck.append(K.box('lug', (.292, s*.151-.005, -.047), (.328, s*.151+.005, -.013), vinyl, .004))
        legs.extend([pipe('leg', (0, s*.17, 0), (0, s*.17, -.399)),
                     pipe('cap', (0, s*.17, -.401), (0, s*.17, -.374), .014),
                     pipe('pin', (0, s*.143, 0), (0, s*.186, 0), .007)])
    seat = K.group('seat', deck)
    feet = K.group('front', legs)
    feet.location = (.31, 0, -.036)
    return frame+[seat, feet], dict(
        seat=dict(joint='hinge', axis=[0., -1., 0.], limits=[0., radians(83)]),
        front=dict(joint='hinge', on='seat', axis=[0., 1., 0.], limits=[0., radians(90)]))
