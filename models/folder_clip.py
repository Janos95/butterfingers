"""Open red lever file. Dimensions in millimetres."""
from models import kit as K
from models.teal_stapler import block


@K.model
def red_lever_file():
    red = K.material('red vinyl', (.78, .09, .18))
    crease = K.material('spine', (.58, .045, .12))
    metal = K.material('nickel', (.76, .78, .8), .28, .78)
    dark = K.material('steel', (.44, .45, .48), .36, .72)
    parts = [K.extrude('folder', K.rounded_rect((-.163, -.232), (.163, .250), .005), 0, .0015, red),
             block('fold', (-163, 20, 1.5), (163, 33, 1.9), crease),
             block('mount', (-50, -3, 1.5), (50, 16, 3), dark, .4)]
    for x in (-39, 39):
        parts.extend([block('ear', (x-2, -3, 3), (x+2, 8, 14), metal, 1),
                      block('rivet', (x-3, 9, 3), (x+3, 14, 4), metal, .45)])
    jaw = K.group('clip', [
        block('plate', (-35, -26, -3), (35, 0, 0), metal, 1),
        block('lip', (-34, -26, -9.5), (34, -22, -3), dark, .65),
        block('axle', (-40, -2, -2), (40, 2, 2), dark, 1.5),
        block('paddle', (-32, -24, 0), (32, -10, 3), metal, 1.3)])
    jaw.location = (0, 0, .011)
    return parts+[jaw], dict(clip=dict(joint='hinge', axis=[-1., 0., 0.], limits=[0., .5], q0=.5))
