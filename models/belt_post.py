"""Barrier from the belt scene. Source spindle rotates."""
from models import kit as K


@K.model
def belt_post(source, mouth=False):
    yellow, black = K.material('post', (.95, .74, .04)), K.material('black', (.08, .08, .085))
    parts = [K.revolve('foot', [(0, 0), (.165, 0), (.165, .010), (.060, .018), (0, .018)], black, 64),
             K.tube('tube', .0303, .0318, .018, .790, yellow, 48),
             K.tube('bottom', 0, .034, .790, .798, black, 48),
             K.revolve('cap', [(0, .882), (.034, .882), (.034, .895), (.031, .9), (0, .9)], black, 48)]
    shell = K.tube('shell', .031, .034, .798, .882, yellow, 64)
    if source:
        if mouth:
            # Two cheeks bear on the end of the grip, leaving an 8 mm throat.
            for side, y in enumerate((11, 26)):
                parts.append(K.box(f'cheek{side}', K.mm((-50, y, 811)), K.mm((-14, y+7, 869)), black))
        K.cut(shell, K.box('exit', (-.038, .018, .811), (-.014, .026, .869), black))
        parts += [K.tube('flange', .0136, .029, .798, .81495, black, 48),
                  K.tube('hub', 0, .0136, .798, .882, black, 48)]
        return parts + [shell], dict(hub=dict(joint='hinge', axis=[0., 0., 1.], limits=[-2., 65.], q0=0.))
    parts.append(K.box('stop', (.031, -.012, .798), (.046, .012, .806), black))
    for s in (-1, 1):
        y = 10.5*s
        parts += [K.box(f'rail{s}', K.mm((32, y-1.5, 806)), K.mm((46, y+1.5, 875)), black),
                  K.box(f'lip{s}', K.mm((41, s*6.25-2.75, 806)), K.mm((46, s*6.25+2.75, 875)), black)]
    return parts + [shell]


@K.model
def belt_buckle():
    mat = K.material('buckle', (.065, .067, .07))
    return [K.box('tongue', (-.0025, -.008, 0), (.0025, .008, .060), mat),
            K.box('neck', (.0025, -.0025, 0), (.010, .0025, .060), mat),
            K.box('grip', (.010, -.009, -.002), (.026, .009, .062), mat, .0015, 2)]


@K.model
def belt_bench():
    from models.room import lamps
    return [K.box('top', (-.5, -.8, -.05), (1.2, .8, 0), K.material('ivory', (.84, .81, .76))),
            K.box('wall', (1.21, -2, -.8), (1.23, 2, 1.5), K.material('wall', (.87, .86, .85)))] + lamps(
                [(-.23, -.2), (.50, .31), (1.06, -.18)], 1.7)
