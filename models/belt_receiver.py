"""Receiving post of barrier_belt_to_post: belt_post with rails and lips that stand in the stop."""
from models import kit as K


@K.model
def belt_receiver():
    yellow, black = K.material('post', (.95, .74, .04)), K.material('black', (.08, .08, .085))
    parts = [K.revolve('foot', [(0, 0), (.165, 0), (.165, .010), (.060, .018), (0, .018)], black, 64),
             K.tube('tube', .0303, .0318, .018, .790, yellow, 48),
             K.tube('bottom', 0, .034, .790, .798, black, 48),
             K.revolve('cap', [(0, .882), (.034, .882), (.034, .895), (.031, .9), (0, .9)], black, 48),
             K.tube('shell', .031, .034, .798, .882, yellow, 64),
             K.box('stop', (.031, -.012, .798), (.046, .012, .806), black)]
    for s in (-1, 1):  # begin below stop top so a tongue resting on the stop slips under them
        parts += [K.box(f'rail{s}', K.mm((32, s*10.5-1.5, 800)), K.mm((46, s*10.5+1.5, 875)), black),
                  K.box(f'lip{s}', K.mm((41, s*6.25-2.75, 800)), K.mm((46, s*6.25+2.75, 875)), black)]
    return parts
