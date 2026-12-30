"""The receiving post of barrier_belt_to_post: belt_post with rails and lips that stand in the stop."""
from models import kit as K
from models.belt_post import mm


@K.model
def belt_receiver():
    yellow = K.material('post', (.95, .74, .04)); black = K.material('black', (.08, .08, .085))
    parts = [K.revolve('foot', [(0, 0), (.165, 0), (.165, .010), (.060, .018), (0, .018)], black, 64), K.revolve('tube', [(.0303, .018), (.0318, .018), (.0318, .790), (.0303, .790)], yellow, 48),
             K.revolve('bottom', [(0, .790), (.034, .790), (.034, .798), (0, .798)], black, 48), K.revolve('cap', [(0, .882), (.034, .882), (.034, .895), (.031, .9), (0, .9)], black, 48),
             K.revolve('shell', [(.031, .798), (.034, .798), (.034, .882), (.031, .882)], yellow, 64), mm('stop', (31, -12, 798), (46, 12, 806), black)]
    for s in (-1, 1):                                    # they begin below the top of the stop: with a face at its height, a tongue that rests on it slips under them
        parts.append(mm(f'rail{s}', (32, s*10.5-1.5, 800), (46, s*10.5+1.5, 875), black))
        parts.append(mm(f'lip{s}', (41, s*6.25-2.75, 800), (46, s*6.25+2.75, 875), black))
    return parts
