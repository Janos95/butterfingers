"""Double sink and high tap, EgoHome 5f7119776636_001."""
from models import kit as K


@K.model
def tap_sink():
    pale, black = K.material('breaker_stone', (.92, .88, .82), .56), K.material('breaker_basin', (.09, .085, .088), .45)
    charcoal = K.material('breaker_tap', (.13, .13, .15), .3, .6)
    boxes = (('ledge', (-650, -67, -33), (650, 215, 0), pale), ('divider', (-14, -477, -180), (14, -67, 0), pale),
             ('bowls', (-400, -477, -200), (400, -67, -180), black), ('edge', (-650, -565, -180), (650, -477, 0), pale),
             ('side', (-650, -477, -180), (-400, -67, 0), pale), ('side', (400, -477, -180), (650, -67, 0), pale),
             ('wall', (-400, -477, -180), (-396, -67, 0), black), ('wall', (396, -477, -180), (400, -67, 0), black),
             ('back', (-400, -71, -180), (400, -67, -33), black), ('front', (-400, -477, -180), (400, -473, -1), black))
    parts = [K.box(n, K.mm(lo), K.mm(hi), m) for n, lo, hi, m in boxes]
    post_prof = [(0, 0), (.021, 0), (.021, .003), (.020, .004), (.020, .024), (.020, .05),
                 (.020, .098), (.018, .145), (.015, .16), (0, .16)]
    line = K.smooth([(0, 0, .154), (0, 0, .29), (0, -.035, .37), (0, -.14, .39), (0, -.21, .34), (0, -.21, .25)], 8)
    parts += [K.revolve('post', post_prof, charcoal, 40),
              K.tube('tap', 0, .016, 0, .05, charcoal, 20, (0, 0, .098), (0, 90, 0)),
              K.box('lever', (.044, -.006, .094), (.052, .006, .187), charcoal, .002, 2),
              K.sweep('spout', line, K.circle(.012, 16), charcoal, (1, 0, 0)),
              K.tube('nozzle', 0, .022, 0, .085, charcoal, 24, (0, -.21, .20))]
    return parts
