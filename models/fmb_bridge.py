"""Printed FMB puzzle pieces. Measurements estimated in metres from episode 800."""
from models import kit as K
from models.peg_board import _printed


@K.model
def fmb_green_bridge():
    # The feet extend sideways, leaving a narrow neck to take between the jaws.
    p = [(-.080, 0), (-.020, 0), (-.020, .080), (.020, .080),
         (.020, 0), (.080, 0), (.080, .050), (.030, .050),
         (.030, .110), (-.030, .110), (-.030, .050), (-.080, .050)]
    return [K.extrude('bridge', p, -.015, .015, _printed('jade', (.045, .70, .39)), .0006, 1, axes='xzy')]


@K.model
def fmb_red_board():
    m = _printed('red_base', (.93, .105, .105))
    board = K.box('board', (-.105, -.135, 0), (.105, .135, .050), m, .001, 2)
    for y, w in [(-.080, .052), (0, .082), (.080, .052)]:
        K.cut(board, K.box('slot', (-w, y-.017, .005), (w, y+.017, .060), m))
    return [board]


@K.model
def fmb_rail():
    return [K.box('rail', (-.015, -.115, 0), (.015, .115, .030),
                  _printed('gold', (1., .74, .035)), .0007, 1)]


@K.model
def fmb_fork(blue=False):
    m = _printed('navy', (.09, .23, .68)) if blue else _printed('violet', (.56, .35, .82))
    p = [(-.050, 0), (.050, 0), (.050, .100), (.020, .100),
         (.020, .045), (-.020, .045), (-.020, .100), (-.050, .100)]
    return [K.extrude('fork', p, -.015, .015, m, .0006, 1, axes='xzy')]
