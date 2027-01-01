"""Clamp at the fixed end of the STUBA cord."""
from models import kit as K


@K.model
def cord_clamp():
    iron = K.material('iron', (.035, .034, .032))
    return [K.box('jaw', (-.046, -.013, 0), (-.012, .013, .024), iron, .002, 2),
            K.box('shoe', (-.015, -.009, .004), (0, .009, .012), iron, .001, 2)]
