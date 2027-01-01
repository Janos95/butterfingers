"""Folding bench."""
from models import kit as K


@K.model
def folding_bench():
    m = K.material('laminate', (.79, .80, .80))
    return [K.box('desk', (-.6, -.42, -.032), (.6, .5, 0), m),
            K.box('wall', (-1.6, .51, -.75), (1.6, .54, 1.6), m)]
