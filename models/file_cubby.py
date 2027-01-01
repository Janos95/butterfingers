"""File cubby. Dimensions in mm."""
from models import kit as K


@K.model
def cubby():
    grey, red = K.material('grey', (.58, .54, .51)), K.material('veneer', (.44, .21, .15))
    specs = (('base', (-515, -305, -25), (515, 305, 0), grey), ('back', (-438, 279, 0), (438, 297, 625), grey),
             ('left', (-438, 62, 0), (-420, 279, 625), grey), ('right', (270, 62, 0), (288, 279, 625), grey),
             ('shelf', (-420, 62, 328), (270, 279, 346), red), ('partition', (-75, 62, 346), (-57, 279, 625), grey),
             ('top', (-438, 62, 625), (438, 279, 643), grey))
    vase = K.move(K.revolve('vase', K.mm([(0, 0), (36, 0), (36, 167), (32, 167), (32, 6), (0, 6)]),
                            K.material('ceramic', (.91, .9, .82)), 32), (.364, .094, 0))
    return [K.box(n, K.mm(lo), K.mm(hi), m) for n, lo, hi, m in specs] + [vase]
