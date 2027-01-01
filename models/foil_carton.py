"""Open foil carton and tightly wound roll. Dimensions in mm."""
from models import kit as K


@K.model
def kitchen_foil():
    silver, core = K.material('aluminium', (.73, .75, .79), .27, .75), K.material('kraft', (.60, .41, .28), .81)
    foil_prof = [(14, -150), (17, -150), *[(17, x) for x in range(-15, 31, 5)], (17, 150), (14, 150)]
    return [K.move(K.revolve('foil', K.mm(foil_prof), silver, 48), rot=(0, 90, 0)),
            K.tube('tube', .0125, .014, -.151, .151, core, 48, rot=(0, 90, 0))]


@K.model
def kitchen_carton():
    card, red = K.material('box', (.91, .84, .67), .63), K.material('ends', (.81, .07, .05), .45)
    return [K.box('base', (-.154, -.020, -.020), (.154, .020, -.019), card),
            K.box('front', (-.154, -.020, -.019), (.154, -.019, .019), card),
            K.box('back', (-.154, .019, -.019), (.154, .020, .019), card),
            *[K.box('end', K.mm((x, -19, -19)), K.mm((x+1.5, 19, 19)), red) for x in (-154, 152.5)],
            K.move(K.box('flap', (-.153, -.0005, 0), (.153, .0005, .040), card), (0, .0195, .019), (-62, 0, 0))]
