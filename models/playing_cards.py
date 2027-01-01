"""Playing cards for turn_onto_ten: own drawings, poker size 63 x 88 mm, .30 mm. Sheets take them as `faces`, the cards that stay on the table as boards."""
from models import kit as K
from models.card_faces import picture

def _material(kind):
    path = K.TEX/f'copier_card_{kind}.png'
    picture(kind).save(path)
    return K.material('card_'+kind, (1, 1, 1), .55, image=path)


@K.model
def playing_card(kind='ten', n=1, under='back'):
    """n cards on each other as one board; its upper side shows `kind`, its lower side `under`."""
    lo, hi = (-.0315, -.044), (.0315, .044)
    ob = K.extrude('card', K.rounded_rect(lo, hi, .003, 4), 0, .0003*n, _material('back'))
    if kind != 'back': K.paint(ob, _material(kind), lambda p, m: m.z > .5)
    if under != 'back': K.paint(ob, _material(under), lambda p, m: m.z < -.5)
    K.paint(ob, K.material('card_edge', (.9, .89, .86), .7), lambda p, m: abs(m.z) < .5)
    K.fit_uv(ob, lo, hi)
    return [ob]


@K.model
def card_table(x0=-.55, x1=.45, y0=-.32, y1=.42, blue_grey=False):
    """A four-legged table in black stain or blue-grey paint."""
    wood = (K.material('blue_grey', (.36, .48, .54), .72) if blue_grey else
            K.material('black_wood', (.075, .062, .058), .42))
    parts = [K.extrude('top', K.rounded_rect((x0, y0), (x1, y1), .012, 4), -.030, 0, wood, .0015, 2)]
    for x in (x0+.05, x1-.05):
        for y in (y0+.05, y1-.05): parts.append(K.box(f'leg{x:.1f}{y:.1f}', (x-.03, y-.03, -.75), (x+.03, y+.03, -.030), wood))
    return parts
