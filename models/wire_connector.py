"""Ten-way connector insert, socket and task board."""
from models import kit as K
from models.room import lamps

PINS = [(x, y) for x in (-.0045, .0045) for y in (-.014, -.007, 0, .007, .014)]
GUIDES = [(-.005, .021), (.003, -.021)]


def materials():
    return (K.material('nylon', (.655, .68, .68), .53),
            K.material('steel', (.64, .67, .7), .29, .65),
            K.material('ink', (.31, .21, .51)))


@K.model
def connector_insert():
    grey, metal, ink = materials()
    core = K.box('insert', (-.0135, -.023, 0), (.0135, .023, .025), grey, .00045, 2)
    pieces = [core]
    pin_prof = K.mm([(0, -7), (.94, -7), (1.25, -6.35), (1.25, 0), (0, 0)])
    for x, y in PINS:
        K.cut(core, K.disc('entry', .00285, .016, .028, metal, 16, (x, y, 0)))
        pieces += [K.disc('termination', .00272, .016, .0165, metal, 16, (x, y, 0)),
                   K.move(K.revolve('pin', pin_prof, metal, 16), (x, y, 0))]
    for x, y in GUIDES:
        pieces.append(K.disc('guide', .00165, -.009, 0, metal, 16, (x, y, 0)))
    for s in (-1, 1):
        y = s*.0285
        tab = K.box('ear', (-.017, y-.0035, .004), (.017, y+.0035, .007), metal, .0005, 2)
        for x in (-.0135, .0135):
            K.cut(tab, K.disc('lug', .0018, .002, .009, metal, 16, (x, y, 0)))
        pieces.extend([tab,
                       K.box('end', (-.008, y-.0035, .007), (.008, y+.0035, .020), grey, .0006, 2),
                       K.disc('screw', .00365, .020, .023, metal, 24, (0, y, 0)),
                       K.box('slot', (-.002, y-.0004, .023), (.002, y+.0004, .0232), grey)])
    return pieces + [K.box('dot', (.008, -.002, .025), (.012, .002, .0251), ink),
                     K.box('stripe', (-.0006, -.009, .025), (.0006, .008, .0251), ink)]


@K.model
def connector_socket():
    grey, metal, ink = materials()
    face = K.box('housing', (-.0135, -.024, -.014), (.0135, .024, 0), grey)
    for x, y in PINS:
        K.cut(face, K.disc('mouth', .0015, -.002, .001, grey, 16, (x, y, 0)))
        K.cut(face, K.disc('contact well', .00276, -.011, -.001, grey, 16, (x, y, 0)))
    for x, y in GUIDES:
        K.cut(face, K.disc('key', .0019, -.011, .001, grey, 16, (x, y, 0)))
    parts = [face,
             K.box('base', (-.017, -.032, -.027), (.017, .032, -.014), grey, .00065, 2),
             K.box('mark', (.0135, -.002, -.010), (.0136, .002, -.005), ink)]
    for y in (-.0285, .0285):
        for x in (-.0135, .0135):
            parts.append(K.disc('fastener', .0028, -.014, -.010, metal, 16, (x, y, 0)))
    return parts


@K.model
def connector_board():
    grey, metal, _ = materials()
    white = K.material('panel', (.94, .935, .89))
    black = K.material('rubber', (.1, .095, .095))
    parts = [K.box('table', (-.575, -.400, -.030), (.650, .720, 0), grey),
             K.box('plate', (-.226, .146, 0), (.234, .562, .014), white, .001, 2),
             K.box('park', (-.023, -.036, 0), (.023, .036, .005), white, .001, 2),
             K.box('rack', (-.074, .175, .014), (.062, .225, .020), metal),
             K.box('block', (-.113, .335, .014), (-.083, .374, .116), black, .003, 2)]
    for y in (-.029, .024):
        parts.append(K.box('ledge', (-.019, y, .005), (.019, y+.005, .021), white))
    for x in (-.048, -.005, .038):
        parts.extend([K.disc('boss', .010, .020, .026, metal, 48, (x, .200, 0)),
                      K.disc('post', .006, .026, .049, metal, 48, (x, .200, 0))])
    for x, y, r, h, m in [(-50, 431, 10, 42, metal), (161, 402, 12, 105, black),
                          (-140, 502, 8, 65, metal), (83, 502, 7, 49, metal),
                          (-93, -28, 31, 19, white), (34, -114, 20, 13, metal)]:
        parts.append(K.disc('neighbour', r*.001, .014 if y > 0 else 0, h*.001, m, 48, K.mm((x, y, 0))))
    return parts + lamps([(-.32, -.19), (.28, .35)], 1.06)
