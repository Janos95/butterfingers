"""Capsule brewer with folding cup shelf."""
from math import pi, radians
from models import kit as K
from models.room import lamps


@K.model
def tall_mug():
    glaze = K.material('ceramic', (.88, .9, .94), .22)
    stripe = K.material('print', (.2, .52, .54))
    shell = K.revolve('beaker', K.mm([(0, 0), (37, 0), (41, 22), (41, 105), (38, 105), (38, 6), (0, 6)]), glaze, 48)
    return [shell,
            K.box('handle', (.066, -.007, .024), (.078, .007, .090), glaze, .003, 2),
            K.box('top', (.040, -.007, .084), (.073, .007, .094), glaze, .002, 2),
            K.box('foot', (.040, -.007, .020), (.073, .007, .030), glaze, .002, 2),
            K.tube('print', .041, .0411, .039, .049, stripe, 48)]


@K.model
def bronze_pod():
    m = K.material('coffee', (.58, .29, .16), .34, .52)
    foil = K.material('foil', (.84, .82, .77), .4, .6)
    return [K.disc('rim', .0185, 0, .0012, foil, 32),
            K.revolve('cup', K.mm([(0, 1.2), (15, 1.2), (13, 13), (13, 27), (10, 29), (0, 29)]), m, 32)]


@K.model
def capsule_brewer():
    b = K.material('ebony', (.107, .12, .15), .32)
    m = K.material('metal', (.49, .51, .55), .35, .59)
    wood = K.material('oak', (.63, .45, .32))
    green = K.material('label', (.24, .4, .1))
    ivory = K.material('porcelain', (.9, .91, .9))
    p = [K.box('counter', (-.610, -.610, -.030), (.610, .410, 0), wood),
         K.box('wall', (-.620, .380, 0), (.620, .410, .750), ivory),
         K.box('carton', (-.227, .076, 0), (-.091, .248, .147), ivory, .002, 2),
         K.box('top', (-.228, .075, .147), (-.090, .249, .153), green, .001, 2),
         K.disc('frother', .045, 0, .152, b, 48, (.198, .073, 0)),
         K.disc('ring', .046, .146, .161, m, 48, (.198, .073, 0)),
         K.box('base', (-.052, .008, 0), (.052, .246, .178), b, .005, 2),
         K.box('head', (-.050, -.042, .159), (.050, .242, .181), b, .004, 2),
         K.box('spout', (-.014, -.060, .140), (.014, -.039, .180), m, .003, 2),
         K.box('face', (-.049, -.040, .181), (.049, .008, .222), b, .004, 2),
         K.box('rear', (-.049, .043, .181), (.049, .238, .222), b, .004, 2)]
    for s in (-1, 1):
        x = s*.031
        p.extend([K.box('guide', (x-.015, .008, .181), (x+.015, .038, .222), m),
                  K.box('rail', (x-.011, .038, .181), (x+.011, .043, .222), b),
                  K.disc('button', .007, .222, .224, ivory, 48, (s*.018, .177, 0))])
    # The opening is wider only at the thin foil flange.
    shelf = K.group('shelf', [K.box('lip', (-.047, -.091, -.004), (.047, 0, .001), m, .001, 2)]
                    + [K.box('slat', K.mm((i-1, -87, 1)), K.mm((i+1, -6, 2)), m) for i in range(-40, 41, 8)])
    bail = K.group('lever', [K.box('bar', (-.065, -.164, -.007), (.065, -.150, .007), b, .003, 2),
                             K.box('shutter', (-.044, -.087, -.006), (.044, -.018, 0), b, .001, 2)]
                   + [K.box('arm', (s*.060-.005, -.158, -.006), (s*.060+.005, 0, .006), b, .002, 2) for s in (-1, 1)]
                   + [K.box('bridge', (-.060, -.056, -.005), (.060, -.043, .004), b)])
    return p + [shelf, bail] + lamps([(-.29, -.34), (.34, -.2)], 1.14), dict(
        shelf=K.hinged(shelf, (0, 0, .039), (0, pi/2), axis=(-1, 0, 0)),
        lever=K.hinged(bail, (0, .082, .230), (0, radians(88)), axis=(-1, 0, 0)))
