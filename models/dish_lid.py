"""Loaded lower dishwasher basket."""
from models import kit as K
from models.room import lamps


@K.model
def dish_glass_lid():
    glass = K.material('glass', (.66, .78, .82), .16, clear=.72)
    metal = K.material('metal', (.62, .62, .6), .35, .63)
    black = K.material('grip', (.14, .12, .11))
    return [K.disc('glass', .079, -.002, .002, glass, 40),
            K.tube('rim', .078, .086, -.004, .004, metal, 40),
            K.disc('washer', .022, .002, .005, metal),
            K.disc('post', .013, .005, .015, black, 24),
            K.disc('knob', .023, .015, .041, black, 32)]


@K.model
def dish_pan():
    black = K.material('dark', (.15, .14, .12), .47)
    base = K.material('base', (.59, .48, .37), .53, .38)
    return [K.revolve('pot', K.mm([(77, 0), (81, 0), (74, 72), (0, 72), (0, 69), (70, 69)]), black, 24),
            K.disc('bottom', .065, .072, .075, base, 24)]


@K.model
def dish_sieve():
    metal = K.material('perforated', (.63, .64, .62), .61, .42)
    return [K.revolve('sieve', K.mm([(0, 0), (34, 0), (55, 43), (55, 47), (52, 47), (31, 3), (0, 3)]), metal, 24),
            K.box('handle', (.051, -.005, .041), (.130, .005, .046), metal)]


@K.model
def oven_sheet():
    dark = K.material('sheet', (.21, .16, .135), .43, .38)
    return [K.box(n, K.mm(lo), K.mm(hi), dark) for n, lo, hi in [
        ('bottom', (-150, -104, 0), (150, 104, 3)),
        ('front', (-150, -104, 3), (150, -99, 28)),
        ('back', (-150, 99, 3), (150, 104, 28)),
        ('side', (-150, -99, 3), (-146, 99, 28)),
        ('side', (146, -99, 3), (150, 99, 28)),
    ]]


@K.model
def lower_rack():
    metal = K.material('rack', (.57, .59, .62), .45, .54)
    enamel = K.material('enamel', (.89, .9, .88))
    dark = K.material('handle', (.12, .14, .16))
    blue = K.material('glaze', (.12, .31, .44))
    p = [K.box(n, K.mm(lo), K.mm(hi), m, r*.001, 2) for n, lo, hi, m, r in [
        ('floor', (-1440, -1240, -790), (1440, 1240, -730), dark, 0),
        ('door', (-286, -336, -42), (286, 320, -20), metal, 4),
        ('liner', (-242, -236, -19), (242, 255, -7), dark, 0),
        ('handle', (-240, -243, -5), (240, -233, 57), metal, 0),
        ('rim', (-235, 247, 0), (235, 255, 125), metal, 0),
        ('tub', (-279, 268, -34), (279, 291, 372), dark, 0),
    ]]
    for x in (-244, 238):
        p.append(K.box('side', K.mm((x, -240, -8)), K.mm((x+6, 254, 103)), metal))
    for x in range(-221, 231, 34):
        p.append(K.box('rail', K.mm((x, -235, -7)), K.mm((x+4, 253, 0)), metal))
    for y in (-193, -129, -54, 11, 81, 178, 238):
        p.append(K.box('cross', K.mm((-241, y, -12)), K.mm((241, y+4, -7)), metal))
    # Top wires under the pan; the two tines beside the plate constrain the rim below the knob.
    for y in (24, 131, 189):
        p.append(K.box('wire', K.mm((-236, y, 77)), K.mm((119, y+4, 82)), metal))
        for x in (-220, -135, -50, 35, 107):
            p.append(K.disc('peg', .002, 0, .078, metal, 8, K.mm((x, y+2, 0))))
    for x in (81, 109, 137, 166, 196, 225):
        for y in (-174, -77):
            p.append(K.disc('tine', .0025, 0, .079, metal, 10, K.mm((x, y, 0))))
    plate_prof = K.mm([(0, 0), (90, 0), (125, 17), (125, 22), (88, 6), (0, 6)])
    band_prof = K.mm([(111, 15.6), (119, 19.2), (119, 20.2), (111, 16.6)])
    for x in (.166, .196, .226):
        plate = K.revolve('plate', plate_prof, enamel, 32)
        band = K.revolve('stripe', band_prof, blue, 32)
        p.extend(K.move(o, (x, -.088, .125), (0, -90, 0)) for o in (plate, band))
    return p + lamps([(-.22, -.4), (.26, .12)], 1.15)
