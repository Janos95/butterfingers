"""Cupboard at HD-EPIC P03, top shelf. Dimensions in mm."""
from models import kit as K
from models.computer_and_scales import palette


@K.model
def mesh_infuser():
    satin, steel = K.material('mesh', (.28, .26, .23), .57, .64), K.material('rim', (.61, .57, .5), .24, .71)
    return [K.revolve('basket', K.mm([(0, 0), (27.5, 0), (29, 1.5), (29, 77), (28, 77), (28, 2), (0, 2)]), satin, 48),
            K.tube('rolled', .028, .035, .077, .079, steel, 48),
            K.tube('hem', .0289, .0291, .003, .006, steel, 48)]


@K.model
def mint_teapot():
    green, steel = K.material('mint', (.28, .61, .47), .25), palette()[1]
    pot_p = [(0, 0), (51, 0), (60, 6), (64, 18), (64, 77), (60, 90), (49, 101),
             (39, 104), (30.4, 104), (30.4, 95), (47, 92), (57, 76), (57, 10), (0, 10)]
    lid_p = [(0, 106.5), (41, 106.5), (42, 108), (41, 110), (30, 113), (0, 114)]
    pot, lid = K.revolve('pot', K.mm(pot_p), green, 48), K.revolve('lid', K.mm(lid_p), steel, 48)
    K.join(lid, K.box('strap', (-.018, .036, .107), (-.010, .046, .1095), steel))
    K.move(lid, (.014, -.044, -.1065))
    lid.location = (-.014, .044, .1065)
    spout = K.sweep('spout', [(.052, 0, .047), (.073, 0, .056), (.09, 0, .078), (.099, 0, .098)], K.circle(.012, 24), green, up=(0, 1, 0))
    handle = K.sweep('handle',
                     [(-.055, 0, .081), (-.084, 0, .09), (-.097, 0, .08), (-.096, 0, .047), (-.061, 0, .024)],
                     K.circle(.007, 20), green, up=(0, 1, 0))
    return [pot, lid, spout, handle, K.box('hinge', (-.022, .041, .094), (-.008, .048, .108), steel, .001, 2)], dict(
        lid=dict(joint='hinge', origin=[-.014, .044, .1065], axis=[-.95292578, -.30320366, 0], limits=[0, 1.71], q0=1.71))


@K.model
def top_cupboard():
    black, steel, _, gold, white, red = palette()
    porcelain, light = K.material('china', (.076, .024, .026), .36), K.material('kitchen_light', (1, .938, .86), .5, emit=10.)
    a = [K.box('shelf', (-.264, -.107, -.019), (.242, .222, 0), white, .001, 2),
         K.box('ceiling', (-.264, -.107, .324), (.242, .222, .343), white, .001, 2),
         K.box('back', (-.264, .215, 0), (.242, .230, .324), white),
         K.box('lamp', (-.55, -.9, .43), (.55, -.85, .98), light),
         K.box('diffuser', (-.238, -.104, .322), (.211, .081, .323), K.material('under_shelf', (1, .96, .92), .5, emit=2.6)),
         K.box('floor', (-1.2, -1.1, -1.48), (1.2, 1.2, -1.44), black)]
    a += [K.box('panel', K.mm((x, -107, -630)), K.mm((x+18, 222, 343)), white) for x in (-282, 242)]
    a += [K.box('stay', K.mm((x, 190, 300)), K.mm((x+33, 215, 324)), steel, .002, 2) for x in (-214, 176)]
    mug_p = [(0, 0), (37, 0), (42, 6), (44, 91), (40, 91), (37, 7), (0, 7)]
    moka_p = [(0, 0), (47, 0), (37, 66), (34, 72), (43, 143), (46, 149), (37, 153), (0, 157)]
    a += [K.move(K.revolve('mug', K.mm(mug_p), porcelain, 48), (-.181, .029, 0)),
          K.move(K.revolve('moka', K.mm(moka_p), steel, 8), (.162, .009, 0)),
          K.disc('knob', .010, .157, .174, black, 48, (.162, .009, 0), bevel=.002, segments=2),
          K.disc('belt', .038, .066, .075, black, 48, (.162, .009, 0)),
          K.box('grip', (.201, -.001, .128), (.233, .013, .139), black, .004, 2),
          K.box('grip', (.222, -.001, .071), (.234, .013, .130), black, .004, 2)]
    a += [K.box('tea', K.mm((x, -52, -193)), K.mm((x+68, 50, -49)), red if x == -139 else gold, .003, 2) for x in (-139, -24, 85, 162)]
    return a
