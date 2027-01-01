"""P22_109 five burner cooktop. Dimensions in mm."""
from models import kit as K
from models.computer_and_scales import lamp, palette


def _finishes():
    return (K.material('hotplate', (.018, .015, .014), .46, .18),
            K.material('cast', (.39, .31, .23), .43, .4),
            K.material('inox', (.52, .47, .39), .36, .56))


@K.model
def centre_crown():
    _, cast, _ = _finishes()
    prof = [(7, -10), (30.8, -10), (30.8, 0), (46, 0), (46, 10), (41.4, 10), (41.4, 6), (7, 6)]
    cup = K.revolve('spreader', K.mm(prof), cast, 40)
    for x, y, r in ((37, 0, 4.1), (-26, -26, 3.3)):
        K.cut(cup, K.disc('pin_bore', r*.001, -.001, .008, cast, 20, (x*.001, y*.001, 0)))
    return [cup] + [K.move(K.box('port', (.0414, -.002, .010), (.046, .002, .015), cast), rot=(0, 0, i*7.5)) for i in range(48)]


@K.model
def black_enamel_cap():
    black = _finishes()[0]
    prof = [(0, 0), (37, 0), (37, -2.5), (40, -2.5), (40, 0), (47.5, 0), (48, .5), (48, 4.5), (47.5, 5), (0, 5)]
    return [K.revolve('cap', K.mm(prof), black, 64)]


@K.model
def five_burner_hob():
    black, cast, steel = _finishes()
    _, _, _, gold, white, _ = palette()
    cream, tile = K.material('worktop', (.83, .72, .52), .6), K.material('glaze', (.72, .75, .77), .3)
    well = [(0, 0), (60, 0), (53, 14), (31.5, 14), (31.5, 3), (0, 3)]
    parts = [lamp(), K.box('counter', (-.61, -.313, -.05), (.77, .345, -.005), cream, .004, 2),
             K.box('tiles', (-.645, .345, -.1), (.8, .37, .9), steel),
             K.box('hob', (-.35, -.275, -.005), (.35, .235, 0), steel, .002, 2),
             K.revolve('well', K.mm(well), steel, 40),
             K.disc('ceramic', .00325, .014, .0194, white, 48, (.037, 0, 0)),
             K.disc('tip', .0013, .0194, .022, steel, 48, (.037, 0, 0)),
             K.disc('sensor', .0025, .014, .0195, gold, 48, (-.026, -.026, 0))]
    for x, y, r in ((-227, -136, 24), (-227, 103, 35), (222, 106, 35), (222, -124, 47)):
        at = (x*.001, y*.001, 0)
        parts += [K.disc('seat', (r+11)*.001, 0, .011, steel, 48, at, bevel=.002, segments=2),
                  K.disc('head', (r-3)*.001, .011, .024, cast, 48, at, bevel=.001, segments=2),
                  K.disc('cover', r*.001, .024, .029, black, 48, at, bevel=.001, segments=2)]
    for x in range(-100, 101, 50):
        parts += [K.disc('knob', .016, 0, .018, black, 48, (x*.001, -.242, 0), bevel=.002, segments=2),
                  K.box('tab', K.mm((x-4, -261, 16)), K.mm((x+4, -228, 25)), black, .002, 2)]
    for x in range(-645, 790, 120):
        for z in range(0, 725, 120):
            parts.append(K.box('tile', K.mm((x, 342, z)), K.mm((x+118, 345, z+118)), tile, .001, 2))
    parts.append(K.box('rack', (.365, -.196, -.005), (.544, .163, 0), black, .002, 2))
    parts += [K.box('edge', K.mm((x-3, -196, 0)), K.mm((x+3, 163, 26)), black, .001, 2) for x in (371, 538)]
    parts += [K.box('rib', K.mm((375, y, 0)), K.mm((535, y+4, 3)), black, .001, 2) for y in range(-180, 150, 12)]
    parts += [K.box('tine', K.mm((x-2, y-2, 0)), K.mm((x+2, y+2, 50)), black, .001, 2) for y in (-97.3, -83.7) for x in (425, 475)]
    parts += [K.box('stop', K.mm((x-2, -100, 0)), K.mm((x+2, -80, 50)), black, .001, 2) for x in (400, 500)]
    return parts
