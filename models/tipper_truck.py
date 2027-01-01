"""Take-apart tipper before hinge pins or wheels go in. Dimensions in mm."""
from models import kit as K


@K.model
def tipper_truck():
    orange = K.material('orange', (.99, .53, .085), .32)
    cab = [(31, 24), (96, 24), (96, 54), (74, 61), (69, 79), (31, 79)]
    out = [K.box('deck', (-.036, -.049, .010), (.036, .097, .024), orange),
           K.box('chassis', (-.026, -.044, .0001), (.026, .093, .010), orange),
           K.extrude('cab', K.mm(cab), -.034, .034, orange, axes='yzx'),
           K.box('roof', (-.029, .034, .079), (.029, .069, .082), orange),
           K.box('bumper', (-.036, -.051, .017), (.036, -.048, .028), orange)]
    for s in (-1, 1):
        out += [K.tube(f'pivot{s}', .004, .009, -.002, .002, orange, 36, (s*.020, -.035, .033), (0, 90, 0)),
                K.box(f'support{s}', K.mm((s*20-2, -41, 24)), K.mm((s*20+2, -29, 28)), orange)]
        for y in (-21, 71):
            out += [K.tube(f'axle{s}_{y}', .004, .008, -.012, .012, orange, 36, (s*.038, y*.001, .008), (0, 90, 0)),
                    K.box(f'boss{s}_{y}', K.mm((s*31-4, y-8, 8)), K.mm((s*31+4, y+8, 18)), orange)]
    return out


@K.model
def tip_bed():
    green = K.material('lime', (.49, .76, .12), .34)
    side = K.mm([(-15, 13), (55, 13), (55, 66), (0, 53), (-15, 39)])
    out = [K.box('floor', (-.042, -.015, .009), (.042, .055, .013), green),
           K.box('head', (-.042, .055, -.009), (.042, .059, .066), green)]
    for s in (-1, 1):
        x = s*25.1
        out += [K.tube(f'lug{s}', .004, .009, -.002, .002, green, 36, (x*.001, 0, 0), (0, 90, 0)),
                K.box(f'web{s}', K.mm((x-2, -6, 5)), K.mm((x+2, 6, 9)), green),
                K.extrude(f'side{s}', side, (s*40-2)*.001, (s*40+2)*.001, green, axes='yzx')]
    return out


@K.model
def toy_table():
    return [K.box('table', (-.55, -.45, -.036), (.55, .42, 0), K.material('ivory', (.85, .82, .73))),
            K.box('light', (-.52, -.47, 1.16), (.43, .50, 1.18), K.material('lamp', (1, 1, 1), emit=11.))]
