"""HomER v2 #758, bottom of the notebook. All distances in mm."""
import numpy as np

from models import kit as K
from models.computer_and_scales import lamp, palette


def _shell():
    return K.material('graphite_case', (.047, .051, .061), .53)


@K.model
def service_notebook():
    black, steel, green, _, white, _ = palette()
    grey, p = _shell(), []
    b = lambda n, x, y, z, X, Y, Z, m=grey, r=0: p.append(K.box(n, K.mm((x, y, z)), K.mm((X, Y, Z)), m, r*.001, 2))
    b('lid', -171, -60, 0, 171, 111, 17, black, 1)
    b('left', -171, -110, 0, -98, -60, 26, grey, 1)
    b('right', 98, -110, 0, 171, -60, 26, grey, 1)
    b('shell', -171, -60, 17, 33, 111, 26)
    b('bridge', 37, -60, 17, 115, -36, 26)
    b('back', 37, 10, 17, 115, 111, 26)
    b('right_edge', 115, -60, 17, 171, 111, 26)
    b('board', 37, -36, 17, 115, 10, 18, green)
    for y in (-36, 3):
        b('ledge', 37, y, 18, 115, y+7, 23.5)
    b('seat', 108, -29, 18, 115, 3, 23.5)
    b('socket', 45, -29, 18, 50, 3, 18.6, black)
    b('end', 42, -29, 18, 45, 3, 23.5, black)
    p.append(K.extrude('hood', K.mm([(45, 19.9), (45.8, 19.9), (49, 22.5), (49, 23.5), (45, 23.5)]), -.029, .003, black, axes='xzy'))
    for y in (-29, 2.3):
        b('key', 45, y, 18.6, 51, y+.7, 21.2, black)
    b('rear_rest', 93, -28, 18, 100, 2, 18.6, black)
    for y in (-33, 1):
        b('lip', 33, y, 24.86, 37, y+6, 26, black)
    # Pockets for the two tongues below the edge of the hatch.
    b('sill', 33, -60, 17, 37, 111, 23.5)
    for lo, hi in ((-60, -33), (-27, 1), (7, 111)):
        b('trim', 33, lo, 23.5, 37, hi, 26)
    b('drive_cage', -149, 22, 26, -56, 92, 26.6, steel)
    for x in range(-140, -55, 16):
        for y in range(30, 91, 15):
            p.append(K.disc('dimple', .004, .0266, .0267, black, 48, (x*.001, y*.001, 0)))
    b('label', 30, 41, 26, 113, 73, 26.15, white)
    for y in (48, 52, 56, 65):
        b('ink', 36, y, 26.15, 87, y+1, 26.24, black)
    for x in range(-76, -26, 4):
        b('vent', x, -37, 26, x+2, -14, 26.1, black)
    b('dock', -46, -47, 26, 37, -39, 26.5, steel)
    b('port', -44, -46, 26.5, 35, -40, 26.7, black)
    joints = {}
    for s, n in ((-1, 'left_lock'), (1, 'right_lock')):
        for y in (-94, 94):
            p.append(K.disc('foot', .006, .026, .0275, black, 48, (s*.157, y*.001, 0)))
        a = np.array([(100, -97), (100, -87), (95.6, -87), (95.6, -90), (98, -97)], float)
        a[:, 0] *= s
        p.append(K.extrude(n, a[::s]*.001, .008, .014, steel))
        joints[n] = dict(joint='slide', axis=[s, 0, 0], limits=[0, .0026], q0=0.)
    return p, joints


@K.model
def mini_radio_board():
    black, steel, green, gold, white, _ = palette()
    return [K.box('pcb', (-.0255, -.015, 0), (.0255, .015, .001), green),
            K.box('can', (-.018, -.013, .001), (.021, .013, .0036), steel, .0003, 2),
            K.box('label', (-.016, -.011, .0036), (.019, .011, .0037), white),
            *[K.box('ink', K.mm((-12, y, 3.7)), K.mm((9, y+1, 3.76)), black) for y in (-7, -4, 0, 7)],
            *[K.disc('antenna', .0012, .001, .0028, gold, 48, (.023, y*.001, 0)) for y in (-11, 11)],
            *[K.box('gold', K.mm((-25.5, y, 1)), K.mm((-21, y+1, 1.06)), gold) for y in range(-14, 15, 2) if y != 8]]


@K.model
def wireless_hatch():
    black = palette()[0]
    return [K.box('cover', (-.038, -.0224, 0), (.038, .0224, .0024), _shell(), .00045, 2),
            *[K.box('tongue', K.mm((-41, y, .12)), K.mm((-37, y+5, 1.15)), black) for y in (-19.5, 14.5)],
            *[K.box('grid', K.mm((-17, y, 2.4)), K.mm((5, y+1.1, 2.5)), black) for y in range(-12, 14, 3)],
            K.disc('bore', .0024, .0024, .0025, black, 48, (.034, 0, 0))]


@K.model
def notebook_cells():
    black, _, _, gold, _, _ = palette()
    cell = K.material('wrap', (.026, .47, .54), .5)
    p = [K.box('tray', (-.094, -.023, 0), (.094, .023, .002), black),
         K.box('front', (-.094, -.023, .002), (.094, -.021, .020), black),
         K.box('rear', (-.094, .021, .002), (.094, .023, .020), black)]
    for s in (-1, 1):
        x = 94 if s == 1 else -97
        p += [K.box('rim', K.mm((x, y, 0)), K.mm((x+3, Y, 20)), black) for y, Y in ((-23, -14), (0, 23))]
        for i in (-1, 0, 1):
            c = K.disc('cell', .009, -.0306, .0306, cell, 48, rot=(0, 90, 0), bevel=.0005, segments=2)
            p.append(K.move(c, (i*.062, s*.0095, .011)))
    return p + [K.box('strap', (-.032, -.011, .0197), (-.027, .011, .020), gold)]


@K.model
def notebook_pack_shell():
    black, _, _, _, white, _ = palette()
    p = [K.box('top', (-.097, -.0248, 0), (.097, .0248, .0024), _shell(), .0006, 2),
         K.box('label', (-.078, -.015, .0024), (.038, .015, .00255), black)]
    p += [K.box('edge', K.mm((-96, y, -3)), K.mm((96, y+1.3, .5)), black) for y in (-24.8, 23.5)]
    p += [K.box('key', K.mm((x, -4, -2.8)), K.mm((x+2, -1, .15)), black) for x in (-96, 94)]
    p += [K.box('print', K.mm((-69, y, 2.55)), K.mm((-7, y+.6, 2.6)), white) for y in range(-10, 12, 4)]
    return p


@K.model
def notebook_worktop():
    black, steel, _, _, white, red = palette()
    return [lamp(), K.box('counter', (-.52, -.4, -.028), (.52, .38, 0), white, .004, 2),
            K.box('fill', (-.22, .158, .82), (.34, .42, .832), K.material('desk_lamp', (.88, .94, 1.), .5, emit=10)),
            K.box('floor', (-1.45, -1.4, -.82), (1.45, 1.4, -.79), steel),
            *[K.box('side_wall', K.mm((x, -1400, -790)), K.mm((x+20, 426, 1200)), white) for x in (-1060, 1040)],
            K.box('wall', (-1.2, .427, -.9), (1.2, .47, 1.4), K.material('sand', (.59, .46, .28), .91)),
            K.box('mat', (-.263, -.076, 0), (-.203, -.054, .017), black, .001, 2),
            K.box('foam', (-.062, .169, 0), (.062, .197, .017), black, .001, 2),
            K.box('tool', (-.274, .136, 0), (-.182, .157, .022), red, .007, 2),
            K.box('shaft', (-.19, .144, .008), (-.105, .149, .013), steel, .001, 2)]
