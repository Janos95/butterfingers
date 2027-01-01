"""Toy tea set. Dimensions in metres, origins under the pieces."""
from math import atan2, cos, sin, pi

from models import kit as K


@K.model
def cake_stand():
    sage = K.material('sage', (.61, .63, .42), .34)
    bronze = K.material('bronze', (.27, .19, .11), .26, .65)
    parts = [K.revolve('stem', [(0, .006), (.016, .006), (.008, .032), (.006, .299),
                                (.011, .305), (.008, .314), (0, .316)], bronze, 16)]
    for i, (z, r) in enumerate(zip((.010, .137, .264), (.14, .116, .09))):
        dish = K.revolve(f'tier{i}', [(0, z-.006), (r-.009, z-.006), (r, z+.004),
                                      (r-.002, z+.007), (r-.009, z), (0, z)], sage, 60)
        for v in dish.data.vertices:
            v.co.xy *= 1 + .027*cos(6*atan2(v.co.y, v.co.x))
        parts.append(dish)
    parts.append(K.revolve('foot', [(0, 0), (.093, 0), (.093, .004), (0, .004)], sage, 36))
    return parts


@K.model
def pastry_tray():
    red = K.material('lacquer', (.59, .052, .079), .26)
    return [K.revolve('tray', [(0, 0), (.142, 0), (.154, .014), (.154, .019),
                               (.151, .019), (.141, .006), (0, .006)], red, 64)]


@K.model
def play_pastry(kind, rgb):
    gold = K.material('baked', (.94, .65, .30), .55)
    icing = K.material('glaze', rgb, .38)
    cream = K.material('cream', (1., .94, .82), .45)
    cocoa = K.material('chocolate', (.31, .13, .08), .5)
    if kind == 'ring':
        cake = K.revolve('ring', [(.008, 0), (.019, 0), (.024, .005), (.024, .019),
                                  (.019, .024), (.009, .024), (.005, .020), (.005, .004)], gold, 20)
        K.move(cake, rot=(0, 0, 9))
        K.paint(cake, icing, lambda c, n: c.z > .016)
        dots = [(.014*cos(a*pi/4), .014*sin(a*pi/4)) for a in range(8)]
        h = .024
    elif kind == 'slice':
        cake = K.extrude('slice', [(-.019, -.019), (.019, -.019), (.019, .006),
                                   (.004, .031), (-.004, .031), (-.019, .006)], 0, .029, icing, .002, 2)
        K.paint(cake, cream, lambda c, n: n.z > .8)
        dots, h = [(-.009, -.009), (.009, -.009), (0, .010)], .029
    elif kind == 'bun':
        return [K.revolve('bun', [(0, 0), (.018, 0), (.023, .005), (.023, .020),
                                  (.018, .028), (.009, .032), (0, .033)], icing, 20)]
    else:
        h = .016
        if kind == 'wafer':
            cake = K.box('wafer', (-.014, -.019, 0), (.014, .019, h), icing, .002, 2)
        else:
            cake = K.revolve('cookie', [(0, 0), (.016, 0), (.018, .002), (.018, .014),
                                        (.016, h), (0, h)], icing, 20)
        dots = [(i*.007, j*.008) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    chips = [K.move(K.revolve(f'chip{i}', [(0, 0), (.0018, 0), (.0012, .001), (0, .001)],
                              cocoa if kind != 'slice' else icing, 6), (x, y, h))
             for i, (x, y) in enumerate(dots)]
    return [cake, *chips]
