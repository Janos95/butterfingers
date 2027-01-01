"""Miniature tabletop fir, ornament and tray."""
from math import cos, sin, pi

from models import kit as K


def globe(name, pos, radius, mat, n=12):
    arc = [(radius*sin(pi*i/n), -radius*cos(pi*i/n)) for i in range(n+1)]
    return K.move(K.revolve(name, arc, mat, 2*n), pos)


@K.model
def cocoa_bauble():
    dark = K.material('cocoa', (.24, .125, .105), .36, .45)
    brass = K.material('gilt', (.98, .69, .22), .23, .76)
    cap = K.revolve('cap', [(0, .021), (.006, .021), (.006, .022), (.0055, .022),
                            (.0055, .027), (.005, .028), (0, .028)], brass, 20)
    return [globe('globe', (0, 0, 0), .022, dark, 24), K.move(cap, rot=(-90, 0, 0))]


@K.model
def tangerine_tray():
    orange = K.material('tangerine', (.93, .42, .18), .35)
    floor = K.extrude('floor', K.rounded_rect((-.11, -.13), (.11, .13), .018), 0, .004, orange, .001)
    path = [(x, y, .023) for x, y in K.rounded_rect((-.108, -.128), (.108, .128), .016)]
    walls = K.sweep('rim', path+[path[0]], K.rounded_rect((-.020, -.002), (.020, .002), .001, 2), orange, (0, 0, 1))
    return [floor, walls]


@K.model
def tabletop_fir():
    pot = K.material('pot', (.47, .32, .22), .85)
    pine = K.material('pine', (.105, .27, .18), .72)
    sage = K.material('tips', (.18, .37, .24), .74)
    amber = K.material('berries', (.94, .66, .24), .28, .55)
    out = [K.revolve('pot', [(0, 0), (.043, 0), (.051, .054), (.054, .054), (.054, .063), (0, .063)], pot, 32),
           K.revolve('trunk', [(0, .06), (.011, .06), (.004, .285), (0, .285)], pine, 16)]
    # The projecting front sprig has a wire core and a narrow green tip.
    out.append(K.sweep('bough', [(0, 0, .136), (0, -.090, .147), (0, -.135, .192)], K.circle(.0045), pine))
    for level in range(4):
        z, span = .095+.044*level, .104-.019*level
        for k in range(8):
            if k == 0 and level < 3:
                continue
            yaw = 45*k+8*(level % 2)
            a = yaw*pi/180
            for j in (-1, 0, 1):
                name = f'sprig_{level}_{k}_{j+1}'
                branch = K.revolve(name, [(0, 0), (.006, 0), (.013, span*.37), (.011, span*.75), (.002, span), (0, span)],
                                   sage if j else pine, 9)
                K.move(branch, (0, 0, 0), (58 if j else 69, 0, 0))
                out.append(K.move(branch, (0, 0, z), (0, 0, yaw+j*16)))
            if (level+k) % 3 == 0:
                out.append(globe(f'berry_{level}_{k}', (span*.76*sin(a), -span*.76*cos(a), z+span*.43), .010, amber, 7))
    return out
