"""Reciprocating saw nose, pivoting shoe and engaged L key. Dimensions in mm."""
import numpy as np

from models import kit as K


def mm(x):
    return np.asarray(x) * .001


def box(name, lo, hi, mat, radius=0):
    return K.box(name, mm(lo), mm(hi), mat, radius*.001, 2)


def rod(name, r, bottom, top, mat, n=24):
    return K.extrude(name, K.circle(.001*r, n), .001*bottom, .001*top, mat)


@K.model
def pivot_shoe():
    oxide = K.material('oxide', (.22, .23, .26), .36, .55)
    gun = K.material('gunmetal', (.34, .36, .4), .31, .65)
    # Flanged foot with a closed blade window.
    rim = K.rounded_rect(mm([-68, -23]), mm([20, 23]), .005, 5)
    plate = K.extrude('foot', rim, -.015, -.006, oxide, .0008, 2, axes='yzx')
    window = K.rounded_rect(mm([-53, -12]), mm([-14, 12]), .005, 6)
    K.cut(plate, K.extrude('window', window, -.020, 0, oxide, axes='yzx'))
    parts = [plate, rod('axle', 3.1, -14, 14, gun)]
    for s in (-1, 1):
        lug = K.extrude('ear', K.rounded_rect(mm([-8, -8]), mm([7, 8]), .005, 5),
                        s*.0105-.0025, s*.0105+.0025, oxide, .00045, 2)
        K.cut(lug, rod('hole', 3.2, -16, 16, oxide))
        parts.append(lug)
    stem = box('steel', (-4, -7, -7), (55, 7, 7), gun, 1.5)
    K.cut(stem, rod('bore', 3.2, -10, 10, gun))
    for x in (16, 27, 38, 49):
        K.cut(stem, box('notch', (x-2.5, -9, 5), (x+2.5, 9, 9), gun))
    stem.name = 'post'
    return parts+[stem], dict(post=dict(joint='hinge', axis=[0., 0., 1.], limits=[-.35, .35]))


@K.model
def reciprocating_saw():
    rubber = K.material('boot', (.15, .16, .18), .6)
    grey = K.material('graphite', (.25, .26, .28), .47)
    steel = K.material('steel', (.45, .47, .50), .31, .72)
    enamel = K.material('enamel', (.65, .18, .09), .35)
    brass = K.material('blade', (.85, .67, .31), .34, .55)
    # The socket centre on the nose face is the origin.
    body = box('boot', (0, -59, -48), (157, 24, 44), rubber, 16)
    K.cut(body, box('socket', (-1, -8.4, -8.4), (63, 8.4, 8.4), rubber))
    K.cut(body, box('chuck recess', (-1, -47, -19), (18, -16, 19), rubber, 4))
    parts = [body, box('gearcase', (137, -57, -46), (203, 22, 42), grey, 13),
             box('motor', (187, -56, -45), (285, 21, 41), enamel, 15),
             box('endcap', (271, -55, -44), (300, 20, 40), rubber, 12),
             box('chuck', (4, -42, -12), (19, -20, 12), steel, 3)]
    for x in range(78, 136, 9):
        parts.append(box('rib', (x, -60, -43), (x+4, 25, 45), grey, 1.8))
    for x in range(227, 268, 7):
        parts.append(box('vent', (x, -47, 39), (x+3, 10, 41.4), rubber, 1))
    # Viewed edge-on in the video. The saw lies on its side.
    outline = [(-151, -25), (-137, -38), (8, -38), (8, -24), (-151, -24)]
    parts.append(K.extrude('blade', mm(outline), -.0008, .0008, brass))
    parts.append(K.move(rod('screw head', 6, 43, 46, steel), mm([15, 0, 0])))
    # A key already in the screw. Just the first swing, before clamp load.
    key = K.group('key', [rod('short', 3, -15, 0, steel, 6),
                          K.move(rod('long', 3, -75, 1, steel, 6), rot=(0, 90, 0))])
    key.location = mm([15, 0, 61])
    return parts+[key], dict(key=dict(joint='hinge', axis=[0., 0., -1.], limits=[-6.28, 6.28]))
