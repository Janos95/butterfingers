"""Assembly101 a20. Dimensions in mm, cab ahead (+X), rear doors towards -X."""
from math import radians

from models import kit as K
from models.ambulance import _grip_box
from models.ambulance_decals import block, place, plastic, spin
from models.doors import hinged


def red():
    return plastic('fire red', '#c01a31', .27)


def yellow():
    return plastic('yellow', '#ffc31a', .32)


def boss(x, y, z, m):
    return place([spin('boss', [(2, 0), (5, 0), (5, 4), (4, 5), (2, 5)], m, 16)], x, y, z)[0]


@K.model
def fire_chassis():
    grey = plastic('moulding', '#999991')
    dark = plastic('sockets', '#525457')
    parts = [block('deck', (0, 0, 16), (190, 96, 8), grey, 3),
             block('spine', (0, 0, 6), (172, 50, 12), dark, 2)]
    for s in (-1, 1):
        for x, w in [(-87, 14), (-2, 66), (85, 18)]:
            parts.append(block('skirt', (x, 35*s, 7), (w, 21, 14), grey, 2))
        for x in (43, 82):
            parts.append(boss(x, s*29, 20, dark))
        for y in (28, 48):
            parts.append(block('sill', (-27, s*(y if y == 28 else 47), 23), (104, 3, 6), grey, .7))
        for x in (-83, 29):
            parts.append(block('stop', (x, s*38, 23), (4, 14, 6), grey, .7))
    # Low dividers form three open pockets on the deck.
    for x, y, w, d in [(-80, 0, 3, 48), (-32, 11, 3, 25), (-55, -3, 41, 2),
                       (-48, -24, 62, 3), (-12, -14, 3, 17), (15, 0, 3, 46),
                       (-6, 0, 2, 46), (-56, 25, 40, 2)]:
        parts.append(block('locator', (x, y, 22), (w, d, 4), grey, .5))
    return parts


@K.model
def fire_seat():
    return [_grip_box('seat', (-18, -11, 0), (18, 11, 19), yellow()),
            boss(7, 0, 19, yellow()), block('back', (-14, 0, 21), (6, 21, 4), yellow(), 1)]


@K.model
def fire_bench():
    return [_grip_box('bench', (-30, -7, 0), (30, 7, 23), yellow()),
            block('cushion', (10, 0, 25), (39, 14, 4), yellow(), 1),
            block('cushion', (-21, 0, 25), (18, 14, 4), yellow(), 1)]


@K.model
def fire_partition():
    parts = [block('rail', (0, 0, 6), (12, 38, 12), yellow(), 1),
             block('rail', (0, 0, 33), (12, 38, 6), yellow(), 1)]
    for s in (-1, 1):
        parts.append(_grip_box('post', (-6, 16*s-3, 12), (6, 16*s+3, 30), yellow()))
    return parts


@K.model
def fire_side(s=1):
    m = red()
    parts = [_grip_box('panel', (-52, -6, 0), (52, 6, 56), m),
             block('trim', (0, 6*s, 12), (102, 2, 4), plastic('stripe', '#f2edd8'), .8)]
    for x in (-43, 43):
        parts.append(block('pillar', (x, 6*s, 31), (9, 3, 49), m, 1.2))
    for z in (9, 53):
        parts.append(block('lug', (-54, 0, z), (10, 10, 5), m, 1))
    leaf = K.group('door', [
        block('leaf', (0, -17*s, 31), (5, 36, 38), m, 1.2),
        block('handle', (-3, -28*s, 26), (3, 4, 14), m, 1),
        block('belt', (-2, -17*s, 15), (3, 35, 4), m, 1)])
    joint = hinged(leaf, (-.057, 0, 0), (0., radians(105)), axis=(0., 0., -s))
    return parts+[leaf], {'door': joint}


@K.model
def fire_roof():
    m = red()
    parts = [block('cap', (0, 0, 9), (106, 92, 10), m, 3),
             _grip_box('crown', (-37, -23, 14), (37, 23, 30), m),
             block('marker', (-45, 0, 16), (13, 48, 5), yellow(), 1.5)]
    for y in range(-18, 19, 9):
        parts.append(block('flute', (0, y, 31), (62, 4, 3), m, 1.4))
    for s in (-1, 1):
        parts.append(block('lip', (0, 28*s, 2), (94, 3, 4), m, .6))
    return parts
