"""Rear battery and face-down radio. Dimensions in mm."""
from models import kit as K


def _finish():
    return K.material('rubber', (.035, .037, .044), .63), K.material('graphite', (.075, .077, .085), .47)


@K.model
def radio():
    black, grey = _finish()
    silver, orange = K.material('chassis', (.64, .67, .69), .34, .56), K.material('orange', (.98, .28, .03), .51)
    specs = (('body', (-30, -49, 0), (30, 66, 17), black), ('back', (-26, -43, 17), (26, 46, 22), silver),
             ('head', (-30, 42.5, 26), (30, 66, 35), black), ('bridge', (-30, 46, 17), (30, 66, 26), black),
             ('centre', (-10.5, 42.5, 22), (10.5, 46, 26), grey), ('foot', (-30, -49, 17), (30, -43, 22), grey),
             ('volume', (9, 66, 8), (26, 80, 26), black), ('ring', (8, 80, 7), (27, 83, 27), orange),
             ('socket', (-23, 66, 9), (-10, 71, 22), silver), ('cheek', (-30, 42.5, 22), (-19.5, 46, 26), grey),
             ('cheek', (19.5, 42.5, 22), (30, 46, 26), grey))
    parts = [K.box(n, K.mm(lo), K.mm(hi), m) for n, lo, hi, m in specs]
    catch_pts = [(-47, 22), (-43.5, 22), (-43.5, 24.5), (-41, 24.5), (-44, 29), (-47, 29)]
    parts.append(K.extrude('catch', K.mm(catch_pts), -.008, .008, grey, axes='yzx'))
    return parts, dict(catch=dict(joint='slide', axis=[0, -1, 0], limits=[0, .0028], q0=0.))


@K.model
def radio_battery():
    black, grey = _finish()
    gold = K.material('brass', (.74, .55, .19), .38, .67)
    parts = [K.box('cell', (-.026, -.040, 0), (.026, .042, .013), black, .001, 2),
             K.box('lip', (-.009, -.043, 0), (.009, -.040, .002), grey),
             K.box('label', (-.017, -.018, .013), (.017, .024, .0134), grey)]
    for x in (-15, 15):
        parts.append(K.box('lug', K.mm((x-4, 42, 1.2)), K.mm((x+4, 45, 3.2)), grey))
    for x in (-12, 0, 12):
        parts.append(K.box('pad', K.mm((x-3, -36, 13)), K.mm((x+3, -31, 13.2)), gold))
    return parts
