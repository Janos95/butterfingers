"""Prepared h4_4 stool, with M6 bearing and threaded stud. Dimensions in mm, local +Z up."""
import numpy as np
from models import kit as K
from models.furniture import _dense
from models.kit import model


def box(name, lo, hi, mat, bevel=0, pitch=None):
    a, b = np.array(lo)/1000, np.array(hi)/1000
    ob = K.box(name, a, b, mat, bevel/1000, 2)
    if pitch:
        _dense(ob, a, b, pitch/1000)
    return ob


def turn(name, rz, mat, n=48):
    return K.revolve(name, np.array(rz)/1000, mat, n)


@model
def metric_stool():
    from models.metric_thread import metric_stud
    white = K.material('enamel', (.86,.84,.79))
    steel = K.material('stud', (.45,.43,.4), .3,.65)
    seat = turn('seat', [(0,0),(156,0),(160,3),(160,16),(157,16),(157,4),(0,4)], white, 96)
    for a in np.arange(8)*np.pi/4+np.pi/8:
        K.cut(seat, K.move(turn('hole', [(0,-1),(18,-1),(18,5),(0,5)], white, 24),
                           (.095*np.cos(a),.095*np.sin(a),0)))
    parts = [seat]
    for a in range(0,360,90):
        leg = turn('leg', [(0,0),(10,0),(10,405),(11,405),(11,415),(0,415)], white,24)
        parts.append(K.move(K.move(leg,(.137,0,.024),(0,7,0)),rot=(0,0,a)))
        parts.append(K.move(box('brace',(12,-10,4),(148,10,24),white,4),rot=(0,0,a)))
        parts.append(K.move(turn('screw',[(0,24),(5,24),(4,27),(0,27)],steel,16),(.104*np.cos(np.radians(a)),.104*np.sin(np.radians(a)),0)))
    parts += [box('cross',(-12,-12,4),(12,12,24),white),
              turn('washer',[(0,24),(7,24),(7,25),(0,25)],steel)]
    return parts + [K.move(piece, (0,0,.025)) for piece in metric_stud(length=.008)]
