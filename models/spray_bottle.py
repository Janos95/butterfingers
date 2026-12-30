"""Spray bottle. Dimensions in mm, local +Z up."""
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
def sprayer():
    from models.threads import ridge
    pet = K.material('green PET',(.27,.92,.72),.25,clear=.94)
    jar = turn('bottle',[(0,0),(50,0),(55,5),(57,30),(57,137),(54,152),(30,177),
                       (30,210),(28,210),(28,177),(53.3,151.6),(56.3,137),(56.3,30),
                       (54.3,5.4),(49.8,1),(0,1)],pet,72)
    _dense(jar,(-.057,-.057,0),(.057,.057,.21),(.12,.12,.01))
    return [jar,ridge('male',.030,.0015,.003,.006,4,0,.183,pet,face=.210)]


@model
def pump():
    from models.threads import ridge
    grey = K.material('grey',(.38,.37,.39))
    mint = K.material('mint',(.19,.64,.48))
    collar = turn('collar',[(32,-30),(35,-30),(35,0),(30,6),(17,13),
                             (17,35),(0,35),(0,0),(32,0)],grey,64)
    _dense(collar,(-.035,-.035,-.03),(.035,.035,.035),(.08,.08,.005))
    return [collar, ridge('female',.032,-.0015,.003,.006,4,0,-.024,grey),
            turn('pump',[(0,-178),(9,-178),(10,-175),(10,0),(0,0)],K.material('nylon',(.85,.85,.81))),
            turn('button',[(0,35),(7,35),(7,58),(20,58),(20,65),(0,65)],mint),
            box('bridge',(-94,-10,12),(-17,10,29),grey,3,5),
            box('handle',(-101,-10,-82),(-83,10,12),grey,4,5),
            K.move(turn('nozzle',[(0,0),(10,0),(6,70),(0,70)],mint,24),(.016,0,.024),(0,90,0))]
@model
def spray_desk():
    return [box('top', (-450,-700,-35), (1200,700,0), K.material('stone', (.62,.59,.54)), 2, 150),
            box('light', (-100,-450,1150), (910,300,1160), K.material('light', (1,1,1), emit=12)),
            box('wall', (-500,695,-800), (1300,730,1700), K.material('plaster', (.72,.72,.71)))]

