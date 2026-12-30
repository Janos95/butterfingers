"""Usb hub. Dimensions in mm, local +Z up."""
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
def usb_desk():
    return [box('top', (-450,-700,-35), (1200,700,0), K.material('stone', (.62,.59,.54)), 2, 150),
            box('wall', (-500,695,-800), (1300,730,1700), K.material('plaster', (.72,.72,.71)))]


@model
def usb_connector():
    black = K.material('pvc', (.022,.020,.019))
    steel = K.material('shield', (.60,.57,.50), .29, .65)
    shell = K.cut(box('shell', (-2.25,-6,0), (2.25,6,12), steel),
                  box('inside', (-1.95,-5.7,-1), (1.95,5.7,13), steel))
    for y in (-3, 3):
        K.cut(shell, box('window', (-3,y-1,4), (3,y+1,6.5), steel))
    return [shell, box('key', (-1.95,-5.68,.6), (-.25,5.68,12), black),
            box('grip', (-4.6,-8,12), (4.6,8,33), black, .7, 4),
            turn('boot', [(0,33),(3.6,33),(2.5,42),(0,42)], black, 20)]


@model
def wooden_usb_hub():
    white = K.material('white', (.91,.89,.86))
    dark = K.material('socket', (.10,.09,.09))
    puck = turn('hub', [(0,0),(26,0),(28,2),(28,20),(27,22),(24,23),(0,23)], white)
    K.cut(puck, box('slot', (-2.45,-6.2,10.8), (2.45,6.2,24), dark))
    for y in (-3, 3):
        K.cut(puck, box('spring pocket', (-3.3,y-1.1,12.3), (3.3,y+1.1,17.6), dark))
    return [puck, box('tongue', (0,-5.5,10.8), (1.7,5.5,21.5), dark)]


@model
def usb_block():
    return [box('beech', (-30,-30,0), (30,30,25), K.material('wood', (.54,.31,.14)), 1)]


@model
def usb_weight():
    return [box('end', (-18,-15,0), (18,15,19), K.material('black', (.025,.023,.021)), 3)]
