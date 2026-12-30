"""Rough models for night preparations. Dimensions in metres unless specified."""
from math import cos, sin, tau

import bmesh

from models import kit as K


@K.model
def phone_bench():
    from models.room import lamps
    return [K.box('top', (-.5, -.8, -.05), (1.2, .8, 0), K.material('ivory', (.84, .81, .76))),
            K.box('wall', (1.21, -2, -.8), (1.23, 2, 1.5), K.material('wall', (.87, .86, .85)))]+lamps([(-.23, -.2),(.50,.31),(1.06,-.18)],1.7)


def mm(name, lo, hi, mat):
    return K.box(name, [a*.001 for a in lo], [a*.001 for a in hi], mat)

@K.model
def round_socket():
    white = K.material('shell',(.89,.89,.93))
    bronze = K.material('contact',(.63,.43,.24),.4,.8)
    top = K.revolve('cover',[(0,.023),(.050,.023),(.050,.026),(0,.026)],white,96)
    parts = [K.revolve('base',[(0,0),(.050,0),(.050,.023),(.048,.023),(.048,.002),(0,.002)],white,96)]
    for i in range(4):
        for s in (-1,1):
            x = s*6.35
            def place(ob):
                return K.move(ob,rot=(0,0,90*i))
            K.cut(top,place(mm('slot',(x-1.1,-35.6,22),(x+1.1,-28.4,27),white)))
            parts.append(place(mm(f'foot{i}_{s}',(x-3.45,-35,2),(x+3.45,-29,4),bronze)))
    return [top,*parts]


@K.model
def phone_adapter():
    white = K.material('adapter',(.95,.95,.96))
    steel = K.material('pins',(.63,.63,.65),.3,.7)
    return [K.box('body',(-.016,-.011,0),(.016,.011,.052),white,.002,2),
            mm('usb',(-6,-3,52),(6,3,64),white)]+[
            K.box(f'pin{s}',(s*.00635-.00075,-.003175,-.0159),
                  (s*.00635+.00075,.003175,0),steel,.00016,1) for s in (-1,1)]


@K.model
def charger_controls(red):
    parts = [mm('lower',(-43,-41,0),(43,41,31),K.material('grey',(.52,.56,.62))),
             mm('upper',(-43,-41,31),(43,41,56),K.material('white',(.88,.89,.9)))]
    color = (.8,.05,.06) if red else (.05,.45,.22)
    parts.append(K.revolve('button',[(0,.056),(.018,.056),(.018,.069),(0,.069)],
                           K.material('cap',color),32))
    return parts


