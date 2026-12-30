"""Barrier from the belt scene. The source spindle rotates."""
from models import kit as K


def mm(name, lo, hi, mat):
    return K.box(name, [a*.001 for a in lo], [a*.001 for a in hi], mat)


@K.model
def belt_post(source, mouth=False):
    yellow = K.material('post',(.95,.74,.04))
    black = K.material('black',(.08,.08,.085))
    parts = [K.revolve('foot',[(0,0),(.165,0),(.165,.010),(.060,.018),(0,.018)],black,64),
             K.revolve('tube',[(.0303,.018),(.0318,.018),(.0318,.790),(.0303,.790)],yellow,48),
             K.revolve('bottom',[(0,.790),(.034,.790),(.034,.798),(0,.798)],black,48),
             K.revolve('cap',[(0,.882),(.034,.882),(.034,.895),(.031,.9),(0,.9)],black,48)]
    shell = K.revolve('shell',[(.031,.798),(.034,.798),(.034,.882),(.031,.882)],yellow,64)
    if source:
        if mouth:
            # Two cheeks bear on the end of the grip. Leave an 8 mm throat.
            for side, y in enumerate((11,26)):
                parts.append(mm(f'cheek{side}',(-50,y,811),(-14,y+7,869),black))
        K.cut(shell,mm('exit',(-38,18,811),(-14,26,869),black))
        parts.append(K.revolve('flange',[(.0136,.798),(.029,.798),(.029,.81495),(.0136,.81495)],black,48))
        parts.append(K.revolve('hub',[(0,.798),(.0136,.798),(.0136,.882),(0,.882)],black,48))
    else:
        parts.append(mm('stop',(31,-12,798),(46,12,806),black))
        for s in (-1,1):
            y = 10.5*s
            parts.append(mm(f'rail{s}',(32,y-1.5,806),(46,y+1.5,875),black))
            parts.append(mm(f'lip{s}',(41,s*6.25-2.75,806),(46,s*6.25+2.75,875),black))
    if source:
        return parts+[shell], dict(hub=dict(joint='hinge',axis=[0.,0.,1.],limits=[-2.,65.],q0=0.))
    return parts+[shell]


@K.model
def belt_buckle():
    mat = K.material('buckle',(.065,.067,.07))
    return [mm('tongue',(-2.5,-8,0),(2.5,8,60),mat),
            mm('neck',(2.5,-2.5,0),(10,2.5,60),mat),
            K.box('grip',(.010,-.009,-.002),(.026,.009,.062),mat,.0015,2)]


@K.model
def belt_bench():
    from models.room import lamps
    return [K.box('top', (-.5, -.8, -.05), (1.2, .8, 0), K.material('ivory', (.84, .81, .76))),
            K.box('wall', (1.21, -2, -.8), (1.23, 2, 1.5), K.material('wall', (.87, .86, .85)))]+lamps([(-.23, -.2),(.50,.31),(1.06,-.18)],1.7)
