"""Rear battery and face-down radio. Dimensions in mm."""
from models.kit import model
from models import kit as K
from models.microscope_stage import box


def finish():
    return K.material('rubber',(.035,.037,.044),.63), K.material('graphite',(.075,.077,.085),.47)


@model
def radio():
    black, grey = finish()
    silver = K.material('chassis',(.64,.67,.69),.34,.56)
    orange = K.material('orange',(.98,.28,.03),.51)
    parts = [box('body',(-30,-49,0),(30,66,17),black),
             box('back',(-26,-43,17),(26,46,22),silver),
             box('head',(-30,42.5,26),(30,66,35),black),
             box('bridge',(-30,46,17),(30,66,26),black),
             box('centre',(-10.5,42.5,22),(10.5,46,26),grey),
             box('foot',(-30,-49,17),(30,-43,22),grey),
             box('volume',(9,66,8),(26,80,26),black),
             box('ring',(8,80,7),(27,83,27),orange),
             box('socket',(-23,66,9),(-10,71,22),silver)]
    for s in (-1,1):
        x = -30 if s<0 else 19.5
        parts.append(box('cheek',(x,42.5,22),(x+10.5,46,26),grey))
    parts.append(K.extrude('catch',[(y*.001,z*.001) for y,z in
                  [(-47,22),(-43.5,22),(-43.5,24.5),(-41,24.5),(-44,29),(-47,29)]],
                  -.008,.008,grey,axes='yzx'))
    return parts, dict(catch=dict(joint='slide', axis=[0,-1,0], limits=[0,.0028], q0=0.))


@model
def radio_battery():
    black,grey = finish()
    gold = K.material('brass',(.74,.55,.19),.38,.67)
    parts = [K.box('cell',(-.026,-.040,0),(.026,.042,.013),black,.001,2),
             box('lip',(-9,-43,0),(9,-40,2),grey),
             box('label',(-17,-18,13),(17,24,13.4),grey)]
    for x in (-15,15):
        parts.append(box('lug',(x-4,42,1.2),(x+4,45,3.2),grey))
    for x in (-12,0,12):
        parts.append(box('pad',(x-3,-36,13),(x+3,-31,13.2),gold))
    return parts
