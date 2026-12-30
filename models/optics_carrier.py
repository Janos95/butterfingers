"""Optical bench cross sections in mm."""
from models import kit as K
from models.kit import model


def section(name, points, half, mat):
    return K.extrude(name,[(y*.001,z*.001) for y,z in points],-half,half,mat,axes='yzx')


@model
def optic_carrier():
    black=K.material('roadster_anodised',(.042,.043,.055),.32)
    grey=K.material('roadster_screw',(.12,.135,.15),.32)
    body=section('carrier',[(-34,-10),(-23,-10),(-23,0),(22.95,0),(19.95,-5.2),
                            (19.95,-10),(34,-10),(34,15),(-34,15)],.024,black)
    for y in (-.014,0,.014):
        K.cut(body,K.move(K.extrude('bore',K.circle(.0032,20),-.002,.017,black),(0,y,0)))
    screw=K.move(K.extrude('clamp',K.circle(.003,16),.034,.042,grey),rot=(90,0,0))
    head=K.move(K.extrude('knob',K.circle(.008,20),.042,.051,black),rot=(90,0,0))
    return [body,screw,head]


@model
def optic_bench():
    black=K.material('roadster_rail',(.045,.049,.052),.32)
    steel=K.material('roadster_bench',(.48,.46,.42),.35)
    bed=K.box('bench',(-.45,-.32,-.052),(.45,.32,0),steel,.003)
    track=section('rail',[(-19.5,0),(19.5,0),(19.5,14.8),(22.5,20),
                          (5,20),(5,15),(-5,15),(-5,20),(-22.5,20),(-19.5,14.8)],.32,black)
    parts=[bed,track]
    for x in (-.265,-.12,.12,.265):
        parts.append(K.move(K.extrude('bolt',K.circle(.0045,16),.015,.018,steel),(x,0,0)))
    for i in range(-9,10):
        for j in (-4,-3,-2,2,3,4):
            K.cut(bed,K.move(K.extrude('tap',K.circle(.003,10),-.012,.001,steel),(i*.025,j*.025,0)))
    return parts
