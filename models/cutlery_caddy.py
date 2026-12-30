"""Kitchen drainer. Coordinates in millimetres."""
from models import kit as K
from models.kit import model


def m(p):
    return tuple(v*.001 for v in p)


def b(name,lo,hi,c):
    return K.box(name,m(lo),m(hi),c)


@model
def cutlery_bin():
    white=K.material('white',(.88,.89,.91),.43)
    return [b('floor',(-50,-90,-124),(50,0,-121),white),
            b('front',(-50,-90,-121),(50,-87,0),white),
            b('back',(-50,-3,-121),(50,0,0),white),
            b('left',(-50,-87,-121),(-47,-3,0),white),
            b('right',(47,-87,-121),(50,-3,0),white),
            b('bridge',(-31,0,-5),(31,12,-2),white),
            b('lip',(-31,9,-20),(31,12,-5),white)]


@model
def drainer():
    steel=K.material('wire',(.56,.59,.63),.28,.68)
    parts=[]
    def wire(x,y,z,axis,length,r=2):
        obj=K.revolve('rod'+str(len(parts)),[m(v) for v in [(0,0),(r,0),(r,length),(0,length)]],steel,16)
        parts.append(K.move(obj,m((x,y,z)),(-90 if axis=="y" else 0,90 if axis=="x" else 0,0)))
    for y in (0,330):
        for z in (50,150):wire(-138,y,z,'x',276)
        for x in (-138,138):wire(x,y,0,'z',150,3)
    for x in (-138,138):
        for z in (50,150):wire(x,0,z,'y',330)
    for x in range(-120,121,24):
        wire(x,0,50,'y',330,1.6)
        for y in (92,222):wire(x,y,50,'z',60,1.6)
    return parts


@model
def cutlery_sink():
    wood=K.material('wood',(.45,.31,.2))
    steel=K.material('steel',(.43,.47,.49),.43,.55)
    mat=K.material('tray',(.77,.79,.78))
    return [b('counter',(-550,-29,-55),(550,580,-16),wood),
            b('tray',(-171,-16,-16),(171,350,0),mat),
            b('basin',(-300,-450,-228),(300,-29,-222),steel),
            b('wall',(-300,-35,-222),(300,-29,-20),steel),
            b('left',(-306,-450,-228),(-300,-29,-17),steel),
            b('right',(300,-450,-228),(306,-29,-17),steel),
            b('window',(-660,-350,1230),(460,370,1250),K.material('sun',(1,1,1),emit=12.))]


@model
def scourer():
    return [b('pad',(-32,-14,0),(32,14,95),K.material('green',(.2,.34,.19)))]
