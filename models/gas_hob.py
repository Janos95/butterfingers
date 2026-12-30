"""P22_109 five burner cooktop. Millimetres."""
import numpy as np
from models import kit as K
from models.computer_and_scales import box, disc, palette, lamp


def finishes():
    return (K.material('hotplate', (.018,.015,.014),.46,.18),
            K.material('cast', (.39,.31,.23),.43,.4),
            K.material('inox', (.52,.47,.39),.36,.56))


def turn(name, profile, mat, n=64):
    return K.revolve(name, np.array(profile)*.001, mat,n)


@K.model
def centre_crown():
    black, cast, steel = finishes()
    cup = turn('spreader',[(7,-10),(30.8,-10),(30.8,0),(46,0),(46,10),
                           (41.4,10),(41.4,6),(7,6)],cast,40)
    for x,y,r in [(37,0,4.1),(-26,-26,3.3)]:
        K.cut(cup,K.move(K.extrude('pin_bore',K.circle(r*.001,20),-.001,.008,cast),(x*.001,y*.001,0)))
    pieces=[cup]
    for i in range(48):
        pieces.append(K.move(box('port',(41.4,-2,10),(46,2,15),cast),rot=(0,0,i*7.5)))
    return pieces


@K.model
def black_enamel_cap():
    black, _, _ = finishes()
    return [turn('cap',[(0,0),(37,0),(37,-2.5),(40,-2.5),(40,0),
                        (47.5,0),(48,.5),(48,4.5),(47.5,5),(0,5)],black)]


@K.model
def five_burner_hob():
    black,cast,steel=finishes()
    _,_,_,gold,white,_=palette()
    cream=K.material('worktop',(.83,.72,.52),.6)
    tile=K.material('glaze',(.72,.75,.77),.3)
    parts=[lamp(),box('counter',(-610,-313,-50),(770,345,-5),cream,4),
           box('tiles',(-645,345,-100),(800,370,900),steel),
           box('hob',(-350,-275,-5),(350,235,0),steel,2),
           turn('well',[(0,0),(60,0),(53,14),(31.5,14),(31.5,3),(0,3)],steel,40),
           disc('ceramic',3.25,14,5.4,white,37,0),disc('tip',1.3,19.4,2.6,steel,37,0),
           disc('sensor',2.5,14,5.5,gold,-26,-26)]
    for x,y,r in [(-227,-136,24),(-227,103,35),(222,106,35),(222,-124,47)]:
        parts += [disc('seat',r+11,0,11,steel,x,y,2),disc('head',r-3,11,13,cast,x,y,1),
                  disc('cover',r,24,5,black,x,y,1)]
    for x in range(-100,101,50):
        parts.extend([disc('knob',16,0,18,black,x,-242,2),box('tab',(x-4,-261,16),(x+4,-228,25),black,2)])
    for x in range(-645,790,120):
        for z in range(0,725,120):
            parts.append(box('tile',(x,342,z),(x+118,345,z+118),tile,1))
    parts.extend([box('rack',(365,-196,-5),(544,163,0),black,2)])
    for x in (371,538):
        parts.append(box('edge',(x-3,-196,0),(x+3,163,26),black,1))
    for y in range(-180,150,12):
        parts.append(box('rib',(375,y,0),(535,y+4,3),black,1))
    for y in (-97.3,-83.7):
        for x in (425,475):
            parts.append(box('tine',(x-2,y-2,0),(x+2,y+2,50),black,1))
    for x in (400,500):
        parts.append(box('stop',(x-2,-100,0),(x+2,-80,50),black,1))
    return parts
