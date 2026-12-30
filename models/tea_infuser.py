"""Cupboard at HD-EPIC P03, top shelf. Dimensions in mm."""
import numpy as np
from models import kit as K
from models.computer_and_scales import box,disc,palette


def turn(name,p,m,n=48):
    return K.revolve(name,np.array(p)*.001,m,n)


@K.model
def mesh_infuser():
    satin=K.material('mesh',(.28,.26,.23),.57,.64)
    steel=K.material('rim',(.61,.57,.5),.24,.71)
    return [turn('basket',[(0,0),(27.5,0),(29,1.5),(29,77),(28,77),(28,2),(0,2)],satin),
            turn('rolled',[(28,77),(35,77),(35,79),(28,79)],steel),
            turn('hem',[(28.9,3),(29.1,3),(29.1,6),(28.9,6)],steel)]


@K.model
def mint_teapot():
    green=K.material('mint',(.28,.61,.47),.25)
    steel=palette()[1]
    pot=turn('pot',[(0,0),(51,0),(60,6),(64,18),(64,77),(60,90),(49,101),
                    (39,104),(30.4,104),(30.4,95),(47,92),(57,76),(57,10),(0,10)],green)
    lid=turn('lid',[(0,106.5),(41,106.5),(42,108),(41,110),(30,113),(0,114)],steel)
    K.join(lid,box('strap',(-18,36,107),(-10,46,109.5),steel))
    K.move(lid,(.014,-.044,-.1065))
    lid.location=(-.014,.044,.1065)
    spout=K.sweep('spout',[(.052,0,.047),(.073,0,.056),(.09,0,.078),(.099,0,.098)],K.circle(.012,24),green,up=(0,1,0))
    handle=K.sweep('handle',[(-.055,0,.081),(-.084,0,.09),(-.097,0,.08),(-.096,0,.047),(-.061,0,.024)],K.circle(.007,20),green,up=(0,1,0))
    parts=[pot,lid,spout,handle,box('hinge',(-22,41,94),(-8,48,108),steel,1)]
    return parts, dict(lid=dict(joint='hinge',origin=[-.014,.044,.1065],
                                axis=[-.95292578,-.30320366,0],limits=[0,1.71],q0=1.71))


@K.model
def top_cupboard():
    black,steel,_,gold,white,red=palette()
    porcelain=K.material('china',(.076,.024,.026),.36)
    light=K.material('kitchen_light',(1,.938,.86),.5,emit=10.)
    a=[box('shelf',(-264,-107,-19),(242,222,0),white,1),
       box('ceiling',(-264,-107,324),(242,222,343),white,1),
       box('back',(-264,215,0),(242,230,324),white),
       box('lamp',(-550,-900,430),(550,-850,980),light),
       box('diffuser',(-238,-104,322),(211,81,323),K.material('under_shelf',(1,.96,.92),.5,emit=2.6)),
       box('floor',(-1200,-1100,-1480),(1200,1200,-1440),black)]
    for x in (-282,242):
        a.append(box('panel',(x,-107,-630),(x+18,222,343),white))
    for x in (-214,176):
        a.append(box('stay',(x,190,300),(x+33,215,324),steel,2))
    a.extend([K.move(turn('mug',[(0,0),(37,0),(42,6),(44,91),(40,91),(37,7),(0,7)],porcelain),(-.181,.029,0)),
              K.move(turn('moka',[(0,0),(47,0),(37,66),(34,72),(43,143),(46,149),(37,153),(0,157)],steel,8),(.162,.009,0)),
              disc('knob',10,157,17,black,162,9,2),
              disc('belt',38,66,9,black,162,9),
              box('grip',(201,-1,128),(233,13,139),black,4),
              box('grip',(222,-1,71),(234,13,130),black,4)])
    for x in [-139,-24,85,162]:
        a.append(box('tea',(x,-52,-193),(x+68,50,-49),red if x==-139 else gold,3))
    return a
