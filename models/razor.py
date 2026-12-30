"""AgiBotWorld task 6673. Dimensions in millimetres."""
import numpy as np
from models import kit as K
from models.computer_and_scales import box, palette, disc


def orange():
    return K.material('citrus',(.92,.152,.009),.46)


@K.model
def shaver_handle():
    black,steel,_,__,white,red=palette()
    o=orange()
    parts=[box('grip',(-137,-8,-7),(-27,8,7),black,3),
           box('inlay',(-132,-6,6.5),(-35,6,7.5),steel,.4),
           box('heel',(-142,-7,-6),(-118,7,7.8),steel,2),
           box('neck',(-32,-8,-6),(-10,8,6),black,1),
           box('collar',(-23,-10,-6),(-9,10,6),o,1),
           disc('button',5,6,2,steel,-16,0,.5),
           box('plug',(-9,-5,-3),(-.25,5,1.4),black,.2),
           box('lip',(-3.7,-5,1.4),(-.25,5,3),black,.2),
           box('root',(-9,-5,1.4),(-7.2,5,3),black,.1)]
    for x in range(-105,-40,6):
        parts.append(box('tread',(x,-5,7.5),(x+2,5,7.9),black,.18))
    return parts


def blade():
    black,steel,_,__,white,red=palette()
    a=[box('body',(0,-21,-7),(14,21,6),black,1),
       box('strip',(11,-19,6),(13,19,6.5),white,.2),
       box('guard',(1,-19,6),(3,19,6.5),orange(),.2)]
    for x in range(5):
        a.append(box('edge',(4+1.35*x,-18,6),(4.7+1.35*x,18,6.45),steel,.13))
    a.append(box('sole',(-9,-7,-5.5),(0,7,-3.55),black))
    for s in (-6.25,6.25):
        a.append(box('side',(-9,s-.75,-3.55),(0,s+.75,5.5),black))
    for lo,hi in [(-9,-7.2),(-3.7,0)]:
        a.append(box('bridge',(lo,-5.5,3.55),(hi,5.5,5.5),black))
    return a


@K.model
def shaver_blades():
    parts=blade()
    joints={}
    for y,name in [(-4.5,'one'),(.25,'two')]:
        # Entry ramp flexes clear of the lip. Vertical inside face bears on withdrawal.
        profile=[(5.55,-7.05),(3.55,-7.05),(2.25,-5.2),(2.25,-4.35),(5.55,-4.35)]
        parts.append(K.extrude(name,np.array(profile)*.001,y*.001,(y+4.25)*.001,orange(),axes='zxy'))
        joints[name]=dict(joint='slide',axis=[0,0,1],limits=[0,.0016],q0=0.)
    return parts,joints


@K.model
def shaver_magazine():
    ice=K.material('frosted',(.72,.84,.83),.25)
    parts=[box('floor',(-11,-23,-2),(92,23,0),ice,.75)]
    for x in [-10.5,15,40.5,66,91.5]:
        parts.append(box('partition',(x-.5,-22,0),(x+.5,22,10),ice,.2))
    for y in [-22.5,22.5]:
        parts.append(box('rail',(-11,y-.5,0),(92,y+.5,3),ice))
    for x in (0,25.5,51,76.5):
        for y in [-16,14]:
            parts.append(box('shelf',(x,y,0),(x+14,y+2,4),ice))
    return parts


@K.model
def shaver_mat():
    black,steel,_,__,white,red=palette()
    green=K.material('sea_green',(.015,.315,.27),.63)
    light=K.material('softbox',(1,.985,.96),.5,emit=7.)
    a=[box('ceiling',(-880,-730,1100),(880,700,1110),light),
       box('desk',(-442,-395,-32),(442,398,-2),white,4),
       box('cover',(-440,-390,-2),(440,390,0),green),
       box('floor',(-1700,-1400,-810),(1700,1400,-750),steel),
       box('wall',(-1300,586,-800),(1300,630,1460),white)]
    a.append(box('lid',(225,-125,0),(285,-12,2),white,1))
    for x in (225,283):
        a.append(box('lip',(x,-125,2),(x+2,-12,9),white,.8))
    for y in (-125,-14):
        a.append(box('lip',(227,y,2),(283,y+2,9),white,.8))
    return a
