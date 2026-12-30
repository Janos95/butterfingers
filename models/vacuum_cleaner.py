"""HD-EPIC P02. Storage cup local centre is the origin, floor at -212 mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(p):
    return np.asarray(p,float)*.001


def box(n,a,b,m,r=0):
    return K.box(n,mm(a),mm(b),m,r*.001,2)


def ring(n,p,m,x=0,y=0,k=48):
    return K.move(K.revolve(n,mm(p),m,k),mm([x,y,0]))


def colours():
    return [K.material(n,c,.48) for n,c in [('graphite',(.185,.19,.215)),('hose',(.56,.076,.12)),
            ('brush',(.08,.08,.1)),('coral',(.91,.16,.13)),('cyclone',(.95,.41,.12)),('smoke',(.35,.35,.43))]]


@model
def vacuum_brush():
    dark,red,bristle,button,_,_=colours()
    parts=[ring('fitting',[(17,0),(20.8,0),(20.8,44),(17,52),(15,52),(15,38),(17,36)],dark,k=72),
           ring('tube',[(12,52),(15,52),(15,195),(12,195)],dark),
           box('catch',(17,-9,31),(26,9,49),button,1.5),
           box('slide',(-19,-19,184),(19,19,226),dark,4)]
    def oval(z,x,y):
        return mm([(x*np.cos(t),y*np.sin(t),z) for t in np.arange(32)*np.pi/16])
    parts.append(K.loft('bonnet',[oval(226,17,18),oval(244,18,29),oval(249,18,31)],dark))
    parts.append(K.loft('tuft',[oval(249,18,31),oval(265,18,34)],bristle))
    return parts


@model
def upright_vacuum():
    dark,red,black,button,orange,smoke=colours()
    parts=[box('floor',(-1800,-1700,-252),(1800,1900,-212),K.material('floor',(.65,.57,.48))),
           box('mat',(-5,-620,-212),(650,390,-208),black),
           box('wall',(-840,-1500,-212),(-810,1500,1600),K.material('wall',(.81,.81,.78))),
           box('foot',(-240,-120,-212),(60,14,-166),dark,8),
           box('roller',(-244,-152,-211),(64,-94,-147),smoke,10),
           box('base',(-175,-102,-177),(-20,59,-96),dark,7),
           ring('bin',[(0,-156),(75,-156),(75,104),(0,104)],smoke,-100,-85),
           ring('cap',[(0,104),(81,104),(81,122),(46,153),(0,153)],orange,-100,-85),
           ring('top',[(0,143),(39,143),(39,164),(0,164)],smoke,-100,-85),
           ring('hose',[(0,-116),(29,-116),(29,577),(0,577)],red,-69,0),
           ring('support',[(0,-12),(26,-12),(26,31),(21.55,31),(21.55,0),(0,0)],dark,k=72),
           box('bridge',(-68,-17,-14),(-6,17,-3),dark,1),
           box('spine',(-94,-37,-132),(-56,-20,586),dark,3),
           box('handle',(-88,-93,560),(-54,26,635),red,9)]
    for i,t in enumerate(np.arange(12)*np.pi/6):
        parts.append(ring('cone',[(0,80),(13,80),(21,127),(15,133),(0,133)],orange,-100+63*np.cos(t),-85+63*np.sin(t),16))
    for x in [-132,2]:
        parts.append(K.move(K.extrude('wheel',K.circle(.028,24),-.016,.016,dark,.002),mm([x,55,-184]),(0,90,0)))
        parts.append(box('brace',(x-10,0,-190),(x+10,54,-150),dark,1))
    return parts+lamps([(.38,-.36),(.39,.56)],1.24)
