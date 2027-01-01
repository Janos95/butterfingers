"""HD-EPIC P02. Storage cup local centre is the origin, floor at -212 mm."""
import numpy as np
from models import kit as K
from models.room import lamps




def ring(n,p,m,x=0,y=0,k=48):
    return K.move(K.revolve(n,K.mm(p),m,k),K.mm([x,y,0]))


def colours():
    return [K.material(n,c,.48) for n,c in [('graphite',(.185,.19,.215)),('hose',(.56,.076,.12)),
            ('brush',(.08,.08,.1)),('coral',(.91,.16,.13)),('cyclone',(.95,.41,.12)),('smoke',(.35,.35,.43))]]


@K.model
def vacuum_brush():
    dark,red,bristle,button,_,_=colours()
    parts=[ring('fitting',[(17,0),(20.8,0),(20.8,44),(17,52),(15,52),(15,38),(17,36)],dark,k=72),
           ring('tube',[(12,52),(15,52),(15,195),(12,195)],dark),
           K.box('catch', K.mm((17,-9,31)), K.mm((26,9,49)), button, .0015, 2),
           K.box('slide', K.mm((-19,-19,184)), K.mm((19,19,226)), dark, .004, 2)]
    def oval(z,x,y):
        return K.mm([(x*np.cos(t),y*np.sin(t),z) for t in np.arange(32)*np.pi/16])
    parts.append(K.loft('bonnet',[oval(226,17,18),oval(244,18,29),oval(249,18,31)],dark))
    parts.append(K.loft('tuft',[oval(249,18,31),oval(265,18,34)],bristle))
    return parts


@K.model
def upright_vacuum():
    dark,red,black,button,orange,smoke=colours()
    parts=[K.box('floor', K.mm((-1800,-1700,-252)), K.mm((1800,1900,-212)), K.material('floor',(.65,.57,.48))),
           K.box('mat', K.mm((-5,-620,-212)), K.mm((650,390,-208)), black),
           K.box('wall', K.mm((-840,-1500,-212)), K.mm((-810,1500,1600)), K.material('wall',(.81,.81,.78))),
           K.box('foot', K.mm((-240,-120,-212)), K.mm((60,14,-166)), dark, .008, 2),
           K.box('roller', K.mm((-244,-152,-211)), K.mm((64,-94,-147)), smoke, .01, 2),
           K.box('base', K.mm((-175,-102,-177)), K.mm((-20,59,-96)), dark, .007, 2),
           ring('bin',[(0,-156),(75,-156),(75,104),(0,104)],smoke,-100,-85),
           ring('cap',[(0,104),(81,104),(81,122),(46,153),(0,153)],orange,-100,-85),
           ring('top',[(0,143),(39,143),(39,164),(0,164)],smoke,-100,-85),
           ring('hose',[(0,-116),(29,-116),(29,577),(0,577)],red,-69,0),
           ring('support',[(0,-12),(26,-12),(26,31),(21.55,31),(21.55,0),(0,0)],dark,k=72),
           K.box('bridge', K.mm((-68,-17,-14)), K.mm((-6,17,-3)), dark, .001, 2),
           K.box('spine', K.mm((-94,-37,-132)), K.mm((-56,-20,586)), dark, .003, 2),
           K.box('handle', K.mm((-88,-93,560)), K.mm((-54,26,635)), red, .009, 2)]
    for i,t in enumerate(np.arange(12)*np.pi/6):
        parts.append(ring('cone',[(0,80),(13,80),(21,127),(15,133),(0,133)],orange,-100+63*np.cos(t),-85+63*np.sin(t),16))
    for x in [-132,2]:
        parts.append(K.move(K.extrude('wheel',K.circle(.028,24),-.016,.016,dark,.002),K.mm([x,55,-184]),(0,90,0)))
        parts.append(K.box('brace', K.mm((x-10,0,-190)), K.mm((x+10,54,-150)), dark, .001, 2))
    return parts+lamps([(.38,-.36),(.39,.56)],1.24)
