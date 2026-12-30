"""Double spindle shelf and replacement roll. Drawings in mm."""
from math import pi
from models import kit as K
from models.kit import model


def mm(p):
    return tuple(x*.001 for x in p)


@model
def bath_roll():
    paper=K.material('tissue',(.94,.93,.87),.93)
    card=K.material('tube',(.66,.55,.39),.86)
    return [K.revolve('roll',[mm(p) for p in [(15.65,-49),(37.5,-49),(38,-48.5),(38,48.5),(37.5,49),(15.65,49)]],paper,64),
            K.revolve('core',[mm(p) for p in [(15,-49),(15.65,-49),(15.65,49),(15,49)]],card,64)]


@model
def bath_shelf():
    black=K.material('black',(.093,.09,.10),.38,.42)
    white=K.material('wall',(.72,.74,.75))
    out=[]
    def b(n,p,q,m=black):
        out.append(K.box(n,mm(p),mm(q),m))
    b('wall',(-1200,78,-765),(1200,98,1400),white)
    b('floor',(-1200,-1500,-780),(1200,78,-765),K.material('tile',(.48,.47,.43)))
    b('shelf',(-151,-43,63),(151,78,69))
    b('post',(-6,-7,-8),(6,78,9))
    b('plate',(-25,73,-18),(25,78,63))
    for j,s in enumerate([-1,1]):
        spindle=K.revolve('axle'+str(j),[mm(p) for p in [(0,6),(4.5,6),(4.5,118),(7,118),(7,126),(0,126)]],black,40)
        spindle.rotation_euler.y=s*pi/2
        out.append(spindle)
    b('lamp',(-880,-740,1110),(550,-140,1130),K.material('light',(1,1,1),emit=13.))
    return out
