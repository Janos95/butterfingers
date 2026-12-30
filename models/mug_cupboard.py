"""Cupboard in HD-EPIC P01-20240204-142301, mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.breaker_rail import block


@model
def high_cabinet():
    ivory=K.material('ivory',(.83,.8,.74),.62)
    navy=K.material('paint',(.10,.14,.18))
    glass=K.material('glass',(.72,.83,.85),.16,clear=.74)
    steel=K.material('hinge',(.39,.38,.37),.35,.5)
    box=[block('floor',(-319,0,-18),(275,315,0),ivory),
         block('wall',(-319,302,0),(275,315,550),ivory),
         block('left',(-319,0,0),(-301,302,550),ivory),
         block('right',(257,0,0),(275,302,550),ivory),
         block('ceiling',(-301,0,530),(257,302,550),ivory),
         block('shelf',(-301,12,247),(257,302,253),glass),
         block('door',(-321,-20,-20),(-133,0,549),navy),
         block('open',(263,-288,-20),(281,0,549),navy),
         block('hinge',(221,0,69),(257,72,105),steel),
         block('trim',(-319,0,-53),(275,20,-18),navy),
         block('counter',(-760,-620,-598),(760,310,-560),K.material('wood',(.6,.38,.24)))]
    for x in (-167,-68,38,146):
        cup=K.revolve('tumbler',np.array([(0,112),(31,112),(40,0),(37,0),(28,108),(0,108)])*.001,glass,24)
        box.append(K.move(cup,(x*.001,.12,.253)))
    return box


@model
def inverted_mug(r=37,h=95,rgb=(.8,.8,.8),smoke=False):
    m=K.material('glaze',rgb,.23,clear=.14 if smoke else 0.)
    t=3 if smoke else 4
    ring=K.revolve('mug',np.array([(0,h-5),(r-t,h-5),(r-t,.5),(r-t+.5,0),(r-.5,0),(r,.5),(r,h-5),(r-2,h-2),(r-5,h),(r-9,h),(r-10,h-2),(0,h-2)])*.001,m,32)
    a=.65*r
    p=np.array([(r-1,.24*h),(r+.82*a,.24*h),(r+1.18*a,.36*h),(r+1.18*a,.59*h),(r+.9*a,.76*h),(r-1,.76*h)])
    path=[(x*.001,0,z*.001) for x,z in K.smooth(p,4)]
    return [ring,K.sweep('loop',path,K.circle(.005,10),m,(0,1,0))]


@model
def blue_flask():
    m=K.material('blue',(.06,.14,.28))
    return [K.revolve('flask',np.array([(0,0),(34,0),(34,134),(16,153),(16,181),(0,181)])*.001,m,24),
            block('cap',(-18,-18,181),(18,18,197),K.material('orange',(.9,.39,.12)),4)]
