"""R8 tooling. Spindle coordinates in mm relative to nose plane.
Moving parts use local +Z down from top of collet / root of male thread.
"""
import numpy as np
from models import kit as K
from models.metric_thread import tooth

P=.00127
R=.0111125/2-3*np.sqrt(3)*P/16


def steel():
    return K.material('steel',(.46,.49,.51),.33,.70)





@K.model
def collet():
    c=steel()
    bore=(R+.00015+.25*P)*1000
    o=K.revolve('collet', K.mm([(bore,0),(11.55,0),(12.05,.5),(12.05,49),(11.5,51),(11.5,69),
                     (15.875,98.6),(15.875,102.3),(6.35,102.3),(6.35,23),(bore,23)]), c, 96)
    K.cut(o,K.box('key', K.mm((-1.984,9.67,-1)), K.mm((1.984,13,52)), c))
    for i in range(3):
        K.cut(o,K.move(K.box('split', K.mm((5,-.43,59)), K.mm((17,.43,103)), c),rot=(0,0,120*i)))
    return [o,tooth(R+.00015,P,.01905,True,c,24,d=.0111125,play=.00015)]


@K.model
def mill_bar():
    c=steel()
    rod=K.revolve('shaft', K.mm([(0,-355.73),(6.35,-355.73),(6.35,0),((R-.25*P)*1e3,0),((R-.25*P)*1e3,16.51),(0,16.51)]), c, 48)
    seat=K.revolve('washer', K.mm([(0,-359.73),(12,-359.73),(12,-355.73),(0,-355.73)]), c, 64)
    hexagon=K.extrude('hex',K.circle(.01905/np.sqrt(3),6),-.37973,-.35973,c)
    return [rod,seat,hexagon,tooth(R,P,.01651,False,c,24,d=.0111125)]


@K.model
def mill_quill():
    c=steel()
    dark=K.material('gunmetal',(.115,.13,.14),.35,.55)
    # A shallow relief between the end journals of the drawbar.
    shell=K.revolve('spindle', K.mm([(15.875,0),(29,0),(29,18),(43,18),(43,468),(6.58,468),
                         (6.58,447),(8,447),(8,139),(6.58,139),(6.58,111),
                         (12.22,111),(12.22,25)]), c, 112)
    pin=K.move(K.revolve('pin', K.mm([(0,0),(1.75,0),(1.75,3),(0,3)]), dark, 24),K.mm((0,-13.55,59)),(-90,0,0))
    from models.mill_shop import surroundings
    return surroundings(shell,pin)
