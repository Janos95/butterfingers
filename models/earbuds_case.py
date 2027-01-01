"""Xense charging fixture. Dimensions in mm, local zero at the board surface."""
import numpy as np
from models import kit as K



def lilac():
    return K.material('lilac', (.49,.46,.72), .28)


def stem(z, h, r, x=0):
    return K.move(K.extrude('stem', K.circle(.001*r, 32), .001*z, .001*(z+h), lilac()),
                  (.001*x,0,0))


@K.model
def lilac_earbud(side=1):
    # The bulb projects towards the middle of the pair.
    rings = [(18,5,1),(19,7,2),(21,8,3),(24,8.5,3),(28,8.5,3),
             (31,7.7,3.3),(33,6,4),(34,3,4)]
    bulb = K.loft('bulb', [[(.001*(x-side*d),.001*y*.91,.001*z)
                            for x,y in K.circle(r,24)] for z,r,d in rings], lilac())
    dark = K.material('port', (.028,.021,.035), .62)
    vent = K.move(K.extrude('vent',K.circle(.0009,12),.034,.0341,dark),(-side*.005,0,0))
    return [K.revolve('stem', [(0,0),(.0032,0),(.0038,.0006),(.0038,.019),(0,.019)],lilac(),32),
            bulb,vent]


@K.model
def earbud_cradle():
    # Case supported at the height where the other robot holds it.
    black = K.material('rubber',(.024,.021,.032),.65)
    base = K.box('case', K.mm((-34,-15,0)), K.mm((34,15,26)), lilac(), .005)
    for s in [-1,1]:
        K.cut(base,stem(3,25,4.4,s*23))
        K.cut(base,stem(21,9,9.6,s*20))
    lid = K.box('lid', K.mm((-34,-30,0)), K.mm((34,0,14)), lilac(), .004)
    for s in [-1,1]:
        K.cut(lid,K.move(stem(-2,13,10,s*20),(0,-.015,0)))
    # Three alternating hinge knuckles on the existing X axis. The middle
    # one turns with the lid. Keep the two socket bores clear.
    hinge = K.material('hinge', (.25,.22,.43), .36)
    def barrel(x0, x1):
        return K.extrude('knuckle', K.circle(.0026, 24), x0*.001, x1*.001,
                         hinge, axes='yzx')
    for x in (-13,13):
        K.join(base, K.box('lug', K.mm((x-4,9,20)), K.mm((x+4,16,25)), lilac(), .0006))
        K.join(base, K.move(barrel(x-4,x+4), (0,.015,.026)))
    K.join(lid, K.box('leaf', K.mm((-8.8,-6,.4)), K.mm((8.8,1,5)), lilac(), .0006))
    K.join(lid, barrel(-8.8,8.8))
    lid.location = 0,.015,.026
    lid.name = 'lid'
    return [base,K.box('stand', K.mm((-30,-12,-92)), K.mm((30,12,0)), black, .002),lid], {
        'lid':dict(joint='hinge',axis=[-1.,0.,0.],limits=[0.,np.radians(101)],q0=np.radians(101))}


@K.model
def earbuds_fixture():
    white = K.material('ivory',(.77,.78,.81),.66)
    dark = K.material('desk',(.035,.05,.052),.76)
    board = K.box('fixture', K.mm((-144,-35,-24)), K.mm((180,105,0)), white, .004)
    for x,y in [(96,40),(15,47)]:
        K.cut(board,K.move(stem(-20,24,4.6,x),(0,y*.001,0)))
    parts = [board,K.box('bench', K.mm((-750,-620,-60)), K.mm((750,620,-24)), dark),
             K.box('wall', K.mm((-850,610,-600)), K.mm((850,630,1000)), white),
             K.box('lamp', K.mm((-420,-500,1100)), K.mm((350,230,1110)), K.material('light',(.99,.98,1),.5,emit=10))]
    for x,y in [(15,95),(96,95),(160,95),(160,40),(160,-20)]:
        parts.append(K.move(K.extrude('post',K.circle(.005,16),0,.014,dark),(.001*x,.001*y,0)))
    return parts
