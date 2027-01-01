"""Flip-top storage beaker. Four local rim ledges, four window clasps."""
from models import kit as K
from math import cos,sin,radians


@K.model
def four_beaker():
    frost=K.material('frost',(.70,.80,.86),.29,clear=.4)
    blue=K.material('stripe',(.04,.33,.7),.38)
    out=[K.revolve('bottle',[(0,0),(.029,0),(.029,.145),(.0255,.145),(.0255,.004),(0,.004)],frost,64),
         K.revolve('label',[(.029,.029),(.0294,.029),(.0294,.068),(.029,.068)],blue,64)]
    for a in range(45,360,90):
        out.append(K.move(K.box('ledge',(.026,-.010,.135),(.035,.010,.1448),frost,.0005),rot=(0,0,a)))
    return out


@K.model
def four_blue():
    blue=K.material('blue',(.021,.078,.65),.32)
    white=K.material('ice',(.78,.87,.99),.48)
    red=K.material('red',(.95,.045,.024),.33)
    parts=[K.extrude('cap',K.rounded_rect((-.034,-.034),(.034,.034),.022),0,.016,blue,.0006),
           K.revolve('seal',[(.020,-.003),(.0235,-.003),(.0235,0),(.020,0)],white,48),
           K.box('picture',(-.014,-.014,.016),(.014,.014,.0164),white),
           K.extrude('heart',
                     [(.012,.006),(.008,.010),(.004,.010),(0,.006),(-.004,.010),(-.008,.010),(-.012,.006),(-.012,.002),(0,-.010),(.012,.002)],
                     .0164, .0167, red)]
    joints={}
    for a in range(45,360,90):
        name='clip'+str(a)
        x,y=cos(radians(a)),sin(radians(a))
        parts.append(K.move(K.box('pin',(.034,-.011,.0015),(.038,.011,.005),blue,.00045),rot=(0,0,a)))
        # Closed, the inner edge of the crossbar is 3.5 mm under the ledge.
        bar=K.box(name,(-.001,-.010,-.0015),(.019,.010,.0015),blue,.00045)
        K.cut(bar,K.box('window',(.003,-.007,-.004),(.0137,.007,.004),blue))
        K.join(bar,K.box('hook',(.0137,-.009,-.0065),(.018,.009,.0005),blue,.00035))
        K.move(bar,rot=(0,0,a))
        bar.location=(.038*x,.038*y,.003)
        parts.append(bar)
        joints[name]=dict(joint='hinge',axis=[-y,x,0.],limits=[0.,1.58],q0=0.,mass=.0035,damping=.0008,friction=.005)
    return parts,joints


@K.model
def four_tray():
    m=K.material('white',(.97,.97,.96),.38)
    plate=K.extrude('plate',K.rounded_rect((-.083,-.103),(.083,.103),.016),0,.011,m)
    K.cut(plate,K.extrude('well',K.rounded_rect((-.078,-.098),(.078,.098),.012),.004,.014,m))
    return [K.bevel(plate,.001)]
