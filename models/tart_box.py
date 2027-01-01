"""Tart keeper and hinged clips, mm."""
import numpy as np
from models import kit as K
from models.room import lamps




def disk(n,r,z,Z,m,x=0,y=0,k=48):
    return K.move(K.extrude(n,K.circle(r*.001,k),z*.001,Z*.001,m),K.mm([x,y,0]))



def palette():
    return (K.material('box',(.84,.91,.96),.3,clear=.68),
            K.material('blue',(.23,.39,.68),.38),
            K.material('clip',(.69,.83,.91),.38,clear=.25))


def rim(x,y,z,h,w,m):
    return [K.box('rail', K.mm((-x,v-w/2,z)), K.mm((x,v+w/2,z+h)), m)
            for v in [-y+w/2,y-w/2]]+[
            K.box('rail', K.mm((v-w/2,-y+w,z)), K.mm((v+w/2,y-w,z+h)), m) for v in [-x+w/2,x-w/2]]


@K.model
def tart_tray():
    clear,blue,grey=palette()
    pastry=K.material('pastry',(.95,.72,.42))
    custard=K.material('curd',(1.,.9,.49))
    red=K.material('berry',(.63,.084,.14))
    p=[K.box('floor', K.mm((-94,-69,0)), K.mm((94,69,3)), clear)]+rim(94,69,3,51,2,clear)+rim(99,74,54,6,7,grey)
    for x in (-45,45):
        for y in (-32,32):
            p.extend([K.box('puff', K.mm((x-39,y-30,3)), K.mm((x+39,y+30,30)), pastry, .004, 2),
                      disk('curd',25,30,33,custard,x,y,20)])
            for u,v in [(-8,-6),(8,-7),(0,8)]:
                p.append(disk('raspberry',8,33,46,red,x+u,y+v,12))
    return p


@K.model
def tart_lid():
    clear,blue,grey=palette()
    p=[K.box('top', K.mm((-102,-77,0)), K.mm((102,77,3)), clear, .001, 2)]+rim(101,76,3,2,5,blue)
    # Inner skirt registers against the inside of the container.
    p+=rim(90.8,65.8,-5,5,1.8,grey)
    joints={}
    for name,(x,y),w in [('east',(102,0),27),('west',(-102,0),27),
                         ('near',(0,-77),58),('far',(0,77),58)]:
        a=np.degrees(np.arctan2(y,x))
        parts=[K.box('tab', K.mm((0,-w,-1.25)), K.mm((24,w,1.25)), grey, .0005, 2),
               K.box('return', K.mm((14,-w+3,-6.3)), K.mm((17,w-3,-1)), grey, .00035, 2)]
        for ob in parts:
            K.move(ob,rot=(0,0,a))
        wing=K.group(name,parts)
        joints[name]=K.hinged(wing,K.mm([x,y,1.5]),(0,np.pi/2),axis=(-np.sin(np.radians(a)),np.cos(np.radians(a)),0))
        p.append(wing)
    return p,joints


@K.model
def tart_counter():
    clear,blue,grey=palette()
    white=K.material('counter',(.86,.84,.77))
    dark=K.material('tin',(.27,.29,.33))
    p=[K.box('floor', K.mm((-1400,-1100,-800)), K.mm((1400,1400,-734)), white),K.box('table', K.mm((-424,-355,-35)), K.mm((424,550,0)), white),
       K.box('lower', K.mm((-96,196,0)), K.mm((96,334,60)), grey, .004, 2),
       K.box('lowerlid', K.mm((-102,188,60)), K.mm((102,342,65)), clear, .002, 2),
       K.box('plate', K.mm((-319,183,0)), K.mm((-160,374,59)), grey, .004, 2),
       K.box('seal', K.mm((-322,180,59)), K.mm((-157,377,66)), blue, .002, 2)]
    p += [K.move(o,K.mm([0,265,0])) for o in rim(101,76,65,3,5,blue)]
    p.append(K.box('pan', K.mm((182,-139,0)), K.mm((405,113,16)), dark, .004, 2))
    for x in [221,292,363]:
        for y in [-106,-45,16,77]:
            p.append(disk('well',28,16,17,grey,x,y,20))
    return p+lamps([(-.26,-.26),(.24,.33)],1.02)
