"""Steel key stock and task board. Units mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(p):
    return np.asarray(p,float)*.001


def box(n,p,q,m,r=0):
    return K.box(n,mm(p),mm(q),m,r*.001,2)


def disk(n,r,z,Z,m,x=0,y=0,k=48):
    return K.move(K.extrude(n,K.circle(r*.001,k),z*.001,Z*.001,m),mm([x,y,0]))

from sims.five_board_pegs.five_board_pegs import specs


def peg(i):
    w,h,*_=specs[i]
    m=K.material('steel',(.54,.55,.57),.38,.51)
    return [box('key',(-w/2,-h/2,0),(w/2,h/2,50),m) if h else disk('pin',w/2,0,50,m,k=12)]


@model
def wide_rectangular_peg():
    return peg(0)


@model
def narrow_rectangular_peg():
    return peg(1)


@model
def square_peg():
    return peg(2)


@model
def thick_round_peg():
    return peg(3)


@model
def thin_round_peg():
    return peg(4)


@model
def peg_board():
    white=K.material('plastic',(.94,.94,.90))
    grey=K.material('table',(.7,.71,.71))
    steel=K.material('steel',(.54,.55,.57),.38,.51)
    black=K.material('connector',(.095,.09,.08))
    panel=box('plate',(-220,-220,0),(220,220,15),white)
    racks=[box('prism rack',(349,48,6),(391,155,23),white),
           box('pin rack',(436,-194,6),(478,-89,23),white)]
    for i,(w,h,x,y,u,v) in enumerate(specs):
        for part,a,b,c in [(panel,u,v,.2),(racks[int(i>=3)],x,y,.7)]:
            K.cut(part,box('socket',(a-w/2-c,b-h/2-c,-5),(a+w/2+c,b+h/2+c,30),white)
                  if h else disk('socket',w/2+c,-5,30,white,a,b,12))
    K.cut(racks[0],box('empty',(361,62,0),(379,74,30),white))
    K.cut(racks[1],disk('empty',9,0,30,white,457,-176))
    parts=[panel,*racks,box('bench',(-650,-470,-30),(840,530,0),grey),
           box('rack base',(349,48,0),(391,155,6),white),box('base',(436,-194,0),(478,-89,6),white),
           disk('last',2,23,56,steel,457,-110,16),
           box('large key',(62,-90,15),(78,-80,50),steel),
           disk('large pin',8,15,50,steel,75,146),
           box('socket',(-18,-124,15),(18,-91,108),black,2),
           box('connector',(-34,51,15),(34,86,67),grey,1),
           box('gears',(133,-85,15),(194,57,20),steel),
           box('plug',(-110,97,15),(-86,114,95),black)]
    for i in range(5):
        for y in [64,73]:
            parts.append(disk('terminal',2.8,67,67.2,black,7*i-14,y,12))
    for y,r in [(-54,29),(-4,20),(27,10)]:
        parts.extend([disk('wheel',r,20,36,white,164,y,32),
                      disk('hub',5,36,40,steel,164,y,16)])
    for x,y in [(-170,-173),(-192,160),(-95,-14)]:
        parts.append(disk('post',8,15,49,steel,x,y))
    return parts+lamps([(-.3,-.3),(.44,.25)],1.15)
