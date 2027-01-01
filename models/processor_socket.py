"""AM4 outer pin rows at 1 mm pitch. All dimensions in mm."""
from math import radians
from models import kit as K




def lathe(n,pts,c,sides):
    return K.revolve(n,[K.mm(v) for v in pts],c,sides)


SITES=[(x,y) for x in range(-19,20) for y in range(-19,20)
       if max(abs(x),abs(y))==19 and min(abs(x),abs(y))<19]


@K.model
def pin_package():
    gold=K.material('gold',(.93,.69,.17),.26,.67)
    sub=K.box('carrier', K.mm((-20,-20,0)), K.mm((20,20,1.6)), K.material('pcb',(.04,.28,.2)))
    plate=K.box('spreader', K.mm((-17.5,-17.5,1.6)), K.mm((17.5,17.5,4.2)), K.material('nickel',(.75,.75,.74),.32,.6))
    dot=K.extrude('corner',[K.mm(p) for p in [(-19.9,-19.9),(-17.55,-19.9),(-19.9,-17.55)]],.0016,.00163,gold)
    return [sub,plate,dot]+[K.move(lathe('pin'+str(i),[(0,-1.6),(.105,-1.6),(.125,-1.56),(.125,0),(0,0)],gold,8),
                                   K.mm((x,y,0))) for i,(x,y) in enumerate(SITES)]


@K.model
def pin_socket():
    plastic=K.material('socket',(.17,.16,.16))
    socket=K.box('top', K.mm((-21,-21,-3)), K.mm((21,21,0)), plastic)
    for i,(x,y) in enumerate(SITES):
        K.cut(socket,K.move(lathe('bore'+str(i),[(0,-4),(.425,-4),(.425,1),(0,1)],plastic,12),K.mm((x,y,0))))
    return [socket]


@K.model
def socket_board():
    black=K.material('slot',(.075,.078,.08))
    grey=K.material('case',(.19,.195,.2))
    steel=K.material('steel',(.69,.71,.73),.28,.72)
    out=[K.box('board', K.mm((-110,-136,-9)), K.mm((110,124,-7)), K.material('board',(.04,.08,.072))),
         K.box('pedestal', K.mm((-24,-26,-7)), K.mm((23,22,-3)), black),
         K.box('hinge', K.mm((-29,-28,-7)), K.mm((23,-21,-1)), grey),
         K.box('catch', K.mm((-29,16,-7)), K.mm((-23,22,.45)), grey),
         K.box('cooler', K.mm((-85,-40,-7)), K.mm((-64,38,16)), grey),
         K.box('table', K.mm((-470,-390,-37)), K.mm((470,410,-9)), K.material('table',(.41,.32,.25))),
         K.box('panel', K.mm((-440,-530,1020)), K.mm((480,360,1050)), K.material('light',(1,1,1),emit=15))]
    for i in range(4):
        x=50+9*i
        out.append(K.box('memory'+str(i), K.mm((x,-71,-7)), K.mm((x+6,71,9)), grey if i%2==0 else black))
        out.append(K.box('channel'+str(i), K.mm((x+2,-67,9)), K.mm((x+4,67,9.1)), black))
    for i in range(12):
        y=-35+6*i
        out.append(K.box('fin'+str(i), K.mm((-84,y,16)), K.mm((-64,y+2,21)), black))
    rod=K.move(lathe('lever',[(0,0),(1.35,0),(1.35,39),(1.9,39),(1.9,49),(0,49)],steel,24),rot=(-90,0,0))
    rod.location=K.mm((-26,-24,2.4))
    out.append(rod)
    return out,dict(lever=dict(joint='hinge',axis=[1.,0.,0.],limits=[0.,radians(80)],q0=radians(76)))
