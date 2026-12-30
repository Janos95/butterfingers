"""HomER v2 #758, bottom of the notebook. All distances in mm."""
import numpy as np
from models import kit as K
from models.computer_and_scales import box,disc,palette,lamp


def shell():
    return K.material('graphite_case',(.047,.051,.061),.53)


@K.model
def service_notebook():
    black,steel,green,gold,white,red=palette()
    grey=shell()
    p=[]
    def b(n,x,y,z,X,Y,Z,m=grey,r=0):
        p.append(box(n,(x,y,z),(X,Y,Z),m,r))
    b('lid',-171,-60,0,171,111,17,black,1)
    b('left',-171,-110,0,-98,-60,26,grey,1)
    b('right',98,-110,0,171,-60,26,grey,1)
    b('shell',-171,-60,17,33,111,26)
    b('bridge',37,-60,17,115,-36,26)
    b('back',37,10,17,115,111,26)
    b('right_edge',115,-60,17,171,111,26)
    b('board',37,-36,17,115,10,18,green)
    for y in (-36,3):
        b('ledge',37,y,18,115,y+7,23.5)
    b('seat',108,-29,18,115,3,23.5)
    b('socket',45,-29,18,50,3,18.6,black)
    b('end',42,-29,18,45,3,23.5,black)
    p.append(K.extrude('hood',np.array([(45,19.9),(45.8,19.9),(49,22.5),(49,23.5),(45,23.5)])*.001,-.029,.003,black,axes='xzy'))
    for y in (-29,2.3):
        b('key',45,y,18.6,51,y+.7,21.2,black)
    b('rear_rest',93,-28,18,100,2,18.6,black)
    for y in (-33,1):
        b('lip',33,y,24.86,37,y+6,26,black)
    # Pockets for the two tongues below the edge of the hatch.
    b('sill',33,-60,17,37,111,23.5)
    for lo,hi in [(-60,-33),(-27,1),(7,111)]:
        b('trim',33,lo,23.5,37,hi,26)
    b('drive_cage',-149,22,26,-56,92,26.6,steel)
    for x in range(-140,-55,16):
        for y in range(30,91,15):
            p.append(disc('dimple',4,26.6,.1,black,x,y))
    b('label',30,41,26,113,73,26.15,white)
    for y in [48,52,56,65]:
        b('ink',36,y,26.15,87,y+1,26.24,black)
    for x in range(-76,-26,4):
        b('vent',x,-37,26,x+2,-14,26.1,black)
    b('dock',-46,-47,26,37,-39,26.5,steel)
    b('port',-44,-46,26.5,35,-40,26.7,black)
    joints={}
    for s,n in [(-1,'left_lock'),(1,'right_lock')]:
        for y in [-94,94]:
            p.append(disc('foot',6,26,1.5,black,157*s,y))
        a=np.array([(100,-97),(100,-87),(95.6,-87),(95.6,-90),(98,-97)],float)
        a[:,0]*=s
        p.append(K.extrude(n,a[::s]*.001,.008,.014,steel))
        joints[n]=dict(joint='slide',axis=[s,0,0],limits=[0,.0026],q0=0.)
    return p,joints


@K.model
def mini_radio_board():
    black,steel,green,gold,white,red=palette()
    return [box('pcb',(-25.5,-15,0),(25.5,15,1),green),
            box('can',(-18,-13,1),(21,13,3.6),steel,.3),
            box('label',(-16,-11,3.6),(19,11,3.7),white),
            *[box('ink',(-12,y,3.7),(9,y+1,3.76),black) for y in (-7,-4,0,7)],
            *[disc('antenna',1.2,1,1.8,gold,23,y) for y in (-11,11)],
            *[box('gold',(-25.5,y,1),(-21,y+1,1.06),gold)
              for y in range(-14,15,2) if y!=8]]


@K.model
def wireless_hatch():
    black,steel,_,_,_,_=palette()
    return [box('cover',(-38,-22.4,0),(38,22.4,2.4),shell(),.45),
            *[box('tongue',(-41,y,.12),(-37,y+5,1.15),black) for y in (-19.5,14.5)],
            *[box('grid',(-17,y,2.4),(5,y+1.1,2.5),black) for y in range(-12,14,3)],
            disc('bore',2.4,2.4,.1,black,34)]


@K.model
def notebook_cells():
    black,steel,green,gold,white,red=palette()
    cell=K.material('wrap',(.026,.47,.54),.5)
    p=[box('tray',(-94,-23,0),(94,23,2),black),
       box('front',(-94,-23,2),(94,-21,20),black),
       box('rear',(-94,21,2),(94,23,20),black)]
    for s in (-1,1):
        x=94 if s==1 else -97
        p.extend([box('rim',(x,y,0),(x+3,Y,20),black) for y,Y in [(-23,-14),(0,23)]])
        for i in [-1,0,1]:
            c=disc('cell',9,-30.6,61.2,cell,bevel=.5)
            K.move(c,rot=(0,90,0))
            p.append(K.move(c,(i*.062,s*.0095,.011)))
    p.append(box('strap',(-32,-11,19.7),(-27,11,20),gold))
    return p


@K.model
def notebook_pack_shell():
    black,steel,_,_,white,_=palette()
    p=[box('top',(-97,-24.8,0),(97,24.8,2.4),shell(),.6),
       box('label',(-78,-15,2.4),(38,15,2.55),black)]
    for y in (-24.8,23.5):
        p.append(box('edge',(-96,y,-3),(96,y+1.3,.5),black))
    for x in (-96,94):
        p.append(box('key',(x,-4,-2.8),(x+2,-1,.15),black))
    for y in range(-10,12,4):
        p.append(box('print',(-69,y,2.55),(-7,y+.6,2.6),white))
    return p


@K.model
def notebook_worktop():
    black,steel,green,gold,white,red=palette()
    return [lamp(),box('counter',(-520,-400,-28),(520,380,0),white,4),
            box('fill',(-220,158,820),(340,420,832),K.material('desk_lamp',(.88,.94,1.),.5,emit=10)),
            box('floor',(-1450,-1400,-820),(1450,1400,-790),steel),
            *[box('side_wall',(x,-1400,-790),(x+20,426,1200),white) for x in (-1060,1040)],
            box('wall',(-1200,427,-900),(1200,470,1400),K.material('sand',(.59,.46,.28),.91)),
            box('mat',(-263,-76,0),(-203,-54,17),black,1),
            box('foam',(-62,169,0),(62,197,17),black,1),
            box('tool',(-274,136,0),(-182,157,22),red,7),
            box('shaft',(-190,144,8),(-105,149,13),steel,1)]
