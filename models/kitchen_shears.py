"""Kitchen scissors and slotted blade cover in HD-EPIC P03. Millimetres."""
import numpy as np
from models import kit as K
from models.computer_and_scales import box, disc, lamp, palette


def coral():
    return K.material('shears_coral',(.76,.126,.071),.44)


def plate(name,points,z0,z1,material,r=0):
    return K.extrude(name,np.array(points)*.001,z0*.001,z1*.001,material,r*.001,2)


@K.model
def kitchen_shears():
    steel=K.material('edge',(.63,.66,.67),.24,.74)
    black=palette()[0]
    parts=[]
    for s in (1,-1):
        side = [(-39,-12),(-29,-15),(-8,-9),(0,-9),(36,-.3),(100,-.3),(100,1),(85,3.2),
                (39,8.7),(0,9.2),(-14,4),(-39,-4)]
        # The cutting edges overlap in plan. The blades pass on either side of z=0.
        zs=(.015,1.98) if s>0 else (-1.98,-.015)
        blade=plate('blade',[(x,y*s) for x,y in side[::s]],*zs,steel,.07)
        loop=K.extrude('handle',K.rounded_rect((-.117,-.044),(-.03,-.0015),.020),-.0057,.0057,coral(),.002,3)
        hole=K.extrude('inside',K.rounded_rect((-.107,-.036),(-.041,-.009),.013),-.012,.012,black)
        K.cut(loop,hole)
        neck=plate('neck',[(-55,-16),(-39,-23),(-17,-11),(-13,-5),(-32,-.9),(-55,-3)],-5.7,5.7,coral(),1)
        if s<0:
            K.move(loop,rot=(180,0,0))
            K.move(neck,rot=(180,0,0))
        head=disc('pivot',5.5,1.98,2,steel,bevel=.65) if s>0 else disc('nut',5,-4,2.02,steel,bevel=.5)
        parts.append(K.group('upper' if s>0 else 'lower',[blade,loop,neck,head]))
    return parts,dict(upper=dict(joint='hinge',axis=[0,0,1],q0=0.,limits=[0.,1.08]))


@K.model
def slotted_sheath():
    red=coral()
    shape=[(0,-12),(31,-12),(82,-6.2),(95,-3),(95,3),(82,6.2),(31,12),(0,12)]
    guard=plate('guard',shape,-4.7,4.7,red,.6)
    void=[(-2,-10.15),(31,-10.15),(80,-4.34),(93,-2.1),(93,2.1),(80,4.34),(31,10.15),(-2,10.15)]
    K.cut(guard,plate('throat',void,-2.58,2.58,red))
    for x in (24,42,60):
        K.cut(guard,plate('vent',[(x-6,-5),(x-2,-5),(x+6,5),(x+2,5)],-8,8,red))
    return [guard]


@K.model
def kitchen_prep_area():
    black,steel,slate,gold,white,red=palette()
    oak=K.material('maple',(.53,.32,.192),.52)
    ivory=K.material('cream',(.82,.77,.70),.53)
    parts=[lamp(),box('top',(-660,-310,-38),(715,360,0),oak,3),
           box('splash',(-700,358,-290),(740,390,900),white),
           box('scale',(-362,104,0),(-178,282,23),white,10),
           box('display',(-293,106,23),(-247,126,24),black),
           box('glass',(288,-226,0),(660,303,9),black,3),
           box('handle',(192,58,38),(410,88,56),black,8)]
    bowl=K.revolve('bowl',np.array([(0,0),(62,0),(102,82),(104,94),(99,94),(97,83),(58,5),(0,5)])*.001,ivory,48)
    parts.append(K.move(bowl,(-.27,.201,.023)))
    pan=K.revolve('pan',np.array([(0,0),(95,0),(124,48),(120,48),(91,4),(0,4)])*.001,black,48)
    parts.append(K.move(pan,(.488,.073,.009)))
    parts.append(disc('roll',53,0,219,ivory,-481,231,2))
    for j in range(4):
        parts.append(box('tile',(-690,354,j*101),(725,358,j*101+99),ivory,.75))
    for j in range(4):
        x=-680+350*j
        parts.append(box('cabinet',(x,206,408),(x+346,355,890),ivory,3))
    return parts
