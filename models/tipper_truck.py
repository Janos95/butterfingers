"""Take-apart tipper before the hinge pins or wheels go in. Millimetres."""
from models import kit as K
from models.kit import model


def m(p):
    return tuple(v*.001 for v in p)


def b(n,l,h,c):
    return K.box(n,m(l),m(h),c)


def eye(n,x,y,z,inner,outer,width,c):
    q=K.revolve(n,[m(v) for v in [(inner,-width/2),(outer,-width/2),(outer,width/2),(inner,width/2)]],c,36)
    return K.move(q,m((x,y,z)),(0,90,0))


def profile(n,section,x1,x2,c):
    return K.extrude(n,[m(v) for v in section],x1*.001,x2*.001,c,axes='yzx')


@model
def tipper_truck():
    orange=K.material('orange',(.99,.53,.085),.32)
    out=[b('deck',(-36,-49,10),(36,97,24),orange),
         b('chassis',(-26,-44,.1),(26,93,10),orange),
         profile('cab',[(31,24),(96,24),(96,54),(74,61),(69,79),(31,79)],-34,34,orange),
         b('roof',(-29,34,79),(29,69,82),orange),
         b('bumper',(-36,-51,17),(36,-48,28),orange)]
    for s in (-1,1):
        out.extend([eye('pivot'+str(s),s*20,-35,33,4,9,4,orange),
                    b('support'+str(s),(s*20-2,-41,24),(s*20+2,-29,28),orange)])
        for y in (-21,71):
            out.append(eye(f'axle{s}_{y}',s*38,y,8,4,8,24,orange))
            out.append(b(f'boss{s}_{y}',(s*31-4,y-8,8),(s*31+4,y+8,18),orange))
    return out


@model
def tip_bed():
    green=K.material('lime',(.49,.76,.12),.34)
    out=[b('floor',(-42,-15,9),(42,55,13),green),
         b('head',(-42,55,-9),(42,59,66),green)]
    for s in (-1,1):
        x=s*25.1
        out.extend([eye('lug'+str(s),x,0,0,4,9,4,green),
                    b('web'+str(s),(x-2,-6,5),(x+2,6,9),green),
                    profile('side'+str(s),[(-15,13),(55,13),(55,66),(0,53),(-15,39)],s*40-2,s*40+2,green)])
    return out


@model
def toy_table():
    return [b('table',(-550,-450,-36),(550,420,0),K.material('ivory',(.85,.82,.73))),
            b('light',(-520,-470,1160),(430,500,1180),K.material('lamp',(1,1,1),emit=11.))]
