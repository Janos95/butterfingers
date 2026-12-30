"""Miniature confectionery assortment. Dimensions in mm."""
from math import sin, cos, pi
from models.computer_and_scales import box, lamp, model, K, disc


def colors():
    return [K.material('bonbon_'+n,c,.37,m) for n,c,m in [
        ('ink',(.08,.22,.40),.38),('brass',(.98,.72,.31),.58),('tray',(.30,.16,.09),.22),
        ('dark',(.22,.09,.055),0),('milk',(.55,.27,.13),0),('cream',(1,.89,.68),0),
        ('pink',(.85,.33,.38),0),('leaf',(.39,.53,.35),0),('worktop',(.89,.88,.84),0)]]


def ring(r,t,h,c):
    return [p for s in (-1,1) for p in [
        box('side',(s*(r-t/2)-t/2,-r,0),(s*(r-t/2)+t/2,r,h),c,.28),
        box('end',(t-r,s*(r-t/2)-t/2,0),(r-t,s*(r-t/2)+t/2,h),c,.28)]]


@model
def praline_tin():
    blue,gold,tray,*_=colors()
    p=[box('shell',(-36.7,-36.7,0),(36.7,36.7,2),blue,.55),
       box('liner',(-35,-35,2),(35,35,4),tray),*ring(36.7,1.7,21,blue)]
    for t in (-17.6,0,17.6):
        p.append(box('rib',(t-.65,-35,4),(t+.65,35,12),tray,.29))
        for y in (-26.4,-8.8,8.8,26.4):
            p.append(box('rib',(y-8.15,t-.65,4),(y+8.15,t+.65,12),tray,.29))
    return p


@model
def praline_cover():
    blue,gold,*_=colors()
    return [*ring(39,1.15,13,blue),box('lid',(-39,-39,13),(39,39,14.4),blue,.55),
            disc('seal',14,14.4,.12,gold),disc('field',12.8,14.52,.12,blue),
            *[disc('petal',2.7,14.64,.15,gold,6*cos(i*pi/3),6*sin(i*pi/3)) for i in range(6)],
            disc('heart',2,14.64,.15,gold)]


def cream(i):
    b,g,t,d,m,w,p,*_=colors()
    c,accent=[(m,w),(d,m),(g,d),(w,p),(m,d),(d,w)][i]
    if i in (3,4):
        return [disc('round',7.6,0,12,c,bevel=.9),disc('button',5,12,1,accent,bevel=.42),
                disc('truffle',3,13,1,c,bevel=.42)]
    a=[box('ganache',(-7,-7.6,0),(7,7.6,12),c,1)]
    if i in (0,5):
        return a+[box('stripe',(-5,y-.65,12),(5,y+.65,13),accent,.44) for y in (-3,0,3)]
    return a+[box('square',(-4.7,-5,12),(4.7,5,13),accent,.48),
              box('centre',(-3.4,-3.7,13),(3.4,3.7,13.7),c,.32)]


@model
def praline_milk():
    return cream(0)


@model
def praline_dark():
    return cream(1)


@model
def praline_foil():
    return cream(2)


@model
def praline_berry():
    return cream(3)


@model
def praline_nut():
    return cream(4)


@model
def praline_stripe():
    return cream(5)


@model
def praline_table():
    b,g,t,d,m,w,p,l,e=colors()
    parts=[lamp(),box('desk',(-650,-420,-35),(650,420,0),e,3),
           box('back',(-1200,460,-800),(1200,470,1300),e),
           box('mat',(-126,27,0),(126,134,1),w,.4)]
    for y in (37,124):
        for x in range(-112,115,28):
            parts.extend([disc('leaf',3,1,.1,l,x+8,y+2),disc('leaf',3,1,.1,l,x-7,y-2),
                          *[disc('rose',3,1,.1,p,x+3.5*cos(i*1.257),y+3.5*sin(i*1.257)) for i in range(5)],
                          disc('pollen',2,1.1,.1,g,x,y)])
    return parts
