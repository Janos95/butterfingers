"""Burr grinder and empty grounds drawer. Dimensions in mm."""
from models import kit as K




def disk(name,r,h,c,xyz,rot=(0,0,0)):
    return K.move(K.extrude(name,K.circle(r*.001,40),0,h*.001,c),K.mm(xyz),rot)


def smoked():
    return K.material('smoke',(.092,.074,.085),.22,clear=.37)


@K.model
def grounds_bin():
    plastic=smoked()
    edge=K.material('edge',(.031,.023,.027),.2)
    cup=K.box('cup', K.mm((-34,-52,0)), K.mm((34,52,99)), plastic, .002)
    K.cut(cup,K.box('inside', K.mm((-31.6,-49.6,3)), K.mm((31.6,49.6,101)), plastic, .0011))
    lid=K.box('lid', K.mm((-34,-52,99)), K.mm((34,52,103)), edge, .001)
    K.cut(lid,disk('opening',10,7,edge,(0,28,98)))
    return [cup,lid,K.box('grip', K.mm((-32,-55,83)), K.mm((32,-52,98)), edge, .0013)]


@K.model
def grinder_burr():
    c=K.material('black',(.022,.023,.024),.43)
    trim=K.material('trim',(.41,.42,.44),.3,.7)
    dark=K.material('dial',(.009,.008,.008),.28)
    p=[K.box('back', K.mm((-59,105,0)), K.mm((59,163,188)), c, .004),
       K.box('head', K.mm((-59,0,108)), K.mm((59,106,188)), c, .001),
       K.box('hopper', K.mm((-57,4,188)), K.mm((57,159,253)), smoked(), .005),
       K.box('cover', K.mm((-58,3,253)), K.mm((58,160,259)), dark, .003),
       K.box('switch', K.mm((-16,21,259)), K.mm((16,39,262)), trim, .001),
       disk('dial',21,14,dark,(0,0,141),(90,0,0)),
       K.box('index', K.mm((-1,-15,151)), K.mm((1,-14,160)), trim),
       K.box('badge', K.mm((-18,-1,171)), K.mm((18,0,181)), trim),
       disk('chute',8,1,dark,(0,80,107))]
    for x in (-1,1):
        p.extend([K.box('side', K.mm((min(34.85*x,59*x),0,0)), K.mm((max(34.85*x,59*x),105,108)), c, .0007),
                  K.box('foot', K.mm((min(27*x,35*x),0,0)), K.mm((max(27*x,35*x),105,3.2)), c, .00035)])
    return p


@K.model
def coffee_counter():
    white=K.material('cream',(.71,.68,.6))
    maple=K.material('oak',(.43,.24,.135))
    black=K.material('pot',(.025,.023,.022))
    return [K.box('worktop', K.mm((-800,-585,-35)), K.mm((780,425,0)), maple),
            K.box('tiles', K.mm((-800,370,0)), K.mm((780,400,900)), white),
            K.box('lamp', K.mm((-390,-420,900)), K.mm((510,200,930)), K.material('lit',emit=14)),
            disk('appliance',64,204,black,(-139,158,0)),
            disk('top',61,37,smoked(),(-139,158,204)),
            K.box('towel', K.mm((329,27,0)), K.mm((489,241,28)), white, .012)]
