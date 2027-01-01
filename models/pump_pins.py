"""Stanford pump assembly. Model dimensions in mm."""
from math import sin,cos,radians
from models import kit as K





def drill(ob,x,y,r,z,h,m):
    tool=K.revolve('tool', K.mm([(0,z-1),(r,z-1),(r,h+1),(0,h+1)]), m, 32)
    K.cut(ob,K.move(tool,K.mm((x,y,0))))


def flange(name,z,h,play,m,bore):
    # Offset water passage to the left, large circular impeller opening.
    p=[(-89,-28),(-49,-28)]
    p.extend((56*cos(radians(t)),56*sin(radians(t))) for t in range(-150,151,5))
    p.extend([(-49,28),(-89,28)])
    ob=K.extrude(name,[K.mm(a) for a in p],z*.001,h*.001,m)
    if bore:
        drill(ob,0,0,35,z,h,m)
    drill(ob,-65,0,14,z,h,m)
    for x,y in [(0,48),(0,-48),(-80,-19),(-80,19),(41,24),(41,-24)]:
        drill(ob,x,y,4+play,z,h,m)
    return ob


@K.model
def pump_guides():
    m=K.material('steel',(.73,.75,.76),.29,.75)
    return [K.revolve('pin', K.mm([(0,0),(3.3,0),(4,.7)]+[(4,z) for z in range(3,86,4)]+
                   [(4,86),(3,88),(0,88)]), m, 32)]


@K.model
def pump_body():
    m=K.material('paint',(.87,.845,.79),.53)
    steel=K.material('cast',(.26,.28,.32),.62,.67)
    return [flange('casting',23,60,.36,m,True),
            K.revolve('base', K.mm([(0,0),(45,0),(52,23),(0,23)]), m, 48),
            K.box('foot', K.mm((-85,-25,0)), K.mm((-30,25,23)), m, .004),
            K.move(K.revolve('outlet', K.mm([(14,47),(21,47),(21,69),(28,69),(28,82),(14,82)]), m, 48),
                   (0,0,.03),(0,90,0)),
            K.box('stop', K.mm((-102,-30,0)), K.mm((-89,30,23)), steel, .001)]


@K.model
def seal():
    return [flange('gasket',0,1,.8,K.material('fibre',(.70,.54,.29),.73),True)]


@K.model
def impeller():
    m=K.material('iron',(.115,.13,.145),.49,.53)
    grey=K.material('spindle',(.45,.46,.47),.3,.79)
    return [flange('cover',0,9,.8,m,False),
            K.revolve('rotor', K.mm([(0,-28),(30,-28),(32,-23),(32,-17),(20,-17),(20,0),(0,0)]), m, 48),
            K.revolve('hub', K.mm([(0,9),(29,9),(18,25),(15,41),(0,41)]), m, 48),
            K.revolve('shaft', K.mm([(0,41)]+[(9,z) for z in range(41,103,4)]+[(9,103),(0,103)]), grey, 48)]


@K.model
def pump_jigs():
    m=K.material('stand',(.025,.26,.52),.42,.24)
    grey=K.material('tray',(.46,.51,.58),.57,.56)
    rack=K.box('rack', K.mm((165,-171,0)), K.mm((282,-118,43)), m)
    for x in [191,255]:
        drill(rack,x,-145,4.55,5,43,m)
    tray=K.box('tray', K.mm((-85,-223,0)), K.mm((26,-113,35)), grey)
    parts=[rack,tray,K.box('bluefoot', K.mm((-268,-45,0)), K.mm((-106,94,12)), m),
           K.box('support', K.mm((-229,74,12)), K.mm((-135,81,93)), m)]
    # Tilted cradle supports flange, keeps the impeller clear.
    for n,a,b in [('left',(-79,-25,-12),(-37,37,0)),('right',(37,-24,-12),(49,37,0)),
                  ('front',(-15,-55,-12),(15,-38,0)),('lip',(-14,-62,-10),(14,-56,5)),
                  ('spine',(-79,33,-17),(49,43,-9))]:
        parts.append(K.move(K.box(n, K.mm(a), K.mm(b), m),(-.169,.032,.088),(27,0,0)))
    return parts
