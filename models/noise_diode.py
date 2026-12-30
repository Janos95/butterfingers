"""Seven-pin miniature diode and noise generator chassis, lengths in mm."""
from math import cos, sin, pi
from models import kit as K
from models.kit import model


def mm(p):
    return tuple(x/1000 for x in p)


def turn(n,profile,mat,sides=48):
    return K.revolve(n,list(map(mm,profile)),mat,sides)


def box(n,lo,hi,mat,r=0):
    return K.box(n,mm(lo),mm(hi),mat,r/1000,2)


def contacts():
    for i in range(1,8):
        a=i*pi/4
        yield str(i),mm((4.7625*cos(a),4.7625*sin(a),0))


@model
def noise_diode():
    glass=K.material('clear',(.95,.97,.985),.15,clear=.979)
    metal=K.material('steel',(.62,.58,.50),.35,.8)
    dark=K.material('plate',(.19,.19,.18),.47,.65)
    envelope=[(0,0),(6.9,0),(8.2,1),(9,3),(9,14),(9,24),(9,30),
              (9,33),(8.6,35),(7,37),(3,38),(1.8,40),(.9,46),(.4,47),
              (0,47),(0,39),(2.5,37.3),(6.5,36.3),(8.1,34),(8.2,32),
              (8.2,3.5),(7.3,2.3),(6,2),(0,2)]
    parts=[turn('bulb',envelope,glass),
           turn('anode',[(4,7),(4.5,7),(4.5,29),(4,29)],dark,24)]
    for i,p in contacts():
        parts.append(K.move(turn('lead'+i,[(0,-6.5),(.45,-6.5),(.51,-6.42),(.51,6),(0,6)],metal,16),p))
    for z in [6,29]:
        parts.append(turn('mica'+str(z),[(0,z),(7,z),(7,z+.55),(0,z+.55)],metal,24))
    return parts


@model
def noise_generator():
    brass=K.material('brass',(.78,.57,.34),.38,.78)
    steel=K.material('aluminium',(.65,.63,.62),.48,.55)
    black=K.material('trim',(.06,.055,.05))
    red=K.material('fin',(.62,.05,.06))
    orange=K.material('meter',(.93,.47,.085))
    ivory=K.material('ceramic',(.88,.83,.71))
    socket=turn('seat',[(0,-9),(10.25,-9),(10.25,0),(0,0)],ivory)
    for i,p in contacts():
        K.cut(socket,K.move(turn('hole'+i,[(0,-10),(.805,-10),(.805,1),(0,1)],ivory,24),p))
    parts=[socket,turn('shield',[(10.3,-2),(11.3,-2),(11.3,26.5),(10.3,26.5)],brass),
           turn('flange',[(10.3,-3),(29,-3),(29,-1.5),(10.3,-1.5)],brass),
           turn('head',[(0,-47),(21,-47),(21,-3),(10.5,-3),(10.5,-10),(0,-10)],brass),
           box('chassis',(-160,-90,-112),(254,85,-73),steel,3),
           box('divider',(39,-10,-73),(41,85,31),steel),
           box('back',(-157,83,-73),(251,87,46),steel),
           box('rail',(-40,-60,23),(-23,84,36),steel,2),
           box('post',(-40,-61,-73),(-23,-48,36),steel,2),
           box('meter',(-135,-99,-73),(-48,-61,51),orange,4),
           box('dial',(-129,-102,-70),(-54,-99,47),black,1),
           box('screen',(-121,-103,13),(-62,-102,41),ivory),
           box('floor',(-910,-650,-147),(730,820,-112),K.material('maple',(.63,.47,.32))),
           box('wall',(-970,820,-147),(770,845,1060),ivory),
           box('sky',(-650,-540,950),(440,405,978),K.material('light',(1,.97,.92),emit=14))]
    for i,a in enumerate((0,2*pi/3,4*pi/3)):
        parts.append(K.move(turn('bolt'+str(i),[(0,-1.5),(1.8,-1.5),(1.8,-.6),(0,0)],steel,12),
                            mm((24*cos(a),24*sin(a),0))))
    for i in range(4):
        parts.append(box('sink'+str(i),(49+8*i,-56,-65),(50+8*i,-20,-12),red))
    for n,p,mat in [('output',[(11,0),(16,0),(16,34),(11,34)],steel),
                    ('centre',[(0,0),(4,0),(4,33),(0,33)],ivory)]:
        parts.append(K.move(turn(n,p,mat),mm((0,-12,-26)),(90,0,0)))
    return parts
