"""Seven-pin miniature diode and noise generator chassis, lengths in mm."""
from math import cos, sin, pi
from models import kit as K





def contacts():
    for i in range(1,8):
        a=i*pi/4
        yield str(i),K.mm((4.7625*cos(a),4.7625*sin(a),0))


@K.model
def noise_diode():
    glass=K.material('clear',(.95,.97,.985),.15,clear=.979)
    metal=K.material('steel',(.62,.58,.50),.35,.8)
    dark=K.material('plate',(.19,.19,.18),.47,.65)
    envelope=[(0,0),(6.9,0),(8.2,1),(9,3),(9,14),(9,24),(9,30),
              (9,33),(8.6,35),(7,37),(3,38),(1.8,40),(.9,46),(.4,47),
              (0,47),(0,39),(2.5,37.3),(6.5,36.3),(8.1,34),(8.2,32),
              (8.2,3.5),(7.3,2.3),(6,2),(0,2)]
    parts=[K.revolve('bulb', K.mm(envelope), glass, 48),
           K.revolve('anode', K.mm([(4,7),(4.5,7),(4.5,29),(4,29)]), dark, 24)]
    for i,p in contacts():
        parts.append(K.move(K.revolve('lead'+i, K.mm([(0,-6.5),(.45,-6.5),(.51,-6.42),(.51,6),(0,6)]), metal, 16),p))
    for z in [6,29]:
        parts.append(K.revolve('mica'+str(z), K.mm([(0,z),(7,z),(7,z+.55),(0,z+.55)]), metal, 24))
    return parts


@K.model
def noise_generator():
    brass=K.material('brass',(.78,.57,.34),.38,.78)
    steel=K.material('aluminium',(.65,.63,.62),.48,.55)
    black=K.material('trim',(.06,.055,.05))
    red=K.material('fin',(.62,.05,.06))
    orange=K.material('meter',(.93,.47,.085))
    ivory=K.material('ceramic',(.88,.83,.71))
    socket=K.revolve('seat', K.mm([(0,-9),(10.25,-9),(10.25,0),(0,0)]), ivory, 48)
    for i,p in contacts():
        K.cut(socket,K.move(K.revolve('hole'+i, K.mm([(0,-10),(.805,-10),(.805,1),(0,1)]), ivory, 24),p))
    parts=[socket,K.revolve('shield', K.mm([(10.3,-2),(11.3,-2),(11.3,26.5),(10.3,26.5)]), brass, 48),
           K.revolve('flange', K.mm([(10.3,-3),(29,-3),(29,-1.5),(10.3,-1.5)]), brass, 48),
           K.revolve('head', K.mm([(0,-47),(21,-47),(21,-3),(10.5,-3),(10.5,-10),(0,-10)]), brass, 48),
           K.box('chassis', K.mm((-160,-90,-112)), K.mm((254,85,-73)), steel, .003, 2),
           K.box('divider', K.mm((39,-10,-73)), K.mm((41,85,31)), steel),
           K.box('back', K.mm((-157,83,-73)), K.mm((251,87,46)), steel),
           K.box('rail', K.mm((-40,-60,23)), K.mm((-23,84,36)), steel, .002, 2),
           K.box('post', K.mm((-40,-61,-73)), K.mm((-23,-48,36)), steel, .002, 2),
           K.box('meter', K.mm((-135,-99,-73)), K.mm((-48,-61,51)), orange, .004, 2),
           K.box('dial', K.mm((-129,-102,-70)), K.mm((-54,-99,47)), black, .001, 2),
           K.box('screen', K.mm((-121,-103,13)), K.mm((-62,-102,41)), ivory),
           K.box('floor', K.mm((-910,-650,-147)), K.mm((730,820,-112)), K.material('maple',(.63,.47,.32))),
           K.box('wall', K.mm((-970,820,-147)), K.mm((770,845,1060)), ivory),
           K.box('sky', K.mm((-650,-540,950)), K.mm((440,405,978)), K.material('light',(1,.97,.92),emit=14))]
    for i,a in enumerate((0,2*pi/3,4*pi/3)):
        parts.append(K.move(K.revolve('bolt'+str(i), K.mm([(0,-1.5),(1.8,-1.5),(1.8,-.6),(0,0)]), steel, 12),
                            K.mm((24*cos(a),24*sin(a),0))))
    for i in range(4):
        parts.append(K.box('sink'+str(i), K.mm((49+8*i,-56,-65)), K.mm((50+8*i,-20,-12)), red))
    for n,p,mat in [('output',[(11,0),(16,0),(16,34),(11,34)],steel),
                    ('centre',[(0,0),(4,0),(4,33),(0,33)],ivory)]:
        parts.append(K.move(K.revolve(n, K.mm(p), mat, 48),K.mm((0,-12,-26)),(90,0,0)))
    return parts
