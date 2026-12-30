"""Wire holder, K-style cups and kitchen counter from DROID TRI 2023-11-13."""
from math import sin, cos, pi
from models import kit as K
from models.kit import model


@model
def pod(red=True):
    white=K.material('shell',(.87,.85,.78),.47)
    foil=K.material('foil',(.41,.035,.065) if red else (.035,.26,.105),.34,.21)
    cup=K.revolve('pod',[(0,0),(.0178,0),(.0183,.001),(.022,.041),(.0255,.041),(.0255,.0425),(0,.0425)],white,32)
    K.paint(cup,foil,lambda c,n:c.z>.0424)
    return [cup]


@model
def coffee_carousel():
    m=K.material('black wire',(.038,.039,.043),.38,.4)
    base=K.revolve('base',[(0,0),(.082,0),(.082,.010),(.078,.014),(0,.014)],m,40)
    cage=[K.revolve('hub',[(0,.015),(.009,.015),(.009,.391),(.015,.391),(.015,.419),(0,.419)],m,20)]
    profile=[(.02445+.00155*cos(i*pi/3),.00155*sin(i*pi/3)) for i in range(6)]
    for k in range(6):
        a=k*60
        cage.append(K.move(K.box('spine',(.024,-.057,.034),(.027,-.054,.375),m),rot=(0,0,a)))
        for j in range(6):
            z=.059+.061*j
            ring=K.revolve('loop',profile,m,24)
            cage.append(K.move(K.move(ring,(0,-.076,z),(70,0,0)),rot=(0,0,a)))
            cage.append(K.move(K.box('tie',(.024,-.076,z-.0014),(.027,-.055,z+.0014),m),rot=(0,0,a)))
        for z in (.034,.374):
            cage.append(K.move(K.sweep('arm',[(.003,-.006,z),(.025,-.055,z)],K.circle(.0017,6),m,up=(0,0,1)),rot=(0,0,a)))
    return [base,K.group('rack',cage)],dict(rack=dict(joint='hinge',axis=[0,0,1],q0=-.47,limits=[-6.28,6.28]))


@model
def pod_counter():
    white=K.material('stone',(.65,.66,.67),.46)
    black=K.material('machine',(.025,.027,.028))
    return [K.box('counter',(-.65,-.425,-.04),(.64,.42,0),white,.003),
            K.box('coffee',(-.39,-.04,0),(-.21,.29,.33),black,.025),
            K.box('wall',(-1,.42,-.3),(1,.45,1.3),white),
            K.box('strip',(-.5,-.45,1.1),(.55,.21,1.13),K.material('lamp',(1,.96,.9),emit=6.))]
