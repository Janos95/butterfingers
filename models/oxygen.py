"""Yoke for a portable oxygen bottle. Local +Z along the screw toward the gauge."""
from math import sin, cos, pi
from models import kit as K
from models.metric_thread import metric_stud, metric_nut


def turned(name, profile, mat, at=(0, 0, 0), rot=(0, 0, 0), n=36):
    return K.move(K.revolve(name, [(r*.001, z*.001) for r, z in profile], mat, n),
                  [v*.001 for v in at], rot)


def chrome():
    return K.material('satin nickel', (.63, .68, .74), .32, .57)


@K.model
def oxygen_bottle():
    steel = chrome()
    green = K.material('green enamel', (.035, .34, .10), .35)
    post = K.box('post', (-.010, -.009, -.027), (.010, .009, .021), steel, .0018)
    for y, z, radius in [(-4,-6,2.6), (4,-6,2.6), (0,3,4)]:
        K.cut(post, turned('socket', [(0,0),(radius,0),(radius,4),(radius+.6,5),
                                      (radius+.6,7),(0,7)], steel, (5,y,z), (0,90,0), 20))
    return [turned('bottle', [(0,-240),(46,-240),(50,-236),(50,-104),(49,-95),
                    (46,-87),(40,-78),(30,-70),(17,-65),(16,-62),(16,-40),(0,-40)], green, n=56),
            turned('neck', [(0,-41),(13,-41),(13,-38),(11,-37),(11,-25),(0,-25)], steel),
            post, turned('valve', [(0,20),(9,20),(9,28),(8,29),(0,29)],steel),
            K.box('stem', (-.004,-.004,.028), (.004,.004,.038), steel,.0006)]


@K.model
def oxygen_key():
    steel = chrome()
    return [*metric_stud(.012,.00175,.03675,tol=.00003),
            K.box('tommy bar', (-.005,-.018,-.010), (.005,.018,.0001), steel,.0018)]


@K.model
def oxygen_yoke():
    steel = chrome()
    red = K.material('anodized red', (.63,.035,.019), .35, .25)
    black = K.material('black rubber', (.025,.025,.032))
    white = K.material('dial', (.93,.91,.81))
    parts = [K.move(part, (0,0,-.03625)) for part in
             metric_nut(.012,.00175,.014,.024,.00016)]
    for sign in (-1,1):
        y = .013*sign
        parts.append(K.box('cheek', (-.011,y-.0025,-.029), (.011,y+.0025,.022), steel,.0014))
        parts.append(turned('index pin', [(0,8),(1,8),(1.6,8.6),(1.6,12),(0,12)],
                            steel,(6,4*sign,0),n=16))
    parts.extend([
        turned('seal', [(2.6,10),(5.8,10),(5.8,12),(2.6,12)],black,(-3,0,0)),
        turned('barrel', [(0,12),(14,12),(15,14),(15,68),(0,68)], steel),
        turned('flow band', [(0,68),(15,68),(15,84),(0,84)], red),
        turned('selector', [(0,84),(15.53,84),(15.53,112),(14,114),(0,114)],steel,rot=(0,0,15),n=12),
        turned('outlet', [(3.5,10),(6,10),(6,20),(4,20),(4,28),(5,29),(4,31),(3.5,31)],
               steel,(0,0,44),(0,90,0),20),
        turned('bezel', [(0,0),(22,0),(24,2),(24,18),(23,19),(20,19),(20,16),(0,16)],
               steel,(-10,-10,47),(90,0,0),48),
        turned('face', [(0,16),(20,16),(20,17),(0,17)], white,(-10,-10,47),(90,0,0),48),
        turned('hub', [(0,17),(2.3,17),(2.3,18),(0,18)],black,(-10,-10,47),(90,0,0),16)])
    for i in range(15):
        a = (i-7)*pi/10
        parts.append(K.move(K.box('tick',(-.0015,-.0003,-.00045),(.0015,.0003,.00045),
                                  red if i<3 else black),(-.010-.017*cos(a),-.027,.047+.017*sin(a)),(0,a*180/pi,0)))
    parts.append(K.move(K.box('pointer',(-.014,-.0004,-.0007),(.003,.0004,.0007),black),
                        (-.010,-.0275,.047),(0,-38,0)))
    return parts
