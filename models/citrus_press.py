"""Black citrus attachment. Coordinates in millimetres."""
from math import cos, pi, sin, sqrt

from models import kit as K
from models.kit import model


def spin(name, profile, mat):
    return K.revolve(name, [(r/1000, z/1000) for r,z in profile], mat, 64)


def drive(name, width, lo, hi, mat):
    return K.extrude(name, K.circle(width/(1000*sqrt(3)), 6), lo/1000, hi/1000, mat)


@model
def citrus_reamer():
    dark = K.material('citrus_reamer', (.040,.038,.052), .23)
    body = spin('cone', [(0,23),(24,23),(24,0),(30,0),(30,19),(29,26),(25,38),
                         (17,52),(8,60),(4,62),(0,62)], dark)
    K.cut(body, drive('socket',18,20,39,dark))
    parts = [body]
    for k in range(10):
        a = k*pi/5
        loops = []
        for z,r,w in [(0,30,5),(5,30,5),(10,30,5),(15,30,5),(20,30,5),
                      (25,29,5),(30,27,5),(38,25,4),(52,17,3),(60,8,2),(62,4,1)]:
            loops.append([((x*cos(a)-y*sin(a))/1000,(x*sin(a)+y*cos(a))/1000,z/1000)
                          for x,y in [(r-2,-2),(r+w,-1),(r+w,1),(r-2,2)]])
        parts.append(K.loft('rib',loops,dark))
    return parts


@model
def citrus_press():
    dark = K.material('roadster_black', (.026,.027,.036), .28)
    clear = K.material('roadster_jug', (.70,.78,.82), .22, clear=.91)
    base = K.box('motor',(-.105,-.100,0),(.105,.100,.090),dark,.022,4)
    parts = [base, spin('jug',[(0,90),(76,90),(89,207),(85,207),(73,95),(0,95)],clear),
             spin('basket',[(76,198),(85,198),(91,242),(94,243),(94,246),(88,246),(81,202),(76,202)],dark),
             spin('hub',[(0,198),(29,198),(29,202),(23,202),(23,224),(0,224)],dark),
             drive('drive',17,224,238,dark)]
    for i in range(40):
        a = i*pi/20
        parts.append(K.extrude('strainer',[(r*cos(a+b),r*sin(a+b))
                       for r,b in [(.028,-.035),(.078,-.035),(.078,.035),(.028,.035)]],.198,.202,dark))
    for z in (.116,.185):
        parts.append(K.box('mount',(.078,-.011,z),(.132,.011,z+.012),dark,.003,2))
    parts.append(K.box('handle',(.118,-.011,.116),(.133,.011,.197),dark,.004,2))
    return parts
