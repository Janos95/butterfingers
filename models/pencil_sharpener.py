"""Pencil, sharpener in a clamp, small cube and bench of RH20T cfg1 3167."""
from models import kit as K


def mm(name, lo, hi, mat):
    return K.box(name, [a*.001 for a in lo], [a*.001 for a in hi], mat)


@K.model
def pencil_bench():
    from models.room import lamps
    return [K.box('top', (-.5, -.8, -.05), (1.2, .8, 0), K.material('ivory', (.84, .81, .76))),
            K.box('wall', (1.21, -2, -.8), (1.23, 2, 1.5), K.material('wall', (.87, .86, .85)))]+lamps([(-.23, -.2),(.50,.31),(1.06,-.18)],1.7)


@K.model
def pencil(ring=5):
    red = K.material('paint',(.76,.08,.13))
    wood = K.material('wood',(.89,.67,.46))
    metal = K.material('ferrule',(.79,.79,.82),.3,.8)
    pink = K.material('eraser',(.95,.48,.55))
    lead = K.material('lead',(.11,.10,.11))
    shaft = K.loft('shaft',[[(x*.001,y,z) for y,z in K.circle(.0037,6)] for x in [-70+ring*k for k in range(round(140/ring)+1)]],red)
    def turn(name,x0,x1,r0,r1,mat):
        return K.move(K.revolve(name,[(0,x0),(r0,x0),(r1,x1),(0,x1)],mat,24),rot=(0,90,0))
    return [shaft,turn('wood',.070,.084,.00355,.0008,wood),turn('lead',.084,.087,.0008,.00012,lead),
            turn('band',-.081,-.070,.0037,.0037,metal),turn('rubber',-.087,-.081,.0035,.0035,pink)]


@K.model
def sharpener():
    black = K.material('iron',(.085,.085,.103),.43,.55)
    steel = K.material('steel',(.59,.63,.68),.32,.8)
    white = K.material('white',(.94,.94,.97))
    body = K.box('sharpener',(-.021,0,.008),(.021,.037,.055),white)
    bore = K.revolve('bore',[(0,-.002),(.00405,-.002),(.00405,.001),(.00405,.012),
                             (.0006,.029),(0,.029)],white,32)
    K.cut(body,K.move(bore,(0,0,.029),(-90,0,0)))
    parts = [body,mm('spine',(-170,79,0),(45,101,22),black),
             mm('anvil',(21,5,0),(45,79,40),black),
             mm('heel',(-170,10,0),(-145,79,29),black),
             mm('back',(-21,37,1),(21,72,56),black)]
    for name,x0,x1,r in [('rod',-206,-25,5),('shoe',-25,-21,12)]:
        parts.append(K.move(K.revolve(name,[(0,x0*.001),(r*.001,x0*.001),(r*.001,x1*.001),(0,x1*.001)],steel,24),
                            (0,.021,.018),(0,90,0)))
    parts.append(K.move(K.revolve('handle',[(0,-.038),(.002,-.038),(.002,.038),(0,.038)],steel,16),
                        (-.202,.021,.018),(-90,0,0)))
    return parts


@K.model
def pencil_cube():
    return [mm('cube',(-9,-9,0),(9,9,18),K.material('maple',(.72,.55,.39)))]
