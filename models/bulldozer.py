"""Bulldozer with folding sunshade, and seated plastic operator. Millimetres."""
import numpy as np
from models import kit as K



def colors():
    return [K.material(n,c,.44) for n,c in [('yellow',(1.,.74,.025)),('coal',(.034,.037,.046)),('boots',(.13,.085,.05))]]


@K.model
def bulldozer_operator():
    yellow,black,brown=colors()
    face=K.material('paint',(.86,.56,.27))
    p=[K.box('seat', K.mm((-8,-10,0)), K.mm((9,10,10)), brown, .001, 2),
       K.box('jacket', K.mm((-8,-10,9)), K.mm((7,10,23)), yellow, .002, 2),
       K.box('face', K.mm((-6,-8,22)), K.mm((9,8,34)), face, .003, 2),
       K.box('hard hat', K.mm((-10,-11,29)), K.mm((11,11,44)), black, .0027, 2),
       K.box('peak', K.mm((9,-10,29)), K.mm((14,10,31)), black, .0008, 2)]
    for s in [-1,1]:
        def part(n,x,y,z,w,d,h,m,r):
            p.append(K.box(n, K.mm((x,y*s-d,z)), K.mm((x+w,y*s+d,z+h)), m, K.mm(r), 2))
        part('eye',8.9,4,25,1,1,2,black,.4)
        part('sleeve',-5,12,12,17,3,9,yellow,2)
        part('hand',10,12,14,6,3,7,brown,2)
        part('leg',6,5.5,0,14,4,9,brown,1)
        part('shin',13,5.5,-10,7,4,15,brown,.7)
        part('boot',13,5.5,-13,11,4,6,black,.8)
    return p


@K.model
def bulldozer():
    yellow,black,brown=colors()
    red=K.material('axle',(.59,.018,.011))
    # Wheels and blade are still off the toy during cab assembly.
    def body(name, outline, z0, z1, mat, bevel):
        return K.extrude(name, np.array(outline)*.001, z0*.001, z1*.001,
                         mat, bevel*.001, 3)

    chassis = [(-61,-25),(-44,-42),(110,-42),(129,-25),
               (129,25),(110,42),(-44,42),(-61,25)]
    hood = [(38,-44),(108,-44),(126,-31),(126,31),(108,44),(38,44)]
    rear = [(-59,-26),(-39,-49),(-12,-49),(-12,49),(-39,49),(-59,26)]
    p=[body('base',chassis,-85,-44,black,4),
       body('hood',hood,-45,17,yellow,5),
       K.box('grille', K.mm((124,-37,-37)), K.mm((129,37,11)), black, .002, 2),
       body('frame',rear[:2]+[(38,-49),(38,49)]+rear[-2:],-45,-14,yellow,3),
       body('rear',rear,-18,10,yellow,3),
       K.box('bench', K.mm((-12,-19,-14)), K.mm((12.1,19,0)), yellow),
       K.box('seat back', K.mm((-12,-15,0)), K.mm((-8.75,15,20)), yellow, .0004, 2),
       K.box('dash', K.mm((24.8,-24,-14)), K.mm((38,24,10)), black, .001, 2),
       K.box('tunnel', K.mm((12.1,-.78,-14)), K.mm((24.8,.78,-2)), yellow),
       K.box('vent', K.mm((66,-15,16)), K.mm((102,15,20)), black, .001, 2)]
    for s in [-1,1]:
        def b(n,x,y,z,w,d,h,m,r=0):
            p.append(K.box(n, K.mm((x,y*s-d,z)), K.mm((x+w,y*s+d,z+h)), m, K.mm(r), 2))
        b('sill',-17,37,-20,56,12,30,yellow,1)
        b('bolster',-9,14,0,20,3.25,7,yellow,.45)
        b('well wall',12,17,-14,13,6.75,14,yellow)
        for x in (69,85):
            b('slat',x,6,19,12,5,3,yellow,1)
        for x in range(76,106,6):
            b('louvre',x,44,-23,3,1,26,black,.6)
        b('step',8,45,-54,51,7,5,black,1)
        for x in (-26,92):
            # Moulded bosses around recessed red axle sockets.
            def ring(name, profile, mat):
                part=K.revolve(name, np.array(profile)*.001, mat, 32)
                p.append(K.move(part,(x*.001,0,-.064),(-90*s,0,0)))
            ring('boss',[(9,40),(20,40),(20,46),(17,49),(9,49)],black)
            ring('socket',[(5,41),(10,41),(10,50),(9,51),(5,51)],red)
        b('bumper',-62,14,-69,5,9,12,red,1)
        for x in [-27,33]:
            b('pillar',x,33,8,4,2,39,black)
        b('rail',-27,33,43,64,2,4,black)
    roof=K.box('roof', K.mm((0,-36,0)), K.mm((62,36,5)), black, .001, 2)
    p.append(roof)
    return p,dict(roof=K.hinged(roof,(-.025,0,.0471),(0,3.14),np.radians(157),(0,-1,0)))
