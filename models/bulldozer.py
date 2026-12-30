"""Bulldozer with folding sunshade, and seated plastic operator. Millimetres."""
import numpy as np
from models import kit as K
from models.kit import model
from models.doors import hinged


def box(n,a,b,m,r=0):
    return K.box(n,np.array(a)*.001,np.array(b)*.001,m,r*.001,2)


def colors():
    return [K.material(n,c,.44) for n,c in [('yellow',(1.,.74,.025)),('coal',(.034,.037,.046)),('boots',(.13,.085,.05))]]


@model
def bulldozer_operator():
    yellow,black,brown=colors()
    face=K.material('paint',(.86,.56,.27))
    p=[box('seat',(-8,-10,0),(9,10,10),brown,1),
       box('jacket',(-8,-10,9),(7,10,23),yellow,2),
       box('face',(-6,-8,22),(9,8,34),face,3),
       box('hard hat',(-10,-11,29),(11,11,44),black,2.7),
       box('peak',(9,-10,29),(14,10,31),black,.8)]
    for s in [-1,1]:
        def part(n,x,y,z,w,d,h,m,r):
            p.append(box(n,(x,y*s-d,z),(x+w,y*s+d,z+h),m,r))
        part('eye',8.9,4,25,1,1,2,black,.4)
        part('sleeve',-5,12,12,17,3,9,yellow,2)
        part('hand',10,12,14,6,3,7,brown,2)
        part('leg',6,5.5,0,14,4,9,brown,1)
        part('shin',13,5.5,-10,7,4,15,brown,.7)
        part('boot',13,5.5,-13,11,4,6,black,.8)
    return p


@model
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
       box('grille',(124,-37,-37),(129,37,11),black,2),
       body('frame',rear[:2]+[(38,-49),(38,49)]+rear[-2:],-45,-14,yellow,3),
       body('rear',rear,-18,10,yellow,3),
       box('bench',(-12,-19,-14),(12.1,19,0),yellow),
       box('seat back',(-12,-15,0),(-8.75,15,20),yellow,.4),
       box('dash',(24.8,-24,-14),(38,24,10),black,1),
       box('tunnel',(12.1,-.78,-14),(24.8,.78,-2),yellow),
       box('vent',(66,-15,16),(102,15,20),black,1)]
    for s in [-1,1]:
        def b(n,x,y,z,w,d,h,m,r=0):
            p.append(box(n,(x,y*s-d,z),(x+w,y*s+d,z+h),m,r))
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
    roof=box('roof',(0,-36,0),(62,36,5),black,1)
    p.append(roof)
    return p,dict(roof=hinged(roof,(-.025,0,.0471),(0,3.14),np.radians(157),(0,-1,0)))
