"""PlanToys balancing boat. Profile dimensions in mm."""
from math import sqrt
from models import kit as K
from models.kit import model


def piece(name,colour,outline,d=20):
    return K.extrude(name,[(x*.001,z*.001) for x,z in outline],-d*.0005,d*.0005,
                     K.material(name,colour),axes='xzy')


@model
def boat():
    keel=[(x,115-sqrt(115**2-x*x)) for x in range(-90,91,2)]
    return [piece('maple',(.74,.45,.22),keel+[(96,47),(96,55),(-96,55),(-96,47)],35)]


@model
def boat_animal(kind='giraffe'):
    data={
        'giraffe':((.91,.52,.023),[(-16,0),(-8,0),(-8,10),(6,7),(8,0),(16,0),
                  (16,20),(12,27),(-5,34),(-6,60),(-10,62),(-14,61),(-15,57),
                  (-25,52),(-24,48),(-16,48)]),
        'sheep':((.94,.88,.76),[(-17,4),(-13,1),(-10,0),(9,0),(15,2),(17,8),
                (23,10),(21,18),(16,22),(13,26),(8,28),(-7,28),(-13,26),(-16,23),(-19,17),(-20,10)]),
        'red':((.57,.018,.04),[(-15,0),(15,0),(12,7),(3,12),(-3,28),(-11,31),(-15,25)]),
        'blue':((.015,.48,.60),[(-20,0),(-13,0),(-10,5),(9,5),(11,0),(20,0),(20,18),
                               (17,24),(-13,25),(-20,22),(-24,13),(-23,6),(-20,7)]),
        'leaf':((.25,.62,.035),[(-47,0),(47,0),(52,3),(47,7),(32,12),(0,16),(-32,12),(-47,7),(-52,3)]),
        'small':((.52,.008,.03),[(-9,0),(9,0),(9,10),(5,16),(-6,15),(-9,8)])}
    return [piece(kind,*data[kind])]


@model
def wood_tongs():
    def jaw(name,s):
        shape=[(s*x,z) for x,z in [(0,35),(3,35),(10,-5),(18,-65),(14,-65),(6,-5)]]
        return piece(name,(.71,.43,.22),shape,12)
    a,b=jaw('leg',-1),jaw('spring',1)
    K.move(b,(0,0,-.035))
    b.location=(0,0,.035)
    return [a,b],{'spring':dict(joint='hinge',axis=[0.,-1.,0.],limits=[-.27,.07])}
