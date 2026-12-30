"""Class 15 geometry from the case, plus two sliding catches. mm."""
import numpy as np
from models import kit as K
from models.kit import model


def mm(x):
    return np.asarray(x, float)/1000


def block(name, a, b, mat, r=0):
    return K.box(name, mm(a), mm(b), mat, r/1000)


def spin(name, profile, mat, at=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, mm(profile), mat, n), mm(at), rot)


@model
def linked_race():
    metal = K.material('steel',(.55,.54,.52),.37,.78)
    dark = K.material('dark',(.12,.12,.13))
    shell = K.material('ivory',(.88,.88,.87))
    race = spin('race',[(16.2,3),(23,3),(23,15),(16.2,15)],metal,rot=(-90,0,0),n=64)
    K.cut(race,block('notch',(-1.8,0,14),(1.8,20,20),metal))
    return [race,spin('pin',[(0,-4),(1.65,-4),(2.05,-3.5),(2.05,-2.3),
                               (1.69,-2.1),(1.69,-1.3),(2.05,-1.1),(2.05,15),(0,15)],metal,
                      rot=(-90,0,0)),
            block('rear',(-76,15,-43),(81,21,44),dark),
            block('roof',(-76,-24,23),(81,17,45),shell),
            block('base',(-76,-65,-43),(81,17,-23),shell),
            block('left',(-76,-18,-23),(-25,15,23),dark),
            block('right',(25,-18,-23),(81,15,23),dark)]


@model
def linked_bobbin_case():
    metal = K.material('polished',(.76,.73,.72),.26,.77)
    shell = spin('cup',[(2.23,0),(11.5,0),(11.5,13.4),(10.55,13.4),(10.55,1.1),
                        (2.87,1.1),(2.87,13.4),(2.23,13.4)],metal,rot=(-90,0,0),n=32)
    tab = block('tab',(-15,-.7,-3),(0,.7,3),metal,.3)
    K.cut(tab,block('clear',(-10.5,-2,-2.35),(-5.5,2,2.35),metal))
    lever = K.group('lever',[tab])
    lever.location=mm((8,-1.7,0))
    # Groove on the pin is centred at y=-1.7 mm in the race. In the
    # seated case frame it is 3.2 mm in front of the shell.
    plate = block('plate',(1.84,-3.41,-.65),(7.8,-2.99,.65),metal,.04)
    gate = block('gate',(10.66,13.12,-1.2),(11.48,13.37,1.2),metal,.04)
    K.cut(shell,block('slot',(10.1,13.,-1.35),(12,13.6,1.35),metal))
    return [shell,plate,gate,block('finger',(-.95,4,11),(.95,9,18.5),metal,.25),lever], dict(
        plate=dict(joint='slide',axis=[1.,0.,0.],limits=[0.,.00065],q0=.00065),
        gate=dict(joint='slide',axis=[-1.,0.,0.],limits=[0.,.0011],q0=.0011),
        lever=dict(joint='hinge',axis=[0.,0.,1.],limits=[0.,np.pi/2],q0=np.pi/2))


@model
def linked_spool():
    return [spin('spool',[(3.1,0),(10.25,0),(10.25,.6),(9.35,.6),(9.35,10.9),
                         (10.25,10.9),(10.25,11.5),(3.1,11.5)],
                 K.material('thread',(.45,.12,.17)), rot=(-90,0,0),n=24)]
