"""Mascara case, dimensions in mm except for the helical ridges."""
from math import radians
from models import kit as K
from models.kit import model
from models.threads import ridge
from models.microscope_stage import disc


def lathe(name, profile, mat):
    return K.revolve(name,[(x*.001,z*.001) for x,z in profile],mat,48)


@model
def mascara_tube():
    black=K.material('ink',(.024,.021,.027),.39)
    grey=K.material('pearl',(.48,.43,.42),.33,.32)
    return [lathe('tube',[(0,0),(8,0),(9,1),(9,65.5),(5.6,65.5),(5.6,73),
                           (3.5,73),(3.5,64),(6,64),(6,5),(0,5)],black),
            lathe('sleeve',[(8.8,1),(9.1,1),(9.1,63),(8.8,63)],grey),
            ridge('thread',.0056,.0008,.00136,.003,.70,0,.0682,black,foot=.00025)]


@model
def mascara_wand():
    rose=K.material('rose',(.77,.49,.48),.41)
    edge=K.material('ruby',(.68,.065,.113),.32,.28)
    black=K.material('ink',(.024,.021,.027),.5)
    return [lathe('cap',[(6.75,-7.5),(9,-7.5),(9,32),(8,33),(0,33),(0,0),(6.75,0)],rose),
            disc('button',0,0,8,33,34,edge),
            lathe('rim',[(8.9,-7.5),(9.15,-7.5),(9.15,-5.8),(8.9,-5.8)],edge),
            ridge('thread',.00675,-.0008,.00136,.003,.68,radians(168),-.00555,black,foot=.00025),
            disc('stem',0,0,1.8,-43,0,black),
            lathe('brush',[(0,-63),(2.6,-63),(3.15,-62),(3.15,-44),(2.6,-43),(0,-43)],black)]
