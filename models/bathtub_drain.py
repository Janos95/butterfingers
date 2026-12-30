"""Wash up beside the sink. All dimensions below in mm."""
from models import kit as K
from models.kit import model


def box(name,a,b,m,r=0):
    return K.box(name,[x*.001 for x in a],[x*.001 for x in b],m,r*.001)


def turn(name,p,m):
    return K.revolve(name,[(x*.001,z*.001) for x,z in p],m,64)


@model
def navy_mug():
    glaze=K.material('navy',(.07,.10,.21),.23)
    clay=K.material('foot',(.84,.76,.6),.7)
    return [turn('cup',[(36,0),(40,0),(40,59),(37,84),(33,89),(0,89),(0,82),(31,82),(36,59)],glaze),
            turn('foot',[(23,89),(27,89),(27,92),(23,92)],clay),
            box('loop',(-8,-78,13),(8,-63,77),glaze,3),
            box('low',(-8,-70,13),(8,-37,24),glaze,2),
            box('high',(-8,-70,66),(8,-36,77),glaze,2)]


@model
def sieve():
    m=K.material('steel',(.54,.55,.55),.53,.64)
    wood=K.material('grip',(.56,.34,.16),.48)
    return [turn('basket',[(0,0),(31,0),(41,13),(48,68),(48,72),(45,72),(38,14),(29,3),(0,3)],m),
            box('shank',(-147,-5,65),(-46,5,71),m,1),
            box('handle',(-201,-9,62),(-125,9,75),wood,2)]


@model
def drain():
    m=K.material('wire',(.61,.62,.65),.38,.6)
    white=K.material('tray',(.8,.84,.86),.52)
    parts=[box('tray',(-55,-188,0),(285,60,13),white,5),
           box('back',(-48,51,69),(282,55,73),m),
           box('left',(-48,-183,69),(-44,52,73),m)]
    for x in (-48,278):
        for y in (-183,51):
            parts.append(box('leg',(x,y,13),(x+4,y+4,73),m))
    for y in range(-177,54,15):
        parts.append(box('rail',(-46,y,16),(280,y+4,20),m))
    for x in (-45,100,277):
        parts.append(box('runner',(x,-183,12),(x+4,52,16),m))
    return parts


@model
def pan_stack():
    m=K.material('iron',(.14,.15,.17),.32,.57)
    return [box('pans',(58,-177,20),(263,-62,138),m,10),
            box('edge',(225,-96,20),(263,45,138),m,6)]


@model
def bathtub_roaster():
    m=K.material('tin',(.24,.26,.28),.42,.45)
    return [box('base',(47,-180,138),(274,52,161),m,6)]
