"""Wash up beside the sink. All dimensions below in mm."""
from models import kit as K




@K.model
def navy_mug():
    glaze=K.material('navy',(.07,.10,.21),.23)
    clay=K.material('foot',(.84,.76,.6),.7)
    return [K.revolve('cup', K.mm([(36,0),(40,0),(40,59),(37,84),(33,89),(0,89),(0,82),(31,82),(36,59)]), glaze, 64),
            K.revolve('foot', K.mm([(23,89),(27,89),(27,92),(23,92)]), clay, 64),
            K.box('loop', K.mm((-8,-78,13)), K.mm((8,-63,77)), glaze, .003),
            K.box('low', K.mm((-8,-70,13)), K.mm((8,-37,24)), glaze, .002),
            K.box('high', K.mm((-8,-70,66)), K.mm((8,-36,77)), glaze, .002)]


@K.model
def sieve():
    m=K.material('steel',(.54,.55,.55),.53,.64)
    wood=K.material('grip',(.56,.34,.16),.48)
    return [K.revolve('basket', K.mm([(0,0),(31,0),(41,13),(48,68),(48,72),(45,72),(38,14),(29,3),(0,3)]), m, 64),
            K.box('shank', K.mm((-147,-5,65)), K.mm((-46,5,71)), m, .001),
            K.box('handle', K.mm((-201,-9,62)), K.mm((-125,9,75)), wood, .002)]


@K.model
def drain():
    m=K.material('wire',(.61,.62,.65),.38,.6)
    white=K.material('tray',(.8,.84,.86),.52)
    parts=[K.box('tray', K.mm((-55,-188,0)), K.mm((285,60,13)), white, .005),
           K.box('back', K.mm((-48,51,69)), K.mm((282,55,73)), m),
           K.box('left', K.mm((-48,-183,69)), K.mm((-44,52,73)), m)]
    for x in (-48,278):
        for y in (-183,51):
            parts.append(K.box('leg', K.mm((x,y,13)), K.mm((x+4,y+4,73)), m))
    for y in range(-177,54,15):
        parts.append(K.box('rail', K.mm((-46,y,16)), K.mm((280,y+4,20)), m))
    for x in (-45,100,277):
        parts.append(K.box('runner', K.mm((x,-183,12)), K.mm((x+4,52,16)), m))
    return parts


@K.model
def pan_stack():
    m=K.material('iron',(.14,.15,.17),.32,.57)
    return [K.box('pans', K.mm((58,-177,20)), K.mm((263,-62,138)), m, .01),
            K.box('edge', K.mm((225,-96,20)), K.mm((263,45,138)), m, .006)]


@K.model
def bathtub_roaster():
    m=K.material('tin',(.24,.26,.28),.42,.45)
    return [K.box('base', K.mm((47,-180,138)), K.mm((274,52,161)), m, .006)]
