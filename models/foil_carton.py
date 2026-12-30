"""Open foil carton and tightly wound roll. Millimetres."""
from models.kit import model
from models import kit as K
from models.file_cubby import spin,block


@model
def kitchen_foil():
    silver=K.material('aluminium',(.73,.75,.79),.27,.75)
    core=K.material('kraft',(.60,.41,.28),.81)
    return [spin('foil',[(14,-150),(17,-150),*[(17,x) for x in range(-15,31,5)],(17,150),(14,150)],silver,rot=(0,90,0),n=48),
            spin('tube',[(12.5,-151),(14,-151),(14,151),(12.5,151)],core,rot=(0,90,0),n=48)]


@model
def kitchen_carton():
    card=K.material('box',(.91,.84,.67),.63)
    red=K.material('ends',(.81,.07,.05),.45)
    return [block('base',(-154,-20,-20),(154,20,-19),card),
            block('front',(-154,-20,-19),(154,-19,19),card),
            block('back',(-154,19,-19),(154,20,19),card),
            *[block('end',(x,-19,-19),(x+1.5,19,19),red) for x in (-154,152.5)],
            K.move(block('flap',(-153,-.5,0),(153,.5,40),card),(0,.0195,.019),(-62,0,0))]
