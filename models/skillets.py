"""Nested cookware on the kitchen worktop. Dimensions in mm."""
from models import kit as K
from models.computer_and_scales import box, disc, palette, lamp
from models.mixer_axles import spin


def pan(r,h,mat):
    black,steel,_,gold,white,_=palette()
    profile=[(0,0),(r-22,0),(r-14,3),(r-7,10),(r,h-17),(r,h),
             (r-3,h),(r-3,h-17),(r-10,12),(r-16,6),(r-22,4),(0,4)]
    return [spin('bowl',profile,mat,64),
            spin('rim',[(r-3,h),(r,h),(r,h+.5),(r-3,h+.5)],steel,64),
            box('collar',(-11,-r-25,h-16),(11,-r+2,h),gold,3),
            box('handle',(-14,-r-141,h-16),(14,-r-16,h+3),black,7),
            disc('stud',4,h+3,.6,steel,y=-r-32)]


@K.model
def copper_skillet():
    return pan(120,46,K.material('ceramic',(.82,.84,.79),.38))


@K.model
def graphite_skillet():
    return pan(105,43,K.material('nonstick',(.052,.048,.053),.56))


@K.model
def egg_skillet():
    return pan(80,38,K.material('porcelain',(.88,.86,.79),.35))


def mitt(w,l,mat,hem):
    return [box('fold',(-w,-l,0),(w,l,16),mat,4),
            *[box('stripe',(-w-.2,y,5),(-w,y+2,11),hem,.08)
              for y in (-l+7,-l+12,l-14,l-9)]]


@K.model
def navy_mitt():
    return mitt(33,74,K.material('indigo',(.021,.057,.38),.87),palette()[2])


@K.model
def oatmeal_mitt():
    return mitt(31,62,K.material('linen',(.74,.63,.48),.87),palette()[3])


@K.model
def nesting_kitchen():
    black,steel,_,_,white,_=palette()
    stone=K.material('sandstone',(.43,.39,.34),.61)
    tile=K.material('tile',(.49,.63,.68),.28)
    return [lamp(),box('counter',(-428,-430,-34),(428,430,0),stone,5),
            box('floor',(-1500,-1500,-825),(1500,1300,-790),stone),
            box('wall',(-1100,510,-800),(1100,540,1500),white),
            *[box('tile',(x,500,z),(x+146,510,z+97),tile,1)
              for x in range(-750,750,150) for z in range(0,400,100)],
            box('drawer',(-410,-424,-182),(410,375,-35),white,5),
            box('pull',(-95,-443,-97),(95,-424,-84),steel,4),
            *[box('door',(x,-424,-790),(x+406,375,-185),white,5) for x in (-410,2)],
            *[box('knob',(x,-448,-238),(x+24,-424,-214),steel,9) for x in (-63,39)]]
