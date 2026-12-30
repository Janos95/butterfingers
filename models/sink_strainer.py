"""HD-EPIC kitchen sink and basket strainer. Section dimensions in mm."""
from math import cos, sin, tau
from models import kit as K


def steel():
    return K.material('satin', (.60,.61,.65), .32,.70)


def spin(name, section, mat, n=64):
    return K.revolve(name, [(r*.001,z*.001) for r,z in section], mat,n)


@K.model
def sink_strainer():
    m = steel()
    bowl = spin('basket',[(4,9),(24,9),(36,18),(40,18),(41,18.5),(41,19),
                           (35.6,19),(23.6,10),(4,10)],m,80)
    for i in range(20):
        K.cut(bowl,K.move(K.box('slot',(.015,-.002, .007),(.034,.002,.0195),m,.0008,2),rot=(0,0,18*i)))
    stem = spin('stem',[(0,0),(4,0),(4,20),(6,21),(6,32),(5.5,33),(0,33)],m,40)
    return [bowl,stem]


@K.model
def basin():
    from models.room import lamps
    m = steel()
    floor = K.box('floor',(-.218,-.271,-.006),(.178,.143,0),m)
    K.cut(floor,spin('hole',[(0,-10),(55,-10),(55,3),(0,3)],m,80))
    drain = spin('drain',[(4.55,-33),(7,-33),(7,-13),(32,-13),(43,-5),(55,-5),
                          (55,0),(52,.6),(42,.6),(42,-2),(31,-10),(4.55,-10)],m,80)
    for i in range(6):
        K.cut(drain,K.move(spin('perforation',[(0,-17),(6,-17),(6,-7),(0,-7)],m,24),
                           (.017*cos(tau*i/6),.017*sin(tau*i/6),0)))
    return [floor,drain,K.box('waste',(-.054,-.054,-.06),(.054,.054,-.055),K.material('dark',(.07,.07,.08))),
            K.box('front',(-.221,-.274,0),(.181,-.271,.16),m),
            K.box('back',(-.221,.143,0),(.181,.146,.16),m),
            K.box('left',(-.221,-.271,0),(-.218,.143,.16),m),
            K.box('right',(.178,-.271,0),(.181,.143,.16),m)]+lamps([(-.42,-.24),(.3,.42),(.6,-.3)],1.6)
