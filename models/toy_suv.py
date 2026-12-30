"""Rough Assembly101 parts. Dimensions below in mm."""
from models import kit as K
from models.doors import hinged


def mm(*v):
    return tuple(a*.001 for a in v)


def box(name, lo, hi, m, r=.4):
    return K.box(name, mm(*lo), mm(*hi), m, r*.001, 2)


def spin(name, profile, m, xyz=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, [mm(*p) for p in profile], m, n), mm(*xyz), rot)


@K.model
def toy_suv_bench():
    return [box('table', (-90,-600,-35), (1100,600,0), K.material('ivory', (.78,.75,.63)), 3)]


@K.model
def canopy():
    dark = K.material('smoke', (.055,.037,.045), .29)
    roof = box('roof', (-19,-53,38), (26,53,42), dark, .75)
    parts = [roof, box('rear', (-24,-52,0), (-21,52,8), dark)]
    for i, y in enumerate((-26,26)):
        K.cut(roof, spin('hole', [(0,36),(7.5,36),(7.5,46),(0,46)], dark, (16,y,0)))
        parts.append(spin('sleeve'+str(i), [(7.5,15),(9.4,15),(9.4,38),(7.5,38)], dark, (16,y,0)))
        a = -53 if not i else 49
        parts.extend([box('rail'+str(i),(-24,a,0),(26,a+4,7),dark),
                      box('front'+str(i),(21,a,7),(26,a+4,38),dark),
                      K.extrude('rake'+str(i),[mm(-24,7),mm(-18,7),mm(-13,38),mm(-19,38)],a*.001,(a+4)*.001,dark,.0004,2,'xzy')])
    return parts


@K.model
def toy_suv():
    lime = K.material('lime', (.47,.61,.028), .34)
    dark = K.material('charcoal', (.036,.043,.05), .42)
    grey = K.material('hub', (.34,.36,.34), .35)
    parts = [box('floor',(-26,-35,24),(166,35,57),dark,2),
             box('deck',(-26,-55,57),(167,55,74),lime,1.4),
             box('doors',(32,-55,35),(110,55,57),lime,1),
             box('roof',(28,-55,110),(115,55,116),lime,2),
             box('hood',(115,-54,74),(166,54,81),lime,2),
             spin('spare',[(0,0),(19,0),(20,1),(20,8),(19,9),(0,9)],dark,(-.25,0,74)),
             spin('nut',[(0,0),(7,0),(7,4),(0,4)],grey,(-.25,0,83),n=6)]
    for i,y in enumerate((-26,26)):
        parts.append(spin('boss'+str(i), [(3.7,0),(6.5,0),(6.5,36),(3.7,36)],lime,(16,y,74)))
    for y in (-55,49):
        for x in (28,68,109):
            parts.append(box('pillar',(x,y,74),(x+6,y+6,110),lime))
        parts.append(box('sill',(28,y,74),(115,y+6,84),lime))
    joints = {}
    for j,(x,y) in enumerate([(x,y) for x in (4,138) for y in (-47,47)]):
        wheel = spin('wheel'+str(j), [(0,-10),(10,-10),(10,-8),(24,-8),(26,-6),(26,6),(24,8),(10,8),(10,10),(0,10)],dark,rot=(90,0,0))
        K.paint(wheel,grey,lambda c,m: c.x*c.x+c.z*c.z < .00011)
        joints[wheel.name] = hinged(wheel, mm(x,y,26), (-100.,100.), axis=(0.,1.,0.))
        parts.append(wheel)
    return parts,joints
