"""Microscope stage. The sprung lever has its own pivot in the stage."""
from models import kit as K


@K.model
def slide_scope():
    grey = K.material('enamel',(.81,.83,.78),.34)
    dark = K.material('black',(.05,.058,.076),.34)
    metal = K.material('steel',(.55,.58,.61),.25,.68)
    blue = K.material('band',(.06,.22,.49),.34)
    def round_part(name,x,y,z,h,r,m):
        return K.move(K.revolve(name,[(0,0),(r,0),(r,h),(0,h)],m,36),(x,y,z))
    stage = K.box('stage',(-.063,-.052,.134),(.067,.052,.145),dark,.001)
    K.cut(stage,round_part('aperture',0,0,.13,.02,.009,dark))
    out = [stage, K.box('foot',(-.078,-.085,0),(.078,.124,.022),grey,.007),
           K.box('column',(-.033,.068,.022),(.033,.112,.303),grey,.007),
           K.box('bracket',(-.034,.027,.106),(.034,.068,.134),dark,.002),
           K.box('arm',(-.033,-.019,.248),(.033,.068,.303),grey,.006),
           round_part('lamp',0,0,.022,.055,.026,dark),
           round_part('lens',0,0,.077,.003,.021,grey),
           round_part('nose',0,0,.232,.016,.031,dark),
           round_part('tube',0,0,.303,.067,.019,dark),
           round_part('ocular',0,0,.37,.022,.023,metal),
           K.box('end',(-.042,-.011,.145),(-.0375,.016,.1465),metal,.0001),
           K.box('rail',(-.0375,.0125,.145),(.022,.016,.1465),metal,.0001),
           round_part('pin',-.044,-.029,.145,.005,.004,metal)]
    for x,z in [(0,.170),(-.019,.183)]:
        out.extend([round_part('objective',x,0,z,.228-z,.008,metal),
                    round_part('ring',x,0,.228,.004,.009,blue),
                    round_part('tip',x,0,z-.002,.002,.006,dark)])
    # Finger ends in a rounded nose at the slide's front edge. Tail projects beyond stage.
    finger=K.extrude('finger',[(-.042,-.004),(.024,-.004),(.037,.012),(.037,.0165),
                               (.029,.0165),(.029,.012),(.021,.004),(-.042,.004)],0,.0014,metal,.00018)
    K.cut(finger,round_part('bore',0,0,-.001,.004,.0042,metal))
    finger.location=(-.044,-.029,.1451)
    out.append(finger)
    return out,dict(finger=dict(joint='hinge',axis=[0.,0.,1.],limits=[-.36,.19],q0=.185,
                                mass=.009,stiffness=.024,rest=.19,damping=.002,friction=.0001))


@K.model
def glass_specimen():
    glass=K.material('glass',(.55,.78,.91),.21,clear=.58)
    paper=K.material('label',(.89,.90,.87),.54)
    stain=K.material('sample',(.28,.12,.47),.36)
    return [K.box('slide',(-.0375,-.0125,0),(.0375,.0125,.001),glass,.00008),
            K.box('label',(.020,-.011,.001),(.036,.011,.00108),paper),
            K.box('sample',(-.004,-.003,.001),(.005,.003,.00106),stain)]
