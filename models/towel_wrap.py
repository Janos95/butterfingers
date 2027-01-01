"""DROID AUTOLab tabletop."""
from models import kit as K


@K.model
def wrap_table():
    return [K.box('desk',(-.62,-.51,-.035),(.62,.55,0),K.material('gold',(.62,.38,.11))),
            K.box('lamp',(-.4,-.42,1),(.4,.42,1.02),K.material('light',(1,1,1),emit=15)),
            K.box('wall',(-.8,.56,-.5),(.8,.58,1.3),K.material('wall',(.1,.11,.12)))]


@K.model
def towel_ring():
    return [K.revolve('ring',[(.004,0),(.012,0),(.012,.008),(.004,.008),(.004,0)],K.material('orange',(.86,.16,.01)),24)]


@K.model
def towel_bowl():
    return [K.revolve('bowl',
                      [(0,0),(.055,0),(.063,.01),(.069,.042),(.069,.05),(.065,.05),(.059,.012),(.052,.004),(0,.004)],
                      K.material('black',(.03,.024,.026)), 40)]
