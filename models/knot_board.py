"""Knot practice board with two coloured cords."""
from models import kit as K


@K.model
def reef_board():
    m=K.material('base',(.76,.77,.71),.44)
    tan=K.material('band',(.65,.34,.04),.61)
    return [K.box('panel',(-.09,-.043,0),(.09,.043,.006),m,.002),
            *[K.box('band',(-.079,y-.004,.006),(.079,y+.004,.012),tan,.001) for y in (-.009,.009)]]


@K.model
def reef_tip(white=False):
    fibre=K.material('end',(.98,.82,.59) if white else (.48,.23,.71),.75)
    red=K.material('tape',(.81,.035,.012),.52)
    return [K.box('end',(-.011,-.011,0),(.011,.011,.018),fibre,.004),
            K.box('mark',(-.005,-.008,.018),(.005,.008,.0185),red,.00015)]
