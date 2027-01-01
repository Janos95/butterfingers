"""Clear folding tea carton and green pillow sachet. Dimensions in mm."""
import numpy as np
from models import kit as K


def mm(x):
    return np.array(x)*.001


@K.model
def tea_carton():
    pet = K.material('tea_PET', (.94, .977, .99), .18, clear=.88)

    def pane(name, a, b):
        return K.box(name, mm(a), mm(b), pet)

    walls = [pane('bottom', (-99,-37,0), (99,37,1))]
    for side in (-1, 1):
        y, x = side*36.5, side*98.5
        walls += [pane('long', (-98,y-.5,1), (98,y+.5,73)),
                  pane('end', (x-.5,-37,1), (x+.5,37,73))]
        tab = K.extrude('tab', mm([(0,-36),(25,-32),(31,-23),(31,23),(25,32),(0,36)]), 0, .0007, pet)
        walls.append(K.move(tab, mm((side*99,0,73)), (0,-13,90-90*side)))
    lid = K.extrude('lid', mm([(-99,0),(-99,-74),(-94,-88),(-89,-90),(89,-90),(94,-88),(99,-74),(99,0)]),
                    0, .0009, pet)
    lid.location = mm((0,37,73))
    return walls+[lid], dict(lid=dict(joint='hinge', axis=[-1.,0.,0.], limits=[0.,3.18], q0=.42))
