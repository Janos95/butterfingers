"""Clear cover and loose slide. Millimetres in the drawings."""
from models import kit as K




def glass():
    return K.material('glass',(.85,.94,.97),.13,clear=.91)


@K.model
def coverslip():
    return [K.box('glass', K.mm((-11,-11,-.085)), K.mm((11,11,.085)), glass())]


@K.model
def microscope_slide():
    spot = K.revolve('mark',[(0,.00082),(.006,.00082),(.006,.001),(0,.001)],
                     K.material('ink',(.019,.027,.074)),36)
    return [K.box('slide', K.mm((-12.5,-37.5,0)), K.mm((12.5,37.5,1)), glass()),spot,
            K.box('frost', K.mm((-12.49,-37.49,.82)), K.mm((12.49,-24,1)), K.material('end',(.66,.73,.72)))]


@K.model
def glass_bench():
    steel = K.material('steel',(.37,.4,.43),.28,.5)
    out = [K.box('top', K.mm((-330,-320,-32)), K.mm((330,320,0)), K.material('dark',(.038,.041,.045))),
           K.box('light', K.mm((-440,-390,1020)), K.mm((440,390,1040)), K.material('softbox',(1,1,1),emit=14.))]
    for i,y in enumerate([-.042,.073]):
        tray = K.revolve('dish'+str(i),[(0,0),(.047,0),(.047,.014),(.045,.014),(.045,.0015),(0,.0015)],steel,48)
        out.append(K.move(tray,(-.116,y,0)))
    return out
