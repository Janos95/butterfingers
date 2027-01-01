"""Upper thread and raised spool pin."""
from models import kit as K



@K.model
def upper_spool():
    aqua=K.material('roadster_aqua',(.36,.74,.83),.33)
    red=K.material('roadster_thread',(.61,.019,.035),.6)
    white=K.material('roadster_paper',(.87,.85,.79),.65)
    return [K.revolve('bobbin', K.mm([(3.2,-18),(15,-18),(15,-16),(5,-16),(5,16),(15,16),
                           (15,18),(3.2,18)]), aqua, 48),
            K.revolve('thread', K.mm([(5,-16),(13.7,-16),(13.7,16),(5,16)]), red, 48),
            K.revolve('label', K.mm([(3.3,18),(13.8,18),(13.8,18.1),(3.3,18.1)]), white, 48)]


@K.model
def upper_machine():
    ivory=K.material('roadster_ivory',(.84,.82,.77),.34)
    gray=K.material('roadster_wind',(.41,.41,.38),.42)
    dark=K.material('roadster_panel',(.085,.084,.09),.28)
    silver=K.material('roadster_polish',(.44,.48,.49),.14)
    def box(name,a,b,r=.004,mat=ivory):
        return K.box(name,tuple(x*.001 for x in a),tuple(x*.001 for x in b),mat,r)
    pin=K.revolve('pin', K.mm([(0,-6),(9,-6),(9,0),(2.6,0),(2.6,32),(2,32),(2,86),(1.65,87),(0,87)]), ivory, 48)
    return [box('head',(-310,-65,155),(56,60,236),.014),
            box('post',(-48,-65,28),(56,60,168),.012),
            box('bed',(-310,-92,0),(56,65,35),.012),
            box('needle',(-310,-65,99),(-217,60,175),.012),
            box('panel',(-114,-67,175),(19,-65,217),.0006,dark),
            box('pin support',(1,-7,233),(19,7,292),.003),
            K.move(pin,(0,0,.291),(0,-98,0)),
            K.move(K.revolve('winder', K.mm([(0,0),(11,0),(11,5),(3,5),(3,21),(0,21)]), gray, 48),(-.049,-.033,.236)),
            K.move(K.revolve('stop', K.mm([(0,0),(7,0),(7,17),(0,17)]), ivory, 48),(-.020,-.033,.236)),
            K.move(K.revolve('screw', K.mm([(0,0),(3,0),(3,1),(0,1)]), silver, 48),(-.020,-.033,.253))]
