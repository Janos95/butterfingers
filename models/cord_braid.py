"""Black cord ends and the common tie at the back of the worktop."""
from models import kit as K


@K.model
def plait_tie():
    fibre=K.material('thread',(.024,.021,.018),.85)
    return [K.box('knot',(-.014,-.004,0),(.014,.010,.012),fibre,.004),
            K.box('wrap',(-.005,-.005,0),(.005,.011,.014),fibre,.003)]


@K.model
def plait_end():
    fibre=K.material('thread',(.024,.021,.018),.85)
    return [K.box('knot',(-.008,-.011,0),(.008,.011,.014),fibre,.003),
            K.box('wrap',(-.007,-.004,.011),(.007,.004,.015),fibre,.0015)]
