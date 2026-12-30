"""Double glazed partition. Origin at the spindle."""
from models import kit as K
from models.kit import model


@model
def blinds_partition():
    white=K.material('powder',(.71,.74,.76),.53)
    glazing=K.material('pane',(.87,.97,.99),.12,clear=.97)
    parts=[]
    def b(n,p,q,m=white):
        parts.append(K.box(n,p,q,m))
    for i,y in enumerate([.001,.035]):
        b('pane'+str(i),(-.65,y,-1.44),(-.025,y+.004,.025),glazing)
    b('lower',(-.025,0,-1.47),(.025,.035,-.026))
    b('upper',(-.025,0,.026),(.025,.035,.52))
    b('rail',(-.67,-.019,-1.47),(-.65,.035,.52))
    b('header',(-.65,-.019,.025),(-.025,.035,.52))
    b('sill',(-.65,-.019,-1.47),(-.025,.035,-1.44))
    b('casing',(.025,.016,-1.47),(.046,.024,.52))
    b('floor',(-2,-2,-1.5),(2,2,-1.47),K.material('oak',(.26,.15,.07)))
    b('wall',(-2,1.9,-1.47),(2,2,.98),K.material('blue',(.125,.20,.22)))
    b('lamp',(-.85,-.95,.96),(.8,.35,.99),K.material('light',(1,1,1),emit=9.))
    return parts


@model
def blinds_blind_drive():
    """Output enters the cavity on the left, between the glass panes."""
    from models.gearwork import blind_drive
    parts,joints=blind_drive()
    shaft=parts[1]
    for v in shaft.data.vertices:
        v.co.x=-v.co.x-.002
    shaft.data.flip_normals()
    shaft.location.y=.020
    return parts,joints
