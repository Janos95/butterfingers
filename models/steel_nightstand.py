"""Folded steel nightstand on its side. Dimensions in metres."""
from models import kit as K
from models import nightstand_finishes as F
from models.metric_thread import metric_stud,metric_nut


def steel():
    return K.material('graphite',(.047,.054,.062),.42,.48)


def hole(part,x,y,z,r=.0037):
    return K.cut(part,K.move(K.revolve('drill',[(0,-.006),(r,-.006),(r,.006),(0,.006)],steel(),24),(x,y,z)))


def rail(sign,high):
    y=sign*.128
    z=.368 if high else 0.
    flat=K.box('flange',(-.272,y-.012,z),(.178,y+.012,z+.002),steel(),.00025,2)
    holes = ((-.076, -.028, .158) if sign < 0 else (.158,)) if high else ()
    for x in holes:
        flat=hole(flat,x,y,z)
    side=.138*sign
    h=.346 if high else .002
    parts=[flat,K.box('fold',(-.272,side-.001,h),(.178,side+.001,h+.022),steel(),.00025,2)]
    if high and sign<0:
        # Short return at the foot of the angle gives the parallel fingers a flat purchase.
        parts.append(K.box('return',(-.252,-.118,.347),(-.135,-.116,.368),steel(),.0002))
    return F.painted(parts, holes=holes, y=y)


def panel(shelf):
    a,b=(-.091,-.013) if shelf else (.14,.178)
    x=-.053 if shelf else .179
    c=steel()
    top=.3678 if shelf else .3663
    side=.136 if shelf else .135
    out=[K.box('panel',(x-.001,-side,.0025),(x+.001,side,.356),c,.00025)]
    for s in [-1,1]:
        y=s*(side-.001)
        out.append(K.box('edge',(a,y-.001,.0025),(b,y+.001,.356),c,.00025))
    out.append(K.box('bottom',(a,-side,.0025),(b,side,.0045),c,.0003))
    if not shelf:
        out.append(K.box('foot',(a,-.115,0),(b,.115,.0025),c,.00025))
    lip=K.box('rim',(a,-side,top-.002),(b,side,top),c,.00025)
    # Fold at the inside edge, with a clearance hole over each welded insert.
    out.append(K.box('web',(x-.001,-side,.356),(x+.001,side,top-.002),c))
    for px,py in ([(-.076,-.128),(-.028,-.128)] if shelf else [(.158,-.128),(.158,.128)]):
        lip=hole(lip,px,py,top-.001,.005)
        out.extend(K.move(ob,(px,py,top),(180,0,0)) for ob in metric_nut(height=.007,play=.00019,flats=.010))
    return F.painted(out+[lip], sticker=shelf)


@K.model
def nightstand_frame():
    return panel(True)+rail(1,True)+rail(-1,False)+rail(1,False)


@K.model
def nightstand_leg():
    return rail(-1,True)


@K.model
def nightstand_tray():
    return panel(False)


@K.model
def nightstand_screw():
    c=K.material('black_oxide',(.095,.092,.09),.35,.68)
    head=K.revolve('head',[(0,-.008),(.0056,-.008),(.006,-.0076),(.006,-.00025),(.00575,0),(0,0)],c,48)
    key=K.revolve('socket',[(0,-.010),(.00231,-.010),(.00231,-.0045),(0,-.0045)],c,6)
    return metric_stud(length=.009)+[F.oxide(K.cut(head,key))]


@K.model
def nightstand_holder():
    c=K.material('organiser',(.28,.34,.39),.45)
    profile = [(0,0),(.023,0),(.023,.005),(.012,.010),(.012,.355),(.015,.362),
               (.015,.368),(.0034,.368),(.0034,.356),(0,.356)]
    return [F.holder(K.revolve('screw_cup',profile,c,32))]
