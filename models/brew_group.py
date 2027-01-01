"""Brew unit, Gaggia Cadorna. Dimensions in mm."""
from models import kit as K
from models.room import lamps




def pin(n,x,z,lo,hi,r,m):
    return K.move(K.extrude(n,K.circle(.001*r,32),lo*.001,hi*.001,m),K.mm((x,0,z)),(-90,0,0))


def colours():
    return (K.material('ABS',(.145,.14,.15),.41),
            K.material('charcoal',(.21,.21,.23),.45),
            K.material('yellow',(.97,.78,.08),.44),
            K.material('metal',(.72,.71,.72),.33,.43))


@K.model
def coffee_brewer():
    black,grey,yellow,steel = colours()
    parts = [K.box('desk', K.mm((-750,-600,-35)), K.mm((750,485,0)), K.material('desk',(.73,.71,.69))),
             K.box('wall', K.mm((-1100,490,0)), K.mm((1100,520,1100)), K.material('wall',(.83,.8,.76))),
             K.box('base', K.mm((-250,-12,0)), K.mm((115,248,65)), black, .006),
             K.box('tray', K.mm((-325,-10,14)), K.mm((-250,245,35)), steel, .004),
             K.box('pump', K.mm((-230,96,65)), K.mm((115,248,347)), black, .004),
             K.box('fascia', K.mm((-230,0,65)), K.mm((-105,96,340)), steel, .005),
             K.box('lip', K.mm((-106,0,182)), K.mm((-83,96,334)), grey, .002),
             K.box('right', K.mm((93,0,65)), K.mm((115,96,347)), black),
             K.box('hood', K.mm((-230,0,309)), K.mm((115,96,347)), grey, .004),
             K.box('hopper', K.mm((-156,17,347)), K.mm((98,238,380)), black, .008),
             K.box('basin', K.mm((-101,0,65)), K.mm((-73,80,108)), grey, .002),
             K.box('sill', K.mm((-106,0,65)), K.mm((93,96,79)), grey),
             K.box('hinge', K.mm((101,-18,74)), K.mm((114,0,339)), black),
             K.box('door', K.mm((113,-18,74)), K.mm((327,-7,339)), black, .003)]
    for x in range(147,306,17):
        parts.append(K.box('rib', K.mm((x,-22,235)), K.mm((x+4,-18,316)), grey))
    # Channels, 7 mm clear on 5 mm runners. 1 mm each end to side wall.
    for a,b,c,d in ((-81,-60,-81,-72),(60,81,72,81)):
        parts += [K.box('runner', K.mm((a,0,117)), K.mm((b,96,132)), grey),
                  K.box('runner', K.mm((a,0,139)), K.mm((b,96,148)), grey),
                  K.box('web', K.mm((c,0,132)), K.mm((d,96,139)), grey)]
    parts += [K.box('key', K.mm((-6,82,150)), K.mm((6,96,161)), steel, .00065),
              K.box('ledge', K.mm((44,66,237)), K.mm((82,75,248)), grey),
              K.box('anchor', K.mm((75,66,237)), K.mm((93,96,248)), black)]
    return parts+lamps([(-.32,-.54),(.4,-.36)],1.15)


@K.model
def brew_group():
    black,grey,yellow,steel = colours()
    face = [(-56,0),(56,0),(56,112),(27,112),(27,135),(-14,135),(-42,173),(-80,147),(-56,90)]
    cover = K.extrude('front',K.mm(face),0,.005,black,.0008,axes='xzy')
    rear = K.extrude('rear',K.mm(face),.089,.095,black,.0008,axes='xzy')
    K.cut(rear,K.box('tab clearance', K.mm((44,86,96)), K.mm((60,99,124)), black))
    body = K.box('drive', K.mm((-44,4,0)), K.mm((44,90,71)), black, .003)
    for ob in (rear,body):
        K.cut(ob,K.box('socket', K.mm((-8,75,36.5)), K.mm((8,99,51.5)), grey))
    parts = [cover,rear,body,pin('hub',0,44,-3,0,11,yellow),
             K.box('bottom', K.mm((-56,4,0)), K.mm((56,89,9)), grey, .001),
             K.box('carrier', K.mm((-56,4,11)), K.mm((56,89,35)), black),
             K.box('seat', K.mm((-31,5,70)), K.mm((39,89,116)), grey, .002),
             K.box('feed', K.mm((-63,5,120)), K.mm((-17,89,146)), black, .004),
             pin('pipe',-47,145,0,95,9,grey),
             K.box('bar', K.mm((0,-34,79)), K.mm((37,-6,121)), grey, .002),
             K.box('root', K.mm((0,-7,77)), K.mm((37,0,122)), black, .001),
             K.box('rail', K.mm((-71,1,21)), K.mm(( -55,94,26)), grey, .0005),
             K.box('rail', K.mm((55,1,21)), K.mm((71,94,26)), grey, .0005),
             K.box('track', K.mm((31,67,70)), K.mm((44,88,118)), black)]
    nose = K.extrude('hook',K.mm([(0,-19),(12,-19),(12,0),(16,0),(16,9),(6,19),(0,19)]),.045,.055,yellow,axes='yzx')
    hook = K.group('catch',[nose])
    hook.location=K.mm((0,76,110))
    return parts+[hook], dict(catch=dict(joint='slide',axis=[0.,0.,-1.],limits=[0.,.007],q0=0.))
