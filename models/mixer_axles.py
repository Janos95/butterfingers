"""Assembly101 mixer 9085. Dimensions in mm, before fastening."""
import numpy as np
from models import kit as K, mixer_finish
from models.computer_and_scales import box,disc,palette

posts=[(0,23),(-15,0),(15,0)]
axles=(-44,42)


def yellow():
    return K.material('school_bus',(.99,.56,.008),.42)


def spin(name,profile,mat,n=32):
    return K.revolve(name,np.asarray(profile)*.001,mat,n)


def drill(part,x,y,r,z=-32):
    K.cut(part,K.move(K.extrude('bore',K.circle(.001*r,24),z*.001,.05,yellow()),(.001*x,.001*y,0)))


@K.model
def mixer_axle_frame():
    mat=yellow()
    frame=box('frame',(-22,-68,0),(22,68,16),mat,1)
    pieces=[frame]
    for x,y in posts:
        drill(frame,x,y,3.1)
        drill(frame,x,y,5.65,8)
    for y in axles:
        for s in [-1,1]:
            for u in [-1,1]:
                pieces.append(box('fork',(min(22*s,24*s),y+u*8-2,1),(max(22*s,24*s),y+u*8+2,16),mat,.4))
            pieces.append(K.move(spin('axle',[(0,22),(4,22),(4,36),(3.7,36.4),(2.3,36.4),(2.3,24),(0,24)],mat),(0,y*.001,.007),(0,90*s,0)))
    return mixer_finish.chassis(pieces, False)


@K.model
def mixer_wheel():
    rubber,steel,blue,*_=palette()
    return mixer_finish.tyres([spin('tyre',[(10,0),(18,0),(20,1.5),(20,12.5),(18,14),(10,14)],blue,40),
            spin('hub',[(4.65,0),(10,0),(10,14),(7,14),(7,11.5),(4.65,11.5)],rubber)])


@K.model
def assembly_workbench():
    black,steel,blue,gold,white,red=palette()
    birch=K.material('ivory_bench',(.78,.753,.564),.69)
    light=K.material('light',(1.,.99,.965),.5,emit=7.)
    out=[box('light',(-890,-760,1240),(890,660,1250),light),
         box('bench',(-585,-363,-27),(586,353,0),birch,3),
         box('edge',(-586,353,-29),(586,366,2),red),
         box('studio',(-1100,640,-800),(1100,660,1590),blue),
         box('guide',(-409,-190,0),(-265,27,.85),white),
         box('support',(-18,-58,0),(18,58,14),steel,1)]
    for i in range(5):
        out.append(box('instruction',(-389,-155+31*i,.85),(-315,-148+31*i,.95),blue))
    out += [box('driver',(-330,138,0),(-281,218,29),yellow(),11),
            box('bit',(-308,63,12),(-303,138,17),steel)]
    return out


def teal():
    return K.material('kingfisher',(.025,.31,.41),.43)


def orange():
    return K.material('carrot',(.94,.192,.019),.44)


def pins():
    return [(s*13,y) for s in (-1,1) for y in (-44,-5,49)]


@K.model
def mixer_deck():
    m=yellow()
    plate=box('plate',(-22,-68,0),(22,68,13),m,1)
    parts=[plate]
    for s in [-1,1]:
        a,b=sorted([s*23,s*32])
        parts.extend([box('step',(a,-18,-7),(b,16,13),m,.6),
                      box('running_board',(a+int(s>0),-66,12),(b-int(s<0),66,15),m,.6),
                      box('rail',(a-1 if s>0 else b-1,-66,12),(a+1 if s>0 else b+1,66,13),m)])
    for x,y in posts:
        p=disc('post',5.1,-6,6,m,x,y)
        for piece in (plate,p):
            drill(piece,x,y,3.1)
        parts.append(p)
    for x,y in pins():
        parts.append(disc('dowel',3.7,13,7,m,x,y,.15))
    return mixer_finish.chassis(parts, True)


@K.model
def mixer_cradle():
    # Two parallel cheeks. Each carries one side of each journal.
    c=teal()
    base=box('sole',(-10,-36,0),(10,36,8),c,.45)
    for y in (-27,27):
        drill(base,0,y,4.2)
    out=[base]
    for y in (-31.5,31.5):
        out.append(box('post',(-10,y-4.5,8),(10,y+4.5,29),c,.55))
        out.append(box('cheek',(-10,y-4.5,29),(10,y+4.5,41),c,.55))
        K.cut(out[-1],box('journal',(-10.1,y-5,28),( -7.45,y+5,43),c))
        K.cut(out[-1],box('journal',(7.45,y-5,28),(10.1,y+5,43),c))
    return mixer_finish.cradle_trim(out)


@K.model
def mixer_cab():
    ivory=palette()[4]
    deck=box('sill',(-22,-21,0),(22,21,9),ivory,.8)
    for x in [-13,13]:
        drill(deck,x,0,4.2)
    pieces=[deck,box('roof',(-23,-15,37),(23,21,42),ivory,2),
            box('rear',(-22,17,9),(22,21,37),ivory,1),
            box('bonnet',(-22,-21,9),(22,-14,15),ivory,.8)]
    for x in [-20,20]:
        pieces.append(box('pillar',(x-2,-15,9),(x+2,-10,37),ivory,.6))
        pieces.append(box('door',(x-2,-12,9),(x+2,17,16),ivory,.5))
    return mixer_finish.cab_trim(pieces)


def shell(top):
    m=orange()
    # The flat equatorial belt allows the two pieces to be pinched together.
    path=[(-25,0),(25,0),(25,12),(19,20),(11,24),(-11,24),(-19,20),(-25,12)]
    if not top:
        path=[(x,-z) for x,z in path[::-1]]
    body=K.extrude('shell',np.array(path)*.001,-.025,.025,m,.00065,2,axes='xzy')
    for x in [-1,1]:
        for y in [-1,1]:
            cutter=K.extrude('trim',np.array([(x*14,y*25),(x*25,y*14),(x*30,y*14),(x*30,y*30),(x*14,y*30)])*.001,-.03,.03,m)
            K.cut(body,cutter)
    out=[body]
    from models.threads import ridge
    if top:
        drill(body,0,0,7.65,-1)
        for y in (-25,25):
            K.cut(body,box('relief',(-6,y-2,-1),(6,y+2,6),m))
        ring=spin('collar',[(4.8,18.6),(7.65,18.6),(7.65,24),(4.8,24)],m)
        out.append(ring)
    else:
        out.extend([spin('insert',[(4.4,0),(7,0),(7,18),(4.4,18)],m),
                    ridge('tap',.0044,-.001,.0012,.0025,4,0,.0075,m,32,.00024)])
    for x,y in [(-13,-9),(13,9)]:
        if top:
            drill(body,x,y,3.6)
        else:
            out.append(disc('guide',3.,0,6,m,x,y))
    if not top:
        for y in [-1,1]:
            out.append(K.move(disc('spigot',5,24,11,m),(0,0,0),(-90*y,0,0)))
    return mixer_finish.bowl(out, top)


@K.model
def mixer_drum_low():
    return shell(False)


@K.model
def mixer_drum_high():
    return shell(True)
