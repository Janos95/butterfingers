"""Vertical drill in a bench cradle. All lengths here in mm."""
import numpy as np
from models.computer_and_scales import K, box, disc, model, lamp
from models.mixer_axles import spin


def paints():
    return [K.material('borer_'+n,c,.38,m) for n,c,m in [
        ('case',(.05,.45,.54),0),('rubber',(.115,.13,.15),0),('steel',(.74,.77,.81),.72),
        ('red',(.86,.17,.08),0),('brass',(.98,.68,.26),.52),('white',(.91,.89,.85),0),
        ('blue',(.09,.28,.56),0)]]


@model
def keyless_drill():
    a,b,c,d,g,w,l=paints()
    p=[disc('bumper',29,0,11,b,bevel=2),disc('motor',28,11,58,a,bevel=3),
       disc('gearbox',25,69,15,b,bevel=1),disc('band',24,84,6,c),
       spin('nose',[(9.75,90),(12,90),(12,130),(11,133),(9.75,133)],c,48),
       spin('sleeve',[(12.8,91),(22,91),(22,121),(17,128),(12.8,128)],b,64)]
    joints=dict(sleeve=dict(joint='hinge',axis=[0.,0.,1.],limits=[-3.3,2.65]))
    for i in range(3):
        n='tooth'+str(i)
        tooth=K.extrude(n,np.array([(4,-.94),(7.5,-3.5),(7.5,3.5),(4,.94)])*.001,.0901,.1325,c,.00012,2)
        tooth.rotation_euler.z=2*np.pi*i/3
        p.append(tooth)
        joints[n]=dict(joint='slide',axis=[1.,0.,0.],limits=[-.0024,.00195])
    p.extend([box('grip',(23,-17,20),(118,17,56),a,6),box('rubber',(43,-17.5,19),(103,17.5,55),b,5),
              box('trigger',(33,-12,55),(55,12,67),d,2),
              box('foot',(114,-30,2),(135,30,86),a,3),
              box('stop',(135,-30,1),(152,30,6),b,1)])
    for s in (-1,1):
        p.extend([box('guide',(135,s*28-2,6),(149,s*28+2,86),b,.5),
                  box('lip',(145,s*23-3,6),(149,s*23+3,86),b,.4),
                  box('label',(64,s*17.5-.3,30),(93,s*17.5+.3,42),w,.2)])
    # Sliding spring-loaded dog. Its upper ramp is depressed by the edge of the pack.
    p.append(K.extrude('dog',np.array([(135,14),(142,14),(142,16),(135,24)])*.001,
                       -.008,.008,d,.00035,2,axes='xzy'))
    joints['dog']=dict(joint='slide',axis=[-1.,0.,0.],limits=[0.,.006])
    return p,joints


def bit(r,h):
    a,b,c,d,g,*_=paints()
    return [disc('shank',r,0,41,c,bevel=.2),
            spin('tip',[(0,41),(r,41),(r,h-2),(0,h)],g if r<3 else b,32)]


@model
def keyless_old():
    return bit(4,99)


@model
def keyless_new():
    return bit(2.5,83)


@model
def keyless_bench():
    a,b,c,d,g,w,l=paints()
    p=[lamp(),box('top',(-630,-413,-30),(630,420,0),w,3),
       box('wall',(-1200,430,-700),(1200,445,1200),w),
       box('bin',(-244,-222,0),(-85,22,3),g,1),
       box('shelf',(-520,263,0),(520,410,15),c,2),
       box('meter',(-142,270,15),(112,406,158),w,4),
       box('screen',(-124,267,72),(18,270,140),b,1)]
    for s in (-1,1):
        p.extend([box('rim',(-164.5+s*77-2.5,-222,3),(-164.5+s*77+2.5,22,23),g,1),
                  box('rim',(-239,-100+s*119.5-2.5,3),(-90,-100+s*119.5+2.5,23),g,1)])
    for x in [-98,-44,10,64]:
        p.append(K.move(disc('dial',15,0,14,b,bevel=1),(.001*x,.27,.042),(90,0,0)))
    for z in [85,126]:
        p.append(K.move(disc('dial',15,0,14,d,bevel=1),(.067,.27,.001*z),(90,0,0)))
    return p


@model
def keyless_pack():
    a,b,c,d,g,w,l=paints()
    return [box('cells',(-10,-29,0),(22,29,86),b,2),
            box('neck',(-16,-18.8,0),(-10,18.8,86),b,.5),
            box('tongue',(-22,-25,0),(-16,25,5.8),a,.45),
            box('tongue',(-22,-25,21),(-16,25,86),a,.45),
            *[box('web',(-22,s*18-7,5.8),(-16,s*18+7,21),a,.44) for s in (-1,1)],
            box('label',(22,-22,20),(22.4,22,64),w,.2),
            box('stripe',(22.4,-22,48),(22.6,22,59),d),
            box('catch',(-10,-14,86),(9,14,90),d,1)]


@model
def keyless_rack():
    a,b,c,d,g,w,l=paints()
    p=[box('foot',(-32,-30,0),(32,30,5),l,2),
       spin('socket',[(2.85,5),(10,5),(10,37),(2.85,37)],b)]
    for x in (-22,22):
        p.append(K.move(spin('socket',[(5,5),(9,5),(9,37),(5,37)],b),(.001*x,0,0)))
    return p
