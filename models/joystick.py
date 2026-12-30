"""Printed game controller. Dimensions in mm."""
from models import kit as K
from models.kit import model
from models.tipper_truck import b, m


def turned(n,x,y,p,c):
    return K.move(K.revolve(n,[m(a) for a in p],c,32),m((x,y,0)))


def casing(top):
    c=K.material('graphite',(.145,.15,.165),.37)
    low,high=(0,14) if top else (0,16)
    z=12 if top else 0
    lid=b('face',(-56,-28,z),(56,28,z+2),c)
    if top:
        K.cut(lid,turned('opening',-30,0,[(0,11),(16,11),(16,15),(0,15)],c))
    else:
        for x in range(-45,46,10):
            K.cut(lid,b('vent',(x-1.7,-16,-1),(x+1.7,16,3),c))
    a,h=(0,12) if top else (2,16)
    out=[lid,b('front',(-56,-28,a),(56,-26,h),c),
         b('rear left',(-56,26,a),(22.7,28,h),c),
         b('rear right',(29.3,26,a),(56,28,h),c),
         b('port',(22.7,26,3.3 if top else a),(29.3,28,h if top else 12.7),c)]
    for s in (-1,1):
        out.append(b('side'+str(s),(s*55-1,-26,a),(s*55+1,26,h),c))
        for t in (-1,1):
            x,y=s*50,t*22
            post=b(f'post{s}_{t}',(x-4,y-4,a),(x+4,y+4,h),c)
            r=1.35 if top else 1.85
            for obj in ([post] if top else [post,lid]):
                K.cut(obj,turned('bore',x,y,[(0,-1),(r,-1),(r,17),(0,17)],c))
            out.append(post)
    return out,c


@model
def joystick_top():
    out,c=casing(True)
    metal=K.material('nickel',(.74,.73,.69),.29)
    red=K.material('red',(.94,.12,.06))
    for s in (-1,1):
        out.extend([turned('trim'+str(s),6+10*s,15,[(0,3),(5,3),(5,16),(3,16),(3,24),(0,24)],metal),
                    turned('bezel'+str(s),38,11*s,[(0,3),(6,3),(6,16),(7,16),(7,18),(0,18)],c),
                    turned('key'+str(s),38,11*s,[(0,18),(4,18),(4,20),(3,21),(0,21)],red)])
    return out


@model
def joystick_base():
    out,c=casing(False)
    return out+[b('pcb',(-48,-17,3),(45,17,5),K.material('board',(.06,.28,.47))),
                b('gimbal',(-42,-12,5),(-18,12,15),c),
                turned('stick',-30,0,[(0,15),(8,15),(5,22),(4,23),(4,31),(10,32),
                                      (11,34),(11,36),(9,38),(0,37)],c)]
