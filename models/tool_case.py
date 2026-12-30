"""Small cantilever tool box, dimensions in mm."""
from models.computer_and_scales import box, lamp, model, K, disc


def paints():
    return [K.material('kit_'+n,c,.37,m) for n,c,m in [
        ('blue',(.16,.69,.9),0),('grip',(.12,.13,.14),0),('steel',(.78,.8,.84),.68),
        ('sun',(.99,.77,.08),0),('orange',(.99,.3,.06),0),('teal',(.05,.43,.28),0),
        ('table',(.87,.86,.82),0),('panel',(.06,.31,.55),0),('ruby',(.74,.08,.07),0)]]


def frost():
    return K.material('kit_translucent',(.88,.94,.98),.33,clear=.75)


def rim(x,y,z,h,t,c):
    return [p for s in (-1,1) for p in [
        box('side',(s*(x-t/2)-t/2,-y,z),(s*(x-t/2)+t/2,y,z+h),c,.45),
        box('end',(-x+t,s*(y-t/2)-t/2,z),(x-t,s*(y-t/2)+t/2,z+h),c,.45)]]


@model
def toolkit_base():
    b,k,m,y,*_=paints()
    p=[box('bin',(-69,-90,0),(69,90,3),b,1),*rim(69,90,3,20,4,b),
       box('shelf',(-69,-90,23),(69,90,26),frost()),*rim(69,90,26,23,4,frost())]
    for s in (-1,1):
        p.extend([box('link',(s*70-1,-21,6),(s*70+1,21,42),b,1),
                  box('handle',(s*18-6,-69,3),(s*18+6,0,17),y,2),
                  box('jaw',(s*5-4,0,4),(s*5+4,65,16),m,1)])
    return p+[disc('pin',15,3,15,m)]


@model
def toolkit_tray():
    c=frost()
    return [box('tray',(-69,-90,3),(69,90,6),c),*rim(69,90,6,20,4,c),
            *rim(63.8,84.8,0,3,2,c),box('partition',(-2.5,-86,6),(2.5,86,26),c,.6)]


@model
def toolkit_lid():
    b=paints()[0]
    return [box('cap',(-73,-94,6),(73,94,9),frost(),1),*rim(73,94,0,6,2.8,frost()),
            box('grip',(-6,-39,18),(6,39,29),b,2),
            *[box('post',(-6,s*35-4,9),(6,s*35+4,19),b,1) for s in (-1,1)]]


def ratchet(col):
    b,k,m,*_=paints()
    return [box('rubber',(-10,-79,0),(10,-8,20),k,3),
            box('inlay',(-6,-72,19),(6,-15,20.4),paints()[col],.6),
            box('neck',(-6,-8,5),(6,62,15),m,2),disc('head',16,0,18,m,0,63,1),
            disc('selector',12,18,2,k,0,63),disc('button',4,20,1,m,0,63)]


@model
def toolkit_red(): return ratchet(8)


@model
def toolkit_green(): return ratchet(5)


@model
def toolkit_black(): return ratchet(1)


@model
def toolkit_file():
    b,k,m,y,*_=paints()
    return [box('grip',(-8,-81,0),(8,-19,16),k,1.8),
            box('inlay',(-5,-77,15),(5,-26,16.5),y,1),
            box('guard',(-9,-23,0),(9,-19,17),y,1),
            box('blade',(-5,-19,5),(5,81,11),m,.7)]


@model
def toolkit_driver():
    b,k,m,y,o,*_=paints()
    return [box('grip',(-7,-40,0),(7,2,14),k,2),
            box('barrel',(-6,-67,1),(6,-40,13),o,1),
            box('butt',(-7,-72,0),(7,-67,14),k,1),
            box('nose',(-6,2,1),(6,8,13),o,1),
            box('shank',(-2,8,5),(2,72,9),m,.8)]


@model
def toolkit_bench():
    b,k,m,y,o,g,w,d,r=paints()
    p=[lamp(),box('desk',(-650,-420,-35),(650,420,0),w,3),
       box('wall',(-1300,425,-900),(1300,445,1300),w)]
    for x in range(-600,601,300):
        p.extend([box('panel',(x-135,421,0),(x+135,425,570),d),
                  K.move(disc('sun',59,0,1,y),(.001*x,.421,.22),(90,0,0))])
    return p
