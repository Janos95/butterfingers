"""Single-tier shoe rack and assembly bench. Dimensions in mm."""
from models.computer_and_scales import K, box, disc, lamp, model
from models.mixer_axles import spin


def palette():
    return [K.material('shoe_'+n,c,.36,m) for n,c,m in [
        ('black',(.12,.135,.16),0),('steel',(.73,.76,.79),.59),('foot',(.21,.22,.245),0),
        ('birch',(.76,.51,.32),0),('white',(.9,.89,.86),0),('mint',(.64,.78,.69),0)]]


@model
def shoe_rail():
    m=palette()[1]
    profile=[(5.8,-175),(6.24,-175),(6.5,-174.6),(6.5,174.6),(6.24,175),(5.8,175)]
    return [K.move(spin('steel',profile,m,24),(0,0,0),(0,90,0))]


@model
def shoe_side():
    b,m,f,*_=palette()
    profile=[(0,-19),(13,-19),(13,18),(12,19),(8.4,19),(6.66,15.7),(6.66,-16),(0,-16)]
    p=[]
    for y in (-108,-36,36,108):
        p.append(K.move(spin('socket',profile,b,24),(0,y*.001,.106),(0,90,0)))
    for y in (-72,0,72):
        p.append(box('bridge',(-19,y-24,94),(19,y+24,118),b,1))
    for y in (-133,133):
        p.extend([box('elbow',(-19,y-13,92),(19,y+13,119),b,2),
                  disc('leg',6.5,5,87,m,0,y),disc('cuff',10,79,13,b,0,y,.6),
                  disc('foot',9,0,7,f,0,y,.6)])
    return p


@model
def shoe_worktop():
    b,m,f,w,c,a=palette()
    p=[lamp(),box('top',(-438,-490,-31),(438,490,0),c,3),
       box('return',(-850,490,-40),(850,720,0),w,2),
       box('back',(-1200,720,-800),(1200,745,1300),a)]
    for y in (-261,-187,187,261):
        for x in (-73,197):
            p.append(box('rest',(x-11,y-15,0),(x+11,y+15,12),w,.6))
            for s in (-1,1):
                p.append(box('stop',(x-11,y+s*10-3.2,12),(x+11,y+s*10+3.2,19),w,.4))
    for x in (-360,0,360):
        p.extend([box('drawer',(x-176,535,0),(x+176,716,152),w,3),
                  box('front',(x-163,527,10),(x+163,535,141),c,1),
                  box('pull',(x-36,516,85),(x+36,527,96),b,1)])
    return p
