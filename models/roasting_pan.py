"""HD-EPIC P01-20240203-152323 (CC BY-NC 4.0). Kitchen rough models in mm."""
import numpy as np
from models import kit as K
from models.furniture import _dense
from models.kit import model


@model
def roasting_dish(length, width, h, wall, corner, flare):
    # Base, sloping outer wall, rolled edge and inner wall.
    loops = []
    for dr,z in [(-flare,0),(-flare+2,2),(0,h-3),(2,h-2),(2,h),
                 (-wall,h),(-wall,h-3),(2-flare-wall,2+wall),(-flare-wall,wall)]:
        x,y = length/2+dr,width/2+dr
        loops.append([(u*.001,v*.001,z*.001) for u,v in
                      K.rounded_rect((-x,-y),(x,y),corner+dr)])
    pan = K.loft('roaster',loops,K.material('nonstick',(.085,.063,.055),.42))
    return [pan]


@model
def pie(d,h):
    r=d/2
    profile = [(0,0),(.74*r,0),(.88*r,2),(.97*r,.22*h),(r,.48*h),
               (.98*r,.7*h),(.89*r,.9*h),(.74*r,h),(.5*r,h-1),(0,h-1)]
    pie = K.revolve('pie',np.array(profile)*.001,K.material('pastry',(.78,.39,.16)),32)
    K.paint(pie,K.material('mince',(.25,.065,.029)),lambda p,n:p.z > .00093*h)
    return [pie]


@model
def dinner_plate_round(d,h):
    r=d/2
    profile = [(0,0),(.61*r,0),(.75*r,2),(r,h-4),(r,h),(r-4,h),(.73*r,7),(.58*r,5),(0,5)]
    return [K.revolve('plate',np.array(profile)*.001,K.material('slate',(.037,.042,.058)),48)]


@model
def roasting_black_spoon(length,width,depth,thick,reach,rise):
    # Bowl origin on the underside at centre. The handle runs towards -X.
    black = K.material('nylon',(.022,.018,.019),.46)
    profile = [(0,0),(.2,0),(.4,.08),(.6,.25),(.78,.50),(.9,.76),(1,1)]
    outer = [(r,z*depth) for r,z in profile]
    inner = [(r*(1-2*thick/width),z*(depth-thick)+thick) for r,z in profile]
    bowl = K.revolve('bowl',[(r*width/2000,z/1000) for r,z in outer+inner[::-1]],black,36)
    for v in bowl.data.vertices:
        v.co.x *= length/width
    grip = K.box('grip', (-(reach+42)*.001,-.010,(rise-6)*.001),
                 (-(reach-42)*.001,.010,(rise+6)*.001),black,.003,2)
    _dense(grip,(-(reach+42)*.001,-.01,(rise-6)*.001),(-(reach-42)*.001,.01,(rise+6)*.001),.004)
    shaft = K.sweep('neck',np.array([(-reach+41,0,rise),(-reach+56,0,rise-2),
                                      (-length*.63,0,depth+9),(-length*.48,0,depth)])*.001,
                    K.rounded_rect((-.007,-.003),(.007,.003),.002,3),black,up=(0,1,0))
    return [bowl,shaft,grip]


@model
def roasting_worktop():
    slab = K.box('slab',(-.45,-.70,-.035),(1.2,.70,0),K.material('oak',(.43,.25,.14)),.002)
    _dense(slab,(-.45,-.70,-.035),(1.2,.70,0),.15)
    return [slab, K.box('light',(-.1,-.45,1.15),(.91,.30,1.16),K.material('light',(1,1,1),emit=12)),
            K.box('wall',(-.5,.695,-.8),(1.3,.73,1.7),K.material('wall',(.72,.72,.71)))]


@model
def pie_kitchen():
    from models.computer_and_scales import box,palette,disc
    p=roasting_worktop()
    black,steel,green,gold,white,red=palette()
    tile=K.material('cream_tile',(.75,.67,.54),.31)
    p.extend([box('backsplash',(x,326,z),(x+127,337,z+65),tile,1)
              for x in range(-350,1100,130) for z in range(0,475,68)])
    p.extend([box('board',(264,210,0),(735,306,10),gold,3),
              box('toaster',(293,221,10),(511,303,144),steel,15),
              box('slot',(320,241,140),(489,269,145),black,2),
              box('knife_block',(630,227,10),(717,294,131),gold,3),
              disc('jar',43,0,94,green,x=787,y=178,bevel=3),
              disc('lid',45,94,9,steel,x=787,y=178,bevel=2)])
    for x in [645,671,697]:
        p.append(box('grip',(x,247,126),(x+12,278,208),black,4))
    return p
