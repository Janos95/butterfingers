"""Two halves of a paperboard box and a loose handset. Dimensions in mm."""
from models import kit as K
from models.kit import model


def carton(x, y, h, a, b, floor):
    m=K.material('roadster_paper',(.87,.86,.82),.62)
    def rect(u,v,w,d,l,t):
        return K.box('card',(u*.001,v*.001,l*.001),(w*.001,d*.001,t*.001),m)
    return [rect(-x,-y,x,y,0,floor),
            rect(-x,-y,x,-b,floor,h),rect(-x,b,x,y,floor,h),
            rect(-x,-b,-a,b,floor,h),rect(a,-b,x,b,floor,h)]


@model
def phone_cover():
    ink=K.material('roadster_ink',(.036,.041,.055),.5)
    art=K.material('roadster_art',(.12,.14,.19),.55)
    def print_area(x0,x1,c,r):
        return K.extrude('print',K.rounded_rect((x0,-.037),(x1,.037),r),-(.00004 if x0<0 else .00006),.00003,c)
    return carton(83,43,29,81.5,41.5,1.5)+[print_area(-.077,.077,ink,.009),print_area(.009,.077,art,.009)]


@model
def phone_tray():
    return carton(81,41,27.4,78,38.5,16)


@model
def handset():
    m=K.material('roadster_titanium',(.56,.61,.59),.33,.42)
    glass=K.material('roadster_lenses',(.018,.023,.026),.15,.35)
    return [K.extrude('body',K.rounded_rect((-.077,-.0375),(.077,.0375),.009),0,.008,m,.0007),
            K.box('camera',(.040,.0005,.008),(.074,.0345,.010),m,.0007),
            *[K.move(K.extrude('lens',K.circle(.0063,24),.010,.0114,glass),(x,y,0)) for x,y in
              ((.066,.009),(.066,.026),(.049,.0175))]]
