"""Road roller, side to side X, front +Y, dimensions in mm."""
from models import kit as K
from models.kit import model
from models.microscope_stage import box, disc, rail


def paints():
    return K.material('ochre',(.98,.44,.012),.44), K.material('charcoal',(.042,.043,.052),.6)


@model
def roller_cab():
    yellow, dark = paints()
    outer = rail('shell',[(-23,0),(27,0),(17,39),(-23,39)],-25,25,yellow)
    K.cut(outer,box('socket',(-16.6,-16.6,-1),(16.6,16.6,7),dark))
    K.cut(outer,disc('bolt',0,-5,4,-1,40,dark))
    parts=[outer,box('rear',(-19,-23.3,10),(19,-23,33),dark)]
    for x in (-25.35,25):
        parts.append(rail('window',[(-17,8),(19,8),(12,34),(-17,34)],x,x+.35,dark))
    parts.append(rail('windshield',[(27-8*10/39,8),(27.4-8*10/39,8),
                                     (27.4-34*10/39,34),(27-34*10/39,34)],-21,21,dark))
    return parts


@model
def road_roller():
    yellow,dark=paints()
    body=box('engine',(-30,-29,37),(30,30,54),yellow)
    seat=box('deck',(-16,-16,54),(16,16,60),yellow)
    for ob in [body,seat]:
        K.cut(ob,disc('hole',0,-5,3,36,61,dark))
    parts=[body,seat,box('axles',(-18,-43,11),(18,65,37),yellow),
           box('tail',(-18,-46,17),(18,-43,35),dark)]
    for s in [-1,1]:
        x=s*27
        for y in [-27,34]:
            parts.append(K.move(disc('wheel',0,0,18,-8,8,dark),(x*.001,y*.001,.018),(0,90,0)))
            parts.append(K.move(disc('hub',0,0,11,-1,1,yellow),((x+s*9)*.001,y*.001,.018),(0,90,0)))
        parts.append(box('fork',(s*30-2,57,14),(s*30+2,83,26),yellow))
    parts.extend([box('bar',(-32,55,14),(32,60,26),yellow),
                  K.move(disc('drum',0,0,20,-28,28,yellow),(0,.081,.02),(0,90,0))])
    return parts
