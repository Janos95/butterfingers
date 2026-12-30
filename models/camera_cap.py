"""Handheld DSLR and front cap with two spring-loaded hooked slides."""
from models import kit as K


@K.model
def slr_front():
    body=K.material('body',(.065,.066,.072),.48)
    grip=K.material('focus',(.105,.106,.119),.56)
    trim=K.material('trim',(.57,.59,.63),.28,.6)
    lens=K.material('lens',(.045,.095,.14),.1,.5)
    return [K.box('shell',(-.061,-.038,-.144),(.068,.038,-.101),body,.007),
            K.box('grip',(.038,-.038,-.13),(.069,.032,-.082),grip,.006),
            K.box('prism',(-.022,.027,-.141),(.022,.054,-.095),body,.004),
            K.box('shoe',(-.011,.054,-.133),(.011,.056,-.111),trim),
            K.revolve('barrel',[(0,-.101),(.034,-.101),(.034,-.082),(.032,-.082),
                               (.032,-.024),(.033,-.023),(.033,0),(.029,0),(.029,-.002),
                               (.0305,-.002),(.0305,-.0048),(.028,-.0048),(.028,-.01),(0,-.01)],grip,64),
            K.revolve('band',[(.032,-.026),(.0325,-.026),(.0325,-.024),(.032,-.024)],trim),
            K.revolve('glass',[(0,-.01),(.025,-.01),(.025,-.009),(.012,-.007),(0,-.0068)],lens)]


@K.model
def pinch_cover():
    grey=K.material('plastic',(.115,.117,.127),.46)
    dark=K.material('tab',(.045,.044,.05),.51)
    top=K.revolve('disk',[(0,0),(.032,0),(.032,.006),(.023,.009),(0,.009)],grey)
    parts=[top]
    joints={}
    for s,name in [(-1,'near'),(1,'far')]:
        y0,y1=sorted([s*.020,s*.035])
        K.cut(top,K.box('cut',(-.014,y0,-.002),(.014,y1,.012),dark))
        # Hook clears the lip only with the tab depressed. Axis is radial.
        profile=[(.023,0),(.0265,0),(.0265,-.0041),(.0297,-.0041),(.0297,-.0025),
                 (.028,-.0025),(.028,.0002),(.032,.0002),(.032,.013),(.023,.013)]
        tab=K.extrude(name,[(s*y,z) for y,z in profile[::s]],-.0045,.0045,dark,.00012,axes='yzx')
        parts.append(tab)
        joints[name]=dict(joint='slide',axis=[0.,-float(s),0.],limits=[0.,.0028],q0=0.,
                          mass=.002,stiffness=450.,damping=.65,rest=0.)
    return parts,joints
