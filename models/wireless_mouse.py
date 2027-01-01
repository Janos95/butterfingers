"""Wireless mouse, dimensions in millimetres."""
from math import sin, cos, pi
from models import kit as K




def shell(n, sections, mat):
    loops=[]
    for z,w,l,y0 in sections:
        def f(x):
            return abs(x)**.68*(1 if x>0 else -1)
        loops.append([K.mm((w*f(cos(i*pi/20)),l*f(sin(i*pi/20))+y0,z)) for i in range(40)])
    return K.loft(n,loops,mat)


def dark():
    return K.material('charcoal',(.035,.038,.045))


@K.model
def mouse_receiver():
    return [K.box('plug', K.mm((-6,-2.25,0)), K.mm((6,2.25,12)), K.material('steel',(.47,.48,.51),.4,.6), 9e-05, 2),
            K.box('head', K.mm((-7,-3.5,12)), K.mm((7,3.5,17)), dark(), .0003, 2)]


@K.model
def wireless_mouse():
    mat=dark()
    parts=[shell('base',[(0,26,47,0),(3,28,50,0),(6,29,51,0)],mat),
           K.box('front', K.mm((-20,25,6)), K.mm((20,41,18)), mat, .001, 2),
           K.box('rear', K.mm((-20,-41,6)), K.mm((20,-25,18)), mat, .001, 2),
           K.box('guide', K.mm((-17,33,18)), K.mm((-12,36,22)), mat),
           K.box('key', K.mm((12,-35,18)), K.mm((17,-32,22)), mat),
           K.move(K.revolve('AA',[(0,-.024),(.007,-.024),(.007,.024),(0,.024)],
                            K.material('cell',(.16,.20,.28)),28),(-.009,0,.013),(90,0,0))]
    for s in (-1,1):
        x=s*23
        parts.append(K.box(f'root{s}', K.mm((x-1,-4,6)), K.mm((x+1,4,13)), mat))
        y=3.2*s
        parts.append(K.box(f'slot{s}', K.mm((3,y-.65,6)), K.mm((19,y+.65,18)), mat))
        x=11+s*6.9
        parts.append(K.box(f'end{s}', K.mm((x-.55,-2.55,6)), K.mm((x+.55,2.55,18)), mat))
    return parts


@K.model
def mouse_cover():
    mat=dark()
    parts=[shell('top',[(6,29,51,0),(11,29,50,0),(15,25,43,-3),
                        (18,18,31,-6),(19,10,19,-8)],mat),
           K.box('stripe', K.mm((-1,13,17)), K.mm((1,23,17.5)), K.material('red',(.6,.02,.01)))]
    for s in (-1,1):
        x=s*26
        parts.append(K.box(f'wall{s}', K.mm((x-1.5,-16,0)), K.mm((x+1.5,16,6)), mat))
        # Lead-in on the skirt deflects the beam before the undercut passes.
        profile=[K.mm((s*x,z)) for x,z in [(24.42,0),(25.1,0),(25.1,1.5),(23.70,1.5),(23.70,1.0)]]
        parts.append(K.extrude(f'lip{s}',profile[::s],-.005,.005,mat,axes='xzy'))
        x=s*14.5
        y=-s*33.5+(.99 if s<0 else 0)
        for j in (-1,1):
            u=x+j*3.9
            parts.append(K.box(f'x{s}_{j}', K.mm((u-1,y-4,0)), K.mm((u+1,y+4,6)), mat))
            v=y+j*2.9
            parts.append(K.box(f'y{s}_{j}', K.mm((x-2.9,v-1,0)), K.mm((x+2.9,v+1,6)), mat))
    return parts
