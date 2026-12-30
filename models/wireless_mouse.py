"""Wireless mouse, dimensions in millimetres."""
from math import sin, cos, pi
from models import kit as K
from models.kit import model


def mm(v):
    return tuple(x*.001 for x in v)


def block(n, a, b, mat, fillet=0):
    return K.box(n,mm(a),mm(b),mat,fillet*.001,2)


def shell(n, sections, mat):
    loops=[]
    for z,w,l,y0 in sections:
        def f(x):
            return abs(x)**.68*(1 if x>0 else -1)
        loops.append([mm((w*f(cos(i*pi/20)),l*f(sin(i*pi/20))+y0,z)) for i in range(40)])
    return K.loft(n,loops,mat)


def dark():
    return K.material('charcoal',(.035,.038,.045))


@model
def mouse_receiver():
    return [block('plug',(-6,-2.25,0),(6,2.25,12),K.material('steel',(.47,.48,.51),.4,.6),.09),
            block('head',(-7,-3.5,12),(7,3.5,17),dark(),.3)]


@model
def wireless_mouse():
    mat=dark()
    parts=[shell('base',[(0,26,47,0),(3,28,50,0),(6,29,51,0)],mat),
           block('front',(-20,25,6),(20,41,18),mat,1),
           block('rear',(-20,-41,6),(20,-25,18),mat,1),
           block('guide',(-17,33,18),(-12,36,22),mat),
           block('key',(12,-35,18),(17,-32,22),mat),
           K.move(K.revolve('AA',[(0,-.024),(.007,-.024),(.007,.024),(0,.024)],
                            K.material('cell',(.16,.20,.28)),28),(-.009,0,.013),(90,0,0))]
    for s in (-1,1):
        x=s*23
        parts.append(block(f'root{s}',(x-1,-4,6),(x+1,4,13),mat))
        y=3.2*s
        parts.append(block(f'slot{s}',(3,y-.65,6),(19,y+.65,18),mat))
        x=11+s*6.9
        parts.append(block(f'end{s}',(x-.55,-2.55,6),(x+.55,2.55,18),mat))
    return parts


@model
def mouse_cover():
    mat=dark()
    parts=[shell('top',[(6,29,51,0),(11,29,50,0),(15,25,43,-3),
                        (18,18,31,-6),(19,10,19,-8)],mat),
           block('stripe',(-1,13,17),(1,23,17.5),K.material('red',(.6,.02,.01)))]
    for s in (-1,1):
        x=s*26
        parts.append(block(f'wall{s}',(x-1.5,-16,0),(x+1.5,16,6),mat))
        # Lead-in on the skirt deflects the beam before the undercut passes.
        profile=[mm((s*x,z)) for x,z in [(24.42,0),(25.1,0),(25.1,1.5),(23.70,1.5),(23.70,1.0)]]
        parts.append(K.extrude(f'lip{s}',profile[::s],-.005,.005,mat,axes='xzy'))
        x=s*14.5
        y=-s*33.5+(.99 if s<0 else 0)
        for j in (-1,1):
            u=x+j*3.9
            parts.append(block(f'x{s}_{j}',(u-1,y-4,0),(u+1,y+4,6),mat))
            v=y+j*2.9
            parts.append(block(f'y{s}_{j}',(x-2.9,v-1,0),(x+2.9,v+1,6),mat))
    return parts
