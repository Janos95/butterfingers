"""Microscope and accessories. Local dimensions in millimetres."""
from models import kit as K
from models.kit import model


def box(name, a, b, mat):
    return K.box(name, [v*.001 for v in a], [v*.001 for v in b], mat)


def disc(name, x, y, r, a, b, mat):
    profile = [(0, a), (r, a), (r, (a+b)/2), (r, b), (0, b)]
    return K.move(K.revolve(name, [(u*.001, v*.001) for u,v in profile], mat, 48),
                  (x*.001, y*.001, 0))


def rail(name, profile, a, b, mat):
    return K.extrude(name, [(x*.001, z*.001) for x,z in profile], a*.001, b*.001, mat, axes='xzy')


def metals():
    return (K.material('satin', (.58,.59,.56), .39,.65),
            K.material('bronze', (.44,.18,.095), .43,.55),
            K.material('gunmetal', (.12,.13,.14), .4,.65))


@model
def microscope_carousel():
    alu, bronze, dark = metals()
    parts = [disc('plate',0,0,25,6,15,alu)]
    for s in [-1,1]:
        parts.append(rail('shoe', [(s*x,z) for x,z in [(7.15,0),(16,0),(16,6),(10.15,6)]], -12,12,bronze))
    for x,y in [(0,0),(0,16),(0,-16),(14,0),(-14,0)]:
        parts.extend([disc('post',x,y,2,15,18,dark),disc('stub',x,y,6,18,20,alu)])
    return parts


@model
def microscope_stage():
    alu, bronze, dark = metals()
    enamel = K.material('enamel', (.85,.83,.76), .6)
    return [
        box('base',(-58,-129,0),(59,98,19),alu),
        box('slide',(-47,-86,19),(47,57,40),dark),
        box('motor',(-39,-85,40),(39,33,85),alu),
        box('tilt',(-24,-34,85),(24,27,136),bronze),
        disc('turntable',0,0,29,136,146,dark),
        disc('bed',0,0,25,146,150,alu),
        rail('key',[(-7,150),(7,150),(9.9,155.8),(-9.9,155.8)],-8,12,dark),
        box('stop',(-14,12,150),(14,16,155),bronze),
        box('door',(-145,-153,0),(145,-129,305),enamel),
        box('left',(-250,98,0),(-119,375,390),enamel),
        box('right',(119,98,0),(250,375,390),enamel),
        box('lintel',(-119,98,298),(119,375,390),enamel),
        box('sill',(-119,98,0),(119,375,10),enamel),
        box('back',(-119,365,10),(119,375,298),dark),
    ]
