"""Unitree pine stool. The frame of a fitted leg has its origin at the shoulder."""
from models import kit as K
from models.kit import model


@model
def stool_seat():
    m = K.material('pine',(.68,.41,.19))
    seat = K.box('seat',(-.09,-.15,-.024),(.09,.15,0),m,.001)
    for x in [-.06,.06]:
        for y in [-.09,.09]:
            K.cut(seat,K.box('socket',(x-.00735,y-.0204,-.020),(x+.00735,y+.0204,.004),m))
    return [seat]


@model
def stool_leg():
    m = K.material('spruce',(.76,.49,.23))
    # Splayed member, end sawn level. Preserve grip samples on the broad faces.
    section = [(-.010,-.023),(.010,-.023),(.010,.023),(-.010,.023)]
    loops = [[(x+z*.135,y,z) for x,y in K.subdivide(section,.005)]
             for z in [0,.10,.19,*[.20+i*.005 for i in range(21)]]]
    leg = K.loft('leg',loops,m)
    K.cut(leg,K.box('mortise',(-.01,-.0064,.1376),(.05,.0064,.1624),m))
    foot = K.box('tenon',(-.007,-.020,-.018),(.007,.020,0),m)
    return [leg,foot]


@model
def stool_rail():
    m = K.material('fir',(.72,.43,.21))
    rail = K.box('rail',(-.09,-.006,-.012),(.09,.006,.012),m)
    return [rail]
