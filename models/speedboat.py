"""Toy speedboat. Coordinates in mm."""
import numpy as np
from models import kit as K



def outline(inset):
    x=[-106,-91,-67,-43,-11,35,94,94,35,-11,-43,-67,-91]
    y=[0,-11,-23,-30,-35,-36,-36,36,36,35,30,23,11]
    p=np.column_stack([x,y]).astype(float)
    v=np.roll(p,-1,axis=0)-p
    normals=np.column_stack([-v[:,1],v[:,0]])/np.linalg.norm(v,axis=1)[:,None]
    bisect=normals+np.roll(normals,1,axis=0)
    return (p+inset*bisect/(bisect*normals).sum(axis=1)[:,None])*.001


def shell(n,m,side,low,high):
    return K.extrude(n,outline(side),low*.001,high*.001,m)


def cylinder(n,r,lo,hi,x,y,m):
    return K.move(K.extrude(n,K.circle(.001*r,24),lo*.001,hi*.001,m),(.001*x,.001*y,0))


def bosses(parts,m,lo,hi):
    for x,y in [(-88,0),(64,-28),(64,28)]:
        boss=cylinder('boss',3.6,lo,hi,x,y,m)
        K.cut(boss,cylinder('thread',1.45,lo-1,hi+1,x,y,m))
        parts.append(boss)


@K.model
def racer_hull():
    white=K.material('roadster_hull',(.82,.84,.89),.32)
    red=K.material('roadster_motor',(.52,.015,.027),.35)
    silver=K.material('roadster_AA',(.51,.52,.56),.28,.62)
    dark=K.material('roadster_ends',(.026,.032,.045),.36)
    hull=shell('hull',white,0,12,40)
    K.cut(hull,shell('inside',white,1.6,14,42))
    parts=[hull,K.box('keel', K.mm((-72,-7,0)), K.mm((57,7,13)), white, .002),
           cylinder('drive',21,0,13,57,0,white),
           K.box('cradle', K.mm((-29,-17,14)), K.mm((29,17,22)), white),
           cylinder('motor',10,14,28,44,0,silver),
           cylinder('motor_end',9,28,31,44,0,red)]
    for s in [-1,1]:
        parts.append(K.box('terminal', K.mm((s*27-1,-17,20)), K.mm((s*27+1,17,36)), white))
        cell=K.extrude('battery',K.circle(.0072,24),-.025,.025,silver)
        parts.append(K.move(cell,(0,s*.0076,.0292),(0,90,0)))
        parts.append(K.move(K.extrude('sleeve',K.circle(.0073,24),-.025,-.019,dark),(0,s*.0076,.0292),(0,s*90,0)))
    bosses(parts,white,14,40)
    return parts


@K.model
def racer_deck():
    white=K.material('roadster_deck',(.88,.89,.94),.28)
    lime=K.material('roadster_lime',(.37,.76,.011),.24)
    black=K.material('roadster_cockpit',(.012,.016,.029),.25)
    deck=shell('deck',white,0,0,3)
    for x,y in [(-88,0),(64,-28),(64,28)]:
        K.cut(deck,cylinder('through',1.9,-2,6,x,y,white))
    lip=shell('lip',white,2.25,-3.4,0)
    K.cut(lip,shell('recess',white,3.4,-5,1))
    parts=[deck,lip,K.box('cockpit', K.mm((-38,-19,3)), K.mm((79,19,22)), black, .004),
           K.box('windshield', K.mm((-38,-18,17)), K.mm((-6,18,30)), black, .005),
           K.box('switch', K.mm((73,-5,-6)), K.mm((84,5,0)), black, .001)]
    parts.append(K.extrude('nose',np.array([[-82,0],[-55,-20],[-39,-23],[-39,23],[-55,20]])*.001,.003,.0035,lime))
    for s in [-1,1]:
        parts.append(K.box('guide', K.mm((-25,16.5*s-.65,-7)), K.mm((25,16.5*s+.65,0)), white))
        parts.append(K.box('stripe', K.mm((-23,26*s-2,3)), K.mm((47,26*s+2,3.5)), lime))
    return parts
