"""EgoForce wooden shapes with side pins. Distances here in mm."""
from math import radians, sin, cos
from models import kit as K

COLOURS = [(0.045,.43,.24), (.98,.82,.045), (.085,.14,.72), (.84,.055,.1)]


@K.model
def key_piece(kind, colour):
    paint = K.material('lacquer', COLOURS[colour], .32)
    if kind == 1:
        outline = K.circle(19, 28)
    elif kind == 2:
        outline = [(-22,-14),(22,-14),(22,14),(-22,14)]
    elif kind == 3:
        outline = [(-13,-21.1),(-12,-21.7),(22.5,-2),(22.5,2),(-12,21.7),(-13,21.1)]
    else:
        outline = [(-19,-19),(19,-19),(19,19),(-19,19)]
    tile = K.extrude('tile', [(x*.001,y*.001) for x,y in outline], 0,.0084,paint,.0005,1)
    K.cut(tile, K.extrude('eye', K.circle(.00672,20), -.001,.0095,paint))
    for k in range(kind):
        a = (45 if kind == 4 else 0)+360*k/kind
        tool = K.box('slot',(.0048,-.00265,-.001),(.0129,.00265,.0095),paint)
        K.cut(tile, K.move(tool,rot=(0,0,a)))
    return [tile]


@K.model
def wooden_keys_key_board():
    from sims.wooden_keys.wooden_keys import POSTS
    wood = K.material('maple', (.83,.605,.36), .48)
    pin = K.material('beech', (.61,.37,.175), .47)
    board = [K.box('base',(-.056,-.056,0),(.056,.056,.010),wood,.002,3)]
    for j, (x,y,levels) in enumerate(POSTS):
        post = K.extrude(f'post_{j}', K.circle(.0055,20),.010,.086,wood,.0005,1)
        board.append(K.move(post,(x,y,0)))
        for i,(height,angle) in enumerate(levels):
            a = radians(angle)
            peg = K.extrude(f'peg_{j}_{i}',K.circle(.00175,10),.0049,.0115,pin,.0002,1)
            K.move(peg,rot=(0,90,0))
            board.append(K.move(peg,(x,y,.010+height*.001),(0,0,angle)))
    return board


@K.model
def key_table():
    from models.room import lamps
    desk = K.material('oak',(.57,.405,.26))
    wall = K.material('wall',(.8,.83,.84))
    return [K.box('top',(.095,-.60,-.03),(.92,.60,0),desk),
            K.box('wall',(-1,.65,-.72),(2,.68,1.5),wall),
            K.box('ground',(-1,-2,-.75),(2,2,-.73),wall),
            *lamps([(.26,-.32),(.6,.15)],1.55)]
