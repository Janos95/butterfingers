"""Sink and cabinet. Cabinet coordinates in metres, x into the cabinet."""
from models import kit as K
from models.kit import model
from math import pi


@model
def basin_sink():
    white = K.material('birch_enamel', (.87,.86,.82), .35)
    steel = K.material('birch_steel', (.56,.57,.55), .32, .82)
    dark = K.material('birch_black', (.025,.025,.024))
    parts, joints = [], {}

    def box(name, lo, hi, m=white):
        parts.append(K.box(name,lo,hi,m,.001,1))

    box('ceiling',(-2,-2,1.9),(.67,2,1.96))
    lamp = K.material('birch_panel', (1.,.98,.95), .5, emit=11.)
    for i,y in enumerate((-.68,.57,1.65)):
        box(f'panel{i}',(-1.26,y-.29,1.87),(-.12,y+.29,1.9),lamp)
    box('endwall',(-2,-2,-.91),(.63,-1.95,1.9))
    box('nearwall',(-2,1.95,-.91),(.63,2,1.9))
    box('rear',(-2,-1.95,-.91),(-1.96,1.95,1.9))
    box('floor',(-2,-2,-.96),(2,2,-.91),K.material('birch_tile',(.74,.66,.52)))
    box('wall',(.63,-2,-.91),(.67,2,1.9))
    box('left',(0,.986,-.89),(.619,1.91,-.036))
    box('right',(0,-.89,-.89),(.619,-.004,-.036))
    box('back',(.59,0,-.89),(.62,.984,-.036))
    box('floorboard',(.025,0,-.87),(.59,.984,-.82))
    box('lintel',(.025,0,-.105),(.076,.984,-.036))
    box('top',(-.021,-.89,-.035),(.628,1.91,-.003))
    K.cut(parts[-1],K.box('hole',(.084,.102,-.05),(.493,.884,.01),white,.012))
    bowl = K.box('basin',(.08,.098,-.233),(.497,.888,-.001),steel,.016)
    K.cut(bowl,K.box('inside',(.086,.104,-.227),(.491,.882,.03),steel,.015))
    parts.append(bowl)
    box('pipe',(.32,.45,-.72),(.36,.49,-.233))
    box('tap',(.53,.48,-.003),(.562,.51,.193),steel)
    box('spout',(.345,.48,.193),(.562,.51,.222),steel)
    box('soap',(.578,.2,.24),(.629,.36,.44),dark)
    box('sponge',(.533,.119,-.003),(.587,.172,.084),K.material('birch_blue',(.04,.15,.62)))
    box('upper',(.32,.9,.48),(.627,1.9,1.24))
    box('rack',(.11,.92,-.003),(.47,1.55,.011))
    box('tray',(.11,.92,.011),(.118,1.55,.11))
    for i in range(9):
        y = .92+i*.075
        box(f'wire{i}',(.118,y,.011),(.47,y+.004,.089),steel)
    parts.append(K.move(K.revolve('jug',[(0,0),(.084,0),(.096,.035),(.096,.102),(.078,.14),(.053,.15),(0,.15)],steel),(.45,-.14,-.003)))
    box('lid',(.395,-.19,.147),(.505,-.09,.179),dark)

    for name, side, y0, y in [('right',1,0,.438), ('left',-1,.982,.544)]:
        lo,hi = sorted((y0,y0+side*.489))
        door = K.box(name+'_leaf',(0,lo,-.854),(.019,hi,-.043),white,.001)
        for z in (-.33,-.094):
            door = K.join(door,K.box('post',(-.036,y-.007,z),(.001,y+.007,z+.011),steel))
        outline = [(-.044,-.33),(-.032,-.33),(-.032,-.083),(-.044,-.083)]
        bar = K.extrude('bar',K.subdivide(outline,.005),y-.007,y+.007,steel,axes='xzy')
        door = K.join(door,bar)
        door.name = name+'_door'
        parts.append(door)
        joints[door.name] = dict(joint='hinge',origin=[0,y0,0],axis=[0,0,side],limits=[0.,pi/2],q0=0.)
    return parts,joints
