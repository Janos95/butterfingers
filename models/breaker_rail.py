"""Breaker rail. Dimensions below in mm."""
from models import kit as K
from models.kit import model


def block(name, lo, hi, mat, bevel=0):
    return K.box(name, [x*.001 for x in lo], [x*.001 for x in hi], mat, bevel*.001, 2)


def prism(name, points, a, b, mat, axes='xyz', bevel=0):
    return K.extrude(name, [(x*.001, y*.001) for x, y in points], a*.001, b*.001, mat, bevel*.001, 2, axes=axes)


@model
def breaker_bench(mat=True):
    wood = K.material('breaker_oak', (.63, .39, .16), .6)
    grey = K.material('breaker_mat', (.21, .22, .24), .8)
    return [block('bench', (-470, -330, -45), (470, 330, 0), grey if mat else wood, 2),
            block('stand', (-380, -235, -740), (380, 235, -45), grey)]


@model
def breaker_rack():
    """White slotted rack. Origin under centre. The two dovetail slots open vertically."""
    white = K.material('breaker_rack', (.91, .91, .90), .55)
    side = [(70,-32),(70,-8),(62,-11),(62,11),(70,8),(70,32)]
    rail = prism('rail', side+[(-x,-y) for x,y in side], 0, 30, white, bevel=.25)
    K.cut(rail, block('window', (-37,-13,-1),(37,13,31),white,1))
    for i in range(35):
        x = i*4-68
        K.join(rail, block('tooth', (x-1,-34,0),(x+1,-32,30),white,.15))
    return [rail]


@model
def rail_end():
    """Upright end plate. The tongue faces -x. Origin under the middle of the plate."""
    black = K.material('rail_end', (.055,.053,.052), .48)
    return [prism('plate', [(2,-31),(2,31),(-2,31),(-2,7.1),(-9.6,9.95),
                            (-9.6,-9.95),(-2,-7.1),(-2,-31)], 0, 30, black, bevel=.25)]


@model
def din_rail():
    """35 x 7.5 top hat profile, one mm steel fixed to the board."""
    steel = K.material('breaker_steel', (.58,.65,.69), .31,.8)
    half = [(13.5,0),(13.5,6.5),(17.5,6.5),(17.5,7.5),(12.5,7.5),(12.5,1)]
    return [prism('din', half+[(-y,z) for y,z in reversed(half)], -85,85,steel,'yzx',.1)]


@model
def circuit_breaker():
    """Two-pole breaker, fixed hook on +y, sprung yellow foot sliding toward -y."""
    ivory = K.material('breaker_ivory', (.88,.89,.87), .48)
    yellow = K.material('breaker_yellow', (.96,.68,.06), .47)
    green = K.material('breaker_green', (.04,.38,.19), .45)
    dark = K.material('breaker_screw', (.13,.13,.14), .42,.6)
    outline = [(-41,4.9),(-28,4.9),(-28,6.5),(18,6.5),(18,4.7),(15.7,4.7),
               (15.7,3),(18.6,0),(23,0),(41,3.7),(41,41),(22,41),(22,60),(-22,60),(-22,41),(-41,41)]
    shell = prism('shell',outline,-17.5,17.5,ivory,'yzx',.25)
    for x in (-8.75,8.75):
        for y in (-32,32):
            K.join(shell, K.move(K.revolve('terminal',[(0,0),(.0035,0),(.0035,.0006),(0,.0006)],dark,16),(x*.001,y*.001,.041)))
        K.join(shell, block('switch',(x-7,-4,60),(x+7,4,66),green,1))
    foot = prism('foot',[(-23.8,0),(-18.6,0),(-15.7,4.1),(-15.7,4.7),(-18,4.7),(-18,6.35),(-23.8,6.35)],-15,15,yellow,'yzx',.15)
    for x in (-8.75,8.75):
        K.join(foot,block('tab',(x-5,-49,.3),(x+5,-23.8,3.8),yellow,.5))
    foot.name='foot'
    return [shell,foot], dict(foot=dict(joint='slide',axis=[0.,-1.,0.],limits=[0.,.004]))
