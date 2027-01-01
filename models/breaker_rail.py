"""Breaker rail. Dimensions in mm."""
from models import kit as K


@K.model
def breaker_bench(mat=True):
    wood, grey = K.material('breaker_oak', (.63, .39, .16), .6), K.material('breaker_mat', (.21, .22, .24), .8)
    return [K.box('bench', (-.470, -.330, -.045), (.470, .330, 0), grey if mat else wood, .002, 2),
            K.box('stand', (-.380, -.235, -.740), (.380, .235, -.045), grey)]


@K.model
def breaker_rack():
    """White slotted rack. Origin under centre; the two dovetail slots open vertically."""
    white = K.material('breaker_rack', (.91, .91, .90), .55)
    side = [(70, -32), (70, -8), (62, -11), (62, 11), (70, 8), (70, 32)]
    rail = K.extrude('rail', K.mm(side+[(-x, -y) for x, y in side]), 0, .030, white, .00025, 2)
    K.cut(rail, K.box('window', (-.037, -.013, -.001), (.037, .013, .031), white, .001, 2))
    for i in range(35):
        x = i*4-68
        K.join(rail, K.box('tooth', K.mm((x-1, -34, 0)), K.mm((x+1, -32, 30)), white, .00015, 2))
    return [rail]


@K.model
def rail_end():
    """Upright end plate; tongue faces -x, origin under middle of plate."""
    black = K.material('rail_end', (.055, .053, .052), .48)
    pts = [(2, -31), (2, 31), (-2, 31), (-2, 7.1), (-9.6, 9.95), (-9.6, -9.95), (-2, -7.1), (-2, -31)]
    return [K.extrude('plate', K.mm(pts), 0, .030, black, .00025, 2)]


@K.model
def din_rail():
    """35 x 7.5 mm top-hat profile, 1 mm steel fixed to board."""
    steel = K.material('breaker_steel', (.58, .65, .69), .31, .8)
    half = [(13.5, 0), (13.5, 6.5), (17.5, 6.5), (17.5, 7.5), (12.5, 7.5), (12.5, 1)]
    return [K.extrude('din', K.mm(half+[(-y, z) for y, z in reversed(half)]), -.085, .085, steel, .0001, 2, 'yzx')]


@K.model
def circuit_breaker():
    """Two-pole breaker: fixed hook on +y, sprung yellow foot sliding toward -y."""
    ivory, yellow = K.material('breaker_ivory', (.88, .89, .87), .48), K.material('breaker_yellow', (.96, .68, .06), .47)
    green, dark = K.material('breaker_green', (.04, .38, .19), .45), K.material('breaker_screw', (.13, .13, .14), .42, .6)
    outline = [(-41, 4.9), (-28, 4.9), (-28, 6.5), (18, 6.5), (18, 4.7), (15.7, 4.7), (15.7, 3), (18.6, 0),
               (23, 0), (41, 3.7), (41, 41), (22, 41), (22, 60), (-22, 60), (-22, 41), (-41, 41)]
    shell = K.extrude('shell', K.mm(outline), -.0175, .0175, ivory, .00025, 2, 'yzx')
    for x in (-8.75, 8.75):
        for y in (-32, 32):
            K.join(shell, K.tube('terminal', 0, .0035, 0, .0006, dark, 16, (x*.001, y*.001, .041)))
        K.join(shell, K.box('switch', K.mm((x-7, -4, 60)), K.mm((x+7, 4, 66)), green, .001, 2))
    foot_pts = [(-23.8, 0), (-18.6, 0), (-15.7, 4.1), (-15.7, 4.7), (-18, 4.7), (-18, 6.35), (-23.8, 6.35)]
    foot = K.extrude('foot', K.mm(foot_pts), -.015, .015, yellow, .00015, 2, 'yzx')
    for x in (-8.75, 8.75):
        K.join(foot, K.box('tab', K.mm((x-5, -49, .3)), K.mm((x+5, -23.8, 3.8)), yellow, .0005, 2))
    foot.name = 'foot'
    return [shell, foot], dict(foot=dict(joint='slide', axis=[0., -1., 0.], limits=[0., .004]))
