"""HD-EPIC kitchen detail. Millimetres in the turned profiles."""
from models import kit as K
from models.kit import model


def turned(name, profile, material, n=64):
    return K.revolve(name, [(r*.001,z*.001) for r,z in profile], material, n)


@model
def frother():
    dark = K.material('black enamel', (.065,.073,.083), .36)
    steel = K.material('brushed rim', (.72,.72,.72), .30,.8)
    return [turned('jug', [(0,13),(12.2,13),(12.2,0),(41,0),(44,3),(44,131),
                           (39.5,131),(39.5,41),(37,38),(0,38)],dark,80),
            turned('rim', [(39.5,131),(44,131)]+[(44,z) for z in range(135,161,4)]+
                   [(43,161),(40.5,161)]+[(39.5,z) for z in range(159,131,-4)],steel,80)]


@model
def power_base():
    dark = K.material('black ABS', (.080,.085,.09), .4)
    return [turned('foot', [(0,0),(51,0),(51,12),(48,16),(11.5,16),(11.5,26),(0,26)], dark)]


@model
def frother_lid():
    glass = K.material('clear cap', (.70,.68,.65), .2,clear=.88)
    black = K.material('seal', (.09,.09,.10), .55)
    return [turned('cover', [(0,7),(37,7),(37,0),(39.5,0),(39.5,7),(44,7),(44,10),(0,10)],glass),
            turned('button',[(0,10),(6,10),(6,18),(0,18)],black,24)]


@model
def milk_counter():
    wood = K.material('butcher block', (.59,.39,.24), .55)
    black = K.material('espresso', (.09,.09,.095), .4)
    metal = K.material('hob', (.48,.48,.49), .37,.65)
    return [K.box('counter',(-.52,-.34,-.04),(.56,.36,0),wood,.003),
            K.box('hob',(.113,-.285,0),(.556,.258,.013),metal,.004),
            K.box('brewer',(-.245,.094,0),(-.112,.346,.262),black,.015),
            K.box('drip tray',(-.242,.012,0),(-.115,.094,.035),metal,.005)]
