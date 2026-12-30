"""Double sink and high tap, EgoHome 5f7119776636_001."""
from models import kit as K
from models.kit import model
from models.breaker_rail import block


@model
def tap_sink():
    pale=K.material('breaker_stone',(.92,.88,.82),.56)
    black=K.material('breaker_basin',(.09,.085,.088),.45)
    charcoal=K.material('breaker_tap',(.13,.13,.15),.3,.6)
    parts=[block('ledge',(-650,-67,-33),(650,215,0),pale),
           block('divider',(-14,-477,-180),(14,-67,0),pale),
           block('bowls',(-400,-477,-200),(400,-67,-180),black),
           block('edge',(-650,-565,-180),(650,-477,0),pale)]
    for x in (-650,400):
        parts.append(block('side',(x,-477,-180),(x+250,-67,0),pale))
    for x in (-400,396):
        parts.append(block('wall',(x,-477,-180),(x+4,-67,0),black))
    parts+= [block('back',(-400,-71,-180),(400,-67,-33),black),
             block('front',(-400,-477,-180),(400,-473,-1),black)]
    parts.append(K.revolve('post',[(0,0),(.021,0),(.021,.003),(.020,.004),(.020,.024),(.020,.05),
                                   (.020,.098),(.018,.145),(.015,.16),(0,.16)],charcoal,40))
    parts.append(K.move(K.revolve('tap',[(0,0),(.016,0),(.016,.05),(0,.05)],charcoal,20),(0,0,.098),(0,90,0)))
    parts.append(block('lever',(44,-6,94),(52,6,187),charcoal,2))
    line=K.smooth([(0,0,.154),(0,0,.29),(0,-.035,.37),(0,-.14,.39),(0,-.21,.34),(0,-.21,.25)],8)
    parts.append(K.sweep('spout',line,K.circle(.012,16),charcoal,(1,0,0)))
    parts.append(K.move(K.revolve('nozzle',[(0,0),(.022,0),(.022,.085),(0,.085)],charcoal,24),(0,-.21,.20)))
    return parts
