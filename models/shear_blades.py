"""Two removable blades, with a transverse T-head and a longitudinal key slot."""
from models import kit as K


@K.model
def split_shears(upper=False):
    s = 1 if upper else -1
    steel = K.material('steel',(.63,.67,.71),.26,.74)
    dark = K.material('edge',(.055,.058,.063),.44)
    red = K.material('grip',(.63,.055,.08),.44)
    outline=[(-.009,-.012),(.009,-.034),(.019,-.033),(.010,-.010),
             (.009,.008),(.0002,.095),(-.002,.097),(-.009,.023)]
    blade=K.extrude('blade',[(x*s,y) for x,y in outline[::s]],-.001,.001,steel,.0001)
    parts=[blade]
    if upper:
        K.cut(blade,K.extrude('slot',K.rounded_rect((-.00185,-.00335),(.00185,.00335),.00035),-.003,.003,dark))
    else:
        parts.extend([K.revolve('pin',[(0,.001),(.0016,.001),(.0016,.0036),(0,.0036)],steel,32),
                      K.box('head',(-.003,-.00155,.0036),(.003,.00155,.005),dark,.00013)])
    x=s*.023
    loop=K.extrude('loop',K.rounded_rect((x-.021,-.114),(x+.021,-.029),.020),-.006,.006,red,.0014)
    K.cut(loop,K.extrude('hole',K.rounded_rect((x-.013,-.105),(x+.013,-.039),.012),-.009,.009,dark))
    parts.append(loop)
    return parts
