"""SJun99, hanging_rubber_band_on_3_pillars. Adapted panel."""
from models import kit as K


@K.model
def mint_peg_frame():
    from models.room import lamps
    mint = K.material('mint', (.15,.93,.56))
    black = K.material('panel', (.09,.11,.11))
    parts = [K.box('wall',(-.130,0,0),(.130,.012,.094),black,.001,2),
             K.box('ground',(-2.,-2.,-.78),(2.,2.,-.73),K.material('ground',(.17,.17,.17))),
             K.box('floor',(-.130,-.231,0),(.130,0,.004),K.material('grey',(.38,.41,.4))),
             K.box('table',(-.38,-.345,-.034),(.38,.245,0),K.material('base',(.46,.49,.5)))]
    for i,(x,z) in enumerate([(-.050,.028),(-.022,.076),(.049,.064)]):
        post = K.revolve(f'post{i}',[(0,0),(.0075,0),(.0075,.038),(.012,.038),(.012,.046),(0,.046)],mint,40)
        parts.append(K.move(post,(x,0,z),(90,0,0)))
    return parts+lamps([(-.28,-.2),(.32,-.12),(.1,.34)],1.55)
