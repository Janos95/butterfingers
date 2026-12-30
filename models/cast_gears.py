"""IMPACT bevel drive, rough millimetre dimensions. CC BY-NC-SA 4.0."""
from models.wire_rail import K, box, m, model


def turn(name, section, mat, y=0, z=0):
    return K.move(K.revolve(name, list(map(m,section)), mat, 48), m((0,y,z)), (0,90,0))


@model
def cast_gear_case():
    iron = K.material('casting',(.048,.053,.06),.39,.52)
    cup = K.revolve('case',list(map(m,[(0,0),(36,0),(36,58),(31,58),(31,10),(0,10)])),iron)
    K.cut(cup,turn('port',[(0,24),(9,24),(9,39),(0,39)],iron,z=36))
    return [cup,turn('bearing',[(6.05,29),(11,29),(11,61),(6.05,61)],iron,z=36),
            ]


@model
def bevel_gear():
    steel=K.material('blued steel',(.08,.09,.11),.29,.67)
    wheel=turn('pinion',[(4.15,-6),(6,-6),(8,-2),(9,-2),(9,6),(4.15,6)],steel)
    teeth=[K.move(box('tooth'+str(i),(-6,-.71,5.6),(-2,.71,6.65),steel),
                  m((2.38,0,3.15)),(0,-25,0)) for i in range(12)]
    return [wheel]+[K.move(t,rot=(i*30,0,0)) for i,t in enumerate(teeth)]


@model
def fan_armature():
    steel=K.material('shaft',(.44,.45,.46),.31,.73)
    white=K.material('nylon',(.89,.88,.81))
    return [turn('spindle',[(0,-11),(4,-11),(4,6),(6,6),(6,160),(0,160)],steel),
            turn('fan',[(6,61),(25,61),(25,64),(12,64),(12,72),(6,72)],white),
            turn('motor',[(6,72),(16,72),(16,139),(10,139),(10,151),(6,151)],K.material('windings',(.27,.105,.047),.4,.52)),
            *[K.move(box('fin'+str(i),(64,-.7,12),(71,.7,25),white),rot=(i*30,0,0)) for i in range(12)]]
