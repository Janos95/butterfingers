"""Small bench voltage regulator. Dimensions in mm."""
import numpy as np
from models import kit as K



def bore(body,x,m,r=2.8):
    K.cut(body,K.move(K.extrude('drill',K.circle(.001*r,20),.100,.120,m),(x*.001,0,0)))


@K.model
def regulator_cover():
    red=K.material('roadster_enamel',(.62,.042,.052),.29)
    dark=K.material('roadster_strap',(.048,.039,.038),.52)
    brass=K.material('roadster_tab',(.24,.145,.09),.48,.55)
    top=K.box('roof', K.mm((-110,-72.5,109)), K.mm((110,72.5,110)), red)
    bore(top,-103,red)
    K.cut(top,K.box('slot', K.mm((104,-3,108)), K.mm((112,3,111)), red))
    parts=[top]
    for s in [-1,1]:
        wall=K.box('side', K.mm((-110,72*s-.5,0)), K.mm((110,72*s+.5,109)), red)
        for z in range(26,91,8):
            K.cut(wall,K.box('vent', K.mm((-73,72*s-2,z)), K.mm((-20,72*s+2,z+3)), red))
        parts.append(wall)
        parts.append(K.box('strap_end', K.mm((59*s-16,-12,110)), K.mm((59*s+16,12,114)), brass, .001))
        parts.append(K.move(K.extrude('stud',K.circle(.0035,16),.114,.115,dark),(.064*s,0,0)))
    outline=[(-54,113),(-47,113),(-34,126),(-21,130),(21,130),(34,126),(47,113),
             (54,113),(38,133),(23,138),(-23,138),(-38,133)]
    parts.append(K.extrude('handle',np.array(outline)*.001,-.010,.010,dark,axes='xzy'))
    return parts


@K.model
def regulator_base():
    red=K.material('roadster_bezel',(.53,.038,.048),.3)
    black=K.material('roadster_relay',(.03,.027,.025),.4)
    iron=K.material('roadster_core',(.22,.215,.2),.45,.45)
    copper=K.material('roadster_windings',(.38,.15,.065),.32,.6)
    ivory=K.material('roadster_dial',(.8,.79,.69),.4)
    parts=[K.box('bottom', K.mm((-112,-70.7,5)), K.mm((112,70.7,7)), iron),
           K.box('windings', K.mm((-60,-54,10)), K.mm((21,54,95)), copper, .006),
           K.box('transformer', K.mm((-48,-59,7)), K.mm((10,59,101)), iron, .002),
           K.box('board', K.mm((26,-57,15)), K.mm((81,57,19)), iron),
           K.box('meter', K.mm((113,-44,46)), K.mm((127,44,96)), black, .003),
           K.box('face', K.mm((127,-38,52)), K.mm((128,38,90)), ivory),
           K.box('switch', K.mm((113,-26,21)), K.mm((122,-6,39)), black, .002),
           K.box('terminal', K.mm((-123,-32,23)), K.mm((-111,32,55)), black, .002)]
    for s in [-1,1]:
        parts.append(K.box('flange', K.mm((-110,s*70-.7,7)), K.mm((110,s*70+.7,29)), iron))
        parts.append(K.box('end', K.mm((112*s-1.2,-73,4)), K.mm((112*s+1.2,73,116)), red))
        tab=K.box('tab', K.mm((103*s-8,-63,107)), K.mm((103*s+8,63,109)), red)
        bore(tab,-103 if s<0 else 107,red,2.)
        parts.append(tab)
        for v in [-1,1]:
            parts.append(K.box('foot', K.mm((89*s-10,52*v-8,0)), K.mm((89*s+10,52*v+8,5)), black, .001))
        parts.append(K.box('relay', K.mm((37,s*30-12,19)), K.mm((71,s*30+12,51)), black, .001))
    return parts
