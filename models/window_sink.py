"""Window over the white double sink, TRI Jan 9."""
from math import cos, radians, sin

from models import kit as K
from models.doors import hinged
from models.lab_tableware import cut_up
from models.kitchen_island import gather


@K.model
def window_sink():
    """Origin on the deck under the tap. Wall behind at +x, drying rack at -y."""
    white = K.material('china', (.92,.92,.89), .24)
    tile = K.material('tile', (.74,.70,.64), .38)
    dark = K.material('rubber', (.04,.04,.05), .46)
    steel = K.material('rack', (.42,.43,.45), .31, .79)
    chrome = K.material('tap', (.78,.78,.77), .16, .94)
    light = K.material('day', (.88,.94,1.), emit=3.)
    parts = []

    def box(name, lo, hi, m=tile, b=.002):
        parts.append(K.box(name, lo, hi, m, b, 2))

    box('floor', (-2,-2,-.934), (.4,2,-.884), tile)
    box('cabinet', (-.534,-1.35,-.883), (.071,1.30,-.242))
    box('wall', (.078,-1.4,-.883), (.185,1.35,.044))
    box('sill', (.078,-1.4,.044), (.30,1.35,.057), white)
    box('pane', (.296,-.68,.058), (.316,.59,1.30), light)
    for i, (a,b) in enumerate([(-1.4,-.68),(.59,1.35)]):
        box('wall_side'+str(i), (.078,a,.057), (.314,b,1.31))
    for i,y in enumerate([-.67,-.05,.58]):
        box('frame'+str(i), (.269,y-.012,.057), (.295,y+.012,1.30), white)
    box('light', (-.9,-.6,1.29), (-.31,.4,1.31), K.material('ceiling',(1,.99,.94),emit=10.))
    for i,(a,b) in enumerate([(-1.35,-.25),(.554,1.30)]):
        box('counter'+str(i), (-.557,a,-.242), (.077,b,-.004))
    box('back', (-.046,-.25,-.24), (.077,.554,0), white)
    box('lip', (-.556,-.25,-.24), (-.515,.554,0), white)
    for i,y in enumerate([-.049,.353]):
        def ring(d,z):
            return [(x,v,z) for x,v in K.rounded_rect((-.515+d,y-.201+d),
                (-.046-d,y+.201-d),.049,7)]
        parts.append(K.loft('basin'+str(i), [ring(d,z) for d,z in (
            (0,-.24),(0,-.006),(.005,0),(.018,0),(.028,-.009),
            (.033,-.182),(.046,-.203),(.062,-.211))], white))
        parts.append(K.move(K.revolve('drain'+str(i),[(0,0),(.045,0),(.045,.002),
            (.034,.002),(.032,.001),(0,.001)],steel,32),(-.201,y,-.211)))
    box('tray',(-.481,-.67,-.004),(-.03,-.252,.023),steel,.01)
    for i in range(10):
        y=-.645+.041*i
        wire=K.smooth([(-.461,y,.103),(-.451,y,.04),(-.412,y,.028),
                       (-.086,y,.028),(-.047,y,.043),(-.039,y,.109)],4)
        parts.append(K.sweep('wire'+str(i),wire,K.circle(.003,8),steel,up=(0,1,0)))
    for i,x in enumerate([-.461,-.039]):
        box('rail'+str(i),(x-.003,-.66,.102),(x+.003,-.267,.108),steel)
    box('coffee',(-.306,.67,-.003),(.022,.927,.361),dark,.036)
    parts.append(K.extrude('plate',K.rounded_rect((-.028,-.122),(.028,.122),.027),0,.007,chrome,.002))
    parts.append(K.revolve('body',[(0,.007),(.026,.007),(.024,.014),
        (.021,.077),(.025,.085),(.019,.094),(0,.094)],chrome,36))
    neck=K.smooth([(-.012,0,.048),(-.116,0,.102),(-.206,0,.145),
                   (-.234,0,.143),(-.235,0,.117)],6)
    parts.append(K.sweep('neck',neck,K.circle(.013,18),chrome,up=(0,1,0)))
    parts.append(K.move(K.revolve('filter',[(0,0),(.019,0),(.020,.016),
        (.015,.019),(.014,.034),(0,.034)],chrome,24),(-.235,0,.105)))
    hub=K.revolve('head',[(0,0),(.026,0),(.027,.011),(.024,.023),(0,.027)],chrome,36)
    # The wrist sees through the loop at 55, 70 and 85. A thin rim at the
    # outer end is where the single pad presses, with the finger over the hole.
    shaft=K.extrude('loop', K.rounded_rect((-.136,-.019),(-.003,.019),.018),
                    -.004,.004,chrome,.0015,2)
    K.cut(shaft,K.extrude('opening', K.rounded_rect((-.119,-.015),(-.036,.015),.014),
                          -.010,.010,chrome))
    K.move(shaft,(0,0,.005),(0,22,0))
    lever=gather([hub,shaft],'lever')
    K.move(lever,rot=(0,0,-34))
    a=radians(34)
    return cut_up(parts)+[lever], dict(lever=hinged(lever,(0,0,.095),
        (0.,radians(18)),radians(18),(sin(a),cos(a),0.)))


@K.model
def window_spout():
    """Same sink later on Jan 9. The lever stays down, the spout pivots."""
    parts, _ = window_sink()
    coffee = next(p for p in parts if p.name == 'coffee')
    K.move(coffee, (0,.069,0))
    fixed = [p for p in parts if p.name not in ('neck','filter')]
    spout = gather([p for p in parts if p.name in ('neck','filter')], 'spout')
    return fixed+[spout], dict(
        spout=hinged(spout,(0,0,0),(-radians(90),radians(90)),0.,(0,0,-1)))
