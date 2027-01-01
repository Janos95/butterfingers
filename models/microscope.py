"""Bench microscope, with two 45 degree ocular tubes."""
from models import kit as K



@K.model
def microscope():
    white=K.material('enamel',(.90,.86,.76),.45)
    black=K.material('barrel',(.095,.09,.086),.4)
    silver=K.material('post',(.65,.63,.58),.25,.75)
    parts=[K.box('foot',(-.11,-.114,0),(.11,.16,.023),white,.009),
           K.move(K.revolve('post', K.mm([(0,0),(14,0),(14,321),(0,321)]), silver, 64), (0,.124,.023)),
           K.box('arm',(-.04,.025,.195),(.04,.15,.25),white,.01),
           K.move(K.revolve('objective', K.mm([(0,135),(32,135),(32,160),(46,160),(46,249),(0,249)]), white, 64),(0,.046,0)),
           K.move(K.revolve('focus', K.mm([(0,-91),(22,-91),(22,-64),(14,-64),(14,64),(22,64),(22,91),(0,91)]), black, 64), (0,.12,.22),(0,90,0)),
           K.move(K.revolve('nose', K.mm([(0,112),(28,112),(28,139),(0,139)]), black, 64),(0,.046,0)),
           K.move(K.revolve('head', K.mm([(0,-128),(43,-128),(58,-92),(58,-49),(0,-49)]), white, 64), (0,0,.337),(45,0,0))]
    for i,x in enumerate([-.032,.032]):
        tube=K.revolve(f'tube{i}', K.mm([(0,-51),(21,-51),(21,-17),(23,-17),(23,0),(15.16,0),(15.16,-46),(0,-46)]), black, 96)
        parts.append(K.move(tube,(x,0,.337),(45,0,0)))
    return parts


@K.model
def eyepiece():
    black=K.material('black anodized',(.1,.105,.11),.38,.55)
    glass=K.material('coated optic',(.09,.16,.18),.15,.65)
    body=K.revolve('ocular', K.mm([(0,0),(14,0),(15,1),(15,28),(19,28)]+[(19,z) for z in range(31,56,3)]+
              [(18,57),(13,57),(13,55),(0,55)]), black, 80)
    return [body,K.revolve('lens', K.mm([(0,55),(13,55),(13,55.8),(0,56.5)]), glass, 64)]


@K.model
def dust_plug():
    mat=K.material('black plastic',(.077,.072,.067),.5)
    return [K.revolve('dust plug', K.mm([(0,-9),(12,-9),(12,-13),(15,-13),(15,0),(21,0),
                             (21,3),(21,6),(21,8),(20,9),(0,9)]), mat, 80)]


@K.model
def microscope_column():
    white=K.material('enamel',(.90,.86,.76),.45)
    black=K.material('stop',(.09,.09,.08),.4)
    silver=K.material('post',(.65,.63,.58),.25,.75)
    return [K.box('foot',(-.11,-.114,0),(.11,.202,.023),white,.009),
            K.move(K.revolve('column', K.mm([(0,23),(14,23),(14,301),(13,303),(0,303)]), silver, 64),(0,.173,0)),
            K.move(K.revolve('stop', K.mm([(14,142),(23,142),(23,174),(14,174)]), black, 64),(0,.173,0))]


@K.model
def microscope_holder():
    white=K.material('enamel',(.90,.86,.76),.45)
    black=K.material('focus',(.095,.09,.086),.4)
    return [K.revolve('ring', K.mm([(38.24,0),(46,0),(46,36),(39.24,36),(38.24,35)]), white, 96),
            K.box('bridge',(-.021,.040,0),(.021,.055,.035),white,.001),
            K.box('rack',(-.028,.048,0),(.028,.111,.054),white,.003),
            K.move(K.revolve('slide', K.mm([(14.25,1),(15.25,0),(26,0),(26,54),(14.25,54)]), white, 80),(0,.127,0)),
            K.move(K.revolve('knobs', K.mm([(0,-75),(19,-75),(19,-48),(6,-48),(6,48),(19,48),(19,75),(0,75)]), black, 64),(0,.103,.024),(0,90,0))]


@K.model
def microscope_head():
    white=K.material('enamel',(.90,.86,.76),.45)
    black=K.material('barrel',(.095,.09,.086),.4)
    parts=[K.revolve('objective', K.mm([(24.2,0),(29,0),(29,23),(37,23),(38,25),(38,98),
                            (45,98),(45,126),(0,126),(0,6),(24.2,6)]), white, 96),
           K.move(K.revolve('head', K.mm([(0,-128),(43,-128),(58,-92),(58,-49),(0,-49)]), white, 64), (0,-.046,.225),(45,0,0)),
           K.move(K.revolve('port', K.mm([(0,151),(23,151),(23,202)]+[(18,z) for z in range(202,246,4)]+
                       [(14,246),(14,235),(0,235)]), black, 64),(0,.01,0))]
    for i,x in enumerate([-.032,.032]):
        tube=K.revolve(f'tube{i}', K.mm([(0,-51),(21,-51),(21,-17),(23,-17),(23,0),(16.4,0),(15.16,-1.24),(15.16,-46),(0,-46)]), black, 96)
        parts.append(K.move(tube,(x,-.046,.225),(45,0,0)))
    return parts
