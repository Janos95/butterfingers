"""Picture frame seen from behind and the small flat-blade screwdriver."""
from models import kit as K
from models.doors import hinged


@K.model
def frame_with_tabs():
    maple = K.material('maple', (.87, .68, .49))
    glass = K.material('glazing', (.84, .86, .88), .16, clear=.95)
    brass = K.material('tab', (.91, .78, .48), .32, .68)
    parts = [K.box('pane', (-.105, -.148, .004), (.105, .148, .008), glass)]
    joints = {}
    for s in (-1, 1):
        x, y = .111*s, .154*s
        parts += [K.box('stile', (x-.006, -.160, 0), (x+.006, .160, .016), maple, .0007, 1),
                  K.box('rail', (-.105, y-.006, 0), (.105, y+.006, .016), maple, .0007, 1)]
    # Small return at the end of each stamped strip for the blade.
    for name, x, y, yaw, axis in [('left', -.105, -.055, 0, (0,-1,0)),
                                  ('near', -.031, -.148, 90, (1,0,0)),
                                  ('right', .105, -.055, 180, (0,1,0)),
                                  ('upper_left', -.105, .072, 0, (0,-1,0)),
                                  ('upper_right', .105, .072, 180, (0,1,0)),
                                  ('far', .021, .148, -90, (-1,0,0))]:
        tab = K.extrude(name, [(0, 0), (.009, 0), (.015, .0024),
                               (.015, .0028), (.009, .0004), (0, .0004)],
                        -.005, .005, brass, axes='xzy')
        K.move(tab, rot=(0, 0, yaw))
        joints[name] = hinged(tab, (x, y, .0124), (0., 1.82), axis=axis)
        parts.append(tab)
    return parts, joints


@K.model
def frame_back():
    return [K.box('hardboard', (-.1035, -.1465, 0), (.1035, .1465, .004),
                  K.material('fibre', (.59, .43, .27), .84))]


@K.model
def frame_driver():
    steel = K.material('blade', (.73, .76, .79), .26, .82)
    blue = K.material('grip', (.19, .29, .56), .45)
    red = K.material('collar', (.8, .21, .11), .37)
    return [K.box('handle', (-.033, -.011, -.011), (.039, .011, .011), blue, .005, 2),
            K.move(K.revolve('neck', [(0, -.044), (.007, -.044), (.011, -.039),
                                      (.011, -.035), (.009, -.033), (0, -.033)], red, 24), rot=(0, 90, 0)),
            K.move(K.revolve('shank', [(0, -.078), (.0026, -.078), (.0026, -.044),
                                       (0, -.044)], steel, 16), rot=(0, 90, 0)),
            K.extrude('bit', [(-.090, -.00035), (-.078, -.002), (-.078, .002),
                              (-.090, .00035)], -.0037, .0037, steel, axes='xzy')]
