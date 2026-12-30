"""Three-inch steel nails for the balance puzzle. Local +z points to the head."""
from models import kit as K
from models.kit import model


@model
def nail():
    steel = K.material('galvanized', (.54, .56, .59), .37, .67)
    profile = [(0, 0), (.00015, .00005), (.00165, .0046)]
    profile += [(.00165, z/1000) for z in range(8, 75, 4)]
    profile += [(.00165, .0744), (.00365, .0744), (.0038, .07455),
                (.0038, .07585), (.00365, .076), (0, .076)]
    return [K.revolve('nail', profile, steel, 16)]


@model
def balance_table():
    wood = K.material('walnut', (.21, .106, .065), .45)
    block = K.material('pine', (.67, .45, .25))
    support = K.box('block', (.073, .074, 0), (.163, .138, .025), block, .001)
    bore = K.revolve('bore', [(0,.014),(.00168,.014),(.00168,.026),(0,.026)], block, 32)
    K.cut(support, K.move(bore, (.118,.106,0)))
    return [K.box('table', (-.70, -.55, -.04), (.70, .75, 0), wood, .003),
            support,
            K.box('light', (-.5, -.4, 1.3), (.5, .4, 1.31), K.material('light', (1,1,1), emit=18))]
