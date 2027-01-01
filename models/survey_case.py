"""Wheel and foam-lined transit case for a mobile mapping rig."""
from math import sin, cos, radians

from models import kit as K


@K.model
def survey_wheel():
    rubber = K.material('tyre', (.032, .033, .036), .82)
    white = K.material('wheel_shell', (.89, .88, .84), .36)
    red = K.material('hub_ring', (.52, .029, .019), .42)
    alloy = K.material('spindle', (.64, .63, .61), .26, .72)
    return [
        K.revolve('tire', [(.139, -.021), (.143, -.024), (.151, -.024), (.157, -.024),
                           (.163, -.024), (.169, -.022), (.177, -.019), (.18, -.015),
                           (.18, .015), (.177, .019), (.169, .022), (.163, .024),
                           (.157, .024), (.151, .024), (.143, .024), (.139, .021)], rubber, 112),
        K.revolve('cover', [(0, -.042), (.094, -.042), (.102, -.040), (.135, -.024),
                            (.14, -.021), (.14, .021), (.134, .021), (.109, .008),
                            (.097, .006), (0, .006)], white, 80),
        K.revolve('collar', [(.006, .006), (.014, .006), (.013, .011), (.006, .011)], red, 32),
        K.revolve('axle', [(0, .006), (.006, .006), (.006, .049), (.005, .051), (0, .051)], alloy, 24),
    ]


@K.model
def survey_case():
    skin = K.material('case_shell', (.038, .039, .044), .65)
    foam = K.material('insert', (.72, .68, .57), .88)
    black = K.material('liner', (.081, .076, .072), .84)
    metal = K.material('stud', (.29, .29, .30), .32, .6)
    parts = [
        K.box('base', (-.33, -.032, 0), (.33, .31, .021), skin, .008),
        K.box('lid', (-.33, .279, .021), (.33, .31, .57), skin, .01),
        K.box('padding', (-.32, .256, .025), (.32, .279, .56), foam, .008),
        K.box('top', (-.33, .232, .555), (.33, .29, .579), skin, .005),
        K.box('base_insert', (-.103, -.286, 0), (.103, -.114, .112), black, .01),
    ]
    for s in (-1, 1):
        x = s*.276
        parts += [
            K.box('edge', (x-.053, .167, .021), (x+.053, .28, .47), skin, .01),
            K.box('bolster', (x-.067, .124, .021), (x+.048, .177, .4), foam, .009),
            K.box('lining', (x-.065, .117, .024), (x+.046, .124, .397), black, .003)]
    # The lower sector of the circular recess supports the tire.
    a = [radians(i) for i in range(-65, 66, 5)]
    outline = [(-.195, .022), (.195, .022), (.195, .239)]
    outline += [(.186*sin(t), .316-.186*cos(t)) for t in reversed(a)]
    outline += [(-.195, .239)]
    parts.append(K.extrude('saddle', outline, .078, .162, foam, .002, axes='xzy'))
    lower = [(x, max(.022, z-.069)) for x, z in outline]
    parts.append(K.extrude('rear_saddle', lower, .162, .247, foam, .002, axes='xzy'))
    parts.append(K.box('strap_mount', (-.261, .104, .352), (-.18, .126, .382), metal, .004))
    parts.append(K.move(K.revolve('button', [(0, 0), (.011, 0), (.011, .048), (.019, .048),
                                             (.019, .054), (.017, .056), (0, .056)], metal, 36),
                        (.214, .123, .254), (90, 0, 0)))
    return parts
