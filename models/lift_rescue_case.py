"""Closed rescue case and the open shelf it lifts off. Dimensions estimated in metres."""
from models import kit as K


@K.model
def rescue_case():
    """The origin is the centre of the footprint. The grip runs along X."""
    orange = K.material('safety_orange', (.97, .53, .095), .43)
    trim = K.material('orange_edge', (.83, .36, .055), .47)
    black = K.material('catch', (.12, .12, .115), .45)
    steel = K.material('nickel', (.74, .73, .67), .33, .74)
    parts = [K.box('bottom', (-.27, -.10, 0), (.27, .10, .040), orange, .009),
             K.box('rim', (-.266, -.097, .040), (.266, .097, .043), trim, .001)]
    # The smaller access panel at the right and the long lid stay latched.
    section = [(-.10, .043), (.10, .043), (.10, .161), (.057, .199), (-.057, .199), (-.10, .161)]
    lid = K.extrude('lid', section, -.27, .085, orange, axes='yzx')
    K.cut(lid, K.box('well', (-.061, -.12, .136), (.061, .12, .23), orange))
    parts.extend([K.bevel(lid, .006),
                  K.extrude('panel', section, .087, .27, orange, .006, axes='yzx'),
                  K.box('joint', (.085, -.094, .048), (.087, .094, .16), trim, .0006)])
    # Undercut lip along the upper edges of the recessed moulded grip.
    grip = [(-.016, .173), (.016, .173), (.016, .195), (.021, .197),
            (.021, .205), (-.021, .205), (-.021, .197), (-.016, .195)]
    parts.append(K.extrude('grip', grip, -.061, .061, orange, .002, axes='yzx'))
    for side in (-1, 1):
        x = side*.136
        parts.append(K.box('clasp', (x-.034, -.026, .199), (x+.034, .026, .206), black, .002))
        parts.append(K.box('tab', (x-.024, -.024, .206), (x+.024, .005, .209), steel, .001))
    parts.append(K.box('hinge', (-.25, -.103, .036), (.25, -.100, .047), steel, .001))
    for x in (-.23, -.12, 0, .068, .118, .23):
        pin = K.revolve('pin', [(0, 0), (.003, 0), (.003, .001), (.002, .002), (0, .002)], steel, 12)
        parts.append(K.move(pin, (x, -.103, .0415), (90, 0, 0)))
    for z in (.078, .099, .120):
        parts.append(K.box('rib', (.129, -.104, z), (.227, -.100, z+.008), orange, .0018))
    return parts


@K.model
def rescue_shelf():
    """A short section of the truck's equipment bay. Origin at front centre below the lip."""
    metal = K.material('brushed_metal', (.65, .68, .70), .42, .58)
    red = K.material('truck_paint', (.65, .095, .06), .34, .22)
    dark = K.material('liner', (.19, .215, .24), .6)
    return [K.box('plinth', (-.35, .015, 0), (.35, .285, .042), red, .004),
            K.box('shelf', (-.36, 0, .042), (.36, .29, .067), metal, .003),
            K.box('mat', (-.33, .012, .067), (.33, .28, .070), dark, .001),
            K.box('back', (-.36, .28, .067), (.36, .29, .41), dark, .004),
            *[K.box('post', (x-.012, .016, .067), (x+.012, .28, .41), red, .004) for x in (-.342, .342)]]
