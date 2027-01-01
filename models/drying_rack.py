"""A slatted laundry basket and two levels of a tubular drying stand."""
from models import kit as K


@K.model
def drying_stand():
    dark = K.material('graphite', (.17, .19, .20), .35, .5)
    rubber = K.material('feet', (.07, .08, .09), .7)
    parts = []

    def tube(a, b, r, up=(1, 0, 0)):
        parts.append(K.sweep('rod_'+str(len(parts)), [a, b], K.circle(r, 16), dark, up))

    for y, z in ((.35, .16), (.50, .21)):
        tube((-.22, y, z), (.22, y, z), .009, (0, 1, 0))
    for s in (-1, 1):
        x = s*.215
        tube((x, .31, .147), (x, .54, .223), .009)
        for y, b, z in ((.305, .50, .21), (.545, .35, .16)):
            tube((x, y, .009), (x, b, z), .007)
            parts.append(K.box('foot_'+str(len(parts)), (x-.012, y-.024, 0), (x+.012, y+.024, .016), rubber, .005))
    return parts


@K.model
def slatted_hamper():
    mat = K.material('oat', (.73, .66, .54), .53)
    edge = K.material('trim', (.51, .44, .34), .6)
    parts = [K.extrude('bottom', K.rounded_rect((-.19, -.224), (.19, .224), .022), 0, .006, mat, .001)]
    for s in (-1, 1):
        def slat(x, y, w, d, low, high, finish):
            parts.append(K.box('rib_'+str(len(parts)), (x-w, y-d, low), (x+w, y+d, high), finish, .001))
        for i in range(-9, 10):
            slat(.187*s, .023*i, .0025, .006, .005, .097, mat)
        for i in range(-7, 8):
            slat(.024*i, .221*s, .006, .0025, .005, .041 if s > 0 else .097, mat)
        for z in (.041, .097):
            slat(.187*s, 0, .0045, .225, z-.005, z+.005, edge)
            if z == .041 or s < 0:
                slat(0, .221*s, .187, .0045, z-.005, z+.005, edge)
    return parts
