"""Road roller: side to side X, front +Y, dimensions in mm."""
from models import kit as K


def _cyl(name, x, y, r, a, b, mat):
    return K.move(K.revolve(name, K.mm([(0, a), (r, a), (r, (a+b)/2), (r, b), (0, b)]), mat, 48), K.mm((x, y, 0)))


def _paints():
    return K.material('ochre', (.98, .44, .012), .44), K.material('charcoal', (.042, .043, .052), .6)


@K.model
def roller_cab():
    yellow, dark = _paints()
    outer = K.extrude('shell', K.mm([(-23, 0), (27, 0), (17, 39), (-23, 39)]), -.025, .025, yellow, axes='xzy')
    K.cut(outer, K.box('socket', (-.0166, -.0166, -.001), (.0166, .0166, .007), dark))
    K.cut(outer, _cyl('bolt', 0, -5, 4, -1, 40, dark))
    parts = [outer, K.box('rear', (-.019, -.0233, .010), (.019, -.023, .033), dark)]
    win = K.mm([(-17, 8), (19, 8), (12, 34), (-17, 34)])
    for x in (-25.35, 25):
        parts.append(K.extrude('window', win, x*.001, (x+.35)*.001, dark, axes='xzy'))
    ws = [(27-8*10/39, 8), (27.4-8*10/39, 8), (27.4-34*10/39, 34), (27-34*10/39, 34)]
    parts.append(K.extrude('windshield', K.mm(ws), -.021, .021, dark, axes='xzy'))
    return parts


@K.model
def road_roller():
    yellow, dark = _paints()
    body = K.box('engine', (-.030, -.029, .037), (.030, .030, .054), yellow)
    seat = K.box('deck', (-.016, -.016, .054), (.016, .016, .060), yellow)
    for ob in (body, seat):
        K.cut(ob, _cyl('hole', 0, -5, 3, 36, 61, dark))
    parts = [body, seat, K.box('axles', (-.018, -.043, .011), (.018, .065, .037), yellow),
             K.box('tail', (-.018, -.046, .017), (.018, -.043, .035), dark)]
    for s in (-1, 1):
        x = s*27
        for y in (-27, 34):
            parts.append(K.move(_cyl('wheel', 0, 0, 18, -8, 8, dark), (x*.001, y*.001, .018), (0, 90, 0)))
            parts.append(K.move(_cyl('hub', 0, 0, 11, -1, 1, yellow), ((x+s*9)*.001, y*.001, .018), (0, 90, 0)))
        parts.append(K.box('fork', K.mm((s*30-2, 57, 14)), K.mm((s*30+2, 83, 26)), yellow))
    return parts + [K.box('bar', (-.032, .055, .014), (.032, .060, .026), yellow),
                    K.move(_cyl('drum', 0, 0, 20, -28, 28, yellow), (0, .081, .02), (0, 90, 0))]
