"""Action camera, battery cell, door and desk. Dimensions in mm."""
from models import kit as K


@K.model
def action_camera():
    rubber, metal = K.material('action_dark', (.122, .124, .136), .82), K.material('pin', (.62, .62, .62), .3, .75)
    glass = K.material('screen', (.04, .052, .067), .22)
    body = K.box('housing', (-.0275, -.012, 0), (.0275, .012, .065), rubber, .0015, 2)
    for lo, hi in (((-16.7, -7, 24), (16.7, 7, 68)), ((-24, -6, 62), (-18, 6, 68)), ((18, -6, 61), (24, 6, 68))):
        K.cut(body, K.box('void', K.mm(lo), K.mm(hi), rubber))
    adds = (('key', (-16.7, 5.5, 24), (-15.1, 7, 65), rubber, 0),
            ('lip', (22.8, -6, 63), (24, 6, 65), rubber, .0001),
            ('display', (-24, -12.2, 4), (24, -12, 61), glass, .00008),
            ('lens', (-25, 12, 3), (2, 21, 30), rubber, .001))
    for name, lo, hi, mat, r in adds:
        K.join(body, K.box(name, K.mm(lo), K.mm(hi), mat, r, 2))
    K.join(body, K.tube('glass', 0, .009, 0, .0005, glass, 32, (-.0115, .021, .0165), (-90, 0, 0)))
    K.join(body, K.tube('pin', 0, .00075, -.006, .006, metal, 32, (-.021, 0, .0637), (90, 0, 0)))
    return [body]


@K.model
def action_cell():
    black, blue = K.material('cell', (.058, .061, .066), .64), K.material('tab', (.04, .55, .83), .58)
    shape = K.mm([(-16.4, -6.6), (16.4, -6.6), (16.4, 6.6), (-14.8, 6.6), (-14.8, 5.2), (-16.4, 5.2)])
    return [K.extrude('pack', shape, 0, .0387, black, .00019, 2),
            K.extrude('pull', shape, .0387, .0407, blue, .00017, 2)]


@K.model
def action_door():
    rubber, latch = K.material('action_dark', (.122, .124, .136), .82), K.material('pull', (.22, .24, .26), .59)
    top = K.box('door', (-.0245, -.0118, 0), (.0245, .0118, .0058), rubber, .0004, 2)
    K.cut(top, K.box('slot', (.015, -.0058, -.001), (.023, .0058, .007), rubber))
    pts = [(17, 5.85), (17, 0), (20, 0), (20, -3.2), (22, -3.2), (23.5, -2.6), (23.5, -2.25), (22.35, -2.25), (22.35, 5.85)]
    link = K.extrude('slide', K.mm(pts), -.00535, .00535, latch, .00008, 2, 'xzy')
    return [top, link], dict(slide=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .0015]))


@K.model
def action_desk():
    white, dark = K.material('white_desk', (.82, .82, .81), .76), K.material('desk_base', (.21, .22, .24), .8)
    return [K.box('bench', (-.470, -.330, -.045), (.470, .330, 0), white, .002, 2),
            K.box('stand', (-.380, -.235, -.740), (.380, .235, -.045), dark)]
