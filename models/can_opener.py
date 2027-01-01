"""Can opener.  HD-EPIC (CC BY-NC 4.0): P07-20240531-201703 and P07-20240529-131737, a can and a butterfly can opener."""
from math import cos, pi, sin

from models import kit as K

R, H, SEAM, DEEP = .0365, .110, .0030, .0046             # can: seam's outer radius, height, height of the seam, how far the lid lies below it
WHEELS, CUT, FEED = -.022, .0073, -.0073                 # opener: wheels beside the rivet; the two axles above and below it when the handles are shut
RC, RF = .0090, .0065                                    # cutting wheel, toothed wheel


@K.model
def food_can():
    """Full can of beans, 73 x 110 mm, paper label. Origin in the middle of its foot. The seam stands 1.5 mm out over the body and 4.6 mm above the lid."""
    steel, label = K.material('can_opener_tin', (.80, .80, .79), .25, .9), K.material('can_opener_label', (.55, .06, .10), .45)
    paper, band = K.material('can_opener_paper', (.90, .86, .74), .5), K.material('can_opener_green', (.10, .30, .12), .5)
    b, t = R-.0015, H-SEAM
    out = [(0, .0025), (b-.003, .0025), (b-.0015, 0), (R, 0), (R, .0028),
           (b, .0032)]+[(b, z) for z in (.012, .030, .050, .070, .090, .100)]+[(b, t), (R, t+.0002), (R, H-.0006),
           (R-.0006, H), (b+.0004, H), (b, H-.0005)]
    out += [(b, H-DEEP), (b-.004, H-DEEP), (b-.005, H-DEEP+.0014), (.022, H-DEEP+.0014), (.021, H-DEEP+.0006),
            (.013, H-DEEP+.0006), (.012, H-DEEP+.0014), (0, H-DEEP+.0014)]
    body = K.revolve('can', out, steel, 96)
    wrap = K.revolve('label', [(b-.001, .008), (b+.0001, .008), (b+.0001, .040), (b+.0001, .072), (b+.0001, .100), (b-.001, .100)], label, 96)
    K.paint(wrap, paper, lambda c, n: .036 < c.z < .076 and abs(c.x) < .024)
    K.paint(wrap, band, lambda c, n: c.z < .036)
    return [body, wrap]


def _plate(name, s, y0, y1, mat, low, high):
    """Sheet of one half: round the rivet, along the wheels, into the handle. s: +1 upper, -1 lower half; low: how near its long edge comes to the middle."""
    r = .0115
    arc = [(r*cos(a), r*sin(a)) for a in (pi*(-.5+k/12) for k in range(13))]
    line = arc+[(-.012, .0135), (-.034, high), (-.060, .0115), (-.060, .0060), (-.036, low), (-.014, low), (-.0105, -.0045)]
    line = [(x, s*z) for x, z in line]
    return K.extrude(name, K.subdivide(line if s > 0 else line[::-1], .006), y0, y1, mat, axes='xzy')


def _handle(name, s, mat):
    """Black handle, 100 x 14 x 15 mm, a little crowned."""
    loops = []
    for x, w, a, b in ((-.0445, .010, .0040, .0130), (-.047, .013, .0025, .0150), (-.065, .014, .0020, .0168),
                       (-.085, .014, .0020, .0174), (-.105, .014, .0020, .0172), (-.125, .014, .0020, .0164),
                       (-.143, .013, .0025, .0150), (-.147, .010, .0045, .0125)):
        loops.append([(x, .0045+p, s*q) for p, q in K.rounded_rect((-w/2, a), (w/2, b), .0035, 4)])
    return K.loft(name, loops, mat)


@K.model
def rim_opener():
    """Butterfly can opener, 160 mm. Frame: the rivet; +y away from the can, handles towards -x, upper half up. The lower half turns about the rivet. As it stands (0) it is shut."""
    steel, black = K.material('can_opener_steel', (.72, .72, .72), .3, .85), K.material('can_opener_black', (.025, .025, .028), .42)
    up = [_plate('sheet', 1, .0047, .0067, steel, -.0030, .0170), _handle('handle', 1, black)]
    cut = [(0, -.0008), (RC-.0014, -.0008), (RC, .0006), (RC, .0010), (RC-.0004, .0012), (0, .0012)]          # the wheel's sharp edge lies on the side of the seam
    wheel = K.revolve('cutter', cut, steel, 40)
    up.append(K.move(wheel, (WHEELS, -.00275-.0012, CUT), (-90, 0, 0)))
    up.append(K.move(K.revolve('cutter_axle', [(0, -.0030), (.0024, -.0030), (.0024, .0050), (0, .0050)], steel, 20), (WHEELS, 0, CUT), (-90, 0, 0)))
    up.append(K.move(K.revolve('nut', [(0, .0066), (.0048, .0066), (.0040, .0092), (0, .0092)], steel, 6), (WHEELS, 0, CUT), (-90, 0, 0)))
    up.append(K.move(K.revolve('rivet', [(0, .0066), (.0052, .0066), (.0046, .0082), (.0025, .0088), (0, .0088)], steel, 24), (0, 0, 0), (-90, 0, 0)))
    n = 22
    teeth = [((RF-(.0007 if k % 2 else 0))*cos(pi*k/n), (RF-(.0007 if k % 2 else 0))*sin(pi*k/n)) for k in range(2*n)]
    low = [_plate('sheet_low', -1, .0024, .0044, steel, -.0010, .0165), _handle('handle_low', -1, black),
           K.move(K.extrude('feed', teeth, -.0013, .0017, steel, axes='xzy'), (WHEELS, 0, FEED)),
           K.move(K.revolve('feed_axle', [(0, .0015), (.0034, .0015), (.0034, .0100), (0, .0100)], steel, 20), (WHEELS, 0, FEED), (-90, 0, 0))]
    wing = [(-.021, .0025), (-.0205, -.0015), (-.016, -.0050), (-.008, -.0048), (0, -.0040), (.008, -.0048), (.016, -.0050),
            (.0205, -.0015), (.021, .0025), (.016, .0060), (.008, .0052), (0, .0046), (-.008, .0052), (-.016, .0060)]
    low.append(K.move(K.extrude('key', wing, .0098, .0280, steel, .001, 2, axes='xzy'), (WHEELS, 0, FEED)))
    lower = K.group('lower', low)
    K.paint(lower, black, lambda c, n: c.x < -.044 or c.y > .0098)
    return up+[lower], dict(lower=dict(joint='hinge', axis=[0., -1., 0.], limits=[0., .40], q0=0.))


@K.model
def can_counter():
    """Oiled oak worktop and a chopping board near its front. Origin on the worktop."""
    oak, board = K.material('can_opener_oak', rough=.42, image=K.TEX/'oak.jpg'), K.material('can_opener_board', (.78, .55, .32), .5)
    top = K.box('worktop', (.18, -.55, -.04), (1.05, .60, 0), oak, .003, 2)
    K.box_uv(top, .7)
    return [top, K.box('board', (.44, -.13, .0002), (.80, .33, .020), board, .005, 3)]
