"""A whiteboard wall, an office chair, an eraser and a pen: the DROID recordings AUTOLab+7cb094d5+2023-12-14-09h-59m and -10h-00m.

Sizes from one fit of all three cameras: the board's edges and the marks on it, the eraser on the chair and in the hand (1 to 3 pixels); the pen tray from both room cameras (rays pass each other by .5 to 2 mm)."""
import numpy as np

from models import kit as K, textures as T

M = K.material
# the marks as drawn on the board, mm from its lower left corner: strokes, their width
MARK = [((203, 302), (213, 312), (223, 319), (237, 326)), ((190, 300), (196, 304), (203, 302), (205, 290), (206, 269)),
        ((193, 293), (199, 297), (203, 302)), ((197, 284), (200, 280))]


# a second one for pairs of tasks, not in the recording: a red zigzag, `aside` mm to the right
RED = (190, 300), (203, 312), (198, 286), (214, 312), (206, 272)


def _board(path, lo, hi, n=2048, aside=0):
    """The piece of the board that is wiped: grey white with faint old smears, black strokes and a few specks. lo, hi: mm."""
    from PIL import Image, ImageDraw, ImageFilter
    s = n/(hi[0]-lo[0])
    h = round((hi[1]-lo[1])*s)
    px = lambda p: ((p[0]-lo[0])*s, h-(p[1]-lo[1])*s)
    r = np.random.default_rng(4)
    old = Image.new('L', (n, h), 0)
    d = ImageDraw.Draw(old)
    for x, y, w, t in ((330, 330, 120, 40), (420, 250, 90, 25), (300, 210, 70, 60), (150, 210, 60, 25), (470, 360, 80, 45)):
        a = np.linspace(0, 9, 90)
        d.line([px((x+w*(.7*np.cos(k)+.05*k), y+t*np.sin(1.7*k)+3*k)) for k in a], fill=60, width=round(3*s))
    old = np.asarray(old.filter(ImageFilter.GaussianBlur(2.2*s)), float)/255
    ink = Image.new('L', (n, h), 0)
    d = ImageDraw.Draw(ink)
    for i, line in enumerate(MARK):
        w = 2.6 if i else 1.5
        q = K.smooth(line, 8) if len(line) > 2 else line
        d.line([px(p) for p in q], fill=255, width=round(w*s), joint='curve')
        for p in (q[0], q[-1]):
            x, y = px(p)
            d.ellipse([x-w*s/2, y-w*s/2, x+w*s/2, y+w*s/2], fill=255)
    for (x, y), w, v in (((219, 149), 3., 200), ((222, 153), 2., 70), ((305, 294), 2.6, 230), ((41, 123), 2.6, 120), ((150, 225), 2.2, 130)):
        x, y = px((x, y))
        d.ellipse([x-w*s/2, y-w*s/3, x+w*s/2, y+w*s/3], fill=v)
    ink = np.asarray(ink.filter(ImageFilter.GaussianBlur(.25*s)), float)/255
    base = np.full((h, n, 3), (.80, .81, .80))-.05*np.minimum(old*3, 1)[..., None]
    rgb = T._mix(base, [.05, .05, .06], np.clip(ink*1.1, 0, 1))
    if aside:
        red = Image.new('L', (n, h), 0)
        ImageDraw.Draw(red).line([px((x+aside, y)) for x, y in RED], fill=255, width=round(3.2*s), joint='curve')
        rgb = T._mix(rgb, [.72, .02, .03], np.asarray(red.filter(ImageFilter.GaussianBlur(.25*s)), float)/255)
    return T._save(path, rgb+r.normal(0, .002, (h, n, 1)))


@K.model
def board_wall(right=2.3, high=1.25, floor=-.9302, lean=.0241, red=0):
    """A whiteboard over the full width of a wall, grey panels under it, a pen tray with two markers and an old eraser, a pale post at its left. Origin: the board's lower left corner on its face; x to the right,
    y into the wall, z up. floor, lean: where the ground cuts the wall at x = 0, and how much higher per metre to the right, because the board hangs 1.4 degrees askew in the arm's frame.
    red: mm from the black mark to a red one at its right."""
    low = lambda x: floor+lean*x+.0010
    white, grey, dark = M('wipe_board', (.80, .81, .80), .22), M('wipe_panel', (.56, .56, .545), .5), M('wipe_gap', (.10, .10, .10), .6)
    post, black = M('wipe_post', (.72, .71, .67), .6), M('wipe_tray', (.085, .080, .075), .45)
    lo, hi = (30, 60), (560, 460)
    patch = M(f'wipe_marked{red or ""}', rough=.22, image=_board(K.TEX/f'wipe_board{red or ""}.png', lo, hi, aside=red))
    B = lambda n, a, b, m, r=0., s=1: K.box(n, a, b, m, r, s)
    a, b = [v/1e3 for v in lo], [v/1e3 for v in hi]
    # the board in one plane, its marked piece let in without a step
    parts = [B('board_left', (.0015, 0, .0015), (a[0], .012, high), white),
             B('board_right', (b[0], 0, .0015), (right, .012, high), white),
             B('board_under', (a[0], 0, .0015), (b[0], .012, a[1]), white),
             B('board_over', (a[0], 0, b[1]), (b[0], .012, high), white), K.fit_uv(B('marked', (a[0], 0, a[1]), (b[0], .012, b[1]), patch), a, b, (0, 2))]
    parts += [B(f'wall_{i}', (x0, .0130, low(x1)), (x1-.0002, .10, high+.10),
                dark) for i, (x0, x1) in enumerate(((-.120, .50), (.50, 1.1), (1.1, 1.7), (1.7, right)))]
    parts += [B('post', (-.117, -.004, low(0)), (-.0065, .0125, high+.10), post, .001), B('over', (-.0060, -.002, high+.004), (right, .0125, high+.10), post)]
    parts += [B(f'panel_{i}', (x0, 0, low(x1)), (x1, .012, -.0035), grey) for i, (x0, x1) in enumerate(((.0015, .9395), (.9445, 1.88), (1.885, right)))]
    # tray: floor, front lip, back, ends
    x0, x1 = .070, .392
    parts += [B('tray_floor', (x0, -.0760, -.0170), (x1, -.0002, -.0145), black),
              B('tray_lip', (x0-.0002, -.0790, -.0170), (x1+.0002, -.0762, -.0030), black, .0008),
              B('tray_back', (x0, -.0030, -.0143), (x1, -.0002, .0020), black)]
    orange, cap = M('wipe_orange', (1., .36, .03), .4), M('wipe_pen_white', (.86, .86, .84), .4)
    for i, (y, z, s) in enumerate(((-.0590, -.0055, 0), (-.0400, -.0055, .006))):
        parts += [K.move(K.revolve(f'marker_{i}', [(0, 0), (.0070, 0), (.0085, .0015), (.0085, .098), (0, .098)], orange, 20), (.120+s, y, z), (0, 90, 0)),
                  K.move(K.revolve(f'marker_end_{i}', [(0, 0), (.0070, 0), (.0089, .0020), (.0089, .0258), (0, .0258)], cap, 20), (.094+s, y, z), (0, 90, 0))]
    felt = M('wipe_old_eraser', (.20, .185, .165), .95)
    parts.append(B('old_eraser', (.248, -.0560, -.0143), (.383, -.0060, .0100), felt, .005, 2))
    return parts


def _speckle(path):
    """Dark grey pressed foam with brown grains, a groove 5 mm inside its edge. The whole upper face."""
    n = 1024
    g = T._noise(n, n, (110, 45), 3)
    rgb = T._mix([.29, .265, .225], [.50, .445, .365], np.clip((g-.30)*2.2, 0, 1))
    y, x = np.mgrid[0:n, 0:n]
    d = np.minimum(np.minimum(x, n-1-x)*50/n, np.minimum(y, n-1-y)*125/n)
    rgb = rgb*(1-.62*np.exp(-((d-5.6)/.55)**2))[..., None]
    return T._save(path, rgb)


@K.model
def felt_eraser(size=(.0500, .1250, .0220), r=.0085, felt=.0070):
    """Block eraser for a whiteboard, lying on its felt: x across, y along, z = 0 the felt's face. Points every 4 mm on the sides that the jaws hold."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    ring = lambda g, z: [(x, y, z) for x, y in K.subdivide(K.rounded_rect((-a+g, -b+g), (a-g, b-g), r-g, 4), .0042)]
    n = len(ring(0, 0))
    rows = [(.0008, 0), (0, .0010), (0, .0040), (0, felt), (0, .0108), (0, .0146), (0, h-.0040), (0, h-.0014), (.0012, h)]
    loops = [ring(0, z) if not g else [(x*(1-g/a), y*(1-g/b), z) for x, y, _ in ring(0, 0)] for g, z in rows]
    assert all(len(q) == n for q in loops)
    ob = K.loft('eraser', loops, M('wipe_eraser', rough=.95, image=_speckle(K.TEX/'wipe_eraser.png')))
    K.fit_uv(ob, (-a, -b), (a, b))
    K.paint(ob, M('wipe_felt', (.13, .14, .12), .98), lambda c, _: c.z < felt-.0005)
    K.paint(ob, M('wipe_side', (.30, .275, .24), .95), lambda c, m: c.z > felt-.0005 and abs(m.z) < .5)
    return [ob]


@K.model
def white_marker():
    """A white marker without its cap, 121 mm, lying along x with the tip at +x; its middle line is z = 0."""
    white, print_, tip = M('wipe_pen_white', (.86, .86, .84), .4), M('wipe_pen_print', (.05, .05, .06), .4), M('wipe_pen_tip', (.03, .03, .03), .8)
    body = K.revolve('pen', [(0, -.0605), (.0072, -.0605), (.0086, -.0590), (.0086, .0290), (.0080, .0325), (.0055, .0350),
                             (.0055, .0505), (.0030, .0520), (.0026, .0600), (0, .0605)], white, 28)
    K.paint(body, tip, lambda c, _: c.z > .0515)
    K.paint(body, print_, lambda c, m: -.0480 < c.z < .0285 and abs(m.z) < .3 and c.x < -.0062)
    return [K.move(body, rot=(0, 90, 0))]


@K.model
def marker_cap():
    """The marker's black cap, 28 mm, lying along x; its middle line is z = 0."""
    return [K.move(K.revolve('cap',
                             [(0, -.0140), (.0045, -.0140), (.0045, -.0070), (.0084, -.0065), (.0088, -.0050), (.0088, .0130), (.0078, .0140), (0, .0140)],
                             M('wipe_cap', (.030, .030, .033), .25), 24), rot=(0, 90, 0))]


@K.model
def drafting_chair(slope=(.09, -.03), ground=-.78):
    """Black office chair with a net back, in the arm's directions; the seat rises by `slope` along x and y. Origin: a point on the seat, .5605 and .159 from the arm."""
    net, rim = M('wipe_net', (.24, .24, .25), .9), M('wipe_seat_edge', (.10, .10, .11), .6)
    frame, pale = M('wipe_frame', (.050, .050, .057), .5), M('wipe_chair_white', (.80, .81, .82), .4)
    out = [(255, 0), (268, -24), (310, -42), (450, -42), (590, -15), (690, 30), (728, 60), (737, 95), (715, 200),
           (695, 330), (672, 415), (640, 450), (560, 468), (480, 478), (360, 470), (290, 430), (250, 380), (240, 330)]
    o = K.smooth([(x/1e3-.5605, y/1e3-.159) for x, y in out], 4, closed=True)
    c = np.mean(o, 0)
    ring = lambda g, z: [(*(p := c+(np.array(q)-c)*(1-g/.24)), z+slope[0]*p[0]+slope[1]*p[1]) for q in o]
    seat = K.loft('seat', [ring(.030, -.040), ring(.004, -.030), ring(0, -.018), ring(.0015, -.006), ring(.006, 0)], rim)
    K.paint(seat, net, lambda _, m: m.z > .8)
    P = np.array([.5605, .159, -.0173])
    parts = [seat]
    back = [(.300, .361), (.470, .372), (.638, .377), (.683, .365), (.705, .330), (.735, .200), (.725, .120), (.643, .071), (.393, .069), (.300, .069)][::-1]
    lay = lambda t: [(x-P[0], .52+.2*z+t-P[1], z-P[2]) for x, z in back]
    parts.append(K.loft('back', [lay(-.004), lay(.004)], net))
    parts.append(K.sweep('back_frame', [np.array((x, .52+.2*z+.013, z))-P for x, z in K.smooth(back[::-1][:8], 5)], K.circle(.0085, 8), frame, up=(0, 1, 0)))
    parts.append(K.sweep('arm_left', [np.array(p)-P for p in K.smooth([(.255, .440, .400), (.310, .406, .307),
            (.356, .375, .223), (.401, .335, .108), (.420, .318, .030),
            (.425, .312, -.0150)], 4)], K.circle(.0130, 10), frame, up=(0, 1, 0)))
    parts.append(K.sweep('arm_right',
                         [np.array(p)-P for p in K.smooth([(.715, .560, .300), (.750, .471, .159), (.752, .373, -.008), (.735, .300, -.060)], 4)],
                         K.circle(.0110, 10), frame, up=(0, 1, 0)))
    x, y = c
    g = ground-P[2]
    parts += [K.revolve('post', [(0, g+.0902), (.026, g+.0902), (.026, -.0602), (0, -.0602)], frame, 20),
              K.box('plate', (x-.10, y-.10, -.0600), (x+.10, y+.10, -.0452), frame, .004, 1)]
    K.move(parts[-2], (x, y, 0))
    for i in range(5):
        a = 2*np.pi*i/5+.35
        u = np.array([np.cos(a), np.sin(a)])
        parts.append(K.sweep(f'star_{i}', [(*(c+.0255*u), g+.075), (*(c+.30*u), g+.060)], K.circle(.014, 8), pale, up=(0, 0, 1)))
        parts.append(K.move(K.revolve(f'wheel_{i}', [(0, -.012), (.022, -.012), (.022, .012), (0, .012)], frame, 16),
                            (*(c+.30*u), g+.0225), (90, 0, float(np.degrees(a)))))
    return parts


@K.model
def wipe_office(ground=-.78, h=1.55):
    """The room round the board: dark carpet, bright windows far behind the board's left end, a grey door, a pale desk. In the arm's frame."""
    carpet, wall, sky = M('wipe_carpet', (.29, .30, .32), .95), M('wipe_wall', (.66, .66, .64), .8), M('wipe_sky', (.86, .95, 1.), .4, emit=5.)
    bar, door, oak = M('wipe_bar', (.09, .10, .11), .5), M('wipe_door', (.16, .165, .18), .6), M('wipe_desk', (.70, .60, .47), .5)
    white = M('wipe_leg', (.78, .80, .82), .4)
    lamp, ceil = M('wipe_lamp', (1., .98, .93), .5, emit=11.), M('wipe_ceiling', (.80, .80, .78), .9)
    B = lambda n, a, b, m, r=0., s=1: K.box(n, a, b, m, r, s)
    x1, y1, y0, x0 = 4.6, 3.2, -3.1, -2.2
    parts = [B('floor', (x0, y0, ground-.05), (x1, y1, ground), carpet), B('ceiling', (x0, y0, h), (x1, y1, h+.05), ceil),
             B('wall_near', (x0-.05, y0, ground), (x0-.0002, y1, h), wall),
             B('wall_side', (x0, y1+.0002, ground), (x1, y1+.05, h), wall),
             B('wall_far', (x0, y0-.05, ground), (x1, y0-.0002, h), wall)]
    parts += [B('sill', (x1+.0002, y0, ground), (x1+.05, y1, ground+.10), bar), B('glass', (x1+.030, y0, ground+.1002), (x1+.05, y1, h), sky)]
    parts += [B(f'bar_{i}', (x1-.02, y-.035, ground+.1002), (x1+.0295, y+.035, h), bar) for i, y in enumerate((-1.6, -.10, 1.25, 2.6))]
    parts += [B('door', (x1-.40, 1.30, ground+.0002), (x1-.35, 2.25, h-.02), door),
              B('door_post', (x1-.41, 1.20, ground+.0002), (x1-.34, 1.2995, h-.02), white)]
    # desk with white legs by the windows
    parts += [B('desk', (2.6, .55, ground+.71), (4.1, 1.15, ground+.735), oak, .003)]
    parts += [B(f'desk_leg_{i}', (x, y, ground+.0002), (x+.05, y+.05, ground+.7098),
                white) for i, (x, y) in enumerate(((2.62, .57), (2.62, 1.08), (4.03, .57), (4.03, 1.08)))]
    parts += [B(f'lamp_{i}', (x, y, h-.03), (x+1.2, y+.12, h-.0002), lamp) for i, (x, y) in enumerate(((-.9, .75), (-.9, 1.9), (1.0, 1.5), (-1.6, -.6)))]
    return parts


@K.model
def wipe_stand(ground=-.78, x1=.215, right=-.268):
    """The arm's own table: a dark brown plate on black legs, an aluminium profile with a lever on its front edge. The arm stands on it at z = 0."""
    plate, black, alu = M('wipe_plate', (.21, .175, .14), .5), M('wipe_leg_black', (.05, .05, .055), .55), M('wipe_profile', (.70, .71, .72), .35, .7)
    parts = [K.box('plate', (-.70, right, -.040), (x1, .42, -.0006), plate, .010, 3)]
    parts += [K.box(f'foot_{i}', (x, y, ground+.0002), (x+.05, y+.05, -.0402), black, .003,
                    1) for i, (x, y) in enumerate(((-.68, right+.02), (-.68, .35), (x1-.08, right+.02), (x1-.08, .35)))]
    parts += [K.box('profile', (x1+.0002, right+.075, -.060), (x1+.030, right+.420, -.020), black, .002, 1),
              K.box('lever', (x1-.060, right+.150, -.0004), (x1+.050, right+.168, .0110), alu, .002, 1)]
    return parts
