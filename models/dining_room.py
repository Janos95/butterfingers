"""The dining room of DROID's TRI recordings of 25 October 2023 (52ca9b6a, 9h to 10h): a glossy brown table with much on it, a white hutch under windows, an open doorway to the living room.
Table, things and room share one frame: x along the table's front edge, y across the table, z = 0 its top; the corner near the arm is the origin."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K

DROP = .742                                              # from the table's top to the floor


def _noise(h, w, cells, seed):
    """Smooth noise 0 to 1, cells = (down, across)."""
    from PIL import Image
    r = np.random.default_rng(seed).random((cells[0], cells[1])).astype(np.float32)
    return np.asarray(Image.fromarray(r).resize((w, h), Image.BICUBIC)).clip(0, 1)


def _save(path, rgb):
    from PIL import Image
    Image.fromarray((np.clip(rgb, 0, 1)*255).astype(np.uint8)).save(path, quality=90)
    return path


def _mahogany(path, n=1024):
    """Red-brown veneer, its grain runs upwards in the picture."""
    t = .5*_noise(n, n, (9, 150), 1)+.3*_noise(n, n, (30, 420), 2)+.2*_noise(n, n, (4, 22), 3)
    a, b = np.array([.37, .175, .070]), np.array([.60, .325, .135])
    return _save(path, a+(b-a)*np.clip(1.5*t-.25, 0, 1)[..., None])


def _towel(path, n=512):
    """Cream waffle cloth with groups of brick-red stripes."""
    x = np.linspace(0, 1, n, endpoint=False)
    c = np.tile(np.array([.90, .86, .79]), (n, 1))
    for m, w, q in ((.10, .012, .8), (.14, .012, .8), (.30, .055, .75), (.385, .005, .7), (.405, .005, .7),
                    (.425, .005, .7), (.445, .005, .7), (.62, .014, .8), (.67, .014, .8), (.86, .008, .6), (.90, .008, .6)):
        k = abs(x-m) < w
        c[k] = c[k]*(1-q)+np.array([.72, .33, .24])*q
    im = np.tile(c[None], (n, 1, 1))
    return _save(path, im*(.93+.07*np.sin(np.arange(n)*pi/3)[:, None, None])*(.95+.05*np.sin(np.arange(n)*pi/3)[None, :, None]))


def _outside(path, n=256):
    """A bright window: trees behind blinds."""
    t = _noise(n, n, (14, 14), 5)
    im = np.array([.82, .93, .96])*(1-.45*t[..., None]*np.array([.9, .45, .55]))+.08
    im[np.arange(n) % 16 < 3] *= .93
    return _save(path, im)


def _dots(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (360, 210), (52, 55, 60))
    d = ImageDraw.Draw(im)
    for i in range(21):
        for j in range(12):
            d.ellipse((12+16.5*i-4, 12+16.5*j-4, 12+16.5*i+4, 12+16.5*j+4), fill=(16, 17, 19))
    im.save(path)
    return path


@K.model
def clock_radio():
    """Small dark clock radio, 14 cm wide, 11 deep, 6 high: flat leaning front with a red display and a round badge, half-round back, a sunk top. x along the front (the badge at +x), y to the back,
    the origin on the table under the middle of the front edge. Outline measured in two wrist pictures (1 to 3 mm), height in the room camera."""
    dark, black = K.material('radio_grey', (.125, .135, .15), .45), K.material('radio_black', (.03, .03, .035), .25)
    n = 60
    t = np.r_[0, .012, .035, .07, .12, np.linspace(.17, 1, n-5)**.75]
    t[-1] = 1
    def ring(hw, y0, y1, z, s=1.):
        x = hw*(1-np.clip((t-.589)/.411, 0, 1)**2.2)**(1/2.2)*(1-.17*np.clip(1-t/.12, 0, 1)**2)
        x[-1] = .06*hw
        y = y0+(y1-y0)*t
        P = np.r_[np.c_[x, y], np.c_[-x[::-1], y[::-1]]]
        m = np.array([0, .056])
        return [(a, b, z) for a, b in m+(P-m)*s]
    Z = [.0003, .004, .010, .022, .032, .041, .049, .0550, .0585, .0600]
    wall = np.array([(.0620, .010, .0970), (.0665, .003, .1040), (.0692, 0, .1070), (.0698, .003, .1077),
                     (.0690, .009, .1070), (.0665, .0145, .1045), (.0620, .0195, .1000), (.0590, .0208, .0975),
                     (.0565, .0218, .0952), (.0545, .0230, .0935)])
    fine = np.unique(np.r_[Z, .016, .027, .0365, .0452, .0522])
    loops = [ring(*[float(np.interp(z, Z, wall[:, i])) for i in range(3)], z) for z in fine]
    loops += [ring(.0528, .0245, .0918, .0597), ring(.0512, .0262, .0902, .0570), ring(.0500, .0275, .0890, .0530),
              ring(.0470, .0300, .0860, .0500)]+[ring(.0470, .0300, .0860, .0500, s) for s in (.6, .15)]
    body = K.loft('radio', loops, dark)
    K.paint(body, black, lambda c, m: m.y < -.35 and .009 < c.z < .047 and abs(c.x) < .060)
    lean = 31.
    face = lambda ob, x, y, z: K.move(K.move(ob, rot=(-lean, 0, 0)), (x, y, z))
    parts = [body, face(K.box('display', (-.036, -.0010, -.0070), (.034, .0014, .0070), K.material('radio_display', (.34, .10, .09), .2), .0004, 1),
                        -.006, .0083, .0315),
             face(K.box('letters', (-.030, -.0007, -.0011), (.030, .0010, .0011), K.material('radio_print', (.62, .60, .60), .5)), -.006, .0030, .0225)]
    badge = K.revolve('badge', [(0, -.0012), (.0072, -.0012), (.0072, .0009), (0, .0009)], K.material('radio_badge', (.55, .56, .57), .4), 24)
    parts.append(K.move(K.move(badge, rot=(90-lean, 0, 0)), (.0415, .0083, .0315)))
    grid = K.box('speaker', (-.012, .0530, .0497), (.0270, .0790, .0504),
                 K.material('radio_speaker', (1, 1, 1), .6, image=_dots(K.TEX/'counter_radio_dots.png')))
    K.box_uv(grid, .037)
    parts.append(grid)
    white = K.material('radio_marks', (.75, .77, .78), .5)
    parts += [K.box('mark', (x-.0035, y-.0009, .0497), (x+.0035, y+.0009, .0503), white) for x in (-.026, .038) for y in (.0400, .0480)]
    return parts


@K.model
def brown_dining_table(L=1.75, W=.99, r=.12):
    """Glossy brown table with rounded corners on two feet with curved legs."""
    wood, edge = K.material('mahogany', (1, 1, 1), .22, image=_mahogany(K.TEX/'counter_mahogany.jpg')), K.material('mahogany_dark', (.20, .085, .04), .35)
    o = K.rounded_rect((0, 0), (L, W), r, 12)
    top = K.extrude('top', o, -.024, 0, wood, .003, 2)
    K.box_uv(top, .55)
    K.paint(top, edge, lambda c, m: abs(m.z) < .5 or m.z < 0)
    parts = [top]
    for i, x in enumerate((.42, 1.33)):
        c = (x, W/2)
        parts.append(K.move(K.revolve(f'post_{i}', [(0, -.60), (.050, -.60), (.060, -.52), (.040, -.44), (.052, -.32),
                (.030, -.20), (.045, -.08), (.075, -.0245), (0, -.0245)], edge, 36), (*c, 0)))
        for k in range(3):
            a = radians(120*k+(0 if i else 60))
            leg = [(.035, -.50), (.12, -.52), (.20, -.60), (.27, -.685), (.36, -DROP+.022)]
            q = [(c[0]+u*cos(a), c[1]+u*sin(a), z) for u, z in K.smooth(leg, 5)]
            parts.append(K.sweep(f'leg_{i}{k}', q, K.rounded_rect((-.016, -.021), (.016, .021), .008, 3), edge, (-sin(a), cos(a), 0)))
    return parts


@K.model
def dining_things():
    """What stands on the table and does not move: a frame of aluminium profile with a black plate, a dark measuring cup, a mug, a bundle of striped cloth, keyboard, mouse, straw hat, jar, bowls."""
    from models.wall_tap import heap
    M = K.material
    alu, black, plate = M('dining_alu', (.74, .75, .77), .35, .7), M('dining_black', (.035, .035, .04), .35), M('dining_plate', (.05, .055, .065), .3)
    parts = []
    put = lambda x, y, turn, *obs: parts.extend(K.move(o, (x, y, 0), (0, 0, turn)) for o in obs)
    # the frame, along x from its near end
    f = [K.box('foot', (0, -.035, .0002), (.300, .035, .040), alu, .002, 2)]
    for i, x in enumerate((.004, .256)):
        f.append(K.box(f'upright_{i}', (x, -.035, .0402), (x+.040, .035, .2838), alu, .002, 2))
        f += [K.box(f'groove_{i}{j}', (x-.0004, y-.004, .045), (x+.0404, y+.004, .280),
                    M('dining_groove', (.30, .31, .33), .5)) for j, y in enumerate((-.016, .016))]
    f.append(K.box('plate', (-.004, -.036, .2840), (.304, .036, .2900), plate, .001, 1))
    for i, x in enumerate((.115, .230)):
        f += [K.box(f'holder_{i}', (x-.032, -.030, .2902), (x+.032, .030, .3000), plate, .001, 1)]+[K.box(f'cheek_{i}{s}',
                    (x-.030, s*.021-.008, .2990), (x+.030, s*.021+.008, .335), plate, .003, 2) for s in (-1, 1)]
    put(.079, .553, 44, *f)
    # measuring cup with its handle
    cup = K.revolve('scoop', [(0, .0002), (.036, .0002), (.045, .055), (.0425, .055), (.034, .004), (0, .004)], black, 48)
    K.join(cup, K.sweep('handle', [(.042, 0, .050), (.070, 0, .052), (.115, 0, .050)],
                        K.rounded_rect((-.007, -.002), (.007, .002), .0015, 2), black, (0, 1, 0)))
    put(.250, .528, -45, cup, K.box('tag', (.075, -.0062, .0532), (.100, .0062, .0545), M('dining_tag', (.78, .80, .50), .6)))
    mug = K.revolve('mug', [(0, .0002), (.036, .0002), (.040, .004), (.041, .105), (.038, .105), (.036, .008), (0, .008)],
                    M('mug_navy', (.045, .045, .075), .15), 48)
    K.join(mug, K.sweep('ear',
                        K.smooth([(.039, 0, .085), (.062, 0, .082), (.069, 0, .055), (.058, 0, .030), (.038, 0, .022)], 6),
                        K.rounded_rect((-.006, -.004), (.006, .004), .003, 3), mug.data.materials[0], (0, 1, 0)))
    put(.385, .600, -50, mug,
        K.move(K.box('spoon', (-.003, -.0012, .012), (.003, .0012, .185), M('spoon_steel', (.75, .75, .76), .25, .8), .001, 1), (.012, 0, 0), (0, 12, 0)))
    # the cloth in a bundle
    line = [(.355, .150), (.372, .112), (.434, .112), (.525, .118), (.560, .165), (.552, .235), (.525, .310), (.470, .340),
            (.420, .325), (.385, .260), (.360, .205)]
    bulge = lambda x, y, s: .096*(1-(1-min(1, 2.*s))**2.6)*(1+.10*sin(38*x+9*y))+.007*sin(70*x-25*y)*min(1, 3*s)
    cloth = heap('towel', [(p[0], p[1]) for p in K.smooth([(*p, 0) for p in line], 4, True)],
                 M('towel_stripes', (1, 1, 1), .95, image=_towel(K.TEX/'counter_towel_stripes.jpg')), bulge)
    K.box_uv(cloth, .16)
    parts.append(cloth)
    parts.append(K.box('keyboard', (.462, .432, .0002), (.592, .860, .016), black, .004, 2))
    keys = M('dining_keys', (.10, .11, .13), .4)
    parts += [K.box('keys', (.474+.021*i, .440, .0162), (.474+.021*i+.018, .852, .0205), keys, .0015, 1) for i in range(5)]
    o = K.oval(0, 0, .031, .055, .055, 2.3, 32)
    mouse = K.loft('mouse', [[(x*q, y*q, z) for x, y in o] for z, q in ((.0002, .90), (.006, 1.), (.018, .97), (.028, .80), (.034, .52), (.036, .20))], black)
    put(.655, .220, 40, mouse)
    wire = [(.690, .262, .004), (.735, .330, .004), (.690, .385, .004), (.640, .330, .004), (.600, .345, .004), (.602, .42, .004)]
    parts.append(K.sweep('mouse_wire', K.smooth(wire, 6), K.oval(0, 0, .002, .002, .002, 2., 8), black, (0, 0, 1)))
    straw = M('straw', (.80, .66, .40), .9)
    hat = K.revolve('hat', [(0, .004), (.080, .004), (.150, .012), (.190, .030), (.191, .035), (.150, .019), (.098, .014),
                            (.092, .060), (.080, .110), (.050, .128), (0, .124)], straw, 56)
    K.paint(hat, M('hat_band', (.42, .30, .16), .8), lambda c, n: np.hypot(c.x, c.y) > .0915 and np.hypot(c.x, c.y) < .097 and .015 < c.z < .055)
    put(1.03, .640, 0, hat)
    put(.780, .445, 0,
        K.revolve('jar', [(0, .0002), (.026, .0002), (.028, .004), (.028, .070), (.020, .080), (0, .080)], M('jar_glass', (.66, .70, .68), .15), 32),
        K.revolve('jar_lid', [(0, .0802), (.022, .0802), (.022, .096), (0, .096)], M('jar_lid', (.70, .71, .73), .3, .7), 32))
    pale = M('dining_pale', (.88, .88, .86), .6)
    crumple = lambda name, x, y, a, b, h, m: heap(name,
            [(x+a*(1+.18*sin(3*t+x*40))*cos(t), y+b*(1+.15*cos(4*t))*sin(t)) for t in np.linspace(0, 2*pi, 40, endpoint=False)],
            m, lambda u, v, s: h*min(1, 2.2*s)*(1+.25*sin(60*u)*cos(55*v)))
    parts += [crumple('paper', .675, .560, .060, .052, .035, pale), crumple('cotton', .845, .395, .055, .060, .045, pale),
              crumple('leaf', .800, .800, .040, .030, .012, M('dining_green', (.45, .68, .42), .7))]
    put(.960, .345, 25, K.box('mint_box', (-.022, -.032, .0002), (.022, .032, .018), M('mint', (.08, .55, .38), .4), .003, 2))
    ball = K.revolve('gourd', [(0, .0002), (.020, .002), (.038, .018), (.043, .040), (.034, .062), (.014, .074), (0, .075)],
                     M('gourd', (.66, .70, .26), .6), 32)
    put(1.090, .345, 0, ball)
    put(.780, .860, 0, K.revolve('tape', [(.030, .0002), (.052, .0002), (.052, .024), (.030, .024)], M('tape_blue', (.12, .22, .52), .6), 40))
    put(.900, .905, 0,
        K.revolve('red_bowl', [(0, .0002), (.045, .0002), (.075, .040), (.0725, .040), (.043, .004), (0, .004)], M('bowl_red', (.80, .10, .06), .4), 48))
    parts += [crumple('fabric', 1.330, .300, .170, .120, .030, M('fabric_tan', (.72, .58, .42), .9)),
              crumple('shoes', 1.440, .660, .110, .130, .050, M('shoes', (.62, .60, .58), .8))]
    return parts


@K.model
def radio_dining_room(tall=1.62):
    """Carpet, blank wall behind the arm's left, the wall with the hutch and three windows, the doorway to a bright living room, the wall beside it with two pictures."""
    M = K.material
    wall, trim, wood = M('dining_wall', (.80, .78, .72), .85), M('dining_trim', (.90, .89, .86), .5), M('chair_wood', (.42, .23, .12), .45)
    sky = M('dining_window', (1, 1, 1), .4, image=_outside(K.TEX/'counter_dining_window.jpg'), emit=1.1)
    F, C = -DROP, tall
    x0, x1, y0, y1 = -1.28, 1.92, -2.70, 2.32
    parts = [K.box('carpet', (x0-.1, y0, F-.03), (5.3, y1+.1, F-.0012), M('carpet', (.60, .56, .50), .97)),
             K.box('mat', (-1.25, -1.9, F-.0010), (.10, .75, F-.0003), M('floor_mat', (.13, .14, .14), .9)),
             K.box('blank_wall', (x0-.08, y0, F), (x0, y1+.08, C), wall), K.box('skirting', (x0+.0002, y0, F+.0002), (x0+.014, y1-.60, F+.12), trim),
             K.box('window_wall', (x0+.0002, y1, F), (5.2, y1+.08, C), wall),
             K.box('ceiling', (x0-.08, y0, C+.0002), (5.3, y1+.08, C+.03), M('dining_ceiling', (.92, .91, .88), .9))]
    parts += [K.box('lamp', (x-.5, y-.35, C-.05), (x+.5, y+.35, C-.0004), M('dining_tube', (1., .985, .95), .5, emit=7.),
                    .008, 2) for x, y in ((.55, 1.15), (.35, -1.0))]
    for i, (a, b) in enumerate(((-.42, .16), (.28, 1.34), (1.46, 1.86))):
        parts += [K.box(f'frame_{i}', (a-.05, y1-.020, .335), (b+.05, y1-.0002, 1.36), trim, .003, 1),
                  K.box(f'pane_{i}', (a, y1-.026, .375), (b, y1-.0202, 1.31), sky),
                  K.box(f'sash_{i}', (a, y1-.034, .83), (b, y1-.0262, .865), trim)]
    # the hutch: base cabinets, drawers, a shelf, glass doors at both ends
    front = 1.86
    parts += [K.box('hutch', (-.95, front, F+.0002), (x1-.02, y1-.036, .055), trim, .004, 2),
              K.box('hutch_top', (-.97, front-.025, .0552), (x1-.02, y1-.036, .085), trim, .004, 2),
              K.box('shelf', (-.95, y1-.16, .300), (x1-.02, y1-.036, .325), trim, .003, 1)]
    knob, glass = M('hutch_knob', (.45, .44, .42), .3, .8), M('hutch_glass', (.30, .33, .32), .15)
    for i in range(5):
        a = -.93+.565*i
        for j, (lo, hi) in enumerate(((-.16, .035), (-.40, -.18), (F+.06, -.42))):
            if i in (0, 4) and j:
                continue
            parts += [K.box(f'drawer_{i}{j}', (a+.012, front-.0162, lo), (a+.55, front-.0002, hi), trim, .004, 2),
                      K.move(K.revolve(f'knob_{i}{j}', [(0, 0), (.012, 0), (.012, .016), (0, .020)], knob, 16), (a+.28, front-.0164, .5*(lo+hi)), (90, 0, 0))]
    for i in (0, 4):
        a = -.93+.565*i
        parts += [K.box(f'door_{i}', (a+.012, front-.0162, F+.06), (a+.55, front-.0002, -.18), trim, .004,
                        2)]+[K.box(f'glass_{i}{k}{m}', (a+.06+.15*k, front-.0170, F+.12+.22*m),
                        (a+.19+.15*k, front-.0163, F+.32+.22*m), glass) for k in range(3) for m in range(2)]
    # the wall with the doorway
    lo, hi, head = -.95, 1.20, 1.45
    parts += [K.box('side_wall', (x1, hi, F), (x1+.12, y1-.0002, C), wall),
              K.box('picture_wall', (x1, y0, F), (x1+.12, lo, C), wall),
              K.box('lintel', (x1, lo+.0002, head), (x1+.12, hi-.0002, C), wall),
              K.box('jamb_1', (x1-.018, lo-.10, F+.0002), (x1-.0002, lo, head+.10), trim, .003, 1),
              K.box('jamb_2', (x1-.018, hi, F+.0002), (x1-.0002, hi+.10, head+.10), trim, .003, 1),
              K.box('skirting_2', (x1-.014, y0, F+.0002), (x1-.0002, lo-.1002, F+.13), trim)]
    for i, y in enumerate((-1.33, -1.86)):
        parts += [K.box(f'picture_{i}', (x1-.022, y-.20, .32), (x1-.0002, y+.20, .93), M('picture_frame', (.10, .07, .05), .4), .003, 1),
                  K.box(f'mat_{i}', (x1-.0240, y-.165, .355), (x1-.0222, y+.165, .895), M('picture_mat', (.86, .83, .74), .7)),
                  K.box(f'print_{i}', (x1-.0255, y-.09, .46), (x1-.0242, y+.09, .79), M('picture_print', (.55, .50, .42), .8))]
    # living room beyond
    blue = M('living_wall', (.52, .66, .70), .8)
    parts += [K.box('living_back', (5.2, y0, F), (5.3, y1+.08, C), blue),
              K.box('living_pane', (5.17, -2.3, -.02), (5.1998, .35, 1.25), M('living_window', (1, 1, 1), .4, emit=1.7)),
              K.box('sofa', (4.1, -1.9, F+.0002), (4.95, .15, -.36), M('sofa', (.10, .11, .15), .9), .05, 3),
              K.box('sofa_back', (4.72, -1.9, -.3598), (4.95, .15, .02), M('sofa', (.10, .11, .15), .9), .05, 3)]
    # dining chairs by the hutch and by the doorway
    for i, (x, y, a) in enumerate(((1.18, 1.52, 0), (2.90, .95, 100))):
        c = [K.box('seat', (-.22, -.40, -.32), (.22, .02, -.28), wood, .01, 2)]+[K.box('chair_leg',
                   (u-.017, v-.017, F+.0002), (u+.017, v+.017, -.3202), wood, .003, 1) for u in (-.19, .19) for v in (-.37,
                   .0)]
        c += [K.box('stile', (u-.016, .0, -.2798), (u+.016, .03, .215), wood, .004, 1) for u in (-.20, .20)]+[K.box('crest',
                    (-.22, .0, .2152), (.22, .03, .275), wood, .012, 3)]+[K.box('splat', (u-.012, .006, -.2798),
                    (u+.012, .022, .2150), wood, .003, 1) for u in (-.09, 0, .09)]
        parts += [K.move(o, (x, y, 0), (0, 0, a)) for o in c]
    return parts


# the same room on the same day at 15h, seen the other way: the arm stands at the table's short side, x runs along the table away from it, y across; z = 0 the table's top, origin under the arm
def _terry(path, lo, hi, stripes=False, n=1024):
    """Tan terry cloth over the rectangle lo..hi in metres: loops, soft folds as light and shade, and woven lines near the end at low y."""
    w, h = hi[0]-lo[0], hi[1]-lo[1]
    m = round(n*h/w)
    g = .55*_noise(m, n, (m//4, n//4), 11)+.45*_noise(m, n, (m//9, n//9), 12)
    fold = _noise(m, n, (max(4, round(h/.075)), max(3, round(w/.22))), 13)
    im = np.array([.97, .755, .52])*(.78+.24*g+.18*(fold-.5))[..., None]
    if stripes:
        y = hi[1]-(np.arange(m)+.5)/m*h
        for k in range(9):
            im[abs(y-lo[1]-.012-.0125*k) < .0011] *= .72
    return _save(path, im)


@K.model
def dining_spice_jar(h=.0220, top=.0985):
    """Square clear spice jar, 4.4 cm wide, 10 high, white sifter cap, a paper label on two sides; drawn as pale solid glass. Stands on z = 0, the labels at -y and +y. Mesh points every 4 to 5 mm on its sides."""
    glass = K.material('spice_glass', (.74, .73, .64), .12)
    white, paper = K.material('spice_cap', (.88, .88, .84), .45), K.material('spice_label', (.86, .86, .82), .6)
    print_ = K.material('spice_print', (.17, .20, .17), .6)
    n = 80
    def ring(a, r, z):
        o = K.subdivide(K.rounded_rect((-a, -a), (a, a), r, 4), .0044)
        o = np.array(o)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(np.r_[o, o[:1]], axis=0).T))]
        return o, d, z
    base = np.array(ring(h, .0050, 0)[0])
    m = len(base)
    ang = np.arctan2(base[:, 1], base[:, 0])
    sq = lambda s, z: [(x*s, y*s, z) for x, y in base]
    ci = lambda r, z, k=1.: [((1-k)*x+k*r*cos(a), (1-k)*y+k*r*sin(a), z) for (x, y), a in zip(base, ang)]
    Z = np.linspace(.0035, .0765, 18)
    loops = [sq(.5, .0006), sq(.90, .0000), sq(.965, .0008)]+[sq(1, z) for z in Z]+[ci(.0212, .0790, .55), ci(.0196, .0806, .9), ci(.0184, .0818)]
    for z in (.0835, .0868, .0901):
        loops += [ci(.0184, z), ci(.0193, z+.0009), ci(.0184, z+.0018)]
    loops += [ci(.0182, .0935), ci(.0060, .0935)]
    jar = K.loft('jar', loops, glass)
    K.paint(jar, paper, lambda c, q: abs(q.y) > .9 and abs(c.x) < .0165 and .012 < c.z < .061)
    K.paint(jar, print_, lambda c, q: q.y > .9 and abs(c.x) < .0135 and .016 < c.z < .026)
    K.paint(jar, print_, lambda c, q: q.y < -.9 and abs(c.x) < .0095 and .030 < c.z < .055)
    cap = K.revolve('cap', [(0, .0938), (.0193, .0938), (.0198, .0943), (.0198, top-.0012), (.0188, top-.0002), (.0120, top), (0, top)], white, 48)
    parts = [jar, cap]
    hole = K.material('spice_hole', (.40, .36, .30), .8)
    K.join(cap, K.revolve('hole', [(0, top-.0004), (.0011, top-.0004), (.0011, top+.00015), (0, top+.00015)], hole, 8))
    for r, k in ((.0055, 3), (.0115, 7)):
        for i in range(k):
            a = 2*pi*i/k
            K.join(cap, K.move(K.revolve('hole', [(0, top-.0004), (.0011, top-.0004), (.0011, top+.00015), (0, top+.00015)], hole, 8),
                               (r*cos(a), r*sin(a), 0)))
    return parts


@K.model
def table_towel(L=.488, W=.80, r=.12, t=.0045):
    """Big tan towel over the near end of brown_dining_table (the table's own frame): flat on it, hanging down over the short side and round the corner."""
    lie = _terry(K.TEX/'counter_terry.jpg', (0, 0), (L, W), True)
    top = K.material('terry', (1, 1, 1), .97, image=lie)
    side = K.material('terry_side', (1, 1, 1), .97, image=_terry(K.TEX/'counter_terry_side.jpg', (0, 0), (.4, .4), n=512))
    e, i = .0052, .030
    arc = lambda q: [(r-q*cos(a), r-q*sin(a)) for a in np.linspace(0, pi/2, 13)]
    plate = K.extrude('towel', [(L, i), (L, W), (i, W)]+arc(r-i), .0002, t, top, .0008, 1)
    K.fit_uv(plate, (0, 0), (L, W))
    path = [(0, y, (-1, 0)) for y in np.linspace(W, r, 14)]+[(r-r*cos(a), r-r*sin(a),
             (-cos(a), -sin(a))) for a in np.linspace(0, pi/2, 13)[1:]]+[(x, 0, (0, -1)) for x in np.linspace(r, L, 10)[1:]]
    loops = []
    for k, (x, y, n) in enumerate(path):
        far = max(0, (x-.03)/(L-.03)) if y < r else 0
        drop = .36*(1-far)**.8+.012
        wave = 0
        s = [(-i+.0002, .0002), (-i+.0002, t), (-.004, t), (.0006, t-.0007), (.0035, t-.0028), (e, -.0010),
             (e+.4*wave, -.4*drop), (e+wave, -drop), (.0008+wave, -drop), (.0008+.4*wave, -.4*drop), (.0008, -.0010),
             (.0008, .0002)]
        loops.append([(x+n[0]*u, y+n[1]*u, z) for u, z in s])
    hang = K.loft('towel_side', loops, side)
    K.box_uv(hang, .4)
    return [plate, hang]


@K.model
def dining_doors(tall=1.72):
    """The dining room from the table's short side, origin under the arm: the white hutch under windows on the right, a blank wall with two openings (kitchen) ahead, a wall with a doorway, an open door and pictures on the left."""
    M = K.material
    wall, trim, wood = M('dining_wall', (.80, .78, .72), .85), M('dining_trim', (.90, .89, .86), .5), M('chair_wood', (.42, .23, .12), .45)
    sky, seat = M('dining_window', (1, 1, 1), .4, image=_outside(K.TEX/'counter_dining_window.jpg'), emit=1.5), M('chair_stripes', (.66, .58, .48), .8)
    F, C = -DROP, tall
    x0, x1, y0, y1, far = -1.9, 3.0, -1.95, 2.62, 4.6
    parts = [K.box('carpet', (x0-.1, y0-.1, F-.03), (far, 4.4, F-.0012), M('carpet', (.60, .56, .50), .97)),
             K.box('mat', (2.20, -.75, F-.0010), (2.93, .43, F-.0003), M('floor_mat', (.13, .14, .14), .9)),
             K.box('ceiling', (x0-.1, y0-.1, C+.0002), (far, 4.4, C+.03), M('dining_ceiling', (.92, .91, .88), .9)),
             K.box('arm_wall', (x0-.08, y0, F), (x0, y1+.08, C), wall), K.box('window_wall', (x0-.08, y0-.08, F), (far, y0-.0002, C), wall)]
    parts += [K.box('lamp', (x-.35, y-.5, C-.05), (x+.35, y+.5, C-.0004), M('dining_tube', (1., .985, .95), .5, emit=7.),
                    .008, 2) for x, y in ((.55, -.95), (.75, 1.35))]
    # ahead: blank wall, two openings, the kitchen
    k0, k1, d0, d1, head = .78, 1.42, 1.76, 2.20, 1.42
    parts += [K.box('blank_wall', (x1, y0, F), (x1+.12, k0, C), wall), K.box('pier', (x1, k1, F), (x1+.12, d0, C), wall),
              K.box('pier_2', (x1, d1, F), (x1+.12, y1+.08, C), wall),
              K.box('skirting', (x1-.014, y0+.0002, F+.0002), (x1-.0002, k0-.1002, F+.12), trim)]
    parts += [K.box('lintel', (x1, a+.0002, head), (x1+.12, b-.0002, C), wall) for a, b in ((k0, k1), (d0, d1))]
    for i, (a, b) in enumerate(((k0, k1), (d0, d1))):
        parts += [K.box(f'jamb_{i}{j}', (x1-.018, y, F+.0002), (x1-.0002, y+.095, head), trim, .003,
                        1) for j, y in enumerate((a-.095, b))]+[K.box(f'head_{i}', (x1-.018, a-.095, head+.0002),
                        (x1-.0002, b+.095, head+.10), trim, .003, 1)]
    parts += [K.box('kitchen_wall', (far-.1, y0, F), (far, 3.0, C), M('kitchen_wall', (.86, .84, .76), .8)),
              K.box('hall_wall', (x1+.1202, d0-.10, F), (far-.1002, d0-.02, C), wall),
              K.box('counter', (far-.70, .2, F+.0002), (far-.1002, 1.60, .10), trim, .004, 2),
              K.box('uppers', (far-.45, .75, .62), (far-.1002, 1.60, 1.45), trim, .004, 2),
              K.box('kitchen_lamp', (3.5, .9, C-.05), (4.1, 1.5, C-.0004), M('dining_tube', (1., .985, .95), .5, emit=7.), .008, 2),
              K.box('stove', (far-.68, .72, .1002), (far-.20, 1.05, .22), M('dining_black', (.035, .035, .04), .35), .01, 2)]
    # left: doorway to a bright blue room, the open door, pictures
    a, b = 1.04, 1.86
    parts += [K.box('picture_wall', (x0, y1, F), (a, y1+.08, C), wall),
              K.box('corner_wall', (b, y1, F), (x1-.0002, y1+.08, C), wall),
              K.box('door_lintel', (a+.0002, y1, head), (b-.0002, y1+.08, C), wall),
              K.box('door_jamb_1', (a-.095, y1-.018, F+.0002), (a, y1-.0002, head), trim, .003, 1),
              K.box('door_jamb_2', (b, y1-.018, F+.0002), (b+.095, y1-.0002, head), trim, .003, 1),
              K.box('door_head', (a-.095, y1-.018, head+.0002), (b+.095, y1-.0002, head+.10), trim, .003, 1),
              K.box('skirting_2', (x0+.0002, y1-.014, F+.0002), (a-.0952, y1-.0002, F+.12), trim),
              K.box('blue_wall', (.2, 4.2, F), (2.98, 4.3, C), M('living_wall', (.52, .66, .70), .8)),
              K.box('blue_side', (.1, y1+.0802, F), (.1998, 4.3, C), M('living_wall', (.52, .66, .70), .8)),
              K.box('blue_window', (.75, 4.17, .10), (1.35, 4.1998, 1.1), M('living_window', (1, 1, 1), .4, emit=1.7)),
              K.box('blue_table', (1.05, 3.55, .0), (1.55, 3.95, .03), M('tray_table', (.70, .56, .38), .5), .003, 1)]
    leaf = [K.box('leaf', (.004, -.040, F+.006), (.800, -.002, head-.02), trim, .003, 1)]+[K.box(f'panel_{i}', (.10, -.0445,
                           lo), (.70, -.0402, hi), trim, .004, 1) for i, (lo, hi) in enumerate(((F+.18, -.02),
                           (.12, 1.28)))]+[K.move(K.revolve('door_knob',
                           [(0, 0), (.012, 0), (.012, .03), (.026, .04), (.022, .062), (0, .066)],
                           M('hutch_knob', (.45, .44, .42), .3, .8), 20), (.735, -.0402, .02), (90, 0, 0))]
    parts += [K.move(o, (b+.10, y1-.05, 0), (0, 0, -8)) for o in leaf]
    frame, mount, pic = M('picture_frame', (.20, .13, .09), .4), M('picture_mat', (.86, .83, .78), .7), M('picture_print', (.55, .50, .42), .8)
    for i, (x, z, u, v) in enumerate(((.30, .98, .17, .25), (.30, .40, .17, .23), (.72, .66, .13, .12))):
        parts += [K.box(f'picture_{i}', (x-u, y1-.022, z-v), (x+u, y1-.0002, z+v), frame, .003, 1),
                  K.box(f'mount_{i}', (x-u+.022, y1-.0240, z-v+.022), (x+u-.022, y1-.0222, z+v-.022), mount),
                  K.box(f'print_{i}', (x-.5*u, y1-.0255, z-.4*v), (x+.5*u, y1-.0242, z+.4*v), pic)]
    # right: drawers between two cabinets with glass doors, a shelf, windows
    front, knob, dark = -1.42, M('hutch_knob', (.45, .44, .42), .3, .8), M('hutch_glass', (.30, .33, .32), .15)
    parts += [K.box('drawers', (.402, y0+.0002, F+.0002), (1.758, front, .060), trim, .004, 2),
              K.box('drawers_top', (.402, y0+.0002, .0602), (1.758, front+.025, .090), trim, .004, 2),
              K.box('cabinet_l', (1.76, y0+.0002, F+.0002), (2.97, front, .30), trim, .004, 2),
              K.box('cabinet_l_top', (1.74, y0+.0002, .3002), (2.985, front+.02, .33), trim, .004, 2),
              K.box('cabinet_r', (-.95, y0+.0002, F+.0002), (.40, front, .30), trim, .004, 2),
              K.box('cabinet_r_top', (-.97, y0+.0002, .3002), (.42, front+.02, .33), trim, .004, 2),
              K.box('shelf', (.4202, y0+.0002, .300), (1.738, y0+.18, .325), trim, .003, 1)]
    for i in range(2):
        for j, (lo, hi) in enumerate(((-.12, .040), (-.35, -.14), (F+.06, -.37))):
            x = .415+.67*i
            parts += [K.box(f'drawer_{i}{j}', (x, front+.0002, lo), (x+.655, front+.0162, hi), trim, .004,
                            2)]+[K.move(K.revolve(f'knob_{i}{j}', [(0, 0), (.012, 0), (.012, .016), (0, .020)], knob, 16),
                            (x+u, front+.0164, .5*(lo+hi)), (-90, 0, 0)) for u in (.12, .535)]
    for i, x in enumerate((1.80, 2.38, -.90, -.25)):
        parts.append(K.box(f'glass_door_{i}', (x, front+.0002, F+.10), (x+.56, front+.0162, .27), trim, .004, 2))
        parts += [K.box(f'glass_{i}{k}{m}', (x+.06+.15*k, front+.0163, z), (x+.195+.15*k, front+.0172, z+h),
                        dark) for k in range(3) for m, (z, h) in enumerate(((-.58, .60), (.05, .17)))]
    for i, (a, b) in enumerate(((.46, 1.72), (1.86, 2.40), (-.80, .22))):
        parts += [K.box(f'frame_{i}', (a-.05, y0+.0002, .42), (b+.05, y0+.020, 1.50), trim, .003, 1),
                  K.box(f'pane_{i}', (a, y0+.0202, .47), (b, y0+.026, 1.45), sky)]
    # chairs: one before the right cabinet, one by the pictures
    for i, (x, y, a) in enumerate(((.12, -.95, 176), (.36, 2.10, 8))):
        c = [K.box('seat', (-.22, -.40, -.33), (.22, .02, -.29), seat, .012, 2)]+[K.box('chair_leg',
                   (u-.017, v-.017, F+.0002), (u+.017, v+.017, -.3302), wood, .003, 1) for u in (-.19, .19) for v in (-.37,
                   .0)]
        c += [K.box('stile', (u-.016, .0, -.2898), (u+.016, .03, .215), wood, .004, 1) for u in (-.20, .20)]+[K.box('crest',
                    (-.22, .0, .2152), (.22, .03, .275), wood, .012, 3)]+[K.box('splat', (u-.010, .006, -.2898),
                    (u+.010, .022, .2150), wood, .003, 1) for u in (-.09, -.03, .03, .09)]
        parts += [K.move(o, (x, y, 0), (0, 0, a)) for o in c]
    return parts
