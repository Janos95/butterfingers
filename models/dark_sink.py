"""a drawer beside a fridge, knobs of stoves and washing machines, taps."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


# The laundry of 30 October 2023 (TRI). Axes of all its models: x to the wall, y to the left along the machines, z = 0 the top of the left machine; origin: front right corner of the foot of its panel.
LEFT, RIGHT, FOOT = 16., 23.5, (-.018, -.102, -.008)      # how far the two panels lean back (degrees); the front left corner of the right panel


def _lens(t, wide=.0067, back=-.0215, tip=.0225):
    """Half width of a washer knob's blade at t along it."""
    if t < -.010:
        return wide*np.sqrt(max(0., 1-((t+.010)/(back+.010))**2))
    return wide if t < .002 else .0012+(wide-.0012)*(1-((t-.002)/(tip-.002))**1.6)


def _blade_knob(name, pointer, r=.0220, disc=.0120, top=.0345, fine=True):
    """White knob on z = 0: a disc and across it a blade with one round and one pointed end; pointer: where the pointed end looks, in degrees to the left from up (up is +x, left +y)."""
    white, blue = K.material('dark_sink_knob_white', (.80, .81, .80), .28), K.material('dark_sink_knob_blue', (.10, .14, .20), .5)
    d = K.revolve(name, [(0, .0004), (r+.0020, .0004), (r+.0020, .0035), (r, .0050), (r-.0008, disc-.0015), (r-.0040, disc), (0, disc)], white, 40)
    n = 18 if fine else 10
    ts = -.0215+.0440*(1-np.cos(np.linspace(0, np.pi, n)))/2
    side = [(t, _lens(t)) for t in ts]
    side[0], side[-1] = (ts[0], .0008), (ts[-1], .0010)
    ring = [(t, w) for t, w in side]+[(t, -w) for t, w in side[::-1]]
    rows = []
    for z in np.linspace(disc-.0015, top, 6 if fine else 3):
        u = (z-disc)/(top-disc)
        k = 1+.55*max(0., .45-u)/.45                      # wider at its foot
        c = 1-.03*max(0., (u-.85)/.15)
        rows.append([(t*c, w*k*c, z) for t, w in ring])
    K.join(d, K.loft('blade', rows, white))
    K.join(d, K.box('mark', (-.012, -.0085, disc-.0004), (.010, -.0062, disc+.0052), blue, .0004, 1))
    d.name = name
    return K.move(d, rot=(0, 0, pointer))


def _round_knob(name, pointer, r=.0245, high=.0270, line=(.80, .80, .78)):
    """Dark round knob with a steel ring and a grey face on z = 0; pointer as above."""
    black, steel = K.material('dark_sink_knob_black', (.030, .030, .032), .4), K.material('dark_sink_ring', (.72, .72, .72), .22, .9)
    face = K.material('dark_sink_face', (.20, .20, .205), .3, .4)
    q = r-.0012
    k = K.revolve(name, [(0, .0004), (q-.001, .0004), (q-.0006, .0045), (q-.0004, .0090), (q-.0002, .0135), (q, high-.0085),
                         (r-.0002, high-.0080), (r, high-.0045), (r-.0002, high-.0010), (r-.0012, high), (r-.0032, high),
                         (r-.0034, high-.0008), (0, high-.0008)], black, 56)
    K.paint(k, steel, lambda c, n: c.z > high-.0084 and c.xy.length > r-.0033)
    K.paint(k, face, lambda c, n: c.z > high-.0010 and c.xy.length < r-.0033)
    K.join(k, K.box('line', (.30*r, -.0009, high-.0012), (r-.0040, .0009, high-.0003), K.material(f'dark_sink_line_{line[2]:.2f}', line, .4)))
    k.name = name
    return K.move(k, rot=(0, 0, pointer))


def _amana(path, w=1950, h=510):
    """Print of the left machine's panel, 650 x 170 mm, 3 px per mm; seen from before it."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (w, h), (176, 173, 160))
    d, ink = ImageDraw.Draw(im), (62, 64, 68)
    font = lambda s: ImageFont.load_default(s)
    at = lambda v, z: (w+3e3*(-v)-0, h-3e3*z)              # v: m to the left of the right end (negative of the way from it)
    x = lambda v: w-3e3*v
    for v, text, part in ((.4955, 'TEMPERATURE', (('HOT', -75), ('WARM', -30), ('WARM', 15), ('COLD', 60))),
                          (.4025, 'LOAD SIZE', (('SMALL', -80), ('MEDIUM', -40), ('LARGE', 5), ('SUPER', 55)))):
        cx, cy = x(v), h-3e3*.096
        d.text((cx, cy-122), text, fill=ink, font=font(24), anchor='mm')
        for i in range(4):
            d.arc((cx-84, cy-84, cx+84, cy+84), -160+42*i, -124+42*i, fill=(120, 122, 122), width=9)
        for (t, a) in part:
            a = radians(a)
            d.text((cx+118*sin(a), cy-100*cos(a)), t, fill=ink, font=font(15), anchor='mm')
    cx, cy = x(.116), h-3e3*.092
    for i in range(14):
        d.arc((cx-128, cy-128, cx+128, cy+128), 10+25*i, 29+25*i, fill=(48, 62, 78) if i % 5 < 3 else (118, 120, 120), width=16)
    for i, t in enumerate(('NORMAL', 'SOAK', 'DELICATE', 'RINSE', 'OFF', 'SPIN')):
        a = radians(60*i+20)
        d.text((cx+180*sin(a), cy-152*cos(a)), t, fill=ink, font=font(17), anchor='mm')
    d.ellipse((x(.385)-45, h-105, x(.385)+45, h-65), fill=(150, 140, 110), outline=(90, 84, 60), width=4)
    d.text((x(.30), h-70), 'SUPER CAPACITY PLUS', fill=ink, font=font(18), anchor='mm')
    d.text((x(.55), h-40), 'COMMERCIAL QUALITY WASHER', fill=ink, font=font(24), anchor='mm')
    d.text((x(.245), h-370), 'EXTRA RINSE', fill=ink, font=font(18), anchor='mm')
    d.rectangle((x(.245)-14, h-320, x(.245)+14, h-268), fill=(205, 204, 196), outline=(120, 118, 110), width=3)
    im.save(path)
    return path


def _whirl(path, w=2220, h=555):
    """Print of the right machine's panel, 740 x 185 mm, 3 px per mm."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (w, h), (150, 152, 150))
    d, ink = ImageDraw.Draw(im), (58, 60, 62)
    font = lambda s: ImageFont.load_default(s)
    d.text((150, h-70), 'Whirlpool', fill=ink, font=font(48), anchor='mm')

    def scale(x, z, r, words, title):
        y = h-3e3*z
        d.text((x, y-r-62), title, fill=ink, font=font(19), anchor='mm')
        for a, t in words:
            a = radians(a)
            d.ellipse((x+(r+10)*sin(a)-4, y-(r+10)*cos(a)-4, x+(r+10)*sin(a)+4, y-(r+10)*cos(a)+4),
                                      outline=ink, width=2)
            d.text((x+(r+42)*sin(a), y-(r+28)*cos(a)), t, fill=ink,
                                      font=font(17), anchor='mm')
    scale(606, .116, 76, ((-49, 'Off'), (-12, '90 Min'), (49, 'On')), 'WRINKLE SHIELD')
    scale(1068, .121, 108, ((-95, 'OFF'), (-60, '70'), (-35, '60'), (-10, '40'), (15, '20'), (50, 'Damp'), (85, 'Cool'), (120, 'OFF')), 'Timed Dry')
    scale(1530, .118, 76, ((-45, 'Low'), (0, 'Med'), (45, 'High')), 'TEMPERATURE')
    scale(1830, .115, 76, ((-45, 'Off'), (0, 'Low'), (45, 'Loud')), 'SIGNAL')
    im.save(path)
    return path


DIALS = (('first', .202, .116, .0245, .0270, 14.), ('second', .356, .121, .0340, .0330, -80.),
         ('third', .510, .118, .0245, .0270, 30.), ('fourth', .610, .115, .0245, .0270, -20.))


@K.model
def machines(ground=-.93):
    """Two white machines side by side: left a washer with a leaning beige panel, two blade knobs and a timer; right a dryer whose steel grey panel is an arch with four round knobs.
    Joints washer_first, washer_second (from the left) and dryer_first turn about the panel's normal; plus is to the left, 0 is where they stand in the recordings before the hand comes."""
    white, seam = K.material('dark_sink_enamel', (.80, .82, .83), .2), K.material('dark_sink_seam', (.25, .25, .24), .6)
    dark = K.material('dark_sink_under', (.08, .08, .085), .6)
    fx, fy, fz = FOOT
    parts = [K.box('washer', (-.555, -.022, ground+.03), (.142, .662, 0), white, .014, 3),
             K.box('dryer', (-.515+fx, -.728+fy, ground+.03), (.175, .020+fy, fz), white, .014, 3),
             K.box('foot_0', (-.52, .02, ground), (.12, .62, ground+.0298), dark), K.box('foot_1', (-.50, -.79, ground), (.14, -.12, ground+.0298), dark)]
    for (a, b, c, d), z in (((-.475, .057, -.060, .515), 0.), ((-.45, -.76, -.10, -.165), fz)):       # the lids' seams
        parts += [K.box('lid_seam', p, q, seam) for p, q in (((a, b, z+.0002), (a+.003, d, z+.0008)),
                        ((c, b, z+.0002), (c+.003, d, z+.0008)), ((a+.0032, b, z+.0002), (c-.0002, b+.003, z+.0008)),
                        ((a+.0032, d-.003, z+.0002), (c-.0002, d, z+.0008)))]
    parts.append(K.box('trough', (-.040, .010, .0002), (-.0004, .640, .0012), K.material('dark_sink_trough', (.42, .39, .32), .5)))
    # left panel: one section all along, its front leaning by LEFT, a rounded top
    t = np.tan(radians(LEFT))
    sec = [(0, .0014)]+[(t*z, z) for z in np.linspace(.01, .150, 8)]+[(.0520, .1605), (.0640, .1665), (.0800, .1690),
            (.1150, .1690), (.1230, .1650), (.1270, .1560), (.1300, .0014)]
    ends = [(-.0040, .955), (.0, 1.)]+[(y, 1.) for y in np.linspace(.05, .60, 12)]+[(.6480, 1.), (.6520, .955)]
    parts.append(K.loft('panel_washer', [[(.065+(x-.065)*s, y, .0014+(z-.0014)*s) for x, z in sec] for y, s in ends], white))
    out = np.array([-cos(radians(LEFT)), 0, sin(radians(LEFT))])
    face = K.box('print', (.004, .004, 0), (.150, .644, .0005), K.material('dark_sink_print', rough=.4, image=_amana(K.TEX/'dark_sink_amana.png')))
    K.fit_uv(face, (.004, 0), (.150, .65), (0, 1))
    uv = face.data.uv_layers['UVMap'].data
    for f in face.data.polygons:                          # x up the panel, y to the left: the picture's right is y = 0
        for li in f.loop_indices:
            p = face.data.vertices[face.data.loops[li].vertex_index].co
            uv[li].uv = 1-p.y/.65, p.x/.170
    turn = (0, -(90-LEFT), 0)
    parts.append(K.move(face, tuple(out*.0003+np.array([0, 0, .0014])), turn))
    up = np.array([sin(radians(LEFT)), 0, cos(radians(LEFT))])
    joints = {}

    def place(k, y, w, foot, out, up, turn, name=None):
        p = np.array(foot)+up*w+np.array([0, y, 0])+out*.0010
        K.move(k, rot=turn)
        if name is None:
            return K.move(k, tuple(p))
        joints[name] = K.hinged(k, tuple(float(q) for q in p), (radians(-150), radians(150)), 0., tuple(float(q) for q in out))
        k.name = name
        return k
    moving = []
    for name, y in (('washer_first', .4955), ('washer_second', .4025)):
        moving.append(place(_blade_knob(name, -73.), y, .096, (0, 0, .0014), out, up, turn, name))
    parts.append(place(_blade_knob('timer', -40., r=.0330, disc=.016, top=.040, fine=False), .116, .092, (0, 0, .0014), out, up, turn))
    # right panel: an arch leaning by RIGHT
    arch = [(0, 0), (-.003, .060), (-.012, .100), (-.026, .128), (-.045, .148), (-.090, .168), (-.200, .180), (-.370, .184),
            (-.550, .181), (-.645, .162), (-.690, .130), (-.720, .085), (-.735, .040), (-.740, 0)]
    out, up, turn = np.array([-cos(radians(RIGHT)), 0, sin(radians(RIGHT))]), np.array([sin(radians(RIGHT)), 0, cos(radians(RIGHT))]), (0, -(90-RIGHT), 0)
    front = [tuple(np.array([fx, fy+y, fz+.0004])+up*w) for y, w in arch]
    back = [(.150, y, z) for _, y, z in front]
    mid = [tuple(np.array(p)+(np.array(q)-p)*.10) for p, q in zip(front, back)]
    parts.append(K.loft('panel_dryer', [back, mid, front], white))
    ob = K.extrude('print_2', [(.972*(w-.09)+.0905, .985*(y+.370)-.370) for y, w in arch][::-1], 0, .0005,
                   K.material('dark_sink_print_2', rough=.35, metal=.25, image=_whirl(K.TEX/'dark_sink_whirl.png')))
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            uv[li].uv = -p.y/.74, p.x/.185
    parts.append(K.move(ob, tuple(np.array([fx, fy, fz+.0004])+out*.0003), turn))
    for name, y, w, r, high, a in DIALS:
        k = _round_knob(f'dryer_{name}', -a if name == 'first' else a, r, high, (.75, .30, .10) if name == 'second' else (.80, .80, .78))
        if name == 'first':
            moving.append(place(k, fy-y, w, (fx, 0, fz), out, up, turn, 'dryer_first'))
        else:
            parts.append(place(k, fy-y, w, (fx, 0, fz), out, up, turn))
    return K.cut_up(parts)+moving, joints


# The white gas stove of 4 January 2024 (TRI): x from its front edge to the wall, y to the left, z = 0 the top of the wires a pan stands on (as white_gas_stove).
DIAL_AT, LEAN = (-.091, .186), 14.6                       # the oven's dial on the back panel (y, z); how far the panel leans back


def _png(path, a):
    from PIL import Image
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path)
    return path


# The dark kitchen of 4 December 2023 (TRI): x to the wall, y to the left along it, z = 0 the top of the counter; origin: the middle of the tap's foot.
def _slate(path, w=1024, h=512):
    rng = np.random.default_rng(111)
    a, k = np.zeros((h, w, 3)), 64                        # bricks 128 x 64 px = 150 x 75 mm
    tones = np.array([[62, 58, 52], [48, 50, 54], [78, 66, 52], [70, 52, 48], [44, 46, 44], [86, 78, 64], [58, 48, 50]])
    for i in range(h//k):
        for j in range(w//128+1):
            t = tones[rng.integers(7)]*rng.uniform(.8, 1.15)
            x0 = j*128-(i % 2)*64
            a[i*k:(i+1)*k, max(0, x0):max(0, x0+128)] = t
    n = rng.normal(size=(h//8, w//8))
    a *= 1+.10*np.kron(n, np.ones((8, 8)))[..., None]
    a *= 1+.05*rng.normal(size=(h, w, 1))
    for i in range(h//k):
        a[i*k:i*k+3] = (40, 38, 35)
        a[i*k:(i+1)*k, (np.arange(0, w, 128)+(64 if i % 2 else 0))[:, None] % w+np.arange(3)] = (40, 38, 35)
    return _png(path, a)


def _dark_stone(path, n=512):
    rng = np.random.default_rng(112)
    a = np.zeros((n, n))
    for s, g in ((4, .5), (16, .35), (64, .25)):
        q = rng.normal(size=(n//s, n//s))
        a += g*np.kron(q, np.ones((s, s)))
    a = sum(np.roll(a, (i, j), (0, 1)) for i in range(-2, 3) for j in range(-2, 3))/25
    return _png(path, np.array([50, 52, 44.])*(1+.75*a[..., None])+np.array([10, 9, 5.]))


def _garden(path, w=768, h=512):
    rng = np.random.default_rng(113)
    a = np.zeros((h, w))
    for s, g in ((64, .6), (16, .4), (8, .3)):
        a += g*np.kron(rng.normal(size=(h//s, w//s)), np.ones((s, s)))
    a = sum(np.roll(a, (i, j), (0, 1)) for i in range(-6, 7, 3) for j in range(-6, 7, 3))/25
    return _png(path, np.array([196, 226, 226.])+a[..., None]*np.array([60, 34, 44.]))


@K.model
def dark_tap(open_=16.4, most=27.):
    """Dark bronze sink tap: a column, a high curved spout and one lever on top. `lever`: degrees above shut (0, the stop below), starts `open_`."""
    bronze, shine = K.material('dark_sink_bronze', (.115, .10, .095), .28, .75), K.material('dark_sink_bronze_rim', (.30, .20, .13), .25, .85)
    col = K.revolve('column', [(0, .0003), (.0290, .0003), (.0290, .006), (.0245, .012), (.0235, .060), (.0235, .118),
                               (.0250, .121), (.0250, .125), (.0235, .128), (.0235, .198), (.0275, .203), (.0275, .209),
                               (.0240, .212), (.0222, .234), (.0195, .2375), (0, .2385)], bronze, 56)
    K.paint(col, shine, lambda c, n: .2335 < c.z < .2376 and c.xy.length > .018)
    az = radians(166.5)
    w = lambda r, z: (r*cos(az), r*sin(az), z)
    pipe = K.smooth([w(.004, .150), w(.045, .184), w(.095, .232), w(.140, .262), w(.180, .270), (*w(.214, .258)[:2], .256), w(.232, .228), w(.235, .204)], 5)
    spout = K.sweep('spout', pipe, K.circle(.0112, 20), bronze, up=(-sin(az), cos(az), 0))
    parts = [K.join(col, spout), K.move(K.revolve('nose', [(0, 0), (.0135, 0), (.0135, .020), (.0115, .024), (0, .024)], bronze, 28), w(.2355, .180))]
    u = np.array([cos(radians(205.5)), sin(radians(205.5)), 0.])
    side, high = np.array([-u[1], u[0], 0.]), .213        # the ball in the column about which it tips
    line = K.smooth([(-.002, .2500), (.012, .2580), (.034, .2700), (.060, .2815), (.086, .2905), (.112, .2965)], 4)
    line = [np.array(p) for p in line]
    loops = []
    for i, p in enumerate(line):
        d = line[min(i+1, len(line)-1)]-line[max(i-1, 0)]
        d = d/np.linalg.norm(d)
        f = i/(len(line)-1)
        a = np.interp(f, (0, .12, .45, .8, .97, 1), (.0060, .0110, .0070, .0100, .0112, .0095))
        b = np.interp(f, (0, .12, .45, .8, 1), (.0045, .0085, .0052, .0045, .0032))
        nrm = np.array([-d[1], d[0]])
        loops.append([tuple(u*(p[0]+nrm[0]*b*s)+side*a*c+np.array([0, 0, p[1]-high+nrm[1]*b*s])) for c, s in K.circle(1., 20)])
    lever = K.loft('lever', loops, bronze)
    axis = np.cross(u, [0, 0, 1.])
    joints = dict(lever=K.hinged(lever, (0, 0, high), (0., radians(most)), radians(open_), tuple(float(q) for q in axis)))
    lever.name = 'lever'
    return parts+[lever], joints


@K.model
def dark_sink(ground=-.86):
    """Counter of dark stone with a white sink let in from below, wall of slate, window with sill, plants and soap on it, a small tap and a sprayer beside the place of the tap; the dark room round it."""
    stone = K.material('dark_sink_stone', rough=.16, image=_dark_stone(K.TEX/'dark_sink_stone.png'))
    slate = K.material('dark_sink_slate', rough=.65, image=_slate(K.TEX/'dark_sink_slate.png'))
    white, sill = K.material('dark_sink_ceramic', (.84, .82, .76), .2), K.material('dark_sink_sill', (.80, .80, .78), .4)
    steel, bronze = K.material('dark_sink_steel', (.62, .62, .62), .25, .9), K.material('dark_sink_bronze', (.115, .10, .095), .28, .75)
    wood, dark = K.material('dark_sink_redwood', (.16, .070, .050), .45), K.material('dark_sink_wall_dark', (.22, .19, .16), .85)
    floor, cloth = K.material('dark_sink_oak', (.50, .29, .15), .4), K.material('dark_sink_curtain', (.055, .050, .070), .9)
    f, W, L, Rr = -.550, .055, 1.70, -1.60
    top = K.extrude('counter', [(f, Rr), (W-.0004, Rr), (W-.0004, L), (f, L)], -.030, 0, stone, .004, 2)
    x0, x1, y0, y1 = -.445, -.068, -.315, .290
    K.cut(top, K.extrude('hole', K.rounded_rect((x0, y0), (x1, y1), .045, 8), -.1, .1, stone))
    parts = [K.box_uv(top, .6)]
    ring = lambda d, z, r: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.012, r), 8)]
    parts.append(K.loft('sink', [ring(.034, -.2352, .030), ring(.002, -.21, .04), ring(-.012, -.05, .05),
                                 ring(-.012, -.0306, .05), ring(.0, -.0306, .045), ring(.004, -.06, .045),
                                 ring(.012, -.19, .040), ring(.022, -.214, .035), ring(.045, -.222, .030)], white))
    parts.append(K.move(K.revolve('drain', [(0, 0), (.042, 0), (.044, .002), (.040, .003), (.030, .001), (0, .001)], steel, 40), (-.262, -.030, -.2218)))
    # a wire basket at the sink's back wall with sponge and scourer
    parts += [K.box('basket', (-.122, -.262, -.105), (-.082, -.130, -.102), steel, .001, 1)]+[K.sweep(f'wire_{i}',
                    [(-.082, y, -.103), (-.082, y, -.060)], K.circle(.0011, 6), steel,
                    (1, 0, 0)) for i, y in enumerate(np.linspace(-.258, -.134, 7))]
    parts += [K.sweep(f'rail_{i}', [(x, -.262, -.0590), (x, -.130, -.0590)], K.circle(.0013, 6), steel, (0, 0, 1)) for i, x in enumerate((-.122, -.082))]
    parts += [K.box('sponge', (-.128, -.262, -.0570), (-.078, -.180, -.040),
                    K.material('dark_sink_sponge', (.86, .80, .04), .9), .006,
                    2), K.move(K.revolve('scourer', [(0, 0), (.026, 0), (.026, .018), (0, .018)], K.material('dark_sink_under', (.08, .08, .085), .6), 24),
                    (-.101, -.150, -.1018))]
    # wall: slate up to the sill, window above it between y -.52 and .33
    a, b, s = -.520, .330, .272
    sheet = lambda n, lo, hi: K.box_uv(K.box(n, lo, hi, slate), 1.2)
    parts += [sheet('splash', (W, Rr, .0002), (W+.012, L, s-.0002)), sheet('splash_r', (W, Rr, s), (W+.012, a-.10, .46)),
              sheet('splash_l', (W, b+.10, s), (W+.012, L, .46))]
    parts += [K.box('sill', (W-.018, a-.03, s), (W+.150, b+.03, s+.018), sill, .003, 2)]
    parts += [K.box('jamb_r', (W, a-.0998, s+.0182), (W+.150, a, 1.20), sill, .002, 1),
              K.box('jamb_l', (W, b, s+.0182), (W+.150, b+.0998, 1.20), sill, .002, 1),
              K.box('head', (W, a+.0002, 1.12), (W+.150, b-.0002, 1.20), sill),
              K.box('mullion', (W+.105, -.105, s+.0182), (W+.140, -.065, 1.1198), sill, .002, 1)]
    garden = K.box('garden', (W+.1505, a-.09, s-.01), (W+.156, b+.09, 1.20),
                   K.material('dark_sink_garden', rough=.9, image=_garden(K.TEX/'dark_sink_garden.png'), emit=3.))
    K.fit_uv(garden, (b+.09, s), (a-.09, 1.20), (1, 2))
    parts.append(garden)
    parts += [K.box('wall_above', (W+.0002, Rr, 1.2002), (W+.10, L, 1.55), dark),
              K.box('wall_r', (W+.0122, Rr, s), (W+.10, a-.1000, 1.20), dark),
              K.box('wall_l', (W+.0122, b+.1000, s), (W+.10, L, 1.20), dark),
              K.box('wall_low', (W+.0122, Rr, ground), (W+.10, L, s-.0002), dark)]
    for i, (p, q) in enumerate(((-.790, -.525), (.345, .600))):
        n = 40
        ys = np.linspace(p, q, n)
        front, back = [(W-.030-.011*sin(24*pi*k/n), y) for k, y in enumerate(ys)], [(W-.006, y) for y in ys]
        parts.append(K.extrude(f'curtain_{i}', back+front[::-1], .140 if i == 0 else .02, 1.30, cloth))
    # on the sill
    z = s+.0182
    pot = lambda n, x, y, r, h: K.move(K.revolve(n, [(0, 0), (.80*r, 0), (r, h), (.92*r, h), (.90*r, h-.012), (0, h-.012)],
            K.material('dark_sink_pot', (.80, .79, .77), .5), 40), (x, y, z))
    leaf_mat = K.material('dark_sink_leaf', (.22, .42, .20), .6)
    parts += [pot('pot_big', W+.070, .195, .060, .105), pot('pot_small', W+.066, -.022, .034, .060)]
    rng = np.random.default_rng(7)
    for name, (x, y, h0), n, reach, up, size in (('plant_big', (W+.070, .195, z+.090), 26, .060, .12, .017),
            ('plant_small', (W+.066, -.022, z+.045), 9, .045, .07, .014)):
        stems = None
        for k in range(n):
            t, q, e = rng.uniform(0, 2*np.pi), rng.uniform(.3, 1.)*reach, rng.uniform(.35, 1.)*up
            tip = np.array([x+q*.75*cos(t), y+q*sin(t), h0+e])
            tip[0] = min(tip[0], W+.128)
            stem = K.sweep(f's{k}', [(x, y, h0), tuple(np.array([x, y, h0])*.4+tip*.6+np.array([0, 0, .01])), tuple(tip)],
                           K.circle(.0013, 5), leaf_mat, (1, 0, 0))
            leaf = K.move(K.revolve('l', [(0, -.0014), (size*.75, -.0008), (size, 0), (size*.75, .0008), (0, .0014)], leaf_mat, 10),
                          tuple(tip), tuple(rng.uniform(-45, 45, 3)))
            leaf.name, stem.name = f'{name}_leaf_{k}', f'{name}_stem_{k}'
            parts += [stem, leaf]
    label = K.revolve('soap', [(0, 0), (.0300, 0), (.0320, .004), (.0320, .078), (.0240, .090), (.0125, .096),
                               (.0125, .110), (.0040, .112), (.0040, .132), (.0110, .133), (.0110, .140),
                               (0, .141)], K.material('dark_sink_soap', (.86, .84, .78), .3), 40)
    K.paint(label, K.material('dark_sink_label', (.86, .60, .30), .5), lambda c,
            n: .012 < c.z < .066 and c.xy.length > .031)
    K.paint(label, bronze, lambda c, n: c.z > .097)
    parts += [K.move(label, (W+.060, .088, z)),
              K.box('cloth_blue', (W+.020, -.250, z), (W+.095, -.120, z+.006), K.material('dark_sink_blue', (.35, .62, .80), .8), .002, 1)]
    # beside the tap: the sprayer; further left a bottle, a kettle on a tray
    parts.append(K.move(K.revolve('sprayer', [(0, .0003), (.020, .0003), (.020, .005), (.0135, .010), (.0125, .045),
            (.0150, .070), (.0165, .100), (.0120, .112), (0, .114)], bronze, 32), (.004, -.105, 0)))
    parts += [K.move(K.revolve('can', [(0, .0003), (.030, .0003), (.030, .160), (.028, .165), (.028, .195), (0, .196)],
                               K.material('dark_sink_can', (.62, .66, .30), .4), 32), (-.110, .500,
                               0)), K.move(K.revolve('kettle',
                               [(0, .0003), (.085, .0003), (.085, .020), (.075, .150), (.050, .200), (0, .210)], steel,
                               40), (-.110, 1.30, 0)),
              K.box('board', (.020, 1.10, .0003), (.045, 1.55, .32), K.material('dark_sink_grey', (.42, .42, .42), .4,
                              .5), .003, 1), K.move(K.revolve('lime_cup',
                              [(0, .0003), (.030, .0003), (.040, .095), (.0375, .095), (.028, .004), (0, .004)],
                              K.material('dark_sink_lime', (.68, .88, .10), .35), 36), (-.330, -1.000, 0))]
    # below the counter and the room
    parts += [K.box('cabinet', (f+.030, Rr, ground+.09), (f+.050, L, -.0302), wood),
              K.box('kick', (f+.080, Rr, ground+.0002), (f+.100, L, ground+.0898), dark)]
    parts += [K.box(f'door_{i}', (f+.012, y+.004, ground+.12), (f+.0298, y+.446, -.050), wood, .002, 1) for i, y in enumerate(np.arange(Rr+.02, L-.45, .45))]
    parts += [K.box('upper_r', (-.290, Rr, .52), (W-.0002, -.84, 1.30), wood, .002, 1),
              K.box('upper_l', (-.290, .72, .52), (W-.0002, L, 1.30), wood, .002, 1)]
    X, H = -2.6, 1.55
    parts += [K.box('floor', (X-.1, Rr-.1, ground-.08), (W+.1, L+.1, ground), floor),
              K.box('ceiling', (X-.1, Rr-.1, H), (W+.1, L+.1, H+.08), K.material('dark_sink_ceiling', (.60, .57, .52), .85)),
              K.box('wall_front', (X-.1, Rr-.1, ground), (X, L+.1, H), dark),
              K.box('side_r', (X, Rr-.1, ground), (W+.1, Rr-.0002, H), dark),
              K.box('side_l', (X, L+.0002, ground), (W+.1, L+.1, H), dark)]
    lamp = K.material('dark_sink_lamp', (1., .97, .91), .5, emit=9.)
    parts += [K.box('lamp_0', (-1.0, -.55, H-.03), (-.5, .45, H-.001), lamp), K.box('lamp_1', (-2.2, -.5, H-.03), (-1.5, .6, H-.001), lamp)]
    return parts


@K.model
def dark_rack(long=.440, deep=.270):
    """Dish rack with a steel front, one fixed piece: origin the corner at sink and front, x to the wall, y NEGATIVE along the counter, z = 0 the counter. In it a purple cup upright, orange ones lying, a box for cutlery."""
    grey, steel = K.material('dark_sink_tray', (.17, .18, .22), .5), K.material('dark_sink_steel', (.62, .62, .62), .25, .9)
    wire = K.material('dark_sink_wire', (.70, .70, .70), .25, .9)
    tray = K.extrude('tray', K.rounded_rect((0, -long), (deep, 0), .025, 6), .0003, .030, grey, .003, 2)
    K.cut(tray, K.extrude('in', K.rounded_rect((.006, -long+.006), (deep-.006, -.006), .020, 6), .008, .05, grey))
    parts = [tray, K.box('front', (.006, -long+.02, .0502), (.009, -.030, .1310), steel, .001, 1),
             K.box('back', (deep-.012, -long+.02, .0302), (deep-.008, -.030, .150), grey, .001, 1)]
    q = K.circle(.0021, 8)
    for i, z in enumerate((.050, .088, .134)):
        pts = K.smooth([(.012, -.034, z), (.018, -.012, z), (.040, -.008, z), (deep-.040, -.008, z), (deep-.022, -.012, z), (deep-.018, -.034, z)], 4)
        parts.append(K.sweep(f'end_{i}', pts, q, wire, (0, 0, 1)))
    parts += [K.sweep(f'post_{i}', [(x, -.0128, .0085), (x, -.0128, .138)], q, wire, (1, 0, 0)) for i, x in enumerate(np.linspace(.045, deep-.045, 6))]
    parts += [K.sweep(f'floor_{i}', [(.014, y, .034), (deep-.016, y, .034)], K.circle(.0018, 8), wire,
                      (0, 0, 1)) for i, y in enumerate(np.linspace(-.045, -long+.06, 16))]
    parts += [K.box(f'peg_{i}', (x-.014, -.0045, .080), (x+.014, .0035, .142),
                    K.material('dark_sink_peg', (.27, .28, .32), .6), .0035,
                    3) for i, x in enumerate(np.linspace(.045, deep-.045, 5))]
    box = K.box('cutlery', (.020, -long+.012, .037), (deep-.030, -long+.075, .165), grey, .004, 2)
    K.cut(box, K.box('hollow', (.024, -long+.016, .045), (deep-.034, -long+.071, .2), grey))
    parts.append(box)
    cup = lambda n, m: K.revolve(n, [(0, 0), (.029, 0), (.0405, .100), (.0380, .100), (.027, .004), (0, .004)], m, 40)
    parts += [K.move(cup('cup_purple', K.material('dark_sink_purple', (.42, .16, .74), .35)), (.150, -.078, .0365)),
              K.move(cup('cup_orange', K.material('dark_sink_orange', (.90, .33, .05), .35)), (.052, -.068, .0790), (0, 96, 0))]
    return parts
