"""Things of (DROID recordings of TRI, camera cart 52ca9b6a): a white table by a window with a mini oven, a toaster and a glass kettle; a low dark table with toy cars; a small table with an iron.
Each measured in both room pictures of its recording. z = 0 is the foot of every thing unless said otherwise."""
from math import cos, pi, radians, sin, tan

import numpy as np

from models import kit as K, textures as T


def _carpet(path):
    n = 768
    f = .6*T._noise(n, n, (7, 7), 11)+.4*T._noise(n, n, (60, 60), 12)
    return T._save(path, T._mix([.36, .32, .28], [.52, .47, .41], np.clip(f, 0, 1)))


def _towel(path):
    """Embossed kitchen paper: rows of small dots."""
    n = 768
    y, x = np.mgrid[0:n, 0:n]
    dot = (np.sin(x*2*pi*24/n+pi*((y*24//n) % 2))*np.sin(y*2*pi*24/n) > .55)
    return T._save(path, (np.array([.90, .90, .89])*(1-.10*dot[..., None]))*(.96+.05*T._noise(n, n, (90, 90), 5)[..., None]))


def _oats(path):
    n = 512
    f = T._noise(n, n, (55, 70), 41)+.6*T._noise(n, n, (120, 110), 42)
    return T._save(path, T._mix([.48, .40, .27], [.93, .90, .80], np.clip((f-.35)*1.6, 0, 1)))


def _brushed(path):
    n = 512
    f = T._noise(n, n, (260, 2), 21)
    return T._save(path, T._mix([.50, .50, .49], [.70, .70, .69], np.clip(f, 0, 1)))


@K.model
def counter_white_room(x0=.305, x1=1.02, y0=-.430, y1=.640, ground=-.72, h=1.75, light=9., day=3.):
    """Living room corner: a white table top with round corners, its upper side at z = 0, on two black T legs; behind it a wide window with bright sheer curtains, at its left end a white wall of
    planks, on the right a dark brown couch with a cushion and a pale throw; beige carpet."""
    white, wall = K.material('kettle_table', (.90, .90, .89), .35), K.material('kettle_wall', (.80, .79, .75), .8)
    black = K.material('kettle_leg', (.03, .03, .032), .5)
    trim, gap = K.material('kettle_trim', (.84, .83, .80), .5), K.material('kettle_gap', (.60, .59, .56), .9)
    carpet, couch = K.material('kettle_carpet', rough=.95, image=_carpet(K.TEX/'kettle_carpet.png')), K.material('kettle_couch', (.110, .092, .085), .95)
    wool, cushion = K.material('kettle_wool', (.72, .67, .58), .95), K.material('kettle_cushion', (.55, .53, .50), .95)
    sheer = K.material('kettle_sheer', (.86, .90, .95), .8, emit=day)
    sheer2 = K.material('kettle_sheer_fold', (.72, .77, .84), .8, emit=.6*day)
    lamp = K.material('kettle_lamp', (1., .97, .92), .5, emit=light)
    X0, X1, Y0, Y1, g = -2.3, 1.18, -1.75, .86, ground
    top = K.extrude('table', K.subdivide(K.rounded_rect((x0, y0), (x1, y1), .075, 8), .09), -.0250, 0, white, .003, 2)
    parts = [top]
    for i, y in enumerate((y0+.21, y1-.21)):
        parts += [K.box(f'leg_{i}', ((x0+x1)/2-.035, y-.025, g+.0402), ((x0+x1)/2+.035, y+.025, -.0502), black, .004, 2),
                  K.box(f'leg_foot_{i}', (x0+.04, y-.03, g+.0002), (x1-.04, y+.03, g+.0400), black, .012, 3),
                  K.box(f'leg_arm_{i}', (x0+.10, y-.02, -.0500), (x1-.10, y+.02, -.0252), black, .002, 1)]
    parts += [K.box_uv(K.box('floor', (X0, Y0, g-.05), (X1, Y1, g), carpet), .7),
              K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.05), wall), K.box('wall_far', (X1, Y0, g), (X1+.08, Y1, h), wall),
              K.box('wall_near', (X0-.08, Y0, g), (X0-.0002, Y1, h), wall),
              K.box('wall_left', (X0, Y1+.0002, g), (X1, Y1+.08, h), wall), K.box('wall_right', (X0, Y0-.08, g), (X1, Y0-.0002, h), wall)]
    parts += [K.box(f'groove_{i}', (x, Y1-.0012, g+.12), (x+.005, Y1-.0002, h-.0002), gap) for i, x in enumerate(np.arange(X0+.1, X1-.05, .19))]
    parts += [K.box('skirting', (X0, Y1-.014, g+.0002), (X1-.0002, Y1-.0014, g+.115), trim, .003, 1),
              K.box('rail_right', (X0, Y0+.0002, .62), (X1-.0002, Y0+.030, .68), trim, .008, 2),
              K.box('sill', (X1-.05, -1.05, -.12), (X1-.0002, .72, -.085), trim, .004, 1)]
    # curtains: bright, in shallow folds
    ys = np.arange(-1.10, .7601, .031)
    parts += [K.extrude(f'curtain_{i}',
                        [(X1-.052-.020*(i % 2), a), (X1-.030, a), (X1-.030, b), (X1-.052-.020*((i+1) % 2), b)], -.32,
                        h-.0004, sheer if i % 4 else sheer2) for i, (a, b) in enumerate(zip(ys, ys[1:]-.0004))]
    # couch along the right wall
    parts += [K.box('couch', (-1.05, Y0+.05, g+.05), (.86, Y0+.90, -.35), couch, .05, 3),
              K.box('couch_back', (-1.02, Y0+.0320, -.3502), (.83, Y0+.30, .13), couch, .07, 3),
              K.box('couch_arm', (.68, Y0+.3002, -.3502), (.86, Y0+.90, -.15), couch, .05, 3)]
    parts += [K.box(f'couch_seat_{i}', (x, Y0+.3004, -.3498), (x+.80, Y0+.93, -.22), couch, .05, 3) for i, x in enumerate((-.945, -.135))]
    parts += [K.move(K.box('cushion', (-.19, -.06, -.19), (.19, .06, .19), cushion, .055, 3), (.44, Y0+.42, -.02), (-18, 0, 8)),
              K.move(K.box('throw', (-.26, -.24, -.03), (.26, .24, .03), wool, .028, 3), (.02, Y0+.62, -.185), (3, -4, 14))]
    parts += [K.box(f'lamp_{i}', (x-.22, y-.22, h-.03), (x+.22, y+.22, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((-.25, -.1), (-1.3, -.9)))]
    return K.cut_up(parts)


LEAN = 9.5                                               # degrees; how far the front of the mini oven leans back


def _dial(path, kind):
    """The print round a knob: a scale of dots and strokes. Our own drawing."""
    from PIL import Image, ImageDraw
    n = 512
    im = Image.new('RGB', (n, n), (30, 31, 33))
    d = ImageDraw.Draw(im)
    for k in range(9):
        a = radians(-120+30*k)
        x, y = n/2+212*sin(a), n/2-212*cos(a)
        d.ellipse((x-7, y-7, x+7, y+7), fill=(205, 205, 205))
        if kind == 'time' and k % 2 == 0:
            d.rectangle((n/2+238*sin(a)-9, n/2-238*cos(a)-5, n/2+238*sin(a)+9, n/2-238*cos(a)+5), fill=(190, 190, 190))
    if kind == 'heat':
        d.arc((22, 22, n-22, n-22), -150, 30, fill=(170, 170, 170), width=8)
    im.save(path)
    return path


@K.model
def black_mini_oven(width=.350, depth=.215, low=.012, high=.190, knob_r=.0215, knob_l=.0190, upper=.1278, lower=.0428,
                    side=.0290, limits=(-2.4, 2.4), mark_width=.0022):
    """Black mini oven, its front looks to -x and leans back by 9.5 degrees: a glass door with a long silver-edged handle, right of it (seen from the front) two round knobs one above the other, black faces with
    a white mark, broad pale rims. Origin: on the table, below the front's lower edge at the end with the knobs; the oven goes to +x and +y. Joints `upper` and `lower`: 0 = the mark points up, positive =
    turned to the right (clockwise, seen from the front). upper, lower: height of the knobs along the front, from its lower edge."""
    black, face = K.material('kettle_oven', (.060, .062, .068), .42), K.material('kettle_oven_face', (.030, .031, .034), .28)
    glass = K.material('kettle_oven_glass', (.045, .046, .050), .08)
    rim, cap = K.material('kettle_knob_rim', (.74, .73, .71), .32, .25), K.material('kettle_knob_cap', (.035, .036, .040), .35)
    white, silver = K.material('kettle_print', (.80, .80, .80), .6), K.material('kettle_silver', (.80, .80, .80), .22, .85)
    foot = K.material('kettle_foot', (.02, .02, .02), .8)
    k = tan(radians(LEAN))
    H = high-low
    at = lambda s, out=0.: (s*sin(radians(LEAN))-out*cos(radians(LEAN)), low+s*cos(radians(LEAN))+out*sin(radians(LEAN)))         # a point of the front: s along it from its lower edge, out of it
    body = K.extrude('body', [(0, low), (depth, low), (depth, high), (k*H, high)], 0, width, black, .004, 2, axes='xzy')
    L = H/cos(radians(LEAN))

    def plate(name, y0, y1, s0, s1, a, b, mat, r=0., n=2):
        """A flat piece on the front, from a to b m out of it."""
        return K.extrude(name, [at(s0, a), at(s1, a), at(s1, b), at(s0, b)][::-1], y0, y1, mat, r, n, axes='xzy')
    parts = [body, plate('panel', .0035, .0800, .004, L-.004, .0001, .0016, face, .0005, 1),
             plate('door', .0850, width-.004, .012, L-.010, .0001, .0050, face, .0015, 2),
             plate('window', .1010, width-.028, .030, L-.044, .0052, .0058, glass)]
    for i, y in enumerate((.132, width-.063)):
        parts.append(plate(f'stay_{i}', y-.007, y+.007, L-.028, L-.016, .0052, .0300, silver, .002, 2))
    s0, s1 = L-.034, L-.008
    bar = [(y, s) for y, s in K.rounded_rect((.109, s0), (width-.038, s1), .0125, 8)]
    f = lambda pts, a: [(at(s, a)[0], y, at(s, a)[1]) for y, s in pts]
    parts.append(K.loft('handle', [f(bar, .0302), f(bar, .0400)], silver))
    parts.append(K.loft('handle_face', [f(K.rounded_rect((.1125, s0+.0035), (width-.0415, s1-.0035), .0090, 8), a) for a in (.0402, .0412)], face))
    parts += [K.box(f'vent_{i}', (.075, -.0006, .110+.011*i), (.150, -.0001, .1155+.011*i), foot) for i in range(4)]
    parts += [K.box(f'foot_{i}', (x, y, 0), (x+.022, y+.022, low-.0002), foot, .003,
                    1) for i, (x, y) in enumerate(((.010, .012), (.010, width-.034), (depth-.034, .012), (depth-.034, width-.034)))]
    joints = {}
    a = radians(LEAN)
    for name, s, kind in (('upper', upper, 'heat'), ('lower', lower, 'time')):
        x, z = at(s, .0022)
        disc = K.material(f'kettle_dial_{kind}', rough=.5, image=_dial(K.TEX/f'kettle_dial_{kind}.png', kind))
        q = [(side+.0345*c, s+.0345*t) for c, t in K.circle(1., 40)]
        ring = K.loft(f'dial_{name}', [f(q, .0018), f(q, .0021)], disc)
        K.fit_uv(ring, (side+.0345, z-.0345*cos(a)), (side-.0345, z+.0345*cos(a)), (1, 2))
        parts.append(ring)
        # knob: modelled with its axis along -x (out of the front), its mark up; rings every 4 mm for the jaws
        r, l = knob_r, knob_l
        prof = [(0, .0008), (r-.0015, .0008),
                (r-.0004, .0018)]+[(r, z_) for z_ in np.linspace(.0030, l-.0018, 5)]+[(r-.0006, l-.0004), (r-.0016, l),
                (r-.0032, l), (r-.0036, l-.0010), (0, l-.0010)]
        ob = K.revolve(f'knob_{name}', prof, rim, 48)
        K.paint(ob, cap, lambda c, n: c.z > l-.0013 and (c.x**2+c.y**2)**.5 < r-.0034)
        mark = K.box(f'mark_{name}', (r-.0150, -mark_width/2, l-.0011), (r-.0050, mark_width/2, l-.0004), white)
        K.join(ob, mark)
        K.move(ob, (0, 0, 0), (0, -90, 0))               # its axis to -x, the mark (+x) up to +z
        K.move(ob, (0, 0, 0), (0, LEAN, 0))
        ob.location = (x, side, z)
        parts.append(ob)
        joints[f'knob_{name}'] = dict(joint='hinge', axis=[cos(a), 0., -sin(a)], limits=list(limits), q0=0.)
    return parts, joints


@K.model
def steel_toaster(length=.255, width=.165, height=.192, lever=True, moves=False):
    """Two-slot toaster of brushed steel on a black foot. Origin: under its middle; the narrow side with the lever looks to -x.
    moves: the lever is a joint, 50 mm down (positive), and sticks out by 6 mm more, so that our finger tips find room on it."""
    steel = K.material('kettle_toaster', rough=.28, metal=.75, image=_brushed(K.TEX/'kettle_brushed.png'))
    black, dark = K.material('kettle_black', (.030, .030, .033), .45), K.material('kettle_slot', (.012, .011, .010), .9)
    plate, a, b = K.material('kettle_toaster_plate', (.55, .55, .54), .25, .8), length/2, width/2
    ring = lambda q, r: K.rounded_rect((-a+q, -b+q), (a-q, b-q), r, 6)
    body = K.loft('toaster', [[(x, y, z) for x, y in ring(q, r)] for z, q, r in ((.0162, .002, .030), (.060, .001, .032),
            (.120, .004, .034), (height-.022, .010, .036), (height-.006, .015, .036), (height, .023, .034))], steel)
    for s in (1, -1):
        K.cut(body, K.box('cut', (-.066, s*.030-.0145, .070), (.085, s*.030+.0145, height+.02), dark))
    K.paint(body, dark, lambda c, n: abs(c.x-.0095) < .0765 and abs(abs(c.y)-.030) < .0150 and .069 < c.z < height-.002)
    parts = [K.extrude('foot', ring(-.002, .030), 0, .0160, black, .003, 2), body]
    parts += [K.box('plate', (-a-.0030, -.045, .034), (-a+.012, .045, .140), plate, .004, 2),
              K.box('groove', (-a-.0036, -.004, .060), (-a-.0031, .004, .132), dark)]
    if lever:
        parts.append(K.box('lever', (-a-(.0360 if moves else .0300), -.017, .108), (-a-.0038, .017, .126), black, .005, 2))
        parts.append(K.box('knob', (-a-.0110, -.007, .042), (-a-.0032, .007, .054), black, .002, 1))
    return (parts, dict(lever=dict(joint='slide', axis=[0., 0., -1.], limits=[0., .050], q0=0.))) if moves else parts


@K.model
def counter_glass_kettle(open_to=1.31, press=.0062, fixed=False, key_rgb=(.20, .20, .215)):
    """Electric glass kettle, 216 mm high, on its flat black foot: black base, clear walls that get narrower upwards, a black strap with a large handle towards +x, a domed black lid with a short glass spout towards
    -x. Joints: `lid`, hinged at the handle, 0 = shut; `button`, a grey oval key on top of the handle, slides in by 6 mm (negative). It stands out by 6 mm (the real one lies in a hollow that ends flush)."""
    black = K.material('kettle_kettle_black', (.028, .028, .031), .38)
    clear = K.material('kettle_kettle_glass', (.90, .93, .93), .05, clear=.94)
    steel = K.material('kettle_kettle_plate', (.62, .63, .64), .22, .85)
    key, print_ = K.material('kettle_kettle_key', key_rgb, .25), K.material('kettle_kettle_print', (.55, .55, .56), .5)
    foot = K.revolve('foot', [(0, 0), (.0740, 0), (.0765, .0020), (.0765, .0110), (.0740, .0130), (0, .0130)], black, 64)
    base = K.revolve('base', [(0, .0134), (.0745, .0134), (.0775, .0160), (.0790, .0440), (.0775, .0500), (.0740, .0505), (0, .0505)], black, 64)
    plate = K.revolve('plate', [(0, .0507), (.0660, .0507), (.0660, .0520), (0, .0520)], steel, 48)
    glass = K.revolve('glass', [(.0762, .0508), (.0770, .0620), (.0740, .0950), (.0665, .1400), (.0600, .1800),
                                (.0580, .1800), (.0645, .1400), (.0720, .0950), (.0750, .0620), (.0742, .0508)], clear, 64)
    spout = K.loft('spout', [[(-.0605-d, 0, z), (-.0615, w, z), (-.0608, w*.8, z), (-.0583-d, 0, z), (-.0608, -w*.8, z),
                              (-.0615, -w, z)] for z, d, w in ((.1560, .0035, .008), (.1800, .0130, .018))], clear)
    outer = [(.0600, .1935), (.0750, .1925), (.0900, .1890), (.1040, .1828), (.1160, .1740), (.1270, .1610), (.1360, .1430),
             (.1415, .1220), (.1420, .1020), (.1370, .0800), (.1250, .0600), (.1080, .0480), (.0900, .0430), (.0800, .0430)]
    inner = [(.0880, .0610), (.0980, .0620), (.1120, .0720), (.1220, .0880), (.1255, .1050), (.1240, .1230), (.1180, .1400),
             (.1080, .1540), (.0950, .1630), (.0790, .1660)]
    strap = [(.0770, .1400), (.0835, .1000), (.0850, .0700)]
    grip = K.extrude('handle',
                     (outer+[(.0785, .0520), (.0785, .0700), (.0755, .1000), (.0685, .1400), (.0625, .1770)])[::-1], -.0135,
                     .0135, black, .0035, 3, axes='xzy')
    K.cut(grip, K.extrude('loop', (inner+strap)[::-1], -.02, .02, black, axes='xzy'))
    # key: its axis stands across the handle's top, which falls away outwards
    lean, x, z = 22., .1040, .1830
    hole = K.move(K.extrude('hole', K.rounded_rect((-.0115, -.0067), (.0115, .0067), .0064, 6), -.0116, .0150, black), (x, 0, z), (0, lean, 0))
    K.cut(grip, hole)
    button = K.extrude('button', K.rounded_rect((-.0109, -.0061), (.0109, .0061), .0060, 6), -.0045, .0060, key, .0010, 2)
    K.move(button, (0, 0, 0), (0, lean, 0))
    button.location = (x, 0, z)
    # lid: a dome with its tongue at the hinge
    hx, hz = .0660, .1905
    lid = K.revolve('lid', [(0, .1812), (.0600, .1812), (.0670, .1822), (.0700, .1850), (.0695, .1890), (.0650, .1960),
                            (.0560, .2030), (.0420, .2095), (.0250, .2140), (.0100, .2158), (0, .2160)], black, 56)
    K.cut(lid, K.box('back', (.0560, -.1, .1), (.2, .1, .3), black))
    K.join(lid, K.box('tongue', (.0480, -.0125, .1945), (.0700, .0125, .2010), black, .002, 2))
    K.move(lid, (-hx, 0, -hz))
    lid.location = (hx, 0, hz)
    parts = [foot, base, plate, glass, spout, grip, K.box('brand', (-.0800, -.016, .026), (-.0786, .016, .032), print_), button, lid]
    joints = dict(lid=dict(joint='hinge', axis=[0., 1., 0.], limits=[0., open_to], q0=0.),
                  button=dict(joint='slide', axis=[sin(radians(lean)), 0., cos(radians(lean))], limits=[-press, 0.], q0=0.))
    return parts if fixed else (parts, joints)


@K.model
def counter_paper_towels():
    """Two crumpled sheets of kitchen paper, stiff, on the table: low heaps with a few folds."""
    paper = K.material('kettle_towel', rough=.9, image=_towel(K.TEX/'kettle_towel.png'))
    out, rng = [], np.random.default_rng(4)
    for i, (w, d, x, y, yaw, high) in enumerate(((.20, .15, 0, 0, 12, .022), (.13, .13, .030, .085, -20, .016))):
        n, m = 13, 11
        u, v = np.linspace(-1, 1, n), np.linspace(-1, 1, m)
        z = high*(.35+.35*np.sin(3.1*u[:, None]+1.7*v[None]+i)+.3*np.sin(5.3*v[None]-2.2*u[:, None]))
        z = np.clip(z, .0012, None)*(1-.55*np.maximum(np.abs(u[:, None]), np.abs(v[None]))**4)+.0010
        rows = [[(w/2*u[a]*(1+.04*rng.uniform(-1, 1)), d/2*v[b], float(z[a, b])) for b in range(m)]+[(w/2*u[a], d/2*v[b],
                  .0002) for b in range(m)[::-1]] for a in range(n)]
        ob = K.loft(f'towel_{i}', rows, paper)
        K.box_uv(ob, .16)
        out.append(K.move(ob, (x, y, i*.0004), (0, 0, yaw)))
    return out


@K.model
def counter_steel_pan(r=.0800, foot=.0640, height=.0750, wall=.0012):
    """Steel saucepan without a handle in sight, a bright rim. On z = 0."""
    steel = K.material('kettle_pan', (.62, .61, .59), .22, .92)
    out = [(0, 0), (foot-.004, 0),
           (foot, .004)]+[(foot+(r-.0025-foot)*t, .004+(height-.006)*t) for t in (.33, .66, 1.)]+[(r, height-.0012),
           (r-.0008, height), (r-.0030, height-.0006)]
    ins = [(foot-wall+(r-.0025-foot)*t, .004+(height-.007)*t) for t in (.95, .6, .3, 0.)]+[(foot-.007, wall+.0004), (0, wall+.0004)]
    return [K.revolve('pan', out+ins, steel, 64)]


# ---- the low dark table with toys -------------------------------------------------------------------------------------------------------------------------------------------

def _worn(path):
    """Black-brown lacquer on wood, worn through in many short flecks along the grain (along u)."""
    n = 1024
    fleck = T._noise(n, n, (24, 260), 31)+.5*T._noise(n, n, (90, 300), 32)
    a = np.clip((fleck-np.quantile(fleck, .965))*9, 0, 1)*np.clip(T._noise(n, n, (5, 5), 33)*1.6-.3, 0, 1)
    return T._save(path, T._mix([.105, .080, .066], [.45, .35, .23], a))


def _thunder(path):
    """The word on the rear wing. Our own drawing."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (560, 110), (222, 190, 30))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 78)
    except OSError:
        font = ImageFont.load_default(78)
    d.text((280, 55), 'THUNDER', font=font, fill=(24, 30, 20), anchor='mm')
    im.save(path)
    return str(path)


@K.model
def dark_den(x0=.243, x1=1.010, y0=-.275, y1=.465, turn=3., ground=-.40, h=2.05, light=26., day=9.):
    """Dim living room with dark brown walls and pale carpet: a low square black-brown table, its upper side at z = 0, with a board between its legs; a grey-green couch behind it under a window with blinds,
    a black leather couch on the left, a white glass door on the right through which the daylight comes, a small white shelf."""
    wall, white = K.material('kettle_den_wall', (.33, .25, .18), .9), K.material('kettle_den_white', (.80, .79, .76), .5)
    wood = K.material('kettle_den_table', rough=.38, image=_worn(K.TEX/'kettle_worn.png'))
    carpet = K.material('kettle_carpet', rough=.95, image=_carpet(K.TEX/'kettle_carpet.png'))
    green, leather = K.material('kettle_den_couch', (.34, .34, .30), .95), K.material('kettle_den_leather', (.075, .060, .055), .35)
    pale, dark = K.material('kettle_den_cushion', (.70, .68, .63), .95), K.material('kettle_den_cushion2', (.16, .17, .19), .95)
    slat = K.material('kettle_den_slat', (.62, .68, .80), .6, emit=.35*day)
    pane = K.material('kettle_den_pane', (.80, .88, .84), .3, emit=day)
    garden = K.material('kettle_den_garden', (.34, .45, .30), .8, emit=.6*day)
    lamp = K.material('kettle_lamp', (1., .97, .92), .5, emit=light)
    g, X0, X1, Y0, Y1 = ground, -1.6, 2.95, -2.10, 2.05
    cx, cy, a, b = (x0+x1)/2, (y0+y1)/2, (x1-x0)/2, (y1-y0)/2
    table = [K.box('table', (-a, -b, -.045), (a, b, 0), wood, .003, 2), K.box('table_board', (-a+.03, -b+.03, g+.10), (a-.03, b-.03, g+.13), wood, .002, 1)]
    table += [K.box(f'table_leg_{i}', (sx*(a-.035)-.030, sy*(b-.035)-.030, g+.0002),
                    (sx*(a-.035)+.030, sy*(b-.035)+.030, -.0452), wood, .002,
                    1) for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1)))]
    for i in range(4):                                   # the board stops at the legs
        sx, sy = ((-1, -1), (1, -1), (1, 1), (-1, 1))[i]
        K.cut(table[1], K.box('corner', (sx*(a-.035)-.031, sy*(b-.035)-.031, g), (sx*(a-.035)+.031, sy*(b-.035)+.031, 0), wood))
    for ob in table:
        K.box_uv(ob, .9)
        K.move(ob, (cx, cy, 0), (0, 0, turn))
    parts = table+[K.box_uv(K.box('floor', (X0, Y0, g-.05), (X1, Y1, g), carpet), .7),
                   K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.05), white),
                   K.box('wall_far', (X1, Y0, g), (X1+.08, Y1, h), wall),
                   K.box('wall_near', (X0-.08, Y0, g), (X0, Y1, h), wall),
                   K.box('wall_left', (X0, Y1, g), (X1, Y1+.08, h), wall),
                   K.box('wall_right', (X0, Y0-.08, g), (X1, Y0, h), wall)]
    # glass door in the right wall: two leaves, each with a frame and three by four panes
    y = Y0+.0004
    for k, xa in enumerate((-.42, .56)):
        xb = xa+.96
        parts += [K.box(f'door_{k}_a', (xa, y, g+.02), (xa+.11, y+.045, 1.70), white, .004, 1),
                  K.box(f'door_{k}_b', (xb-.11, y, g+.02), (xb, y+.045, 1.70), white, .004, 1),
                  K.box(f'door_{k}_c', (xa+.1102, y, g+.02), (xb-.1102, y+.045, g+.25), white, .004, 1),
                  K.box(f'door_{k}_d', (xa+.1102, y, 1.58), (xb-.1102, y+.045, 1.70), white, .004, 1),
                  K.box(f'door_{k}_low', (xa+.1102, y, g+.2502), (xb-.1102, y+.010, .32), garden),
                  K.box(f'door_{k}_high', (xa+.1102, y, .3202), (xb-.1102, y+.010, 1.5798), pane)]
        parts += [K.box(f'door_{k}_v{i}', (xa+.11+(xb-xa-.22)*i/3-.009, y+.0102, g+.2502),
                        (xa+.11+(xb-xa-.22)*i/3+.009, y+.028, 1.5798), white) for i in (1, 2)]
        parts += [K.box(f'door_{k}_h{i}', (xa+.1102, y+.0282, g+.25+(1.58-g-.25)*i/4-.009),
                        (xb-.1102, y+.040, g+.25+(1.58-g-.25)*i/4+.009), white) for i in (1, 2, 3)]
    # grey-green couch along the far wall, blinds above it
    xf = 2.00
    parts += [K.box('couch', (xf, -1.42, g+.03), (X1-.02, 1.05, g+.30), green, .03, 3),
              K.box('couch_back', (X1-.32, -1.40, g+.3002), (X1-.02, 1.03, g+.86), green, .07, 3)]
    parts += [K.box(f'couch_seat_{i}', (xf-.02, y0_, g+.3004), (X1-.3204, y0_+1.03, g+.46), green, .045, 3) for i, y0_ in enumerate((-1.20, -.165))]
    parts += [K.box(f'couch_arm_{i}', (xf-.02, y0_, g+.3004), (X1-.3204, y0_+.21, g+.63), green, .07, 3) for i, y0_ in enumerate((-1.415, .87))]
    parts += [K.move(K.box('cushion_a', (-.06, -.21, -.21), (.06, .21, .21), pale, .055, 3), (2.45, -.80, g+.69), (0, -20, 6)),
              K.move(K.box('cushion_b', (-.06, -.20, -.20), (.06, .20, .20), dark, .055, 3), (2.47, -.30, g+.68), (0, -20, -5)),
              K.move(K.box('cushion_c', (-.06, -.21, -.21), (.06, .21, .21), pale, .055, 3), (2.45, .58, g+.69), (0, -20, 8))]
    parts += [K.box('blind_rail', (X1-.05, -1.15, 1.50), (X1-.0004, .55, 1.56), white),
              K.box('blind_sill', (X1-.10, -1.20, .56), (X1-.0004, .60, .60), white, .004, 1)]
    parts += [K.box(f'blind_{i}', (X1-.030-.004*(i % 2), -1.13, z), (X1-.006, .53, z+.046), slat) for i, z in enumerate(np.arange(.605, 1.49, .050))]
    # black leather couch along the left wall
    parts += [K.box('leather', (.15, 1.10, g+.10), (2.00, Y1-.03, g+.32), leather, .03, 3),
              K.box('leather_foot', (.25, 1.20, g+.0002), (1.90, Y1-.10, g+.0998), leather)]
    parts += [K.box(f'leather_seat_{i}', (.16+.612*i, 1.08, g+.3204), (.16+.612*i+.608, Y1-.3004, g+.45), leather, .04, 3) for i in range(3)]
    parts += [K.box(f'leather_back_{i}', (.16+.612*i, Y1-.30, g+.3204), (.16+.612*i+.608, Y1-.04, g+.86), leather, .05, 3) for i in range(3)]
    parts += [K.move(K.box('cushion_d', (-.20, -.055, -.20), (.20, .055, .20), pale, .05, 3), (1.68, 1.62, g+.68), (-18, 0, -4))]
    # small shelf in the corner
    parts += [K.box(f'shelf_{i}', (1.98, Y0+.02+dy, g+.0002), (2.28, Y0+.04+dy, .55),
                    white) for i, dy in enumerate((0., .28))]+[K.box(f'shelf_board_{i}', (1.98, Y0+.0402, z),
                    (2.28, Y0+.2998, z+.02), white) for i, z in enumerate((g+.05, -.05, .25, .53))]
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, h-.03), (x+.25, y+.25, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((.3, .1), (1.7, .2)))]
    return K.cut_up(parts)


@K.model
def counter_toy_car(paint=(.13, .55, .17), wing=True):
    """Pull-back toy racing car, 95 mm long, 60 mm wide, its sides nearly straight, 41 mm high; metallic, a dark clear cabin, a yellow triangle on its nose and a yellow wing with a word at its tail.
    Origin: under its middle; the nose looks to +x."""
    body_ = K.material('kettle_car_paint_%02d%02d%02d' % tuple(round(99*c) for c in paint), paint, .25, .25)
    cabin, black = K.material('kettle_car_cabin', (.24, .12, .13), .15), K.material('kettle_car_tyre', (.05, .05, .05), .8)
    yellow = K.material('kettle_car_yellow', (.80, .66, .07), .4)
    word = K.material('kettle_car_word', rough=.4, image=_thunder(K.TEX/'kettle_thunder.png'))
    rim = K.material('kettle_car_rim', (.55, .55, .56), .3, .8)
    # sections from tail to nose: x, half width, lower edge, upper edge
    rows = [(-.0465, .0225, .0120, .0250), (-.0440, .0275, .0085, .0285), (-.0300, .0300, .0075, .0290),
            (-.0215, .0298, .0072, .0290), (-.0160, .0296, .0070, .0290), (.0100, .0296, .0070, .0265),
            (.0160, .0298, .0072, .0255), (.0245, .0300, .0075, .0245), (.0370, .0290, .0080, .0215),
            (.0445, .0230, .0090, .0170), (.0475, .0150, .0100, .0140)]
    ring = lambda x, w, lo, hi: [(x, u, v) for u, v in K.rounded_rect((-w, lo), (w, hi), min(.0045, (hi-lo)*.38), 4)]
    car = K.loft('body', [ring(*r) for r in rows], body_)
    wheels = []
    for i, (x, r) in enumerate(((-.0300, .0125), (.0290, .0115))):
        for s in (-1, 1):
            K.cut(car, K.move(K.extrude('arch', K.circle(r+.0018, 28), -.0065, .0065, black), (x, s*.0270, r), (90, 0, 0)))
            wheels.append(K.revolve(f'wheel_{i}{s+1}',
                                    [(0, -.0045), (r-.0010, -.0045), (r, -.0035), (r, .0035), (r-.0010, .0045), (r*.62, .0045), (r*.55, .0032), (0, .0032)],
                                    black, 28))
            K.paint(wheels[-1], rim, lambda c, n, r=r: c.z > .003 and c.x*c.x+c.y*c.y < (.60*r)**2)
            K.move(wheels[-1], (x, s*.0258, r), (-90*s, 0, 0))
            K.join(wheels[-1], K.move(K.extrude('axle', K.circle(.0020, 10), -.0070, 0, black), (x, s*.0215, r), (90*s, 0, 0))) if False else None
    top = [[(-.007+a*cos(2*pi*k/28), b*sin(2*pi*k/28), z) for k in range(28)] for z, a, b in ((.0240, .0205, .0175),
            (.0300, .0195, .0168), (.0360, .0155, .0140), (.0395, .0100, .0095), (.0408, .0040, .0040))]
    parts = [car, K.loft('cabin', top, cabin)]+wheels
    parts.append(K.extrude('mark', [(.0145, -.0062), (.0420, -.0004), (.0420, .0004), (.0145, .0062)], .0180, .0262, yellow))
    parts[-1] = K.move(parts[-1], (0, 0, -.0002), (0, 0, 0))
    if wing:
        tail = K.box('wing', (-.0490, -.0290, .0350), (-.0360, .0290, .0375), yellow, .0008, 1)
        parts += [tail]+[K.box(f'post_{i}', (-.0440, s*.0180-.0015, .0270), (-.0400, s*.0180+.0015, .0352), yellow) for i, s in enumerate((-1, 1))]
        plate = K.box('word', (-.0485, -.0270, .0372), (-.0368, .0270, .0381), word)
        K.fit_uv(plate, (-.0270, -.0368), (.0270, -.0485), axes=(1, 0))
        parts.append(plate)
    return parts


@K.model
def pale_bowl(r=.062, height=.046, foot=.036, wall=.0030, rgb=(.62, .05, .10), nuts=True):
    """Plastic bowl, with pale nuts in it."""
    m, nut = K.material('kettle_bowl_%02d%02d%02d' % tuple(round(99*c) for c in rgb), rgb, .35), K.material('kettle_nut', (.80, .66, .47), .7)
    prof = [(0, 0), (foot, 0), (foot+.004, .0015), (.80*r, .40*height), (.95*r, .75*height), (r, height), (r-wall, height),
            (.95*r-wall, .76*height), (.80*r-wall, .42*height), (foot, wall+.001), (0, wall)]
    parts = [K.revolve('bowl', prof, m, 56)]
    if nuts:
        rng = np.random.default_rng(8)
        parts.append(K.revolve('nuts',
                               [(0, wall+.0005), (foot-.002, wall+.0016), (.80*r-wall-.0012, .42*height), (.3*r, .47*height), (0, .49*height)],
                               nut, 40))
        for i in range(26):
            a, q = rng.uniform(0, 2*pi), .66*r*rng.uniform(0, 1)**.5
            K.join(parts[-1], K.move(K.loft('nut', [[(x, w*cos(2*pi*k/10), .7*w*sin(2*pi*k/10)) for k in range(10)] for x, w in ((-.0085, .0015),
                    (-.0050, .0042), (.0015, .0050), (.0060, .0036),
                    (.0085, .0010))], nut), (q*cos(a), q*sin(a), .47*height), (rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(0, 360))))
    return parts


@K.model
def green_plate(r=.095, height=.028, foot=.055, wall=.0030, rgb=(.42, .62, .14)):
    """Deep plate of green plastic."""
    m = K.material('kettle_plate_green', rgb, .35)
    return [K.revolve('plate', [(0, 0), (foot, 0), (foot+.004, .0012), (.86*r, .60*height), (r, height),
                                (r-.0008, height+.0012), (r-.004, height+.0006), (.85*r-.002, .60*height+wall),
                                (foot+.002, wall+.0010), (0, wall)], m, 64)]


@K.model
def grey_remote(length=.158, width=.046, height=.019):
    """Grey remote control with rows of keys."""
    grey, key = K.material('grey_remote', (.62, .62, .63), .45), K.material('kettle_remote_key', (.13, .13, .15), .6)
    parts = [K.extrude('remote', K.rounded_rect((-length/2, -width/2), (length/2, width/2), .019, 8), 0, height, grey, .004, 3)]
    for i, x in enumerate(np.linspace(-.056, .050, 8)):
        for j, y in enumerate((-.012, 0, .012)):
            parts.append(K.extrude(f'key_{i}{j}', K.circle(.0036, 12), height-.0010, height+.0009, key)) if i != 4 else None
            if i != 4:
                K.move(parts[-1], (float(x), y, 0))
    parts.append(K.move(K.extrude('ring', K.circle(.013, 28), height-.0010, height+.0011, key), (float(np.linspace(-.056, .050, 8)[4]), 0, 0)))
    return parts


@K.model
def counter_steel_spoon(length=.185):
    """Steel tablespoon, bowl towards +x."""
    steel = K.material('kettle_spoon', (.66, .66, .67), .18, .95)
    q, rows = length/2, []
    for x, w, z, t in ((-q, .0040, .0022, .0020), (-q+.010, .0075, .0024, .0022), (-q+.050, .0062, .0050, .0022),
                       (.005, .0042, .0110, .0024), (.026, .0040, .0100, .0024), (.034, .0100, .0060, .0020),
                       (.044, .0165, .0030, .0018), (.058, .0195, .0012, .0018), (.072, .0180, .0014, .0018),
                       (.084, .0120, .0036, .0018), (q, .0040, .0066, .0018)):
        lift = .0062*(w/.0195)**2 if x > .030 else 0.
        up = [(x, w*u, z+lift*u*u+t) for u in np.linspace(1, -1, 9)]
        rows.append([(x, w*u, z+lift*u*u) for u in np.linspace(-1, 1, 9)]+up)
    return [K.loft('spoon', rows, steel)]


@K.model
def dice(side=.0150):
    """Two white dice side by side, one a little turned."""
    white, dot = K.material('dice', (.86, .86, .83), .4), K.material('kettle_dot', (.05, .05, .06), .5)
    out = []
    for i, (x, y, yaw, pips) in enumerate(((0, 0, 12, ((0, 0), (.0042, .0042), (-.0042, -.0042))),
            (.006, .0215, 40, ((.0040, .0040), (-.0040, -.0040), (-.0040, .0040), (.0040, -.0040))))):
        ob = K.box(f'die_{i}', (-side/2, -side/2, 0), (side/2, side/2, side), white, .0015, 2)
        for a, b in pips:
            K.join(ob, K.move(K.extrude('pip', K.circle(.0013, 10), side-.0010, side+.0002, dot), (a, b, 0)))
        out.append(K.move(ob, (x, y, 0), (0, 0, yaw)))
    return out


@K.model
def round_white_bin(r=.073, top=.098, height=.265):
    """Round white waste bin with a white bag folded over its rim."""
    white, bag = K.material('kettle_bin', (.80, .81, .83), .5), K.material('kettle_bag', (.86, .86, .87), .6)
    parts = [K.revolve('bin', [(0, 0), (r, 0), (r+.002, .003), (top, height), (top-.004, height), (r-.003, .006), (0, .006)], white, 48)]
    skin = [(top+.0120, height-.080), (top+.0160, height-.030), (top+.0140, height+.0120), (top-.0100, height+.0120),
            (top-.0180, height-.020), (top-.0330, height-.120), (.006, height-.140)]
    back = [(.006, height-.1425), (top-.0305, height-.1225), (top-.0155, height-.0205), (top-.0075, height+.0095),
            (top+.0118, height+.0095), (top+.0138, height-.030), (top+.0098, height-.079)]
    ring = K.revolve('bag', skin+back, bag, 60)
    for v in ring.data.vertices:                         # folds
        a = np.arctan2(v.co.y, v.co.x)
        q = 1+.035*sin(5*a)+.018*sin(11*a+1)
        v.co = (v.co.x*q, v.co.y*q, v.co.z+.007*sin(3*a))
    return parts+[ring]


# ---- the black table in the sun ----------------------------------------------------------------------------------------------------------------------------------------------

def _label(path, w, h, rgb, text, ink, size, bands=()):
    """A plain label with a word on it. Our own drawing. bands: (from, to, colour), shares of the height."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (w, h), rgb)
    d = ImageDraw.Draw(im)
    for a, b, c in bands:
        d.rectangle((0, h*a, w, h*b), fill=c)
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', size)
    except OSError:
        font = ImageFont.load_default(size)
    for k in (.25, .75) if w > 2*h else (.5,):
        d.text((w*k, h/2), text, font=font, fill=ink, anchor='mm')
    im.save(path)
    return str(path)


@K.model
def counter_yellow_can(r=.0286, height=.157):
    """Slim drinks can, full and shut: yellow with a dark blue belt, silver ends. Origin: under its middle."""
    paint = K.material('kettle_can', rough=.28, metal=.25, image=_label(K.TEX/'kettle_can.png', 1024, 768, (214, 178, 20),
            'LIMONATA', (225, 200, 60), 84, ((.36, .64, (26, 32, 52)), (.64, .655, (230, 226, 210)))))
    steel = K.material('kettle_can_steel', (.72, .72, .73), .22, .9)
    wall = [(r, z) for z in np.linspace(.0090, height-.0075, 14)]
    can = K.revolve('can', [(0, .0030), (.0200, .0030), (.0225, 0), (.0240, 0), (.0262, .0040), *wall,
                            (.0272, height-.0030), (.0268, height-.0008), (.0260, height), (.0250, height-.0006),
                            (.0242, height-.0045), (0, height-.0045)], paint, 56)
    K.paint(can, steel, lambda c, n: c.z < .0050 or c.z > height-.0046 or (c.x*c.x+c.y*c.y)**.5 < .0245)
    tab = K.extrude('tab', K.rounded_rect((-.0060, -.0080), (.0130, .0080), .0070, 6), height-.0044, height-.0030, steel)
    return [can, tab]


@K.model
def green_carrier(pitch=.0612, height=.080, bottles=True, wall=.0024, full=False):
    """Carton for four bottles, green and black, open at the top, a low cross inside. The cell at -x +y is empty (full: not), in the other three stand small bottles with bright green caps. Origin: under its middle."""
    print_ = K.material('kettle_carton', rough=.6, image=_label(K.TEX/'kettle_carton.png', 1024, 512, (22, 26, 22),
            'MARGARITA', (120, 190, 40), 70, ((0, .20, (74, 150, 34)), (.80, 1, (74, 150, 34)))))
    brown, glass = K.material('kettle_carton_in', (.50, .37, .22), .85), K.material('kettle_bottle', (.62, .74, .68), .15)
    cap = K.material('kettle_cap', (.10, .62, .20), .4)
    q = pitch+wall
    parts = [K.box('base', (-q, -q, 0), (q, q, .0020), print_)]
    for i, (lo, hi) in enumerate((((-q, -q, .0022), (q, -q+wall, height)), ((-q, q-wall, .0022), (q, q, height)),
                                  ((-q, -q+wall+.0001, .0022), (-q+wall, q-wall-.0001, height)),
                                  ((q-wall, -q+wall+.0001, .0022), (q, q-wall-.0001, height)))):
        side = K.box(f'side_{i}', lo, hi, print_)
        K.fit_uv(side, (-q, 0), (q, height), axes=((0, 2) if i < 2 else (1, 2)), flip=i in (1, 2))
        out = (lambda c, n, s=(-1, 1)[i % 2], a=i // 2: (n.y if a == 0 else n.x)*s < .5)
        K.paint(side, brown, out)
        parts.append(side)
    parts += [K.box('cross_a', (-q+wall+.0001, -wall/2, .0022), (q-wall-.0001, wall/2, .052), brown),
              K.box('cross_b1', (-wall/2, -q+wall+.0001, .0022), (wall/2, -wall/2-.0001, .052), brown),
              K.box('cross_b2', (-wall/2, wall/2+.0001, .0022), (wall/2, q-wall-.0001, .052), brown)]
    if bottles:
        for i, (x, y) in enumerate(((1, 1), (1, -1), (-1, -1))+((-1, 1),)*full):
            b = K.revolve(f'bottle_{i}',
                          [(0, 0), (.0260, 0), (.0285, .0025), (.0285, .0900), (.0260, .1050), (.0180, .1220), (.0125, .1350), (.0120, .1500), (0, .1500)],
                          glass, 40)
            c = K.revolve(f'cap_{i}', [(0, .1502), (.0138, .1502), (.0138, .1680), (.0128, .1700), (0, .1700)], cap, 28)
            parts += [K.move(b, (x*pitch/2, y*pitch/2, .0022)), K.move(c, (x*pitch/2, y*pitch/2, .0022))]
    return parts


@K.model
def sun_room(ground=-.63, h=1.8, light=20., day=9., table=(.1720, -.62, 1.42, .66), turn=-14., window=1.75, right=-1.70):
    """A long black table (upper side at z = 0) in a room with a honey-coloured wood floor; behind it a wide window with a rolled bamboo blind through which the sun comes, on the right a dark red-brown wall with
    a bookcase, on the left a white door."""
    black = K.material('kettle_black_table', (.055, .048, .046), .42)
    floor = K.material('kettle_sun_floor', rough=.4, image=str(K.TEX/'honey_wood.jpg'))
    wall, dark = K.material('kettle_sun_wall', (.62, .58, .52), .9), K.material('kettle_sun_dark', (.26, .13, .10), .8)
    white, blind = K.material('kettle_den_white', (.80, .79, .76), .5), K.material('kettle_bamboo', (.86, .74, .62), .8, emit=.25*day)
    gap = K.material('kettle_bamboo_gap', (.98, .95, .88), .8, emit=.5*day)
    lamp = K.material('kettle_lamp', (1., .97, .92), .5, emit=light)
    sun = K.material('kettle_sun', (1., .96, .88), .5, emit=3.*day)
    colours = [K.material(f'kettle_book_{i}', c,
                          .7) for i, c in enumerate(((.45, .10, .08), (.12, .20, .34), (.55, .45, .22), (.16, .28, .18), (.60, .57, .52)))]
    X0, X1, Y0, Y1, g = -1.6, window, right, 1.75, ground
    a0, b0, a1, b1 = table
    top = K.box_uv(K.box('table', (a0, b0, -.030), (a1, b1, 0), black, .003, 2), .9)
    legs = [K.box(f'leg_{i}', (x, y, g+.0002), (x+.06, y+.06, -.0302), black, .003,
                  1) for i, (x, y) in enumerate(((a0+.028, b0+.03), (a1-.09, b0+.03), (a0+.028, b1-.09), (a1-.09, b1-.09)))]
    parts = [K.move(ob, (0, 0, 0), (0, 0, turn)) for ob in [top]+legs]
    parts += [K.box_uv(K.box('floor', (X0, Y0, g-.05), (X1, Y1, g), floor), .8),
              K.box('ceiling', (X0, Y0, h), (X1, Y1, h+.05), white), K.box('wall_far', (X1, Y0, g), (X1+.08, Y1, h), wall),
              K.box('wall_near', (X0-.08, Y0, g), (X0, Y1, h), wall),
              K.box('wall_left', (X0, Y1, g), (X1, Y1+.08, h), wall), K.box('wall_right', (X0, Y0-.08, g), (X1, Y0, h), dark)]
    parts += [K.box('sill', (X1-.10, -1.2, -.02), (X1-.0004, 1.5, .02), white, .004, 1)]+[K.box(f'frame_{i}',
                    (X1-.05, y, .0202), (X1-.0004, y+.05, 1.60), white) for i, y in enumerate((-1.2, .10, 1.45))]
    for k, (a, b) in enumerate(((-1.1498, .0998), (.1502, 1.4498))):
        parts += [K.box(f'blind_{k}_{i}', (X1-.026, a, z), (X1-.010, b, z+.040), blind if i % 2 else gap) for i, z in enumerate(np.arange(.021, 1.40, .0404))]
        parts.append(K.box(f'sun_{k}', (X1-.026, a, 1.47), (X1-.010, b, 1.66), sun))          # the light itself comes over the blind
    parts += [K.box('door', (-.9, Y1-.045, g+.0002), (-.05, Y1-.0004, 1.42), white, .004, 1),
              K.box('case', (.35, Y0+.0004, g+.0002), (1.35, Y0+.02, 1.2), dark)]
    parts += [K.box(f'case_side_{i}', (x, Y0+.0202, g+.0002), (x+.02, Y0+.28, 1.2), dark) for i, x in enumerate((.35, 1.33))]
    rng = np.random.default_rng(5)
    for j, z in enumerate(np.arange(g+.10, 1.15, .36)):
        parts.append(K.box(f'board_{j}', (.3702, Y0+.0202, z), (1.3298, Y0+.28, z+.02), dark))
        x = .3705
        for i in range(16):
            w = rng.uniform(.022, .058)
            parts.append(K.box(f'book_{j}_{i}', (x, Y0+.0204, z+.0202),
                               (x+w, Y0+rng.uniform(.17, .24), z+rng.uniform(.20, .31)), colours[int(rng.integers(5))]))
            x += w+.001
            if x > 1.26:
                break
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((.2, .3), (.2, -.8)))]
    return K.cut_up(parts)


@K.model
def cards():
    """A worn pack of playing cards, blue backs, not quite in line."""
    white, blue = K.material('kettle_card', (.86, .85, .82), .5), K.material('kettle_card_back', (.22, .33, .55), .5)
    out = []
    for i, (z, h, yaw, x) in enumerate(((0, .0050, 0, 0), (.0051, .0045, 9, .003), (.0097, .0040, -4, -.002))):
        out.append(K.move(K.extrude(f'cards_{i}', K.rounded_rect((-.0315, -.044), (.0315, .044), .003, 4), 0, h, white), (x, 0, z), (0, 0, yaw)))
    out.append(K.move(K.extrude('back', K.rounded_rect((-.0275, -.040), (.0275, .040), .002, 4), 0, .0003, blue), (-.002, 0, .0138), (0, 0, -4)))
    return out


@K.model
def counter_tape_roll(r=.074, hole=.038, height=.046):
    """Large roll of grey-blue cloth tape, lying flat on a sheet of brown paper."""
    tape, card = K.material('kettle_tape', (.30, .37, .44), .35, .2), K.material('kettle_tape_core', (.60, .50, .36), .8)
    paper = K.material('kettle_paper', (.72, .65, .53), .9)
    return [K.extrude('paper', [(-.16, -.10), (.05, -.13), (.13, .02), (.02, .14), (-.13, .10)], 0, .0008, paper),
            K.revolve('tape', [(hole+.004, .0010), (r-.001, .0010), (r, .0020), (r, height-.001), (r-.001, height), (hole+.004, height)], tape, 64),
            K.revolve('core', [(hole, .0010), (hole+.0039, .0010), (hole+.0039, height), (hole, height)], card, 48)]


@K.model
def oat_tray(shut=False):
    """Clear plastic punnet with pale oats and a green plastic spoon in it. shut: without the spoon, with its clear lid on, under it a blue and black snack bar."""
    clear = K.material('kettle_punnet', (.80, .83, .83), .15)
    oats, green = K.material('kettle_oats', rough=.9, image=_oats(K.TEX/'kettle_oats.png')), K.material('kettle_cap', (.10, .62, .20), .4)
    box = K.loft('punnet', [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), .016, 6)] for z, a, b in ((0, .060, .046),
            (.048, .072, .058), (.050, .078, .064), (.052, .078, .064), (.051, .070, .056), (.0030, .0585, .0445))], clear)
    fill = K.loft('oats',
                  [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), .013, 6)] for z, a, b in ((.0036, .0570, .0430), (.0340, .0650, .0510))],
                  oats)
    K.box_uv(fill, .10)
    spoon = K.move(K.box('spoon', (-.055, -.0045, -.0012), (.055, .0045, .0012), green, .001, 1), (.020, .035, .0590), (0, 6, 25))
    if shut:
        ring = lambda a, b, n=.014: K.rounded_rect((-a, -b), (a, b), n, 6)
        lid = K.loft('lid', [[(x, y, z) for x, y in ring(a, b)] for z, a, b in ((.0524, .080, .066), (.0560, .078, .064),
                (.0680, .072, .058), (.0695, .070, .056), (.0680, .069, .055),
                (.0550, .076, .062))], K.material('kettle_lid_clear', (.80, .83, .83), .12, clear=.9))
        blue, dark = K.material('kettle_bar', (.05, .30, .72), .3), K.material('kettle_bar_dark', (.05, .05, .06), .35)
        return [box, fill, K.box('bar_a', (-.052, -.016, .0344), (-.0001, .016, .0444), blue, .003, 2),
                K.box('bar_b', (.0001, -.016, .0344), (.052, .016, .0444), dark, .003, 2), lid]
    return [box, fill, spoon]


# ---- the same table on the same day, forty minutes later: things of brush_on_green_lid ------------------------------------------------------------------------------------

@K.model
def small_scrub_brush(length=.118, wide=.037, height=.072, bar=.021):
    """Small scrubbing brush on its bristles: white body with a green label, a dark grey grip along the top, joined to the body at both ends; +x is the end that hangs from the hand last (behind). Origin: under its middle."""
    white, grey = K.material('kettle_brush', (.84, .84, .80), .45), K.material('kettle_brush_grip', (.10, .105, .115), .6)
    green, hair = K.material('kettle_brush_label', (.34, .62, .22), .5), K.material('kettle_bristles', (.80, .80, .76), .9)
    black = K.material('kettle_print_dark', (.03, .03, .03), .6)
    a, w = length/2, wide/2
    def oval(k, z, x0=-a, x1=a):
        """The outline of the body: round at the nose (-x), narrower at the tail."""
        n = 40
        out = []
        for i in range(n):
            t = 2*pi*i/n
            c, s = np.cos(t), np.sin(t)
            x = np.sign(c)*abs(c)**.55*(a-k)
            y = np.sign(s)*abs(s)**.62*(w-k)*(1-.20*max(0, x)/a)
            out.append((float(x), float(y), z))
        return out
    body = K.loft('body', [oval(.0015, .0220), oval(0, .0235), oval(0, .0350), oval(.0020, .0375)], white)
    bristles = K.loft('bristles', [oval(-.0005, 0), oval(.0015, .0100), oval(.0030, .0219)], hair)
    label = K.extrude('label', K.rounded_rect((-.044, -.0125), (.012, .0125), .003, 4), .0376, .0380, green)
    hole = K.extrude('hole', K.rounded_rect((-.0435, -.0060), (-.0335, .0060), .004, 5), .0381, .0384, black)
    # the grip: one piece, a bar that comes down at both ends (side view x, z)
    top, low = height, height-.0165
    side = [(-.0400, low+.002), (-.0385, low), (-.0310, low), (-.0290, .0385), (-.0200, .0385), (-.0170, low), (.0300, low),
            (.0420, .0480), (.0450, .0386), (.0560, .0386), (.0555, .0520), (.0480, .0640), (.0340, top-.001), (.0250, top),
            (-.0360, top), (-.0400, top-.0030)]
    grip = K.extrude('grip', side, -bar/2, bar/2, grey, .0022, 2, axes='xzy')
    return [body, bristles, label, hole, grip]


@K.model
def lidded_tin(r=.0455, height=.0755):
    """Low round tin with a yellow-green label and a dark green plastic lid with a raised rim's edge, flat on top. Origin: under its middle."""
    paint = K.material('kettle_tin', rough=.4, image=_label(K.TEX/'kettle_tin.png', 1024, 256, (150, 172, 74), 'pistachio',
            (230, 236, 200), 60, ((0, .10, (110, 130, 50)), (.90, 1, (110, 130, 50)))))
    lid, ink = K.material('kettle_tin_lid', (.02, .30, .23), .35), K.material('kettle_tin_word', (.20, .55, .46), .5)
    can = K.revolve('tin', [(0, 0), (r-.0050, 0), (r-.0035, .0015), (r-.0035, height-.0130), (0, height-.0130)], paint, 56)
    top = K.revolve('lid', [(0, height-.0128), (r-.0010, height-.0128), (r, height-.0118), (r, height-.0010), (r-.0010, height), (0, height)], lid, 56)
    return [can, top]


@K.model
def orange_tin(r=.041, height=.058):
    """Orange snack tin, silver rim, with a blue wrapped bar lying across its top."""
    paint, steel = K.material('kettle_snack', (.72, .24, .05), .4), K.material('kettle_can_steel', (.72, .72, .73), .22, .9)
    blue, dark = K.material('kettle_bar', (.05, .30, .72), .3), K.material('kettle_bar_dark', (.05, .05, .06), .35)
    return [K.revolve('tin', [(0, 0), (r-.002, 0), (r-.001, .001), (r-.001, height-.004), (0, height-.004)], paint, 48),
            K.revolve('rim', [(0, height-.0038), (r, height-.0038), (r, height), (0, height)], steel, 48),
            K.move(K.box('bar_a', (-.060, -.016, 0), (-.0001, .016, .010), blue, .003, 2), (0, 0, height+.0002), (0, 0, 0)),
            K.move(K.box('bar_b', (.0001, -.016, 0), (.060, .016, .010), dark, .003, 2), (0, 0, height+.0002), (0, 0, 0))]


@K.model
def paper_and_card():
    """A square of white kitchen paper, flat, and one playing card beside its corner."""
    white, card = K.material('kettle_white_paper', (.86, .83, .74), .9), K.material('kettle_card', (.86, .85, .82), .5)
    blue = K.material('kettle_card_back', (.22, .33, .55), .5)
    return [K.box('paper', (-.080, -.080, 0), (.080, .080, .0006), white),
            K.move(K.extrude('card', K.rounded_rect((-.0315, -.044), (.0315, .044), .003, 4), 0, .0005, card), (.030, .127, 0), (0, 0, 12)),
            K.move(K.extrude('back', K.rounded_rect((-.0275, -.040), (.0275, .040), .002, 4), .00052, .0008, blue), (.030, .127, 0), (0, 0, 12))]


@K.model
def snack_boxes():
    """Seen at the window: a flat orange box, a pile of white napkins on a dark tray, a standing silver and green bag. Origin: on the table, under the pile."""
    orange, white = K.material('kettle_orange_box', (.82, .30, .08), .5), K.material('kettle_box_side', (.82, .80, .74), .6)
    paper, dark = K.material('kettle_white_napkin', (.84, .82, .76), .9), K.material('kettle_tray_dark', (.03, .03, .032), .5)
    silver, green = K.material('kettle_bag_silver', (.62, .63, .62), .4), K.material('kettle_bag_green', (.05, .45, .30), .4)
    ink = K.material('kettle_print_dark', (.03, .03, .03), .6)
    out = [K.move(K.box('box', (-.075, -.160, 0), (.075, .160, .058), white, .002, 1), (.275, .060, 0), (0, 0, 24)),
           K.move(K.box('box_top', (-.074, -.159, .0582), (.074, .159, .0590), orange), (.275, .060, 0), (0, 0, 24))]
    out += [K.move(K.revolve(f'eye_{i}', [(0, .0592), (.024, .0592), (.024, .0596), (0, .0596)], white, 32),
                   (.275+.022*c, .060+.05*(i-.5), 0)) for i, c in ((0, -1), (1, 1))]
    out += [K.move(K.revolve(f'pupil_{i}', [(0, .0598), (.011, .0598), (.011, .0601), (0, .0601)], ink, 24),
                   (.275+.022*c, .060+.05*(i-.5), 0)) for i, c in ((0, -1), (1, 1))]
    out += [K.move(K.box('tray', (-.110, -.130, 0), (.110, .130, .034), dark, .003, 1), (0, 0, 0), (0, 0, 18))]
    out += [K.move(K.box(f'napkin_{i}', (-.095, -.095, 0), (.095, .095, .0075), paper, .002, 1),
                   (.004*(i % 2), .003*i, .0342+.0077*i), (0, 0, 14+5*(i % 3))) for i in range(5)]
    bag = K.loft('bag', [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), min(a, b)*.7, 5)] for z, a, b in ((0, .024, .046),
            (.040, .028, .052), (.150, .012, .056), (.215, .0022, .058))], silver)
    out += [K.move(bag, (.030, .215, 0), (0, 0, 12)), K.move(K.loft('bag_side', [[(x, y,
            z) for x, y in K.rounded_rect((-a, -b), (a, b), .002, 2)] for z, a, b in ((.030, .0294, .018), (.150, .0135,
            .018), (.212, .0036, .018))], green), (.0370, .2480, 0), (0, 0, 12))]
    return out


# ---- the same table two hours earlier: things of tape_off_napkins ------------------------------------------------------------------------------------------------------------

@K.model
def dark_duct_tape(r=.0840, hole=.0410, height=.0380):
    """Large roll of dark blue cloth tape with a printed white core. Lies flat, origin under its middle."""
    tape, card = K.material('kettle_duct', (.085, .115, .200), .38, .1), K.material('kettle_duct_core', (.80, .79, .75), .7)
    ink = K.material('kettle_duct_ink', (.10, .16, .40), .7)
    out = [K.revolve('tape',
                     [(hole+.0031, .0002), (r-.0012, .0002), (r, .0014), (r, height-.0014), (r-.0012, height-.0002), (hole+.0031, height-.0002)],
                     tape, 80), K.revolve('core', [(hole, 0), (hole+.0030, 0), (hole+.0030, height), (hole, height)], card,
                     80)]
    return out+[K.revolve(f'line_{i}', [(a, height), (a+.0006, height), (a+.0006, height+.0002), (a, height+.0002)], ink,
                          64) for i, a in enumerate((.0520, .0610, .0700, .0780))]


@K.model
def white_napkin_pile(step=.0076):
    """A thick pile of white paper napkins on a flat black box, 96 mm high together (step: how thick one of the eight layers is). Origin: on the table, under the pile's middle."""
    dark, a = K.material('kettle_tray_dark', (.03, .03, .032), .5), K.material('kettle_white_napkin', (.84, .82, .76), .9)
    b = K.material('kettle_napkin_edge', (.70, .67, .58), .9)
    out = [K.box('box', (-.112, -.100, 0), (.112, .100, .0350), dark, .003, 1)]
    return out+[K.move(K.box(f'napkin_{i}', (-.097, -.087, 0), (.097, .087, step-.0002), a if i % 2 else b, .0025, 2),
                       (.0012*(i % 3-1), .0014*((i*2) % 3-1), .0352+step*i), (0, 0, .8*((i*5) % 4-1.5))) for i in range(8)]


@K.model
def eye_box(width=.170, depth=.085, height=.270):
    """Tall orange box of cereal with a cartoon face: two large eyes, a smile. Its face looks along -x."""
    orange, side = K.material('kettle_eye_orange', (.74, .30, .13), .55), K.material('kettle_box_side', (.82, .80, .74), .6)
    white, ink = K.material('kettle_white_napkin', (.84, .82, .76), .9), K.material('kettle_print_dark', (.03, .03, .03), .6)
    brown = K.material('kettle_eye_brown', (.34, .11, .05), .6)
    body = K.box('box', (0, -width/2, 0), (depth, width/2, height), side, .002, 1)
    K.paint(body, orange, lambda c, n: n.x < -.5)
    out = [body]
    disc = lambda name, y, z, a, b, x, m: K.extrude(name,
            [(y+a*np.cos(t), z+b*np.sin(t)) for t in np.linspace(0, 2*np.pi, 28, endpoint=False)], -x, -x+.0004, m,
            axes='yzx')
    for i, y in enumerate((-.036, .036)):
        out += [disc(f'ring_{i}', y, .150, .034, .039, .0006, ink), disc(f'eye_{i}', y, .150, .030, .035, .0012, white),
                disc(f'birch_{i}', y-.004, .148, .016, .020, .0018, brown),
                disc(f'pupil_{i}', y-.004, .148, .008, .011, .0024, ink)]
    t = np.linspace(-1, 1, 15)
    smile = [(.062*u, .078+.026*u*u) for u in t]+[(.062*u, .070+.026*u*u) for u in t[::-1]]
    return out+[K.extrude('smile', smile, -.0006, -.0002, ink, axes='yzx')]


@K.model
def small_green_bottle():
    """Small pale green glass bottle, drawn solid, with a bright green cap."""
    glass, cap = K.material('kettle_bottle', (.62, .74, .68), .15), K.material('kettle_cap', (.10, .62, .20), .4)
    return [K.revolve('bottle',
                      [(0, 0), (.0260, 0), (.0285, .0025), (.0285, .0900), (.0260, .1050), (.0180, .1220), (.0125, .1350), (.0120, .1500), (0, .1500)],
                      glass, 40), K.revolve('cap', [(0, .1502), (.0138, .1502), (.0138, .1680), (.0128, .1700), (0, .1700)],
                      cap, 28)]


@K.model
def paper_sheet(side=.24):
    """A square sheet of white kitchen paper, smooth and flat, with a pale blue line along two edges."""
    white, blue, a = K.material('kettle_white_paper', (.86, .83, .74), .9), K.material('kettle_sheet_line', (.42, .56, .72), .9), side/2
    return [K.box('sheet', (-a, -a, 0), (a, a, .0006), white),
            *(K.box(f'line_{i}', (-a+.002, y-.004, .00062), (a-.002, y+.004, .0008), blue) for i, y in enumerate((-a+.018, a-.018)))]


@K.model
def blue_playing_card():
    """One playing card, blue back up."""
    white, blue = K.material('kettle_card', (.86, .85, .82), .5), K.material('kettle_card_back', (.22, .33, .55), .5)
    return [K.extrude('card', K.rounded_rect((-.0315, -.044), (.0315, .044), .003, 4), 0, .0005, white),
            K.extrude('back', K.rounded_rect((-.0275, -.040), (.0275, .040), .002, 4), .00052, .0008, blue)]
