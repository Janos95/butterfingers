"""Things and rooms of DROID's TRI recordings 52ca9b6a around a kitchen trolley with a maple top, October and November 2023.

Everything was clicked in both room cameras, whose rays pass each other within 0.1 to 6 mm. The room's origin is the trolley's front edge (the one to the arm) at the height of its top: x across the top, y along it."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K, textures as T
from models.microwave_and_mugs import _wire, shell


# ---- the compost bin with the green lid

# Right half of the lid seen from above, m from the hinge line (v) and from the middle (u), taken from both room cameras through the plane of the open lid.
_LID = [(0, .2050), (.021, .2042), (.041, .2015), (.061, .1965), (.081, .1905), (.101, .1845), (.117, .1780),
        (.1285, .1700), (.1360, .1590), (.1395, .1450), (.1395, .1290), (.1375, .1090), (.1330, .0870), (.1265, .0650),
        (.1180, .0430), (.1080, .0250), (.0960, .0120), (.0830, .0045), (.0680, .0010), (.0600, .0005), (.0450, 0),
        (.0300, 0), (.0150, 0), (0, 0)]
_MID = np.array([0, .100])


def _lid_line(grow=0.):
    """The outline all round, counter-clockwise from the front, made larger by `grow`."""
    r = _LID
    P = np.array([(-u, v) for u, v in r]+[(u, v) for u, v in r[::-1][1:-1]])
    d = np.roll(P, -1, 0)-np.roll(P, 1, 0)
    n = np.stack([d[:, 1], -d[:, 0]], 1)/np.linalg.norm(d, axis=1)[:, None]
    return P+n*grow


def _step(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


def _food(path):
    """The sticker on the front: a green frame, two rows of small pictures, grey lines of print."""
    w, h = 900, 690
    im = Image.new('RGB', (w, h), (238, 238, 230))
    d = ImageDraw.Draw(im)
    d.rectangle((8, 8, w-9, h-9), outline=(30, 92, 66), width=10)
    r = np.random.default_rng(6)
    for y, n in ((52, 30), (92, 26), (560, 9), (584, 9), (608, 7)):
        d.line((60 if y > 200 else 200, y, 60+n*24 if y > 200 else 840, y), fill=(120, 140, 128), width=9)
    spots = [((150, 220), (200, 150, 60)), ((345, 215), (178, 92, 52)), ((560, 200), (204, 142, 60)),
             ((765, 200), (190, 130, 72)), ((170, 420), (142, 146, 150)), ((370, 430), (66, 48, 46)),
             ((585, 420), (198, 172, 112)), ((760, 410), (112, 92, 70))]
    for (x, y), c in spots:
        for _ in range(9):
            a, b = r.normal(0, 26, 2)
            q = tuple(int(np.clip(v+r.normal(0, 22), 0, 255)) for v in c)
            d.ellipse((x+a-34, y+b*.7-20, x+a+34, y+b*.7+20), fill=q)
    im.save(path)
    return path


SLOPE = radians(-15.)                                    # the rim, and the shut lid on it, falls towards the front


@K.model
def compost_bin(open=0., stop=91., hinge=.255, bag=True):
    """Kitchen compost bin: white bucket with a thin pale green bag over its rim, green lid on a hinge at the back, green carrying hoop hanging down behind. Origin under the hinge line on the table, x along the hinge,
    y to the front. `open` and `stop`: degrees between the shut lid and where it stands, and how far it goes."""
    green, white = K.material('cb_green', (.045, .36, .115), .38), K.material('cb_white', (.80, .81, .77), .45)
    film = K.material('cb_film', (.66, .76, .68), .4)
    hoop = K.material('cb_hoop', (.035, .29, .10), .42)
    # Bucket: an upright loft from the foot to the sloping rim.
    n = len(_lid_line())
    def sole(u, v):                                      # nearly a rectangle, the front bulging
        if v <= .012:
            return .084*u/.096, .034
        if v < .159:
            return .084+.002*_step((v-.012)/.147), .034+.114*(v-.012)/.147
        return .086*u/.136, .148+.013*(1-(u/.136)**2)
    half = [sole(u, v) for u, v in _LID]
    foot = np.array([(-u, v) for u, v in half]+[(u, v) for u, v in half[::-1][1:-1]])
    rim = _lid_line(-.0075)
    rim[:, 1] = np.maximum(rim[:, 1], .0105)
    def ring(t, inner=0.):
        p = foot*(1-t)+rim*t
        c = p.mean(0)
        d = p-c
        p = c+d*(1-inner/np.linalg.norm(d, axis=1)[:, None])
        top = hinge+p[:, 1]*np.tan(SLOPE)-.0105
        return [(x, y, z) for (x, y), z in zip(p, top*t)]
    body = K.loft('bucket', [ring(t) for t in np.linspace(0, 1, 15)], white)
    K.cut(body, K.loft('hollow', [[(x, y, z+.004) for x, y, z in ring(t, .0032)] for t in (.012, .3, .6, .85, 1.03)], film))
    K.paint(body, film, lambda c, m: bag and c.z > hinge+c.y*np.tan(SLOPE)-.046)
    parts = [body]
    if bag:                                              # what hangs over the rim, crumpled at the two back corners
        r = np.random.default_rng(3)
        for i, s in enumerate((-1, 1)):
            for j in range(5):
                a = K.revolve(f'crumple_{i}{j}', [(0, -.016), (.010, -.012), (.0145, 0), (.010, .012), (0, .016)], film, 9)
                K.move(a, rot=(float(r.uniform(0, 80)), float(r.uniform(0, 80)), 0))
                y = .020+.017*j
                parts.append(K.move(a, (s*(np.interp(y, (0, .02, .05, .09), (.082, .101, .119, .131))+.004), y, hinge+y*np.tan(SLOPE)-.052-.006*(j % 2))))
    # Sticker on the bulging front, 1 mm proud.
    P = {t: np.array(ring(t, -.0009)) for t in (.20, .80)}
    k = [i for i in range(n) if P[.80][i][1] > .06 and abs(P[.80][i][0]) < .100]
    k.sort(key=lambda i: P[.80][i][0])
    loops = [[tuple(P[.20][i]), tuple(P[.80][i]), tuple(P[.80][i]+(0, -.0022, 0)), tuple(P[.20][i]+(0, -.0022, 0))] for i in k]
    lo, hi = min(P[.80][i][0] for i in k), max(P[.80][i][0] for i in k)
    s = K.loft('sticker', loops, K.material('cb_sticker', rough=.45, image=_food(K.TEX/'cb_food.png')))
    uv = s.data.uv_layers.new(name='UVMap').data
    for f in s.data.polygons:
        for li in f.loop_indices:
            p = s.data.vertices[s.data.loops[li].vertex_index].co
            t = (p.z-.045)/(.150-.045)
            half = .5*(hi-lo)*(.70+.30*np.clip((p.z-.04)/.12, 0, 1))
            uv[li].uv = .5-p.x/(2*half), t
    parts.append(s)
    # Hoop: from pivots at the sides down behind the bucket.
    a = [(-.1380, .070, .205), (-.1385, .040, .170), (-.1320, .010, .130), (-.105, -.012, .092), (-.055, -.022, .073), (0, -.024, .068)]
    path = a+[(-x, y, z) for x, y, z in a[::-1][1:]]
    parts.append(K.sweep('hoop', K.smooth(path, 5), K.rounded_rect((-.008, -.003), (.008, .003), .0025, 3), hoop, (0, 1, 0)))
    parts += [K.box(f'pivot_{i}', (min(s*.1235, s*.1405), .060, .196), (max(s*.1235, s*.1405), .080, .216), hoop, .003, 2) for i, s in enumerate((-1, 1))]
    # Lid, first level with the hinge in the origin, then sloped.
    def high(p):
        d = np.linalg.norm(p-_MID, axis=1)
        return d
    line, up = _lid_line(), lambda v: .003+.019*_step((v-.008)/.055)
    lip = lambda u: .011*_step((.034-abs(u))/.012)
    front = _step((line[:, 1]-.12)/.05)[:, None]         # the front rim flares: its lower edge stands further out than its upper one
    crown, foot_ = line*(1-front)+_lid_line(-.006)*front, line*(1-front)+_lid_line(0)*front
    tongue = np.array([_step((.034-abs(u))/.012) for u in line[:, 0]])*front[:, 0]
    foot_ = foot_+np.stack([0*tongue, .0035*tongue], 1)
    def loop(s, w, edge=crown):
        p = _MID+(edge-_MID)*s
        return [(x, y, w(x, y, l)) for (x, y), l in zip(p, line)]
    def dome(s, sink=0.):
        t = _step((1-s)/.62)
        return lambda x, y, l: .024*t*(1-.75*np.exp(-(x/.050)**2)*np.clip(1-y/.085, 0, 1))+.002*min(1, (1-s)/.05)-sink
    bottom = lambda x, y, l: -up(l[1])-(lip(l[0]) if l[1] > .15 else 0)
    inside = [loop(s, dome(s, .0026)) for s in (.10, .30, .50, .65, .80, .92, .978)]
    outside = [loop(s, dome(s)) for s in (1.0, .985, .95, .88, .80, .65, .50, .30, .10)]
    leaf = K.loft('lid', inside+[loop(.980, bottom, foot_), loop(.999, bottom, foot_)]+outside, green)
    K.cut(leaf, K.extrude('slot', K.oval(0, -.0195, .021, .0060, .0060, 2., 28), .185, .235, green, axes='xzy'))
    K.join(leaf, K.extrude('flap',
                           [(-.057, .012), (-.057, -.009), (-.030, -.0125), (0, -.0135), (.030, -.0125), (.057, -.009), (.057, .012)],
                           -.0014, .0012, green))
    K.move(leaf, rot=(np.degrees(SLOPE), 0, 0))
    joint = dict(joint='hinge', origin=[0., 0., hinge], axis=[1., 0., 0.], limits=[0., radians(stop)], q0=radians(open))
    leaf.location = joint['origin']
    return parts+[leaf], {'lid': joint}


# ---- what stands around it

@K.model
def pet_bottle(r=.0325, height=.205, dark=False):
    """Small clear water bottle, drawn pale and solid, with a blue label."""
    clear, label, red = K.material('pb_clear', (.66, .69, .68), .15), K.material('pb_label', (.25, .42, .62), .4), K.material('pb_red', (.72, .10, .09), .4)
    s, q = r/.0325, height/.205
    line = [(0, .001), (.020, .001), (.028, 0), (.031, .006)]
    line += [(.0325-.0014*(i % 2), .012+.0085*i) for i in range(11)]
    line += [(.0325, .108), (.0325, .142), (.030, .152), (.022, .172), (.0125, .186), (.0125, .189), (.0150, .190), (.0150, .204), (.0140, .205), (0, .205)]
    ob = K.revolve('bottle', [(a*s, b*q) for a, b in line], clear, 32)
    K.paint(ob, label, lambda c, n: .1085*q < c.z < .1415*q)
    band = [K.revolve(f'band_{i}', [(r+.0001, z*q), (r+.0005, z*q), (r+.0005, (z+.004)*q), (r+.0001, (z+.004)*q)], red,
                      32) for i, z in enumerate((.107, .139))]
    return [ob]+band


@K.model
def snack_bag(size=(.150, .070, .230)):
    """Stand-up bag of beans: green top, clear band that shows them, green and wine red print. Front to -y."""
    w, d, h = size
    green, beans = K.material('sb_green', (.12, .42, .13), .3), K.material('sb_beans', (.36, .27, .25), .5)
    print_, red = K.material('sb_print', (.22, .36, .18), .4), K.material('sb_red', (.26, .055, .085), .4)
    loops = []
    for z, f, g in ((0, .92, .85), (.012, 1, 1), (.06, 1, 1), (.10, 1, .92), (.13, 1, .80), (.15, 1, .66), (.165, 1, .54),
                    (.175, 1, .46), (.185, 1, .38), (.21, 1, .20), (.225, 1, .08), (.230, 1, .05)):
        loops.append([(x, y, z*h/.23) for x, y in K.oval(0, 0, w/2*f, d/2*g, d/2*g, 3.2, 40)])
    ob = K.loft('bag', loops, beans)
    K.paint(ob, green, lambda c, n: c.z > .172*h/.23)
    K.paint(ob, print_, lambda c, n: .075 < c.z < .145*h/.23 and c.x < .045)
    K.paint(ob, red, lambda c, n: .075 < c.z < .145*h/.23 and c.x > .045)
    return [ob]


@K.model
def salad_bowl(r=.200, height=.135):
    """Big bamboo salad bowl."""
    out = [(.055, 0), (.075, .001), (.110, .020), (.145, .048), (.172, .080), (.190, .110), (.200, .135)]
    s, q = r/.2, height/.135
    line = [(0, .0005)]+out+[(.193, .1352), (.183, .110), (.165, .081), (.138, .050), (.104, .024), (.070, .009), (0, .008)]
    ob = K.revolve('bowl', [(a*s, b*q) for a, b in line], K.material('sl_wood', rough=.35, image=_blocks(K.TEX/'sl_blocks.jpg')), 72)
    return K.cut_up([ob])


def _blocks(path):
    """Small glued bamboo blocks."""
    r, n = np.random.default_rng(12), 1024
    y, x = np.mgrid[0:n, 0:n]
    row = y*24//n
    col = ((x/n*40+r.uniform(0, 1, 24)[row]) % 40).astype(int)
    tone = r.uniform(0, 1, (24, 40))[row, col]
    rgb = T._mix([.47, .30, .14], [.66, .46, .24], tone)*(.94+.10*T._noise(n, n, (120, 6), 2))[..., None]
    return T._save(path, rgb)


def _maple(path):
    """Butcher block: pale maple staves along u, 40 mm wide, with a few brown stains."""
    r, n = np.random.default_rng(5), 2048
    y, x = np.mgrid[0:n, 0:n]
    row = y*26//n
    col = ((x/n*3+r.uniform(0, 1, 26)[row]) % 3).astype(int)
    tone = r.uniform(-.05, .05, (26, 3))[row, col]
    rgb = T._mix([.70, .55, .37], [.80, .66, .47], np.clip(.55*T._noise(n, n, (200, 4), 3)+.45*T._noise(n, n, (4, 3), 3), 0, 1))*(1+tone)[..., None]
    f = y*26/n % 1
    rgb *= (1-.12*((f < .03) | (f > .97)))[..., None]
    stain = np.clip((T._noise(n, n, (7, 7), 5)-.66)*6, 0, 1)
    return T._save(path, T._mix(rgb, np.array([.52, .33, .16]), .45*stain))


def _towel(path):
    n = 1024
    x = np.linspace(0, 1, n, endpoint=False)
    s = sum(((x > a) & (x < a+w)).astype(float) for a, w in ((.10, .02), (.15, .02), (.20, .05), (.29, .02), (.34, .02),
            (.70, .02), (.75, .02), (.80, .05), (.89, .02)))
    rgb = T._mix([.80, .80, .74], [.21, .30, .26], np.clip(np.tile(s, (n, 1)), 0, 1))*(.93+.10*T._noise(n, n, (90, 90), 2))[..., None]
    return T._save(path, rgb)


def _stripe_towel(name, x0, x1, y0, y1, top, edge, drop):
    """Folded striped towel on the raised counter; the part before `edge` hangs down by `drop`."""
    mat = K.material('tt_towel', rough=.95, image=_towel(K.TEX/'tt_towel.jpg'))
    n, loops = 14, []
    for i in range(n+1):
        x = x0+(x1-x0)*i/n
        z = top if x >= edge or not drop else top-drop*(edge-x)/(edge-x0)
        b = .003*sin(9*i)
        loops.append([(x, y0, z+.0004), (x, y1, z+.0004), (x, y1-.004, z+.020+b), (x, y0+.004, z+.017-b)])
    return K.box_uv(K.loft(name, loops, mat), .42)


def _foil_pan(foil):
    ring = lambda a, b, z, w=0.: [(x*(1+w*(k % 2)), y*(1+w*(k % 2)), z) for k, (x, y) in enumerate(K.rounded_rect((-a, -b), (a, b), .055, 12))]
    return K.loft('foil_pan', [ring(.125, .085, 0), ring(.129, .089, .004, .015), ring(.152, .112, .066, .015),
                               ring(.166, .126, .068), ring(.166, .126, .0695), ring(.150, .110, .0695),
                               ring(.126, .086, .008, .015), ring(.122, .082, .004)], foil)


@K.model
def trolley_room(light=7., day=3., ground=-.90, ends=(-.578, .476), stuff='bin', tissue=True):
    """Kitchen trolley with a maple top against the tiled side of a dark red raised counter; cream cupboards under a bright window at one end, a yellow door, a whiteboard and a white fridge at the other.
    stuff: 'bin' puts what stood there on 2 November 2023 on the raised counter, 'rack' what stood there on 31 October, 'cup' on 1 November."""
    h, g, (a, b) = 1.60, ground, ends
    wall, white = K.material('tr_wall', (.74, .70, .58), .85), K.material('tr_white', (.80, .79, .74), .45)
    cream = K.material('tr_cream', (.62, .62, .50), .5)
    maple = K.material('tr_maple', rough=.4, image=_maple(K.TEX/'tr_maple.jpg'))
    planks = K.material('tr_floor', rough=.35, image=T.planks(K.TEX/'microwave_planks.jpg'))
    red, tile = K.material('tr_redwood', (.27, .085, .045), .3), K.material('tr_tile', (.74, .74, .68), .3)
    dark = K.material('tr_dark', (.045, .045, .05), .5)
    yellow, board = K.material('tr_yellow', (.86, .62, .06), .6), K.material('tr_board', (.80, .80, .78), .25)
    ice = K.material('tr_fridge', (.72, .74, .76), .3)
    blue, steel = K.material('tr_drawer', (.10, .12, .16), .4), K.material('tr_steel', (.55, .55, .55), .3, .8)
    lamp, sky = K.material('tr_lamp', (1., .97, .90), .5, emit=light), K.material('tr_day', (.92, .96, 1.), .3, emit=day)
    x0, x1, y0, y1 = -2.5, 3.0, -1.90, 1.75
    parts = shell('', x0, x1, y0, y1, h, g, wall, planks, .9, white)
    # The trolley: staves run along y.
    top = K.box('top', (0, a, -.038), (.556, b, 0), maple, .002, 1)
    uv = (top.data.uv_layers.get('UVMap') or top.data.uv_layers.new(name='UVMap')).data
    for f in top.data.polygons:
        for li in f.loop_indices:
            p = top.data.vertices[top.data.loops[li].vertex_index].co
            uv[li].uv = p.y/1.05, (p.x+p.z)/1.05
    parts += [top, K.box('chest', (.022, a+.03, g+.10), (.540, b-.03, -.0382), white)]
    for i, (p, q) in enumerate(((-.05, -.17), (-.18, -.34), (-.35, -.56), (-.57, -.78))):
        for j, (c, d) in enumerate(((a+.04, (a+b)/2-.005), ((a+b)/2+.005, b-.04))):
            parts += [K.box(f'front_{i}{j}', (.004, c, q), (.0218, d, p), blue, .003, 1),
                      K.box(f'grip_{i}{j}', (-.014, (c+d)/2-.06, p-.035), (.0038, (c+d)/2+.06, p-.025), steel, .002, 1)]
    # Raised counter: tiles below, dark red wood on top.
    parts += [K.box('low_chest', (.5602, -1.10, g+.0002), (1.10, -.3352, -.02), red, .003, 1),
              K.box('back_wall', (.5602, -.335, g+.0002), (.70, 1.25, .1278), tile),
              K.box('board', (.512, -.350, .1280), (1.30, 1.27, .1560), red, .004, 2)]
    parts += [K.box(f'joint_{i}', (.5596, y, .0004), (.5601, y+.003, .1276), dark) for i, y in enumerate(np.arange(-.31, 1.2, .108))]
    # Cupboards and window behind the arm's left side; they stand 13 degrees askew to the trolley.
    askew = []
    askew += [K.box('cupboard', (-2.05, .022, g+.0002), (.95, .60, .0), cream), K.box('counter', (-2.05, 0, .0002), (.95, .60, .032), white, .004, 2)]
    for j, (c, d) in enumerate(((-1.80, -1.10), (-1.08, -.42), (-.40, .26), (.28, .93))):
        for i, (p, q) in enumerate(((-.045, -.19), (-.20, -.37), (-.38, -.58), (-.59, -.80))):
            askew += [K.box(f'cup_{j}{i}', (c, .004, q), (d, .0218, p), cream, .004,
                            2), K.move(K.revolve(f'knob_{j}{i}', [(0, 0), (.006, 0), (.006, .010), (.014, .016), (.011, .024), (0, .026)], steel, 14),
                            ((c+d)/2, .0038, (p+q)/2), (90, 0, 0))]
    grey, clear = K.material('tr_grey', (.18, .19, .20), .5), K.material('tr_box', (.42, .45, .46), .25)
    askew += [K.box('tub', (-.18, .17, .0324), (.20, .43, .20), clear, .015, 3),
              K.box('tray', (-.72, .06, .0324), (-.38, .26, .075), grey, .006, 2),
              K.box('rack', (-.85, .29, .0324), (-.32, .52, .13), grey, .01, 2)]
    parts += [K.move(p, (-.40, .82, 0), (0, 0, 13.5)) for p in askew]
    parts += [K.box('window', (-1.6, y1-.012, .22), (-.30, y1-.0002, 1.35), sky),
              K.box('window_2', (1.25, y1-.012, .30), (2.9, y1-.0002, 1.35), sky),
              K.box('window_post', (2.02, y1-.03, .30), (2.10, y1-.0124, 1.35), white)]
    parts += [K.box('window_side', (-.2998, y1-.03, .18), (-.24, y1-.0002, 1.40), white), K.box('sill', (-1.65, y1-.05, .17), (-.24, y1-.0002, .2196), white)]
    # The end with the yellow door.
    parts += [K.box('door', (-.02, y0+.0002, g+.0002), (.84, y0+.02, 1.25), yellow),
              K.box('post_a', (-.13, y0+.0002, g+.0002), (-.0202, y0+.035, 1.32), white, .003, 1),
              K.box('post_b', (.8402, y0+.0002, g+.0002), (.95, y0+.035, 1.32), white, .003, 1),
              K.box('post_c', (1.22, y0+.0002, g+.0002), (1.34, y0+.05, 1.5), white, .003, 1)]
    parts += [K.box('whiteboard', (1.42, y0+.0002, .02), (2.9, y0+.014, 1.35), board, .003, 1),
              K.box('sheet', (-.52, y0+.0002, .30), (-.18, y0+.002, 1.2), board),
              K.box('hook_rail', (-.62, y0+.0002, .24), (-.40, y0+.012, .262), K.material('tr_wood', (.42, .27, .14), .5)),
              K.box('fridge', (-1.85, y0+.05, g+.02), (-1.13, y0+.70, .85), ice, .012, 3),
              K.box('fridge_gap', (-1.84, y0+.7002, .17), (-1.14, y0+.702, .18), dark),
              K.box('black_bag', (-.46, y0+.002, -.12), (-.24, y0+.05, .16), dark, .02, 3)]
    if stuff == 'bin':
        cloth = K.material('tr_paper', (.76, .77, .73), .9)
        parts += [K.move(p, (.675, -.240, .1768)) for p in salad_bowl(.198, .152)]
        parts += [_stripe_towel('towel', .470, .860, -.335, -.095, .1564, .506, .050)]
        parts += [K.box('black_block', (.560, -.070, .1564), (.70, .045, .218), dark, .008, 2)]
        spoon = K.material('tr_blue', (.04, .10, .42), .35)
        parts += [_wire('blue_spoon', [(.555, .035, .2280), (.57, .14, .205),
                                       (.60, .26, .175)], .008, spoon, turn=4), K.move(K.revolve('mug_dark',
                                       [(0, 0), (.040, 0), (.040, .10), (0, .10)], dark, 28), (.72, .21,
                                       .1564)), K.move(K.revolve('teal_cup', [(0, 0), (.035, 0), (.042, .05), (0, .05)],
                                       K.material('tr_teal', (.16, .33, .36), .4), 28), (.62, .33, .1564))]
        r = np.random.default_rng(8)                      # the crumpled tissue at the edge
        th = np.linspace(0, 2*pi, 26, endpoint=False)
        ripple = 1+.13*np.sin(3*th+1)+.09*np.sin(7*th)+r.normal(0, .035, 26)
        loops = [[(.062+.062*s*f*cos(t), .125+.066*s*f*sin(t),
                   z+(.006*sin(5*t+z*90) if 0 < k < 5 else 0)) for t, f in zip(th,
                   ripple)] for k, (s, z) in enumerate(((.80, .0004), (1., .010), (.92, .024), (.70, .036), (.40, .044),
                   (.12, .046)))]
        if tissue:
            parts.append(K.loft('tissue', loops, cloth))
    if stuff == 'rack':
        foil = K.material('tr_foil', (.70, .70, .69), .25, .9)
        parts += [K.move(p, (.790, .520, .1568)) for p in salad_bowl(.198, .152)]
        parts += [_stripe_towel('towel', .516, .760, -.260, -.005, .1564, .516, 0)]
        parts.append(K.move(_foil_pan(foil), (.690, .150, .1566), (0, 0, -20)))
    if stuff == 'cup':
        parts += [K.move(p, (.720, -.400, .1768)) for p in salad_bowl(.198, .152)]
        parts += [_stripe_towel('towel', .516, .800, -.470, -.200, .1564, .516, 0)]
        parts += [K.box('black_block', (.560, -.185, .1564), (.70, -.090, .218), dark, .008, 2)]
        blue = K.material('tr_blue', (.04, .10, .42), .35)
        parts += [_wire('ladle', [(.62, -.088, .205), (.62, .02, .212),
                                  (.605, .10, .200)], .007, blue, turn=4), K.move(K.revolve('ladle_head',
                                  [(0, 0), (.018, .003), (.032, .014), (.038, .032), (.036, .032), (.030, .016), (.016, .006), (0, .004)],
                                  blue, 32), (.605, .135, .1566))]
        foil = K.material('tr_foil', (.70, .70, .69), .25, .9)
        parts.append(K.move(_foil_pan(foil), (.690, .400, .1566), (0, 0, -8)))
        parts.append(K.move(K.revolve('paper_cup',
                                      [(0, 0), (.029, 0), (.042, .108), (.0405, .108), (.028, .003), (0, .003)],
                                      K.material('tr_cup', (.80, .78, .68), .6), 36), (.80, .185, .1564)))
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((-.2, -.2), (1.2, .5)))]
    return K.cut_up(parts)


# ---- dish rack, October and November 2023

def _steps(path, step):
    P, out = [np.array(p, float) for p in path], []
    for a, b in zip(P, P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b-a)/step)))
        out += [a+(b-a)*i/n for i in range(n)]
    return [tuple(p) for p in out]+[tuple(P[-1])]


def _spoon_part(name, mat, length=.180, wide=.037, fork=False, n=30):
    """Spoon or fork along x, handle's end at 0, hollow side up, the bowl lies on z = 0; steel 2 mm thick with a point every 5 mm."""
    loops, m = [], 9
    for i in range(n+1):
        t = i/n
        x = length*t
        s = np.clip((x-(length-.055))/.055, 0, 1)        # along the bowl
        w = np.interp(t, (0, .05, .25, .62, .69), (.008, .0165, .012, .0062, .0070))
        if s > 0:
            w = max(.0065, wide*np.sqrt(max(0, 1-((s-.47)/(.53 if s > .47 else .56))**2)))*(1 if not fork else .72)
        if i == n:
            w = .008
        z = .0045*np.sin(pi*np.clip(t/.62, 0, 1))+.0135*_step((x-.45*length)/(.20*length))*(1-_step((s-.05)/.6)) if s < 1 else 0
        z = .012*(1-_step((s+.06)/.62))*_step((t-.30)/.32)+.0040*(1-t)+.004*_step((s-.80)/.25)
        dish = (.0072 if not fork else .002)*np.sin(pi*np.clip(s, 0, 1))
        y = np.linspace(-w/2, w/2, m)
        q = dish*(2*y/w)**2
        loops.append([(x, a, z+b+.0021) for a, b in zip(y, q)]+[(x, a, z+b) for a, b in zip(y[::-1], q[::-1])])
    ob = K.loft(name, loops, mat)
    if fork:
        for k in (-1, 0, 1):
            K.cut(ob, K.box('gap', (length-.040, k*.0066-.0011, -.02), (length+.01, k*.0066+.0011, .04), mat))
    return ob


@K.model
def wire_dish_rack(cutlery=((-.052, 'spoon', 8), (-.062, 'spoon', 20), (.012, 'fork', -14)), feet=0.):
    """Dish rack on four wire feet: chromed rail and wires, a steel band round three sides, five grey paddles on the fourth (+x), a grey cutlery box at -x, a grey tray underneath. Origin on the table under its middle.
    cutlery: what stands in the box, (y, kind, lean in degrees along y). feet: so much longer are the feet (the table under them is not level)."""
    wire, steel = K.material('wd_wire', (.72, .72, .70), .22, .85), K.material('wd_steel', (.50, .49, .46), .32, .8)
    grey, tray = K.material('wd_grey', (.15, .16, .175), .5), K.material('wd_tray', (.115, .12, .125), .6)
    hx, hy, r, top, cut = .185, .152, .050, .107, .1225
    parts = []
    corner = lambda cx, cy, a: [(cx+r*cos(radians(a+90*k/9)), cy+r*sin(radians(a+90*k/9)), top) for k in range(10)]
    band = [(cut, hy, top)]+corner(-hx+r, hy-r, 90)+corner(-hx+r, -hy+r, 180)+[(cut, -hy, top)]
    rest = [(cut+.0003, -hy, top)]+corner(hx-r-.006, -hy+r, 270)+corner(hx-r-.006, hy-r, 0)+[(cut+.0003, hy, top)]
    low = [-.0065-.0038*k for k in range(11)]+[-.053, -.061]
    side = .0009
    # Section: first axis up, second across. A sheet of 1.8 mm with a round rim of 4.8 mm on it.
    sect = [(sin(a)*.0024, cos(a)*.0024) for a in np.linspace(radians(-68), radians(248), 13)]
    sect = sect+[(z, -side) for z in low]+[(z, side) for z in low[::-1]]
    parts.append(K.sweep('band', _steps(band, .0042), sect, steel, (0, 0, 1)))
    parts.append(K.sweep('rail', _steps(rest, .005), K.circle(.0025, 10), wire, (0, 0, 1)))
    parts.append(K.sweep('rail_low', _steps([(cut+.0003, -hy, .070)]+[(x, y, .070) for x, y, _ in corner(hx-r, -hy+r,
            270)+corner(hx-r, hy-r, 0)]+[(cut+.0003, hy, .070)], .012), K.circle(.0024, 8), wire, (0, 0, 1)))
    for i, (a, b) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        x, y = a*cut, b*(hy-.0045)
        parts.append(_wire(f'foot_{i}',
                           [(x, y, .062), (x, y, .012-feet), (x, y-b*.004, .0045-feet), (x, y-b*.012, .0030-feet), (x, y-b*.034, .0030-feet)],
                           .0030, wire, (1, 0, 0), step=.006, turn=4))
    # Floor: wires from the box to the paddles, with a hump in the middle and a rise at the end; three across.
    for i in range(11):
        y = -.1275+.0255*i
        parts.append(_wire(f'floor_{i}', [(-.108, y, .046), (-.035, y, .046), (-.020, y, .058), (.005, y, .068),
                (.030, y, .058), (.045, y, .046), (.140, y, .046), (.168, y, .052), (.1795, y, .068)], .0019, wire, (0, 1,
                0), step=.02, turn=3))
    parts += [_wire(f'cross_{i}', [(x, -hy+.004, .0421), (x, hy-.004, .0421)], .0019, wire, turn=0, step=.03) for i, x in enumerate((-.075, .062, .138))]
    for i in range(5):
        y = -.120+.060*i
        for s in (-1, 1):
            parts.append(_wire(f'loop_{i}{"ab"[s > 0]}', [(.120, y+.0125*s, .040), (.180, y+.0125*s, .036),
                    (.196, y+.0125*s, .042), (.2035, y+.0125*s, .066), (.2065, y+.0125*s, .092)], .0019, wire, (0, 1,
                    0), step=.02, turn=3))
        o = K.extrude(f'paddle_{i}', K.oval(0, 0, .0215, .0305, .0305, 2.6, 40), -.0030, .0030, grey, .0018, 2, axes='yzx')
        parts.append(K.move(o, (.2060, y, .0970), (0, 2, 0)))
    # Cutlery box with its clip over the rail, tray.
    a, b, h0, h1 = -.1790, -.1120, .045, .150
    box = K.extrude('box', K.subdivide(K.rounded_rect((a, -.136), (b, .136), .031, 8), .02), h0, h1, grey, .0015, 1)
    for i, (p, q) in enumerate(((-.133, -.046), (-.044, .044), (.046, .133))):
        end = K.rounded_rect((a+.0028, p), (b-.0028, q), .006 if i == 1 else .0282, 6)
        K.cut(box, K.extrude('hollow', end, h0+.003, h1+.01, grey))
    parts += [box, K.box('clip', (-.1945, -.111, .093), (-.1902, .101, .1185), grey, .0015, 2),
              K.box('clip_top', (-.1901, -.111, .1145), (-.1791, .101, .1185), grey, .001, 1)]
    pan = K.extrude('tray', [(-.166, -.131), (.150, -.131), (.172, -.114), (.176, -.080), (.226, -.066), (.226, .066),
                             (.176, .080), (.172, .114), (.150, .131), (-.166, .131)], .0070, .0240, tray, .003, 2)
    K.cut(pan, K.box('inside', (-.160, -.125, .010), (.168, .125, .04), tray))
    parts.append(pan)
    metal = K.material('ts_steel', (.60, .59, .57), .28, .85)
    for i, (y, kind, lean) in enumerate(cutlery):
        s = _spoon_part(f'{kind}_{i}', metal, .180, fork=kind == 'fork')
        parts.append(K.move(K.move(s, rot=(0, -90, 0)), (-.143, y, .0495), (lean, 0, 0)))
    return parts


@K.model
def frosted_cup(rgb=(.72, .10, .26), rim=.0355, foot=.0262, height=.085, wall=.0016):
    """Tapered plastic cup, open at the top, with a point every 4 mm where the jaws hold it."""
    m = K.material(f'fc_{rgb[0]:.2f}', rgb, .45)
    side = lambda z: foot+(rim-foot)*z/height
    zs = [.0030]+[.0070+.0042*i for i in range(18)]+[height-.0012]
    out = [(0, .0010), (foot-.0050, .0010), (foot-.0030, 0), (foot-.0008, .0006)]+[(side(z), z) for z in zs]+[(rim-wall/2, height)]
    inner = [(side(z)-wall, z) for z in (height-.0012, .060, .035, .012)]+[(foot-.0040, .0040), (0, .0034)]
    return [K.revolve('cup', out+inner, m, 48)]


@K.model
def drawer_tray():
    """Grey plastic cutlery tray with five compartments and some cutlery; origin under its middle, long side along x."""
    grey, steel = K.material('dt_grey', (.20, .21, .22), .5), K.material('ts_steel', (.60, .59, .57), .28, .85)
    a, b, h, t = .152, .118, .048, .003
    body = K.extrude('tray', K.rounded_rect((-a, -b), (a, b), .014, 6), 0, h, grey, .002, 2)
    holes = [((-a+t+.003, .0415), (.055, b-t-.003)), ((-a+t+.003, -.0365), (.055, .0385)), ((-a+t+.003, -b+t+.003), (.055, -.0395)), ((.058, .0015), (a-t-.003, b-t-.003)), ((.058, -b+t+.003), (a-t-.003, -.0015))]
    for i, (p, q) in enumerate(holes):
        K.cut(body, K.extrude(f'hole_{i}', K.rounded_rect(p, q, .009, 5), .003, h+.01, grey))
    parts = [body]
    for i, (y, kind, z) in enumerate(((.060, 'fork', 0), (.086, 'spoon', 0), (-.012, 'spoon', 0), (.016, 'fork', 0), (-.078, 'fork', 0))):
        parts.append(K.move(_spoon_part(f'{kind}_{i}', steel, .172, fork=kind == 'fork'), (-.134, y, .0036)))
    return parts


@K.model
def blue_scoop(r=.041, height=.036):
    """Light blue measuring cup, its flat handle along +x."""
    m = K.material('bs_blue', (.10, .50, .66), .4)
    ob = K.revolve('scoop', [(0, 0), (r-.008, 0), (r-.003, .003), (r, height), (r-.002, height), (r-.005, .005), (0, .003)], m, 48)
    K.join(ob, K.box('handle', (r-.004, -.0105, height-.004), (r+.055, .0105, height-.0006), m, .001, 1))
    return [ob]


@K.model
def black_clip():
    """Black plastic block with a lip along one side."""
    m = K.material('cycle_black', (.02, .02, .022), .5)
    return [K.box('clip', (-.023, -.055, 0), (.023, .055, .030), m, .003, 2), K.box('lip', (-.027, -.062, .0302), (-.019, .055, .044), m, .002, 1)]
