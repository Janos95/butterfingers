"""a cream dresser with a mirror and the make-up on it, a white kettle, a green cup in a bowl, a small black soap bottle."""
from math import cos, pi, sin

from models import kit as K
from models.furniture import _cabriole, _petals


@K.model
def cream_dresser(spread=.272, half=.470, bay=.077, front=.300, deep=.200, lip=.065, wave=.016):
    """Cream dresser with a raised shelf below a carved oval mirror; the shelf rests on a small drawer at either end. All of it stands still, the drawers too. Origin on the floor
    under the middle between the small drawers, y = 0 at their faces, -y towards the person. Table 760 mm high, shelf 851 mm."""
    cream, gold = K.material('cream_lacquer', (.93, .92, .865), .30), K.material('rose_gold', (.80, .74, .60), .28, 1.)
    T, S0, S1 = .760, .8280, .8510                           # table, underside and top of the shelf
    n = 40
    edge = [(half*u, -front-.012*cos(2*pi*u)+(.012 if abs(u) > .99 else 0)) for u in (-1+2*k/n for k in range(n+1))]
    top = K.extrude('dresser_top', [(-half+.02, deep), (-half, deep-.02), *edge, (half, deep-.02), (half-.02, deep)], T-.024, T, cream, .008, 4)
    w = half*.857
    parts = [top, K.box('case', (-w, -front+.045, .585), (w, deep-.015, T-.0243), cream, .004, 2)]
    for i, (a, b) in enumerate(((-w+.008, -.125), (-.121, w-.008))):
        face = K.box(f'wide_front_{i}', (a, -front+.028, .590), (b, -front+.0448, T-.030), cream, .003, 2)
        c, h = (a+b)/2, (b-a)/2-.040
        line = [(c+h*x, -front+.0278, .662+.040*z) for x, z in ((-.8, 1), (0, .86), (.8, 1), (1, .5), (.92, 0), (1, -.5),
                 (.8, -1), (0, -.86), (-.8, -1), (-1, -.5), (-.92, 0), (-1, .5), (-.8, 1))]
        parts += [face, K.sweep(f'moulding_{i}', K.smooth(line, 5)[:-2], K.circle(.0032, 8), cream, (0, 1, 0)),
                  K.move(_petals(f'rose_{i}', .0125, .020, gold), (c, -front+.0278, .662), (90, 0, 0))]
    m = 60
    low = [(-w+.008+2*(w-.008)*k/m, .560-.030*sin(3*pi*k/m)**2-.055*max(0, 1-abs(2*k/m-1.)/.22)) for k in range(m+1)]
    parts.append(K.bevel(K.extrude('apron', low+[(w-.008, .5845), (-w+.008, .5845)], -front+.038, -front+.060, cream, axes='xzy'), .003, 2))
    for i, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(_cabriole(f'leg_{i}', sx*.862*half, (deep-.060 if sy > 0 else -front+.080), sx, sy, .5847, cream, 1.05))
    end = spread+bay+.015                                    # the shelf
    lipped = lambda x: -lip+(wave*(1+cos(pi*x/spread)) if abs(x) < spread else 0)
    parts += [K.extrude('shelf', [(-end, deep), *[(x, lipped(x)) for x in (-end+2*end*k/60 for k in range(61))], (end, deep)], S0, S1, cream, .008, 4),
              K.box('shelf_back', (-end+.004, deep-.016, T+.0003), (end-.004, deep-.002, S0-.0003), cream, .001, 2)]
    for i, s in enumerate((-1, 1)):
        bow = [(s*spread+x, -.012+.012*(x/bay)**2) for x in (-bay+2*bay*k/24 for k in range(25))]
        parts.append(K.extrude(f'small_drawer_{i}', bow+[(s*spread+bay, deep-.017), (s*spread-bay, deep-.017)], T+.0003, S0-.0003, cream, .0018, 2))
        arc = [(s*spread+x, -.0125+.012*(x/bay)**2, .794-.016+.010*(abs(x)/.045)**2) for x in (-.045+.090*k/16 for k in range(17))]
        parts += [K.sweep(f'small_moulding_{i}', arc, K.circle(.0024, 8), cream, (0, 1, 0)),
                  K.move(_petals(f'small_rose_{i}', .0118, .0195, gold), (s*spread, -.0125, .796), (90, 0, 0))]
    Z, B = S1+.0003, deep                                    # carved back and mirror
    outline = [(.262, 0), (.262, .030), (.235, .048), (.232, .085), (.245, .130), (.236, .180), (.205, .200), (.212, .240),
               (.200, .290), (.168, .300), (.150, .260), (.150, .100)]
    k0 = 1.12
    for i, s in enumerate((-1, 1)):
        wing = [(s*x*k0, Z+h) for x, h in outline]+[(s*.0002, Z+.100), (s*.0002, Z)]
        parts.append(K.bevel(K.extrude(f'wing_{i}', wing if s < 0 else wing[::-1], B-.024, B-.006, cream, axes='xzy'), .003, 2))
        for j, (cx, cz, r, turn) in enumerate(((.192, .125, .052, 1.4), (.190, .250, .030, 1.2))):
            spiral = [(s*(cx*k0+r*(1-.62*k/36)*cos(2*pi*turn*k/36-.6)), B-.0245, Z+cz+r*(1-.62*k/36)*sin(2*pi*turn*k/36-.6)) for k in range(37)]
            parts.append(K.sweep(f'scroll_{i}_{j}', spiral, [(p*.7, q) for p, q in K.circle(.0058, 8)], cream, (0, 1, 0)))
        parts.append(K.move(_petals(f'carved_rose_{i}', .023, .016, cream, 5), (s*.190*k0, B-.0245, Z+.122), (90, 0, 0)))
    ring = K.revolve('mirror_frame', [(.157, -.004), (.186, -.006), (.190, .004), (.184, .016), (.172, .020), (.162, .013), (.157, .006)], cream, 64)
    glass = K.revolve('mirror', [(0, -.003), (.1565, -.003), (.1565, .004), (0, .004)], K.material('dull_mirror', (.60, .64, .65), .35), 64)      # dull: no second hand is to be seen in it
    for ob in (ring, glass):
        ob.data.transform(K.Matrix.Diagonal((k0, 1.30, 1, 1)))
        parts.append(K.move(ob, (0, B-.030, Z+.315), (90, 0, 0)))
    return parts


def _black():
    return K.material('make_up_black', (.020, .020, .024), .12)


def _line():
    return K.material('make_up_gold', (.86, .78, .52), .30, .6)


@K.model
def black_lipstick(w=.0210, body=.0450, cap=.0365, slim=.0195):
    """Black square lipstick with a gold line, lying along y, the cap towards +y. Origin under its middle. Points every 5 mm where the jaws take it."""
    L, black, gold = body+cap, _black(), _line()
    rows = []
    y = -L/2
    def ring(y, a, r):
        return [(p, y, q+w/2) for p, q in K.rounded_rect((-a/2, -a/2), (a/2, a/2), r, 3)]
    rows = [ring(y, w-.003, .003), ring(y+.0015, w, .0040)]
    n = round((body-.003)/.005)
    rows += [ring(y+.0015+(body-.003)*k/n, w, .0040) for k in range(1, n+1)]
    a = K.loft('lipstick', rows, black)
    y0 = y+body
    b = K.loft('band', [ring(y0-.0025, slim+.0002, .0036), ring(y0+.0008, slim+.0002, .0036)], gold)
    n = round((cap-.0025)/.005)
    c = K.loft('cap', [ring(y0+.0004+(cap-.0024)*k/n, slim, .0036) for k in range(n+1)]+[ring(y0+cap, slim-.004, .0026)], black)
    return [K.join(K.join(a, b), c)]


@K.model
def makeup_compact(size=(.070, .070), high=.0180):
    """Black powder compact with a gold edge, its sides a little curved. Points every 5 mm along the sides."""
    a, b = size[0]/2, size[1]/2
    def ring(k, z, bulge=.0035):
        q = []
        for i, (x0, y0, x1, y1, nx, ny) in enumerate(((a, -b, a, b, 1, 0), (a, b, -a, b, 0, 1), (-a, b, -a, -b, -1, 0), (-a, -b, a, -b, 0, -1))):
            for j in range(14):
                t = j/14
                s = 4*t*(1-t)
                q.append(((x0+(x1-x0)*t)*k*.93+nx*bulge*s+(.07*a*nx if nx else 0)*.9, (y0+(y1-y0)*t)*k*.93+ny*bulge*s+(.07*b*ny if ny else 0)*.9, z))
        return q
    black, gold = _black(), _line()
    low = K.loft('compact', [ring(.955, 0), ring(1, .0025), ring(1, .0070), ring(1, high-.0062)], black)
    mid = K.loft('edge', [ring(1.004, high-.0068), ring(1.004, high-.0045), ring(.975, high-.0028)], gold)
    top = K.loft('lid', [ring(.955, high-.0034), ring(.935, high-.0012), ring(.88, high-.0002), ring(.60, high)], black)
    return [K.join(K.join(low, mid), top)]


@K.model
def puff(rgb=(.10, .30, .26), length=.052, width=.040, high=.024):
    """Drop-shaped make-up sponge lying on its side, its tip towards +y."""
    rows = []
    for t, s in ((0, .30), (.04, .62), (.14, .88), (.30, 1.), (.46, .97), (.62, .82), (.78, .60), (.90, .40), (1., .16)):
        rows.append([(width/2*s*cos(2*pi*k/24), length*(t-.45), max(high/2*(1+s*sin(2*pi*k/24)), 0)) for k in range(24)])
    return [K.loft('puff', rows, K.material('puff_%02d%02d%02d' % tuple(round(99*c) for c in rgb), rgb, .85))]


@K.model
def flat_card(size=(.110, .155), t=.0030):
    """Flat blue sachet with dark berries printed on it (three dark discs, .3 mm high)."""
    a, b = size[0]/2, size[1]/2
    card = K.extrude('card', K.rounded_rect((-a, -b), (a, b), .008, 5), 0, t, K.material('card_blue', (.52, .70, .82), .45))
    K.join(card, K.box('stripe', (-a+.004, b-.030, t-.001), (a-.004, b-.006, t+.0002), K.material('card_stripe', (.05, .42, .62), .45)))
    for x, y, r in ((.005, -.025, .021), (-.022, -.048, .017), (.026, -.052, .015)):
        K.join(card, K.move(K.revolve('berry', [(0, -.001), (r, -.001), (r, .0003), (0, .0003)], K.material('card_berry', (.13, .14, .38), .45), 28),
                            (x, y, t)))
    return [card]


def _white():
    return K.material('makeup_dresser_kettle_white', (.90, .905, .89), .25)


@K.model
def makeup_kettle(low=.0690, top=.0620, height=.1745, reach=.1240, grip=.0178):
    """White plastic kettle on z = 0 with a steel line below its flat lid and a big square handle towards +x. Under its foot a shallow hollow with a cone-mouthed socket for the plug of flat_kettle_base.
    The handle's bar stands `reach` from the middle and is `grip` thick towards the body; it has points every 5 mm."""
    from models.household import _limb
    white, steel, dark = _white(), K.material('makeup_dresser_kettle_steel', (.66, .67, .67), .22, 1.), K.material('kettle_socket', (.16, .16, .17), .5)
    body = K.revolve('kettle', [(0, .0195), (.0140, .0195), (.0143, .0190), (.0143, .0120), (.0215, .0042), (.0560, .0040),
                                (.0565, .0035), (.0570, .0005), (.0575, 0), (low-.0040, 0), (low-.0010, .0010),
                                (low, .0050),
                                 (low+.0005, .040), (low-.0010, .085), (low-.0035, .130), (top, height-.0110),
                                 (top-.0002, height-.0100), (top-.0018, height-.0098), (0, height-.0098)], white, 96)
    K.paint(body, dark, lambda c, n: (c.x**2+c.y**2)**.5 < .0215 and c.z < .030)
    bar = [(reach, z, grip, .0290) for z in (.150, .145, .140, .135, .130, .125, .120, .115, .110, .105, .100, .095, .090, .085, .080)]
    rows = [*[tuple(p) for p in ((.054, .1600, .024, .046), (.075, .1620, .023, .040), (.095, .1630, .022, .034), (.112, .1605, .021, .031))],
            *bar, (reach-.004, .0700, .019, .029), (reach-.014, .0600, .020, .030), (reach-.030, .0545, .021, .032),
            (.066, .0520, .022, .036), (.060, .0515, .022, .036)]
    K.join(body, _limb('handle', rows, white, 5., 32))
    line = K.revolve('kettle_line', [(0, height-.0096), (top-.0012, height-.0096), (top-.0004, height-.0090),
            (top-.0004, height-.0060), (top-.0012, height-.0054), (0, height-.0054)], steel, 96)
    lid = K.revolve('kettle_lid', [(0, height-.0052), (top-.0010, height-.0052), (top, height-.0042),
                                   (top-.0004, height-.0016), (top-.0040, height-.0002), (top-.012, height),
                                   (0, height)], white, 96)
    K.join(lid, K.box('lid_latch', (-.020, -.010, height-.002), (.020, .010, height+.0025), white, .002, 2))
    return [body, line, lid]


@K.model
def flat_kettle_base(r=.0640, top=.0180):
    """Flat round white base with a dark plug in its middle and a brown cord that runs off towards +y and ends in a small heap of loops."""
    white, dark, flex = _white(), K.material('kettle_socket', (.16, .16, .17), .5), K.material('cord_brown', (.23, .17, .12), .6)
    base = K.revolve('base', [(0, 0), (r-.003, 0), (r, .003), (r, top-.0045), (r-.0035, top-.0008), (r-.0070, top), (.0190, top), (0, top)], white, 96)
    plug = K.revolve('plug',
                     [(0, top+.0002), (.0136, top+.0002), (.0136, top+.0030), (.0126, top+.0055), (.0095, top+.0075), (.0055, top+.0080), (0, top+.0080)],
                     dark, 48)
    line = K.smooth([(0, .0655, .0060), (-.002, .085, .0038), (-.012, .115, .0030), (-.034, .140, .0030),
                     (-.050, .165, .0030), (-.040, .192, .0030), (-.018, .190, .0030), (-.016, .168, .0030)], 7)
    return [base, plug, K.sweep('cord', line, K.circle(.0028, 10), flex, (0, 0, 1))]


@K.model
def wooden_wood_table(half=(.660, .320), bow=.045, height=.74):
    """Light wooden table on z = 0, free on all sides, its long sides curving in by `bow`, on four turned-out wooden legs."""
    wood = K.material('makeup_dresser_butter_wood', (.80, .66, .47), .42, image=K.TEX/'butter_wood.jpg')
    a, b, r = *half, .055
    q = K.rounded_rect((-a, -b), (a, b), r, 6)
    n, line = 24, []
    for p, s in zip(q, q[1:]+q[:1]):
        line.append(p)
        if abs(s[0]-p[0]) > a:                               # a long side
            line += [(p[0]+(s[0]-p[0])*k/n, p[1]-(1 if p[1] > 0 else -1)*bow*(1-(2*k/n-1)**2)) for k in range(1, n)]
    parts = [K.box_uv(K.extrude('table_top', line, -.028, 0, wood, .004, 2), .9)]
    for i, (x, y) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        parts.append(K.box_uv(K.loft(f'table_leg_{i}', [[(x*(a-.13+.05*t)+p, y*(b-.11+.05*t)+w,
                -.0282-(height-.0282)*t) for p, w in K.circle(.021-.006*t, 14)] for t in (0, .5, 1)], wood), .9))
    return parts


@K.model
def open_box(size=(.105, .150, .045), wall=.0035):
    """Dark green cardboard tray, open at the top."""
    m, (a, b, h) = K.material('box_dark_green', (.075, .115, .105), .6), size
    box = K.box('tray', (-a/2, -b/2, 0), (a/2, b/2, h), m)
    return [K.bevel(K.cut(box, K.box('hollow', (-a/2+wall, -b/2+wall, .003), (a/2-wall, b/2-wall, h+.01), m)), .0008, 1)]


@K.model
def blossoms(r=.034, height=.075, blooms=16, spread=.066):
    """Pink blossoms over green leaves in a pale round vase."""
    pale, pink = K.material('vase_pale', (.88, .85, .76), .4), K.material('petal_pink', (.90, .72, .80), .6)
    rose, green = K.material('petal_rose', (.82, .50, .64), .6), K.material('leaf_green', (.28, .42, .22), .6)
    v = K.revolve('vase', [(0, 0), (r*.62, 0), (r*.70, .003), (r, height*.40), (r*.92, height*.72), (r*.62, height),
                           (r*.52, height), (r*.50, height*.9), (0, height*.9)], pale, 40)
    parts = [v]
    for k in range(blooms):
        t, q = 2*pi*k*.381966, spread*((k+.5)/blooms)**.5
        x, y, z = q*cos(t), q*sin(t), height+.062-.30*q+.012*(k % 3)
        parts.append(K.sweep(f'stem_{k}', K.smooth([(x*.20, y*.20, height*.88), (x*.5, y*.5, height+.015), (x*.92, y*.92, z)], 4), K.circle(.0016, 6), green))
        parts.append(K.move(_petals(f'bloom_{k}', .0145-.002*(k % 2), .017, rose if k % 4 == 0 else pink, 5), (x, y, z-.003), (0, 0, 40*k)))
        if k % 3 == 0:
            parts.append(K.move(K.loft(f'leaf_{k}', [[(w*p, h, c*.0012+.10*h) for p, c in K.circle(1, 8)] for h, w in ((0, .002),
                    (.012, .008), (.026, .009), (.042, .002))], green), (x*.4, y*.4, height+.010), (0, 0, 57*k)))
    return parts


@K.model
def makeup_green_cup(rim=.0382, foot=.0250, height=.0960, wall=.0018):
    """Green plastic tumbler with seven flat sides, wider at its rim; one edge points towards +x. Outside points every 5 mm on its upper half, where the jaws take it."""
    m = K.material('makeup_dresser_cup_green', (.17, .62, .36), .30)
    def ring(r, z, cut=6):
        v = [(r*cos(2*pi*k/7), r*sin(2*pi*k/7)) for k in range(7)]
        return [(a[0]+(b[0]-a[0])*j/cut, a[1]+(b[1]-a[1])*j/cut, z) for a, b in zip(v, v[1:]+v[:1]) for j in range(cut)]
    R = lambda z: foot+(rim-foot)*z/height
    zs = [.0012, .020, .036, .046]+[.050+.005*k for k in range(9)]+[height-.0008]
    out = [ring(foot-.0012, 0)]+[ring(R(z), z) for z in zs]
    top = [ring(rim-.0006, height), ring(rim-wall+.0003, height), ring(rim-wall, height-.0008)]
    inside = [ring(R(z)-wall, z) for z in (.060, .030, .0045)]
    return [K.loft('cup', out+top+inside+[ring(.012, .0040), ring(.003, .0040)], m)]


@K.model
def makeup_brown_bowl(r=.0585, height=.0500, wall=.0031, wide=False):
    """Brown bowl of clear plastic (drawn solid) on a foot ring, flat inside. wide: its wall leans out by 25 degrees almost up to the rim. Points every 4 to 5 mm on the upper wall, where the jaws pinch it."""
    m = K.material('makeup_dresser_bowl_brown', (.46, .29, .12), .22)
    out = [(.0300, 0), (.0330, .0010), (.0345, .0040), (.0420, .0100), (.0490, .0180), (.0532, .0260), (.0550, .0310),
           (.0563, .0360), (.0573, .0410), (.0580, .0455), (r, height-.0008)]
    top = [(r-.0006, height), (r-wall+.0006, height), (r-wall, height-.0008)]
    ins = [(.0580-wall, .0455), (.0573-wall, .0410), (.0563-wall, .0360), (.0550-wall, .0310), (.0532-wall, .0260),
           (.0485-wall, .0190), (.0425-wall, .0125), (.0350-wall, .0070), (.0275, .0050), (0, .0050)]
    if wide:
        side = [(.0392, .0110), (.0435, .0190), (.0469, .0260), (.0493, .0310), (.0516, .0360), (.0538, .0410), (.0557, .0455)]
        out = [*out[:3], *side, (r, height-.0008)]
        ins = [*[(x-wall, z) for x, z in side[::-1]], (.0330, .0070), (.0275, .0050), (0, .0050)]
    return [K.revolve('bowl', [(0, 0), *out, *top, *ins], m, 72)]


@K.model
def makeup_white_plate(r=.0720, height=.0150, floor=.0080):
    """Small white plate with a raised rim, `floor` thick in its middle."""
    m = K.material('makeup_dresser_plate_white', (.86, .855, .83), .18)
    return [K.revolve('plate', [(0, 0), (.044, 0), (.046, .0010), (.058, .0055), (r-.001, height-.0022), (r, height-.0010),
                                (r-.0010, height), (r-.0030, height-.0004), (.058, floor+.0012), (.050, floor),
                                (0, floor)], m, 72)]


@K.model
def foam_bottle(size=.056, body=.058, stem=.0095, top=.118):
    """Small square black soap bottle with a foam pump standing on z = 0: collar, stem and a flat round head whose short spout points to +x; a white label on -x. One rigid piece, the pump does not move. The stem has points every 4 mm."""
    black, label = K.material('makeup_dresser_foam_black', (.030, .030, .034), .20), K.material('makeup_dresser_foam_label', (.90, .90, .88), .5)
    s = size/2
    b = K.extrude('foam_bottle', K.rounded_rect((-s, -s), (s, s), .008, 6), 0, body, black, .004, 3)
    line = [(0, body-.004), (.0160, body-.004), (.0160, body+.0110), (.0150, body+.0125), (stem, body+.0150)]
    line += [(stem, z) for z in (body+.019, body+.023, body+.027, body+.031, body+.035, body+.039, body+.043)]+[(stem, top-.0120),
            (.0170, top-.0105), (.0190, top-.0085), (.0190, top-.0025), (.0175, top), (0, top)]
    K.join(b, K.revolve('pump', line, black, 40))
    K.join(b, K.box('spout', (.0150, -.0060, top-.0085), (.0330, .0060, top-.0020), black, .002, 2))
    return [b, K.box('foam_label', (-s-.0004, -s*.72, body*.14), (-s+.001, s*.72, body*.84), label)]
