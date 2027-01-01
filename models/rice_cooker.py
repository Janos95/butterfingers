"""Clear card in its wooden foot; black inner pot, steamer tray and rice cooker (glove recordings card_in_foot and rice_cooker_pot_tray are built from)."""
from math import cos, degrees, pi, radians, sin, tan

import numpy as np

from models import kit as K

FONT = '/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf'


def _slices(ob, axis, values):
    """Cut the faces of a closed solid along planes, so that they carry points there."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    n = [0, 0, 0]
    n[axis] = 1
    for v in values:
        co = [0, 0, 0]
        co[axis] = v
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=co, plane_no=n)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def _grass(path, w, h):
    """Print of the card: a pale sheet, dark thin grasses that grow from its foot, seed heads and small butterflies above them. Left and right halves: front and back."""
    from PIL import Image, ImageDraw
    k, rng = 14, np.random.default_rng(5)
    W, H = round(w*1e3*k), round(h*1e3*k)
    im = Image.new('RGB', (W, H), (222, 224, 222))
    d = ImageDraw.Draw(im)
    ink = (52, 50, 54)
    for i in range(46):
        x = W*(.03+.94*rng.random())
        top = H*(.30+.34*rng.random()) if i % 3 else H*(.55+.3*rng.random())
        lean, bow = rng.normal(0, .05)*W, rng.normal(0, .05)*W
        t = np.linspace(0, 1, 30)
        px, py = x+lean*t+bow*t*t, H-(H-top)*t
        d.line(list(zip(px, py)), fill=ink, width=int(rng.choice([4, 6, 8])))
        kind = rng.integers(4)
        for s in np.linspace(.45, 1, 11):                # leaves, ears, buds
            cx, cy = np.interp(s, t, px), np.interp(s, t, py)
            a = rng.choice([-1, 1])
            if kind == 0:
                d.line([(cx, cy), (cx+a*1.8*k, cy-2.4*k)], fill=ink, width=5)
            elif kind == 1 and s > .7:
                d.ellipse([cx+a*.8*k-.55*k, cy-.7*k, cx+a*.8*k+.55*k, cy+.7*k], fill=ink)
            elif kind == 2 and s > .85:
                d.ellipse([cx-1.1*k, cy-1.1*k, cx+1.1*k, cy+1.1*k], fill=ink)
    for x, y, s in ((.22, .27, 2.6), (.71, .20, 3.0), (.55, .33, 2.0), (.86, .34, 1.8), (.38, .15, 1.6)):
        for a in (-1, 1):
            d.ellipse([x*W+a*s*.55*k-s*.5*k, y*H-s*.6*k, x*W+a*s*.55*k+s*.5*k, y*H+s*.5*k], fill=ink)
    for _ in range(14):
        x, y = W*rng.random(), H*(.12+.4*rng.random())
        d.ellipse([x-.35*k, y-.35*k, x+.35*k, y+.35*k], fill=ink)
    im.save(path, quality=93)
    return path


@K.model
def clear_card(w=.084, h=.124, t=.0045):
    """Two panes of clear acrylic with a printed sheet between them, which fills them to the edge: one stiff slab. Origin: middle of its lower edge, width along x, thickness along y."""
    pane = K.material('cooker_card_print', rough=.12, image=_grass(K.TEX/'clear_card.jpg', w, h))
    rim, seam = K.material('cooker_card_rim', (.83, .85, .85), .18), K.material('cooker_card_seam', (.33, .33, .34), .4)
    ob = K.box('card', (-w/2, -t/2, 0), (w/2, t/2, h), pane, .0003, 1)
    _slices(ob, 0, [-.036+.006*i for i in range(13)])
    _slices(ob, 2, [.052+.006*i for i in range(12)])
    _slices(ob, 1, [-.0005, .0005])
    K.fit_uv(ob, (-w/2, 0), (w/2, h), (0, 2))
    K.paint(ob, rim, lambda c, n: abs(n.y) < .9)
    K.paint(ob, seam, lambda c, n: abs(n.y) < .1 and abs(c.y) < .0004)
    return [ob]


@K.model
def card_foot(L=.091, top=(.011, .031), depth=.041, high=.0545, base=.0095, post=.0075, wall=.0027, slot=.0054, at=.0088, sink=.005, lean=13.):
    """Wooden foot for the card: a low bar with a slot, a post on either end with a groove on its inner side, slot and grooves in one plane that leans back by `lean` degrees.
    Origin: under the slot's middle at the height of the bar's top, on the table; the slot runs along x, the front is towards +y, the card leans to -y."""
    pine = K.material('cooker_pine', (.80, .62, .40), .55)
    k = tan(radians(lean))

    def side(name, x0, x1, z1):
        f = z1/high                                      # the front and the back rise straight from the foot to the top
        outline = [(at, 0), (at-top[0]*f, z1), (at-depth+(depth-top[1])*f, z1), (at-depth, 0)]
        ob = K.extrude(name, outline, x0, x1, pine)
        from mathutils import Matrix
        ob.data.transform(Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))))
        return ob
    foot = side('foot', -L/2, L/2, base)
    for i, a in enumerate((-1, 1)):
        x0, x1 = sorted((a*L/2, a*(L/2-post)))
        K.join(foot, side(f'post{i}', x0, x1, high))
    c = cos(radians(lean))
    b, e = L/2-wall, base-sink
    cutter = K.extrude('slot',
                       [(slot/2/c-k*(e-base), e), (slot/2/c-k*.08, base+.08), (-slot/2/c-k*.08, base+.08), (-slot/2/c-k*(e-base), e)][::-1],
                       -b, b, pine)
    from mathutils import Matrix
    cutter.data.transform(Matrix(((0, 0, 1, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))))
    K.cut(foot, cutter)
    K.bevel(foot, .0003, 1)
    _slices(foot, 0, [-.036+.012*i for i in range(7)])
    K.box_uv(foot)
    return [foot]


def _daisy_runner(path, a, b, drop, middle):
    """Cloth: pale checks, along y a peach runner with chains on both sides, a daisy, "Jasmine" and a red sun, read from the far side to the near one."""
    from PIL import Image, ImageDraw, ImageFont
    k = 1500
    W, H = round(2*(a+drop)*k), round(2*(b+drop)*k)
    y, x = np.mgrid[0:H, 0:W]/k
    t = ((x/.046 % 1) < .5)*.5+((y/.046 % 1) < .5)*.5
    rgb = np.array([236, 233, 232])*(1-t[..., None])+np.array([214, 200, 184])*t[..., None]
    im = Image.fromarray(rgb.astype(np.uint8))
    X = lambda u: (a+drop+u)*k                           # table metres to pixels
    Y = lambda v: (b+drop-v)*k
    d = ImageDraw.Draw(im)
    d.rectangle([X(middle-.175), 0, X(middle+.175), H], fill=(214, 180, 152))
    pale = (240, 230, 218)
    for s in (-.155, .155):
        for i in range(round(2*(b+drop)/.018)):
            c, m = Y(-b-drop+.018*i), X(middle+s)+(6 if i % 2 else -6)
            d.ellipse([m-9, c-9, m+9, c+9], outline=pale, width=4)

    def daisy(u, v, r, turn, petal, eye, red=False):
        for j in range(9 if red else 5):
            q = 2*pi*j/(9 if red else 5)+turn
            f, n = np.array([cos(q), sin(q)]), np.array([-sin(q), cos(q)])
            s = np.linspace(0, 1, 30)
            half = (.15 if red else .37)*r*np.sin(pi*s**.8)**.7
            mid = np.array([X(u), Y(v)])/k+r*((.45 if red else .16)+(.55 if red else .84)*s)[:, None]*f
            pts = np.vstack([mid+half[:, None]*n, (mid-half[:, None]*n)[::-1]])*k
            d.polygon([tuple(p) for p in pts], fill=petal)
        e = .27*r*k
        if red:
            for w in (1., .6, .25):
                d.ellipse([X(u)-e*w, Y(v)-e*w, X(u)+e*w, Y(v)+e*w], outline=petal, width=7)
        else:
            d.ellipse([X(u)-e, Y(v)-e, X(u)+e, Y(v)+e], fill=eye)
    daisy(middle, .126, .088, .3, (246, 244, 246), (226, 172, 112))
    daisy(middle-.015, -.200, .062, .2, (222, 150, 134), None, True)
    daisy(middle, -b-.085, .080, .8, (240, 238, 238), (200, 180, 120))
    for word, v, size in (('Jasmine', -.040, .075), ('fl', -.290, .110)):
        font = ImageFont.truetype(FONT, round(size*k))
        p = Image.new('L', (round(.30*k), round(.16*k)))
        ImageDraw.Draw(p).text((p.width/2, p.height/2), word, fill=255, font=font, anchor='mm')
        p = p.rotate(-90, expand=True)
        im.paste(pale, (round(X(middle+.005)-p.width/2), round(Y(v)-p.height/2)), p)
    im.save(path, quality=92)
    return path


@K.model
def runner_table(size=(.70, .63), drop=.16, middle=-.044, ground=-.74):
    """Small table under a checked cloth with a peach runner along y. Origin: middle of its top."""
    a, b = size[0]/2, size[1]/2
    cloth = K.material('cooker_runner_cloth', rough=.9, image=_daisy_runner(K.TEX/'cooker_runner.jpg', a, b, drop, middle))
    base = K.subdivide(K.rounded_rect((-a, -b), (a, b), .030, 6), .02)
    n, run, normal, along = len(base), 0., [], []
    for i, p in enumerate(base):
        q, s = base[i-1], base[(i+1) % n]
        l = ((s[0]-q[0])**2+(s[1]-q[1])**2)**.5
        normal.append(((s[1]-q[1])/l, -(s[0]-q[0])/l))
        along.append(run)
        run += ((s[0]-p[0])**2+(s[1]-p[1])**2)**.5
    waves, loops, flat = round(run/.15), [], []

    def ring(z, out, inset=0.):
        w = [out-inset-z/drop*(.008+.008*sin(2*pi*waves*s/run)) for s in along]
        loops.append([(p[0]+q[0]*k, p[1]+q[1]*k, z) for p, q, k in zip(base, normal, w)])
        flat.extend((p[0]+q[0]*(out-z), p[1]+q[1]*(out-z)) for p, q in zip(base, normal))
    steps = [-.0045-(drop-.0045)*k/6 for k in range(7)]
    ring(-.0018, -.0010)
    for z in steps:
        ring(z, .0040, .0016)
    for z in steps[::-1]:
        ring(z, .0040)
    ring(-.0012, .0030)
    ring(0, .0002)
    ob = K.loft('cloth', loops, cloth)
    uv = ob.data.uv_layers.new(name='UVMap').data
    for loop in ob.data.loops:
        x, y = flat[loop.vertex_index]
        uv[loop.index].uv = (x+a+drop)/(2*(a+drop)), (y+b+drop)/(2*(b+drop))
    white = K.material('table_white', (.82, .82, .81), .5)
    parts = [ob, K.box('board', (-a+.004, -b+.004, -.026), (a-.004, b-.004, -.0019), white, .002, 2)]
    return parts+[K.box(f'leg_{i}{j}', (i*(a-.05)-.018, j*(b-.05)-.018, ground),
                        (i*(a-.05)+.018, j*(b-.05)+.018, -.0261), white, .003, 2) for i in (-1, 1) for j in (-1, 1)]


@K.model
def rice_pot(n=96):
    """Inner pot of the rice cooker: coated aluminium, 2 mm, black inside, bronze outside. A rim 9 mm wide with a step in it: the tray lies on the inner, lower ledge. Origin: middle of its foot."""
    black, bronze, rim = K.material('cooker_pot_black', (.075, .075, .08), .38, .3), K.material('cooker_pot_bronze',
                                    (.66, .57, .50), .42, .35), K.material('cooker_pot_rim', (.36, .36, .37), .35, .4)
    side = [(.0985+.0075*(z-.035)/.0945, z) for z in (.035, .050, .065, .075, .080, .085, .090, .095, .100, .105, .110, .115, .120, .125, .1295)]
    out = [(0, 0), (.0800, 0), (.0865, .0014), (.0915, .0050), (.0946, .0110), (.0966, .0200)]+side
    lip = [(.1128, .1295), (.1134, .1301), (.1134, .1362), (.1126, .1370), (.1086, .1370), (.1079, .1363), (.1076, .1316), (.1046, .1315)]
    inn = [(r-.002, z) for r, z in side[-2::-1]]+[(.0944, .0204), (.0922, .0122), (.0890, .0066), (.0850, .0032), (.0790, .0020), (0, .0020)]
    ob = K.revolve('pot', out+lip+inn, black, n)
    K.paint(ob, bronze, lambda c, m: c.z < .1296 and (m.x*c.x+m.y*c.y > .3*np.hypot(c.x, c.y) or m.z < -.3))
    K.paint(ob, rim, lambda c, m: c.z > .1294 and np.hypot(c.x, c.y) > .1035)
    return [ob]


@K.model
def white_tray(n=120, floor=.003):
    """White steamer tray of plastic: a flat floor with round holes, 3 mm thick, and round it a rim 6 mm wide and 5 mm high, raised by 9 mm, that lies on the ledge of the pot. Origin: middle of its foot."""
    white = K.material('cooker_tray_white', (.90, .91, .90), .32)
    ob = K.revolve('tray', [(0, 0), (.0560, 0), (.0975, 0), (.0985, .0010), (.1020, .0080), (.1030, .0090),
                            (.1063, .0090), (.1068, .0095), (.1068, .0135), (.1063, .0140), (.1015, .0140),
                            (.1010, .0135), (.1010, .0092), (.1000, .0078),
                            (.0972, .0040), (.0958, floor), (.0560, floor), (0, floor)], white, n)
    k = 0
    for i in range(-4, 5):
        for j in range(-4, 5):
            x, y = .0225*(i+.5*(j % 2)), .0195*j
            if .004 < np.hypot(x, y) < .0850:
                hole = K.move(K.extrude(f'hole{k}', K.circle(.0040, 12), -.002, floor+.002, white), (x, y, 0))
                K.cut(ob, hole)
                k += 1
    return [ob]


def _panel(path):
    """Control panel: black glass with a small display, two round keys and rows of small print, a red key on its right."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1024, 512
    im = Image.new('RGB', (w, h), (30, 29, 32))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype('/usr/share/fonts/truetype/lato/Lato-Italic.ttf', 34)
    d.rounded_rectangle([300, 70, 724, 230], 14, fill=(120, 132, 128), outline=(190, 190, 192), width=5)
    for i in range(4):
        d.rectangle([370+75*i, 105, 415+75*i, 195], outline=(40, 46, 44), width=9)
    for r in range(3):
        for c in range(6):
            d.rounded_rectangle([250+90*c, 265+52*r, 322+90*c, 300+52*r], 8, outline=(170, 170, 174), width=3)
    for x, c in ((130, (178, 178, 182)), (890, (196, 60, 58))):
        d.ellipse([x-62, 130, x+62, 254], fill=c, outline=(220, 220, 222), width=6)
    d.text((512, 460), 'rice cooker', fill=(205, 205, 208), font=f, anchor='mm')
    im.save(path)
    return path


@K.model
def rice_cooker():
    """Maroon rice cooker with its lid open. Origin: on the table, below the middle of its bowl; the front with the panel towards -y. Joint 'lid', hinged at the back: 0 shut, 90 degrees open, a stop there."""
    maroon, black, inner = K.material('cooker_maroon', (.27, .085, .105), .30), K.material('cooker_black',
                                      (.045, .046, .050), .38), K.material('cooker_well', (.17, .19, .20), .5, .2)
    steel, seal, plate = K.material('cooker_steel', (.62, .63, .64), .30, .85), K.material('cooker_seal',
                                    (.56, .63, .66), .5), K.material('cooker_plate', (.70, .71, .72), .24, .85)
    MOUTH, FLOOR = .1835, .0525
    ring = lambda s, z: [(x, y, z) for x, y in K.oval(0, 0, .139*s, .176*s, .143*s, 2.35, 72)]
    body = K.loft('body', [ring(s, z) for s, z in ((.90, 0), (.925, .004), (.96, .020), (.99, .055), (1., .100),
                                (1., .150), (.985, .172), (.955, .1822), (.945, MOUTH))], maroon)
    K.paint(body, black, lambda c, n: c.z > .160 or c.z < .018)
    glass = K.material('cooker_panel', rough=.18, image=_panel(K.TEX/'cooker_panel.png'))
    a = radians(50)                                      # the panel's slope
    K.cut(body, K.move(K.box('slope', (-.3, -.3, 0), (.3, .3, .2), glass), (0, -.1500, .1510), (degrees(a), 0, 0)))
    well = K.revolve('well', [(0, FLOOR), (.0980, FLOOR), (.1030, FLOOR+.012), (.1078, .110), (.1092, MOUTH-.004),
                              (.1100, MOUTH-.0012), (.1112, MOUTH), (.1112, .3), (0, .3)], inner, 96)
    K.cut(body, well)
    _slope_uv(body, a)
    parts = [body, K.revolve('hotplate', [(0, FLOOR+.0002), (.080, FLOOR+.0002), (.082, FLOOR+.0008), (.080, FLOOR+.0012), (0, FLOOR+.0012)], steel, 64)]
    arc = [(.153*cos(t), .154*sin(t), .150+.008*sin(t)) for t in np.linspace(radians(-6), radians(186), 40)]
    parts.append(K.sweep('handle', arc, [(-.0055, -.0016), (.0055, -.0016), (.0055, .0016), (-.0055, .0016)], black, up=(0, 0, 1)))
    for i, s in enumerate((-1, 1)):
        parts.append(K.box(f'pivot{i}', (min(s*.1395, s*.1512), -.024, .140), (max(s*.1395, s*.1512), -.008, .158), black, .001, 1))
    # the lid, upright: its inner side looks to the front
    C, Y = .3310, .1330
    outline = [(x, C+y) for x, y in K.oval(0, 0, .139, .134, .140, 2.35, 72)]
    lid = K.extrude('lid', outline[::-1], Y, Y+.050, maroon, .012, 4, axes='xzy')
    K.paint(lid, black, lambda c, n: c.y < Y+.020)
    turn = lambda ob: K.move(ob, (0, Y, C), (90, 0, 0))   # revolved about z: now its top looks to -y
    K.join(lid, turn(K.revolve('seal', [(0, -.004), (.1270, -.004), (.1270, .003), (.1235, .008), (.1180, .0085),
                                        (.1140, .004), (.1090, .0035), (.1070, .0010), (0, .0010)], seal, 96)))
    K.paint(lid, plate, lambda c, n: c.y < Y+.001 and np.hypot(c.x, c.z-C) < .1068 and n.y < -.9)
    k = 0
    for j, (r, m) in enumerate(((.032, 8), (.052, 14), (.072, 20), (.092, 26))):
        for i in range(m):
            q = 2*pi*(i+.5*(j % 2))/m
            if np.hypot(r*cos(q)-.030, r*sin(q)+.070) > .026:
                K.join(lid, K.move(K.revolve('bump', [(0, 0), (.0042, 0), (.0036, .0026), (.0018, .0038), (0, .0040)], plate, 10),
                                   (r*cos(q), Y, C+r*sin(q)), (90, 0, 0)))
                k += 1
    K.join(lid, K.move(K.revolve('knob', [(0, 0), (.0185, 0), (.0185, .010), (.0165, .013), (.0145, .0132), (.0135, .009), (0, .009)], black, 32),
                       (.030, Y, C-.070), (90, 0, 0)))
    K.join(lid, K.box('neck', (-.042, Y+.004, MOUTH+.0045), (.042, Y+.040, .215), black, .003, 2))
    hinge = (0, Y+.022, MOUTH+.012)
    K.move(lid, (-hinge[0], -hinge[1], -hinge[2]))
    return parts+[lid], {'lid': K.hinged(lid, hinge, (0, pi/2), pi/2, (-1., 0., 0.))}


def _slope_uv(ob, a, w=.150, h=.075):
    """The panel's print, laid over the sloping face."""
    k = ob.data.materials.find('cooker_panel')
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        if f.material_index == k:
            for li in f.loop_indices:
                p = ob.data.vertices[ob.data.loops[li].vertex_index].co
                s = (p.y+.1500)*cos(a)+(p.z-.1510)*sin(a)
                uv[li].uv = .5+p.x/w, .5+s/h
    return ob


@K.model
def oil():
    """Flat bottle of yellow oil with a green label and a big black cap."""
    from PIL import Image, ImageDraw
    oil, green, black = K.material('oil', (.78, .58, .07), .12), K.material('cooker_oil_label', (.10, .24, .15),
                                   .45), K.material('cooker_oil_cap', (.035, .033, .032), .3)
    ring = lambda a, b, z: [(x, y, z) for x, y in K.oval(0, 0, a, b, b, 2.8, 40)]
    ob = K.loft('oil', [ring(*q) for q in ((.0265, .0175, 0), (.0285, .0195, .0025), (.0300, .0205, .010),
            (.0300, .0205, .018), (.0325, .0215, .060), (.0345, .0225, .0850), (.0350, .0225, .098),
            (.0325, .0215, .112), (.0240, .0180, .122), (.0165, .0160, .128))], oil)
    K.paint(ob, green, lambda c, n: .0180 < c.z < .0851 and n.y < -.75)
    cap = K.loft('oil_cap', [ring(*q) for q in ((.0170, .0165, .1282), (.0185, .0180, .1300), (.0200, .0190, .1520),
            (.0190, .0180, .1560), (.0215, .0205, .1575), (.0220, .0210, .1720), (.0205, .0195, .1745))], black)
    return [ob, cap]


@K.model
def cake():
    """Slice of yellow cake on a white plate."""
    white, crumb, crust = K.material('cooker_plate_white', (.90, .90, .89), .25), K.material('cooker_crumb',
                                     (.93, .76, .42), .8), K.material('cooker_crust', (.72, .45, .20), .8)
    dish = K.revolve('dish', [(0, .0014), (.045, .0014), (.047, 0), (.052, 0), (.054, .0030), (.083, .0110),
                              (.0835, .0125), (.0825, .0135), (.054, .0062), (.048, .0052), (0, .0052)], white, 64)
    wedge = [(.060*cos(t), .060*sin(t)) for t in np.radians(np.linspace(-26, 26, 8))]+[(-.045, 0)]
    cake = K.extrude('cake', wedge, .0054, .0400, crumb, .003, 2)
    K.paint(cake, crust, lambda c, n: c.z < .010 or (n.x > .7 and abs(n.z) < .5))
    return [dish, cake]
