"""(DROID: long desk with toys, desk with a pen holder, toy sink, desk with a lamp, laundry). Origin of each on its table, under its middle, unless said."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from models import kit as K
from models.scenes.press_and_knife import FOOT, KEY_IN, KEY_UP, KEYS, SLOPE


def _dense(name, lo, hi, mat, step=.0048, r=.0008):
    """Closed box with points every `step` on its upright faces, and in rows from foot to top: for what the jaws hold."""
    ring = K.subdivide(K.rounded_rect(lo[:2], hi[:2], r, 1), step)
    n = max(2, int(np.ceil((hi[2]-lo[2])/step))+1)
    return K.loft(name, [[(x, y, float(z)) for x, y in ring] for z in np.linspace(lo[2], hi[2], n)], mat)


def _pine(path, seed=108, base=(226, 200, 158)):
    r = np.random.default_rng(seed)
    h, w = 512, 512
    g = np.cumsum(r.normal(0, 1, h))
    g = np.convolve(g-np.linspace(g[0], g[-1], h), np.ones(5)/5, 'same')
    g = (g-g.mean())/(g.std()+1e-9)
    im = np.array(base)+np.repeat(g[:, None, None], w, 1)*np.array([5, 6, 7])+r.normal(0, 1.6, (h, w, 1))
    Image.fromarray(np.uint8(np.clip(im, 0, 255))).filter(ImageFilter.GaussianBlur(.8)).save(path)
    return path


def _crate_front(path, w=640, h=316):
    im = Image.open(_pine(K.TEX/'crate_pine.jpg')).convert('RGB').resize((w, h))
    d = ImageDraw.Draw(im)
    d.ellipse([w*.29, h*.36, w*.71, h*.61], fill=(176, 26, 30))
    d.ellipse([w*.31, h*.385, w*.69, h*.585], outline=(222, 150, 150), width=3)
    for k in range(9):
        d.line([(w*(.36+.03*k), h*.455), (w*(.375+.03*k), h*.51)], fill=(232, 190, 190), width=4)
    im.save(path)
    return path


@K.model
def crate(size=(.1275, .1240, .0630), wall=.0060, floor=.0050):
    """Open box of pale wood, a red oval label on its +y side. Triangular strips in its corners."""
    X, Y, H = size[0]/2, size[1]/2, size[2]
    wood = K.material('crate_pine', rough=.6, image=_pine(K.TEX/'crate_pine.jpg'))
    front = K.material('crate_crate_front', rough=.6, image=_crate_front(K.TEX/'crate_crate_front.jpg'))
    c = K.box('crate', (-X, -Y, 0), (X, Y, H), wood, .0010, 1)
    x, y, q = X-wall, Y-wall, .010
    K.cut(c, K.extrude('room', [(x, -y+q), (x, y-q), (x-q, y), (-x+q, y), (-x, y-q), (-x, -y+q), (-x+q, -y), (x-q, -y)], floor, H+.05, wood))
    K.box_uv(c, .18)
    K.paint(c, front, lambda p, n: n.y > .99 and p.y > Y-.0005)
    uv = c.data.uv_layers['UVMap'].data
    for f in c.data.polygons:
        if f.material_index == 1:
            for li in f.loop_indices:
                p = c.data.vertices[c.data.loops[li].vertex_index].co
                uv[li].uv = (X-p.x)/(2*X), p.z/H
    return [c]


@K.model
def crate_block(size=(.0270, .0590, .0290), rgb=(.80, .76, .03)):
    """Painted wooden block with points for the jaws, its length along y."""
    m = K.material('crate_paint_'+'_'.join(f'{100*c:.0f}' for c in rgb), rgb, .45)
    return [_dense('block', (-size[0]/2, -size[1]/2, 0), (size[0]/2, size[1]/2, size[2]), m)]


@K.model
def painted_peg(r=.0130, height=.0640, rgb=(.80, .76, .03)):
    """Painted wooden cylinder that stands."""
    m = K.material('crate_paint_'+'_'.join(f'{100*c:.0f}' for c in rgb), rgb, .45)
    return [K.revolve('peg', [(0, 0), (r-.0006, 0)]+[(r, float(z)) for z in np.linspace(.0006, height-.0006, 14)]+[(r-.0006, height), (0, height)], m, 32)]


def _letter(path, letter='B', ink=(38, 78, 56)):
    from PIL import ImageFont
    im = Image.open(_pine(K.TEX/'crate_pine.jpg')).convert('RGB').resize((512, 512))
    d = ImageDraw.Draw(im)
    d.rectangle([26, 26, 486, 486], outline=ink, width=34)
    d.rectangle([84, 84, 428, 428], fill=tuple((2*c+190)//3 for c in ink))
    try:
        f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 320)
    except OSError:
        f = ImageFont.load_default(320)
    d.text((256, 250), letter, fill=ink, anchor='mm', font=f)
    im.save(path)
    return path


@K.model
def pale_letter_cube(a=.0285, letter='B'):
    """Toy cube of pale wood, a green letter on every side."""
    m = K.material(f'crate_letter_{letter}', rough=.6, image=_letter(K.TEX/f'crate_letter_{letter}.png', letter))
    c = _dense('letter_cube', (-a/2, -a/2, 0), (a/2, a/2, a), m)
    uv = c.data.uv_layers.new(name='UVMap').data
    for f in c.data.polygons:
        k = max(range(3), key=lambda i: abs(f.normal[i]))
        for li in f.loop_indices:
            p = c.data.vertices[c.data.loops[li].vertex_index].co
            u, v = [(p.y*np.sign(f.normal.x), p.z-a/2), (-p.x*np.sign(f.normal.y), p.z-a/2), (p.x, p.y*np.sign(f.normal.z))][k]
            uv[li].uv = .5+u/a, .5+v/a
    return [c]


def _swirls(path, w=1400, h=560):
    """Print of the paper cup: brown swirls and dots, a green mug, a blue band at the foot."""
    r = np.random.default_rng(3)
    im = Image.new('RGB', (w, h), (232, 231, 226))
    d = ImageDraw.Draw(im)
    for k in range(7):
        x0 = k*w/7+60
        for j in range(3):
            x, y, q, s = x0+r.uniform(-20, 60), 90+j*95+r.uniform(-15, 15), r.uniform(26, 42), r.choice([-1, 1])
            a = np.linspace(0, 2.6*pi, 40)
            p = [(x+s*q*(1-t/10)*cos(t), y+q*(1-t/10)*sin(t)) for t in a]
            d.line(p, fill=(92, 62, 44), width=9)
            for _ in range(3):
                u, v = x+r.uniform(-70, 70), y+r.uniform(-50, 50)
                d.ellipse([u-9, v-7, u+9, v+7], fill=(96, 60, 40))
        if k % 3 == 0:
            d.rounded_rectangle([x0, 350, x0+80, 430], 20, fill=(120, 158, 128), outline=(70, 60, 50), width=5)
            d.rectangle([x0-20, 440, x0+130, 505], fill=(128, 156, 188))
    im.save(path)
    return path


@K.model
def swirl_cup(r=.0418, foot=.0290, height=.1090, wall=.0016):
    """Large paper cup with brown swirls. It stands empty."""
    paper = K.material('crate_cup_in', (.90, .90, .88), .6)
    out = K.material('crate_cup_out', rough=.55, image=_swirls(K.TEX/'crate_swirls.png'))
    c = K.revolve('swirl_cup', [(0, .006), (foot-.002, .006), (foot-.002, 0), (foot, 0), (r-.002, height-.0035),
                                (r, height-.0028), (r, height-.0006), (r-.0008, height), (r-.0028, height),
                                (r-.0036, height-.0035), (foot-.002-wall*0, .0075), (0, .0075)], paper, 48)
    K.paint(c, out, lambda p, n: n.x*p.x+n.y*p.y > 0 and abs(n.z) < .5 and .004 < p.z < height-.004)
    uv = c.data.uv_layers['UVMap'].data
    for f in c.data.polygons:
        if f.material_index == 1:
            a0 = np.arctan2(f.center.y, f.center.x)
            for li in f.loop_indices:
                p = c.data.vertices[c.data.loops[li].vertex_index].co
                a = np.arctan2(p.y, p.x)
                a = a0+(a-a0+pi) % (2*pi)-pi
                uv[li].uv = a/(2*pi)+.5, p.z/height
    return [c]


@K.model
def crate_orange_bowl(r=.0880, foot=.0480, height=.0720, wall=.0025, seed=5):
    """Orange plastic bowl with coloured gravel in it (one solid heap)."""
    skin = K.material('crate_orange', (.86, .19, .03), .35)
    g = np.random.default_rng(seed)
    side = [(foot+(r-foot)*t, height*t) for t in np.linspace(0, 1, 8)]
    parts = [K.revolve('orange_bowl', [(0, 0), *side, (r-wall, height), *[(x-wall, max(z, .003)) for x, z in side[::-1][1:]], (0, .003)], skin, 56)]
    heap = K.revolve('gravel_heap', [(0, .0032), (foot-.0040, .0032), (foot+.006, .0150), (foot*.6, .0220), (0, .0240)],
                     K.material('crate_gravel', (.10, .12, .22), .5), 32)
    parts.append(heap)
    inks = [K.material(f'crate_gravel_{i}', c, .4) for i, c in enumerate(((.07, .10, .30), (.04, .30, .20), (.72, .10, .22), (.10, .14, .20)))]
    lumps = [[] for _ in inks]
    for k in range(150):
        a, q = g.uniform(0, 2*pi), (foot-.002)*g.uniform(0, 1)**.5
        s = g.uniform(.0030, .0046)
        z = .0235-.010*(q/foot)**2
        lumps[k % 4].append(K.box('g', (q*cos(a)-s, q*sin(a)-s, z-.002), (q*cos(a)+s, q*sin(a)+s, z+s*.9), inks[k % 4]))
    import bpy
    for i, group in enumerate(lumps):
        for ob in group:
            ob.select_set(False)
        bpy.ops.object.select_all(action='DESELECT')
        for ob in group:
            ob.select_set(True)
        bpy.context.view_layer.objects.active = group[0]
        bpy.ops.object.join()
        group[0].name = f'gravel_{i}'
        parts.append(group[0])
    return parts


@K.model
def bean_plate(r=.0760, height=.0140, seed=2):
    """White paper plate with coffee beans on it, all one fixed thing."""
    white, bean = K.material('crate_plate', (.92, .92, .91), .5), K.material('crate_bean', (.10, .045, .025), .5)
    g = np.random.default_rng(seed)
    parts = [K.revolve('bean_plate',
                       [(0, 0), (r*.70, 0), (r*.80, .004), (r, height-.0012), (r-.0004, height), (r*.80-.001, .0062), (r*.70, .0022), (0, .0022)],
                       white, 48)]
    for k in range(40):
        a, q = g.uniform(0, 2*pi), r*.62*g.uniform(.15, 1)**.5
        parts.append(K.move(K.revolve(f'bean_{k}', [(0, 0), (.0028, .0006), (.0040, .0024), (.0028, .0042), (0, .0050)], bean, 8),
                            (q*cos(a), q*sin(a), .0023)))
    return parts


@K.model
def heart(a=.018):
    """Small black shiny heart-shaped box."""
    m = K.material('crate_black', (.02, .02, .025), .2)
    t = np.linspace(0, 2*pi, 40, endpoint=False)+pi/40
    line = [(a*sin(x)**3, a*(.81*cos(x)-.31*cos(2*x)-.125*cos(3*x)-.06*cos(4*x))) for x in t][::-1]
    return [K.extrude('heart', line, 0, .013, m)]


@K.model
def crate_sheet(size=(.080, .080), thick=.0004, rgb=(.86, .90, .70)):
    """A pad or card lying on the table."""
    return [K.box('sheet', (-size[0]/2, -size[1]/2, 0), (size[0]/2, size[1]/2, thick),
                  K.material('crate_sheet_'+'_'.join(f'{100*c:.0f}' for c in rgb), rgb, .7))]


@K.model
def crate_small_pot(r=.0230, foot=.0190, height=.0520, cube=.0275):
    """Small white pot filled with coffee, a wooden toy cube on top. One fixed thing."""
    white, coffee = K.material('crate_pot', (.88, .88, .86), .4), K.material('crate_ground', (.16, .08, .04), .9)
    wood = K.material('crate_pine', rough=.6, image=_pine(K.TEX/'crate_pine.jpg'))
    pot = K.revolve('small_pot', [(0, 0), (foot, 0), (r, height), (r-.0015, height), (r-.0022, height-.004), (0, height-.004)], white, 36)
    fill = K.revolve('coffee', [(0, height-.0039), (r-.0026, height-.0039), (r-.0026, height-.002), (0, height-.001)], coffee, 24)
    return [pot, fill, K.move(K.box_uv(K.box('top_cube', (-cube/2, -cube/2, height+.0003), (cube/2, cube/2, height+cube), wood, .001, 1), .1),
                              (.002, .001, 0), (0, 0, 10))]


@K.model
def crate_desk_things(items=()):
    """Several fixed things of one table as one body: (model, options, (x, y, up), turn) each. Fewer pairs of bodies for the engine."""
    from mathutils import Matrix
    out = []
    for i, (name, kw, at, yaw) in enumerate(items):
        made = K.MODELS[name](**dict(kw))
        m = Matrix.Translation(at) @ Matrix.Rotation(radians(yaw), 4, 'Z')
        for ob in made:
            ob.data.transform(ob.matrix_basis)
            ob.matrix_basis = Matrix()
            ob.data.transform(m)
            ob.name = f'{name[5:]}_{i}_{ob.name}'
            out.append(ob)
    return out


HEX = .0500                                              # flat to flat of the pen holder's large tubes, wall middle to wall middle


def _hexagon(u, v, flat, lo=-9., hi=9.):
    """Corners of a hexagon with flats across x, cut off at x = lo and hi."""
    s = flat/3**.5
    line = [(u+a, v+b) for a, b in ((flat/2, s/2), (0, s), (-flat/2, s/2), (-flat/2, -s/2), (0, -s), (flat/2, -s/2))]
    for edge, sign in ((lo, 1), (hi, -1)):
        out = []
        for p, q in zip(line, line[1:]+line[:1]):
            a, b = sign*(p[0]-edge), sign*(q[0]-edge)
            if a >= -1e-9:
                out.append(p)
            if a*b < -1e-14:
                t = a/(a-b)
                out.append((p[0]+t*(q[0]-p[0]), p[1]+t*(q[1]-p[1])))
        line = out
    return line


@K.model
def green_pen_holder(wall=.0020, heights=(.0840, .0600, .0480), floor=.0020):
    """Green printed pen holder: a honeycomb of two large tubes in front, one and two halves behind them, four small ones behind those, each row lower. The jaws hold it in the two notches between the
    large tubes. Origin on the table between the two large tubes, y towards the small ones."""
    green, F, t = K.material('crate_green', (.01, .40, .29), .45), HEX, wall/2
    s = F/3**.5
    cells = [(u, 0., F, heights[0]) for u in (-F/2, F/2)]+[(u, 1.5*s, F, heights[1]) for u in (-F, 0., F)]+[(u,
              1.5*s+s+s*.17, F/2, heights[2]) for u in (-.75*F, -.25*F, .25*F, .75*F)]
    whole = None
    for i, (u, v, f, h) in enumerate(cells):
        c = K.extrude(f'c{i}', _hexagon(u, v, f+2*t, -F-t, F+t), 0, h, green)
        whole = c if whole is None else K.join(whole, c)
    for i, (u, v, f, h) in enumerate(cells):             # each hollow goes up only through its own height, and up through what stands lower there
        K.cut(whole, K.extrude(f'h{i}', _hexagon(u, v, f-2*t, -F+t, F-t), floor, h+(.0001 if i > 1 else .01), green))
    whole.name = 'pen_holder'
    return [whole]


@K.model
def orange_crayon(length=.118, r=.0078):
    """Thick orange crayon lying along x, its point at +x; rings of points for the jaws."""
    paper, wax = K.material('orange_crayon', (.93, .42, .05), .6), K.material('crate_wax', (.90, .33, .03), .4)
    line = K.material('crate_crayon_line', (.25, .12, .03), .6)
    a = length/2
    prof = [(0, -a), (r*.93, -a), (r*.93, -a+.006)]+[(r, x) for x in np.linspace(-a+.0064, a-.022, 18)]+[(r*.93, a-.0215),
            (r*.93, a-.013), (r*.62, a-.0125), (r*.36, a), (0, a)]
    c = K.revolve('crayon', prof, paper, 24)
    K.paint(c, wax, lambda p, n: p.z > a-.0218 or p.z < -a+.0062)
    K.paint(c, line, lambda p, n: abs(abs(p.z)-a*.62) < .0032)
    return [K.move(c, (0, 0, r), (0, 90, 0))]


def _keys(path, w=1400, h=560):
    im = Image.new('RGB', (w, h), (24, 24, 27))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(1)
    for i in range(6):
        for j in range(22):
            if j in (15, 19) and i > 0 or i == 5 and 4 <= j <= 8:
                continue
            x, y = 40+j*60, 40+i*76
            grey = 58 if not (i == 0 and j in (0, 1, 13, 14, 20, 21)) else 165
            d.rounded_rectangle([x, y, x+52, y+66], 9, fill=(grey, grey, grey+4))
            d.line([(x+16, y+30), (x+16+int(r.integers(8, 20)), y+30)], fill=(190, 190, 192), width=5)
    d.rounded_rectangle([40+4*60, 40+5*76, 40+9*60-8, 40+5*76+66], 9, fill=(56, 56, 60))
    im.save(path)
    return path


@K.model
def meeting_desk(front=0., back=.80, right=-.62, left=1.62, ground=-.7475):
    """Long desk of light brown wood, the front edge along y at x = 0, with what never moves on it: a large black screen, a curved keyboard, a camera ball on a stalk, a grey laptop shut, a mouse, a cloth."""
    from models import textures as T
    wood = K.material('crate_desk', rough=.4, image=_desk_wood(K.TEX/'crate_desk.jpg'))
    dark, black = K.material('crate_grey_leg', (.45, .46, .47), .5), K.material('crate_black_plastic', (.030, .030, .033), .45)
    glass = K.material('crate_screen', (.008, .009, .010), .12)
    alu, cloth = K.material('crate_laptop', (.66, .67, .69), .35, .5), K.material('crate_cloth', (.76, .76, .77), .95)
    white = K.material('crate_white', (.88, .88, .87), .6)
    top = K.box_uv(K.extrude('desk', K.rounded_rect((front, right), (back, left), .035, 6), -.026, 0, wood, .003, 2), .9)
    parts = [top]
    for i, y in enumerate((right+.18, left-.30)):
        parts += [K.box(f'post_{i}', (.36, y, ground+.03), (.44, y+.08, -.0262), dark, .004, 1),
                  K.box(f'foot_{i}', (.06, y, ground+.0002), (.74, y+.08, ground+.0298), dark, .006, 1)]
    parts.append(K.box('drawers', (.12, left-.62, ground+.02), (.60, left-.34, -.16), white, .006, 1))
    key = K.material('crate_keys', rough=.55, image=_keys(K.TEX/'crate_keys.png'))
    # the keyboard: its front edge bulges towards the person, higher at the back
    y0, y1, n = -.158, .292, 24
    row = []
    for q in np.linspace(0, 1, n+1):
        y = y0+(y1-y0)*q
        bend = .030*np.sin(pi*q)
        row.append((y, .200+.026*np.cos(2*pi*q)*.6-bend*.2+.020*(2*q-1)**2, .420-.045*(2*q-1)**2))
    loops = []
    for x_, z_ in (('f', .003), ('f', .016), ('b', .034), ('b', .003)):
        loops.append([((a if x_ == 'f' else b), y, z_) for y, a, b in row])
    bm = K.loft('keyboard', [[loops[j][i] for j in range(4)] for i in range(n+1)], black)
    K.paint(bm, key, lambda c, nn: nn.z > .5)
    uv = bm.data.uv_layers.new(name='UVMap').data
    for f in bm.data.polygons:
        for li in f.loop_indices:
            p = bm.data.vertices[bm.data.loops[li].vertex_index].co
            uv[li].uv = (y1-p.y)/(y1-y0), np.clip((p.x-.260)/(.400-.260), 0, 1)
    parts.append(bm)
    parts += [K.box('screen', (.520, -.375, .062), (.556, .345, .490), black, .005, 2), K.box('panel', (.5190, -.365, .076), (.5198, .335, .481), glass),
              K.box('neck', (.5562, -.05, .05), (.590, .03, .30), black, .004, 1),
              K.extrude('screen_foot', K.rounded_rect((.480, -.14), (.660, .12), .03, 5), .0002, .010, black, .002, 1),
              K.box('neck_low', (.562, -.04, .0102), (.588, .02, .0498), black)]
    parts += [K.move(K.revolve('cam_foot', [(0, 0), (.072, 0), (.070, .020), (.040, .036), (0, .040)], black, 40), (.470, .470, .0002)),
              K.move(K.revolve('cam_stalk', [(0, .0402), (.006, .0402), (.005, .285), (0, .285)], black, 16), (.470, .470, 0)),
              K.move(K.revolve('cam_ball', [(0, .2852), (.018, .291), (.030, .313), (.018, .336), (0, .342)],
                               K.material('crate_shiny', (.03, .03, .035), .1), 28), (.470, .470, 0))]
    parts.append(K.box('laptop', (.290, .565, .0002), (.530, .905, .016), alu, .004, 2))
    mouse = K.loft('mouse', [[(a*cos(q), b*sin(q), z) for q in np.linspace(0, 2*pi, 20, endpoint=False)] for a, b, z in ((.030, .048, 0),
            (.034, .054, .008), (.030, .048, .022), (.017, .028, .033))], black)
    parts.append(K.move(mouse, (.205, -.300, .0002), (0, 0, 70)))
    g = np.random.default_rng(4)
    line = K.subdivide([(.145, -.262), (.155, -.170), (.245, -.150), (.262, -.232)], .012)
    mid = np.mean(line, 0)
    parts.append(K.loft('cloth', [[(x, y, .0002) for x, y in line], [(x, y, .0035+.0025*g.random()) for x, y in line],
                                  [(mid[0]+.45*(x-mid[0]), mid[1]+.45*(y-mid[1]), .010+.003*g.random()) for x, y in line]], cloth))
    return parts


def _desk_wood(path, seed=41):
    """Light brown laminate with long grain along v."""
    r = np.random.default_rng(seed)
    n = 1024
    a = np.cumsum(r.normal(0, 1, n))
    a -= np.linspace(a[0], a[-1], n)
    fine = r.normal(0, 1, n)
    x = np.arange(n)[None, :]+18*np.sin(np.linspace(0, 2*pi, n))[:, None]+8*np.sin(np.linspace(0, 6*pi, n))[:, None]
    g = np.interp(x % n, np.arange(n), (a-a.mean())/a.std()*.8+fine*.35)
    im = np.array([168, 131, 94])+g[..., None]*np.array([13, 13, 12])+r.normal(0, 2, (n, n, 1))
    Image.fromarray(np.uint8(np.clip(im, 0, 255))).filter(ImageFilter.GaussianBlur(.9)).save(path)
    return path


@K.model
def crate_meeting_room(ground=-.80, h=1.75, x0=-1.5, x1=1.36, y0=-1.05, y1=2.3):
    """Small meeting room at night: white wall ahead, a dark window at the right, a glass wall and a grey door at the left, grey carpet."""
    carpet, white = K.material('crate_carpet', (.24, .25, .25), .95), K.material('crate_wall', (.86, .87, .87), .85)
    dark = K.material('crate_night', (.022, .024, .032), .12)
    frame, pale = K.material('crate_frame', (.36, .37, .38), .5), K.material('crate_glass_wall', (.52, .56, .57), .2)
    door = K.material('crate_door', (.42, .42, .41), .6)
    lamp = K.material('crate_lamp', (1., .98, .95), .5, emit=11.)
    parts = [K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), carpet),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white),
             K.box('wall_far', (x1, y0-.1, ground), (x1+.1, y1+.1, h), white),
             K.box('wall_back', (x0-.1, y0-.1, ground), (x0, y1+.1, h), white),
             K.box('window', (x0, y0-.1, ground), (x1, y0, h), dark),
             K.box('glass_wall', (x0, y1, ground), (x1, y1+.1, h), pale),
             K.box('rail', (x0, y0+.0002, .28), (x1, y0+.03, .31), frame),
             K.box('door', (x1-.95, y1-.05, ground+.002), (x1-.15, y1-.0002, 1.25), door, .004, 1),
             K.box('jamb', (x1-1.05, y1-.06, ground+.002), (x1-.952, y1-.0002, h-.0002), frame)]
    for i, x in enumerate((.2, 1.2)):
        parts.append(K.box(f'post_{i}', (x-.04, y0+.0302, ground), (x+.04, y0+.06, h-.0002), frame))
    for i, (x, y) in enumerate(((-.6, .4), (.5, -.4), (.5, 1.1))):
        parts.append(K.box(f'lamp_{i}', (x-.3, y-.3, h-.03), (x+.3, y+.3, h-.0004), lamp))
    return parts


@K.model
def green_marker(r=.0088, height=.1160, rgb=(.01, .30, .20)):
    """Green whiteboard marker that stands on its foot, cap up."""
    cap, white = K.material('crate_marker_cap', rgb, .35), K.material('expo_white', (.86, .86, .85), .30)
    c = height-.034
    pen = K.revolve('marker', [(0, 0), (r*.80, 0), (r*.96, .0010), (r, .0030), (r, .0170), (r*.975, .0180),
                               (r*.975, c-.0100), (r, c-.0090), (r, c), (r, c+.018), (r*.97, height-.0085),
                               (r*.80, height-.0070), (r*.64, height), (0, height)], white, 32)
    K.paint(pen, cap, lambda q, n: q.z > c-.0001 or .0180 < q.z < c-.0100 and abs(n.z) < .3 and q.x > -.004)
    return [pen]


@K.model
def crate_toy_cup(foot=.0185, rim=.0233, height=.0655, wall=.0020, rgb=(.24, .46, .82), handle=False):
    """Plastic toy cup, a little wider at the top; with rings of points for the jaws. handle: a small ear towards +x."""
    m = K.material('crate_toy_'+'_'.join(f'{100*c:.0f}' for c in rgb), rgb, .38)
    at = lambda z: foot+(rim-foot)*z/height
    zs = np.linspace(.0040, height-.0012, max(5, round(height/.0048)))
    cup = K.revolve('cup', [(0, .0006), (foot-.0030, .0006), (foot-.0025, 0), (foot-.0008, 0), (at(.0012), .0012),
                            *[(at(z), float(z)) for z in zs], (rim-.0006, height), (rim-wall+.0005, height),
                            *[(at(z)-wall, float(z)) for z in zs[::-1]], (foot-wall-.0012, .0025), (0, .0025)], m, 48)
    if handle:
        z = height*.55
        ear = K.sweep('ear', K.smooth([(at(z)-wall*.5, 0, z+.012), (rim+.010, 0, z+.013), (rim+.015, 0, z+.002),
                                       (rim+.009, 0, z-.012), (at(z)-wall*.5, 0, z-.013)], 5), [(.0048*cos(t),
                                       .0026*sin(t)) for t in np.linspace(0, 2*pi, 12, endpoint=False)], m, (0, 1, 0))
        cup = K.join(cup, ear)
        cup.name = 'cup'
    return [cup]


@K.model
def toy_tomato(r=.0180):
    """Small red ball-shaped toy vegetable, a little flat below."""
    m = K.material('crate_tomato', (.78, .06, .03), .3)
    side = [(r*sin(a), r*.985-r*cos(a)) for a in np.linspace(.25, pi, 16)[:-1]]
    return [K.revolve('tomato', [(0, side[0][1]), *side, (0, r*1.985)], m, 32)]


# ---- laundry with a dryer and a washer under a wire shelf. Its frame: x to the wall, y to the left along the machines, z = 0 on their tops, y = 0 at the dryer's right side.
_K = (1+SLOPE**2)**.5


def _console_top(y, w=.665):
    """Height of a console's upper edge; as in the pictures low at the right, highest at the dial."""
    return float(np.interp(y, (0, .05, .15, .25, .35, .44, .53, .60, w), (.069, .070, .082, .112, .150, .170, .152, .116, .078)))


def _panel(path, w=.665, h=.190, s=4000, washer=False):
    """What is printed on a console: a grey leaf with a brown rim, the ring round the dial, rows of keys and lamps."""
    im = Image.new('RGB', (round(w*s), round(h*s)), (226, 222, 204))
    d = ImageDraw.Draw(im)
    at = lambda y, z: ((w-y)*s, (h-z*_K)*s)
    up = [(.619, .064), (.590, .092), (.555, .118), (.510, .138), (.455, .148), (.400, .143), (.350, .128), (.305, .106), (.275, .085), (.2636, .070)]
    low = [(.272, .058), (.310, .046), (.360, .038), (.420, .035), (.480, .036), (.540, .041), (.590, .050)]
    leaf = K.smooth([(*p, 0) for p in up+low], 8, closed=True)
    d.polygon([at(p[0], p[1]) for p in leaf], fill=(212, 212, 218), outline=(112, 98, 66), width=round(.0035*s))
    disc = lambda y, z, r, c, a=0, b=360: d.pieslice([at(y, z)[0]-r*s, at(y, z)[1]-r*s, at(y, z)[0]+r*s, at(y, z)[1]+r*s], a, b, fill=c)
    ink, grey = (62, 62, 96), (160, 160, 172)
    disc(.4407, .101, .0365, grey, 15, 165)
    disc(.4407, .101, .0270, (226, 226, 228))
    disc(.4407, .101, .0170,
         (240, 240, 238))
    disc(.4407, .101, .0110, (16, 16, 18))
    word = lambda y, z, a, c=ink, t=.0022: d.rounded_rectangle([at(y+a/2, z)[0], at(y, z)[1]-t*s/2, at(y-a/2, z)[0], at(y, z)[1]+t*s/2], .0009*s, fill=c)
    for a in (-38, -19, 0, 19, 38):
        disc(.4407-.031*sin(radians(a)), .101-.031*cos(radians(a))/_K, .0018, (30, 30, 34))
    word(.4407, .0615, .016)
    d.line([at(.5004, .068), at(.5004, .112)], fill=ink, width=round(.0016*s))
    for z in (.068, .079, .090, .101, .112):
        disc(.5004, z, .0022, (30, 30, 34))
        word(.4870, z, .011)
    word(.5040, .1225, .030)
    for y, z, r in ((.5425, .1035, .0110), (.5654, .0916, .0095)):
        disc(y, z, r, grey)
        word(y, z, .012)
    d.ellipse([at(.590, .078)[0], at(.590, .078)[1], at(.547, .062)[0], at(.547, .062)[1]], fill=grey)
    word(.568, .070, .014)
    word(.5425, .054, .026)
    for z in (.1237, .1005, .0765):
        word(.3715, z, .024)
        disc(.3715, z+.0075, .0019, (30, 30, 34))
    word(.3650, .0530, .034)
    disc(.3221, .0930, .0165, (196, 196, 210))
    disc(.3221, .0974, .0080, (238, 238, 240))
    word(.3221, .0830, .020)
    disc(.3000, .0790, .0110, grey)
    disc(.5004, .0560, .0075, grey)
    d.ellipse([at(.346, .066)[0], at(.346, .066)[1], at(.309, .053)[0], at(.309, .053)[1]],
              fill=(196, 196, 208))
    word(.328, .0595, .010, (120, 40, 40))
    word(.312, .0595, .005,
              (150, 50, 50))
    word(.342, .0595, .005, (150, 50, 50))
    im.filter(ImageFilter.GaussianBlur(1.2)).save(path)
    return path


def _key_face(path, name, r, s=16000):
    """A round key: grey ring, white middle, its sign."""
    n = round(2*r*s)
    im = Image.new('RGB', (n, n), (150, 150, 164))
    d = ImageDraw.Draw(im)
    c = n/2
    q = .26*n
    ink = (44, 44, 84)
    if name in ('off', 'start'):
        d.ellipse([.16*n, .16*n, .84*n, .84*n], fill=(238, 238, 240))
        d.rounded_rectangle([.28*n, .44*n, .72*n, .56*n],
                  .04*n, fill=(150, 40, 36) if name == 'off' else (30, 110, 60))
    else:
        x, y = dict(right=(1, 0), left=(-1, 0))[name]
        d.line([(c-x*q*.5-y*q, c-y*q*.5-x*q), (c+x*q*.6, c+y*q*.6), (c-x*q*.5+y*q, c-y*q*.5+x*q)], fill=ink, width=round(.11*n), joint='curve')
    im.save(path)
    return path


def _slant(ob, y0=0.):
    """From (right along the console, up along its slanted front, out of it) to the laundry's frame."""
    from mathutils import Matrix
    c, s = 1/_K, SLOPE/_K
    ob.data.transform(Matrix(((0, s, -c, FOOT), (-1, 0, 0, y0), (0, c, s, 0), (0, 0, 0, 1))))
    return ob


@K.model
def laundry_machines(ground=-.92, keys=True):
    """White dryer and washer side by side (665 mm each, 16 mm between them), each with a console whose slanted front carries a grey leaf-shaped panel. On the dryer three round keys move, each a part
    of its own on a short spring: right and left (arrows at the dial's ring), off; + is out, limits -KEY_IN to 0; keys=False: they stand still."""
    white, cream = K.material('crate_enamel', (.80, .80, .77), .16), K.material('crate_console', (.76, .74, .66), .22)
    dark, steel, seam = K.material('crate_gap', (.03, .03, .03), .8), K.material('crate_lock', (.55, .55, .55), .2, .9), K.material('crate_seam', (.50, .50, .48), .5)
    faces = [K.material(f'crate_panel_{i}', rough=.28, image=_panel(K.TEX/f'crate_panel_{i}.png')) for i in range(2)]
    w, gap, parts, joints = .665, .016, [], {}
    side = [(.180, ground+.02), (.862, ground+.02), (.862, 0), (.300, 0), (.285, -.006), (.190, -.078), (.180, -.088)]
    for i, y0 in enumerate((0., -gap-w)):
        n = ('dryer', 'washer')[i]
        shape = side if i == 0 else [(.180, ground+.02), (.862, ground+.02), (.862, 0), (.215, 0), (.190, -.012), (.180, -.030)]
        body = K.extrude(n, shape, y0, y0+w, white, .006, 2, axes='xzy')
        if i == 0:
            for a, b in (((.2905, .085), (.2935, .580)),):
                K.cut(body, K.box('groove', (a[0], y0+a[1], -.0045), (b[0], y0+b[1], .01), seam))
        parts += [body, K.box(n+'_foot', (.24, y0+.03, ground+.0002), (.84, y0+w-.03, ground+.0198), dark)]
        ys = np.linspace(0, w, 45)
        out = [(-w+.0005, -.030), (-.0005, -.030)]+[(-float(np.clip(y, .0005, w-.0005)), _console_top(y)*_K) for y in ys]
        c = K.extrude(n+'_console', out, -.100, 0, cream, .008, 3)
        K.fit_uv(c, (-w, 0), (0, .190)); K.paint(c, faces[i], lambda p, q: q.z > .999)
        if i == 0:
            for k, (y, z, r) in KEYS.items():
                K.cut(c, K.move(K.extrude('hole', K.circle(r+.0005, 32), -.012, .01, dark), (-y, z*_K, 0)))
                b = K.revolve(k, [(0, -.0040), (r, -.0040), (r, KEY_UP-.0004), (r-.0004, KEY_UP), (0, KEY_UP)], K.material(f'crate_key_side', (.60, .60, .65), .4), 32)
                K.fit_uv(b, (-r, -r), (r, r)); K.paint(b, K.material(f'crate_key_{k}', rough=.3, image=_key_face(K.TEX/f'crate_key_{k}.png', k, r)), lambda p, q: q.z > .9)
                b.data.transform(_turn_only()); b.location = _on_front(y, z)
                parts.append(b)
                if keys:
                    joints[k] = dict(joint='slide', axis=[-1/_K, 0., SLOPE/_K], limits=[-KEY_IN, 0.], q0=0., stiffness=700., rest=.0012)
                else:
                    b.data.transform(_shift(*b.location)); b.location = (0, 0, 0)
        parts.append(_slant(c, y0))
    lock = K.extrude('lock', [(p[0], p[1]) for p in K.oval(0, 0, .030, .020, .020, 1.6, 32)], 0, .0025, steel, .0008, 1)
    parts.append(K.move(lock, (.2105-.0006, .348, -.0625+.0008), (0, -37.2, 0)))
    lid = [(.245, -.62), (.640, -.62), (.640, -.075), (.245, -.075)]
    parts.append(K.extrude('washer_lid', K.rounded_rect(lid[0], lid[2], .045, 6), .0002, .0040, white, .0018, 2))
    return parts, joints


def _shift(x, y, z):
    from mathutils import Matrix
    return Matrix.Translation((x, y, z))


def _turn_only():
    from mathutils import Matrix
    c, s = 1/_K, SLOPE/_K
    return Matrix(((0, s, -c, 0), (-1, 0, 0, 0), (0, c, s, 0), (0, 0, 0, 1)))


def _on_front(y, z):
    return (FOOT+SLOPE*z, y, z)


@K.model
def white_wire_shelf(x0=.745, x1=1.047, y0=-1.30, y1=.665, top=.297, step=.0254):
    """White wire shelf over the machines: wires from front to back every inch, bent down in front, on five long rods, with its brackets. In the laundry's frame."""
    white = K.material('crate_wire', (.80, .80, .79), .35)
    d, D = .0036, .0060
    parts = [K.box(f'rod_{i}', (x-D/2, y0, z), (x+D/2, y1, z+D), white, .0015, 1) for i, (x, z) in enumerate(((x0+.004, top-d-D-.0002), (x0+.004, top-.0300), (x0+.155, top-d-D-.0002), (x1-.006, top-d-D-.0002)))]
    n = int((y1-y0-.012)/step)
    for i in range(n+1):
        y = y1-.006-i*step
        parts.append(K.box(f'wire_{i}', (x0-.0015, y-d/2, top-d), (x1-.0005, y+d/2, top), white))
        parts.append(K.box(f'down_{i}', (x0-.0036, y-d/2, top-.0290), (x0+.0008, y+d/2, top-d-.0001), white))
    for i, y in enumerate((.40, -.25, -.95)):
        parts.append(K.extrude(f'bracket_{i}', [(x0+.05, top-.0100), (x1-.0005, top-.120), (x1-.0005, top-.0100)], y-.007, y+.007, white, axes='xzy'))
    return parts


@K.model
def narrow_laundry_room(ground=-.92, h=1.55, x0=-1.7, x1=1.048, y0=-2.6, y1=1.45):
    """Narrow laundry in a garage at night: pale wall behind the machines, a dark door at the left, at the right a grey water heater, a white plastic sink and pipes; things that stand on the washer."""
    floor, wall, dim = K.material('crate_concrete', (.30, .28, .25), .9), K.material('crate_pale', (.72, .71, .67), .85), K.material('crate_dim', (.16, .15, .14), .85)
    door, tank, plastic = K.material('crate_old_door', (.30, .30, .28), .6), K.material('crate_tank', (.42, .43, .44), .4), K.material('crate_sink', (.82, .82, .81), .45)
    copper, lamp = K.material('crate_copper', (.50, .30, .18), .4, .8), K.material('crate_bulb', (1., .96, .88), .5, emit=16.)
    F = ground
    parts = [K.box('floor', (x0-.1, y0-.1, F-.08), (x1+.1, y1+.1, F), floor), K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), dim), K.box('wall_far', (x1, y0-.1, F), (x1+.1, y1+.1, h), wall),
             K.box('wall_back', (x0-.1, y0-.1, F), (x0, y1+.1, h), dim), K.box('wall_right', (x0, y0-.1, F), (x1, y0, h), wall), K.box('wall_left', (x0, y1, F), (x1, y1+.1, h), dim),
             K.box('door', (-.05, y1-.045, F+.004), (.80, y1-.0002, 1.12), door, .004, 1), K.box('door_pane', (.10, y1-.050, .45), (.65, y1-.0452, .98), K.material('crate_door_glass', (.05, .055, .06), .1), .002, 1),
             K.box('jamb', (.802, y1-.055, F+.004), (.880, y1-.0002, 1.20), door, .003, 1),
             K.move(K.revolve('heater', [(0, 0), (.250, 0), (.250, 1.45), (.235, 1.47), (0, 1.47)], tank, 40), (.74, -1.72, F+.0002)),
             K.move(K.revolve('heater_pipe', [(0, 0), (.011, 0), (.011, .60), (0, .60)], copper, 12), (.74, -1.72, F+1.4702))]
    # plastic sink on legs, against the right wall
    basin = K.box('sink', (-.35, y0+.02, F+.55), (.25, y0+.60, F+.90), plastic, .02, 2)
    K.cut(basin, K.box('hollow', (-.32, y0+.06, F+.58), (.22, y0+.57, F+1.), plastic, .02, 2)); parts.append(basin)
    parts += [K.box(f'sink_leg_{i}', (x, y, F+.0002), (x+.04, y+.04, F+.5498), plastic) for i, (x, y) in enumerate(((-.32, y0+.05), (.18, y0+.05), (-.32, y0+.53), (.18, y0+.53)))]
    parts += [K.box('lamp_0', (-.30, -.60, h-.03), (.10, -.30, h-.0004), lamp), K.box('lamp_1', (.20, .55, h-.03), (.45, .75, h-.0004), lamp), K.box('lamp_2', (-.9, -1.9, h-.03), (-.6, -1.6, h-.0004), lamp)]
    return parts


def _label(path, base, bands, w=256, h=256):
    """Plain coloured wrapping with bands: (top, bottom, left, right as shares, colour)."""
    im = Image.new('RGB', (w, h), base)
    d = ImageDraw.Draw(im)
    for a, b, c, e, rgb in bands:
        d.rectangle([c*w, a*h, e*w, b*h], fill=rgb)
    im.filter(ImageFilter.GaussianBlur(.7)).save(path)
    return path


def _wrap_uv(ob, h):
    """Round the upright axis once, from foot to top."""
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        a = [np.arctan2(ob.data.vertices[ob.data.loops[i].vertex_index].co.y,
                        ob.data.vertices[ob.data.loops[i].vertex_index].co.x)/(2*pi) % 1 for i in f.loop_indices]
        if max(a)-min(a) > .5:
            a = [q+1 if q < .5 else q for q in a]
        for i, q in zip(f.loop_indices, a):
            uv[i].uv = q, ob.data.vertices[ob.data.loops[i].vertex_index].co.z/h
    return ob


@K.model
def crate_round_tin(kind='salt', r=.0420, height=.134):
    """Round carton or tube with a printed wrapping: salt (dark blue), shaker (white), black, folex (white bottle), jar (white with a violet lid)."""
    base, bands, top = dict(salt=((22, 24, 48), [(.30, .52, .10, .22, (210, 190, 90)), (.58, .68, .04, .30, (220, 220, 225)), (.30, .52, .60, .72, (210, 190, 90)), (.58, .68, .54, .80, (220, 220, 225))], (.55, .55, .57)),
                            shaker=((224, 224, 224), [(.35, .55, .10, .20, (60, 80, 50)), (.60, .80, .16, .24, (110, 120, 60)), (.35, .62, .62, .74, (60, 60, 60))], (.88, .88, .88)),
                            black=((20, 20, 20), [(.35, .55, .1, .25, (110, 110, 80)), (.35, .55, .6, .75, (110, 110, 80))], (.60, .60, .60)),
                            folex=((222, 222, 222), [(.12, .26, .05, .40, (44, 34, 90)), (.12, .26, .55, .90, (44, 34, 90)), (.32, .60, .10, .34, (120, 120, 130)), (.32, .60, .60, .84, (120, 120, 130))], (.86, .86, .86)),
                            jar=((226, 226, 226), [(.55, .60, .1, .3, (70, 70, 70)), (.55, .60, .6, .8, (70, 70, 70))], (.14, .08, .30)))[kind]
    wrap = K.material(f'crate_tin_{kind}', rough=.4, image=_label(K.TEX/f'crate_tin_{kind}.png', base, bands)); cap = K.material(f'crate_tin_top_{kind}', top, .35)
    n = max(4, int(np.ceil(height/.006)))
    if kind == 'folex':
        side = [(r, height*.80*i/n) for i in range(n+1)]+[(r*.80, height*.86), (r*.36, height*.90), (r*.36, height), (0, height)]
    else:
        side = [(r, height*i/n) for i in range(n+1)]+[(r-.002, height+.001), (0, height+.001)]
    ob = _wrap_uv(K.revolve('tin', [(0, 0)]+side, wrap, 48), height)
    K.paint(ob, cap, lambda c, q: c.z > height*(.90 if kind == 'folex' else .74 if kind == 'jar' else .999))
    return [ob]


@K.model
def vinegar(r=.0345, height=.190):
    """Bottle of brown vinegar with a yellow label and a black cap."""
    glass, label = K.material('vinegar', (.42, .17, .03), .08, clear=.0), K.material('crate_vinegar_label', (.72, .55, .10), .5)
    cap = K.material('crate_black_cap', (.02, .02, .02), .4)
    side = [(r, z) for z in np.linspace(.002, height*.62, 22)]+[(r*.93, height*.70), (r*.70, height*.79), (r*.42, height*.86), (r*.42, height*.875)]
    b = K.revolve('vinegar', [(0, 0), (r-.002, 0)]+[(float(a), float(z)) for a, z in side]+[(0, height*.875)], glass, 40)
    K.paint(b, label, lambda c, q: .12*height < c.z < .52*height and abs(q.z) < .2 and int((np.arctan2(c.y, c.x)/(2*pi) % 1)*8) in (1, 2, 5, 6))
    c = K.revolve('vinegar_cap', [(0, height*.8752), (r*.50, height*.8752), (r*.50, height-.001), (r*.46, height), (0, height)], cap, 32)
    return [b, c]


def _slats(path):
    im = Image.new('RGB', (1024, 256), (52, 36, 24))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(4)
    for i in range(36):
        x, t = i*1024/36, r.integers(-14, 14)
        d.rectangle([x+3, 0, x+23, 256], fill=(170+t, 122+t, 74+t))
    for y in (18, 128, 238):
        d.line([(0, y), (1024, y)], fill=(74, 50, 32), width=5)
    im.save(path)
    return path


@K.model
def bottle_basket(top=(.310, .225), foot=(.255, .165), height=.127, wall=.005):
    """Tapered basket of flat bamboo slats with a wire rim; in it, as one piece with it: a red jar, a syrup bottle with a yellow cap, a bottle with a white cap, a brown cup. x along its long side."""
    slat, wire = K.material('crate_slats', rough=.7, image=_slats(K.TEX/'crate_slats.png')), K.material('crate_rim_wire', (.40, .38, .36), .35, .7)
    ring = lambda a, b, z: [(x, y, z) for x, y in K.rounded_rect((-a/2, -b/2), (a/2, b/2), .010, 3)]
    o, i = K.loft('basket', [ring(*foot, 0), ring(*top, height)], slat), None
    f, t = wall/height, 2*wall
    q = lambda z: [foot[k]+(top[k]-foot[k])*z/height-t for k in (0, 1)]
    i = K.loft('hollow', [ring(*q(wall), wall), ring(*q(height+.02), height+.02)], slat)
    K.cut(o, i); K.box_uv(o, .30)
    rim = K.loft('rim', [ring(top[0]+.006, top[1]+.006, height+z) for z in (-.004, .0025)], wire)
    K.cut(rim, K.loft('rim_in', [ring(top[0]-t-.001, top[1]-t-.001, height+z) for z in (-.02, .02)], wire))
    red, lid = K.material('crate_red_pack', (.55, .04, .04), .3), K.material('crate_red_lid', (.72, .06, .05), .4)
    amber, yellow, white, brown = K.material('crate_syrup', (.26, .08, .03), .12), K.material('crate_yellow_cap', (.85, .62, .02), .4), K.material('crate_white_cap', (.86, .86, .86), .4), K.material('crate_brown_cup', (.14, .07, .04), .15)
    orange = K.material('crate_orange_label', (.80, .20, .05), .5)
    z = wall+.0002
    jar = K.revolve('jar', [(0, 0), (.036, 0), (.040, .004), (.040, .095), (.034, .110), (0, .110)], red, 32); jar_lid = K.revolve('jar_lid', [(0, .1102), (.041, .1102), (.041, .130), (.038, .133), (0, .133)], lid, 32)
    syrup = K.revolve('syrup', [(0, 0), (.036, 0), (.038, .004), (.038, .10), (.030, .135), (.014, .155), (.014, .162), (0, .162)], amber, 32); K.paint(syrup, orange, lambda c, n: .02 < c.z < .08 and abs(n.z) < .3 and c.x < 0)
    cap = K.revolve('syrup_cap', [(0, .1622), (.018, .1622), (.018, .180), (.016, .182), (0, .182)], yellow, 24)
    small = K.revolve('sauce', [(0, 0), (.026, 0), (.028, .003), (.028, .085), (.013, .112), (.013, .118), (0, .118)], amber, 28); small_cap = K.revolve('sauce_cap', [(0, .1182), (.016, .1182), (.016, .136), (0, .136)], white, 24)
    cup = K.revolve('cup', [(0, 0), (.028, 0), (.040, .075), (.037, .075), (.0255, .004), (0, .004)], brown, 32)
    return [o, rim]+[K.move(b, (x, y, z)) for b, x, y in ((jar, -.070, .020), (jar_lid, -.070, .020), (syrup, .015, .028), (cap, .015, .028), (small, .088, .010), (small_cap, .088, .010), (cup, .020, -.034))]


@K.model
def print_box(size=(.095, .045, .130), rgb=(196, 24, 92), kind='sweet'):
    """Shut carton with a print: sweet (pink), powder (orange with rings), filter (orange and white), blue."""
    x, y, z = size
    bands = dict(sweet=[(.30, .44, .15, .85, (235, 235, 240)), (.55, .75, .30, .70, (60, 60, 140)), (.82, .90, .1, .5, (235, 235, 235))], powder=[(0, .16, 0, 1, (60, 40, 120)), (.34, .66, .15, .85, (240, 200, 40)), (.42, .58, .22, .78, (30, 50, 130))],
                 filter=[(0, .10, 0, 1, (120, 70, 30)), (.25, .40, .15, .85, (240, 230, 220)), (.5, .95, .3, .7, (50, 40, 30))], blue=[(0, .14, 0, 1, (30, 20, 50)), (.35, .75, .2, .5, (235, 235, 240))])[kind]
    m = K.material(f'crate_box_{kind}', rough=.45, image=_label(K.TEX/f'crate_box_{kind}.png', rgb, bands))
    b = K.box('carton', (-x/2, -y/2, 0), (x/2, y/2, z), m, .0012, 1)
    uv = (b.data.uv_layers.get('UVMap') or b.data.uv_layers.new(name='UVMap')).data
    for f in b.data.polygons:
        k = max(range(3), key=lambda i: abs(f.normal[i]))
        for li in f.loop_indices:
            p = b.data.vertices[b.data.loops[li].vertex_index].co
            uv[li].uv = ((p.y/y if k == 0 else p.x/x)+.5, p.z/z if k < 2 else .02)
    return [b]


@K.model
def toy_knife(rgb=(.16, .55, .05), thick=.0100):
    """Plastic knife for children, 18 cm: a ball at the end of its handle, a slightly bent handle, a flat blade. x from the ball to the tip, the ball's middle at the origin, lying on its side."""
    m = K.material('crate_knife_'+'_'.join(f'{100*c:.0f}' for c in rgb), rgb, .35)
    bend = lambda x: float(np.interp(x, (0, .027, .056, .087, .111, .137, .175), (0, .0036, .0058, .0060, .0035, 0, 0)))
    wide = lambda x: float(np.interp(x, (.007, .012, .027, .045, .056, .090, .104, .116, .137, .155, .166, .173, .176), (.0110, .0085, .0095, .0115, .0122, .0124, .0145, .0190, .0205, .0175, .0130, .0070, .0025)))
    high = lambda x: float(np.interp(x, (.007, .012, .090, .110, .170, .176), (.0110, thick, thick, .0040, .0028, .0020)))
    loops, r = [], .0076
    ball = [(-r*cos(a), 2*r*sin(a), 2*r*sin(a)) for a in np.linspace(.35, 2.35, 8)]
    body = [(x, wide(x), high(x)) for x in np.concatenate([np.arange(.0090, .172, .0045), [.1725, .1755]])]
    for x, w, h in ball+body:
        ring = K.oval(0, 0, w/2, h/2, h/2, 2. if x < .009 else 3.2, 16)
        z0 = r if x < .006 else float(np.interp(x, (.006, .014), (r, h/2)))
        loops.append([(x, bend(x)+a, z0+b) for a, b in ring])
    return [K.loft('knife', loops, m)]


@K.model
def dark_pot_holder(size=.163, thick=.0085):
    """Dark blue quilted pot holder, stiff here, with its loop at one corner (-x, -y)."""
    im = Image.new('RGB', (512, 512), (13, 14, 26)); d = ImageDraw.Draw(im)
    for i in range(-8, 17):
        d.line([(i*64, 0), (i*64+512, 512)], fill=(8, 9, 18), width=5); d.line([(i*64, 512), (i*64+512, 0)], fill=(8, 9, 18), width=5)
    im.filter(ImageFilter.GaussianBlur(1.5)).save(K.TEX/'crate_quilt.png')
    m, a = K.material('crate_quilt', rough=.95, image=K.TEX/'crate_quilt.png'), size/2
    b = K.extrude('holder', K.rounded_rect((-a, -a), (a, a), .022, 6), 0, thick, m, .0022, 2)
    K.fit_uv(b, (-a, -a), (a, a))
    loop = K.extrude('loop', K.rounded_rect((-.017, -.007), (.017, .007), .006, 4), .0008, thick-.0008, K.material('crate_quilt_edge', (.03, .03, .05), .95), .001, 1)
    return [K.join(b, K.move(loop, (-a-.004, -a-.004, 0), (0, 0, 45)))]
