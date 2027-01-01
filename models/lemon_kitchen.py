"""The light breakfast room of DROID's TRI recordings of 23 October 2023 (52ca9b6a, 17h): a table under a cloth with lemons, light chairs with a lattice in their backs. The room is in the arm's x and y, z = 0 is
where the arm stands; table and chairs have their own frames."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K

TOP, FLOOR = -.0310, -.8000                              # the cloth on the table, the floor
EDGE, TURN = (-.001, -.443), 38.4                        # corner of the table near the arm, and the way its long side runs


def _plaid(path, n=512):
    """Dark plaid: brown and green bands both ways, thin light lines."""
    from PIL import Image
    rng = np.random.default_rng(3)
    t = np.linspace(0, 1, n, endpoint=False)
    def bands(colours, edges):
        c = np.zeros((n, 3))
        for a, b, q in zip(edges[:-1], edges[1:], colours):
            c[(t >= a) & (t < b)] = q
        return c
    e = [0, .22, .40, .62, .80, 1]
    a = bands([(70, 58, 30), (32, 42, 36), (84, 68, 38), (52, 34, 26), (40, 48, 36)], e)
    im = .5*(a[:, None]+a[None])
    for q in (.11, .51, .90):
        k = int(q*n)
        im[k:k+3] = im[k:k+3]*.5+np.array([128, 118, 92])*.5
        im[:, k:k+3] = im[:, k:k+3]*.5+np.array([128, 118, 92])*.5
    weave = 1+.10*np.sin(np.arange(n)*pi/2)[:, None]*np.sin(np.arange(n)*pi/2)[None]
    im = im*weave[..., None]*(1+.06*rng.standard_normal((n, n, 1)))
    Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(path, quality=90)
    return path


def _strip(name, path, half, mat, up):
    """A flat lath of section 2*half through the points."""
    a, b = half
    return K.sweep(name, path, [(-a, -b), (a, -b), (a, b), (-a, b)], mat, up)


@K.model
def lattice_chair(gripped=-.081):
    """Light wooden dining chair. x is the way one sits, y to the left; x = 0 is the back of the top rail's ends, z = 0 the floor. The top rail bows back by 5 cm; it has points every
    3.5 mm where the jaws take it (y = gripped)."""
    wood, dark = K.material('beech_light', (.80, .60, .33), .4), K.material('beech_shade', (.70, .49, .25), .5)
    seat = K.material('seat_plaid', (1, 1, 1), .95, image=_plaid(K.TEX/'counter_seat_plaid.jpg'))
    f = -FLOOR
    Z, X = zip(*[(.055-f+.745, .055), (-.585, .088), (-.47, .092), (-.32, .088), (-.20, .080), (-.03, .060), (.098, .028), (.1745, .000)])
    back = lambda z: float(np.interp(z, Z, X))
    bow = lambda y: -.050*(1-(y/.2175)**2)
    # the top rail: slices along y, each a leaning slab with a round top
    ys = np.unique(np.r_[np.linspace(-.2175, .2175, 25), np.arange(gripped-.028, gripped+.0281, .0035)].round(5))
    ys = [y for i, y in enumerate(ys) if i == 0 or y-ys[i-1] > .002]
    t, lean, top, low = .0125, .36, .1745, .0985
    side = [low, .114, .130, .1400, .1440, .1475, .1510, .1545, .1580, .1615, .1650]
    arch = [(t*cos(a), .1650+(top-.1650)*sin(a)) for a in np.linspace(0, pi, 9)[1:-1]]
    ring = [(t, z) for z in side]+arch+[(-t, z) for z in side[::-1]]
    loops = []
    for y in ys:
        q = 1-.10*(abs(y)/.2175)**6                      # the ends are a little lower
        loops.append([(x+t+bow(y)+lean*(top-z), y, f+low+(z-low)*q) for x, z in ring])
    parts = [K.loft('chair', loops, wood)]
    for s in (-1, 1):                                    # the back legs, up to the rail
        path = [(z, back(z)) for z in (-f, -.70, -.585, -.47, -.40, -.32, -.20, -.115, -.03, .035, .102)]
        w = lambda z: s*np.interp(z, [-f, -.35, .10], [.172, .180, .200])
        loops = [[(x+a, w(z)+b, z+f) for a, b in ((.002, -.013), (.042, -.013), (.042, .013), (.002, .013))] for z, x in path]
        parts.append(K.loft('post', loops, wood))
    for i in range(5):
        y = (i-2)*.0533
        loops = [[(back(z)+bow(y)*.92+.013+a, y+b, z+f) for a, b in ((0, -.0115), (.006, -.0115), (.006, .0115),
                   (0, .0115))] for z in np.linspace(-.350, .101, 9)]
        parts.append(K.loft('upright', loops, wood))
    for i in range(7):
        z = .060-.0494*(i+1)+.0247
        half = np.interp(z, [-.35, .10], [.170, .190])
        loops = [[(back(z)+bow(y)*.92+.0066+a, y, z+f+b) for a, b in ((0, -.010), (.006, -.010), (.006, .010), (0, .010))] for y in np.linspace(-half,
                half, 13)]
        parts.append(K.loft('lath', loops, dark if i % 2 else wood))
    for z, h in ((-.352, .018),):
        loops = [[(back(z)+bow(y)*.92+.004+a, y, z+f+b) for a, b in ((0, -h), (.020, -h), (.020, h), (0, h))] for y in np.linspace(-.170, .170, 13)]
        parts.append(K.loft('foot_rail', loops, wood))
    out = K.smooth([(.092, -.168), (.092, .168), (.27, .212), (.42, .232), (.462, .200), (.478, 0), (.462, -.200), (.42, -.232), (.27, -.212)],
                   5, closed=True)
    if sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(out, out[1:]+out[:1])) < 0:
        out = out[::-1]
    cushion = K.extrude('seat', out, f-.386, f-.345, seat, .013, 4)
    K.box_uv(cushion, .34)
    parts.append(cushion)
    for s in (-1, 1):
        parts.append(K.box('leg', (.395, s*.188-.019, 0), (.433, s*.188+.019, f-.4265), wood, .003, 2))
        parts.append(_strip('apron', [(.128, s*.172, f-.4065), (.440, s*.200, f-.4065)], (.0195, .011), wood, (0, 0, 1)))
    parts.append(K.box('front', (.418, -.180, f-.426), (.440, .180, f-.387), wood, .002, 2))
    parts.append(K.box('rear', (.100, -.160, f-.426), (.120, .160, f-.387), wood, .002, 2))
    return parts


def _lemons(path, n=1536):
    """Pale blue cloth with lemons, halved lemons and leaves, as painted. Repeats every .60 m."""
    from PIL import Image, ImageDraw, ImageFilter
    rng = np.random.default_rng(11)
    S = n/.60
    im = Image.new('RGB', (n, n), (158, 184, 190))
    wash = np.asarray(Image.fromarray((rng.random((12, 12, 3))*255).astype(np.uint8)).resize((n, n), Image.BICUBIC), float)-128
    im = Image.fromarray((np.asarray(im, float)+wash*.08).clip(0, 255).astype(np.uint8))

    def stamp(w, h, draw, at, turn):
        k = 2
        q = Image.new('RGBA', (int(w*S*k), int(h*S*k)), (0, 0, 0, 0))
        draw(ImageDraw.Draw(q), q.size)
        q = q.resize((q.size[0]//k, q.size[1]//k), Image.LANCZOS).rotate(turn, expand=True, resample=Image.BICUBIC)
        x, y = int(at[0]*S-q.size[0]/2), int(at[1]*S-q.size[1]/2)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                im.paste(q, (x+i*n, y+j*n), q)

    def pointed(a, W, H, p=1.):
        u = np.linspace(-1, 1, 40)
        y = (1-abs(u)**1.7)**p*a
        return [(W/2+W*.48*q, H/2-H*.48*r) for q, r in zip(u, y)]+[(W/2+W*.48*q, H/2+H*.48*r) for q, r in zip(u[::-1], y[::-1])]

    def leaf(tone):
        def f(d, s):
            W, H = s
            d.polygon(pointed(1., W, H), fill=(214, 226, 214, 255))
            d.polygon([(W/2+(x-W/2)*.94, H/2+(y-H/2)*.86) for x, y in pointed(1., W, H)], fill=tone)
            d.line([(W*.06, H/2), (W*.94, H/2)], fill=(52, 78, 62, 255), width=max(2, H//40))
            for u in np.linspace(.2, .8, 5):
                for e in (-1, 1):
                    d.line([(W*u, H/2), (W*(u+.10), H/2+e*H*.30)], fill=(58, 86, 68, 255), width=max(1, H//60))
        return f

    def whole(d, s):
        W, H = s
        d.polygon(pointed(1., W, H, .8), fill=(236, 232, 196, 255))
        d.polygon([(W/2+(x-W/2)*.96, H/2+(y-H/2)*.93) for x, y in pointed(1., W, H, .8)], fill=(226, 192, 62, 255))
        for a, tone in ((.62, (238, 214, 110, 255)), (.34, (240, 228, 172, 255)), (.12, (232, 204, 88, 255))):
            d.polygon([(W*.50+(x-W/2)*.84, H*.46+(y-H/2)*a) for x, y in pointed(1., W, H, .8)], fill=tone)

    def half(d, s):
        W, H = s
        d.ellipse((0, 0, W-1, H-1), fill=(236, 232, 196, 255))
        d.ellipse((W*.02, H*.02, W*.98, H*.98), fill=(226, 190, 58, 255))
        d.ellipse((W*.10, H*.10, W*.90, H*.90), fill=(238, 224, 150, 255))
        for i in range(8):
            a = 45*i
            p = [(W/2+W*.05*cos(radians(a+22)), H/2+H*.05*sin(radians(a+22)))]+[(W/2+W*.36*cos(radians(a+22+q)),
                  H/2+H*.36*sin(radians(a+22+q))) for q in np.linspace(-18, 18, 7)]
            d.polygon(p, fill=(236, 230, 190, 255))
        d.ellipse((W*.45, H*.45, W*.55, H*.55), fill=(224, 196, 80, 255))

    greens = [(84, 118, 88, 255), (104, 136, 98, 255), (74, 104, 86, 255), (120, 146, 104, 255)]
    spots = [(.07, .08), (.23, .05), (.40, .10), (.54, .04), (.13, .21), (.31, .20), (.49, .20), (.05, .33), (.22, .34),
             (.40, .32), (.55, .35), (.14, .46), (.31, .47), (.47, .46), (.03, .52), (.24, .57), (.40, .56)]
    for i, (x, y) in enumerate(spots):
        t0 = rng.uniform(0, 360)
        for j in range(5):
            a = t0+j*72+rng.uniform(-14, 14)
            r = rng.uniform(.052, .068)
            stamp(rng.uniform(.038, .056), rng.uniform(.018, .025), leaf(greens[rng.integers(4)]),
                  (x+r*cos(radians(a)), y+r*sin(radians(a))), -a+rng.uniform(-35, 35))
    for i, (x, y) in enumerate(spots):
        t0 = rng.uniform(0, 360)
        if i % 3 == 1:
            stamp(.078, .072, half, (x, y), t0)
        else:
            stamp(.094, .060, whole, (x, y), t0)
    im.filter(ImageFilter.GaussianBlur(1.0)).save(path, quality=88)
    return path


@K.model
def lemon_table(L=1.36, W=.82, hang=.275):
    """The table: x along its near side, y towards the chair that stands there (the table lies at y < 0), z = 0 its cloth. The cloth hangs down stiffly in shallow folds."""
    cloth, wood = K.material('cloth_lemons', (1, 1, 1), .85, image=_lemons(K.TEX/'counter_cloth_lemons.jpg')), K.material('table_leg', (.62, .45, .26), .5)
    top = K.box('cloth', (0, -W, -.030), (L, 0, 0), cloth, .008, 3)
    K.box_uv(top, .60)
    parts = [top]
    def skirt(name, a, b, out):
        a, b, out = np.array(a), np.array(b), np.array(out)
        m = 40
        wave = lambda i: .0045*sin(i*.9)+.003*sin(i*2.3+1)
        p = [a+(b-a)*i/m+out*(wave(i)-.0060) for i in range(m+1)]
        q = [v-out*.0030 for v in p]
        o = [tuple(v) for v in p]+[tuple(v) for v in q[::-1]]
        if sum(u[0]*v[1]-v[0]*u[1] for u, v in zip(o, o[1:]+o[:1])) < 0:
            o = o[::-1]
        s = K.extrude(name, o, -hang, -.0304, cloth)
        K.box_uv(s, .60)
        parts.append(s)
    e = .012
    skirt('near', (e, 0), (L-e, 0), (0, 1))
    skirt('far', (e, -W), (L-e, -W), (0, -1))
    skirt('end', (0, -W+e), (0, -e), (-1, 0))
    skirt('end2', (L, -W+e), (L, -e), (1, 0))
    for x in (.07, L-.07):
        for y in (-.07, -W+.07):
            parts.append(K.box('leg', (x-.03, y-.03, FLOOR-TOP), (x+.03, y+.03, -.0304), wood, .004, 2))
    return parts


def _speckle(path, base, spots, n=768, count=260, size=(5, 13), seed=5):
    """Small painted flowers on a plain cloth; repeats."""
    from PIL import Image, ImageDraw, ImageFilter
    r = np.random.default_rng(seed)
    im = Image.new('RGB', (n, n), base)
    d = ImageDraw.Draw(im)
    for _ in range(count):
        x, y, q, c = r.uniform(0, n), r.uniform(0, n), r.uniform(*size), spots[r.integers(len(spots))]
        for i in (-n, 0, n):
            for j in (-n, 0, n):
                for k in range(5):
                    a = 2*pi*k/5+q
                    d.ellipse((x+i+q*cos(a)-q*.62, y+j+q*sin(a)-q*.62, x+i+q*cos(a)+q*.62, y+j+q*sin(a)+q*.62), fill=c)
    im.filter(ImageFilter.GaussianBlur(1.2)).save(path, quality=90)
    return path


def _picture(path, kind):
    """A framed print: 'bird' (four birds on pale violet), 'flower' (pink lily on brown), 'grass' (yellow stalks on cream)."""
    from PIL import Image, ImageDraw, ImageFilter
    w, h = (420, 600) if kind != 'flower' else (400, 440)
    im = Image.new('RGB', (w, h), dict(bird=(176, 182, 208), flower=(104, 90, 66), grass=(234, 230, 214))[kind])
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(2)
    if kind == 'bird':
        for k, c in enumerate(((120, 130, 150), (178, 60, 50), (150, 120, 70), (70, 84, 120))):
            x, y = 210+(-1)**k*22, 95+k*135
            d.ellipse((x-60, y-24, x+34, y+30), fill=c)
            d.ellipse((x+14, y-42, x+58, y), fill=c)
            d.polygon([(x-50, y), (x-120, y+36), (x-104, y+48), (x-30, y+22)], fill=tuple(int(.7*q) for q in c))
            d.line((x-110, y+44, x+100, y+30), fill=(100, 90, 80), width=5)
    elif kind == 'flower':
        for k in range(6):
            a = k*pi/3+.3
            m = (200+95*cos(a), 220+95*sin(a))
            d.polygon([(200, 220), (m[0]-42*sin(a), m[1]+42*cos(a)), (200+165*cos(a), 220+165*sin(a)), (m[0]+42*sin(a), m[1]-42*cos(a))],
                      fill=(226, 170-8*k, 156))
        d.ellipse((175, 195, 225, 245), fill=(210, 120, 90))
    else:
        for k in range(46):
            x = r.uniform(110, 310)
            d.line((210+(x-210)*.6, 470, x, r.uniform(130, 330)), fill=(150, 140, 60), width=5)
            y = r.uniform(130, 360)
            d.ellipse((x-13, y-20, x+13, y+20), fill=(204, 178, 74))
    im.filter(ImageFilter.GaussianBlur(1.4)).save(path, quality=92)
    return path


def _lid_tape(path):
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (256, 128), (232, 200, 30))
    d = ImageDraw.Draw(im)
    for i in range(-1, 3):
        d.polygon([(i*128, 128), (i*128+64, 128), (i*128+128, 0), (i*128+64, 0)], fill=(26, 25, 24))
    im.save(path, quality=92)
    return path


@K.model
def lemon_room(tall=1.66):
    """Floor, walls, windows, doors and what stands behind the table. Inside, x runs along the table's long side and y towards the chair that is pulled; the room is turned by 40 degrees in the arm's frame."""
    wall, white = K.material('wall_grey', (.66, .64, .59), .85), K.material('trim_white', (.86, .86, .84), .45)
    cream = K.material('wall_cream', (.84, .81, .70), .8)
    sky, brass = K.material('window_light', (.96, .98, 1.), .3, emit=1.7), K.material('handle_brass', (.62, .58, .48), .35, .8)
    cloth = K.material('curtain_flowers', rough=.9,
                       image=_speckle(K.TEX/'counter_cafe_curtain.jpg', (226, 224, 226), [(150, 92, 96), (112, 118, 150), (172, 150, 120), (128, 128, 120)]))
    F, C = FLOOR, tall
    vinyl = K.material('floor_vinyl', rough=.42, image=_vinyl(K.TEX/'counter_vinyl.jpg'))
    x0, x1, y0, y1, far, bend = -1.22, 2.97, -2.03, 1.50, 5.2, 1.43
    floor = K.box('floor', (x0-.1, y0-.1, F-.02), (x1+2.4, far, F), vinyl)
    K.box_uv(floor, .61)
    parts = [floor, K.box('ceiling', (x0-.1, y0-.1, C), (x1+2.4, far, C+.02), cream)]
    parts.append(K.box('wall_windows', (x0-.1, y0-.06, F), (x1+2.4, y0, C-.0004), wall))
    parts.append(K.box('wall_arm', (x0-.06, y0+.0004, F), (x0, y1, C-.0004), wall))
    parts.append(K.box('wall_cream', (x0-.06, y1+.0004, F), (bend, y1+.10, C-.0004), cream))
    parts.append(K.box('wall_bend', (bend-.08, y1+.1004, F), (bend, far-.1, C-.0004), cream))
    parts.append(K.box('wall_last', (bend-.08, far-.0996, F), (x1+2.4, far, C-.0004), white))
    # the wall with the two openings, in pieces
    top = 1.17
    lau, way = (.87, 1.49), (-.18, .56)
    for a, b in ((y0+.0004, way[0]), (way[1], lau[0]), (lau[1], far-.1)):
        parts.append(K.box('wall_doors', (x1, a, F), (x1+.10, b, C-.0004), wall))
    for a, b in (lau, way):
        parts.append(K.box('lintel', (x1, a+.0004, top), (x1+.10, b-.0004, C-.0004), wall))
        for p in ((a-.085, F, a, top+.085), (b, F, b+.085, top+.085), (a+.0004, top, b-.0004, top+.085)):
            parts.append(K.box('casing', (x1-.018, p[0], p[1]+.0002), (x1-.0004, p[2], p[3]), white, .003, 2))
    parts.append(K.box('bright_room', (x1+1.8, way[0]-1.2, F+.0002), (x1+1.82, way[1]+.30, C-.0004), K.material('sunlit', (.95, .96, .97), .8, emit=.75)))
    parts.append(K.box('laundry_back', (x1+1.55, way[1]+.3004, F+.0002), (x1+1.57, far-.1004, C-.0004),
                       K.material('sunlit_wall', (.88, .90, .94), .8, emit=.25)))
    drum, steel = K.material('drum_dark', (.05, .06, .09), .2), K.material('machine_white', (.86, .88, .92), .3)
    for y in (1.10, 1.78):
        parts.append(K.box('washer', (x1+.75, y, F+.01), (x1+1.40, y+.66, F+.95), steel, .02, 3))
        parts.append(K.move(K.revolve('drum', [(0, 0), (.21, 0), (.23, .012), (.19, .030), (0, .030)], drum, 40), (x1+.7496, y+.33, F+.50), (0, -90, 0)))
    # white door left of the windows
    d = (2.075, 2.815)
    for p in ((d[0]-.07, F, d[0], top+.09), (d[1], F, d[1]+.07, top+.09), (d[0]+.0004, top, d[1]-.0004, top+.09)):
        parts.append(K.box('casing', (p[0], y0+.0004, p[1]+.0002), (p[2], y0+.022, p[3]), white, .003, 2))
    leaf = K.box('leaf', (d[0]+.002, y0+.0004, F+.006), (d[1]-.002, y0+.012, top-.002), white)
    parts.append(leaf)
    for a, b, lo, hi in ((.10, .34, .95, 1.80), (.40, .64, .95, 1.80), (.10, .34, .15, .80), (.40, .64, .15, .80)):
        parts.append(K.box('panel', (d[0]+a, y0+.0122, F+lo), (d[0]+b, y0+.018, F+hi), white, .004, 2))
    parts.append(K.box('lock', (d[0]+.027, y0+.0124, .17), (d[0]+.083, y0+.034, .32), brass, .010, 3))

    def wavy(name, a, b, lo, hi, y, mat, amp=.012, lines=9):
        m = 54
        f = lambda i: amp*(sin(i/m*2*pi*lines)+.35*sin(i/m*2*pi*lines*1.7+1))
        o = [(a+(b-a)*i/m, y+f(i)) for i in range(m+1)]+[(a+(b-a)*i/m, y+f(i)-.002) for i in range(m, -1, -1)]
        area = sum(p[0]*q[1]-q[0]*p[1] for p, q in zip(o, o[1:]+o[:1]))
        c = K.extrude(name, o if area > 0 else o[::-1], lo, hi, mat)
        return K.box_uv(c, .42)

    def window(a, b, sill, turned=False):
        """On the wall y = 0, seen from y > 0."""
        q = [K.box('glass', (a, .0004, sill), (b, .006, C-.16), sky),
             K.box('sill', (a-.10, .0004, sill-.032), (b+.10, .070, sill-.0004), white, .004, 2),
             K.box('apron', (a-.08, .0004, sill-.115), (b+.08, .016, sill-.0324), white, .003, 2)]
        q += [K.box('side', (a-.085, .0004, sill), (a-.0004, .022, C-.08), white, .003, 2),
              K.box('side', (b+.0004, .0004, sill), (b+.085, .022, C-.08), white, .003, 2),
              K.box('bar', (a+.0004, .0062, sill+.62), (b-.0004, .020, sill+.655), white, .003, 2)]
        q.append(wavy('cafe', a-.03, b+.03, sill-.17, sill+.58, .100, cloth))
        q.append(wavy('valance', a-.05, b+.05, C-.36, C-.05, .055, cloth, .010, 7))
        q.append(K.box('rod', (a-.07, .094, sill+.5804), (b+.07, .106, sill+.592), white, .002, 2))
        return [K.move(o, *((x0, 0, 0), (0, 0, -90)) if turned else ((0, y0, 0),)) for o in q]
    parts += window(.89, 1.70, .345)+window(-.55, .20, .345)
    parts += window(.42, 1.52, .20, True)
    frame, dark = K.material('frame_cream', (.70, .64, .50), .5), K.material('frame_brown', (.40, .35, .26), .55)
    def picture(name, a, b, lo, hi, mat, kind):
        """On the wall with the windows."""
        im = K.box('print', (a+.03, y0+.0124, lo+.03), (b-.03, y0+.0150, hi-.03),
                   K.material('print_'+kind, rough=.5, image=_picture(K.TEX/f'counter_print_{kind}.jpg', kind)))
        K.fit_uv(im, (a+.03, lo+.03), (b-.03, hi-.03), (0, 2), flip=True)
        return [K.box(name, (a, y0+.0004, lo), (b, y0+.012, hi), mat, .003, 2), im]
    parts += picture('frame', .350, .665, .625, 1.055, frame, 'grass')+picture('frame', .355, .660, .145, .475, dark, 'flower')
    birds = [K.box('frame', (x1-.022, -1.05, .37), (x1-.0004, -.59, 1.06), frame, .004, 2), K.box('print',
                   (x1-.0250, -1.01, .41), (x1-.0224, -.63, 1.02),
                   K.material('print_bird', rough=.5, image=_picture(K.TEX/'counter_print_bird.jpg', 'bird')))]
    K.fit_uv(birds[1], (-1.01, .41), (-.63, 1.02), (1, 2), flip=False)
    parts += birds
    for i, (x, z) in enumerate(((.62, .54), (.89, .71))):
        parts.append(K.box('card', (x, y1-.004, z), (x+.14, y1-.0004, z+.19), K.material('card_cream', (.88, .84, .72), .7)))
        parts.append(K.box('fruit', (x+.035, y1-.0062, z+.045), (x+.105, y1-.0042, z+.12),
                           K.material(f'fruit_{i}', (.52, .30, .20) if i else (.55, .48, .36), .7)))
    # the dark mat, the striped one before the door, the small white table with the oven
    parts.append(K.box('mat', (1.135, -.50, F+.0002), (2.45, .217, F+.004), K.material('mat_navy', (.13, .15, .21), .7)))
    parts.append(K.box('rug', (2.20, -1.98, F+.0002), (2.85, -1.50, F+.006), K.material('rug_grey', (.45, .44, .42), .95)))
    parts.append(K.box('side_top', (1.62, 1.80, F+.74), (2.55, 2.45, F+.765), white, .004, 2))
    for x in (1.68, 2.49):
        for y in (1.86, 2.39):
            parts.append(K.box('side_leg', (x-.012, y-.012, F+.0002), (x+.012, y+.012, F+.7396), brass))
    parts.append(K.box('oven', (1.72, 1.95, F+.7654), (2.16, 2.35, F+1.00), K.material('oven_grey', (.58, .57, .56), .35, .5), .006, 2))
    parts.append(K.box('oven_door', (1.75, 1.944, F+.79), (2.05, 1.9496, F+.97), drum))
    tape = K.box('tape', (2.02, 0, .085), (2.96, .003, .135), K.material('tape_stripes', rough=.5, image=_lid_tape(K.TEX/'counter_barrier.jpg')))
    K.box_uv(tape, .20)
    parts.append(K.move(tape, (0, -1.77, 0)))
    for x, y in ((.9, .4), (1.9, -.6)):
        parts.append(K.box('lamp', (x-.5, y-.35, C-.05), (x+.5, y+.35, C-.0004), K.material('tube', (1., .985, .95), .5, emit=7.), .008, 2))
    return [K.move(p, rot=(0, 0, 40)) for p in parts]


def _vinyl(path, n=512):
    """Four pale vinyl tiles of 30 cm with hair-thin joints."""
    from PIL import Image, ImageFilter
    r = np.random.default_rng(8)
    noise = np.asarray(Image.fromarray((r.random((40, 40))*255).astype(np.uint8)).resize((n, n), Image.BICUBIC), float)/255-.5
    im = np.array([196, 193, 186.])*(1+.05*noise[..., None])
    for i in range(2):
        for j in range(2):
            im[i*n//2:(i+1)*n//2, j*n//2:(j+1)*n//2] *= 1-.012*((i*2+j*3) % 4)
    for k in (0, n//2):
        im[k:k+2], im[:, k:k+2] = (160, 157, 150), (160, 157, 150)
    Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(path, quality=92)
    return path


@K.model
def lemon_things():
    """What lies on the table with the lemon cloth: z = 0 is the cloth, x and y the arm's. Nothing of it moves."""
    M = K.material
    black, white, green = M('things_black', (.045, .045, .05), .5), M('board_white', (.86, .87, .90), .3), M('bin_green', (.42, .58, .47), .3)
    at = dict(laptop=(.997, .138, 36), board=(.198, -.463, 41), dock=(.236, -.505, 41), keys=(.560, -.170, -12),
              cup=(.422, -.325, 0), bowl=(.700, -.375, 0), pail=(.955, -.215, 62), tumbler=(.450, -.905, 0),
              bottle=(1.10, -.72, 0),
              squeegee=(.610, -.660, 115), cloth=(.470, -.500, 20), book=(1.23, -.40, 30), pouch=(1.25, -.39, 20), wrapper=(1.02, -.02, -20))
    parts = []

    def lay(name, obs):
        x, y, turn = at[name]
        parts.extend(K.move(o, (x, y, 0), (0, 0, turn)) for o in obs)
    lap = K.box('laptop', (-.177, -.1245, .0002), (.177, .1245, .0145), M('laptop_blue', (.30, .34, .46), .35, .6), .007, 3)
    logo = K.revolve('logo', [(0, .0147), (.015, .0147), (.015, .0152), (0, .0152)], M('logo_dark', (.10, .11, .15), .2, .8), 20)
    lay('laptop', (lap, logo))
    board = K.box('board', (-.150, -.106, .0002), (.150, .106, .0070), white, .002, 2)
    dock = [K.box('dock', (-.055, -.030, .0072), (.055, .030, .016), black, .004, 2)]+[K.box('dock_arm',
                  (s*.040-.012, -.018, .0162), (s*.040+.012, .018, .050), black, .005, 2) for s in (-1, 1)]
    lay('board', [board])
    lay('dock', dock)
    # hex keys in their yellow clip
    keys = [K.box('clip', (-.048, -.020, .0002), (.012, .020, .024), M('clip_yellow', (.86, .82, .06), .5), .003, 2)]
    for i in range(4):
        L = .085+.018*i
        keys.append(_strip(f'key_{i}', [(.0122, -.014+.009*i, .012), (.0122+L, -.014+.009*i, .012)], (.0024, .0024), black, (0, 0, 1)))
        keys.append(_strip(f'hook_{i}',
                           [(-.0482, -.014+.009*i, .012), (-.066-.004*i, -.014+.009*i, .012), (-.072-.004*i, -.016+.009*i-.012, .012)],
                           (.0024, .0020), black, (0, 0, 1)))
    lay('keys', keys)
    cup = K.revolve('cup', [(0, .0002), (.024, .0002), (.031, .036), (.0290, .036), (.0222, .003), (0, .003)], M('cup_magenta', (.75, .06, .60), .4), 40)
    lay('cup', [cup])
    # the bowl with its painted sprigs
    glaze, ink = M('bowl_glaze', (.90, .89, .86), .15), M('bowl_ink', (.16, .17, .22), .4)
    prof = [(0, .0002), (.060, .0002), (.064, .006), (.105, .026), (.140, .050), (.160, .076), (.1575, .079), (.1545, .078),
            (.135, .054), (.100, .031), (.060, .013), (0, .010)]
    bowl = K.revolve('bowl', prof, glaze, 72)
    K.paint(bowl, ink, lambda c, n: .1535 < np.hypot(c.x, c.y) < .1572 and c.z > .0765)
    bits = [bowl]
    r = np.random.default_rng(4)
    for k in range(6):
        a = 2*pi*k/6+.4
        for j in range(9):
            q, w = .118+.022*r.uniform(-1, 1), a+.17*r.uniform(-1, 1)
            z = float(np.interp(q, [.100, .135, .1545], [.031, .054, .078]))
            leaf = K.revolve('sprig', [(0, -.0006), (.0062, -.0004), (.0062, .0004), (0, .0008)], ink, 7)
            bits.append(K.move(_tilted(leaf, q, z+.0010), rot=(0, 0, float(np.degrees(w)))))
    lay('bowl', bits)
    # the pail, shut, in one piece
    body = K.loft('bin', [[(x*q, y*q, z) for x, y in K.rounded_rect((-.098, -.076), (.098, .076), .045, 8)] for z, q in ((.0002, .97),
            (.004, 1.), (.10, 1.09), (.186, 1.20))], M('bin_white', (.84, .84, .80), .4))
    lid = K.loft('lid', [[(x*q, y*q, z+h*(1-(x/.13)**2)) for x, y in K.rounded_rect((-.122, -.096), (.122, .096), .055, 8)] for z, q, h in ((.1862, 1.0, 0),
            (.200, 1.01, 0), (.206, .95, .010), (.213, .72, .022), (.217, .36, .030), (.218, .04, .032))], green)
    sticker = K.box('sticker', (-.070, .0905, .070), (.070, .0925, .155), M('sticker', (.86, .84, .76), .5))
    a = np.linspace(0, pi, 26)
    hoop = K.sweep('hoop', [(.128*cos(t), .035+.075*sin(t), .165-.110*sin(t)) for t in a],
                   [(.004*cos(t), .0025*sin(t)) for t in np.linspace(0, 2*pi, 10, endpoint=False)], green, (0, 1, .5))
    lay('pail', (body, lid, sticker, hoop))
    # behind: tumbler, bottle, squeegee, green cloth, dark things
    tumbler = K.revolve('tumbler', [(0, .0002), (.031, .0002), (.042, .150), (.043, .165), (.040, .170), (0, .170)],
                        M('tumbler_dark', (.06, .06, .065), .25), 40)
    K.paint(tumbler, M('tumbler_steel', (.72, .73, .75), .25, .8), lambda c, n: c.z > .150 or c.z < .012)
    lay('tumbler', [tumbler])
    bottle = K.revolve('bottle',
                       [(0, .0002), (.030, .0002), (.031, .10), (.026, .135), (.013, .155), (.013, .172), (0, .172)],
                       M('bottle_clear', (.72, .72, .70), .15), 32)
    lay('bottle', [bottle])
    squeegee = [K.box('blade', (-.125, -.012, .0002), (.125, .012, .016), white, .002, 2),
                K.box('grip', (-.012, .0124, .002), (.012, .150, .022), M('grip_navy', (.10, .11, .18), .5), .006, 3)]
    lay('squeegee', squeegee)
    from models.wall_tap import heap
    cloth = heap('cloth',
                 [(.068*(1+.25*sin(3*t)+.1*cos(5*t))*cos(t), .052*(1+.2*cos(2*t))*sin(t)) for t in np.linspace(0, 2*pi, 40, endpoint=False)],
                 M('cloth_green', (.36, .62, .36), .9), lambda x, y, s: .012*s*(1+.6*sin(70*x+30*y)))
    lay('cloth', [cloth])
    lay('book', [K.box('book', (-.10, -.065, .0002), (.10, .065, .022), M('book_blue', (.12, .13, .30), .5), .003, 2)])
    lay('pouch', [K.box('pouch', (-.055, -.035, .0224), (.055, .035, .055), black, .014, 3)])
    lay('wrapper', [K.box('wrapper', (-.030, -.014, .0002), (.030, .014, .014), M('wrapper', (.70, .40, .48), .3), .005, 2)])
    return parts


def _tilted(ob, r, z):
    """Lay a small disk on the bowl's inner side at this radius."""
    return K.move(K.move(ob, rot=(0, -34, 0)), (r, 0, z))
