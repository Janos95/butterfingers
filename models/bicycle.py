"""The child’s bicycle and concrete yard in RekaDaily 5207447c, 838–895 s.
Dimensions in metres. All artwork drawn here from the recording.
"""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from models import kit as K


def rod(name, a, b, r, mat, n=12, rings=1):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b-a)/np.linalg.norm(b-a)
    up = (0, 0, 1) if abs(d[2]) < .9 else (1, 0, 0)
    return K.sweep(name, [tuple(a+(b-a)*t) for t in np.linspace(0, 1, rings+1)], K.circle(r, n), mat, up=up)


# the wheel: outer radius, half width, inner radius of the rim; axle; hub's end faces, fork plates' faces, all from the middle; the axle's end; where the nut's face is while it is loose; the nut
CYCLE = dict(tyre=.200, half=.024, rim=.1480, axle=.0100, hub=.0450, inner=.0460, outer=.0510, slot=.0106, end=.0680,
             face=.0540, high=.0100, flats=.0150, flange=.0110,
             up=.560, back=.050, tube=.0130, lean=20.)                                                                                                                       # axle above the ground, the fork's tubes behind it, their radius, their lean


def noise(rng, w, h, pitch):
    """Value noise on a grid with the given mean spacing in pixels."""
    a = rng.standard_normal((max(2, round(h/pitch)), max(2, round(w/pitch))), dtype=np.float32)
    return np.asarray(Image.fromarray(a).resize((w, h), Image.Resampling.BICUBIC))


def color(a):
    return Image.fromarray(np.clip(a, 0, 255).astype('uint8'))


def finish(name, im, rough, metal=0.):
    path = K.TEX/f'cycle_{name}.jpg'
    im.save(path, quality=94, subsampling=0)
    return K.material('cycle_'+name, rough=rough, metal=metal, image=path)


def lettering(im, words, rect, ink):
    # Heavy forward-leaning capitals on the sidewall and the pump barrel.
    font = ImageFont.truetype('Lato-BlackItalic.ttf', 128)
    mask = Image.new('L', (1800, 180))
    ImageDraw.Draw(mask).text((15, 0), words, font=font, fill=255, stroke_width=2)
    x, y, w, h = rect
    im.paste(ink, (x, y, x+w, y+h), mask.crop(mask.getbbox()).resize((w, h), Image.Resampling.LANCZOS))


def tyre_material():
    # Half the circumference. Along v the bead is at .045, sidewall .19 and crown .50.
    w, h = 3072, 640
    rng = np.random.default_rng(16)
    tile = Image.new('RGB', (w, 175), (32, 32, 33))
    pen = ImageDraw.Draw(tile)
    for y in (12, 24, 29, 149, 160):
        pen.line((0, y, w, y), (16, 16, 17), 3)
        pen.line((0, y+2, w, y+2), (60, 59, 55), 2)
    for x in range(0, w, 8):
        pen.line((x, 33, x-5, 143), (42, 42, 42), 2)
    ink, ochre = (232, 198, 76), (231, 159, 64)
    lettering(tile, 'NEW', (45, 62, 318, 65), ink)
    lettering(tile, 'PHOENIX', (375, 41, 1250, 88), ink)
    pen.polygon([(1645, 137), (1770, 47), (2140, 36), (2490, 41), (2820, 137), (2300, 90), (1950, 98)], ochre)
    pen.polygon([(1750, 135), (2020, 104), (2230, 96), (2480, 137)], ink)
    for i in range(16):
        x = 2520+32*i
        pen.polygon([(x, 41), (x+29-i, 41), (x+101-i, 139), (x+72, 139)], ochre)
        pen.line((x-22, 139, x+42, 41), ochre, 11-i//2)
    lettering(tile, '16 x 2.125', (1820, 151, 238, 17), (110, 102, 87))
    skin = Image.new('RGB', (w, h), (36, 36, 37))
    skin.paste(tile, (0, h-194))
    skin.paste(tile.transpose(Image.Transpose.ROTATE_180), (0, 19))
    y = np.arange(h)[:, None]
    dust = np.exp(-((y-320)/101)**4)
    grain = noise(rng, w, h, 1)
    shade = 3*noise(rng, w, h, 27)+2*noise(rng, w, h, 4)+5*grain
    a = np.array(skin, float)
    a += (dust*(37+11*noise(rng, w, h, 85)+5*grain)+shade)[:, :, None]*[1.04, 1., .93]
    a *= 1-(.13*np.maximum(0, grain-.65))[:, :, None]
    # Staggered hooked sipes beside a wandering centre groove. The original
    # contact surface stays intact. The worn lips pick up much more dust.
    relief = Image.new('L', (w, h))
    d = ImageDraw.Draw(relief)
    for x in range(-192, w+192, 192):
        for s in (-1, 1):
            u = x+(s+1)*48
            for path in [[(-18, 113), (23, 83), (36, 64), (45, 23), (53, 17), (59, 51), (78, 63), (121, 73), (62, 76), (25, 97)],
                         [(70, 110), (109, 84), (139, 85), (171, 109), (137, 100), (103, 110), (84, 129)]]:
                d.polygon([(u+p.x, 320+s*p.y) for p in K.smooth(path, 4, True)], 245)
        d.line([(x+j, 320+6*sin(pi*j/96)) for j in range(193)], 222, 8)
    m = np.asarray(relief.filter(ImageFilter.GaussianBlur(1.7)), float)/255
    edge = np.asarray(relief.filter(ImageFilter.GaussianBlur(5)), float)/255
    a *= (1-.74*m)[:, :, None]
    a += (102*(edge-m)+36*(np.roll(m, 3, 0)-m))[:, :, None]
    # Small chips in the two printed transfers.
    a[(a[:, :, 0] > 115) & (grain < -1.85)] *= .36
    return finish('tyre', color(a), .74)


def rim_material():
    """Rolled enamel, a worn braking track and rust blooms around the spoke holes."""
    rng = np.random.default_rng(57)
    w, h = 2048, 192
    y = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
    grain = noise(rng, w, h, 1)
    a = np.zeros((h, w, 3), 'f')+[17, 66, 214]
    a += (noise(rng, w, h, 52)*8+grain*5+noise(rng, w, h, 6)*4)[:, :, None]
    a += np.where((y > 24) & (y < 56), rng.normal(8, 8, (h, 1)), 0)[:, :, None]
    a += np.where(y == 54, 46, np.where(y < 7, -12, 0))[:, :, None]
    for i in range(20):
        x = (i+.5)*w/20
        r = np.hypot(np.arange(w)-x, (np.arange(h)[:, None]-96-11*(-1)**i)*.69)
        fleck = (r+2*grain < rng.uniform(6, 12))
        a[fleck] = (111, 59, 23)
        a[r < 6] = (41, 39, 40)
        a[r < 5] = (193, 187, 166)
        a[r < 2.8] = (30, 27, 25)
    return finish('rim', color(a), .27, .32)


def worn(name, base, rough, metal, chip, amount=1.55):
    """Cloudy finish with scattered oxide, nicks and scratches."""
    rng = np.random.default_rng(42)
    w = 256
    n = lambda p: noise(rng, w, w, p)
    grain = n(1)
    mottling = n(29)
    spots = (mottling*.62+n(7)*.5+n(3)*.32+.32*grain)
    alpha = np.clip((spots-amount)*3, 0, 1)[:, :, None]
    a = base*(1-alpha)+chip*alpha+(4*grain+3*n(3)+(2 if name == "enamel" else 6)*mottling)[:, :, None]
    im = color(a)
    d = ImageDraw.Draw(im)
    for _ in range(46):
        x, y = rng.integers(0, w, 2)
        d.line((x, y, x+rng.integers(-4, 6), y+rng.integers(-16, 17)), tuple(np.clip(np.array(base)+rng.integers(-40, 51), 0, 255)))
    return finish(name, im, rough, metal)


def enamel():
    return worn('enamel', (16, 61, 185), .28, .25, (147, 116, 93), 2.14)


def dress_fork(ob, x, d):
    """Open tubes. Rolled edges worn to bare metal, rust down inside each one."""
    K.box_uv(ob, .08)
    inside = worn('oxide', (100, 56, 32), .75, .38, (47, 27, 19), .22)
    edge = worn('bare', (164, 149, 136), .41, .65, (118, 61, 25), .72)
    # Work in the fork's coordinate system. The arm and slot geometry is unchanged.
    axis = d(1.)-d(0.)
    def radial(p):
        v = np.array(p)-d(-.022, np.sign(p.x)*x)
        return v-v.dot(axis)*axis
    K.paint(ob, inside, lambda p, n: p.z > .52 and np.linalg.norm(radial(p)) < .011)
    K.paint(ob, edge, lambda p, n: p.z > .565 and np.dot(n, axis) < -.98)
    return ob


def _cycle_wheel(parts, spokes=20, turn=0.):
    """Tyre, rim, spokes; axis z, middle at the origin."""
    m = CYCLE
    R, w, r = m['tyre'], m['half'], m['rim']
    rubber, blue = tyre_material(), rim_material()
    wire = K.material('cycle_wire', (.105, .097, .093), .32, .58)
    c, h = R-.0225, .0225
    ring = [(c+h*cos(a), w*sin(a)) for a in np.linspace(-2.45, 2.45, 19)]
    tyre = K.revolve('tyre', [(r+.0125, -.0100), *[(float(x), float(z)) for x, z in ring], (r+.0125, .0100)], rubber, 96)
    for uv in tyre.data.uv_layers.active.data:
        uv.uv.x = 2*uv.uv.x+.085
    rim = K.revolve('rim',
                    [(r, -.0085), (r+.0015, -.0110), (r+.0150, -.0125), (r+.0165, -.0115), (r+.0165, .0115), (r+.0150, .0125), (r+.0015, .0110), (r, .0085)],
                    blue, 96)
    # Put the UV seam of the cross section under the tyre.
    for loop in rim.data.loops:
        p = rim.data.vertices[loop.vertex_index].co
        uv = rim.data.uv_layers.active.data[loop.index]
        uv.uv.y = .5+(1 if p.z > 0 else -1)*(.16*min(1, abs(p.z)/.0085)+.33*(np.hypot(p.x, p.y)-r)/.0165)
    s = []
    for k in range(spokes):
        a, side = 2*pi*(k+.5)/spokes+turn, 1 if k % 2 else -1
        b = a+(1 if k % 4 < 2 else -1)*.55
        s.append(rod('spoke', (.0170*cos(b), .0170*sin(b), .0250*side), ((r+.001)*cos(a), (r+.001)*sin(a), .0030*side), .0011, wire, 6))
    parts += [tyre, rim, K.group('spokes', s)]
    return parts


def round_hub(hub):
    """Halve the angular step on the barrel and the two spoke flanges.
    Keep every old vertex. The largest sagitta is 21.5 mm × (1 − cos 5°).
    The shoulders, lockrings and seating faces at either end stay as built.
    """
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(hub.data)
    circumferences = [e for e in bm.edges if abs(e.verts[0].co.z) < .02851
                      and abs(e.verts[0].co.z-e.verts[1].co.z) < 1e-7]
    added = bmesh.ops.subdivide_edges(bm, edges=circumferences, cuts=1, use_grid_fill=True)
    for v in added['geom_inner']:
        if isinstance(v, bmesh.types.BMVert):
            v.co.x /= cos(pi/36)
            v.co.y /= cos(pi/36)
    bm.to_mesh(hub.data)
    bm.free()


@K.model
def cycle_wheel():
    """Front wheel of a child's bicycle, hub and axle in one piece with it. Axis z, middle at the origin; a gap between two spokes towards +x."""
    from math import sqrt
    from models.metric_thread import auto_sectors, tooth
    m = CYCLE
    H = m['hub']
    d_nom, pitch = m['axle'], .001
    r_pitch = d_nom/2 - 3*sqrt(3)*pitch/16
    root = r_pitch - .25*pitch
    black = worn('hub', (34, 33, 32), .32, .53, (132, 86, 58))
    steel = worn('axle_steel', (144, 124, 102), .38, .68, (88, 60, 38), 1.2)
    half = [(.0105, H), (.0105, H-.0050), (.0140, H-.0055), (.0150, H-.0110), (.0150, .0285), (.0215, .0275), (.0215, .0230), (.0130, .0215)]
    hub = K.revolve('hub', [(0, H), *half, *[(r, -z) for r, z in half[::-1]], (0, -H)], black, 36)
    round_hub(hub)
    E = m['end']
    n_sec = auto_sectors(d_nom/2, tol=14e-6)
    ax = K.revolve('axle', [(0, E), (root-.0004, E), (root, E-.0008), (root, -E+.0008), (root-.0004, -E), (0, -E)], steel, n_sec)
    K.box_uv(ax, .02)
    # The sawn ends are scarred across the grain of the thread.
    end = worn('end', (131, 119, 101), .45, .57, (81, 51, 33), .6)
    K.paint(ax, end, lambda p, n: abs(n.z) > .98)
    uv = ax.data.uv_layers.active.data
    for f in ax.data.polygons:
        if f.material_index == 1:
            for i in f.loop_indices:
                p = ax.data.vertices[ax.data.loops[i].vertex_index].co
                uv[i].uv = (.5+p.x/.010, .5+p.y/.010)
    th = K.move(tooth(r_pitch, pitch, 2*E-.002, False, steel, n_sec, d=d_nom, tol=14e-6), (0, 0, -E+.001))
    K.box_uv(th, .02)
    K.paint(hub, worn('chrome', (173, 177, 185), .25, .76, (76, 66, 60)), lambda p, n: abs(p.z) < .021)
    K.paint(hub, worn('lockring', (100, 91, 81), .38, .76, (91, 41, 18), .8), lambda p, n: abs(p.z) > .0399)
    return _cycle_wheel([hub, ax, th])


@K.model
def cycle_nut():
    """Flanged nut of a wheel axle, M10 x 1, 15 mm across flats. Origin: middle of the face that presses on the fork; the nut stands up from it."""
    from math import sqrt
    from models.metric_thread import auto_sectors, tooth
    m = CYCLE
    d_nom, pitch, play = m['axle'], .001, .00016
    r_pitch = d_nom/2 - 3*sqrt(3)*pitch/16 + play
    b = r_pitch + .25*pitch
    h, f = m['high'], m['flats']
    n_sec = auto_sectors(b)
    steel = worn('nut', (167, 144, 120), .36, .72, (108, 53, 18), .83)
    o = [(f/3**.5*cos(k*pi/3+pi/6), f/3**.5*sin(k*pi/3+pi/6)) for k in range(6)]
    p = K.extrude('nut', o, .0015, h, steel, .0004, 1)
    K.join(p, K.revolve('flange',
                        [(0, 0), (m['flange']-.0003, 0), (m['flange'], .0003), (m['flange'], .0014), (m['flange']-.0016, .0022), (0, .0022)],
                        steel, 36))
    K.cut(p, K.revolve('bore', [(0, -.01), (b, -.01), (b, .03), (0, .03)], steel, n_sec))
    K.paint(p, worn('flange', (90, 77, 65), .45, .64, (128, 58, 19), .64), lambda c, n: c.z < .00221)
    K.paint(p, worn('polished', (205, 197, 179), .29, .72, (140, 97, 60)), lambda c, n: .00955 < c.z < .00999)
    th = K.box_uv(tooth(r_pitch, pitch, h, True, steel, n_sec, d=d_nom, play=play), .018)
    return [K.box_uv(p, .018), th]


def rag():
    """A grubby towelling rag folded over the rear tyre. Rigid with the bicycle."""
    w = 512
    rng = np.random.default_rng(47)
    cloth = 119+noise(rng, w, w, 79)*17+noise(rng, w, w, 4)*12+noise(rng, w, w, 1)*26
    cloth[:, 8:15] *= .64
    cloth[:, 20:23] *= .8
    linen = finish('rag', color(cloth[:, :, None]+[21, 7, -12]), .97)
    # The 1.6 mm hemmed cross section drapes off both shoulders of the wheel.
    path = [(-.046, -.083), (-.040, -.047), (-.030, -.012), (-.024, .001), (-.012, .008),
            (0, .010), (.014, .008), (.026, -.002), (.031, -.022), (.053, -.079), (.064, -.114)]
    loops = []
    for a in np.linspace(-.58, .39, 18):
        loop = []
        for side in (1, -1):
            for x, z in path[::side]:
                t = abs(x)*14
                v = a+.05*sin(x*61+a*5)
                r = .200+z+.0008*side+.004*sin(21*a+42*x)+.003*cos(11*a-65*x)+t*.009*sin(13*a+22*x)
                loop.append((x+t*.010*cos(24*a-18*x)+side*x*.015, .770+r*sin(v), .560+r*cos(v)))
        loops.append(loop)
    return K.box_uv(K.loft('towel', loops, linen), .194)


def drive(bb, ra, black, steel, amber):
    """Pressed chainwheel, a dropped chain and platform pedals with amber reflectors."""
    p = [rod('spindle', bb+[-.067, 0, 0], bb+[.067, 0, 0], .008, steel)]
    iron = K.material('cycle_drive', (.15, .145, .14), .40, .6)
    treads = []
    for s in (-1, 1):
        e = bb+[s*.062, .075*s, .055*s]
        p.extend([rod('crank', bb+[s*.058, 0, 0], e+[-s*.004, 0, 0], .009, black, 10),
                  rod('pin', e-[s*.011, 0, 0], e+[s*.082, 0, 0], .0055, steel, 9),
                  rod('dust_cap', bb+[s*.05, 0, 0], bb+[s*.068, 0, 0], .014, black, 14),
                  rod('crank_bolt', bb+[s*.067, 0, 0], bb+[s*.071, 0, 0], .007, steel, 6),
                  rod('locknut', ra+[s*.06, 0, 0], ra+[s*.072, 0, 0], .011, iron, 6)])
        frame = K.extrude('pedal', K.rounded_rect((-.036, -.031), (.036, .031), .009, 3), -.009, .009, black)
        for j in (-1, 1):
            K.cut(frame, K.box('gap', (-.028, .0155*j-.008, -.02), (.028, .0155*j+.008, .020), black))
        pedal = [K.bevel(frame, .0012, 1), rod('pedal_core', (-.040, 0, 0), (.035, 0, 0), .0098, black, 10)]
        for j in (-1, 1):
            pedal.append(K.box('reflector', (-.022, j*.031-.001, -.005), (.022, j*.031+.001, .005), amber, .0007, 1))
            for k in range(-2, 3):
                treads.append(K.move(K.box('tooth', (k*.012-.002, j*.027-.003, -.011), (k*.012+.002, j*.027+.003, .011), black),
                                    e+[s*.052, 0, 0], (s*37, 0, 0)))
        p += [K.move(o, e+[s*.052, 0, 0], (s*37, 0, 0)) for o in pedal]
    p.append(K.group('pedal_treads', treads))
    p.append(rod('freewheel', ra+[.032, 0, 0], ra+[.044, 0, 0], .031, iron, 24))
    ring = K.revolve('guard', [(.052, -.004), (.065, -.004), (.066, .004), (.064, .006), (.051, .006)], black, 40)
    p.append(K.move(ring, bb+[.044, 0, 0], (0, 90, 0)))
    for a in np.arange(5)*2*pi/5:
        p.append(rod('web', bb+[.044, 0, 0], bb+[.044, .055*cos(a), .055*sin(a)], .006, iron, 7))
    # The chain hangs in a loop in the source. Shape the waist of each link
    # and print the pins on its sides. Leave the rear sprocket bare.
    path = K.smooth([(.045, .424, .465), (.046, .386, .520), (.046, .421, .577), (.048, .501, .566),
                     (.068, .62, .526), (.091, .667, .463), (.094, .633, .292), (.085, .514, .338),
                     (.060, .475, .434), (.045, .424, .465)], 3)
    dist = np.cumsum([0]+[(b-a).length for a, b in zip(path, path[1:])])
    im = Image.new('RGB', (96, 64), (42, 36, 31))
    pen = ImageDraw.Draw(im)
    pen.ellipse((26, 10, 70, 54), (26, 20, 18))
    pen.ellipse((32, 16, 64, 48), (123, 109, 98))
    chain = finish('chain', im, .42, .61)
    loops = []
    n = round(dist[-1]/.0127)
    for k, t in enumerate(np.linspace(0, dist[-1]-.00008, 2*n+1)):
        z = min(len(path)-2, np.searchsorted(dist, t, side='right')-1)
        mid = path[z].lerp(path[z+1], (t-dist[z])/(dist[z+1]-dist[z]))
        y = (path[z+1]-path[z]).cross((1, 0, 0)).normalized()
        height = .004 if k % 2 else .0027
        loops.append([tuple(np.array(mid+y*(height*j))+np.array([.0035*i, 0, 0])) for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    ob = K.loft('chain', loops, chain)
    uv = ob.data.uv_layers.new(name='UVMap').data
    for loop in ob.data.loops:
        k = loop.vertex_index
        uv[loop.index].uv = k//4*.5, (k % 4)//2
    return p+[ob]


def fittings(d, blue, black, steel):
    """Steering stack, rear brake, cables and saddle rails, all clear of the front wheel."""
    p = []
    for start, end, radius, mat, sides in [(.249, .259, .023, black, 20), (.259, .264, .0235, steel, 20),
                                           (.414, .426, .023, black, 20), (.426, .434, .0215, steel, 8), (.434, .445, .019, black, 16)]:
        p.append(rod('headset', d(start), d(end), radius, mat, sides))
    p += [rod('pivot', (0, .107, .34), (0, .163, .34), .008, steel, 8),
          rod('cap', (-.073, .1304, .339), (-.070, .1304, .339), .014, blue, 16),
          rod('cap', (.073, .1304, .339), (.070, .1304, .339), .014, blue, 16),
          rod('binder', (0, .576, .128), (0, .586, .098), .020, black, 16),
          rod('binder_bolt', (-.022, .599, .115), (.022, .599, .115), .005, steel, 6)]
    for s in (-1, 1):
        p += [rod('rail', (s*.015, .551, .031), (s*.015, .704, .045), .0035, steel, 8),
              rod('bridge', (s*.015, .70, .044), (s*.025, .727, .029), .004, black, 8),
              rod('brace', (0, .610, .045), (s*.018, .610, .045), .009, black, 8)]
        hook = [(0, .62, .332), (s*.034, .631, .349), (s*.039, .652, .378), (s*.029, .688, .412)]
        p.append(K.sweep('caliper', K.smooth(hook, 3), K.circle(.006, 7), black, (0, 1, 0)))
        p.append(K.box('pad', (s*.022-.008, .675, .406), (s*.022+.008, .704, .418), black, .002, 1))
    cables = [[(-.148, .268, .032), (-.115, .153, .069), (-.061, .101, .133), (-.025, .140, .224),
               (-.021, .192, .221), (-.018, .347, .293), (-.022, .51, .367), (-.025, .591, .347), (-.031, .637, .36)],
              [(.148, .268, .032), (.12, .162, .059), (.060, .103, .114), (.027, .127, .175), (.022, .157, .265), (0, .15, .34)]]
    for c in cables:
        p.append(K.sweep('brake_line', K.smooth(c, 4), K.circle(.0025, 6), black, up=(1, 0, 0)))
    return p


def round_back(leg, p, q, radius):
    """Split the outer rear semicircle after cutting the bore. The front
    half faces the jaws and stays untouched. For a 13 mm radius a true arc
    rises .160 mm above the chord, so stop .095 mm above it.
    """
    import bmesh
    from mathutils import Vector

    axis = Vector(q-p).normalized()
    top = Vector(p)

    def radial(v):
        d = v.co-top
        return d-axis*d.dot(axis)

    bm = bmesh.new()
    bm.from_mesh(leg.data)
    edges = [e for e in bm.edges if all(radial(v).length > radius-.00001 for v in e.verts)
             and e.calc_length() < .005 and sum(radial(v).y for v in e.verts) > 0]
    added = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    for v in added['geom_inner']:
        if isinstance(v, bmesh.types.BMVert):
            v.co += radial(v).normalized()*.000095
    bm.to_mesh(leg.data)
    bm.free()


@K.model
def upturned_bicycle():
    """Child's bicycle upside down on its two grips and its saddle, without its front wheel. Origin on the ground below the front axle; the front is -y. Rear wheel, cranks and handlebar are one piece with it."""
    m = CYCLE
    U, B, t = m['up'], m['back'], radians(m['lean'])
    blue = enamel()
    black = K.material('cycle_black', (.085, .084, .095), .42, .17)
    rubber = K.material('cycle_grip', (.10, .096, .098), .72)
    steel = K.material('cycle_steel', (.58, .58, .60), .29, .77)
    amber = K.material('cycle_amber', (.97, .65, .086), .32)
    d = lambda s, x=0.: np.array([x, B+sin(t)*s, U-cos(t)*s])                     # a point of the fork's middle line, s below the axle's height
    parts = []
    x0, x1 = m['inner'], m['outer']
    X = (x0+x1)/2+.0060
    frame = [rod('crown', d(.235, -.070), d(.235, .070), .0170, blue, 16), rod('steerer', d(.225), d(.430), .0200, blue, 20)]
    for s in (-1, 1):                                    # tubes, open above
        p, q = d(-.022, s*X), d(.235, s*X)
        leg = rod('tube', q, p, m['tube'], blue, 20)
        K.cut(leg, rod('mouth', d(.020, s*X), d(-.05, s*X), m['tube']-.0025, black, 20))
        round_back(leg, p, q, m['tube'])
        frame.append(leg)
    parts.append(dress_fork(K.group('fork', frame), X, d))
    w, c = m['slot']/2, []                               # the plate with its slot, open upwards; outline in (y, z) from the axle's place
    c += [(-w-.0095, .0130), (-w-.0110, .0060), (-w-.0110, -.0060), (-.0090, -.0150), (.0040, -.0190), (B-.004, -.0420),
          (B+.012, -.0420), (B+.004, -.0040), (w+.0170, .0010), (w+.0110, .0100), (w+.0080, .0150)]
    c += [(w+.0035, .0140), (w+.0010, .0120), (w, .0090),
          (w, 0)]+[(w*cos(a), w*sin(a)) for a in np.linspace(0, -pi, 13)[1:-1]]+[(-w, 0), (-w, .0090), (-w-.0010, .0120),
          (-w-.0035, .0140)]
    c = [(float(y), float(z)+U+w-m['axle']/2) for y, z in c]
    plates = []
    for s in (-1, 1):
        a, b = sorted((s*x0, s*x1))
        o = K.move(K.extrude('plate', c, a, b, black, .0008, 2, axes='yzx'), (0, 0, 0))
        plates.append(o)
    plate = K.group('plates', plates)
    plate.data.materials[0] = worn('dropout', (21, 54, 150), .35, .36, (127, 74, 39), 1.15)
    K.paint(plate, worn('slot', (118, 102, 87), .55, .56, (112, 57, 24), .52),
            lambda p, n: p.z > .551 and (abs(p.y) < .006 or abs(n.x) < .96))
    parts.append(K.box_uv(plate, .045))
    G = .0165                                # handlebar
    bar = [rod('stem', d(.425), d(.545), .0130, black, 16), rod('clamp', d(.545, -.025), d(.545, .025), .0200, black, 16)]
    q = K.smooth([(-.265, .335, G), (-.170, .305, G+.004), (-.090, .262, .036), (0, float(d(.545)[1]), float(d(.545)[2])),
                  (.090, .262, .036), (.170, .305, G+.004), (.265, .335, G)], 5)
    bar.append(K.sweep('bar', [tuple(x) for x in q], K.circle(.0105, 12), black, up=(0, 0, 1)))
    parts.append(K.group('handlebar', bar))
    grips, levers = [], []
    for s in (-1, 1):
        a, b = np.array([s*.265, .335, G]), np.array([s*.170, .305, G+.0035])
        u = (b-a)/np.linalg.norm(b-a)
        grips.append(rod('grip', a-u*.006, a+u*.095, G, rubber, 20))
        e = b+u*.022
        levers += [rod('holder', e+[0, -.006, .0], e+[0, -.028, .012], .0080, black, 10),
                   rod('lever', e+[0, -.026, .012], a+[0, -.045, .014], .0045, steel, 8)]
    parts += [K.group('grips', grips), K.group('levers', levers)]
    bb, ra = np.array([0, .450, .520]), np.array([0, .770, U])                    # bottom bracket, rear axle
    tubes = [rod('down', d(.285), bb, .0190, blue, 20), rod('down2', d(.390), bb+[0, .045, -.150], .0140, blue, 16),
             rod('seat', bb, (0, .585, .100), .0165, blue, 16),
             rod('shell', bb+[-.036, 0, 0], bb+[.036, 0, 0], .0220, blue, 20)]
    for s in (-1, 1):
        tubes += [rod('stay', bb+[s*.022, .010, 0], ra+[s*.055, 0, 0], .0085, blue, 12),
                  rod('stay2', (s*.014, .560, .180), ra+[s*.055, 0, 0], .0075, blue, 12)]
    parts.append(K.box_uv(K.group('frame', tubes), .16))
    post = rod('post', (0, .580, .115), (0, .606, .034), .0125, steel, 16)
    parts.append(post)
    L = lambda z, k: [(k*x, .665+k*(y-.665), z) for x, y in ((0, .520), (.020, .526), (.026, .560), (.034, .610),
                       (.060, .670), (.076, .725), (.066, .772), (.030, .782), (0, .780), (-.030, .782), (-.066, .772),
                       (-.076, .725), (-.060, .670), (-.034, .610), (-.026, .560), (-.020, .526))]
    saddle = K.loft('saddle', [L(0, .86), L(.004, .96), L(.012, 1.), L(.028, .97), L(.038, .80)], black)
    K.paint(saddle, worn('vinyl', (30, 31, 34), .61, .03, (61, 59, 55)), lambda p, n: p.z < .023)
    parts.append(K.box_uv(saddle, .17))
    parts.extend(drive(bb, ra, black, steel, amber))
    parts.extend(fittings(d, blue, black, steel))
    parts.append(rag())
    rear = _cycle_wheel([K.revolve('rear_hub', [(0, -.0750), (.0050, -.0750), (.0050, -.0560), (.0150, -.0450),
            (.0150, -.0290), (.0230, -.0280), (.0230, -.0230), (.0150, -.0215), (.0150, .0215), (.0230, .0230),
            (.0230, .0280), (.0150, .0290), (.0150, .0450), (.0050, .0560), (.0050, .0750), (0, .0750)], steel, 24)])
    for o in rear:
        K.move(o, rot=(0, 90, 0))
        K.move(o, tuple(ra))
    return parts+rear


def concrete():
    """Old screed showing through chalky limewash. Each region breaks up into
    smaller flakes along its edges, with sand, pinholes and hairline cracks."""
    rng = np.random.default_rng(961)
    w = 2048

    def layer(pitch):
        n = round(w/pitch)
        grid = np.pad(rng.standard_normal((n, n), dtype='f'), 2, mode='wrap')
        return np.asarray(Image.fromarray(grid).resize((w, w), Image.Resampling.BICUBIC, box=(2, 2, n+2, n+2)))

    def limit(a):
        return np.clip(a, 0, 1)

    sand, grit, chips = layer(1), layer(3), layer(8)
    small = layer(25)*.24+chips*.13+grit*.074+sand*.034
    tide = layer(235)*.84+layer(92)*.46+small
    pit = limit((tide-.94)*11)
    lip = limit(1-abs(tide-.91)*5)
    white = limit((layer(114)+small*2.5+.17)*2)*limit((1.2-tide)*3)
    rust = limit(layer(202)*.60+small*.29-.13)
    rose = limit(layer(255)*.72+small*.4-.48)
    value = 140+12*layer(240)+12*layer(47)+8*chips+8*grit+13*sand+white*24
    value -= pit*(36+10*grit+14*sand)+lip*39+limit((sand+grit*.44-1.83)*2)*55
    value += limit((sand-grit*.37-1.68)*2)*42
    cracks = Image.new('L', (w, w))
    pen = ImageDraw.Draw(cracks)

    def fault(a, b, depth):
        if not depth:
            pen.line([tuple(a), tuple(b)], int(rng.integers(36, 107)))
            return
        mid = (a+b)*.5+rng.normal(0, np.linalg.norm(a-b)*.116, 2)
        fault(a, mid, depth-1)
        fault(mid, b, depth-1)
        if depth > 4 and rng.random() < .18:
            fault(mid, mid+(b-a)[::-1]*[.27, -.4], depth-2)
    for _ in range(19):
        a = rng.uniform(0, w, 2)
        fault(a, a+rng.normal(0, 300, 2), 7)
    value -= np.asarray(cracks.filter(ImageFilter.GaussianBlur(.62)))
    a = np.stack([value+10+rust*13+rose*4+pit*7, value+6-rose*19, value+2-rust*28-rose*14-pit*9], axis=-1)
    return finish('screed', color(a), .88)


def spanner(name, x, y, yaw, length, mat):
    """Combination wrench with an open jaw, a sunk handle and a twelve point box."""
    neck = [(.004, .012), (.011, .009), (.024, .006), (length-.025, .0056), (length-.008, .008)]
    jaw = [(-.012, .013), (-.016, .0055), (-.015, .0045), (.001, .008), (.006, .004),
           (.007, -.003), (.005, -.007), (-.012, -.011), (-.011, -.014), (-.006, -.016), (.002, -.0155)]
    ring = [(length+.013*cos(t), .013*sin(t)) for t in np.linspace(-2.43, 2.43, 19)]
    outline = jaw+[(a, -b) for a, b in neck]+ring+neck[::-1]+[(0, .015), (-.007, .015)]
    ob = K.extrude(name, outline, .00015, .006, mat)
    hole = [(length+(.008 if k % 2 else .0094)*cos(k*pi/12), (.008 if k % 2 else .0094)*sin(k*pi/12)) for k in range(24)]
    K.cut(ob, K.extrude('socket', hole, -.01, .012, mat))
    K.cut(ob, K.extrude('stamp', K.rounded_rect((.022, -.0036), (length-.021, .0036), .003, 2), .00525, .01, mat))
    return K.move(K.box_uv(K.bevel(ob, .00048, 1), .08), (x, y, 0), (0, 0, yaw))


def pump(black, steel):
    """Black twin barrel foot pump with a yellowed flexible hose."""
    wrap = Image.new('RGB', (320, 896), (29, 32, 38))
    for x in (43, 203):
        label = Image.new('RGB', (260, 54), (29, 32, 38))
        lettering(label, 'VPR', (4, 4, 202, 34), (224, 227, 224))
        ImageDraw.Draw(label).line((8, 47, 208, 47), (82, 130, 189), 5)
        wrap.paste(label.transpose(Image.Transpose.ROTATE_90), (x, 280))
    barrel = finish('pump', wrap, .32, .25)
    p = []
    for i, (x, h, r) in enumerate(((0, .341, .021), (-.039, .172, .015))):
        profile = [(0, 0), (r, 0), (r+.002, .003), (r+.002, .019), (r, .021),
                   (r, h-.017), (r+.002, h-.016), (r+.002, h-.003), (r, h), (0, h)]
        ob = K.revolve('barrel', profile, barrel if not i else black, 20)
        K.paint(ob, black, lambda c, n: c.z < .021 or c.z > h-.017)
        p.append(K.move(ob, (x, -.19, .0231), (-90, 0, 0)))
    p += [rod('piston', (0, .15, .023), (0, .295, .023), .006, steel),
          rod('cross_grip', (-.079, .295, .023), (.079, .295, .023), .012, black, 16),
          K.box('foot', (-.065, -.20, .0001), (.046, -.174, .014), black, .005, 2)]
    for s in (-1, 1):
        p.append(rod('end_cap', (.072*s, .295, .023), (.080*s, .295, .023), .014, black))
    hose = K.material('cycle_hose', (.62, .52, .335), .47)
    path = [(-.04, -.022, .023), (-.049, .038, .035), (-.093, .14, .021), (-.101, .222, .006),
            (-.065, .266, .009), (.044, .25, .041), (.105, .189, .012), (.087, .115, .006), (.043, .08, .007)]
    p += [K.sweep('hose', K.smooth(path, 4), K.circle(.0033, 7), hose, up=(0, 0, 1)),
          rod('chuck', (.046, .083, .007), (.018, .062, .007), .0065, steel),
          rod('clip', (.038, .077, .009), (.061, .069, .014), .004, black, 7)]
    return [K.move(o, (.455, .005, .0), (0, 0, 13)) for o in p]


def stool():
    white = K.material('cycle_ivory', (.88, .87, .83), .42)
    pink = K.material('cycle_mushroom', (.66, .53, .52), .39)
    # The tiny blue print on the seat is only resolved as a pair of figures.
    im = Image.new('RGB', (384, 384), (187, 163, 159))
    pen = ImageDraw.Draw(im)
    pen.rounded_rectangle((26, 26, 358, 358), 108, (242, 241, 234))
    for k in range(4):
        for i in range(6):
            x = 66+50*i
            pen.ellipse((x-6, 8, x+6, 20), (251, 241, 237))
        im = im.transpose(Image.Transpose.ROTATE_90)
        pen = ImageDraw.Draw(im)
    for x in (150, 231):
        for u in (-18, 18):
            pen.ellipse((x+u-11, 132, x+u+11, 155), (83, 147, 191))
            pen.ellipse((x+u-10, 222, x+u+10, 238), (113, 167, 199))
        pen.ellipse((x-25, 171, x+25, 230), (34, 101, 158))
        pen.ellipse((x-30, 138, x+30, 191), (152, 202, 225))
        for u in (-11, 11):
            pen.ellipse((x+u-4, 158, x+u+4, 169), (26, 61, 95))
    top = finish('seat', im, .39)
    seat = K.extrude('stool_seat', K.rounded_rect((-.151, -.151), (.151, .151), .089, 6), .224, .251, pink, .005, 2)
    K.paint(seat, top, lambda p, n: n.z > .99)
    p = [K.fit_uv(seat, (-.151, -.151), (.151, .151))]
    for i in range(4):
        outline = [(.075, .126), (.112, .115), (.126, .075), (.129, .075), (.126, .102),
                   (.118, .118), (.102, .126), (.075, .129)]
        rings = [[(x*k, y*k, z) for x, y in outline] for k, z in [(1.12, .0001), (1.115, .008), (.93, .155), (.93, .196), (1., .226)]]
        p.append(K.move(K.loft('stool_leg', rings, white), rot=(0, 0, i*90)))
        p.append(K.move(K.box('apron', (-.086, .109, .195), (.086, .121, .225), white, .005, 1), rot=(0, 0, i*90)))
    return [K.move(o, (1.12, -.62, 0), (0, 0, -21)) for o in p]


def ladder(black, steel):
    """Aluminium extension ladder with orange locks, leaning against the return wall."""
    orange = K.material('cycle_orange', (.94, .30, .052), .31)
    p = []
    for i in range(2):
        x, y = .214-i*.037, i*.049
        for s in (-1, 1):
            a = s*x
            p.append(K.box('rail', (a-.014, y-.023, .012), (a+.014, y+.023, 1.76), steel, .002, 1))
            p.append(K.box('foot', (a-.018, y-.026, .0), (a+.018, y+.026, .051), black, .003, 1))
            if not i:
                p.append(K.box('lock', (a-.008, y+.022, .068), (a+.008, y+.031, .77), orange, .002, 1))
                for z in (.09, .744):
                    p.append(rod('rivet', (a, .026, z), (a, .035, z), .005, steel, 8))
        for z in np.arange(.17+.05*i, 1.74, .275):
            p.append(K.box('step', (-x, y-.019, z-.012), (x, y+.019, z+.012), steel, .002, 1))
    return [K.move(ob, (-.543, -1.082, .0069), (14, 0, 0)) for ob in p]


def pot(x, y, scale, seed, clay, soil, greens):
    """Potted broadleaf. Each blade folds in two along its midrib."""
    rng = np.random.default_rng(seed)
    profile = [(0, .0002), (.083, .0002), (.085, .01), (.084, .022), (.111, .149), (.116, .15),
               (.116, .174), (.112, .178), (.104, .178), (.101, .17), (.10, .149), (0, .149)]
    vessel = K.revolve('pot', [(a*scale, b*scale) for a, b in profile], clay, 24)
    K.paint(vessel, soil, lambda c, n: abs(c.z-.149*scale) < .001)
    p = [K.move(vessel, (x, y, 0))]
    leaves = [[] for _ in greens]
    stems = []
    for k in range(19):
        a = k*2.40+seed
        d = np.array([cos(a), sin(a), 0])
        across = np.array([-sin(a), cos(a), 0])
        up = np.array([0, 0, 1])
        h = .063+.010*k
        reach = rng.uniform(.095, .18)*(1-k*.037)
        w = rng.uniform(.031, .055)
        root = np.array([x, y, .142*scale])+scale*rng.uniform(.012, .057)*d
        start = root+scale*(h*up+reach*.55*d)
        stems.append(rod('stalk', root, start, .0026*scale, greens[0], 5))
        rings = []
        slope = rng.uniform(-.6, .18)+k*.052
        tilt = rng.uniform(-.48, .48)
        for t in (0, .26, .54, .79, .99):
            mid = start+scale*(d*.146*t+up*(.135*slope*t-.113*t*t+.050*t)+across*.023*t*t)
            r = w*(.035+sin(pi*t)**.83)
            section = [(0, 0), (.94, .28+tilt), (.94, .31+tilt), (0, .048), (-1, .31-tilt), (-1, .28-tilt)]
            rings.append([tuple(mid+scale*r*(u*across+v*up)) for u, v in section])
        j = (k+seed) % len(greens)
        leaves[j].append(K.loft('leaf', rings, greens[j]))
    p.append(K.group('stems', stems))
    p.extend(K.box_uv(K.group('leaves', group), .105) for group in leaves)
    return p


def garden():
    clay = worn('clay', (168, 89, 55), .79, 0, (200, 163, 123), 1.32)
    cream = worn('ceramic', (205, 192, 159), .62, 0, (118, 98, 73), 1.55)
    soil = K.material('cycle_soil', (.153, .112, .076), .96)
    greens = [worn('foliage'+str(i), c, .56, 0, (153, 144, 42), 1.5)
              for i, c in enumerate([(76, 103, 42), (91, 127, 52), (55, 92, 45), (119, 142, 63)])]
    return (pot(.12, -1.21, 1.18, 17, cream, soil, greens)+pot(.47, -1.295, .86, 31, clay, soil, greens)+
            pot(.815, -1.306, 1.22, 64, clay, soil, greens))


def plaster():
    """Blue render worn down to cement at the foot of the wall."""
    w, h = 1024, 1024
    rng = np.random.default_rng(52)
    n = lambda pitch: noise(rng, w, h, pitch)
    e = (h-1-np.arange(h))[:, None]
    low = np.clip((62+24*n(47)+10*n(8)-e)/52, 0, 1)
    scab = np.clip((13+8*n(18)+3*n(2)-e)/5, 0, 1)
    shade = n(71)*6+5*n(13)+4*n(1)+4*n(2)-28*low
    a = np.zeros((h, w, 3), 'f')+[19, 127, 142]+shade[:, :, None]
    return finish('plaster', color(a*(1-scab[:, :, None])+scab[:, :, None]*[98, 102, 101]), .87)


@K.model
def cycle_yard():
    """Covered court. The unseen wall returns and the far side of the yard are estimated."""
    wall = plaster()
    shutter = worn('shutter', (40, 47, 56), .55, .25, (129, 104, 94), 1.9)
    soffit = K.material('cycle_soffit', (.82, .83, .83), .89)
    black = K.material('cycle_abs', (.085, .094, .107), .44)
    steel = worn('tools', (179, 174, 163), .31, .79, (87, 76, 69), 1.5)
    dark = worn('iron', (65, 57, 51), .49, .64, (116, 69, 34), .9)
    ground = K.box_uv(K.box('ground', (-2.2, -2.2, -.10), (2.2, 2.2, 0), concrete()), 2.32)
    parts = [ground, K.box('back', (-1.35, 1.70, .0002), (1.9, 1.8, 2.6), wall),
             K.box('front', (-1.35, -1.64, .0002), (1.9, -1.54, 2.6), wall),
             K.box('right', (1.9, -1.64, .0002), (2., 1.8, 2.6), wall),
             K.box('roof', (-1.45, -1.64, 2.6002), (2., 1.8, 2.7), soffit)]
    # Two narrow black-framed lights in the end wall. Sloping glass louvres.
    reveal = K.material('cycle_reveal', (.082, .10, .13), .52)
    glass = K.material('cycle_glass', (.24, .30, .35), .18, .42)
    for x in (.39, 1.36):
        K.cut(parts[1], K.box('opening', (x-.091, 1.66, .60), (x+.091, 1.85, 1.51), reveal))
        for s in (-1, 1):
            a = x+.088*s
            parts.append(K.box('jamb', (a-.013, 1.69, .584), (a+.013, 1.803, 1.526), reveal, .002, 1))
        for z in (.60, 1.51):
            parts.append(K.box('sill', (x-.10, 1.69, z-.016), (x+.10, 1.803, z+.016), reveal, .002, 1))
        for z in np.linspace(.68, 1.43, 6):
            parts.append(K.move(K.box('louvre', (-.079, -.004, -.08), (.079, .004, .08), glass), (x, 1.749, z), (16, 0, 0)))
    for wall_piece in parts[1:4]:
        K.box_uv(wall_piece, 2.64)
        for loop in wall_piece.data.uv_layers.active.data:
            loop.uv.x = .46+.69*loop.uv.x
    parts += garden()+ladder(black, steel)
    section = [(-1.39, .0002)]
    for i in range(65):
        section.extend([(-1.35+x, .0002+.04*i+z) for x, z in ((0, 0), (.011, .006), (.012, .032), (.007, .036), (0, .037))])
    parts.append(K.extrude('shutter', section+[(-1.39, 2.6)], -1.54, 1.7, shutter, axes='xzy'))
    parts += stool()+pump(black, steel)
    for k, (x, y, angle, size) in enumerate([(.092, -.207, 19, .146), (.114, -.247, -11, .167), (.29, .46, 69, .185), (.365, .48, 78, .147)]):
        parts.append(spanner('wrench', x, y, angle, size, dark if k == 1 else steel))
    for x, y, w, l, tint, flux in [(.62, -.66, .95, 1.32, (.97, .99, 1.), 8.95), (-.68, .63, .67, 1.12, (1., .96, .90), 8.2)]:
        light = K.material('daylight_'+str(x), tint, emit=flux)
        parts.append(K.box('skylight', (x-w/2, y-l/2, 2.56), (x+w/2, y+l/2, 2.598), light))
    return parts
