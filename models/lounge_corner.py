"""TRI's office lounge: a round walnut table under a window, and what stood on it on 17 January 2024 (DROID TRI+52ca9b6a+2024-01-17-16h-02m to 16h-14m)."""
from math import cos, pi, sin

import bmesh
import numpy as np

from models import kit as K
from models import textures as T
from models.household import _light_wood


def _walnut(path):
    """Dark walnut veneer, the grain along u, in staves of different brown."""
    r, n = np.random.default_rng(31), 2048
    y, x = np.mgrid[0:n, 0:n]
    row = np.searchsorted(np.sort(r.uniform(0, 1, 9)), y/n)
    tone = r.uniform(-.10, .12, 10)[row]
    warp = 30*T._noise(n, n, (5, 3), 3)
    grain = .5+.5*np.sin((y+4*warp)/n*2*pi*46+7*T._noise(n, n, (9, 2), 3))
    fine = T._noise(n, n, (420, 5), 2)
    rgb = T._mix([.215, .130, .085], [.40, .265, .175], np.clip(.45*grain+.55*fine, 0, 1))*(1+tone)[..., None]
    return T._save(path, rgb)


def _street(path):
    """What is outside: a grey and white house front with windows, trees before it."""
    r, h, w = np.random.default_rng(4), 512, 2048
    y, x = np.mgrid[0:h, 0:w]/np.array([h, w])[:, None, None]
    rgb = np.where((y < .45)[..., None], [.80, .82, .86], [.50, .52, .60])*(.96+.08*T._noise(h, w, (6, 24), 3))[..., None]
    for k in range(9):
        c = (k+.5)/9+r.uniform(-.01, .01)
        for a, b in ((.08, .36), (.52, .86)):
            fr, gl = (abs(x-c) < .026) & (a-.02 < y) & (y < b+.02), (abs(x-c) < .022) & (a < y) & (y < b) & (abs(x-c) > .0012)
            rgb[fr], rgb[gl] = (.92, .93, .95), (.42, .52, .66)
    for k in range(7):
        c, s = r.uniform(0, 1), r.uniform(.03, .05)
        leaf = ((x-c)/s)**2+((y-.72)/.26)**2+.9*(T._noise(h, w, (40, 160), 3)-.5) < .8
        rgb[leaf] = np.array([.25, .36, .25])*(.7+.6*T._noise(h, w, (60, 240), 2)[leaf])[:, None]
    return T._save(path, rgb)


def _felt(path):
    n = 1024
    return T._save(path, T._mix([.17, .18, .21], [.27, .28, .32], np.clip(.5*T._noise(n, n, (300, 300), 2)+.5*T._noise(n, n, (180, 420), 2), 0, 1)))


def _beads(path):
    """Coloured plastic beads, red, blue and green."""
    r, n = np.random.default_rng(2), 1024
    g = 46
    y, x = np.mgrid[0:n, 0:n]*g/n
    best, who = np.full((n, n), 9.), np.zeros((n, n), int)
    px, py, col = r.uniform(0, 1, (g, g)), r.uniform(0, 1, (g, g)), r.integers(0, 5, (g, g))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            j, i = (y.astype(int)+dy) % g, (x.astype(int)+dx) % g
            d = (y.astype(int)+dy+py[j, i]-y)**2+(x.astype(int)+dx+px[j, i]-x)**2
            who, best = np.where(d < best, col[j, i], who), np.minimum(best, d)
    pal = np.array([[.80, .17, .20], [.84, .26, .28], [.14, .27, .62], [.09, .40, .34], [.19, .36, .70]])
    return T._save(path, pal[who]*(1.08-.75*np.sqrt(best))[..., None])


def _zigzag(path):
    """Paper plate: dark blue nested lozenges on white. u around, v from the middle to the rim."""
    h, w = 512, 2048
    y, x = np.mgrid[0:h, 0:w]/np.array([h, w])[:, None, None]
    f = np.abs((x*10) % 1-.5)*2
    line = ((y*3.2+f*1.1) % .5 < .16) & (y > .30)
    rgb = np.where(line[..., None], [.20, .22, .36], [.86, .86, .84])
    return T._save(path, rgb)


def _stroke(shape, pts, wide):
    """1 where a pixel of the unit square lies within `wide` of a line."""
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]/np.array([h, w])[:, None, None]
    y = 1-y
    best = np.full(shape, 9.)
    for (a, b), (c, d) in zip(pts, pts[1:]):
        t = np.clip(((x-a)*(c-a)+(y-b)*(d-b))/((c-a)**2+(d-b)**2+1e-9), 0, 1)
        best = np.minimum(best, np.hypot(x-a-t*(c-a), y-b-t*(d-b)))
    return best < wide


def _face(path, what):
    """One face of a wooden toy cube: 'one' and 'two' a blue frame with a number on white, else a brown line drawing on maple."""
    n = 384
    wood = T._mix([.72, .59, .42], [.82, .70, .53], np.clip(T._noise(n, n, (80, 4), 3), 0, 1))
    blue = np.array([.09, .42, .72]) if what == 'one' else np.array([.10, .25, .47])
    y, x = np.mgrid[0:n, 0:n]/n
    e = np.minimum(np.minimum(x, 1-x), np.minimum(y, 1-y))
    if what in ('one', 'two'):
        rgb = np.where((e < .13)[..., None], blue, [.88, .89, .88])
        t = np.linspace(pi, -.25*pi, 14)
        pts = [(.5, .25), (.5, .75)] if what == 'one' else [(.5+.17*cos(a), .60+.15*sin(a)) for a in t]+[(.32, .26), (.70, .26)]
        rgb[_stroke((n, n), pts, .048)] = blue
    else:
        rgb = wood.copy()
        ink = np.array([.42, .27, .16])
        S = {'kite': ([(.60, .84), (.80, .62), (.62, .36), (.46, .60), (.60, .84), (.62, .36)], [(.46, .60), (.80, .62)],
                      [(.62, .36), (.50, .28), (.40, .36), (.30, .26), (.20, .34)]),
             'key': ([(.28, .20), (.28, .80)], [(.42, .20), (.42, .80)], [(.56, .78), (.74, .54), (.56, .24)], [(.82, .80), (.62, .50), (.82, .22)]),
             'fish': ([(.5+.28*cos(a), .5+.14*sin(a)) for a in np.linspace(0, 2*pi, 24)], [(.22, .5), (.12, .64), (.12, .36), (.22, .5)])}[what]
        for s in S:
            rgb[_stroke((n, n), s, .014 if what != 'key' else .030)] = ink
    return T._save(path, rgb)


@K.model
def letter_cube(size=.030, top='one', left='fish', front='fish', back='fish'):
    """Wooden toy cube with rounded edges, its faces printed or carved; points every 5 mm. Origin under its middle. left: the face to -x, front to -y, back to +y."""
    h, n = size/2, 7
    ob = K.box('cube', (-h, -h, 0), (h, h, size), K.material('lc_wood', (.77, .65, .47), .6))
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=n-2, use_grid_fill=True)
    bm.to_mesh(ob.data)
    bm.free()
    K.bevel(ob, .0016, 2)
    faces = {(2, 1): top, (0, -1): left, (0, 1): 'fish', (1, -1): front, (1, 1): back, (2, -1): 'fish'}
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    slot = {}
    for what in dict.fromkeys(faces.values()):
        slot[what] = len(ob.data.materials)
        ob.data.materials.append(K.material(f'lc_{what}', rough=.55, image=_face(K.TEX/f'lc_{what}.png', what)))
    for f in ob.data.polygons:
        a = max(range(3), key=lambda i: abs(f.normal[i]))
        s = 1 if f.normal[a] > 0 else -1
        f.material_index = slot[faces[a, s]]
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            q = (p.x, p.y, p.z-h)
            u, v = {(2, 1): (q[0], q[1]), (2, -1): (-q[0], q[1]), (0, -1): (-q[1], q[2]), (0, 1): (q[1], q[2]),
                    (1, -1): (q[0], q[2]), (1, 1): (-q[0], q[2])}[a, s]
            uv[li].uv = u/size+.5, v/size+.5
    return [ob]


@K.model
def lounge_corner(ground=-.79, light=7., day=3.4):
    """Round walnut table (z = 0 is its top, the origin under the arm's) in the corner of an office lounge: a low window with a white sill and a blind behind it, grey chairs, dark floor."""
    g, mid, r = ground, (.7414, -.0115), .3894
    wood, edge = K.material('lt_walnut', rough=.28, image=_walnut(K.TEX/'lt_walnut.jpg')), K.material('lt_edge', (.52, .38, .25), .4)
    wall, white = K.material('lt_wall', (.60, .60, .60), .8), K.material('lt_white', (.86, .86, .87), .5)
    dark, black = K.material('lt_floor', (.035, .037, .042), .5), K.material('lt_black', (.03, .03, .035), .5)
    felt, navy = K.material('lt_felt', rough=.95, image=_felt(K.TEX/'lt_felt.jpg')), K.material('lt_navy', (.055, .06, .12), .8)
    grey = K.material('lt_grey', (.30, .31, .33), .5)
    lamp, blind = K.material('lt_lamp', (1., .97, .92), .5, emit=light), K.material('lt_blind', (1., 1., 1.), .8, emit=day)
    out = K.material('lt_street', rough=.6, image=_street(K.TEX/'lt_street.jpg'))
    top = K.revolve('top', [(0, -.030), (r-.004, -.030), (r, -.026), (r, -.0025), (r-.0008, -.0008), (r-.0025, 0), (.25, 0), (.12, 0), (0, 0)], wood, 96)
    K.box_uv(top, .8)
    K.paint(top, edge, lambda c, n: -.0025 < c.z < -.0001 and np.hypot(c.x, c.y) > r-.0026)
    parts = [K.move(top, (*mid, 0), (0, 0, 0)),
             K.move(K.revolve('post', [(0, g+.03), (.035, g+.03), (.035, -.0302), (0, -.0302)], black, 24), (*mid, 0)),
             K.move(K.revolve('foot', [(0, g+.0002), (.26, g+.0002), (.25, g+.02), (.04, g+.0298), (0, g+.0298)], black, 48), (*mid, 0))]
    for i, a in enumerate((133, -134, 43.6, -46.5)):     # black clamps on the rim
        parts.append(K.move(K.box(f'clamp_{i}', (r-.036, -.024, .0002), (r+.006, .024, .006), black, .001, 1), (*mid, 0), (0, 0, a)))
        parts.append(K.move(K.box(f'clamp_leg_{i}', (r+.0008, -.024, -.09), (r+.006, .024, .0001), black), (*mid, 0), (0, 0, a)))
    # Two dark cube seats under the table, two chairs, a bench with a plant.
    for i, (a, b, c, d) in enumerate(((.49, .74, .045, .30), (.49, .74, -.35, -.055))):
        parts += [K.box(f'pouf_{i}', (a, c, g+.02), (.70, d, -.385), grey, .004, 1),
                  K.box(f'pouf_top_{i}', (a-.004, c-.004, -.3848), (.704, d+.004, -.345), navy, .006, 2)]
    parts += [K.box('seat', (.23, .36, -.45), (.68, .6598, -.34), felt, .02, 3),
              K.box('back', (.23, .66, -.45), (.68, .76, -.03), felt, .025, 3),
              K.box('under', (.27, .39, g+.0002), (.64, .63, -.4502), black)]
    parts += [K.box('bench', (.27, -1.06, -.50), (1.22, -.60, -.365), felt, .02, 3),
              K.box('bench_back', (.27, -1.17, -.50), (.92, -1.0602, -.115), felt, .025, 3),
              K.box('bench_foot', (.31, -1.10, g+.0002), (1.18, -.65, -.5002), black)]
    pot = [(0, 0), (.040, 0), (.055, .09), (.050, .09), (.040, .075), (0, .075)]
    parts += [K.move(K.revolve('pot', pot, K.material('lt_pot', (.80, .80, .80), .4), 28), (.84, -.76, -.3648))]
    rng, leaf = np.random.default_rng(3), K.material('lt_leaf', (.22, .43, .30), .5)
    for i in range(16):
        a, ln, up = 2*pi*i/16+rng.uniform(-.15, .15), rng.uniform(.10, .19), rng.uniform(.05, .17)
        loops = []
        for k in range(7):
            t = k/6
            x, z, w = .012+ln*t, -.288+up*sin(pi*.62*t)/.93, .008*(1-t)**.7+.0006
            c, s = cos(a), sin(a)
            loops.append([(0.84+c*x-s*y, -.76+s*x+c*y, z+q) for y, q in ((-w, .001), (0, 0), (w, .001), (0, .0025))])
        parts.append(K.loft(f'leaf_{i}', loops, leaf))
    # The window side: grey wall below, a deep white sill, the street, a bright blind.
    X, y0, y1, h = 1.25, -1.45, 1.05, 1.55
    parts += [K.box('below', (X, y0, g), (1.70, y1, -.2002), wall), K.box('sill', (X-.012, y0, -.20), (1.70, y1, -.165), white, .002, 1)]
    view = K.box('street', (1.66, y0, -.1648), (1.70, y1, .30), out)
    K.fit_uv(view, (y0, -.17), (y1, .30), (1, 2), True)
    parts += [view, K.box('blind', (1.62, y0, .055), (1.6598, y1, h), blind), K.box('blind_bar', (1.60, y0, .030), (1.6598, y1, .0548), white, .004, 2)]
    parts += [K.box(f'window_post_{i}', (1.585, y-.035, -.1648), (1.6596, y+.035, .0296), white, .002, 1) for i, y in enumerate((.03, -1.41, 1.01))]
    # The other walls, floor, ceiling.
    parts += [K.box('side_a', (-2.2, y0-.05, g), (1.70, y0-.0002, h), white),
              K.box('side_b', (-2.2, y1+.0002, g), (1.70, y1+.05, h), white),
              K.box('behind', (-2.25, y0-.05, g), (-2.2002, y1+.05, h), wall)]
    parts += [K.box('trim_a', (.62, y0, g), (.66, y0+.012, h-.01), grey), K.box('trim_b', (.54, y1-.012, g), (.58, y1, h-.01), grey)]
    parts += [K.box('floor', (-2.25, y0-.05, g-.05), (1.70, y1+.05, g-.0002), dark), K.box('ceiling', (-2.25, y0-.05, h+.0002), (1.70, y1+.05, h+.05), white)]
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, h-.03), (x+.25, y+.25, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((.1, -.6), (.1, .5)))]
    return K.cut_up(parts)


@K.model
def lounge_bowl(rgb=(.86, .74, .02), r=.0885, foot=.0580, height=.060, beads=True, plate=False, ladle=None, tip=.030, sit=.52, spoon=None):
    """Round plastic bowl with a slanted wall. beads: filled with coloured beads, one lump; plate: a printed paper plate lies in it; ladle: where in it a steel ladle's cup lies and where its handle ends (x, y), the handle over the rim, tip: its end above the rim, sit: how high the cup lies; spoon: a plastic spoon leans in it, handle end and head end (x, y, z)."""
    name = 'lb_%02x%02x%02x' % tuple(int(255*c) for c in rgb)
    w = .0024
    line = [(0, .0010), (foot-.004, .0010), (foot-.002, 0), (foot, .0008), (r*.90, height*.66), (r, height-.0012),
            (r-.0008, height), (r-w, height-.0006), (r*.90-w, height*.66)]
    fill = height*.60
    deep = [(foot-w, .0045), (0, .0040)]
    ob = K.revolve('bowl', line+deep, K.material(name, rgb, .3), 64)
    parts = [ob]
    if beads:
        q = foot+(r*.90-foot)*fill/(height*.66)-w-.0006
        lump = K.revolve('beads',
                         [(0, .0046), (foot-w-.004, .0050), (q, fill-.003), (q-.004, fill), (q*.5, fill+.004), (0, fill+.005)],
                         K.material('lb_beads', rough=.45, image=_beads(K.TEX/'lb_beads.png')), 40)
        parts.append(K.box_uv(lump, .42))
    if plate:
        p = K.revolve('plate',
                      [(0, .0048), (.045, .0048), (r*.88-w-.004, height*.60), (r*.88-w-.005, height*.60+.0015), (.044, .0070), (0, .0070)],
                      K.material('lb_plate', rough=.7, image=_zigzag(K.TEX/'lb_zigzag.png')), 60)
        parts.append(_polar(p, r*.88))
    if ladle:
        steel, (a, b) = K.material('lb_steel', (.72, .72, .72), .25, .9), (np.array(q, float) for q in ladle)
        cup = K.revolve('ladle', [(0, 0), (.016, .003), (.026, .012), (.030, .024), (.0285, .024), (.0245, .013), (.015, .0045), (0, .002)], steel, 36)
        parts.append(K.move(cup, (*a, height*sit)))
        d = (b-a)/np.linalg.norm(b-a)
        path = [(*(a+.0288*d), height*sit+.021), (*(a+.045*d), height+.012), (*(a+.08*d), height+.018), (*b, height+tip)]
        parts.append(K.sweep('ladle_grip', K.smooth(path, 5), [(-.005, -.0011), (.005, -.0011), (.005, .0011), (-.005, .0011)], steel, (0, 0, 1)))
    if spoon:
        a, b = (np.array(q, float) for q in spoon)
        d = b-a
        length = float(np.linalg.norm(d))
        lean = K.move(_fork_spoon('spoon', 'spoon', K.material('lb_spoon', (.86, .85, .80), .4), length), rot=(0, -np.degrees(np.arcsin(d[2]/length)), 0))
        parts.append(K.move(lean, tuple(a), (0, 0, np.degrees(np.arctan2(d[1], d[0])))))
    return parts


def _polar(ob, r):
    """Picture around the middle: u the angle, v from the middle outwards."""
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        a0 = np.arctan2(f.center.y, f.center.x)
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            a = np.arctan2(p.y, p.x) if np.hypot(p.x, p.y) > 1e-4 else a0
            a = a0+(a-a0+pi) % (2*pi)-pi
            uv[li].uv = a/(2*pi)+.5, 1-np.hypot(p.x, p.y)/r
    return ob


@K.model
def paper_dish(r=.075, height=.032):
    """Deep paper plate with a dark blue print."""
    ob = K.revolve('dish',
                   [(0, 0), (.046, 0), (r-.004, height-.004), (r, height-.003), (r, height-.0015), (r-.005, height-.002), (.0455, .0022), (0, .0022)],
                   K.material('lb_plate', rough=.7, image=_zigzag(K.TEX/'lb_zigzag.png')), 60)
    return [_polar(ob, r)]


@K.model
def lounge_box(size=(.132, .128, .060), scoop=True, label=False):
    """Open box of pale wood with a red and a green block and a turquoise scoop in it, its handle over the rim towards +x; origin under its middle. scoop: a number is how far its handle rises. label: the +y side is white with a red mark."""
    x, y, h = size[0]/2, size[1]/2, size[2]
    wood = K.material('bx_wood', rough=.55, image=_light_wood(K.TEX/'light_wood.jpg'))
    ob = K.box('box', (-x, -y, 0), (x, y, h), wood, .001, 1)
    K.box_uv(K.cut(ob, K.box('hole', (-x+.008, -y+.008, .006), (x-.008, y-.008, h+.01), wood)), .3)
    parts = [ob, K.box('red', (-.054, .004, .0062), (-.020, .054, .036), K.material('bx_red', (.80, .13, .05), .5), .002, 2),
             K.move(K.revolve('green', [(0, 0), (.0125, 0), (.0125, .072), (0, .072)], K.material('bx_green', (.03, .36, .20), .5), 24),
                    (-.014, .036, .0188), (0, 90, 0))]
    if label:
        K.paint(ob, K.material('bx_white', (.80, .80, .78), .5), lambda c, n: n.y > .7 and c.y > y-.002)
        red = K.revolve('mark', [(0, 0), (.0150, 0), (.0150, .0007), (0, .0007)], K.material('bx_mark', (.35, .02, .03), .5), 32)
        red.data.transform(__import__('mathutils').Matrix.Diagonal((1, .5, 1, 1)))
        parts.append(K.move(red, (-.012, y+.0002, h*.55), (-90, 0, 0)))
    if scoop:
        teal = K.material('bx_teal', (.12, .56, .58), .4)
        cup = K.revolve('scoop', [(0, 0), (.022, .002), (.029, .012), (.031, .030), (.0295, .030), (.0275, .013), (.021, .004), (0, .0025)], teal, 40)
        K.move(cup, (-.012, -.028, .0210), (0, -12, 0))
        n, loops = 10, []
        for k in range(n+1):
            t = k/n
            yy, z = .0165+.090*t, .0560+(.018 if scoop is True else scoop)*t
            w = .0085-.0015*sin(pi*t)
            loops.append([(yy, -.028-w, z), (yy, -.028+w, z), (yy, -.028+w, z+.0035), (yy, -.028-w, z+.0035)])
        parts += [cup, K.loft('scoop_handle', loops, teal)]
    return parts


def _fork_spoon(name, kind, mat, length=.160):
    """Flat cream-coloured picnic cutlery along x, its handle's end at 0."""
    out, n = [], 40
    for k in range(n+1):
        x = length*k/n
        s = np.clip((x-(length-.052))/.052, 0, 1)
        w = .0050+.0012*sin(pi*x/length)
        if kind == 'spoon' and s > 0:
            w = max(.0052, .0160*np.sqrt(max(0, 1-((s-.55)/(.45 if s > .55 else .62))**2)))
        if kind == 'fork' and s > 0:
            w = .0052+.0070*min(1, s*3)
        if kind == 'knife' and s > 0:
            w = .0066*(1-.45*s**3)
        out.append((x, w))
    loops = [[(x, -w, .0004), (x, w, .0004), (x, w, .0030), (x, -w, .0030)] for x, w in out]
    if kind == 'spoon':
        loops = [[(x, y, z+.0045*sin(pi*np.clip((x-(length-.056))/.056, 0, 1))) for x, y, z in l] for l in loops]
    ob = K.loft(name, loops, mat)
    if kind == 'fork':
        for i in range(3):
            y = -.0060+.0060*i
            K.cut(ob, K.box('slit', (length-.030, y-.0011, -.01), (length+.01, y+.0011, .01), mat))
    return ob


@K.model
def picnic_cutlery(kinds=('fork', 'spoon', 'knife'), places=((0, 0, 0), (0, 0, 0), (0, 0, 0))):
    """Cream-coloured plastic cutlery that lies on the table. places: x, y of each handle's end and its direction in degrees."""
    m = K.material('pc_cream', (.86, .82, .66), .45)
    return [K.move(_fork_spoon(f'{k}_{i}', k, m), (x, y, 0), (0, 0, a)) for i, (k, (x, y, a)) in enumerate(zip(kinds, places))]


@K.model
def spice_flask(height=.112, side=.0225):
    """Square glass flask of dried herbs with a brown cap; drawn solid."""
    herb, cap, lab = K.material('sf_herb', (.44, .45, .33), .25), K.material('sf_cap', (.24, .09, .06), .4), K.material('sf_label', (.66, .60, .42), .6)
    sq = lambda s, z: [(x, y, z) for x, y in K.rounded_rect((-s, -s), (s, s), s*.35, 5)]
    body = K.loft('flask', [sq(side*.9, 0), sq(side, .004), sq(side, height*.70), sq(side*.78, height*.80), sq(side*.78, height*.8199)], herb)
    K.paint(body, lab, lambda c, n: .20*height < c.z < .66*height and n.y < -.7)
    return [body, K.revolve('cap', [(0, height*.82), (side*.92, height*.82), (side*.94, height*.98), (side*.88, height), (0, height)], cap, 32)]


@K.model
def lounge_paper_cup(r=(.0290, .0445), height=.115):
    """Paper cup, white with brown scrolls and a green mark; open."""
    ob = K.revolve('cup', [(0, .002), (r[0]-.002, .002), (r[0]-.001, 0), (r[0], 0), (r[1], height-.004),
                           (r[1]+.0018, height-.002), (r[1]+.0008, height), (r[1]-.0014, height-.001), (r[0]-.0014, .0045),
                           (0, .0045)], K.material('pc_paper', rough=.6,
                           image=K.TEX/'pc_print.png' if (K.TEX/'pc_print.png').exists() else _cup(K.TEX/'pc_print.png')), 56)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        a0, inside = np.arctan2(f.center.y, f.center.x), f.normal.x*f.center.x+f.normal.y*f.center.y < 0
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            a = a0+(np.arctan2(p.y, p.x)-a0+pi) % (2*pi)-pi
            uv[li].uv = a/(2*pi)+.5, .999 if inside or abs(f.normal.z) > .8 else p.z/height*.97
    return [ob]


def _cup(path):
    """Brown scrolls, below them a green cup; around the cup twice."""
    h, w = 512, 1536
    rgb = np.ones((h, w, 3))*[.84, .82, .75]
    for k in range(12):
        c, z, s = (k+.5)/12, .52+.20*(k % 3)/2, .5 if k % 2 else -.5
        t = np.linspace(0, 3.2*pi, 40)
        q = .030*(1-t/(3.6*pi))
        pts = [(c+s*2*a*cos(b), z+3*a*sin(b)) for a, b in zip(q, t)]
        rgb[_stroke((h, w), pts, .0035)] = (.35, .28, .22)
    y, x = np.mgrid[0:h, 0:w]/np.array([h, w])[:, None, None]
    y = 1-y
    for c in (.25, .75):
        rgb[(abs(x-c) < .055-.25*np.clip(.36-y, 0, 1)) & (.14 < y) & (y < .36)] = (.33, .55, .30)
        rgb[(abs(x-c) < .07) & (.05 < y) & (y < .12)] = (.42, .58, .62)
    rgb[y > .985] = (.86, .85, .80)
    return T._save(path, rgb)


@K.model
def paper_napkin(outline=((-.06, -.06), (.06, -.06), (.06, .06), (-.06, .06))):
    """Folded white paper napkin."""
    m = K.material('pn_white', (.86, .86, .83), .9)
    return [K.extrude('napkin', list(outline), .0003, .0016, m), K.extrude('fold', [(.96*x+.002, .96*y+.002) for x, y in outline], .0017, .0032, m)]


@K.model
def lounge_mug(r=.0400, height=.106, wall=.0036):
    """Straight cream-coloured mug with a three-cornered handle (at +x); points every 4 mm at the rim where jaws hold it."""
    m = K.material('bulb_cream', (.80, .77, .70), .4)
    zs = [height-.0008-.004*i for i in range(12)]
    out = [(0, .0022), (r-.012, .0022), (r-.010, 0), (r-.006, 0), (r-.0012, .003),
           (r, .008)]+[(r, z) for z in zs[::-1]]+[(r-.0010, height),
           (r-wall+.0010, height)]+[(r-wall, z) for z in zs]+[(r-wall, .012), (r-wall-.006, .006), (0, .0055)]
    ob = K.revolve('mug', out, m, 72)
    path = [(r-.0012, 0, height-.010), (r+.012, 0, height-.0095), (r+.030, 0, height-.012), (r+.034, 0, height-.020),
            (r+.024, 0, height-.045), (r+.008, 0, height-.076), (r-.0012, 0, height-.088)]
    grip = K.sweep('handle', K.smooth(path, 4), [(a, b) for a, b in K.oval(0, 0, .0070, .0034, .0034, 2.6, 16)], m, (0, 1, 0))
    return [K.join(ob, grip)]
