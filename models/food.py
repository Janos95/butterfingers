"""Fruit and food."""
from math import atan2, cos, pi, sin

from models import kit as K, textures as T


@K.model
def apple(width=.0543):
    """Stands on z = 0; `width` across the equator."""
    skin = K.material('apple_skin', rough=.22, image=T.apple(K.TEX/'apple.jpg'))
    n, pts = 44, []
    for k in range(n+1):                                 # from the bottom dimple to the stem dimple
        a = pi*k/n
        r, z = sin(a)*(1+.10*cos(a)*-1*sin(a)**2), -cos(a)*.86
        dip = .30*max(0, 1-sin(a)/.42)**2 if k > n/2 else .13*max(0, 1-sin(a)/.36)**2
        pts.append((r, z+(-dip if k > n/2 else dip)))
    top = max(r for r, _ in pts)
    low = min(z for _, z in pts)
    body = K.revolve('apple', [(r/top*width/2 if 0 < k < n else 0, (z-low)/top*width/2) for k, (r, z) in enumerate(pts)], skin, 96)
    z = (pts[-1][1]-low)/top*width/2
    stem = K.sweep('stem', K.smooth([(0, 0, z-.002), (.0006, 0, z+.006), (.0022, .0008, z+.013)], 4), K.circle(.0011, 10),
                   K.material('stem', (.30, .20, .10), .7))
    return [K.join(body, stem)]


def _crumb(path, size=768):
    """Face of a toast slice, bottom crust at v = 0: pale crumb with fine pores, golden towards the crust."""
    import numpy as np
    r = np.random.default_rng(8)
    noise = lambda n: np.asarray(T.Image.fromarray((r.random((n, n))*255).astype(np.uint8)).resize((size, size), T.Image.BICUBIC), float)/255
    y, x = (np.mgrid[0:size, 0:size]+.5)/size
    soft = .6*noise(9)+.4*noise(40)
    rgb = T._mix([.955, .925, .800], [.985, .965, .870], soft)
    pores = np.zeros((size, size))
    for cx, cy, a in zip(r.random(900)*size, r.random(900)*size, 1+2.6*r.random(900)**3):
        i, j = slice(max(int(cy)-6, 0), int(cy)+7), slice(max(int(cx)-6, 0), int(cx)+7)
        d = np.hypot(y[i, j]*size-cy, .7*(x[i, j]*size-cx))
        pores[i, j] = np.maximum(pores[i, j], np.clip(a-d, 0, 1))
    rgb = T._mix(rgb, np.broadcast_to([.86, .79, .60], rgb.shape), .45*pores)
    return T._save(path, rgb*(.985+.03*noise(200))[..., None])


def _crust(path):
    """Crust: u runs from the bottom of the slice to its top, which is baked darker; v across the slice."""
    import numpy as np
    r = np.random.default_rng(9)
    h, w = 256, 1024
    noise = lambda a, b: np.asarray(T.Image.fromarray((r.random((a, b))*255).astype(np.uint8)).resize((w, h), T.Image.BICUBIC), float)/255
    u = np.broadcast_to(np.linspace(0, 1, w), (h, w))
    rgb = T._mix([.88, .66, .26], [.80, .44, .14], np.clip((u-.45)*1.9+.35*(noise(4, 24)-.5), 0, 1))
    return T._save(path, rgb*(.90+.20*(.6*noise(12, 60)+.4*noise(90, 400)))[..., None])


@K.model
def toast(width=.115, length=.130, t=.022, waist=.096, top=.102):
    """Slice of toast bread lying on z = 0, centred: its flat bottom crust towards -y, its domed top towards +y."""
    crumb, crust = K.material('crumb', rough=.9, image=_crumb(K.TEX/'crumb.jpg')), K.material('crust', rough=.7, image=_crust(K.TEX/'crust.jpg'))
    # Right half of the outline from the bottom centre to the top centre, as fractions of the length.
    b, w, q = width/2, waist/2, top/2
    half = [(0, 0), (b*.5, 0), (b*.86, .002), (b*.97, .018), (b, .07), (b*.985, .25), (w+(b-w)*.35, .50), (w, .69),
            (w+.001, .735), (q-.001, .775), (q, .83), (q*.95, .895), (q*.80, .948), (q*.52, .982), (0, 1.)]
    half = [(x, (s-.5)*length) for x, s in half]
    fine = K.smooth(half+[(-x, y) for x, y in half[-2:0:-1]], 40, closed=True)
    run, outline, total = 0., [], sum((q-p).length for p, q in zip(fine, fine[1:]+fine[:1]))
    for p, q in zip(fine, fine[1:]+fine[:1]):            # evenly spaced points
        if run >= len(outline)*total/168:
            outline.append(p)
        run += (q-p).length
    n = len(outline)
    normal = []
    for i in range(n):
        d = outline[(i+1) % n]-outline[i-1]
        normal.append((d.y/d.length, -d.x/d.length))
    loops, r = [], .0045                                 # soft rounded edges, and a crust that sinks in a little between them
    m, wall = 6, 5
    side = [(r*(1-sin(pi/2*k/m)), r*(1-cos(pi/2*k/m))) for k in range(m+1)]
    side += [(.0008*sin(pi*k/wall), r+(t-2*r)*k/wall) for k in range(1, wall)]
    side += [(r*(1-cos(pi/2*k/m)), t-r*(1-sin(pi/2*k/m))) for k in range(m+1)]
    for inset, z in side:
        loops.append([(p.x-inset*q[0], p.y-inset*q[1], z) for p, q in zip(outline, normal)])
    ring = lambda loop, f: [(x*f, y*f, z) for x, y, z in loop]
    flat = (.12, .4, .66, .88)                          # rings across the two faces instead of one sliver fan
    ob = K.loft('toast', [ring(loops[0], f) for f in flat]+loops+[ring(loops[-1], f) for f in flat[::-1]], crumb)
    K.fit_uv(ob, (-width/2, -length/2), (width/2, length/2))
    K.paint(ob, crust, lambda c, nz: abs(nz.z) < .80)
    uv = ob.data.uv_layers['UVMap'].data
    for f in ob.data.polygons:
        if f.material_index == 1:
            for li in f.loop_indices:
                p = ob.data.vertices[ob.data.loops[li].vertex_index].co
                uv[li].uv = min(max((p.y+length/2)/length+.12*(abs(f.normal.y) > .7 and p.y > 0), .01), .99), p.z/t*.5+.25
    return [ob]


def _aubergine(path):
    """u from the stem to the blunt end, v around: green stem and calyx, white-lilac neck, purple body."""
    import numpy as np
    h, w = 256, 1024
    u, v = np.meshgrid((np.arange(w)+.5)/w, (np.arange(h)+.5)/h)
    streak = T._noise(h, w, (40, 3), 4)
    rgb = T._mix([.90, .86, .84], [.42, .13, .37], np.clip((u-.27+.10*(streak-.5))*3.2, 0, 1))
    rgb = T._mix(rgb, np.broadcast_to([.30, .07, .27], rgb.shape), np.clip((u-.62)*1.6, 0, .7))
    tooth = .20+.055*np.abs((v*5) % 1-.5)*2
    green = T._mix([.62, .70, .42], [.50, .60, .30], streak)
    rgb = np.where((u < tooth)[..., None], green, rgb)
    return T._save(path, rgb*(.96+.08*T._noise(h, w, (60, 60), 2))[..., None])


@K.model
def aubergine(length=.150, width=.043):
    """Eggplant lying along x on z = 0, its stem towards -x; a little wider than tall, so it lies still."""
    skin = K.material('aubergine', rough=.24, image=_aubergine(K.TEX/'aubergine.jpg'))
    r = width/2
    shape = [(0, .0), (.002, .16), (.05, .18), (.085, .20), (.10, .36), (.13, .50), (.20, .60), (.32, .70), (.48, .84),
             (.62, .94), (.75, 1.), (.85, .965), (.92, .84), (.965, .62), (.99, .33), (1, .0)]
    line = K.smooth([(s, q, 0) for s, q in shape[1:-1]], 4)
    n, loops = 48, []
    bend = lambda s: .0045*(1-(2*s-1)**2)-.004*max(0, .12-s)/.12
    for p in line:
        s, q = p.x, max(p.y, .02)*r
        loops.append([((s-.5)*length, bend(s)+1.05*q*cos(2*pi*k/n), .92*(q*sin(2*pi*k/n)+r)) for k in range(n)])
    ob = K.fit_uv(K.loft('aubergine', loops, skin), (-length/2, -r), (length/2, r))
    uv = ob.data.uv_layers['UVMap'].data
    for f in ob.data.polygons:
        q = [ob.data.vertices[ob.data.loops[i].vertex_index].co for i in f.loop_indices]
        an = [(atan2(c.z-.92*r, c.y-bend(c.x/length+.5))/(2*pi)) % 1 for c in q]
        if max(an)-min(an) > .5:
            an = [x+1 if x < .5 else x for x in an]
        for i, c, x in zip(f.loop_indices, q, an):
            uv[i].uv = min(max(c.x/length+.5, .002), .998), x
    return [ob]


def _tuber(path):
    """Smooth yellow potato skin with faint blotches and a few eyes."""
    import numpy as np
    n = 1024
    r = np.random.default_rng(12)
    blot = .6*T._noise(n, n, (6, 8), 4)+.4*T._noise(n, n, (50, 50), 3)
    rgb = T._mix([.90, .60, .22], [.74, .43, .12], np.clip(1.4*(blot-.25), 0, 1))
    y, x = np.mgrid[0:n, 0:n]
    for cx, cy, a in zip(r.random(26)*n, (.1+.8*r.random(26))*n, 5+7*r.random(26)):
        rgb *= (1-.38*np.exp(-(((x-cx)/(2.2*a))**2+((y-cy)/a)**2)))[..., None]
    return T._save(path, rgb)


@K.model
def potato(length=.080, width=.0589, height=.052, flat=.001):
    """Lumpy yellow potato lying along x on z = 0, on a small flat spot where `flat` is taken off its underside; `width` across y."""
    skin = K.material('potato_skin', rough=.38, image=_tuber(K.TEX/'potato.jpg'))
    n, m, pts = 56, 40, []
    for i in range(1, m):
        a = pi*i/m
        row = []
        for k in range(n):
            b = 2*pi*k/n
            c = (-cos(a), sin(a)*cos(b), sin(a)*sin(b))
            q = 1+.035*sin(2.3*c[0]+1.7*c[1]+.5)+.030*sin(3.9*c[0]-3.1*c[2]+1.)+.022*sin(5.2*c[1]+4.1*c[2]+2*c[0])
            for d, s in (((.55, .35, .76), .10), ((-.62, -.20, .76), .08), ((.1, .5, .86), .05)):      # dents
                e = sum((u-v)**2 for u, v in zip(c, d))
                q -= s*2.7182818**(-e/.030)
            row.append([q*v for v in c])
        pts.append(row)
    lo = [min(p[j] for row in pts for p in row) for j in range(3)]
    hi = [max(p[j] for row in pts for p in row) for j in range(3)]
    size, base = (length, width, height), (-length/2, -width/2, 0)
    loops = [[tuple(base[j]+size[j]*(p[j]-lo[j])/(hi[j]-lo[j]) for j in range(3)) for p in row] for row in pts]
    loops = [[(x, y, max(z, flat)-flat) for x, y, z in row] for row in loops]
    ob = K.loft('potato', loops, skin)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        q = [ob.data.vertices[ob.data.loops[i].vertex_index].co for i in f.loop_indices]
        an = [(atan2(c.z-height/2, c.y)/(2*pi)) % 1 for c in q]
        if max(an)-min(an) > .5:
            an = [x+1 if x < .5 else x for x in an]
        for i, c, x in zip(f.loop_indices, q, an):
            uv[i].uv = x, c.x/length+.5
    return [ob]


def _berry(path):
    """u around, v from the calyx to the tip: glossy red with sunken yellow seeds, paler at the top."""
    import numpy as np
    h, w = 512, 1024
    v, u = np.meshgrid((np.arange(h)+.5)/h, (np.arange(w)+.5)/w, indexing='ij')
    rgb = T._mix([.80, .10, .07], [.62, .03, .035], T._noise(h, w, (8, 8), 4))
    rgb = T._mix(rgb, np.broadcast_to([.90, .55, .42], rgb.shape), np.clip((.10-v)*9, 0, .8))
    for row in range(9):
        y = .10+.095*row
        n = max(5, round(15*sin(pi*(.28+.62*(1-y)))))
        for k in range(n):
            x = ((k+.5*(row % 2))/n) % 1
            dx = np.minimum(np.abs(u-x), 1-np.abs(u-x))*w/h*1.0
            d = np.hypot(dx/.011, (v-y)/.020)
            rgb = T._mix(rgb, np.broadcast_to([.42, .01, .02], rgb.shape), np.clip(1.9-d, 0, 1)*.75)
            rgb = T._mix(rgb, np.broadcast_to([.93, .74, .30], rgb.shape), np.clip((1-d)*3, 0, 1))
    return T._save(path, rgb)


@K.model
def strawberry(width=.0236, length=.0275):
    """Strawberry lying along y on z = 0, its green calyx towards +y; `width` across the thickest part."""
    red, green = K.material('berry', rough=.18, image=_berry(K.TEX/'berry.jpg')), K.material('calyx', (.20, .42, .10), .55)
    r = width/2
    h = .86                                              # flatter than wide, with a flat spot below: it lies still
    line = K.smooth([(s, q, 0) for s, q in ((0, .0), (.004, .32), (.03, .62), (.10, .88), (.22, .99), (.34, 1.), (.50, .90),
                      (.66, .70), (.82, .44), (.93, .24), (.985, .10), (1, 0))][1:-1], 4)
    n = 48
    ob = K.loft('strawberry',
                [[(p.y*r*cos(2*pi*k/n), length/2-p.x*length, max(h*(p.y*r*sin(2*pi*k/n)+r), .0009)-.0009) for k in range(n)] for p in line],
                red)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        q = [ob.data.vertices[ob.data.loops[i].vertex_index].co for i in f.loop_indices]
        an = [(atan2((c.z+.0009)/h-r, c.x)/(2*pi)) % 1 for c in q]
        if max(an)-min(an) > .5:
            an = [x+1 if x < .5 else x for x in an]
        for i, c, x in zip(f.loop_indices, q, an):
            uv[i].uv = x, .5-c.y/length
    m, loops = 70, []                                    # one folded leaf star, 1.2 mm thick
    for z, f in ((-.0011, .15), (-.0011, 1), (.0001, 1), (.0001, .15)):
        row = []
        for k in range(m):
            a = 2*pi*k/m
            e = (.42+.40*abs(sin(3.5*a))**1.3)*r*f
            row.append((e*cos(a), length/2+.0009+z-.0028*(e/r)**2*1.3+.0012, h*(e*sin(a)+r)-.0009))
        loops.append(row)
    leaf = K.loft('calyx', loops, green)
    stalk = K.sweep('stalk',
                    K.smooth([(0, length/2-.0028, h*r-.0009), (.0004, length/2+.003, h*r-.0006), (.0014, length/2+.0065, h*r+.0001)], 4),
                    K.circle(.0010, 10), green)
    return [K.join(K.join(ob, leaf), stalk)]


def _kernels(path):
    """u along the ear from its thick end to its tip, v around: rows of glossy yellow kernels."""
    import numpy as np
    h, w, rows, n = 1024, 2048, 16, 40
    r = np.random.default_rng(14)
    v, u = np.meshgrid((np.arange(h)+.5)/h, (np.arange(w)+.5)/w, indexing='ij')
    a = v*rows+.10*np.sin(9*u+2*np.pi*v)
    row = np.floor(a).astype(int) % rows
    b = u*n+r.random(rows)[row]
    x, y = (a % 1)*2-1, (b % 1)*2-1
    dome = np.clip(1-(np.abs(x)**3.2+np.abs(y)**3.2), 0, 1)**.45
    tone = r.random((rows, n+2))[row, np.floor(b).astype(int)]
    rgb = T._mix([.80, .52, .03], [1., .84, .16], dome)*(.93+.10*tone)[..., None]
    glint = np.exp(-(((x+.25)/.28)**2+((y+.3)/.30)**2))*.16
    return T._save(path, rgb+glint[..., None])


@K.model
def corn(width=.0592, length=.160, flat=.0003):
    """Husked ear of corn lying along y on z = 0, `flat` taken off its underside, its tip towards +y; `width` holds over its middle half."""
    skin, r = K.material('corn', rough=.30, image=_kernels(K.TEX/'corn.jpg')), width/2
    line = K.smooth([(s, q, 0) for s, q in ((0, .0), (.003, .40), (.022, .70), (.06, .87), (.12, .955), (.20, 1.),
                      (.40, 1.), (.62, 1.), (.76, .93), (.87, .79), (.945, .60), (.985, .34), (1, 0))][1:-1], 3)
    line = [(p.x, min(p.y, 1.)) for p in line]
    n = 64
    ob = K.loft('corn', [[(q*r*cos(2*pi*k/n), (s-.5)*length, max(q*r*sin(2*pi*k/n)+r, flat)-flat) for k in range(n)] for s, q in line], skin)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        q = [ob.data.vertices[ob.data.loops[i].vertex_index].co for i in f.loop_indices]
        an = [(atan2(c.z+flat-r, c.x)/(2*pi)) % 1 for c in q]
        if max(an)-min(an) > .5:
            an = [x+1 if x < .5 else x for x in an]
        for i, c, x in zip(f.loop_indices, q, an):
            uv[i].uv = min(max(c.y/length+.5, .002), .998), x
    return [ob]


def _raw_meat(path):
    """Lean red meat with a few thin pale veins."""
    import numpy as np
    n = 1024
    soft, grain = T._noise(n, n, (7, 7), 4), T._noise(n, n, (90, 14), 3)
    rgb = T._mix([.62, .085, .055], [.76, .17, .11], .6*soft+.4*grain)
    vein = np.clip(1-np.abs(T._noise(n, n, (4, 6), 5)-.5)/.012, 0, 1)*np.clip((T._noise(n, n, (5, 5), 3)-.42)*5, 0, 1)
    return T._save(path, T._mix(rgb, np.broadcast_to([.90, .55, .46], rgb.shape), .75*vein))


@K.model
def meat_slab(width=.058, length=.062, t=.0235):
    """Square cut of raw beef lying on z = 0, `t` thick between two flat faces, its corners and edges a little uneven."""
    meat = K.material('raw_meat', rough=.28, image=_raw_meat(K.TEX/'raw_meat.jpg'))
    line = K.subdivide(K.rounded_rect((-width/2, -length/2), (width/2, length/2), .007, 6), .004)
    wavy = lambda x, y, z: 1+.018*sin(95*x+60*z+.5)*cos(80*y-70*z)-.012*(z/t-.5)**2*4
    steps = [(.45, 0), (.90, 0), (.955, .0011), (.985, .0034), (1, .0065), (1, t/2), (1, t-.0065), (.985, t-.0034), (.955, t-.0011), (.90, t), (.45, t)]
    ob = K.loft('meat', [[(x*f*wavy(x, y, z), y*f*wavy(x, y, z), z) for x, y in line] for f, z in steps], meat)
    return [K.box_uv(ob, .075)]


@K.model
def cut_bun(width=.0724, length=.066, height=.055):
    """Knife-cut steamed bun on z = 0: a square, plump loaf with a flat underside; `width` across x, widest at a third of its height."""
    dough = K.material('steamed_dough', (.945, .925, .87), .55)
    side = [(.55, 0), (.80, 0), (.885, .035), (.945, .11), (.985, .22), (1, .32), (1, .42), (.985, .54), (.94, .67), (.86, .79), (.73, .89), (.55, .955), (.33, .989), (.12, 1.)]
    line = [(p.x, p.y) for p in K.smooth([(f, z, 0) for f, z in side], 3)]
    square = lambda f, z: [(f*x*width, f*y*length, z*height-.0006*(1-f)) for x, y in _square(56)]
    ob = K.loft('bun', [square(min(f, 1.), max(z, 0) if z > .001 else .0006*(1-f)/height) for f, z in line], dough)
    return [ob]


def _square(n, p=3.4):
    """Outline of a soft unit square."""
    f = lambda c: abs(c)**(2/p)*(1 if c > 0 else -1)/2
    return [(f(cos(2*pi*(k+.5)/n)), f(sin(2*pi*(k+.5)/n))) for k in range(n)]


def _leaf(path):
    """Seen from above, the image centred on the head: pale green leaves with lighter ribs that run out from the middle."""
    import numpy as np
    n = 1024
    y, x = (np.mgrid[0:n, 0:n]+.5)/n*2-1
    r, a = np.hypot(x, y), np.arctan2(y, x)
    soft = T._noise(n, n, (6, 6), 5)
    rgb = T._mix([.80, .90, .50], [.50, .72, .26], np.clip(.75*r+.7*(soft-.5), 0, 1))
    b = a*9/(2*np.pi)+.5*soft+.35*r
    rib = np.clip(1-np.abs(b % 1-.5)/(.05+.05*(1-r)), 0, 1)*np.clip(1.15-r, 0, 1)
    c = (a*9+7*r)*6/(2*np.pi)+2*soft
    vein = np.clip(1-np.abs(c % 1-.5)/.07, 0, 1)*.35*np.clip(r*2-.3, 0, 1)
    return T._save(path, T._mix(rgb, np.broadcast_to([.91, .95, .74], rgb.shape), np.clip(.8*rib+vein, 0, .85)))


@K.model
def lettuce(r=.050, height=.047):
    """Halved head of lettuce, its cut face down on z = 0; the leaves lie over each other in low folds."""
    leaf = K.material('lettuce', rough=.38, image=_leaf(K.TEX/'lettuce.jpg'))
    side = [(.60, 0), (.93, 0), (.975, .03), (1, .10), (.995, .24), (.955, .42), (.87, .60), (.74, .76), (.56, .89), (.35, .97), (.14, 1.)]
    n, line = 90, [(p.x, p.y) for p in K.smooth([(f, z, 0) for f, z in side], 4)]

    def ring(f, z):
        out = []
        for k in range(n):
            a = 2*pi*k/n
            lap = .030*abs(sin(2.5*a+2.2*z))**.6*min(1., z*6)*(1-.8*z)
            out.append((f*r*(1-lap)*cos(a), f*r*(1-lap)*sin(a), max(z, 0)*height))
        return out
    ob = K.loft('lettuce', [ring(f, z if z > .002 else 0) for f, z in line], leaf)
    return [K.fit_uv(ob, (-r*1.02, -r*1.02), (r*1.02, r*1.02))]


def _shrimp_skin(path):
    """u from the head end to the tail, v across: pale pink flesh, orange-red bands at the joints, a red tail."""
    import numpy as np
    h, w = 256, 1024
    v, u = np.meshgrid((np.arange(h)+.5)/h, (np.arange(w)+.5)/w, indexing='ij')
    soft = T._noise(h, w, (4, 14), 3)
    band = np.exp(-(((u/.125+.10*np.sin(2*np.pi*v)) % 1-.5)/.20)**2)
    rgb = T._mix([.95, .80, .70], [.90, .42, .25], np.clip(.75*band*(.55+.9*soft), 0, 1))
    return T._save(path, T._mix(rgb, np.broadcast_to([.80, .20, .11], rgb.shape), np.clip((u-.74)/.10, 0, 1)*.9))


@K.model
def shrimp(t=.016, bend=.0135, arc=235.):
    """Peeled cooked shrimp with its tail, curled up around the origin and lying on z = 0, `t` thick; the head end is at +x."""
    skin, n, m = K.material('shrimp', rough=.25, image=_shrimp_skin(K.TEX/'shrimp.jpg')), 60, 40
    line = K.smooth([(s, a, b) for s, a, b in ((0, .30, .30), (.012, .70, .74), (.04, .93, .95), (.12, 1., 1.), (.45, .97, 1.), (.62, .80, .88), (.74, .56, .62), (.80, .48, .46), (.88, .80, .30), (.96, 1., .22), (1., .80, .16))], 5)
    rings = []
    for p in line:                                       # p: how far along, half width in the plane of the curl and half thickness, both as a share
        a = pi/180*arc*p.x
        r = bend+.0085*max(0, p.x-.70)/.30
        rings.append([])
        for k in range(m):
            c, s = cos(2*pi*k/m), sin(2*pi*k/m)
            q = r+.0074*p.y*abs(c)**.8*(1 if c > 0 else -1)
            rings[-1].append((q*cos(a), q*sin(a), t/2+t/2*p.z*abs(s)**.8*(1 if s > 0 else -1)))
    ob = K.loft('shrimp', rings, skin)
    uv = (ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')).data
    for f in ob.data.polygons:
        for i in f.loop_indices:
            c = ob.data.vertices[ob.data.loops[i].vertex_index].co
            uv[i].uv = min(max((atan2(c.y, c.x)/(2*pi) % 1 if abs(atan2(c.y, c.x)) > .02 else 0)*360/arc, .002), .998), c.z/t
    return [ob]


@K.model
def hen_egg(width=.044, length=.057, flat=.0012, rgb=(.80, .56, .43)):
    """Egg lying along x on z = 0, its blunt end towards -x, with a small `flat` spot below so that it does not roll."""
    n, r = 40, width/2
    line = [((-cos(pi*k/n)+.0)*length/2, sin(pi*k/n)*r*(1-.10*-cos(pi*k/n)-.03*cos(pi*k/n)**2)) for k in range(1, n)]
    top = max(b for _, b in line)
    m, rings = 64, []
    for x, b in line:
        rings.append([(x, b*r/top*cos(2*pi*j/m), max(b*r/top*sin(2*pi*j/m)+r-flat, 0)) for j in range(m)])
    return [K.loft('egg', rings, K.material('egg_shell', rgb, .55))]
