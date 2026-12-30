"""Things on and around the white table of DROID's IRIS lab. Heights are those of the recording: z = 0 is where the arm stands."""
from math import atan2, cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import slab
from models.furniture import _dense
from models.kit import TEX, model


def cut_up(parts, step=.4):
    """Large surfaces in pieces. The search for contacts looks into upright boxes around every few triangles: a wall of two triangles that stands at an angle
    has a box as wide as the room, every edge on the table lies in it, and the list of edges to check overflows (it did: some jaw contacts were lost)."""
    for ob in parts:
        p = np.array([v.co for v in ob.data.vertices])
        if np.sort(np.ptp(p, axis=0))[1] > .5 or np.ptp(p, axis=0).max() > 1.5:
            _dense(ob, p.min(0), p.max(0), step)
    return parts


def _weave(path, light, dark, seed=3):
    n = 768
    f = T._noise(n, n, (190, 190), seed)
    g = T._noise(n, n, (9, 9), seed+1)
    return T._save(path, T._mix(dark, light, np.clip(.55*f+.45*g, 0, 1)))


def _tiles(path):
    """The band inside the bowl: small glazed tiles, each with its own dull colour, between black joints. u around, v up."""
    w, h, n = 2048, 128, 42
    r = np.random.default_rng(12)
    colours = np.array([[.16, .19, .16], [.13, .14, .21], [.20, .15, .11], [.33, .34, .30], [.12, .13, .12], [.22, .24, .20]])
    pick = colours[r.integers(0, len(colours), n)]*r.uniform(.75, 1.2, (n, 1))
    y, x = np.mgrid[0:h, 0:w]
    i = x*n//w
    u = x*n/w % 1
    rgb = pick[i]*(1+.35*(T._noise(h, w, (6, 60), 2)[..., None]-.5))
    joint = (u < .09) | (u > .91) | (y < 13) | (y > h-13)
    return T._save(path, np.where(joint[..., None], np.array([.012, .012, .013]), rgb))


def _oak_ply(path):
    n = 1024
    long, fine = T._noise(n, n, (90, 4), 6), T._noise(n, n, (300, 9), 7)
    return T._save(path, T._mix([.60, .38, .13], [.76, .53, .22], np.clip(.6*long+.4*fine, 0, 1)))


def _cork(path):
    n = 768
    return T._save(path, T._mix([.24, .12, .05], [.42, .24, .11], np.clip(.7*T._noise(n, n, (200, 200), 8)+.3*T._noise(n, n, (40, 40), 9), 0, 1)))


@model
def mosaic_bowl(r=.0997, height=.0525, wall=.0058, lift=0.):
    """Stoneware bowl, 200 mm wide: black rim, a band of small dark tiles inside, beige glaze below, grey-brown outside, on a low foot ring; lift: how much taller that ring is."""
    black, beige, out = K.material('bowl_black', (.012, .012, .013), .16), K.material('bowl_beige', (.50, .43, .22), .14), K.material('bowl_outside', (.17, .145, .125), .5)
    band = K.material('bowl_tiles', rough=.18, image=_tiles(TEX/'bowl_tiles.png'))
    # Inside from the middle to the rim, measured from the table; then the outside down to the foot.
    inside = K.smooth([(0, .0102), (.030, .0103), (.055, .0108), (.070, .0125), (.0785, .0200), (.0830, .0290), (.0872, .0375), (r-wall-.0012, height-.0030)], 4)
    lip = [(r-wall+.0008, height-.0007), (r-wall/2, height), (r-.0008, height-.0008), (r, height-.0030)]
    outside = K.smooth([(r-.0008, height-.010), (r-.0060, height-.0205), (.0845, .0215), (.0720, .0112), (.0560, .0060)], 4)
    foot = [(.0490, .0040), (.0478, .0008), (.0468, 0), (.0430, 0), (.0420, .0008), (.0410, .0030), (0, .0032)]
    line = [(0, .0102)]+[(p[0], p[1]) for p in inside[1:]]+lip+[(p[0], p[1]) for p in outside]+foot
    ob = K.revolve('bowl', [(q, z+lift*(z > .002)) for q, z in line], out, 96)
    low, high = .0315+lift, height-.0035+lift
    K.paint(ob, beige, lambda c, n: c.z > .0095+lift and n.z > .02 and np.hypot(c.x, c.y) < r-wall and c.z <= low)
    K.paint(ob, black, lambda c, n: c.z > high)
    inner = lambda c: np.hypot(c.x, c.y) < .083+(c.z-lift-.029)*.62+.0012
    K.paint(ob, band, lambda c, n: low < c.z <= high and inner(c))
    me = ob.data
    slot = [m.name for m in me.materials].index('bowl_tiles')
    uv = me.uv_layers['UVMap'].data
    for p in me.polygons:
        if p.material_index == slot:
            a = [atan2(me.vertices[me.loops[i].vertex_index].co.y, me.vertices[me.loops[i].vertex_index].co.x)/(2*pi) for i in p.loop_indices]
            a = [x+1 if max(a)-x > .5 else x for x in a]
            for i, x in zip(p.loop_indices, a):
                uv[i].uv = x, min(max((me.vertices[me.loops[i].vertex_index].co.z-low)/(high-low), 0), 1)
    return [ob]


@model
def orange_marker(barrel=.0053, cap=.0061, length=.138, split=.010, proud=0.):
    """Felt pen with a silver barrel, orange cap with a clip (towards -y) and orange end plug. It lies along x, the cap towards +x, origin in the middle of the axis.
    proud: height of a clip that stands free of the cap but for its root."""
    silver, orange = K.material('pen_silver', (.60, .61, .62), .28, .75), K.material('pen_orange', (.90, .15, .02), .38)
    a, b = -length/2, length/2
    body = [(0, a), (barrel-.0012, a), (barrel-.0004, a+.0006), (barrel-.0002, a+.0050)]
    body += [(barrel, x) for x in np.linspace(a+.0055, split-.0002, 10)]
    top = [(cap-.0003, split), (cap, split+.0006)]+[(cap, x) for x in np.linspace(split+.006, b-.012, 5)]+[(cap-.0005, b-.004), (cap-.0018, b-.0006), (cap-.0028, b), (0, b)]
    if proud:
        top[-5:] = [(cap-.0004, b-.010), (cap-.0012, b-.0058), (cap-.0026, b-.0024), (cap-.0044, b-.0004), (0, b)]
    ob = K.revolve('marker', body+top, silver, 32)
    K.paint(ob, orange, lambda c, n: c.z > split-.0001 or c.z < a+.0052)
    if proud:
        ob = K.join(ob, K.box('root', (-.0019, -cap-proud+.0004, split+.005), (.0019, -cap+.0008, split+.010), orange, .0003, 1))
        ob = K.join(ob, K.box('clip', (-.0020, -cap-proud, split+.004), (.0020, -cap-proud+.0014, b-.008), orange, .0004, 1))
    else:
        ob = K.join(ob, K.box('clip', (-.0017, -cap-.0016, split+.004), (.0017, -cap+.0008, b-.006), orange, .0006, 2))
    ob.name = 'marker'
    return [K.move(ob, rot=(0, 90, 0))]


@model
def duct_tape(r=.0765, core=.0400, height=.048):
    """Roll of grey duct tape on a brown paper core."""
    import bmesh
    grey, paper = K.material('duct_grey', (.20, .205, .21), .42), K.material('duct_core', (.23, .085, .05), .7)
    line = [(core, .0006), (core+.0006, 0), (core+.0045, 0), (r-.0010, 0), (r, .0011), (r, height-.0011), (r-.0010, height), (r-.012, height-.0004), (r-.024, height), (core+.0045, height), (core+.0040, height+.0004), (core+.0006, height+.0004), (core, height-.0006)]
    n, bm = 96, bmesh.new()
    rings = [[bm.verts.new((q*cos(2*pi*k/n), q*sin(2*pi*k/n), z)) for q, z in line] for k in range(n)]
    for k in range(n):
        A, B = rings[k], rings[(k+1) % n]
        for i in range(len(A)):
            j = (i+1) % len(A)
            bm.faces.new((A[i], B[i], B[j], A[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = K._object('duct_tape', bm, grey)
    return [K.paint(ob, paper, lambda c, m: np.hypot(c.x, c.y) < core+.0044)]


class Heap:
    """Clothes thrown on a table: a closed lump over an outline that is a star around `mid`, with folds."""

    def __init__(self, outline, mid, h, seed, folds=5, n=160):
        P = np.array([(p[0], p[1]) for p in K.smooth(outline, 12, closed=True)])-mid
        a = np.arctan2(P[:, 1], P[:, 0])
        o = np.argsort(a)
        self.mid, self.h, self.n = np.array(mid), h, n
        self.a = np.linspace(-pi, pi, n, endpoint=False)
        self.r = np.interp(self.a, a[o], np.hypot(*P[o].T), period=2*pi)
        g = np.random.default_rng(seed)
        self.waves = [(g.uniform(9, 26)*np.array([cos(t), sin(t)]), g.uniform(0, 2*pi), g.uniform(.4, 1.)) for t in g.uniform(0, pi, folds)]

    def height(self, x, y):
        d = np.array([x, y])-self.mid
        s = min(np.hypot(*d)/np.interp(atan2(d[1], d[0]), self.a, self.r, period=2*pi), 1)
        w = sum(k*abs(sin(f[0]*x+f[1]*y+p)) for f, p, k in self.waves)/sum(k for _, _, k in self.waves)
        return self.h*(1-s**3.2)**.6*(.50+.62*w)

    def mesh(self, name, mat, rings=22):
        s = 1-np.linspace(0, 1, rings+1)[1:]**1.35*.985
        loops = [[(*(self.mid+(self.r[i]-.004)*np.array([cos(a), sin(a)])), 0.) for i, a in enumerate(self.a)]]
        for q in [1., *s]:
            loop = []
            for i, a in enumerate(self.a):
                x, y = self.mid+q*self.r[i]*np.array([cos(a), sin(a)])
                loop.append((x, y, .0035+self.height(x, y)))
            loops.append(loop)
        ob = K.loft(name, loops, mat)
        return K.box_uv(ob, .12)


def sheet(name, quad, low, thick, mat, n=18):
    """A thin sheet over whatever low(x, y) says is below."""
    import bmesh
    A = np.array(quad, float)
    bm = bmesh.new()

    def grid(up):
        out = []
        for i in range(n+1):
            for j in range(n+1):
                u, v = i/n, j/n
                p = (1-u)*(1-v)*A[0]+u*(1-v)*A[1]+u*v*A[2]+(1-u)*v*A[3]
                out.append(bm.verts.new((p[0], p[1], low(p[0], p[1])+up)))
        return out
    a, b = grid(0), grid(thick)
    m = n+1
    for i in range(n):
        for j in range(n):
            q = i*m+j, (i+1)*m+j, (i+1)*m+j+1, i*m+j+1
            bm.faces.new([b[k] for k in q])
            bm.faces.new([a[k] for k in q[::-1]])
    rim = [i*m for i in range(m)]+[n*m+j for j in range(1, m)]+[i*m+n for i in range(n-1, -1, -1)]+[j for j in range(n-1, 0, -1)]
    for p, q in zip(rim, rim[1:]+rim[:1]):
        bm.faces.new((a[p], a[q], b[q], b[p]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return K._object(name, bm, mat)


@model
def white_square_table(size=(.762, .750), ground=-.725):
    """White square table on a steel column, z = 0 is its top; the corner next to the arm is the origin, x away from the arm."""
    top, edge, steel = K.material('laminate_white', (.86, .875, .90), .32), K.material('laminate_edge', (.72, .73, .74), .5), K.material('column', (.62, .62, .63), .25, .85)
    a, b = size
    t = K.box('top', (0, 0, -.022), (a, b, 0), top, .0012, 2)
    K.paint(t, edge, lambda c, n: abs(n.z) < .6)
    return [t, K.move(K.revolve('column', [(0, -.700), (.030, -.700), (.030, -.0222), (0, -.0222)], steel, 32), (a/2, b/2, 0)),
            K.move(K.revolve('base', [(0, ground), (.24, ground), (.24, ground+.006), (.05, ground+.0245), (0, ground+.0245)], steel, 48), (a/2, b/2, 0))]


@model
def hoodie_and_cloth():
    """Blue hooded jumper, red cloth and paper napkins as they lie in the recording. z = 0 is the table, x and y are the arm's."""
    blue = K.material('jumper', rough=.95, image=_weave(TEX/'jumper_blue.jpg', [.035, .055, .15], [.010, .016, .055]))
    red = K.material('red_cloth', rough=.95, image=_weave(TEX/'cloth_red.jpg', [.58, .075, .05], [.40, .035, .025], 6))
    kraft, tag = K.material('napkin', rough=.9, image=_weave(TEX/'napkin.jpg', [.50, .35, .20], [.42, .285, .155], 9)), K.material('label', (.85, .85, .86), .6)
    jumper = Heap([(.588, .112), (.600, .030), (.594, -.030), (.632, -.120), (.700, -.215), (.757, -.290), (.830, -.268), (.920, -.265), (1.02, -.255), (1.085, -.215), (1.080, -.130),
                   (1.055, -.060), (1.010, .010), (.950, .075), (.870, .160), (.775, .205), (.700, .160), (.640, .145)], (.80, -.06), .062, 4, 7)
    cloth = Heap([(.700, .275), (.765, .250), (.830, .222), (.895, .188), (.965, .112), (1.030, .060), (1.030, .170), (.990, .330), (.965, .440), (.850, .425), (.735, .385), (.690, .330)], (.87, .29), .046, 8, 6)
    parts = [jumper.mesh('jumper', blue), cloth.mesh('red_cloth', red)]
    parts.append(sheet('napkin_a', [(.660, .200), (.508, .245), (.520, .318), (.676, .285)], lambda x, y: .0002, .0030, kraft))
    parts.append(sheet('napkin_b', [(.655, .291), (.524, .319), (.535, .400), (.668, .372)], lambda x, y: .0002, .0042, kraft))
    parts.append(sheet('napkin_c', [(.930, .172), (.800, .262), (.850, .335), (.975, .240)], lambda x, y: .0058+cloth.height(x, y), .0030, kraft))
    parts.append(sheet('label', [(.905, -.135), (.880, -.150), (.873, -.138), (.898, -.123)], lambda x, y: .0052+jumper.height(x, y), .0008, tag, 6))
    return parts


@model
def lab_stand():
    """The arm's black table with a perforated plate, on which the arm is bolted at z = 0, and four clamps."""
    top, plate, hole = K.material('stand_black', (.030, .032, .036), .38), K.material('breadboard', (.016, .016, .018), .45), K.material('hole', (.004, .004, .004), .9)
    orange, steel = K.material('clamp_orange', (.85, .16, .03), .45), K.material('clamp_black', (.02, .02, .022), .5)
    parts = [K.extrude('table', K.rounded_rect((-.62, -.46), (.196, .312), .045), -.045, -.0142, top, .003, 2),
             K.box('plate', (-.21, -.215, -.0140), (.150, .215, -.0006), plate, .001, 2)]
    for i in range(11):
        for j in range(15):
            x, y = -.19+.032*i, -.198+.0283*j
            if x > .10 or abs(y) > .11:
                parts.append(K.move(K.revolve(f'hole_{i}_{j}', [(0, 0), (.0035, 0), (.0035, .0004), (0, .0004)], hole, 10), (x, y, -.0005)))
    for i, y in enumerate((-.10, .09)):
        parts += [K.box(f'clamp_{i}', (.160, y-.012, -.0140), (.232, y+.012, .012), steel, .004, 2), K.box(f'clamp_jaw_{i}', (.120, y-.013, .0002), (.1595, y+.013, .016), orange, .004, 2)]
    parts += [K.box(f'stand_leg_{i}', (x, y, -.836), (x+.05, y+.05, -.0452), top, .003, 1) for i, (x, y) in enumerate(((-.60, -.44), (.11, -.42), (-.60, .24), (.11, .23)))]
    return parts


@model
def white_office(ground=-.838, wall=1.107):
    """The room, turned like the white table: x towards the wall with the cork board, y along it. Two oak tables beside the white one, dark carpet with coloured tiles."""
    white, grey, floor = K.material('office_wall', (.66, .675, .68), .8), K.material('office_back', (.17, .18, .19), .8), K.material('carpet', rough=.98, image=_weave(TEX/'carpet_dark.jpg', [.052, .056, .064], [.022, .024, .029], 14))
    oak = K.material('oak_ply', rough=.33, image=_oak_ply(TEX/'oak_ply.jpg'))
    black, chrome = K.material('chair_black', (.018, .018, .02), .5), K.material('chrome', (.68, .68, .69), .18, .9)
    alu, cork, lamp = K.material('board_frame', (.42, .42, .43), .35, .8), K.material('cork', rough=.9, image=_cork(TEX/'cork.jpg')), K.material('panel_light', (1., .98, .95), .5, emit=9.)
    x0, y0, y1, h = -2.6, -4.2, 3.6, 1.95
    parts = [slab('floor', (x0-.1, y0-.1, ground-.08), (wall+.1, y1+.1, ground), floor, .8, 0),
             K.box('wall_board', (wall, y0, ground), (wall+.1, y1+.1, h), white), K.box('wall_far', (x0-.1, y0-.1, ground), (wall+.1, y0, h), grey),
             K.box('wall_back', (x0-.1, y0, ground), (x0, y1+.1, h), grey), K.box('wall_side', (x0, y1, ground), (wall, y1+.1, h), grey), K.box('ceiling', (x0-.1, y0-.1, h), (wall+.1, y1+.1, h+.08), white)]
    for i, (a, b, rgb) in enumerate((((-.55, 1.02), (-.05, 1.52), (.80, .24, .02)), ((-.05, .52), (.45, 1.02), (.50, .02, .015)), ((-.55, .52), (-.052, 1.018), (.80, .24, .02)),
                                     ((-.75, -1.62), (-.25, -1.12), (.80, .24, .02)), ((-1.25, -2.62), (-.75, -2.12), (.50, .02, .015)))):
        parts.append(K.box(f'tile_{i}', (*a, ground+.0002), (*b, ground+.0012), K.material(f'tile_{"red" if rgb[0] < .6 else "orange"}', rgb, .97)))
    for n, (a, b), z in (('right', (-2.62, -.503), -.099), ('left', (.372, 1.90), -.094)):
        parts.append(slab(f'table_{n}', (.300 if n == 'right' else .165, a, z-.028), (wall-.012, b, z), oak, .9, .003, 1))
        parts += [K.box(f'leg_{n}_{i}', (x, y, ground), (x+.05, y+.05, z-.0282), black, .003, 1) for i, (x, y) in enumerate(((.36, a+.04), (wall-.08, a+.04), (.36, b-.09), (wall-.08, b-.09)))]
    # Board on the wall: the corner next to the arm's right was measured.
    y, z = .018, .068
    parts += [K.box('cork_board', (wall-.0145, y+.018, z+.018), (wall-.0002, 1.50, 1.05), cork), K.box('frame_low', (wall-.020, y, z), (wall-.0002, 1.50, z+.0178), alu, .002, 1), K.box('frame_side', (wall-.020, y, z+.018), (wall-.0002, y+.0178, 1.05), alu, .002, 1)]
    K.box_uv(parts[-3], .5)
    colours = ((.85, .62, .02), (.80, .66, .03), (.10, .25, .10), (.85, .60, .02), (.45, .06, .05), (.86, .66, .04))
    for i, rgb in enumerate(colours):
        p = K.box(f'crayons_{i}', (-.055, -.075, 0), (.055, .075, .012), K.material(f'crayons_{i}', rgb, .45), .001, 1)
        parts.append(K.move(K.move(p, rot=(0, 0, 25+7*i)), (.40+.14*(i % 3), 1.28+.21*(i//3)+.03*(i % 3), -.0938)))
    parts.append(K.box('screen', (wall-.10, 1.98, -.10), (wall-.03, 3.0, .62), black, .004, 2))
    parts.append(K.box('screen_picture', (wall-.1016, 2.02, -.06), (wall-.1002, 2.96, .58), K.material('picture', (.55, .65, .75), .3, emit=.9)))
    # Another white table and black chairs with chrome legs, seen by the second camera.
    parts += [K.box('far_top', (-1.35, -2.75, -.135), (-.60, -2.0, -.113), K.material('laminate_white', (.86, .875, .90), .32), .002, 1), K.box('far_leg', (-1.0, -2.40, ground), (-.95, -2.35, -.1352), chrome)]
    for i, (x, y) in enumerate(((-.62, -1.65), (.02, -1.05), (.02, -1.95), (-1.35, -1.55))):
        parts += [K.box(f'seat_{i}', (x-.21, y-.21, ground+.44), (x+.21, y+.21, ground+.465), black, .010, 3), K.box(f'back_{i}', (x-.24, y-.20, ground+.50), (x-.222, y+.20, ground+.86), black, .008, 3)]
        parts += [K.box(f'chrome_{i}_{k}', (x+a-.008, y+b-.008, ground+.0002), (x+a+.008, y+b+.008, ground+.4398), chrome) for k, (a, b) in enumerate(((-.19, -.19), (.19, -.19), (-.19, .19), (.19, .19)))]
        parts += [K.box(f'post_{i}_{k}', (x-.2218, y+b-.008, ground+.4652), (x-.206, y+b+.008, ground+.80), chrome) for k, b in enumerate((-.15, .15))]
    parts += [K.box(f'light_{i}', (x-.3, y-.6, h-.02), (x+.3, y+.6, h-.001), lamp, .004, 1) for i, (x, y) in enumerate(((.1, -.5), (.1, 1.4), (-1.5, -.5), (-1.5, -2.4), (.1, -2.4)))]
    return cut_up(parts)
