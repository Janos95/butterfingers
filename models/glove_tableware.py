"""Things of the glove recordings N11 to N18 (): orange box and yellow mug, brown bowl and plate on the triangle table, toy blocks and their bucket."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K


from math import ceil

def _grid(ob, step=.0045, axes='xyz'):
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for i in ('xyz'.index(c) for c in axes):
        lo, hi = (f(v.co[i] for v in bm.verts) for f in (min, max))
        n = ceil((hi-lo)/step)
        for k in range(1, n):
            at, normal = [0, 0, 0], [0, 0, 0]
            at[i], normal[i] = lo+(hi-lo)*k/n, 1
            bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], dist=1e-5, plane_co=at, plane_no=normal)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


@K.model
def wide_mug(r=.0520, foot=.0350, height=.078, strap=.0146, inside=(.80, .77, .52)):
    """Wide cream mug, yellow inside, its ear towards +x. Points every 5 mm on the ear, where the jaws hold it."""
    cream, yellow = K.material('glove_cream', (.86, .85, .74), .3), K.material('glove_inside', inside, .35)
    at = lambda z: foot+(r-foot)*(z/height)**.62
    zs = [.006, .016, .028, .042, .056, .068]
    prof = [(0, .0022), (foot-.006, .0022), (foot-.004, 0), (foot-.001, 0)]+[(at(z), z) for z in zs]+[(r, height-.002),
            (r-.0012, height), (r-.0030, height), (r-.0042, height-.002)]
    prof += [(at(z)-.0044, z+.001) for z in zs[:0:-1]]+[(foot-.004, .0065), (0, .006)]
    cup = K.revolve('mug', prof, cream, 64)
    K.paint(cup, yellow, lambda c, n: (c.x*n.x+c.y*n.y < -1e-6 and c.z > .006 or n.z > .7 and c.z < .02) and c.z < height-.001)
    path = K.smooth([(at(.066)-.0028, 0, .0655), (r+.012, 0, .0665), (r+.0265, 0, .060), (r+.0285, 0, .046), (r+.020, 0, .030), (at(.018)-.0028, 0, .018)], 4)
    b = strap/2
    side = [(-b+.001, -.0036), (-b/3, -.0040), (b/3, -.0040), (b-.001, -.0036), (b, -.0024), (b, .0024), (b-.001, .0036),
            (b/3, .0040), (-b/3, .0040), (-b+.001, .0036), (-b, .0024), (-b, -.0024)]
    return [K.join(cup, K.sweep('ear', path, side, cream, (0, 1, 0)))]


def _arcs(path):
    """Top of the orange box: two pressed half circles along its far edge."""
    im = Image.new('RGB', (1024, 746), (204, 104, 62))
    d = ImageDraw.Draw(im)
    for cx in (300, 720):
        d.arc([cx-175, 40, cx+175, 390], 190, 350, fill=(140, 60, 34), width=7)
    im.save(path, quality=95)
    return path


@K.model
def orange_box(size=(.195, .142, .077)):
    """Orange leatherette box, closed, standing like a low step: its flat top is where the mug goes."""
    x, y, h = size[0]/2, size[1]/2, size[2]
    hide, top = K.material('glove_orange', (.76, .37, .20), .5), K.material('glove_orange_top', rough=.5, image=_arcs(K.TEX/'glove_orange_top.jpg'))
    b = K.box('box', (-x, -y, 0), (x, y, h), hide, .003, 3)
    K.paint(b, top, lambda c, n: n.z > .99 and c.z > h-1e-4)
    return [K.fit_uv(b, (-x, -y), (x, y))]


@K.model
def brown_bowl(r=.0665, foot=.0300, height=.046, wall=.0042):
    """Olive-brown bowl, paler inside. Points every 5 mm down from the rim, where the jaws hold it."""
    brown, tan = K.material('glove_brown', (.47, .37, .17), .3), K.material('glove_tan', (.66, .55, .32), .3)
    at = lambda z: foot+(r-foot)*max(0, (z-.003)/(height-.003))**.55
    zs = [.0045, .008, .013, .018, .023, .028, .033, .038, .043]
    prof = [(0, .0016), (foot-.006, .0016), (foot-.004, 0), (foot-.0008, 0),
            (foot, .003)]+[(at(z), z) for z in zs]+[(r, height-.0012), (r-.0011, height), (r-wall+.0011, height),
            (r-wall, height-.0012)]
    prof += [(at(z)-wall-.0003, z+.0012) for z in zs[:1:-1]]+[(at(.0045)-.006, .0062), (0, .0058)]
    b = K.revolve('bowl', prof, brown, 72)
    K.paint(b, tan, lambda c, n: c.x*n.x+c.y*n.y < -1e-6 and c.z > .005 or n.z > .6 and c.z < .020 and (c.x**2+c.y**2)**.5 < foot+.01)
    return [b]


@K.model
def white_plate(r=.0925, height=.014):
    """Plain white plate with a flat well."""
    white = K.material('white_plate', (.90, .90, .89), .3)
    return [K.revolve('plate', [(0, .0012), (r*.55, .0012), (r*.57, 0), (r*.62, 0), (r*.72, .0025), (r-.001, height-.0022),
                                (r, height-.0010), (r-.001, height), (r*.74, .0066), (r*.64, .0050),
                                (0, .0050)], white, 72)]


@K.model
def blue_glass(r=.0368, foot=.0265, height=.140, wall=.0028, rgb=(.52, .74, .86)):
    """Tall drinking glass, built in plain pale blue. Points every 5 mm on its side."""
    m = K.material('blue_glass', rgb, .15)
    at = lambda z: foot+(r-foot)*z/height
    zs = [.004+.005*k for k in range(27)]
    prof = [(0, .0020), (foot-.006, .0020), (foot-.004, 0),
            (foot-.0012, 0)]+[(at(z), z) for z in zs]+[(r-.0002, height-.0008), (r-.0010, height), (r-wall+.0008, height),
            (r-wall, height-.0010), (at(.012)-wall, .013), (at(.010)-wall-.004, .0095), (0, .009)]
    return [K.revolve('glass', prof, m, 56)]


def _triangles(path):
    """White table cover with grey and yellow triangles strewn over it."""
    n = 1536
    im = Image.new('RGB', (n, n), (226, 230, 230))
    d, g = ImageDraw.Draw(im), np.random.default_rng(9)
    tones = [(120, 122, 130), (172, 176, 180), (150, 160, 162), (232, 206, 140), (104, 106, 116)]
    for i in range(9):
        for j in range(9):
            cx, cy, s = (i+.5+g.uniform(-.28, .28))*n/9, (j+.5+g.uniform(-.28, .28))*n/9, g.uniform(38, 74)
            a, k = g.integers(0, 4)*pi/2, int(g.integers(0, 5))
            tri = [(-1, -.8), (1, -.8), (1, .9)]
            d.polygon([(cx+s*(u*cos(a)-v*sin(a)), cy+s*(u*sin(a)+v*cos(a))) for u, v in tri], fill=tones[k])
    im.save(path, quality=95)
    return path


@K.model
def triangle_table(half=(.350, .3375), ground=-.74):
    """Square table with a white top full of grey and yellow triangles, on a black frame; the origin is the middle of its top."""
    a, b = half
    top = K.material('glove_triangles', rough=.45, image=_triangles(K.TEX/'glove_triangles.jpg'))
    white, black = K.material('glove_edge', (.88, .89, .89), .4), K.material('glove_frame', (.05, .05, .055), .45)
    t = K.box('top', (-a, -b, -.022), (a, b, 0), white, .003, 3)
    K.paint(t, top, lambda c, n: n.z > .99 and c.z > -1e-4)
    K.fit_uv(t, (-a, -b), (a, b))
    parts = [t]
    for i, x in enumerate((-a+.06, a-.06)):
        for j, y in enumerate((-b+.06, b-.06)):
            parts.append(K.box(f'leg_{i}{j}', (x-.015, y-.015, ground), (x+.015, y+.015, -.0222), black, .003, 2))
    return parts


@K.model
def glove_block(size=(.055, .030, .030), rgb=(.86, .74, .10)):
    """Painted wooden toy block on z = 0, points every 5 mm."""
    x, y, h = size
    return [_grid(K.box('block', (-x/2, -y/2, 0), (x/2, y/2, h), K.material('glove_paint_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .4), .0010, 2), .005)]


@K.model
def red_arch(size=(.0610, .030, .030), r=.0150, rise=.0120, rgb=(.70, .06, .04)):
    """Red wooden toy bridge: a low arch cut through it along y; points every 5 mm."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    ring = [(-a, 0)]+[(-r*cos(t), rise*sin(t)) for t in np.linspace(0, pi, 11)]+[(a, 0), (a, h), (-a, h)]
    return [_grid(K.extrude('arch', ring, -b, b, K.material('glove_paint_red', rgb, .4), .0008, 2, 'xzy'), .005)]


@K.model
def round_bucket(r=.0761, foot=.0640, height=.125, wall=.0030):
    """Round toy bucket of cardboard: pale outside with a green stripe and a blue-grey label, brown inside."""
    pale, brown, green, blue = K.material('glove_card', (.86, .85, .74), .7), K.material('glove_card_in', (.42, .27, .15), .8), K.material('glove_stripe', (.60, .72, .40), .7), K.material('glove_label', (.58, .64, .70), .6)
    at = lambda z: foot+(r-foot)*z/height
    prof = [(0, .001), (foot-.004, .001), (foot-.003, 0), (foot, 0)]+[(at(z), z) for z in np.linspace(.010, height-.004, 9)]+[(r+.0012, height-.003), (r+.0012, height-.0008), (r, height), (r-wall, height), (r-wall-.0006, height-.002)]
    prof += [(at(z)-wall, z) for z in (.085, .045, .008)]+[(foot-wall-.003, .0050), (0, .0050)]
    b = K.revolve('bucket', prof, pale, 56)
    K.paint(b, brown, lambda c, n: (c.x*n.x+c.y*n.y < -1e-6 or n.z > .9) and c.z < height-.003 and (c.x**2+c.y**2)**.5 < at(c.z)-wall/2)
    K.paint(b, green, lambda c, n: c.x*n.x+c.y*n.y > 0 and .072 < c.z < .086)
    K.paint(b, blue, lambda c, n: c.x*n.x+c.y*n.y > 0 and .020 < c.z < .060 and c.y < -abs(c.x)*.9)
    return [b]


def _wood(path):
    """Pale yellow wood with a fine straight grain."""
    g = np.random.default_rng(4)
    n = 1024
    a = np.repeat(g.normal(size=(n, 1)), n, 1)*.35+np.cumsum(g.normal(size=(n, n)), 1)*.012
    a = (a-a.mean(1, keepdims=True))*.6+np.repeat(np.convolve(g.normal(size=n+40), np.ones(41)/41, 'valid')[:, None], n, 1)*2.2
    im = np.array([226, 196, 122])[None, None]*(1+.035*np.clip(a, -2.5, 2.5))[..., None]
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(path)
    return path


@K.model
def small_plain_table(half=(.243, .250), thick=.024, ground=-.74, r=.030):
    """Small table with round corners, pale yellow wood on dark legs; the origin is the middle of its top."""
    a, b = half
    face = K.material('glove_wood', rough=.45, image=_wood(K.TEX/'glove_wood.png'))
    side, leg = K.material('glove_side_wood', (.86, .74, .46), .5), K.material('glove_legs_wood', (.25, .25, .27), .5)
    t = K.extrude('top', K.rounded_rect((-a, -b), (a, b), r, 8), -thick, 0, side, .002, 2)
    K.paint(t, face, lambda c, n: n.z > .99 and c.z > -1e-4)
    K.fit_uv(t, (-a, -b), (a, b))
    return [t]+[K.box(f'leg_{i}{j}', (i*(a-.07)-.016, j*(b-.07)-.016, ground),
                      (i*(a-.07)+.016, j*(b-.07)+.016, -thick-.0002), leg, .003, 2) for i in (-1, 1) for j in (-1, 1)]


@K.model
def organizer(size=(.174, .165, .083), front=.046, back=.044, split=.070, short=.045, wall=.0045):
    """Brown desk organizer, its middle at the origin: a deep strip along the far side (`back` wide, outside to middle of the wall), a long cell on the left (`split`) and two on the right,
    the near one `short` deep. Its sides fall from the back's height to the low front (-y)."""
    x, y, h = size[0]/2, size[1]/2, size[2]
    wood, edge = K.material('glove_walnut', (.33, .19, .115), .55), K.material('glove_walnut_edge', (.42, .26, .17), .6)
    b = K.extrude('organizer', [(-y, 0), (y, 0), (y, h), (y-back, h), (-y+wall, front), (-y, front)], -x, x, wood, axes='yzx')
    w, f, m = wall, .005, -x+split
    for i, (p, q) in enumerate((((-x+w, y-back+w/2), (x-w, y-w)), ((-x+w, -y+w), (m-w/2, y-back-w/2)),
                                ((m+w/2, -y+short+w/2), (x-w, y-back-w/2)), ((m+w/2, -y+w), (x-w, -y+short-w/2)))):
        K.cut(b, K.box(f'cell_{i}', (*p, f), (*q, h+.05), wood))
    K.paint(b, edge, lambda c, n: n.z > .5 and c.z > front-.002)
    return [b]


def _keys(path):
    """Front of the remote control: grey keys and a red one on black."""
    im = Image.new('RGB', (512, 1060), (46, 47, 51))
    d = ImageDraw.Draw(im)
    d.ellipse([228, 60, 284, 116], fill=(196, 60, 48))
    for i in range(5):
        for j in range(3):
            x, y = 256+(j-1)*78, 210+i*92
            d.rounded_rectangle([x-27, y-19, x+27, y+19], 12, fill=(150, 152, 156))
    im.save(path)
    return path


@K.model
def glove_remote(height=.120, foot=.040, top=.058, depth=.024):
    """Black remote control on its foot: it widens to the top, its front (-y) is bowed, its back nearly flat. Points every 5 mm."""
    black, front = K.material('glove_remote', (.035, .036, .040), .45), K.material('glove_keys', rough=.45, image=_keys(K.TEX/'glove_keys.png'))
    w = lambda z: (foot+(top-foot)*z/height)/2
    zs = [.0015]+list(np.arange(.005, height-.003, .005))+[height-.0015]
    loop = lambda z, k=0.: [(a, b, z) for a, b in K.oval(0, 0, w(z)-k, depth*.60-k, depth*.40-k, 3.2, 40)]
    b = K.loft('remote', [loop(0, .0015)]+[loop(z) for z in zs]+[loop(height, .0015)], black)
    K.paint(b, front, lambda c, n: n.y < -.3)
    return [K.fit_uv(b, (-top/2, 0), (top/2, height), (0, 2))]


@K.model
def black_jug(r=.043, height=.150):
    """Black insulated jug with a cap and a handle towards +x, standing."""
    black, cap = K.material('black_jug', (.045, .046, .050), .45), K.material('glove_jug_cap', (.09, .09, .10), .35)
    j = K.revolve('jug', [(0, 0), (r-.003, 0), (r, .003), (r, height*.66), (r*.80, height*.80), (r*.72, height*.82),
                          (r*.72, height*.97), (r*.66, height), (0, height)], black, 48)
    K.paint(j, cap, lambda c, n: c.z > height*.81)
    path = K.smooth([(r-.004, 0, height*.60), (r+.020, 0, height*.58), (r+.026, 0, height*.40), (r+.018, 0, height*.20), (r-.004, 0, height*.17)], 5)
    return [K.join(j, K.sweep('ear', path, K.oval(0, 0, .009, .004, .004, 2.5, 16), black, (0, 1, 0)))]
