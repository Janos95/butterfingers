"""Things for file_box_in_rack and cup_tower (hard tasks from the recording glove)."""
from math import cos, pi, radians, sin

import bpy
import bmesh
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

from models import kit as K


def _plate(name, outline, holes, t, mat):
    """A flat plate in XY with holes, from z = 0 to t. Outline and holes are lists of points."""
    c = bpy.data.curves.new(name, 'CURVE')
    c.dimensions, c.fill_mode, c.extrude = '2D', 'BOTH', t/2
    for loop in (outline, *holes):
        s = c.splines.new('POLY')
        s.points.add(len(loop)-1)
        for p, q in zip(s.points, loop):
            p.co = (*q, 0, 1)
        s.use_cyclic_u = True
    ob = bpy.data.objects.new(name, c)
    bpy.context.scene.collection.objects.link(ob)
    mesh = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    out = K._object(name, bm, mat)
    return K.move(out, (0, 0, t/2))


def _axes(ob, m):
    """Turn a plate: its x, y, z go to the given directions."""
    from mathutils import Matrix
    ob.data.transform(Matrix([[m[j][i] for j in range(3)]+[0] for i in range(3)]+[[0, 0, 0, 1]]))
    return ob


def _inside(p, loop):
    x, y, c = *p, False
    for (a, b), (d, e) in zip(loop, loop[1:]+loop[:1]):
        if (b > y) != (e > y) and x < (d-a)*(y-b)/(e-b)+a:
            c = not c
    return c


def _off(p, loop):
    q, L = np.array(p), np.array(loop)
    a, b = L, np.roll(L, -1, 0)
    k = np.clip(((q-a)*(b-a)).sum(1)/((b-a)**2).sum(1), 0, 1)
    return np.linalg.norm(a+(b-a)*k[:, None]-q, axis=1).min()


def _print(path, size, lines, back, logo=None):
    im = Image.new('RGB', size, back)
    d = ImageDraw.Draw(im)
    for y, w, h, rgb in lines:
        d.rectangle([size[0]/2-w/2, y, size[0]/2+w/2, y+h], fill=rgb)
    if logo:
        x, y, w, h = logo
        d.rectangle([x, y, x+w, y+h], fill=(168, 38, 52))
        d.text((x+w*.2, y+h*.12), 'FILE', fill=(240, 235, 230), font=ImageFont.load_default(int(h*.7)))
    im.filter(ImageFilter.GaussianBlur(.6)).save(path)
    return path


RIM = ((.2560, .2955), (.2000, .2955), (.1760, .2925), (.1560, .2820), (.1390, .2620), (.1280, .2350), (.1210, .2000),
       (.1150, .1680), (.1040, .1480), (.0800, .1370), (.0400, .1285), (0, .1215))


@K.model
def file_rack(width=.0807, depth=.2560, wall=.0022, web=.0014, pitch=.0165, bar=.0045):
    """Blue plastic magazine rack for one row of files, open in front above 12 cm and at the top. Its front is towards -y, the outside of the front at y = 0, x = 0 in the middle, its foot at z = 0.
    The perforated part of each side wall is thinner than its frame and lies .6 mm behind it on the inside, so that a file leans on the frame."""
    blue, dark = K.material('rack_blue', (.045, .190, .480), .38), K.material('rack_navy', (.030, .110, .330), .45)
    w, t = width/2, wall
    side = [(0, .0), (depth, .0), *[(y*depth/.256, z) for y, z in RIM]]
    # frame: the outline less 8 mm
    n = len(side)
    P = np.array(side)
    def inset(d):
        out = []
        for i in range(n):
            a, b, c = P[i-1], P[i], P[(i+1) % n]
            u, v = (b-a)/np.linalg.norm(b-a), (c-b)/np.linalg.norm(c-b)
            nu, nv = np.array([-u[1], u[0]]), np.array([-v[1], v[0]])
            m = (nu+nv)/(1+nu @ nv)
            out.append(tuple((b+d*m).tolist()))
        return out
    hole = inset(.0085)
    parts = []
    ob = None
    holes, s = [], (pitch-bar)/2
    for i in range(40):
        for k in range(40):
            x, z = .006+pitch*(i+.5), .004+pitch*(k+.5)
            quad = [(x-s-.0018, z-s), (x+s-.0018, z-s), (x+s+.0018, z+s), (x-s+.0018, z+s)]
            if all(_inside(q, hole) and _off(q, hole) > .0012 for q in quad):
                holes.append(quad)
    for sgn in (-1, 1):
        turn = [(0, 1, 0), (0, 0, 1), (1, 0, 0)]
        frame = K.move(_axes(_plate('rack_frame', side, [hole], t, blue), turn), (w-t, 0, 0))
        net = K.move(_axes(_plate('rack_net', inset(.0079), holes, web, blue), turn), (w-t+.0006, 0, 0))
        wallob = K.join(frame, net)
        if sgn < 0:
            wallob.data.transform(__import__('mathutils').Matrix.Diagonal((-1, 1, 1, 1)))
            bm = bmesh.new()
            bm.from_mesh(wallob.data)
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
            bm.to_mesh(wallob.data)
            bm.free()
        ob = wallob if ob is None else K.join(ob, wallob)
    a = w-t+.0004
    slots = [[(-.030, y-.0019), (.030, y-.0019), (.030, y+.0019), (-.030, y+.0019)] for y in np.linspace(.022, depth-.022, 16)]
    floor = K.move(_plate('rack_floor', [(-a, t*.5), (a, t*.5), (a, depth-t*.5), (-a, depth-t*.5)], slots, .0022, blue), (0, 0, .0012))
    ob = K.join(ob, floor)
    up = [(1, 0, 0), (0, 0, 1), (0, -1, 0)]
    dash = [[(x-.0065, .1015), (x-.0040, .1015), (x+.0050, .0935), (x+.0025, .0935)] for x in np.linspace(-.024, .024, 6)]
    front = K.move(_axes(_plate('rack_front', [(-a, 0), (a, 0), (a, .1215), (-a, .1215)], dash, t, blue), up), (0, t, 0))
    ob = K.join(ob, front)
    ob = K.join(ob, K.box('rack_lip', (-w, -.0008, .1165), (w, t, .1222), blue, .0006, 1))
    hatch = []
    for k in range(9):                                   # slanting slots high up in the back wall
        x0 = -.052+.0115*k
        p = [(x0+(z-.235)*1.1, z) for z in (.235, .275)]
        lo, hi = max(p[0][0], -.027), min(p[1][0], .027)
        if hi-lo > .008:
            z = lambda x: .235+(x-x0)/1.1
            hatch.append([(lo, z(lo)-.0026), (hi, z(hi)-.0026), (hi, z(hi)+.0026), (lo, z(lo)+.0026)])
    oval = lambda z, h: [(.026*cos(2*pi*k/28), z+h*sin(2*pi*k/28)) for k in range(28)]
    pill = [(sx*.021+.0055*cos(radians(b)), .098+.0055*sin(radians(b))) for sx, b0 in ((1, -90), (-1, 90)) for b in np.linspace(b0, b0+180, 9)]
    back = K.move(_axes(_plate('rack_back', [(-a, 0), (a, 0), (a, .2955), (-a, .2955)], [*hatch, oval(.196, .011), oval(.147, .0095), pill], t, dark), up),
                  (0, depth, 0))
    ob = K.join(ob, back)
    card = K.box('rack_card', (-.0285, -.0004, .018), (.0285, .0004, .076), K.material('rack_card', rough=.5, image=_print(K.TEX/'shelves_rack_card.png', (384, 392), [(48, 190, 16, (120,
            124, 132)), (104, 270, 9, (150, 152, 158)), (132, 280, 9, (150, 152, 158)), (188, 280, 9, (150, 152,
            158)), (216, 262, 9, (150, 152, 158)), (330, 60, 14, (120, 124, 132))], (206, 206, 210))))
    K.fit_uv(card, (-.0285, .018), (.0285, .076), (0, 2))
    return [K.join(ob, card)]


@K.model
def pale_file_box(width=.0358, depth=.2355, height=.3180):
    """Stiff pale yellow plastic file box, standing on its short side: its spine towards -y at y = 0, x = 0 in the middle, z = 0 below. The spine carries a grey card from 12 cm up.
    Its two broad faces have points every 5 mm where a hand takes hold."""
    pvc, band = K.material('file_yellow', (.800, .790, .420), .32), K.material('file_yellow_top', (.780, .775, .390), .4)
    w = width/2
    ob = K.box('file_box', (-w, 0, 0), (w, depth, height), pvc, .0016, 2)
    groove = K.box('lid_line', (-w-.01, -.01, height-.0125), (w+.01, .0006, height-.0117), band)
    K.cut(ob, groove)
    for sgn in (-1, 1):                                  # points where the jaws close
        for y in np.arange(.006, .078, .0055):
            bm = bmesh.new()
            bm.from_mesh(ob.data)
            fs = [f for f in bm.faces if f.normal.x*sgn > .9]
            es = {e for f in fs for e in f.edges}
            bmesh.ops.bisect_plane(bm, geom=[*fs, *es, *{v for f in fs for v in f.verts}], plane_co=(0, y, 0), plane_no=(0, 1, 0), dist=1e-6)
            bm.to_mesh(ob.data)
            bm.free()
        for z in np.arange(.140, .232, .0055):
            bm = bmesh.new()
            bm.from_mesh(ob.data)
            fs = [f for f in bm.faces if f.normal.x*sgn > .9 and f.calc_center_median().y < .0775]
            es = {e for f in fs for e in f.edges}
            bmesh.ops.bisect_plane(bm, geom=[*fs, *es, *{v for f in fs for v in f.verts}], plane_co=(0, 0, z), plane_no=(0, 0, 1), dist=1e-6)
            bm.to_mesh(ob.data)
            bm.free()
    W, H = 256, 1700
    im = _print(K.TEX/'shelves_spine.png', (W, H),
                [(60, 110, 8, (150, 152, 158)), (1580, 150, 7, (120, 122, 128)), (1606, 160, 7, (140, 142, 148)), (1628, 160, 7, (140, 142, 148))],
                (190, 194, 200), (86, 1490, 84, 46))
    card = K.box('spine_card', (-w+.0052, -.0003, .1235), (w-.0052, .0004, height-.0150), K.material('spine_card', rough=.28, image=im))
    K.fit_uv(card, (-w+.0052, .1235), (w-.0052, height-.0150), (0, 2))
    ob = K.join(ob, card)
    for sgn in (-1, 1):
        sticker = K.box('sticker', (sgn*w-.0003, .100, .170), (sgn*w+.0003, .160, .245), K.material('file_sticker', (.62, .64, .68), .22))
        ob = K.join(ob, sticker)
    return [ob]


@K.model
def file_white_desk(width=.975, depth=1.0, height=.735, t=.028):
    """White desk with a white steel frame and legs that slant outwards; its top at z = 0, the origin at the middle of the near edge, the desk reaches towards +y."""
    top, leg = K.material('desk_white', (.80, .83, .85), .30), K.material('desk_leg_white', (.84, .85, .85), .4)
    w = width/2
    slab = K.box('desk_top', (-w, 0, -t), (w, depth, 0), top, .0015, 2)
    K.bisect(slab, np.array([-w, 0, -t]), np.array([w, depth, 0]), .20)
    parts = [slab]
    for i, (sx, y, out) in enumerate(((-1, .050, -.012), (1, .050, -.012), (-1, depth-.050, .012), (1, depth-.050, .012))):
        x = sx*(w-.050)
        q = lambda cx, cy, r, z: [(cx+a*r, cy+b*r, z) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        parts.append(K.loft(f'desk_leg_{i}', [q(x+sx*.012, y+out, .024, -height), q(x, y, .030, -t-.0002)], leg))
    for i, y in enumerate((.055, depth-.055)):
        parts.append(K.box(f'desk_bar_{i}', (-w+.0815, y-.015, -t-.0402), (w-.0815, y+.015, -t-.0002), leg))
    return parts


@K.model
def newspaper_book(size=(.150, .245, .050)):
    """Thick paperback with a white cover printed like a newspaper, lying flat; its middle at x = y = 0."""
    w, d, h = size[0]/2, size[1]/2, size[2]
    r = np.random.default_rng(4)
    im = Image.new('RGB', (600, 980), (214, 213, 214))
    g = ImageDraw.Draw(im)
    for k in range(120):
        x, y = int(r.integers(10, 560)), int(r.integers(10, 960))
        L = int(r.integers(30, 170))
        v = int(r.integers(90, 170))
        g.rectangle([x, y, min(x+L, 590), y+int(r.integers(4, 9))], fill=(v, v, v+4))
    for y, word, s in ((60, 'NEWS', 110), (640, 'JUST', 120), (400, 'DAILY', 70)):
        g.rectangle([30, y, 560, y+s*1.05], fill=(216, 215, 216))
        g.text((50, y), word, fill=(70, 70, 78), font=ImageFont.load_default(s))
    for k in range(6):
        g.rectangle([60+34*k, 250, 76+34*k, 340], fill=(176, 96, 104))
    im.save(K.TEX/'shelves_news.png')
    cover, paper = K.material('news_cover', rough=.45, image=K.TEX/'shelves_news.png'), K.material('book_paper', (.88, .86, .78), .8)
    shell = K.box('news_book', (-w, -d, 0), (w, d, h), cover, .001, 1)
    K.fit_uv(shell, (-w, -d), (w, d))
    K.cut(shell, K.box('news_gap', (-w+.005, -d-.01, .0012), (w+.01, d+.01, h-.0012), cover))
    return [shell, K.box('news_pages', (-w+.0055, -d+.001, .0015), (w-.001, d-.001, h-.0015), paper)]


@K.model
def grey_notebook(size=(.142, .205, .011)):
    """Grey-green notebook lying shut, its spine towards -x."""
    w, d, h = size[0]/2, size[1]/2, size[2]
    cloth, paper = K.material('note_grey', (.36, .45, .47), .6), K.material('book_paper', (.88, .86, .78), .8)
    shell = K.box('note', (-w, -d, 0), (w, d, h), cloth, .001, 1)
    K.cut(shell, K.box('note_gap', (-w+.003, -d-.01, .0011), (w+.01, d+.01, h-.0011), cloth))
    return [shell, K.box('note_pages', (-w+.0034, -d+.0015, .0014), (w-.0015, d-.0015, h-.0014), paper)]


def _lift(c, k):
    return tuple(1-(1-v)*k for v in c)


@K.model
def tower_cup(rgb=(.85, .07, .04), r=.0376, foot=.0246, height=.078, wall=.0004, base=.0008):
    """Thin clear plastic drinking cup, upside down: rolled rim on z = 0, closed foot at the top. The foot is an octagon (foot = to its corners), which turns round towards the rim.
    Walls as thin as the real ones (guess .4 mm)."""
    name = 'tower_%02d%02d%02d' % tuple(round(99*v) for v in rgb)
    deep = K.material(name, rgb, .12, clear=.90)
    pale = K.material(name+'_wall', _lift(rgb, .72), .10, clear=.94)
    n, body = 96, r-.0028
    def ring(q, z, flat):
        out = []
        for k in range(n):
            a = 2*pi*k/n
            f = 1-flat*(1-cos(pi/8)/cos(a % (pi/4)-pi/8))
            out.append((q*f*cos(a), q*f*sin(a), z))
        return out
    side = lambda z: foot+(body-foot)*((height-z)/(height-.0042))
    flat = lambda z: min(1., max(0., (z-.012)/(height*.55)))
    zs = [height-.0036, height-.012, height*.7, height*.55, height*.4, height*.25, .010, .0042]
    sec = [(.0165, height-.0005, 0), (.0172, height, 0), (foot-.0008, height, 1), (foot-.0001, height-.0006, 1),
           (foot, height-.0014, 1), *[(side(z), z, flat(z)) for z in zs]]
    sec += [(r-.0010, .0040, 0), (r-.0002, .0032, 0), (r, .0021, 0), (r-.0003, .0010, 0), (r-.0011, .0002, 0),
            (r-.0020, 0, 0), (r-.0027, .0004, 0), (r-.0030, .0014, 0)]
    sec += [(side(z)-wall, z, flat(z)) for z in reversed(zs)]
    sec += [(foot-.0012, height-base-.0004, 1), (foot-.0022, height-base, 1), (.0170, height-base, 0), (.0163, height-base-.0005, 0)]
    cup = K.loft('tower_cup', [ring(*s) for s in sec], pale)
    return [K.paint(cup, deep, lambda c, m: c.z > height-.0034 or c.z < .0041)]


CLOTH = (-.314, -.105, .390, .597)                       # the cloth on the table, x and y from the place of the hand's zero


def _tower_cloth(path):
    """Pale pink gingham with white rabbits, strawberries and flowers where they lie in the video."""
    k, (x0, y0, x1, y1) = 1500, CLOTH
    w, h = round((x1-x0)*k), round((y1-y0)*k)
    y, x = np.mgrid[0:h, 0:w]/k
    t = .5*((x/.0185 % 2) < 1)+.5*((y/.0185 % 2) < 1)
    a, b = np.array([.915, .895, .915]), np.array([.835, .745, .785])
    im = Image.fromarray(((a+(b-a)*t[..., None])*255).astype(np.uint8))
    line, cream, pink = (150, 112, 128), (238, 232, 234), (214, 120, 136)
    def stamp(px, py, turn, draw):
        s = Image.new('RGBA', (240, 240), (0, 0, 0, 0))
        draw(ImageDraw.Draw(s))
        s = s.rotate(turn, Image.BICUBIC)
        im.paste(s, (round((px-x0)*k)-120, h-round((py-y0)*k)-120), s)
    def rabbit(d):
        for s in (-1, 1):
            d.ellipse((120+s*26-13, 34, 120+s*26+13, 100), fill=cream, outline=line, width=3)
            d.ellipse((120+s*26-6, 46, 120+s*26+6, 84), fill=(228, 176, 186))
        d.rounded_rectangle((66, 78, 174, 168), 38, fill=cream, outline=line, width=3)
        for s in (-1, 1):
            d.ellipse((120+s*22-5, 112, 120+s*22+5, 124), fill=(110, 66, 78))
            d.ellipse((120+s*34-9, 128, 120+s*34+9, 142), fill=(232, 160, 172))
        d.arc((112, 124, 128, 138), 0, 180, fill=line, width=3)
        d.ellipse((150, 126, 192, 168), fill=cream, outline=line, width=3)
    def flower(d):
        for i in range(5):
            u, v = 120+20*cos(2*pi*i/5), 120+20*sin(2*pi*i/5)
            d.ellipse((u-15, v-15, u+15, v+15), fill=(224, 150, 164))
        d.ellipse((108, 108, 132, 132), fill=(240, 214, 214))
    def berry(d):
        d.polygon([(94, 100), (146, 100), (152, 122), (120, 160), (88, 122)], fill=(220, 138, 150))
        for u, v in ((104, 112), (120, 120), (136, 110), (112, 134), (128, 136)):
            d.ellipse((u-3, v-3, u+3, v+3), fill=cream)
    for px, py, turn in ((-.244, .539, -10), (.020, .533, -25), (.192, .543, 5), (-.273, .392, 15), (-.009, .389, 0),
                         (.290, .425, -160), (-.101, .233, 170), (-.261, .087, 25), (.010, .094, 20),
                         (.195, .105, -8), (-.279, -.055, 20), (-.008, -.051, 8), (.303, -.015, -10), (.335, .200, 60)):
        stamp(px, py, turn, rabbit)
    for px, py in ((-.120, .495), (-.216, .188), (.047, .188), (.150, -.040), (.250, .110)):
        stamp(px, py, 20, flower)
    for px, py in ((.294, .536), (-.136, .379), (.140, .330), (-.140, .000)):
        stamp(px, py, 10, berry)
    im.save(path, quality=92)
    return path


@K.model
def white_cloth_table(ground=-.74):
    """White folding table, .80 x .72 m, with the pink cloth on it, whose upper side is z = 0. The cloth hangs over the front edge by 25 mm."""
    white, grey = K.material('fold_table', (.86, .87, .89), .4), K.material('fold_leg', (.62, .63, .66), .4, metal=.6)
    black = K.material('fold_slot', (.03, .03, .035), .6)
    x0, y0, x1, y1 = CLOTH
    top = K.box('table_top', (-.366, -.080, -.0345), (.436, .640, -.0006), white, .012, 3)
    slot = K.box('table_slot', (-.336, .150, -.0010), (-.332, .530, -.0004), black)
    cloth = K.box('table_cloth', (x0, y0+.024, -.0006), (x1, y1, 0), K.material('tower_cloth', rough=.9, image=_tower_cloth(K.TEX/'shelves_tower_cloth.jpg')))
    K.fit_uv(cloth, (x0, y0), (x1, y1), (0, 1))
    hang = K.box('table_hang', (x0, y0+.0228, -.026), (x1, y0+.0242, -.0002), K.material('tower_hem', (.88, .82, .85), .9))
    legs = []
    for x in (-.290, .360):
        for y in (.020, .540):
            legs.append(K.sweep(f'leg_{x}_{y}', [(x, y, ground), (x, y, -.030)], K.circle(.0125, 14), grey))
        legs.append(K.box(f'bar_{x}', (x-.010, .020, ground+.14), (x+.010, .540, ground+.16), grey))
    return [top, slot, cloth, hang, *legs]


@K.model
def clear_beaker():
    """Clear plastic drinks cup with a small red label and a pale green straw in it, standing on z = 0. A stiff thing of its own."""
    clear, green = K.material('beaker_clear', (.95, .96, .97), .08, clear=.94), K.material('beaker_straw', (.45, .85, .50), .3)
    red = K.material('beaker_label', (.42, .10, .10), .5)
    n, h, a, b, t = 72, .095, .0285, .0440, .0008
    side = lambda z: a+(b-.0025-a)*z/h
    sec = [(side(0)-.0015, 0), (side(.0015), .0015), *[(side(z), z) for z in (.012, .025, .045, .065, .080, h-.004)],
           (b, h-.0030), (b, h-.0008), (b-.001, h), (b-.0025, h), (side(h)-t, h-.003),
           *[(side(z)-t, z) for z in (.080, .065, .045, .025, .012, .0022)], (side(0)-.003, .0010)]
    cup = K.loft('beaker', [[(q*cos(2*pi*k/n), q*sin(2*pi*k/n), z) for k in range(n)] for q, z in sec], clear)
    K.paint(cup, red, lambda c, m: .062 < c.z < .082 and abs(c.x+.012) < .0085 and c.y < 0 and m.y < 0)
    straw = K.sweep('beaker_straw', [(-.010, .012, .0045), (-.018, -.020, h+.004), (-.026, -.052, .200)], K.circle(.0030, 10), green)
    return [cup, straw]
