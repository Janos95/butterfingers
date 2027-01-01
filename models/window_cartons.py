"""One old house (DROID TRI 52ca9b6a, October 2023): the white cabinet by the window, the shoe rack in the bedroom, the living room."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T


def _shell(X, Y, ground, h, wall, floor, lamps=((0., 0.),), size=.35, glow=11.):
    """Floor, ceiling, four walls and lamps under the ceiling. X, Y: from, to."""
    m, c = K.material(*wall), K.material('carton_ceiling', (.88, .87, .84), .9)
    lamp = K.material('carton_lamp', (1., .96, .88), .6, emit=glow)
    out = [K.slab('floor', (X[0]-.1, Y[0]-.1, ground-.08), (X[1]+.1, Y[1]+.1, ground), floor, 1.2, 0),
           K.box('ceiling', (X[0]-.1, Y[0]-.1, h), (X[1]+.1, Y[1]+.1, h+.08), c)]
    z = ground+.0002, h-.0002
    out += [K.box('wall_far', (X[1], Y[0]-.1, z[0]), (X[1]+.1, Y[1]+.1, z[1]), m), K.box('wall_near', (X[0]-.1, Y[0]-.1, z[0]), (X[0], Y[1]+.1, z[1]), m),
            K.box('wall_left', (X[0]+.0002, Y[1], z[0]), (X[1]-.0002, Y[1]+.1, z[1]), m),
            K.box('wall_right', (X[0]+.0002, Y[0]-.1, z[0]), (X[1]-.0002, Y[0], z[1]), m)]
    out += [K.box(f'lamp_{i}', (x-size/2, y-size/2, h-.05), (x+size/2, y+size/2, h-.01), lamp, .01, 1) for i, (x, y) in enumerate(lamps)]
    return out


def _dark_table(path):
    """Brown varnished boards with fine grain along u."""
    h, w = 768, 1536
    f, g = T._noise(h, w, (90, 4), 4), T._noise(h, w, (12, 3), 4)
    c = T._mix([.165, .075, .040], [.345, .180, .095], np.clip(.6*f+.45*g, 0, 1))
    return T._save(path, c)


@K.model
def black_clamp():
    """Black C clamp of a camera rig, 128 mm tall, standing on its lower arm: back, two arms, a steel screw with a star knob on top. One rigid body; the screw's axis is the origin, the back at -y."""
    black, knob = K.material('black_clamp', (.035, .035, .038), .42), K.material('carton_knob', (.022, .022, .024), .55)
    steel = K.material('carton_steel', (.60, .60, .60), .3, .85)
    W, back, front = .0235, -.026, .026
    arms = [K.box('back', (-W, back, 0), (W, back+.012, .071), black, .0015, 1), K.box('foot', (-W, back+.0118, 0), (W, front-.004, .011), black, .0015, 1),
            K.extrude('arm',
                      [(-W, back+.0118), (W, back+.0118), (W, front-.012), (W-.010, front), (-W+.010, front), (-W, front-.012)],
                      .059, .071, black, .0012, 1)]
    screw = K.revolve('screw', [(0, .036), (.0045, .036), (.0045, .101), (0, .101)], steel, 20)
    plate = K.revolve('plate', [(0, .029), (.0145, .029), (.0155, .031), (.0155, .035), (.0145, .0368), (0, .0368)], black, 28)
    # star knob: a circle with four hollows; rings every 5 mm for the jaws
    n, ring = 72, []
    for z, f in ((.0990, .93), (.1005, 1.), (.105, 1.), (.110, 1.), (.115, .985), (.120, .90), (.123, .76), (.1245, .50)):
        o = []
        for k in range(n):
            t = 2*pi*k/n
            d = abs((t+pi/4) % (pi/2)-pi/4)              # 0 in the middle of a lobe, 45 degrees in the middle of a hollow
            r = .0225-.0055*max(0., 1-((pi/4-d)/.42)**2)
            o.append((f*r*cos(t), f*r*sin(t), z))
        ring.append(o)
    star = K.loft('knob', ring, knob)
    out = arms[0]
    for o in (*arms[1:], plate, screw, star):
        out = K.join(out, o)
    return [out]


def _gorilla(path):
    """Cover of a picture book: white, a dark ape with an orange crown at the foot of the page, a line of grey bars where the title stands."""
    from PIL import Image, ImageDraw
    w, h = 700, 840
    im = Image.new('RGB', (w, h), (232, 231, 226))
    d = ImageDraw.Draw(im)
    for i, x in enumerate(range(120, 560, 44)):
        if i not in (3,):
            d.rectangle([x, 120, x+28, 168], fill=(60, 60, 62))
    d.rectangle([250, 200, 450, 212], fill=(120, 120, 120))
    d.polygon([(0, 840), (0, 640), (110, 520), (260, 470), (520, 500), (650, 560), (700, 680), (700, 840)], fill=(24, 26, 30))
    d.polygon([(0, 840), (0, 640), (110, 520), (180, 500), (150, 840)], fill=(40, 62, 84))
    d.ellipse([190, 300, 510, 640], fill=(196, 160, 110))
    d.pieslice([200, 270, 500, 560], 180, 360, fill=(206, 84, 26))
    d.rounded_rectangle([255, 410, 460, 520], 40, fill=(52, 50, 50))
    d.ellipse([290, 430, 330, 465],
                        fill=(190, 140, 60))
    d.ellipse([385, 430, 425, 465], fill=(190, 140, 60))
    d.rounded_rectangle([290, 520, 425, 610], 40, fill=(110, 104, 100))
    for x in range(80, 640, 40):
        d.rectangle([x, 740, x+26, 784], fill=(190, 188, 182))
    im.save(path)
    return path


@K.model
def window_room(ground=-.9105, h=1.45):
    """White built-in cabinet under a window: thick white counter, a glazed door and open shelves below, on the counter sheets of paper, a picture book, a flat brown carton with a crayon box on it. x points into the
    wall (the counter reaches from .360 to .845), y along it to the left wall at .63; z = 0 the counter's top."""
    paint, wall = K.material('carton_paint', (.84, .82, .75), .45), ('carton_grey_wall', (.62, .60, .53), .9)
    sheet = K.material('carton_sheet', (.93, .93, .95), .8)
    dark, carton = K.material('carton_pane', (.07, .08, .075), .25), K.material('carton_carton', (.62, .36, .18), .75)
    frame = K.material('carton_window_frame', (.88, .87, .83), .5)
    f, b, L, R = .360, .845, .630, -1.45
    parts = [K.box('counter', (f, R, -.040), (b-.0003, L-.0003, 0), paint, .004, 2),
             K.box('lip', (f+.012, R, -.0705), (f+.030, L-.0003, -.0403), paint, .003, 1),
             K.box('carcass_back', (b-.03, R, ground+.001), (b-.0004, L-.0004, -.0403), paint),
             K.box('plinth', (f+.05, R, ground+.0003), (b-.031, L-.0004, ground+.08), paint)]
    # glazed door from the left wall to y = .02, open shelves right of it
    parts += [K.box('stile_wall', (f+.012, .56, ground+.081), (f+.034, L-.0004, -.0709), paint),
              K.box('post', (f+.012, -.045, ground+.081), (f+.055, .02, -.0709), paint, .002, 1)]
    parts += [K.box('pane', (f+.030, .0205, ground+.082), (f+.034, .5595, -.0712), dark)]
    for i, y in enumerate((.505, .335, .185, .0207)):
        parts.append(K.box(f'door_v{i}', (f+.010, y, ground+.083), (f+.0296, y+(.052 if i in (0, 3) else .026), -.0715), paint, .002, 1))
    parts += [K.box(f'door_h{i}', (f+.0135, .0215, z), (f+.0290, .5555, z+(.05 if i in (0, 3) else .026)), paint, .002,
                    1) for i, z in enumerate((-.1220, -.32, -.52, ground+.084))]
    parts += [K.box(f'shelf_{i}', (f+.03, R, z), (b-.0303, -.0455, z+.018), paint, .002, 1) for i, z in enumerate((-.30, -.52, ground+.0803))]
    parts += [K.box('shelf_side', (f+.012, -.72, ground+.081), (f+.055, -.665, -.0709), paint, .002, 1)]
    for i, (y, z, w, hh, c) in enumerate(((-.20, -.2818, .19, .17, (.22, .27, .36)),
            (-.42, -.2818, .20, .07, (.66, .16, .10)), (-.25, -.5018, .30, .08, (.70, .20, .10)),
            (-.52, -.5018, .16, .12, (.16, .16, .30)), (-.30, ground+.0985, .34, .15, (.72, .62, .16)))):
        parts.append(K.box(f'toy_{i}', (f+.08, y-w/2, z), (f+.33, y+w/2, z+hh), K.material(f'carton_toy_{i}', c, .6), .004, 1))
    # paper, as four sided sheets on the counter: corners in the arm's frame turned into this one
    c, s = cos(radians(22.2)), sin(radians(22.2))
    into = lambda x, y: (c*x-s*y, s*x+c*y)
    parts.append(K.extrude('sheet_a', [into(*p) for p in ((.449, -.167), (.704, -.258), (.777, -.055), (.522, .036))], .0002, .0011, sheet))
    # room
    X, Y = (-2.3, b), (-2.4, L)
    parts += _shell(X, Y, ground, h, wall, K.material('carton_floor', rough=.4, image=T.planks(K.TEX/'planks.jpg')), ((-.35, -.35), (-1.4, -1.5)), .4, 9.)
    sky = K.material('carton_daylight', (.90, .95, 1.), .4, emit=2.6)
    for i, (y0, y1) in enumerate(((-.62, .16), (-1.50, -.74))):
        parts += [K.box(f'sky_{i}', (b-.006, y0, .16), (b-.0004, y1, 1.10), sky)]
        parts += [K.box(f'jamb_{i}{j}', (b-.028, y, .10), (b-.0004, y+.055, 1.16), frame, .003, 1) for j, y in enumerate((y0-.055, y1))]
        parts += [K.box(f'rail_{i}{j}', (b-.028, y0+.0003, z), (b-.0004, y1-.0003, z+w), frame, .003,
                        1) for j, (z, w) in enumerate(((.1006, .06), (.62, .04), (1.10, .06)))]
        parts.append(K.box(f'blind_{i}', (b-.040, y0+.01, .95), (b-.0290, y1-.01, 1.14), K.material('carton_blind', (.80, .80, .78), .7), .003, 1))
    parts.append(K.box('sill', (b-.075, -1.56, .078), (b-.0004, .22, .0995), frame, .004, 1))
    return parts


@K.model
def gorilla_book(size=(.193, .162, .011)):
    """Thin picture book with an ape on its white cover, lying flat; x towards its head."""
    cover, pages = K.material('carton_cover', rough=.3, image=_gorilla(K.TEX/'carton_gorilla.png')), K.material('carton_pages', (.86, .85, .80), .8)
    ob = K.box('book', (-size[0]/2, -size[1]/2, 0), (size[0]/2, size[1]/2, size[2]), pages, .0008, 1)
    K.paint(ob, cover, lambda c, n: n.z > .9)
    K.box_uv(ob)
    uv, me = ob.data.uv_layers['UVMap'].data, ob.data
    for p in me.polygons:
        if p.material_index == len(me.materials)-1:
            for i in p.loop_indices:
                v = me.vertices[me.loops[i].vertex_index].co
                uv[i].uv = .5-v.y/size[1], .5+v.x/size[0]
    return [ob]


@K.model
def carton_box(size=(.31, .21, .058)):
    """Flat printed game carton with a lid."""
    m, p = K.material('carton_game', (.66, .38, .20), .7), K.material('carton_game_print', (.36, .17, .07), .7)
    x, y, z = size[0]/2, size[1]/2, size[2]
    parts = [K.box('box', (-x+.002, -y+.002, 0), (x-.002, y-.002, z-.004), m, .001, 1),
             K.box('lid', (-x, -y, z-.0038), (x, y, z), K.material('carton_game_top', (.18, .36, .33), .6), .001, 1)]
    parts += [K.box(f'print_{i}', (a, y-.0018, .014), (a+.016, y-.0008, .038), p) for i, a in enumerate(np.arange(-.12, .10, .023)) if i != 5]
    return parts


@K.model
def crayon_box(size=(.12, .060, .115)):
    """Open yellow and green box full of crayons, their heads look out."""
    m, g = K.material('carton_crayola', (.84, .66, .05), .6), K.material('carton_crayola_green', (.05, .33, .18), .6)
    x, y, z = size[0]/2, size[1]/2, size[2]
    ob = K.box('box', (-x, -y, 0), (x, y, z), m, .001, 1)
    K.cut(ob, K.box('room', (-x+.002, -y+.002, .003), (x-.002, y-.002, z+.1), m))
    K.paint(ob, g, lambda c, n: c.z < z*.30 and abs(n.z) < .5)
    parts = [ob, K.move(K.box('flap', (-x+.001, -.001, 0), (x-.001, .001, .055), m), (0, y+.003, z-.010), (-18, 0, 0))]
    rng = np.random.default_rng(4)
    cols = ((.50, .05, .05), (.75, .20, .05), (.25, .05, .14), (.05, .20, .10), (.60, .45, .10), (.10, .10, .35))
    for i in range(5):
        for j in range(3):
            c = cols[int(rng.integers(6))]
            parts.append(K.revolve(f'crayon_{i}{j}', [(0, 0), (.0042, 0), (.0042, .100), (.0018, .112), (0, .112)],
                                   K.material(f'carton_wax_{cols.index(c)}', c, .5), 10))
            K.move(parts[-1], (-x+.014+i*.023, -y+.012+j*.018, .0035+float(rng.uniform(0, .010))))
    return parts


@K.model
def window_crayon(rgb=(.78, .72, .08), n=1, name='yellow', length=.090, r=.0042):
    """Wax crayon lying along x, with two black rings and a point at +x. n=2: a pair side by side as one body."""
    m, k = K.material('carton_wax_'+name, rgb, .5), K.material('carton_ring', (.04, .04, .04), .6)
    out = None
    for i in range(n):
        ob = K.revolve('crayon', [(0, 0), (r, 0), (r, .006), (r, .009), (r, .030), (r, .055), (r, length-.021),
                                  (r, length-.018), (r, length-.012), (.0018, length), (0, length)], m, 20)
        K.paint(ob, k, lambda c, nn: abs(nn.z) < .5 and (.0055 < c.z < .0095 or length-.0215 < c.z < length-.0175))
        K.move(ob, (0, 0, -length/2))
        K.move(ob, (0, (i-(n-1)/2)*(2*r-.0002), r), (0, 90, 0))
        out = ob if out is None else K.join(out, ob)
    return [out]


@K.model
def wood_man():
    """Toy of plain wood: an arch block with a round painted peg fixed on top, 62 mm long, 46 mm high. Origin under it."""
    wood, green = K.material('carton_beech', (.76, .56, .34), .6), K.material('carton_peg_green', (.42, .50, .16), .5)
    red = K.material('carton_peg_red', (.62, .22, .12), .5)
    arch = [(-.031, 0), (-.017, 0)]+[(.017*sin(t), .015*cos(t)) for t in np.linspace(-pi/2, pi/2, 11)[1:-1]]+[(.017, 0),
            (.031, 0)]+[(.031*cos(t), .006+.022*sin(t)) for t in np.linspace(0, pi, 15)]
    ob = K.extrude('arch', arch, -.0100, .0100, wood, .0006, 1, axes='xzy')
    peg = K.revolve('peg', [(0, .024), (.0075, .024), (.0088, .030), (.0110, .034), (.0125, .040), (.0110, .0455), (.0070, .0485), (0, .049)], green, 24)
    K.paint(peg, red, lambda c, n: c.z > .0445)
    return [K.join(ob, peg)]


@K.model
def window_wood_block():
    """Three wooden prisms glued to a zigzag, 60 x 20 x 20 mm, lying."""
    wood = K.material('carton_beech', (.76, .56, .34), .6)
    return [K.extrude('block',
                      [(-.030, 0), (.030, 0), (.030, .008), (.020, .020), (.010, .010), (0, .020), (-.010, .010), (-.020, .020), (-.030, .008)],
                      -.010, .010, wood, .0006, 1, axes='xzy')]


def _remote_face(path):
    """Keys of a remote control as a picture: the coloured rows at the left end (u = 0)."""
    from PIL import Image, ImageDraw
    w, h = 1080, 376
    im = Image.new('RGB', (w, h), (17, 17, 18))
    d = ImageDraw.Draw(im)
    for i in range(6, 22):
        for j in range(4):
            x, y = 40+i*47, 45+j*82
            c = (60, 60, 62) if (i+j) % 5 else (150, 150, 148)
            if i in (11, 12) and j in (1, 2):
                c = (188, 186, 180)
            d.rounded_rectangle([x, y, x+30, y+44], 6, fill=c)
    im.save(path)
    return path


@K.model
def window_remote(L=.136, W=.047, h=.0185, pad=(.0030, .0440), travel=.0030):
    """Black remote control lying on its back, 136 x 47 x 19 mm. The keys at its -x end (a white, a grey and two green ones, then yellow, violet, red, green) sit on one soft mat, the part 'keys',
    which gives way by 3 mm under a finger and springs back."""
    face = K.material('carton_remote_face', rough=.45, image=_remote_face(K.TEX/'window_remote.png'))
    black = K.material('window_remote', (.022, .022, .024), .4)
    out = [(-L/2+.004, -W/2), (L/2-.004, -W/2), (L/2, -W/2+.006), (L/2, W/2-.006), (L/2-.004, W/2), (-L/2+.004, W/2), (-L/2, W/2-.006), (-L/2, -W/2+.006)]
    b = K.loft('body',
               [[(x*f, y*g, z) for x, y in out] for f, g, z in ((.94, .84, 0), (.985, .95, .004), (1., 1., .011), (.995, .985, h-.0006), (.99, .975, h))],
               black)
    x0, x1, y1 = -L/2+pad[0], -L/2+pad[1], W/2-.0022
    K.cut(b, K.box('well', (x0-.0006, -y1-.0006, h-.0052), (x1+.0006, y1+.0006, h+.02), black))
    K.paint(b, face, lambda c, n: n.z > .9 and c.z > h-.001)
    K.box_uv(b)
    uv, me = b.data.uv_layers['UVMap'].data, b.data
    for p in me.polygons:
        if p.material_index == len(me.materials)-1:
            for i in p.loop_indices:
                v = me.vertices[me.loops[i].vertex_index].co
                uv[i].uv = .5+v.x/L, .5+v.y/W
    base, top = h-.0016, h+.0010
    m = K.box('keys', (x0, -y1, base), (x1, y1, top), K.material('carton_mat', (.030, .030, .032), .6), .0005, 1)
    nx, ny = 4, 4
    colours = [[(.70, .70, .68), (.35, .35, .36), (.02, .45, .32), (.02, .45, .32)],
               [(.80, .62, .08), (.34, .32, .62), (.72, .08, .05), (.02, .36, .24)], [(.12, .12, .13)]*4,
               [(.12, .12, .13), (.60, .60, .60), (.12, .12, .13), (.60, .60, .60)]]
    for i in range(nx):
        for j in range(ny):
            cx, cy = x0+(i+.5)*(x1-x0)/nx, y1-(j+.5)*2*y1/ny
            c = colours[i][j]
            m = K.join(m, K.box('key', (cx-.0036, cy-.0044, top-.0006), (cx+.0036, cy+.0044, top+.0018),
                                K.material('carton_key_%d_%d' % (i, j) if i < 2 else 'carton_key_%d' % round(c[0]*100), c, .5),
                                .0005, 1))
    return [b, m], {'keys': dict(joint='slide', axis=[0., 0., 1.], limits=[-travel, 0.], q0=0., stiffness=80., rest=.004)}


def _wheel(path):
    """Board of a spinner: six fields in dark red, blue and yellow, each with carrots, an orange rim."""
    from PIL import Image, ImageDraw
    n = 640
    im = Image.new('RGB', (n, n), (206, 88, 24))
    d = ImageDraw.Draw(im)
    cols = ((214, 168, 48), (74, 24, 26), (70, 150, 168), (214, 168, 48), (74, 24, 26), (70, 150, 168))
    for i, c in enumerate(cols):
        d.pieslice([24, 24, n-24, n-24], i*60, (i+1)*60, fill=c, outline=(206, 88, 24), width=12)
    for i in range(6):
        for q in (-13, 13) if cols[i][0] > 200 else (0,):
            t = radians(i*60+30+q)
            x, y = n/2+210*cos(t), n/2+210*sin(t)
            u, v = -sin(t), cos(t)
            d.polygon([(x-34*u, y-34*v), (x+26*u+13*v, y+26*v-13*u), (x+26*u-13*v, y+26*v+13*u)],
                      fill=(226, 110, 20))
            d.ellipse([x+36*u-12, y+36*v-12, x+36*u+12, y+36*v+12], fill=(40, 110, 50))
    d.ellipse([n/2-80, n/2-80, n/2+80, n/2+80], fill=(120, 74, 40))
    im.save(path)
    return path


@K.model
def spinner(r=.050, spin=False, high=.0050, thick=.0024):
    """Round cardboard board of a game, 100 mm, with carrots on it, and a red plastic arrow on a pin in its middle (part 'arrow', turns about z when spin=True). The arrow points along +y at 0."""
    rim = K.material('carton_board_rim', (.70, .30, .08), .6)
    board = K.material('carton_board', rough=.45, image=_wheel(K.TEX/'carton_wheel.png'))
    red = K.material('carton_arrow', (.86, .10, .03), .4)
    disc = K.revolve('disc', [(0, 0), (r-.0006, 0), (r, .0006), (r, thick-.0006), (r-.0006, thick), (.020, thick), (0, thick)], rim, 64)
    K.paint(disc, board, lambda c, n: n.z > .9)
    uv, me = disc.data.uv_layers['UVMap'].data, disc.data
    for p in me.polygons:
        if p.material_index == len(me.materials)-1:
            for i in p.loop_indices:
                v = me.vertices[me.loops[i].vertex_index].co
                uv[i].uv = .5+v.x/(2*r), .5+v.y/(2*r)
    z = thick+.0008
    out = [(-.0065, -.030), (.0065, -.030), (.0065, -.0246), (.0065, -.019), (.0065, -.013), (.0065, 0), (.0065, .010),
           (.0140, .010), (0, .032), (-.0140, .010), (-.0065, .010), (-.0065, 0), (-.0065, -.013), (-.0065, -.019),
           (-.0065, -.0246)]
    arrow = K.extrude('arrow', out, z, z+high, red, .0005, 1)
    if not spin:
        pin = K.revolve('pin', [(0, thick-.0010), (.004, thick-.0010), (.004, z+.0020), (0, z+.0020)], red, 16)
        return [K.join(K.join(disc, arrow), pin)]
    return [disc, arrow], {'arrow': dict(joint='hinge', axis=[0., 0., 1.], limits=[-6.2, 6.2], q0=0.)}


def _white_brick(path, rows=14):
    """Brick wall under white paint; one image covers 1.05 m, 14 courses of 75 mm, bricks 210 mm long in running bond."""
    n, r = 1024, np.random.default_rng(4)
    y, x = np.mgrid[0:n, 0:n]
    row = y*rows//n
    fx, fy = (x/n*5+.5*(row % 2)) % 5, y/n*rows % 1
    side = np.minimum(np.minimum(fx % 1, 1-fx % 1)*n/5, np.minimum(fy, 1-fy)*n/rows)+(T._noise(n, n, (90, 90), 3)-.5)*6
    tone = r.random((rows, 5))[row, fx.astype(int)]
    b = (.80+.07*tone+.06*T._noise(n, n, (60, 60), 3))[..., None]*np.array([.97, .96, .92])
    return T._save(path, T._mix(np.array([.55, .54, .51]), b, np.clip((side-1)/6, 0, 1)))


def _fan_face(path, contrast=False):
    """Lower part of a fan's sloping top: MOVE, STOP and 0 1 2 3 in dark grey; u to the right, v uphill, 124 mm square."""
    from PIL import Image, ImageDraw, ImageFont
    n = 1024
    im = Image.new('RGB', (n, n), (77, 102, 125) if contrast else (150, 151, 148))
    d = ImageDraw.Draw(im)
    big, small = ImageFont.load_default(46), ImageFont.load_default(34)
    at = lambda x, y: (n/2+x/.124*n, n/2-y/.124*n)
    for i, t in enumerate('0123'):
        d.text(at(-.027+.018*i, -.0405), t, fill=(60, 60, 62), font=big, anchor='mm')
    d.text(at(-.017, -.0490), 'MOVE', fill=(60, 60, 62), font=small, anchor='mm')
    d.text(at(.017, -.0490), 'STOP',
           fill=(60, 60, 62), font=small, anchor='mm')
    im.save(path)
    return path


FAN_ROW, FAN_PITCH, FAN_SLOPE = -.0320, .0180, .26


@K.model
def tower_fan(H=.738, R=.0780, travel=.003, contrast=False):
    """White tower fan, 74 cm high, 15 cm across, on a round foot. Its top is a sloping grey panel in a raised rim, low towards -y; on it a row of oval buttons from -x to +x: a white 0, grey 1, 2 and 3 (parts
    'zero', 'one', 'two', 'three'), and one below them (part of the body). Each goes 3 mm into the panel, along it straight down the panel's normal, and comes back. Origin on the floor under the axis; H: the panel's middle."""
    white = K.material('carton_fan', (.80, .81, .77), .35)
    panel = K.material('carton_fan_face', rough=.5, image=_fan_face(K.TEX/('carton_panel.png' if contrast else 'carton_fan.png'), contrast))
    dark = K.material('carton_slot', (.045, .045, .045), .8)
    n, s = 64, FAN_SLOPE
    ring = lambda r, z, k=0.: [(r*cos(2*pi*i/n), r*sin(2*pi*i/n), z+k*r*sin(2*pi*i/n)) for i in range(n)]
    b = K.loft('body', [ring(.140, 0), ring(.143, .006), ring(.138, .016), ring(.080, .024), ring(.068, .034),
                        ring(.070, H-.42), ring(.0750, H-.12), ring(R, H-.045), ring(R, H+.0005, s),
                        ring(R-.0025, H+.0030, s), ring(R-.0060, H+.0030, s), ring(.0655, H, s)], white)
    K.paint(b, panel, lambda c, m: c.z > H-.026 and m.z > .9 and (c.x**2+c.y**2)**.5 < .02)
    K.box_uv(b)
    uv, me = b.data.uv_layers['UVMap'].data, b.data
    for p in me.polygons:
        if p.material_index == len(me.materials)-1:
            for i in p.loop_indices:
                v = me.vertices[me.loops[i].vertex_index].co
                uv[i].uv = .5+v.x/.124, .5+v.y/.124
    tilt = np.degrees(np.arctan(s))
    normal = np.array([0, -s, 1])/(1+s*s)**.5

    def button(name, x, y, m, deep):
        o = [(.0052*cos(2*pi*i/20), .0078*sin(2*pi*i/20)) for i in range(20)]
        k = K.loft(name, [[(a*f, c*f, z) for a, c in o] for f, z in ((1., -deep), (1., .0052), (.93, .0063), (.70, .0070))], m)
        return K.move(k, (x, y, H+s*y), (tilt, 0, 0))
    grey = K.material('carton_button', (.022, .022, .028) if contrast else (.10, .10, .11), .45)
    out, joints = [], {}
    for i, name in enumerate(('zero', 'one', 'two', 'three')):
        x = -.027+FAN_PITCH*i
        hole = [(.0057*cos(2*pi*j/20), .0083*sin(2*pi*j/20)) for j in range(20)]
        K.cut(b, K.move(K.loft('hole', [[(*q, z) for q in hole] for z in (-.0062, .02)], white), (x, FAN_ROW, H+s*FAN_ROW), (tilt, 0, 0)))
        out.append(button(name, x, FAN_ROW, K.material('carton_button_0', (.88, .88, .86), .4) if i == 0 else grey, .0026))
        joints[name] = dict(joint='slide', axis=[float(v) for v in normal], limits=[-travel, 0.], q0=0., stiffness=100., rest=.004)
    b = K.join(b, button('move', 0, FAN_ROW-.0186, grey, .002))
    # openings for the air, in front and behind
    for side, a0 in (('front', -112.), ('back', 112.)):
        for c in range(6):
            for q in range(7):
                z = .10+.075*q
                r = np.interp(z, (.034, H-.42, H-.12), (.068, .070, .0750))
                b = K.join(b, K.move(K.box('slot', (r-.0052, -.0026, z), (r+.0005, .0026, z+.062), dark), (0, 0, 0), (0, 0, a0+.7+(c-2.5)*8.)))
    return [b, *out], joints


@K.model
def white_living_room(ground=-.750, h=1.75):
    """Living room of an old house: white painted brick chimney with a folding screen before the fireplace, white cabinets on either side of it, a cream armchair, a small dark table with a wicker basket and two
    remote controls, a white air conditioner on the floor, windows with blinds. x, y are the robot's, z = 0 its foot. Everything fixed."""
    white, cream = K.material('carton_white', (.86, .85, .81), .5), K.material('carton_armchair', (.60, .54, .43), .95)
    brick = K.material('carton_brick', rough=.8, image=_white_brick(K.TEX/'carton_brick.jpg'))
    wood = K.material('carton_brown', rough=.28, image=_dark_table(K.TEX/'carton_table.jpg'))
    brass, soot = K.material('carton_brass', (.62, .48, .20), .35, .8), K.material('carton_soot', (.030, .032, .030), .9)
    oak = K.material('carton_oak', (.50, .30, .13), .45)
    wicker, dim = K.material('carton_wicker', (.42, .27, .12), .85), K.material('carton_glass', (.42, .42, .40), .2)
    light = K.material('carton_window', (.93, .96, 1.), .3, emit=1.8)
    X, Y = (-1.9, 2.25), (-2.1, 2.7)
    parts = _shell(X, Y, ground, h, ('carton_wall_green', (.62, .61, .55), .9), K.material('carton_carpet', (.36, .31, .25), .95), ((-.45, .75), (1.0, -.9)))
    g = ground+.0002
    parts.append(K.box_uv(K.box('chimney', (1.75, 0., g), (X[1]-.0002, 1.78, h-.0002), brick), 1.05))
    parts.append(K.box('hearth', (1.30, .10, g), (1.7498, 1.70, ground+.030), K.material('carton_hearth', (.70, .68, .62), .8), .004, 1))
    parts.append(K.box('fireplace', (1.7400, .36, ground+.0305), (1.7496, 1.42, .02), soot))
    for i in range(4):                                   # the screen stands in a zigzag
        y0, y1 = .10+.33*i, .425+.33*i
        x = 1.60 if i in (1, 2) else 1.55
        high = .10 if i in (1, 2) else .03
        parts += [K.box(f'screen_{i}', (x-.004, y0, ground+.045), (x+.004, y1, high-.02), soot),
                  K.box(f'pole_{i}', (x-.009, y0-.001, ground+.0302), (x+.009, y0+.013, high), brass, .002, 1),
                  K.box(f'rail_{i}', (x-.007, y0+.014, high-.0198), (x+.007, y1, high-.002), brass, .002, 1),
                  K.box(f'foot_{i}', (x-.007, y0+.014, ground+.0302), (x+.007, y1, ground+.0448), brass, .002, 1)]
    for n, (a, b) in dict(left=(1.80, 2.69), right=(-1.30, -.02)).items():
        parts.append(K.box(f'cabinet_{n}', (1.80, a, g), (X[1]-.0002, b, .47), white, .003,
                           1))
        parts.append(K.box(f'top_{n}', (1.775, a, .4702), (X[1]-.0002, b, .50), white, .003, 1))
        w = (b-a-.10)/2
        for i in range(2):
            for j in range(3):
                y = a+.05+i*w
                parts.append(K.box(f'pane_{n}_{i}_{j}', (1.7965, y+.05, -.55+.33*j), (1.7999, y+w-.05, -.27+.33*j), dim))
        parts.append(K.box(f'window_{n}', (X[1]-.012, a+.08, .62), (X[1]-.0004, b-.08, 1.50), light))
        parts += [K.box(f'blind_{n}_{i}', (X[1]-.030, a+.06, .64+.055*i), (X[1]-.026, b-.06, .66+.055*i), white) for i in range(16)]
    parts += [K.box('window_side', (.05, Y[0]+.0004, .12), (1.45, Y[0]+.012, 1.45), light)]+[K.box(f'blind_side_{i}',
                    (.03, Y[0]+.024, .14+.07*i), (1.47, Y[0]+.028, .165+.07*i), white) for i in range(19)]
    parts += [K.box('doorway', (-1.2, Y[1]-.012, g), (.28, Y[1]-.0004, 1.30), K.material('carton_dining', (.40, .33, .24), .9)),
              K.box('casing', (.28, Y[1]-.030, g), (.37, Y[1]-.0004, 1.38), white),
              K.box('print', (.60, Y[1]-.022, .55), (1.02, Y[1]-.0004, 1.17), K.material('carton_frame', (.06, .05, .045), .4), .002, 1),
              K.box('mount', (.645, Y[1]-.0245, .595), (.975, Y[1]-.0222, 1.125), K.material('carton_mount', (.80, .76, .66), .7))]
    # armchair, its back to the chimney
    chair = [K.box('seat', (-.30, -.24, -.44), (.27, .24, -.33), cream, .035, 2),
             K.box('back', (.16, -.25, -.40), (.34, .25, .29), cream, .05, 3),
             K.box('skirt', (-.27, -.235, -.62), (.25, .235, -.45), cream, .01, 1)]
    for i, q in enumerate((-1, 1)):
        y = sorted((q*.255, q*.355))
        chair += [K.box(f'arm_{i}', (-.28, y[0], -.33), (.24, y[1], -.20), cream, .035, 2),
                  K.box(f'arm_wood_{i}', (-.30, y[0]+.03, -.70), (.26, y[1]-.03, -.335), oak, .01, 1),
                  K.box(f'rocker_{i}', (-.34, y[0]+.03, g), (.36, y[1]-.03, -.7005), oak, .01, 1)]
    parts += [K.move(p, (1.20, .055, 0), (0, 0, -8)) for p in chair]
    # small table, basket with wooden blocks, two remote controls
    tx, ty, tz = (.135, .565), (-.46, .235), -.212
    parts += [K.box_uv(K.box('table', (tx[0], ty[0], tz-.025), (tx[1], ty[1], tz), wood, .003, 1), .9),
              K.box('apron', (tx[0]+.03, ty[0]+.03, tz-.095), (tx[1]-.03, ty[1]-.03, tz-.0252), wood)]
    parts += [K.box(f'leg_{i}', (x, y, g), (x+.04, y+.04, tz-.0952), wood, .003,
                    1) for i, (x, y) in enumerate(((tx[0]+.03, ty[0]+.03), (tx[1]-.07, ty[0]+.03), (tx[0]+.03, ty[1]-.07), (tx[1]-.07, ty[1]-.07)))]
    L, W, t, deep = .152, .093, .008, .142
    basket = [K.box('basket_floor', (-L+t, -W+t, 0), (L-t, W-t, .008), wicker)]
    basket += [K.box('basket_wall', a, b, wicker, .002, 1) for a, b in (((-L, -W, 0), (L, -W+t-.0002, deep)),
                     ((-L, W-t+.0002, 0), (L, W, deep)), ((-L, -W+t, 0), (-L+t-.0002, W-t, deep)),
                     ((L-t+.0002, -W+t, 0), (L, W-t, deep)))]
    for i in range(7):                                   # the weave: bands around it
        z = .010+.019*i
        basket += [K.box('band', (-L-.002, q*W-.002, z), (L+.002, q*W+.002, z+.011),
                         K.material('carton_wicker_light', (.55, .37, .17), .85), .001, 1) for q in (-1, 1)]+[K.box('band',
                         (q*L-.002, -W+.003, z), (q*L+.002, W-.003, z+.011),
                         K.material('carton_wicker_light', (.55, .37, .17), .85), .001, 1) for q in (-1, 1)]
    r = np.random.default_rng(7)
    basket += [K.move(K.box('block', (-.03, -.012, 0), (.03, .012, .014), K.material('carton_block', (.50, .28, .14), .6), .001, 1),
                      (-.10+.034*i, (-.035, .02, -.01)[i % 3], .0085+.0150*(i % 3)),
                      (0, 0, float(r.uniform(0, 180)))) for i in range(7)]
    parts += [K.move(p, (.345, .147, tz+.0002), (0, 0, 150.5)) for p in basket]
    parts += [K.move(K.box('remote', (-.09, -.022, 0), (.09, .022, .020),
                           K.material('carton_black', (.030, .030, .034), .5), .004, 1), (.42, -.33, tz+.0002), (0, 0,
                           172)), K.move(K.box('remote_2', (-.065, -.020, 0), (.065, .020, .018),
                           K.material('carton_black', (.030, .030, .034), .5), .004, 1), (.43, -.26, tz+.0002), (0, 0,
                           165))]
    # air conditioner on the floor
    ac = [K.box('cooler', (-.22, -.15, g), (.22, .15, .05), white, .015, 2),
          K.box('cooler_top', (-.17, -.08, .0502), (.17, .08, .058), K.material('carton_ac_grey', (.62, .63, .62), .5), .003, 1),
          K.box('cooler_front', (-.18, .1502, -.16), (.18, .1540, -.03), K.material('carton_ac_panel', (.70, .72, .70), .3), .001, 1),
          K.box('cooler_grille', (-.19, .1502, -.50), (.19, .1530, -.24), K.material('carton_ac_dark', (.12, .12, .12), .8))]
    parts += [K.move(p, (.93, -.55, 0), (0, 0, 42)) for p in ac]
    return parts


@K.model
def small_shampoo(size=(.026, .044, .1000)):
    """Small flat green bottle of shampoo, 26 x 44 mm, 100 mm high, a round cap on top. Origin under its foot; x: the thin way, which the jaws take."""
    green, lid = K.material('small_shampoo', (.05, .48, .25), .3), K.material('carton_shampoo_cap', (.06, .55, .30), .35)
    white, black = K.material('carton_label', (.72, .84, .74), .5), K.material('carton_label_dark', (.02, .14, .09), .5)
    a, b, h = size[0]/2, size[1]/2, size[2]
    n = 40

    def ring(x, y, z, p=.62):
        s = lambda v: np.sign(v)*abs(v)**p
        return [(x*s(cos(2*pi*k/n)), y*s(sin(2*pi*k/n)), z) for k in range(n)]
    top = .076
    zs = [*np.arange(.0075, .062, .005)]
    body = K.loft('bottle', [ring(a-.0022, b-.0022, 0), ring(a-.0004, b-.0004, .0018), *[ring(a, b, z) for z in zs],
                             ring(a-.0003, b-.0015, .066), ring(a-.0014, b-.0060, .0705), ring(.0108, .0120, top-.0020),
                             ring(.0100, .0100, top, 1.)], green)
    cap = K.revolve('cap', [(0, top-.0015), (.0118, top-.0015), (.0121, top+.0002), (.0121, h-.0014), (.0112, h), (0, h)], lid, 40)
    ob = K.join(body, cap)
    for q in (-1, 1):
        x = sorted((q*(a-.0012), q*(a+.00025)))
        ob = K.join(ob, K.box('label', (x[0], -.0135, .012), (x[1], .0135, .030), white if q < 0 else black))
        ob = K.join(ob, K.box('mark', (x[0], -.0150, .042), (x[1], .0150, .047), black if q < 0 else white))
    return [ob]


@K.model
def grey_shoe(kind='runner', L=.290, W=.100, flip=False):
    """A worn grey running shoe with a blue heel, or a grey quilted slipper without a heel. Origin on the ground under its middle, the toe at +x."""
    grey, blue = K.material('grey_shoe', (.46, .45, .43), .85), K.material('carton_shoe_blue', (.05, .06, .22), .7)
    sole = K.material('carton_sole', (.42, .39, .35), .8)
    felt, rubber = K.material('carton_felt', (.30, .30, .31), .95), K.material('carton_rubber', (.03, .03, .032), .8)
    inside = K.material('carton_inside', (.33, .31, .29), .95)
    run = kind == 'runner'
    f = np.linspace(0, 1, 15)
    wide = np.interp(f, (0, .06, .2, .45, .70, .88, 1), (.42, .66, .74, .78, 1., .80, .28))*W/2
    high = np.interp(f, (0, .08, .30, .50, .72, .92, 1), (.074, .092, .084, .094, .062, .045, .026) if run else (.030, .040, .046, .078, .068, .052, .030))
    bend = np.interp(f, (0, .45, 1), (0, .004, -.008))*(-1 if flip else 1)
    n = 28

    def ring(x, w, h, c):
        o = []
        for k in range(n):
            t = 2*pi*k/n
            y, z = cos(t), sin(t)
            o.append((x, c+w*np.sign(y)*abs(y)**.75, max(0., h*(.42+.58*np.sign(z)*abs(z)**.85)) if z > -.72 else 0.))
        return o
    shoe = K.loft('shoe', [ring((q-.5)*L, w, h, c) for q, w, h, c in zip(f, wide, high, bend)], grey if run else felt)
    # the opening
    g = np.linspace(.07, .50, 8)
    cut = K.loft('foot', [[((q-.5)*L, np.interp(q, f, bend)+y*s*np.interp(q, f, wide)*.66, z) for y, z in ((-1, .026),
                            (1, .026), (1, .13), (-1, .13))] for q, s in zip(g, (.55, .85, .98, 1., 1., .95, .80,
                            .50))], inside)
    K.cut(shoe, cut)
    K.paint(shoe, sole if run else rubber, lambda c, m: c.z < (.026 if run else .013))
    if run:
        K.paint(shoe, blue, lambda c, m: c.z > .027 and (c.x < -.36*L or (abs(c.x+.02*L) < .10*L and abs(m.y) > .7 and c.z < .060)))
        for i in range(4):
            x = (.02+.055*i)*L
            shoe = K.join(shoe, K.box('lace', (x-.0025, -.020, np.interp(x/L+.5, f, high)-.004),
                                      (x+.0025, .020, np.interp(x/L+.5, f, high)+.0025),
                                      K.material('carton_lace', (.72, .70, .64), .9), .0008, 1))
    return [shoe]


RACK = dict(depth=.285, long=.800, top=.314, low=.140, high=.4085)


@K.model
def window_shoe_rack():
    """Black shoe rack of bent tube with two shelves of long wires, 80 cm wide (y), 28.5 cm deep (x), 42 cm high. Origin on the ground under the front post at the near end (-y); shelves at RACK['low'] and ['top']."""
    black = K.material('carton_rack', (.030, .026, .026), .35, .3)
    D, L, H = RACK['depth'], RACK['long'], RACK['high']
    parts = []
    for i, y in enumerate((0, L)):
        path = [(0, y, .0100), (0, y, .10), (0, y, .20), (0, y, .30), (0, y, H-.055), (.004, y, H-.028), (.018, y, H-.010),
                (.045, y, H), (D-.045, y, H), (D-.018, y, H-.010), (D-.004, y, H-.028), (D, y, H-.055), (D, y, .30),
                (D, y, .20), (D, y, .10), (D, y, .0100)]
        parts.append(K.sweep(f'end_{i}', path, [(.0100*cos(2*pi*k/14), .0100*sin(2*pi*k/14)) for k in range(14)], black, (0, 1, 0)))
        parts.append(K.box(f'bar_{i}', (.0085, y-.008, .012), (D-.0085, y+.008, .028), black, .002, 1))
        parts += [K.revolve(f'foot_{i}_{j}', [(0, .0002), (.0125, .0002), (.0125, .0096), (0, .0096)],
                            K.material('carton_foot', (.02, .02, .02), .8), 18) for j in range(2)]
        for j, x in enumerate((0, D)):
            K.move(parts[-2+j], (x, y, 0))
    rod = lambda name, a, b, r, k=10: K.move(K.revolve(name,
            [(0, 0), (r, 0), (r, float(np.linalg.norm(np.subtract(b, a)))), (0, float(np.linalg.norm(np.subtract(b, a))))],
            black, k), a, (-90, 0, 0) if abs(b[1]-a[1]) > .01 else (0, 90, 0))
    for s in ('low', 'top'):
        z = RACK[s]
        for i, x in enumerate((0, D)):
            y = np.arange(.0088, L-.0085, .0975)
            parts.append(K.move(K.loft(f'rail_{s}_{i}',
                                       [[(x+.0085*cos(2*pi*k/14), y, z+.0085*sin(2*pi*k/14)) for k in range(14)] for y in np.linspace(.0088, L-.0088, 27)],
                                       black), (0, 0, 0)))
        # the wires: nine long ones, welded onto five that run from rail to rail
        cross = [(.0084, y, z-.0030) for y in (.030, .220, .400, .580, .770)]
        grid = None
        for y in (.030, .220, .400, .580, .770):
            w = K.loft('cross',
                       [[(x, y+.0026*cos(2*pi*k/10), z-.0030+.0026*sin(2*pi*k/10)) for k in range(10)] for x in np.linspace(.0080, D-.0080, 11)],
                       black)
            grid = w if grid is None else K.join(grid, w)
        for i in range(9):
            x = D*(i+1)/10
            w = K.loft('wire',
                       [[(x+.0021*cos(2*pi*k/10+.3), y, z+.0012+.0021*sin(2*pi*k/10+.3)) for k in range(10)] for y in np.arange(.026, .7741, .0044*5)],
                       black)
            grid = K.join(grid, w)
        grid.name = f'grid_{s}'
        parts.append(grid)
    return parts


@K.model
def dark_bedroom(ground=-.80, h=1.60, top=-.064):
    """Bedroom of an old house: a dark chest of drawers against a beige wall, a bed with a flowered quilt under a bright window, white louvred closet doors, an open bathroom door. x, y are the robot's."""
    wood = K.material('carton_brown', rough=.28, image=_dark_table(K.TEX/'carton_table.jpg'))
    dark, white = K.material('carton_chest', (.075, .030, .022), .3), K.material('carton_louvre', (.80, .81, .82), .5)
    X, Y = (-1.9, 2.2), (-.640, 3.0)
    parts = _shell(X, Y, ground, h, ('carton_wall_beige', (.72, .69, .61), .9), K.material('carton_carpet', (.36, .31, .25), .95), ((.2, 1.1), (1.5, 1.6)))
    g = ground+.0002
    # chest of drawers, turned by 4.5 degrees like the rack on it
    chest = [K.box_uv(K.extrude('chest_top', K.rounded_rect((0, 0), (.515, .985), .030, 5), top-.022, top, wood, .003, 1), .9),
             K.box('chest', (.020, .020, g+.06), (.500, .965, top-.0222), dark, .003, 1),
             K.box('plinth', (.035, .035, g), (.485, .950, g+.0598), dark)]
    for i in range(4):
        z = ground+.075+.158*i
        chest.append(K.box(f'drawer_{i}', (.0060, .040, z), (.0198, .945, z+.148), dark, .003, 1))
        chest += [K.box(f'pull_{i}_{j}', (-.0080, y-.045, z+.070), (.0058, y+.045, z+.082),
                        K.material('carton_pull', (.10, .08, .06), .4, .6), .003, 1) for j, y in enumerate((.25, .73))]
    parts += [K.move(p, (.4850, -.4900, 0), (0, 0, 4.5)) for p in chest]
    quilt = K.material('carton_quilt', rough=.95, image=_quilt(K.TEX/'carton_quilt.png'))
    parts += [K.box_uv(K.box('bed', (-.55, 1.25, g+.12), (1.55, 2.90, -.33), quilt, .05, 3), 1.),
              K.box('bed_foot', (-.50, 1.30, g), (1.50, 2.85, g+.1198), K.material('carton_bed', (.70, .68, .64), .9))]
    parts += [K.box(f'pillow_{i}', (-.45+.9*i, 2.45, -.3298), (.35+.9*i, 2.87, -.17), quilt, .05, 3) for i in range(2)]
    glass = K.material('carton_window', (.93, .96, 1.), .3, emit=1.8)
    parts += [K.box('window', (.05, Y[1]-.012, .10), (1.25, Y[1]-.0004, 1.35), glass),
              K.box('window_bar', (.63, Y[1]-.030, .10), (.67, Y[1]-.0124, 1.35), white)]
    # closet doors and the way to the bathroom at the far wall
    for j, (a, b) in enumerate(((-.40, .10), (.16, .66), (1.55, 2.15))):
        parts.append(K.box(f'leaf_{j}', (X[1]-.040, a, g+.01), (X[1]-.0004, b, 1.35), white, .003, 1))
        parts += [K.box(f'slat_{j}_{i}', (X[1]-.050, a+.06, -.70+.042*i), (X[1]-.0402, b-.06, -.676+.042*i), white) for i in range(46)]
    parts += [K.box('bath', (X[1]-.012, .74, g), (X[1]-.0004, 1.48, 1.35), K.material('carton_bath', (.40, .46, .62), .8)),
              K.box('bath_sink', (X[1]-.30, .85, g), (X[1]-.0124, 1.35, .02), K.material('carton_enamel', (.80, .83, .90), .2), .01, 1)]
    parts += [K.box('bedside_table', (-1.25, 2.3, g), (-.70, 2.85, -.18), white, .003, 1),
              K.box('gilt', (1.30, Y[1]-.030, .55), (1.75, Y[1]-.0004, 1.10), K.material('carton_gilt', (.45, .30, .10), .5, .4), .004, 1),
              K.box('gilt_picture', (1.36, Y[1]-.033, .61), (1.69, Y[1]-.0302, 1.04), K.material('carton_meadow', (.25, .24, .15), .8))]
    return parts


def _quilt(path):
    """White quilt with green, grey and red round leaves."""
    from PIL import Image, ImageDraw
    n, r = 1024, np.random.default_rng(12)
    im = Image.new('RGB', (n, n), (222, 220, 210))
    d = ImageDraw.Draw(im)
    for _ in range(90):
        x, y, q = r.integers(0, n), r.integers(0, n), int(r.integers(22, 58))
        c = ((150, 172, 150), (172, 176, 182), (196, 110, 96), (206, 196, 160))[r.integers(0, 4)]
        d.ellipse([x-q, y-int(q*r.uniform(.5, 1)), x+q, y+q], fill=c)
    im.save(path)
    return path


@K.model
def cleaner():
    """Large blue spray bottle with a yellow collar and a white trigger, 27 cm high. Fixed scenery, origin under its foot."""
    blue, yellow = K.material('carton_blue', (.02, .16, .62), .3), K.material('carton_yellow', (.85, .55, .04), .4)
    red, white = K.material('carton_red', (.80, .07, .03), .4), K.material('carton_white', (.86, .85, .81), .5)
    n = 36
    ring = lambda a, b, z: [(a*cos(2*pi*k/n), b*sin(2*pi*k/n), z) for k in range(n)]
    body = K.loft('cleaner', [ring(.030, .054, 0), ring(.033, .058, .006), ring(.033, .058, .085), ring(.031, .052, .125), ring(.026, .040, .150)], blue)
    neck = K.loft('neck', [ring(.0258, .0395, .1495), ring(.022, .031, .178), ring(.0145, .0165, .196)], yellow)
    out = K.join(body, neck)
    for o in (K.revolve('ring', [(0, .1955), (.0185, .1955), (.0185, .218), (0, .218)], red, 28),
              K.box('head', (-.014, -.050, .2175), (.014, .030, .262), white, .006, 2),
              K.box('lever', (-.006, -.046, .176), (.006, -.034, .2182), white, .002, 1),
              K.box('band', (-.0345, -.034, .030), (.0345, .034, .075), K.material('carton_card', (.86, .85, .82), .6), .001, 1)):
        out = K.join(out, o)
    return [out]


@K.model
def wrap(size=(.20, .13)):
    """Crumpled white paper, flat at its edge, up to 5 cm high. Fixed."""
    w = K.material('carton_paper', (.90, .90, .88), .85)
    r, n = np.random.default_rng(3), 22
    k1, k2 = r.uniform(.80, 1.10, n), r.uniform(.6, 1.15, n)
    ring = lambda f, z, k: [(size[0]/2*f*q*cos(2*pi*i/n), size[1]/2*f*q*sin(2*pi*i/n), z*(.75+.5*q)) for i, q in enumerate(k)]
    return [K.loft('wrap',
                   [[(x, y, 0) for x, y, _ in ring(1., 0, k1)], ring(.98, .004, k1), ring(.66, .020, k2), ring(.38, .040, k2), ring(.12, .046, k1)],
                   w)]
