"""Things of the first ten sims, in the sizes that the corrected recordings show."""
from math import cos, pi, sin

from mathutils import Matrix

from models import kit as K, textures as T
from models.electric import PITCH
from models.food import apple


@K.model
def flower_mug(r=.0471, height=.1015, strap=.0152):
    """Wide enamel-white mug with a brown rim and blue flowers, standing on z = 0. Its ear, a flat strap `strap` wide, points to -y."""
    s, w = height/.0953, .0034                           # wall thickness
    out = [(0, .0022), (r*.60, .0022), (r*.645, .0005), (r*.69, 0), (r*.75, .0010), (r*.815, .0050), (r*.885, .0150), (r*.94, .029), (r*.967, .044), (r*.978, .058), (r*.984, .070), (r*.99, .088*s)]
    rim = [(r, height-.0028), (r-.0004, height-.0007), (r-.0015, height), (r-.0026, height-.0007), (r-.0032, height-.0028)]
    inner = [(r*.99-w, .088*s), (r*.984-w, .070), (r*.967-w, .044), (r*.94-w-.0005, .029), (r*.80-w, .0135), (r*.60, .0070), (r*.35, .0057), (0, .0055)]
    L = [tuple(p) for p in K.smooth(out, 2)[:-1]+K.smooth(out[-1:]+rim+inner[:1], 2)[:-1]+K.smooth(inner, 2)]
    d = [0.]
    for a, b in zip(L, L[1:]):
        d.append(d[-1]+((a[0]-b[0])**2+(a[1]-b[1])**2)**.5)
    top = max(range(len(L)), key=lambda i: L[i][1])
    at = lambda z, outside: min((abs(p[1]-z), t/d[-1]) for i, (p, t) in enumerate(zip(L, d)) if (i <= top) == outside)[1]
    glaze = K.material('flower_mug', rough=.12, image=T.mug(K.TEX/'flower_mug.png', at(.001, True), at(.088*s, True), (at(height-.0035, True), at(height-.0035, False))))
    plain = K.material('mug_plain', (.965, .957, .925), .12)
    body = K.revolve('mug', L, glaze, 72)
    ear = K.smooth([(r*.955, .078*s), (r+.010, .0800*s), (r+.0215, .0785*s), (r+.0295, .0715*s), (r+.0300, .0600*s), (r+.0235, .0455*s), (r+.0120, .0300*s), (r*.90, .0195*s)], 5)
    h = strap/2
    return [K.join(body, K.sweep('ear', [(0, -y, z) for y, z in ear], K.rounded_rect((-h, -.0028), (h, .0028), .0023, 3), plain))]


@K.model
def short_strip(height=.028, plugs=((.041, 0), (.076, 1))):
    """Power strip on z = 0, 43 x 183 mm, its long side along y. The free outlet is at the origin, 53 mm from the near end with the
    red lamp and the hanging tab. plugs: (y, black) of the angled plugs that stay in it; their cords run off to -x over the floor."""
    white, slot = K.material('strip_white', (.93, .93, .91), .32), K.material('slot', (.06, .06, .065), .6)
    body = K.extrude('strip', K.rounded_rect((-.020, -.053), (.023, .130), .007, 6), 0, height, white, .003, 3)
    for s in (-1, 1):
        K.cut(body, K.box('slot', (-.0036, s*PITCH-.0012, .008), (.0036, s*PITCH+.0012, height+.01), slot))
    for x, y in ((-.0135, -.009), (-.0135, .009)):                # the slanted pair of the three-pin socket beside it
        K.cut(body, K.move(K.box('slant', (-.0035, -.0009, 0), (.0035, .0009, .02), slot), (x, y, height-.010), (0, 0, 40 if y < 0 else -40)))
    K.cut(body, K.box('seam', (-.03, -.06, .0118), (.03, -.0521, .0126), K.material('strip_seam', (.66, .69, .71), .5)))
    tab = K.extrude('tab', K.rounded_rect((-.015, -.063), (.002, -.050), .003, 4), .0005, .0045, white, .0008, 2)
    K.join(body, K.cut(tab, K.box('hole', (-.0115, -.0600, -.01), (-.0015, -.0555, .01), white)) or tab)
    lamp = K.box('lamp', (-.0095, -.0422, height+.0001), (-.0035, -.0392, height+.0010), K.material('lamp', (.85, .05, .04), .3, emit=1.5), .0003, 2)
    parts = [body, lamp]
    for y, dark in plugs:
        mat = K.material('plug_black', (.05, .05, .055), .45) if dark else K.material('plug_white', (.92, .92, .90), .35)
        name = 'black' if dark else 'white'
        plug = K.extrude(f'{name}_plug', K.rounded_rect((-.0165, y-.0145), (.0165, y+.0145), .010, 6), height+.0001, height+.019, mat, .003, 3)
        neck = K.sweep(f'{name}_neck', [(-.010, y, height+.0105), (-.030, y, height+.0105)], K.rounded_rect((-.0060, -.0055), (.0060, .0055), .004, 5), mat, up=(0, 1, 0))
        z, r = height+.0105, .0030
        way = K.smooth([(-.026, y, z), (-.045, y, z), (-.070, y+.004, z-.006), (-.098, y+.012, .016), (-.125, y+.020, r+.0006), (-.160, y+.030, r+.0003), (-.200, y+.052 if dark else y+.020, r+.0003)], 5)
        parts.append(K.join(K.join(plug, neck), K.sweep(f'{name}_cord', way, K.circle(r, 12), mat, up=(0, 1, 0))))
    return parts


@K.model
def tall_apple(width=.0749, tall=1.08):
    """food.apple, `tall` times as high for its width. Stands on z = 0."""
    parts = apple(width)
    for p in parts:
        p.data.transform(Matrix.Diagonal((1, 1, tall, 1)))
    return parts


def _name_plate(path, word='SHERY'):
    """Black weave with a word in grey letters, reading along the case. The image spans 40 x 80 mm."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    w, h = 512, 1024
    y, x = np.mgrid[0:h, 0:w]
    grain = .5+.25*np.sin(2*np.pi*x/8)+.25*np.sin(2*np.pi*y/8)
    im = Image.fromarray(((np.array([.040, .041, .045])*(.8+.4*grain[..., None]))*255).astype(np.uint8))
    line = Image.new('L', (h, w))
    ImageDraw.Draw(line).text((h/2, w/2), word, fill=150, font=ImageFont.load_default(190), anchor='mm')
    line = line.transform(line.size, Image.AFFINE, (1, .22, -.22*w/2, 0, 1, 0), Image.BICUBIC).rotate(-90, expand=True)
    im.paste((150, 150, 152), (0, 0), line)
    im.save(path)
    return path


@K.model
def zip_case(length=.180, width=.0630, height=.056):
    """Hard black glasses case along y, lying on z = 0: round section, a zip round its left side, a grey name on the right of its top,
    a pull at the far end and a snap hook at the near one."""
    black, steel = K.material('case_cloth', (.040, .041, .045), .62), K.material('hook_black', (.05, .05, .055), .3, .5)
    h, low, n, loops = height+.003, .003, 64, []
    for j in range(41):
        t = -cos(pi*j/40)*.9992
        s = (1-abs(t)**3.2)**(1/2.2)
        ring = []
        for k in range(n):
            a = 2*pi*k/n
            c, d = cos(a), sin(a)
            x, z = width/2*(abs(c)**(2/2.25))*(1 if c > 0 else -1), h/2*(abs(d)**(2/2.25))*(1 if d > 0 else -1)
            ring.append((x*s, t*length/2, max(h*.47+z*s, low)-low))
        loops.append(ring)
    body = K.loft('case', loops, black)
    K.paint(body, K.material('case_name', rough=.62, image=_name_plate(K.TEX/'case_name.png')), lambda c,
            q: abs(c.x-.012) < .0125 and -.005 < c.y < .060 and q.z > .3)
    K.fit_uv(body, (-.008, -.0125), (.032, .0675), (0, 1))
    side = K.smooth([(-.012, -length*.470, .024), (-width*.40, -length*.40, .024), (-width*.497, -length*.22, .025),
                     (-width*.4995, 0, .025), (-width*.497, length*.22, .025), (-width*.40, length*.40, .024),
                     (-.010, length*.480, .024)], 8)
    K.join(body, K.sweep('zip', side, K.circle(.0012, 8), steel, up=(0, 0, 1)))
    e = length/2
    K.join(body, K.box('tab', (-.0075, -e-.011, .0175), (.0075, -e+.006, .0215), black, .001, 2))
    parts = [body]
    ring = [(.0062*cos(a), -e-.0215-.0125*sin(a), .0195) for a in [2*pi*k/28 for k in range(28)]]
    hook = K.sweep('hook', ring[7:]+ring[:6], K.circle(.0016, 8), steel, up=(0, 0, 1))
    K.join(body, K.join(hook, K.sweep('hook_eye', [(-.0062, -e-.0095, .0195), (.0062, -e-.0095, .0195)], K.circle(.0022, 8), steel, up=(0, 0, 1))))
    K.join(body, K.sweep('pull', [(0, e-.003, .024), (0, e+.006, .024)], K.rounded_rect((-.0028, -.0010), (.0028, .0010), .0008, 2), steel, up=(1, 0, 0)))
    return parts


@K.model
def cream_case(length=.150, width=.0688, height=.046):
    """Cream glasses case along y with a flat bottom on z = 0, upright sides and an arched lid; its ends are flat."""
    skin = K.material('case_cream', (.86, .85, .76), .48)
    loops, wall, r = [], .019, .003
    for j, (y, s) in enumerate([(-.5, .955), (-.494, .985), (-.480, 1), (-.25, 1), (0, 1), (.20, 1), (.40, .97), (.480, .925), (.494, .905), (.5, .87)]):
        w, h, ring = width/2*s, height*(1-.10*max(0, abs(y)-.25)/.25)*(s if abs(y) > .48 else 1), []
        low = 0 if abs(y) < .495 else .002
        for k in range(5):                                # bottom right corner, upwards
            a = pi/2*k/4
            ring.append((w-r+r*sin(a), y*length, low+r-r*cos(a)))
        for k in range(33):                               # the arch
            a = pi*k/32
            c, d = cos(a), sin(a)
            ring.append((w*abs(c)**(2/2.5)*(1 if c > 0 else -1), y*length, wall+(h-wall)*d**(2/2.1) if d > 1e-9 else wall))
        for k in range(5):
            a = pi/2*(1-k/4)
            ring.append((-w+r-r*sin(a), y*length, low+r-r*cos(a)))
        loops.append(ring)
    return [K.loft('cream_case', loops, skin)]


def _bunny_cloth(path, size, square=.020):
    """Pink and white gingham with rabbits' heads and strawberries. size in metres."""
    import numpy as np
    from PIL import Image, ImageDraw
    k = 1100
    w, h = round(size[0]*k), round(size[1]*k)
    y, x = np.mgrid[0:h, 0:w]/k
    t = .5*((x/square % 2) < 1)+.5*((y/square % 2) < 1)
    im = Image.fromarray((T._mix([.965, .945, .945], [.930, .765, .775], t)*255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    pink, cream = (214, 120, 132), (252, 247, 243)
    for i in range(round(size[0]/.115)):
        for j in range(round(size[1]/.115)):
            cx, cy = (i+.5+.5*(j % 2))*.115*k, (j+.5)*.115*k
            if (i+2*j) % 3 == 2:                          # a strawberry
                d.ellipse((cx-15, cy-14, cx+15, cy+18), fill=(222, 132, 138), outline=pink, width=2)
                for a, b in ((-7, -4), (6, -5), (-2, 5), (7, 6)):
                    d.ellipse((cx+a-1.5, cy+b-1.5, cx+a+1.5, cy+b+1.5), fill=cream)
                continue
            for s in (-1, 1):
                d.ellipse((cx+s*17-9, cy-52, cx+s*17+9, cy-8), fill=cream, outline=pink, width=3)
            d.ellipse((cx-33, cy-26, cx+33, cy+27), fill=cream, outline=pink, width=3)
            for s in (-1, 1):
                d.ellipse((cx+s*13-3, cy-3, cx+s*13+3, cy+3), fill=(120, 60, 66))
                d.ellipse((cx+s*21-5, cy+6, cx+s*21+5, cy+13), fill=(240, 180, 186))
            d.ellipse((cx-3, cy+5, cx+3, cy+9), fill=pink)
    im.save(path, quality=93)
    return path


@K.model
def bunny_table(x=.40, y=.33, drop=.10):
    """The draped table of the room library under a pink gingham cloth."""
    from models.room import laid_table
    parts = laid_table(-x, x, -y, y, drop)
    for v in [v for p in parts if p.name.startswith('leg') for v in p.data.vertices]:
        v.co.z = max(v.co.z, -.74)                       # under the cloth the table hangs 2 mm lower, its feet stay on the floor
    parts[0].data.materials[0] = K.material('bunny_cloth', rough=.9, image=_bunny_cloth(K.TEX/'bunny_cloth.jpg', (2*(x+drop), 2*(y+drop))))
    return parts


@K.model
def leaf_sprig():
    """Cut green sprig lying on z = 0: a stalk along +y with three lobed leaves at its end."""
    green, dark = K.material('sprig_leaf', (.16, .42, .17), .45), K.material('sprig_stalk', (.36, .52, .20), .5)
    parts = [K.sweep('stalk', K.smooth([(0, 0, .0030), (.004, .06, .0032), (0, .125, .0040)], 6), K.circle(.0026, 8), dark)]
    outline = [(0, -.004), (.020, -.012), (.018, .006), (.046, .012), (.030, .030), (.034, .052), (.016, .050), (0, .082)]
    outline += [(-x, y) for x, y in outline[-2:0:-1]]
    for i, (a, s, z, x) in enumerate(((-52, .85, .0090, .004), (48, .9, .0062, -.003), (-4, 1.05, .0118, 0))):
        leaf = K.extrude(f'leaf_{i}', [(s*u, s*v) for u, v in outline], 0, .0014, green, .0003, 1)
        for v in leaf.data.vertices:
            v.co.z += .30*abs(v.co.x)-.3*v.co.x**2/.05   # the lobes hang down to the table, not into it
        parts.append(K.move(leaf, (x, .126, z), (3, 0, a)))
    return parts


def _shell(name, width, length, height, wall, mat):
    """One half of a glasses case: an oval bowl on z = 0 with a rounded foot."""
    def ring(a, b, z):
        return [(x, y, z) for x, y in K.oval(0, 0, a, b, b, 2.4, 72)]
    a, b, r = width/2, length/2, .009
    out = [(a-r*(1-sin(pi/2*k/6)), b-r*(1-sin(pi/2*k/6)), r*(1-cos(pi/2*k/6))) for k in range(7)]+[(a, b, height-.0008), (a-.0006, b-.0006, height)]
    q = r-wall
    inner = [(a-wall+.0006, b-wall+.0006, height),
             (a-wall, b-wall, height-.0008)]+[(a-wall-q*(1-sin(pi/2*k/6)), b-wall-q*(1-sin(pi/2*k/6)), wall+q*(1-cos(pi/2*k/6))) for k in range(6, -1, -1)]
    return K.loft(name, [ring(*p) for p in out+inner], mat)


@K.model
def open_case(width=.080, length=.165, height=.026, wall=.0028):
    """Black clamshell case for glasses, laid open flat: the half with the glasses is centred on the origin, its long side along y; the lid lies at +x."""
    skin, steel = K.material('case_cloth', (.040, .041, .045), .62), K.material('hook_black', (.05, .05, .055), .3, .5)
    case = K.join(_shell('case', width, length, height, wall, skin), K.move(_shell('lid', width, length, height, wall, skin), (width+.0012, 0, 0)))
    return [K.join(case, K.box('hinge', (width/2-wall*.7, -.030, height-.010), (width/2+.0012+wall*.7, .030, height-.004), steel, .001, 2))]


@K.model
def wire_glasses(lens=.0215, apart=.066, side=-.005, wire=.0011, low=.0145, beside=0., tip=(.035, .036, .04)):
    """Folded round glasses with clear lenses and a thin wire frame, lens side down on z = 0. The two arms lie one above the other along y, over x = 0;
    the lenses' middles are at x = `side`. With `beside` they lie next to each other, that far from x = 0. The arms' ends are clad in the colour `tip`."""
    steel, black = K.material('glasses_wire', (.33, .33, .34), .25, .9), K.material('glasses_tip_%02x' % int(tip[0]*255), tip, .35)
    glass = K.material('clear_lens', (.40, .46, .46), .04)
    c, frame = K.circle(wire, 10), None
    for s in (-1, 1):
        y = s*apart/2
        ring = K.move(K.revolve(f'ring_{s}', [(lens+p, wire+q) for p, q in c], steel, 48), (side, y, 0))
        K.join(ring, K.extrude(f'lens_{s}', [(side+p, y+q) for p, q in K.circle(lens-wire*.3, 48)], .0003, .0020, glass, .0004, 1))
        z = low if s > 0 or beside else low+2*wire+.0004
        o, turn = s*beside, 1 if beside else -1
        e = y+s*lens
        K.join(ring, K.sweep(f'arm_{s}', K.smooth([(side, e-s*.0004, wire*1.1), (side*.6, e+s*.0035, z*.35),
                (side*.15+o, e+s*.0035, z*.80), (o, e-s*.001, z), (o, e-s*.012, z), (o, 0, z),
                (o, -s*.030, z)], 6), c, steel, up=(1, 0, 0)))
        K.join(ring, K.sweep(f'tip_{s}',
                             K.smooth([(o, -s*.0285, z), (o, -s*.036, z), (o+turn*s*.0025, -s*.046, z), (o+turn*s*.0075, -s*.055, z)], 5),
                             K.circle(wire*1.45, 10), black, up=(0, 0, 1)))
        frame = K.join(frame, ring) if frame else ring
    e = apart/2-lens
    return [K.join(frame, K.sweep('bridge',
                                  K.smooth([(side, -e-.0004, wire), (side+.002, 0, wire+.0025), (side, e+.0004, wire)], 6),
                                  c, steel, up=(1, 0, 0)))]


@K.model
def box_case(width=.056, length=.150, height=.030, wall=.0025, lean=45.):
    """Grey glasses case with straight sides, open: the box is centred on the origin with its long side along y, the lid leans back over +x."""
    felt = K.material('case_grey', (.52, .54, .53), .8)

    def tray(name, h):
        a, b = width/2, length/2
        ring = lambda q, z: [(x, y, z) for x, y in K.rounded_rect((-a+q, -b+q), (a-q, b-q), .009-min(q, .004), 6)]
        return K.loft(name, [ring(.0015, 0), ring(0, .0015), ring(0, h), ring(wall, h), ring(wall, wall)], felt)
    lid, t = tray('lid', .012), pi*lean/180
    K.move(lid, (width/2+.0004+cos(t)*width/2, 0, height-.004+sin(t)*width/2), (0, -lean, 0))
    return [K.join(K.join(tray('case', height), lid),
                   K.box('hinge', (width/2-.002, -length*.44, height-.0065), (width/2+.0035, length*.44, height-.0015), felt, .001, 2))]


@K.model
def desk_fan(neck=.0228, head=.0325, hub=.136, foot=.031, reach=.034):
    """Pale blue desk fan on z = 0: a round foot, a straight thick neck and a drum-shaped head that blows towards -y."""
    blue, white = K.material('fan_blue', (.63, .77, .80), .28), K.material('fan_neck', (.80, .85, .85), .3)
    dark = K.material('fan_holes', (.10, .13, .14), .5)
    fan = K.revolve('fan', [(0, 0), (foot-.002, 0), (foot, .002), (foot, .008), (foot-.0025, .0115), (0, .0115)], blue, 72)
    K.join(fan, K.revolve('neck',
                          [(0, .010), (neck, .010), (neck, .082)]+[(neck*cos(pi/2*k/8), .082+.030*sin(pi/2*k/8)) for k in range(1, 8)]+[(0, .112)],
                          white, 72))
    top = [(0, 0), (head-.0035, 0), (head-.0012, .0008), (head, .003), (head, .010), (head-.0006, .0108),
           (head-.0006, .0118), (head, .0126), (head-.0010, .035), (head-.0035, .054), (head-.009, .064), (head-.018, .069),
           (0, .070)]
    drum = K.revolve('head', top, blue, 80)
    K.cut(drum, K.revolve('mouth', [(0, -.005), (head-.0035, -.005), (head-.0035, .011), (0, .011)], blue, 80))
    K.join(drum, K.revolve('hub', [(0, .0025), (.0065, .0025), (.0075, .0035), (.0075, .012), (0, .012)], blue, 32))
    for k in range(18):
        blade = K.box(f'blade_{k}', (.0065, -.0008, .0022), (head-.0028, .0008, .0118), blue)
        K.join(drum, K.move(K.move(blade, (0, 0, 0), (28, 0, 0)), (0, 0, 0), (0, 0, 20*k)))
    K.join(fan, K.move(drum, (0, -reach, hub), (-94, 0, 0)))
    for i, (z, r) in enumerate(((.092, .0017), (.085, .0017), (.073, .0022))):
        K.join(fan, K.move(K.revolve(f'hole_{i}', [(0, -.002), (r, -.002), (r, .0004), (0, .0004)], dark, 16),
                           (neck*(.999 if z < .083 else .96 if z < .09 else .925), 0, z), (0, 90, 0)))
    return [fan]


def _welcome(path, w, h):
    """White print for a table card: a title, three signs, a square code and lines of text."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    k = 9000
    im = Image.new('RGB', (round(w*k), round(h*k)), (238, 240, 238))
    d, W, H, ink, g = ImageDraw.Draw(im), round(w*k), round(h*k), (52, 54, 58), np.random.default_rng(4)
    d.text((W*.07, H*.045), 'Shoreline Rooms', fill=ink, font=ImageFont.load_default(H//26))
    d.text((W*.5, H*.20), 'Welcome', fill=ink, font=ImageFont.load_default(H//9), anchor='mm')
    d.line([(W*.07, H*.285), (W*.93, H*.285)], fill=ink, width=4)
    for i, x in enumerate((.17, .38, .59)):
        d.ellipse([W*x-H*.045, H*.40-H*.045, W*x+H*.045, H*.40+H*.045], outline=ink, width=6)
        d.text((W*x, H*.40), 'WPT'[i], fill=ink, font=ImageFont.load_default(H//22), anchor='mm')
    a = H*.17/21
    for i in range(21):
        for j in range(21):
            corner = [max(abs(i-p), abs(j-q)) for p, q in ((3, 3), (3, 17), (17, 3))]
            if (min(corner) in (0, 1, 3)) if min(corner) < 5 else g.random() < .5:
                d.rectangle([W*.72+i*a, H*.33+j*a, W*.72+(i+1)*a, H*.33+(j+1)*a], fill=(20, 20, 22))
    d.line([(W*.07, H*.56), (W*.93, H*.56)], fill=ink, width=4)
    for i in range(7):
        x = W*.07
        while x < W*(.90 if i % 3 else .66):
            n = g.uniform(.02, .07)*W
            d.rectangle([x, H*(.60+.045*i), x+n, H*(.616+.045*i)], fill=(86, 88, 92))
            x += n+W*.012
    im.save(path)
    return path


@K.model
def table_card(width=.116, height=.135, t=.0034, deep=.055, lean=18.5, corner=.036):
    """Wooden table card with a white print facing -y: a plate along x that leans back a little, its right upper corner round, on a flat foot behind it."""
    wood = K.material('card_wood', (.72, .55, .37), .5)
    a, r = width/2, corner
    outline = [(-a+.002, 0), (a-.002, 0),
               (a, .002)]+[(a-r+r*cos(pi/2*k/12), height-r+r*sin(pi/2*k/12)) for k in range(13)]+[(-a+.003, height),
               (-a, height-.003), (-a, .002)]
    plate = K.extrude('card', outline, -t/2, t/2, wood, .0004, 1, 'xzy')
    K.paint(plate, K.material('card_print', rough=.35, image=_welcome(K.TEX/'table_card.png', width, height)), lambda c, n: n.y < -.9)
    K.fit_uv(plate, (-a, 0), (a, height), (0, 2))
    K.move(plate, (0, 0, .0016), (-lean, 0, 0))
    return [K.join(plate, K.box('foot', (-a+.004, -t*.2, 0), (a-.004, deep, .0034), wood, .0005, 1))]


def _phone_glass(path, w, h):
    """Black glass with a sign and three lines of text near its middle."""
    from PIL import Image, ImageDraw, ImageFont
    W, H = 1024, round(1024*h/w)
    im = Image.new('RGB', (W, H), (12, 14, 16))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([W*.44, H*.42, W*.56, H*.47], 14, outline=(205, 210, 210), width=9)
    for y, s, text in ((.485, 40, 'service'), (.66, 66, 'Press to call us,'), (.71, 66, 'day and night'), (.77, 44, 'One touch for every service')):
        d.text((W*.5, H*y), text, fill=(205, 210, 210), font=ImageFont.load_default(s), anchor='mm')
    im.save(path)
    return path


@K.model
def desk_phone(width=.097, depth=.160, thick=.0350, tilt=18.5, fin=.006):
    """Black desk phone: a flat body that slopes down towards -y, where its lower edge stands on z = 0, held up by two fins at the back. Glass on the
    right, the handset's cradle on the left."""
    black, glass = K.material('phone_black', (.055, .062, .065), .42), K.material('phone_glass', rough=.07, image=_phone_glass(K.TEX/'desk_phone.png', .063, depth-.006))
    a, t = width/2, pi*tilt/180
    body = K.box('phone', (-a, 0, 0), (a, depth, thick), black, .0015, 2)
    K.cut(body, K.box('groove', (a-.0672, -.01, thick-.0012), (a-.0655, depth+.01, thick+.01), black))
    pane = K.box('pane', (a-.0645, .003, thick-.001), (a-.0015, depth-.003, thick+.0002), glass, .0002, 1)
    K.fit_uv(pane, (a-.0645, .003), (a-.0015, depth-.003), (0, 1))
    K.join(body, pane)
    K.move(body, (0, 0, 0), (tilt, 0, 0))
    far, up = depth*cos(t), depth*sin(t)
    side = [(far+.010, 0), (far+.034, 0), (far+.036, .010), (far-.006, up+.010), (far-.045, up-.006)]
    for s in (-1, 1):
        K.join(body, K.move(K.extrude(f'fin_{s}', [(y, z) for y, z in side], 0, fin, black, .0006, 1, 'yzx'), (s*(a-.002-fin/2)-fin/2, 0, 0)))
    return [body]


def _paper_cover(path, rgb, band, ink, high):
    """Front of a paperback, the spine at its left edge and the top at v = 0; bands at both ends, a drawing and lines of print."""
    from PIL import Image, ImageDraw
    w, h = 512, 720
    im = Image.new('RGB', (w, h), rgb)
    d = ImageDraw.Draw(im)
    e = int(h*high)
    for y in (0, h-e):
        d.rectangle((0, y, w, y+e), fill=band)
    d.ellipse((150, 120, 260, 210), fill=ink)
    d.ellipse((300, 90, 350, 170), fill=ink)
    d.arc((190, 160, 380, 330), 20, 200, fill=ink, width=9)
    for i in range(3):
        d.rectangle((110, 390+34*i, 400-60*i, 404+34*i), fill=ink)
    d.rectangle((90, h-e-60, 420, h-e-44), fill=tuple(c//2 for c in rgb))
    im.save(path)
    return path


@K.model
def paperback(size=(.147, .210, .0208), rgb=(226, 232, 230), band=(214, 220, 40), ink=(36, 42, 46), high=.045):
    """Closed paperback on its back cover, one stiff block: spine towards -x, top end towards -y, coloured bands at both ends."""
    w, l, t = size
    b, tag = .0011, f'{int(w*1e4)}_{int(t*1e4)}_{rgb[0]}'
    skin = K.material(f'paperback_{tag}', rough=.35, image=_paper_cover(K.TEX/f'paperback_{tag}.png', rgb, band, ink, high))
    cover = K.extrude('cover',
                      [(-w/2, 0), (w/2, 0), (w/2, b), (-w/2+.0015, b), (-w/2+.0015, t-b), (w/2, t-b), (w/2, t), (-w/2, t)],
                      -l/2, l/2, skin, 0, 1, axes='xzy')
    K.fit_uv(cover, (-w/2, l/2), (w/2, -l/2))
    return [cover, K.box('pages', (-w/2+.0017, -l/2+.0006, b+.0001), (w/2-.0006, l/2-.0006, t-b-.0001),
                         K.material('paperback_pages', (.90, .89, .84), .85), .0004, 1)]


@K.model
def lounge_chair(rgb=(.80, .50, .46), slope=28.6, floor=-.36):
    """Low padded bucket chair on a black foot, open towards -y. The seat is flat round the origin and climbs on both sides, `slope` degrees
    steep from x = 0 on, into thick rolled arms; a puffed back closes its +y side."""
    skin, black = K.material('chair_pink', rgb, .85), K.material('leg_black', (.035, .045, .05), .4)
    k = sin(slope*pi/180)/cos(slope*pi/180)
    half = [(.0, .0), (.012, .0065*k/.545), (.03, .03*k), (.10, .10*k), (.20, .20*k), (.255, .255*k), (.285, .175), (.305, .235), (.340, .268), (.385, .262), (.415, .220), (.420, .140), (.410, .0), (.370, -.085)]
    right = K.smooth(half[2:], 5)
    left = [(-.20-x, z) for x, z in right][::-1]
    prof = left+[(-.212, .0065*k/.545), (-.20, 0), (0, 0), (.012, .0065*k/.545)]+right
    seat = K.extrude('seat', prof[::-1], -.29, .27, skin, .006, 2, axes='xzy')
    loops = []
    for z, lo, hi, w in K.smooth([(-.08, .255, .33, .44), (.10, .262, .40, .485), (.30, .270, .455, .505), (.46, .300, .485, .47), (.55, .345, .480, .40), (.575, .385, .450, .33)], 4):
        loops.append([(-.10+w*(abs(cos(a))**.7)*(1 if cos(a) > 0 else -1), (lo+hi)/2+(hi-lo)/2*(abs(sin(a))**.7)*(1 if sin(a) > 0 else -1)+.004, z) for a in [2*pi*(i+.5)/48 for i in range(48)]])
    back = K.loft('back', loops, skin)
    post = K.revolve('post', [(0, floor+.012), (.24, floor), (.25, floor+.004), (.24, floor+.014), (.035, floor+.030), (.030, -.0955), (0, -.0955)], black, 40)
    return [seat, back, K.move(post, (-.10, 0, 0))]


@K.model
def egg_chair(r=.31, seat=.40):
    """White tub chair on a white foot, open towards -y, with an orange cushion lying back in it. The origin is the middle of the seat."""
    from models.doors import _cushion
    white, cloth = K.material('egg_white', (.90, .91, .90), .45), K.material('sofa_cloth', (.83, .50, .17), .8)
    pad = K.revolve('seat', [(0, -.09), (r-.03, -.09), (r-.008, -.080), (r, -.060), (r, -.022), (r-.006, -.007), (r-.022, 0), (0, 0)], white, 96)
    loops = []
    for i in range(41):                                  # the shell, one upright section per angle, higher and wider behind
        t = (-112+224*i/40)*pi/180
        h = .07+.40*cos(t/2)**4
        line = [(r+.004, -.088), (r+.012, 0), (r+.035+.05*h, h*.5), (r+.055+.13*h, h)]
        q = K.smooth(line, 4)
        cross = [(a, z) for a, z in q]+[(q[-1][0]+.012, q[-1][1]+.010), (q[-1][0]+.026, q[-1][1]+.002)]+[(a+.030, z-.004) for a, z in q[::-1][1:]]
        loops.append([(a*sin(t), a*cos(t), z) for a, z in cross])
    foot = K.revolve('foot', [(0, -seat), (.24, -seat), (.245, -seat+.006), (.235, -seat+.014), (.045, -seat+.035), (.035, -.0905), (0, -.0905)], white, 64)
    return [pad, K.loft('shell', loops, white), foot, _cushion('orange_pillow', (.40, .44, .12), cloth, (0, .165, .185), (50, 0, 0))]


@K.model
def glass_tray(r=.275, height=.50, disc=(.034, -.013, .132)):
    """Round side table: a smoked top in a pale raised rim, a wooden disc (x, y, radius) on it and three wooden legs. The origin is the middle of the top."""
    rim, smoke = K.material('tray_rim', (.88, .84, .74), .4), K.material('tray_smoke', (.36, .31, .22), .12)
    wood = K.material('tray_disc', (.72, .60, .45), .5)
    parts = [K.revolve('tray', [(0, -.010), (r-.0082, -.010), (r-.0082, -.0018), (0, -.0018)], smoke, 96),
             K.move(K.revolve('disc', [(0, -.0016), (disc[2], -.0016), (disc[2], 0), (0, 0)], wood, 96), (*disc[:2], 0)),
             K.revolve('rim', [(r-.008, -.022), (r, -.022), (r, .014), (r-.002, .016), (r-.006, .016), (r-.008, .014), (r-.008, -.022)][:-1], rim, 96)]
    for k in range(3):
        a = 2*pi*k/3+.5
        c, d = cos(a), sin(a)
        parts.append(K.loft(f'leg_{k}', [[(q*c+w*cos(2*pi*i/16), q*d+w*sin(2*pi*i/16), z) for i in range(16)] for q, z, w in ((r*.92, -height, .010),
                (r*.70, -.0225, .013))], wood))
    return parts
