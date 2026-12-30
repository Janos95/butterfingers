"""P06's breakfast hob. All dimensions in metres, all maps generated here."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from models import kit as K
from models.flip_pans import dark_pan, black_turner
from models.kit import model


def surface(name, image, rough, metal=0.):
    path = K.TEX/f'salad_kitchen_{name}.jpg'
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.clip(image, 0, 255).astype('uint8'))
    image.save(path, quality=94)
    return K.material('salad_kitchen_'+name, image=path, rough=rough, metal=metal)


def noise(rng, cells, shape):
    a = rng.standard_normal(cells, dtype='f4')
    return np.asarray(Image.fromarray(a).resize(shape[::-1], Image.BICUBIC))


def wood():
    rng = np.random.default_rng(85)
    y, x = np.indices((256, 768))
    v = y+4*np.sin(x/95+y/55)+noise(rng, (8, 5), x.shape)*2
    grain = 6*np.sin(v*1.4)+3*np.sin(v*2.03)+8*np.sin(v*.28)
    grain += 6*noise(rng, (240, 20), x.shape)+3*rng.standard_normal(x.shape)
    return surface('beech', [191, 122, 65]+grain[..., None], .46)


def scuffs(name, base, rough, metal, scale):
    rng = np.random.default_rng(23)
    shape = (512, 512)
    field = noise(rng, (10, 10), shape)+noise(rng, (80, 80), shape)+rng.standard_normal(shape)
    im = Image.fromarray(np.clip(base+field[..., None]*scale, 0, 255).astype('uint8'))
    draw = ImageDraw.Draw(im, 'RGBA')
    for x, y in rng.random((290, 2))*512:
        length = rng.exponential(23)
        draw.line((x, y, x+length*rng.normal()*.42, y+length), (246, 234, 211, int(rng.uniform(3, 23))))
    return surface(name, im, rough, metal)


def rounded_corners(grip):
    """Bow just the four chamfers of the grip, keeping the jaws' flats and all old corners."""
    loops = []
    for ring in np.array([tuple(v.co) for v in grip.data.vertices]).reshape(-1, 8, 3):
        loop = []
        for a, b in ring.reshape(4, 2, 3):
            loop.append(a)
            # The 2.5 mm corner was one chord. Ease into it on both sides,
            # scaling the offsets with the cross section at the tapered ends.
            n = np.sign(a+b)
            n[2] = 0
            scale = np.linalg.norm(b-a)/.0025/2
            for t, rise in ((.05, .066), (.24, .086), (.5, .095), (.76, .086), (.95, .066)):
                loop.append((1-t)*a+t*b+n*scale*rise*.001)
            loop.append(b)
        loops.append(loop)
    steel = grip.data.materials[0]
    K.bpy.data.objects.remove(grip)
    return K.loft('handle', loops, steel)


@model
def salad_turner():
    blade, neck, grip = black_turner()
    grip = rounded_corners(grip)
    blade.data.materials[0] = scuffs('nylon', [32, 30, 31], .37, 0., 2.6)
    K.fit_uv(blade, (-.042, -.236), (.042, -.122), axes=(0, 2))
    steel = scuffs('satin', [172, 169, 165], .28, .82, 3.)
    for ob in (neck, grip):
        ob.data.materials[0] = steel
        K.box_uv(ob, .055)
    return [blade, neck, grip]


@model
def salad_pan():
    # Reuse the exact spun shell, down to the tessellation of the lip.
    pan, old = dark_pan()
    K.bpy.data.objects.remove(old)
    pan.data.materials[0] = K.material('salad_kitchen_enamel', (.105, .079, .067), .31, .26)
    pan.data.materials[1] = scuffs('nonstick', [42, 34, 30], .425, .08, 2.2)
    pan.data.materials[2] = K.material('salad_kitchen_edge', (.58, .51, .43), .32, .71)
    K.fit_uv(pan, (-.131, -.131), (.131, .131))
    steel = K.material('salad_kitchen_ferrule', (.71, .68, .64), .22, .91)
    timber = wood()

    def handle(name, profile, mat):
        loops = [[(x, w*c, z+h*s) for c, s in K.circle(1., 28)] for x, z, w, h in profile]
        return K.loft(name, loops, mat)

    # A broad root tapers into an oval handle. The sling hole has a rolled steel lining.
    collar = handle('collar', [(.120, .030, .020, .009), (.132, .032, .030, .012),
                                (.136, .033, .029, .012)], steel)
    # Follow the curvature of the outer wall without crossing into the pan.
    for v in collar.data.vertices:
        if v.co.x < .125:
            v.co.x = np.sqrt((.1204+.48*(v.co.z-.03))**2-v.co.y**2)
    line = [(.135, .033, .029, .012), (.142, .034, .0295, .0126), (.175, .042, .018, .012),
            (.202, .048, .014, .0118), (.267, .060, .016, .013), (.297, .065, .017, .013),
            (.309, .067, .015, .011), (.316, .068, .009, .007), (.318, .068, .003, .002)]
    grip = handle('beech grip', line, timber)
    oval = K.rounded_rect((.267, -.007), (.310, .007), .0068, 8)
    hole = K.rounded_rect((.270, -.0048), (.307, .0048), .0047, 8)
    K.cut(grip, K.extrude('cutout', oval, .03, .10, timber))
    K.fit_uv(grip, (.13, -.033), (.32, .033))
    liner = K.extrude('eyelet', oval, -.0116, .0116, steel)
    K.cut(liner, K.extrude('punch', hole, -.02, .02, steel))
    K.bevel(liner, .00065, 2)
    for v in liner.data.vertices:
        v.co.z += .064+(v.co.x-.288)*.17
    return [pan]+[K.move(ob, rot=(0, 0, 215)) for ob in (collar, grip, liner)]


@model
def salad_plate():
    china = K.material('salad_kitchen_china', (.79, .77, .735), .23)
    plate = K.revolve('side plate', [(0, .003), (.058, .003), (.059, .0003), (.062, .0003),
                     (.064, .003), (.082, .004), (.103, .012), (.118, .016), (.120, .018),
                     (.119, .020), (.115, .020), (.100, .016), (.083, .009), (.074, .007),
                     (0, .007)], china, 64)
    rng = np.random.default_rng(567)
    out = [plate]
    # Diced tomato with skin and flesh, red onion with a lighter cut layer and scattered herbs.
    for name, n, rgb, inside in [('tomato', 39, (.87, .195, .09), (1., .44, .20)),
                                 ('onion', 32, (.44, .10, .25), (.87, .62, .70)),
                                 ('leaf', 19, (.15, .25, .055), (.31, .43, .11))]:
        skin = K.material('salad_kitchen_'+name, rgb, .29)
        flesh = K.material('salad_kitchen_cut_'+name, inside, .34)
        for i in range(n):
            r, a = .077*rng.random()**.79, rng.uniform(0, 2*pi)
            w = rng.uniform(.004, .011) if name != 'leaf' else .003
            h = w*rng.uniform(.48, 1.1)
            z = .007+rng.uniform(0, .012)*(1-r/.077)
            outline = [(w*x*rng.uniform(.75, 1.22), h*y*rng.uniform(.8, 1.23)) for x, y in K.circle(1, 6)]
            p = K.loft(name, [[(x*s, y*s, b) for x, y in outline] for s, b in
                               ((.84, 0), (1., .45*h), (.78, h))], skin)
            K.paint(p, flesh, lambda c, normal: normal.z > .7 or normal.y > .6)
            out.append(K.move(p, (r*cos(a), r*sin(a), z), (*rng.normal(0, 14, 2), rng.random()*360)))
    return out


@model
def salad_paper_roll():
    rng = np.random.default_rng(79)
    y, x = np.indices((640, 1024))
    quilt = (np.cos((x+y)*.125)+np.cos((x-y)*.125))**6
    paper = surface('towel', [232, 229, 225]+(rng.normal(0, 4, x.shape)-.38*quilt)[..., None], .86)
    card = K.material('salad_kitchen_card', (.50, .385, .26), .84)
    roll = K.revolve('kitchen paper', [(.022, .0003), (.057, .0003), (.058, .001), (.058, .239),
                     (.057, .24), (.022, .24)], paper, 56)
    tube = K.revolve('card tube', [(.0205, .0003), (.022, .0003), (.022, .2402), (.0205, .2402)], card, 36)
    edge = [(.0585*cos(a), .0585*sin(a)) for a in np.linspace(-1.84, -.46, 22)]+[(.064, -.014)]
    flap = K.extrude('loose end', edge+[(x*1.006, y*1.006) for x, y in edge[::-1]], .001, .239, paper)
    K.box_uv(flap, .31)
    return [roll, tube, flap]


KNOBS = [(.105+i*.059, -.186) for i in range(4)]
HOB = (-.144, -.244), (.356, .256)


def glass():
    """The hob's screen-printed burner positions, ignition stars, scales and stops."""
    rng = np.random.default_rng(940)
    shape = (1500, 1500)
    a = noise(rng, (18, 18), shape)+.65*noise(rng, (90, 90), shape)
    im = Image.fromarray(np.clip([20, 20, 24]+a[..., None]*1.4, 0, 255).astype('uint8'))
    draw = ImageDraw.Draw(im)
    ink = (201, 199, 187)
    for i, (x, y) in enumerate(KNOBS):
        u, v = (x-HOB[0][0])*3000, (HOB[1][1]-y)*3000
        draw.arc((u-68, v-68, u+68, v+68), 92, 240, ink, 2)
        draw.ellipse((u-5, v-74, u+5, v-64), outline=ink, width=2)
        for k in range(4):
            a, b = u+(-9 if k<2 else 9), v-110+(-9 if k % 2 else 9)
            draw.ellipse((a-6, b-6, a+6, b+6), fill=ink if i==k else None, outline=ink, width=2)
        for k in range(3):
            t = pi*k/3
            dx, dy = 9*cos(t), 9*sin(t)
            draw.line((u-48-dx, v-52-dy, u-48+dx, v-52+dy), ink, 3)
        for k in range(6):
            t = 1.48+k*.45
            r = 2+k*.55
            a, b = u+68*cos(t), v+68*sin(t)
            draw.ellipse((a-r, b-r, a+r, b+r), ink)
    return surface('hob', im, .20)


def range_top():
    iron = K.material('salad_kitchen_cast', (.16, .15, .145), .55, .34)
    black = K.material('salad_kitchen_stove', (.055, .050, .053), .32, .23)
    brass = K.material('salad_kitchen_heat', (.46, .365, .257), .37, .66)
    alloy = K.material('salad_kitchen_alloy', (.63, .60, .55), .33, .72)
    china = K.material('salad_kitchen_spark', (.80, .78, .735), .45)
    slab = K.box('ceramic', (*HOB[0], -.01), (*HOB[1], 0), glass(), .002, 2)
    out = [K.fit_uv(slab, *HOB)]
    # Dark spoked castings, stepped enamel wells and fluted gas ports under each cap.
    for x, y, s in [(0, 0, 1.), (-.032, .18, .71), (.219, .150, .9), (.211, -.037, .8)]:
        foot = K.revolve('well', [(0, .0001), (.077*s, .0001), (.076*s, .002), (.071*s, .004),
                         (.065*s, .004), (.060*s, .002), (.043*s, .002), (.041*s, .005), (0, .005)], black, 36)
        crown = K.revolve('crown', [(0, .0048), (.036*s, .0048), (.04*s, .011), (.04*s, .015), (0, .015)], brass, 48)
        K.paint(crown, black, lambda c, n: c.z > .011 and abs(n.z)<.1 and
                int(np.arctan2(c.y, c.x)*24/pi+48) % 2 == 0)
        cap = K.revolve('cap', [(0, .015), (.044*s, .015), (.044*s, .018), (.042*s, .020), (.037*s, .021), (0, .021)], iron, 40)
        pin = K.revolve('igniter', [(0, .002), (.003, .002), (.003, .012), (.0012, .014), (.001, .017), (0, .017)], china, 10)
        K.paint(pin, alloy, lambda c, n: c.z>.014)
        out.extend(K.move(ob, (x, y, 0)) for ob in (foot, crown, cap))
        out.append(K.move(pin, (x-.051*s, y, 0)))
        for j in range(4):
            profile = [(.037*s, .026), (.065*s, .019), (.070*s, .004), (.079*s, .0003),
                       (.096*s, .0003), (.093*s, .026), (.087*s, .035), (.039*s, .035)]
            rail = K.extrude('trivet', profile, -.0046, .0046, iron, .0014, 1, axes='xzy')
            out.append(K.move(rail, (x, y, 0), (0, 0, 45+90*j)))
    # Black barrels with spun metal caps and narrow indicator grooves.
    for i, (x, y) in enumerate(KNOBS):
        knob = K.revolve('control', [(0, .0002), (.020, .0002), (.020, .002), (.015, .003), (.015, .005),
                         (.017, .006), (.017, .022), (.016, .023), (.015, .0235), (0, .0235)], black, 32)
        K.paint(knob, alloy, lambda c, n: c.z>.022)
        mark = K.box('index', (-.00085, .007, .02345), (.00085, .015, .02365), black)
        out.extend(K.move(p, (x, y, 0), (0, 0, 67 if i==1 else 0)) for p in [knob, mark])
    return out


def splashback():
    """Printed glass panel behind the burners. A highball with lime, ice and a splash of water."""
    rng = np.random.default_rng(42)
    y, x = np.indices((900, 720), dtype='f4')
    n = noise(rng, (66, 56), x.shape)+.45*noise(rng, (190, 170), x.shape)
    pixels = np.zeros((*x.shape, 3), dtype='f4')+[15, 15, 20]
    u = x-358
    v = y-572
    # Background ice chips and whole lime.
    def layer(colour, alpha):
        pixels[:] += (colour-pixels)*np.clip(alpha, 0, 1)[..., None]

    for cx, cy, w in ((584, 700, 107), (96, 774, 95)):
        d = np.hypot((x-cx)*.87, y-cy)+n
        light = (1-d/w)*.38+.54*np.exp(-((x-cx-40)**2+(y-cy+50)**2)/2100)
        layer([38, 64, 18]+light[..., None]*[125, 150, 76], (w-d)/3)
    glass = (abs(u)<138+.065*v) & (abs(v)<197)
    layer([69, 78, 44], glass*.95)
    # Distorted cubes inside the drink and crushed ice on the counter.
    for inside in (True, False):
        for _ in range(39 if inside else 300):
            cx, cy = rng.uniform([230, 390], [490, 745]) if inside else rng.uniform([0, 760], [720, 865])
            w = rng.uniform(28, 67) if inside else rng.uniform(8, 26)
            a = rng.random()*pi
            sl = np.s_[max(0, int(cy-105)):int(cy+105), max(0, int(cx-105)):int(cx+105)]
            dx, dy = x[sl]-cx, y[sl]-cy
            p, q = dx*cos(a)+dy*sin(a), dx*sin(a)-dy*cos(a)
            d = np.maximum(abs(p), abs(q)*1.2)+n[sl]*2
            value = rng.uniform(.16, .79)+.26*(p>q)+.23*np.exp(-((d-w+3)/3)**2)
            rgb = value[..., None]*([214, 207, 144] if inside else [174, 173, 188])
            mask = np.clip((w-d)/4, 0, 1)*(.72*glass[sl] if inside else .78)
            pixels[sl] += (rgb-pixels[sl])*mask[..., None]
    for cx, cy, w, a in ((377, 425, 98, .45), (308, 604, 86, -.9), (412, 672, 79, .34),
                          (230, 804, 83, -.3), (470, 802, 77, -.6)):
        p, q = (x-cx)*cos(a)+(y-cy)*sin(a), (y-cy)*cos(a)-(x-cx)*sin(a)
        d = np.hypot(p, q*1.55)+2*n
        layer([73, 109, 28], (w-d).clip(0, 1)*(q>0))
        layer([207, 218, 127], (w-d-9).clip(0, 1)*(q>0))
        veins = np.abs(np.sin(10*np.arctan2(1.55*q, p)))
        layer([149, 165, 52], (w-d-16).clip(0, 1)*(q>5)*veins)
    shine = abs(u)-.065*v
    layer([237, 238, 200], glass*(.62*np.exp(-((shine-113)/9)**2)+.43*(shine>133)+.4*(v>182)))
    # Ribbons of water and broken highlights on the spray.
    d = abs(u)-146-.45*np.maximum(-v-189, 0)+9*n
    top = y-170-.31*u-33*np.sin(u/81)+8*n
    water = np.minimum(abs(d), abs(top))
    layer([157, 169, 178], (top>-12)*(d<12)*(y<403)*(.15+.72*np.exp(-(water/6)**2))*(.9+.45*n))
    im = Image.fromarray(np.clip(pixels, 0, 255).astype('uint8'))
    draw = ImageDraw.Draw(im, 'RGBA')
    for _ in range(410):
        x0, y0 = rng.uniform(14, 706), rng.uniform(46, 398)
        if water[int(y0), int(x0)] < 62:
            r = rng.exponential(2.3)
            draw.ellipse((x0-r, y0-r, x0+r, y0+r), outline=(235, 238, 240, 170), width=2)
    return surface('lime', im.filter(ImageFilter.GaussianBlur(1.4)), .22)


def room():
    rng = np.random.default_rng(314)
    stone = noise(rng, (46, 46), (768, 768))*2.5+rng.standard_normal((768, 768))*5
    worktop = surface('stone', [34, 33, 35]+stone[..., None], .39)
    ivory = K.material('salad_kitchen_lacquer', (.86, .84, .80), .27)
    grout = K.material('salad_kitchen_joint', (.23, .216, .21), .64)
    tile = K.material('salad_kitchen_tile', (.112, .106, .124), .27)
    rail = K.material('salad_kitchen_trim', (.55, .54, .53), .26, .78)
    floor = surface('oak', [175, 163, 151]+(noise(rng, (210, 10), (256, 640))*7+
                    noise(rng, (36, 4), (256, 640))*10)[..., None], .62)
    out = [K.box('backing', (-2.3, .313, -.90), (2.3, .38, 1.7), grout),
           K.box('base units', (-1.65, -.27, -.90), (1.65, .30, -.04), ivory),
           K.box('counter', (-1.65, -.30, -.04), (1.65, .30, -.0101), worktop, .003, 2),
           K.box('splashback', (-.144, .3005, 0), (.356, .31, .625), splashback(), .002, 1)]
    K.fit_uv(out[-1], (-.144, 0), (.356, .625), axes=(0, 2))
    K.box_uv(out[-2], .48)
    for x0, x1, y0, y1 in [(-1.65, -.144, -.30, .30), (.356, 1.65, -.30, .30),
                            (-.144, .356, -.30, -.244), (-.144, .356, .256, .30)]:
        out.append(K.box_uv(K.box('granite', (x0, y0, -.0101), (x1, y1, 0), worktop, .0014, 1), .48))
    for j in range(2):
        for i in range(4):
            x0 = -.144-.40*(i+1) if j==0 else .356+.40*i
            for z in (0, .306, .612):
                out.append(K.box('tile', (x0+.001, .301, z), (x0+.399, .312, z+.304), tile, .001, 1))
            out.append(K.box('unit', (x0+.001, .225, .625), (x0+.399, .30, 1.37), ivory, .003, 2))
            out.append(K.box('pull', (x0+.352, .207, .665), (x0+.364, .225, .836), rail, .003, 1))
    out += [K.box('side wall', (-2.07, -3., -.90), (-2.0, .313, 1.7), ivory),
            K.box('opposite wall', (-2., -3.0, -.90), (2.27, -2.95, 1.7), ivory),
            K.box('end wall', (2.27, -3., -.9), (2.35, .315, 1.7), ivory),
            K.box('skirting', (2.25, -3., -.90), (2.27, .313, -.803), grout),
            K.box('floor bed', (-3., -3., -.99), (2.3, .313, -.931), grout)]
    for i in range(16):
        y = .30-i*.203
        for x in (-2.75, -1.5, -.25, 1., 2.25):
            a = x-.47*(i % 2)
            out.append(K.fit_uv(K.box('plank', (a, y-.202, -.93), (a+1.249, y, -.901), floor),
                                (a, y-.202), (a+1.25, y)))
    # A large source over the near edge of the counter, warm like the light under the hood.
    lamp = K.material('salad_kitchen_light', (1., .92, .83), emit=10.)
    out.append(K.box('kitchen light', (-1.06, -1.24, 1.54), (.54, -.25, 1.58), lamp))
    return out


def drainer():
    """On the right of the hob, a slatted steel rack, condiments and an empty dinner plate."""
    steel = K.material('salad_kitchen_rack', (.69, .68, .665), .25, .77)
    china = K.material('salad_kitchen_porcelain', (.905, .902, .87), .19)
    out = [K.box('cross rail', (x, -.005, .0002), (x+.006, .205, .006), steel, .002, 1)
           for x in (.406, .659)]
    for i in range(8):
        y = .002+i*.028
        out.append(K.box('rod', (.379, y, .006), (.689, y+.006, .012), steel, .0027, 2))
    board = K.box('breadboard', (.385, -.286, .0002), (.682, -.013, .015), wood(), .006, 3)
    out.append(K.fit_uv(board, (.38, -.29), (.69, -.01)))
    plate = K.revolve('dinner plate', [(0, .019), (.072, .019), (.073, .015), (.076, .015), (.079, .019),
                      (.091, .023), (.117, .039), (.122, .044), (.120, .046), (.114, .045),
                      (.093, .032), (.084, .026), (.071, .024), (0, .024)], china, 56)
    out.append(K.move(plate, (.532, -.151, 0)))
    for i, (x, h, rgb, cap) in enumerate([(.425, .155, (.93, .92, .89), (.08, .18, .52)),
                                         (.519, .217, (.40, .365, .115), (.94, .68, .08)),
                                         (.602, .25, (.09, .173, .085), (.11, .095, .09))]):
        # Opaque plastic shaker and dark oil bottles with neck rings and paper labels.
        mat = K.material(f'salad_kitchen_bottle{i}', rgb, .34 if not i else .16)
        lid = K.material(f'salad_kitchen_lid{i}', cap, .32)
        label = Image.new('RGB', (384, 192), ['#e8edf0', '#14734b', '#e9dfbd'][i])
        d = ImageDraw.Draw(label)
        ink = ['#324674', '#efe8b5', '#455330'][i]
        for y in [8, 12, 178, 182]:
            d.line((0, y, 384, y), ink, 2)
        for j in range(16):
            d.line((28, 33+j*8, 116-j%3*9, 33+j*8), ink, 2)
        d.ellipse((229, 32, 339, 142), outline=ink, width=3)
        d.ellipse((254, 59, 281, 96), fill=ink)
        d.ellipse((282, 72, 310, 115), fill=ink)
        d.arc((255, 27, 312, 71), 30, 165, ink, 5)
        w = .023 if not i else .014
        profile = [(0, .0002), (.031, .0002), (.036, .006), (.036, .021),
                   (.036, h*.66), (.036, h*.74), (.034, h*.78), (w, h*.86), (w, h-.026),
                   (w+.002, h-.025), (w+.002, h-.023), (w, h-.022), (w, h-.020),
                   (w+.001, h-.019), (w+.001, h-.002), (w, h), (0, h)]
        bottle = K.revolve('condiment', profile, mat, 28)
        K.paint(bottle, lid, lambda c, n: c.z > h-.020)
        K.paint(bottle, surface(f'wrap{i}', label, .46), lambda c, n: .021<c.z<h*.66)
        uv = bottle.data.uv_layers.active.data
        for l in bottle.data.loops:
            v = bottle.data.vertices[l.vertex_index].co
            uv[l.index].uv.y = (v.z-.021)/(h*.66-.021)
        out.append(K.move(bottle, (x, .256, 0)))
    return out


def perforated(steel):
    """One continuous steel sleeve. Each field of eight quads surrounds a punched hole."""
    import bmesh
    bm = bmesh.new()
    verts = {}

    def vertex(i, j, r):
        a = (i % 14)*2*pi/14
        key = (a, j, r)
        if key not in verts:
            verts[key] = bm.verts.new((r*cos(a), r*sin(a), .004+j*.025))
        return verts[key]

    def bridge(a, b):
        for k in range(len(a)):
            bm.faces.new([a[k-1], a[k], b[k], b[k-1]])

    for i in range(14):
        for j in range(6):
            holes = []
            for r in (.05, .052):
                border = [vertex(i+.5+x, j+.5+y, r) for x, y in
                          [(.5, 0), (.5, .5), (0, .5), (-.5, .5), (-.5, 0), (-.5, -.5), (0, -.5), (.5, -.5)]]
                hole = [vertex(i+.5+.18*x, j+.5+.17*y, r) for x, y in K.circle(1, 8)]
                bridge(border, hole)
                holes.append(hole)
            bridge(*holes)
    for j in (0, 6):
        bridge(*[[vertex(i/2, j, r) for i in range(28)] for r in (.05, .052)])
    return K._object('caddy', bm, steel)


def prep():
    steel = K.material('salad_kitchen_bucket', (.64, .61, .59), .30, .74)
    cream = K.material('salad_kitchen_glaze', (.87, .843, .78), .24)
    rose = K.material('salad_kitchen_pink', (.80, .535, .485), .26)
    walnut = K.material('salad_kitchen_walnut', (.52, .28, .14), .52)
    out = []
    for x, y, mat in [(-.483, .021, rose), (-.64, .056, cream)]:
        bowl = K.revolve('bowl', [(0, .0002), (.031, .0002), (.033, .004), (.045, .009), (.056, .02),
                         (.064, .035), (.067, .053), (.066, .056), (.063, .056), (.06, .036),
                         (.052, .023), (.042, .014), (.031, .009), (0, .009)], mat, 32)
        K.paint(bowl, cream, lambda c, n: n.z>.15)
        out.append(K.move(bowl, (x, y, 0)))
    base = K.revolve('foot', [(0, .0002), (.05, .0002), (.052, .004), (0, .004)], steel, 28)
    out.extend(K.move(ob, (-.549, .205, 0)) for ob in (perforated(steel), base))
    for i, (dx, tilt, mat) in enumerate([(-.036, -11, walnut), (.016, 8, wood()), (.003, -4, steel)]):
        spoon = K.revolve('spoon', [(0, .006), (.006, .008), (.006, .199), (.009, .215),
                          (.021, .238), (.023, .257), (.017, .28), (.009, .286), (0, .288)], mat, 16)
        for v in spoon.data.vertices:
            if v.co.z > .21:
                v.co.y = .010*(1-(v.co.x/.025)**2)-.19*v.co.y
        K.box_uv(spoon, .28)
        out.append(K.move(spoon, (-.549+dx-tilt*.002, .192+.013*i, 0), (-2*i, tilt, 15*i+35)))
    for i in range(4):
        path = [(.031*sin(t), 0, .173+.119*abs(sin(t/2))) for t in np.linspace(.02, 2*pi-.02, 21)]
        wire = K.sweep('wire', path, K.circle(.0011, 5), steel, (0, 1, 0))
        out.append(K.move(wire, (-.513, .223, -.003), (0, 0, i*45)))
    out.append(K.move(K.revolve('whisk', [(0, 0), (.007, .006), (.007, .168), (0, .168)], steel, 16),
                      (-.539, .223, .006), (0, 9, 0)))
    return out


def extras():
    # Check tea towel, rumpled between the utensil pot and kitchen roll.
    rng = np.random.default_rng(26)
    y, x = np.indices((384, 384))
    weft = (x % 64 < 9).astype(float)+(y % 64 < 9)
    cloth = surface('check', [234, 222, 206]+(rng.normal(0, 6, x.shape)-np.minimum(weft, 1.35)*115)[..., None], .93)
    loops = []
    for t in np.linspace(-1, 1, 24):
        ring = []
        for a, b in K.circle(1., 22):
            f = 1-.4*t**8
            x = .034*a*f+.006*sin(7*t)
            z = .024*(1+b*f)+.006*(1+b)*sin(4*pi*a+4*t)+.003*cos(t*8)
            ring.append((x, .063*t+.006*a*sin(7*t), max(.0002, z)))
        loops.append(ring)
    towel = K.loft('tea towel', loops, cloth)
    K.box_uv(towel, .095)
    out = [K.move(towel, (-.449, .167, 0), (0, 0, 16))]

    # The black and brushed-steel toaster beyond the rack.
    black = K.material('salad_kitchen_toaster', (.085, .078, .081), .29)
    steel = K.material('salad_kitchen_brushed', (.53, .54, .55), .33, .68)
    foot = K.box('plinth', (.759, .019, .0002), (1.024, .176, .014), black, .005, 2)
    body = K.box('toaster', (.742, .008, .014), (1.042, .188, .186), black, .031, 5)
    cover = K.box('top', (.762, .031, .182), (1.022, .165, .189), steel, .003, 2)
    for y in (.069, .127):
        slot = K.rounded_rect((.79, y-.017), (.994, y+.017), .008, 3)
        for ob in (body, cover):
            K.cut(ob, K.extrude('slot', slot, .047, .20, black))
        for dy in (-.012, .012):
            out.append(K.box('guide', (.789, y+dy-.001, .17), (.995, y+dy+.001, .172), steel))
    out += [foot, body, cover, K.box('track', (.741, .092, .060), (.743, .105, .150), steel),
            K.box('lever', (.713, .078, .128), (.746, .119, .14), black, .004, 2)]
    return out


@model
def salad_gas_hob():
    return range_top()+room()+drainer()+prep()+extras()
