"""Things of (DROID, seven rooms): a rubber duck, a bat, a flat sales box, a wicker basket and others, with the rooms they were filmed in."""
from math import cos, degrees, pi, sin

import numpy as np

from models import kit as K


def _blob(name, middle, radii, mat, n=32, m=16, power=2., low=None):
    """A closed rounded body: an ellipsoid, squarer from above with a higher power. low: cut flat there, z."""
    line = [(-cos(pi*k/m), sin(pi*k/m)) for k in range(1, m)]
    loops = [[(middle[0]+radii[0]*b*x, middle[1]+radii[1]*b*y, middle[2]+radii[2]*a) for x, y in K.oval(0, 0, 1, 1, 1, power, n)] for a, b in line]
    if low is not None:
        loops = [[(x, y, max(z, low)) for x, y, z in l] for l in loops]
    return K.loft(name, loops, mat)


@K.model
def rubber_duck(length=.054, width=.0390, height=.0510, rgb=(.96, .31, .005)):
    """Rubber duck, plain orange, its beak towards +x, standing on a flat spot on z = 0. width: of the body, across y."""
    rubber = K.material('marker_duck', rgb, .55)
    s, w, h = length/.054, width/2, height/.0510
    ob = _blob('duck', (-.004*s, 0, .0165*h), (.0225*s, w, .0180*h), rubber, 32, 18, 2.3, low=.0)
    tail = K.loft('tail', [[(x*s, y, z*h) for x, y, z in l] for l in (
        [(-.010, .010*cos(a), .022+.007*sin(a)) for a in np.linspace(0, 2*pi, 16, endpoint=False)],
        [(-.0215+.001*sin(a), .0070*cos(a), .0265+.0050*sin(a)) for a in np.linspace(0, 2*pi, 16, endpoint=False)],
        [(-.0275+.001*sin(a), .0030*cos(a), .0320+.0022*sin(a)) for a in np.linspace(0, 2*pi, 16, endpoint=False)])], rubber)
    K.join(ob, tail)
    K.join(ob, _blob('neck', (.0080*s, 0, .0290*h), (.0105*s, .0105, .0110*h), rubber, 24, 12))
    K.join(ob, _blob('head', (.0085*s, 0, .0385*h), (.0125*s, .0120, .0125*h), rubber, 28, 14))
    K.join(ob, _blob('beak', (.0200*s, 0, .0365*h), (.0065*s, .0065, .0024*h), rubber, 20, 8))
    ob.name = 'duck'
    return [ob]


@K.model
def toy_dumbbell(length=.062, r=.0125, bar=.0050):
    """Black toy dumbbell of plastic, lying along x on z = 0: two six-sided heads on a round bar."""
    black = K.material('marker_dumbbell', (.028, .028, .032), .45)
    h, a = length/2, r*cos(pi/6)
    head = [(r*cos(pi*k/3), a+r*sin(pi*k/3)) for k in range(6)]
    ob = K.extrude('dumbbell', head, -h, -h+.018, black, .0015, 2, axes='yzx')
    K.join(ob, K.extrude('head_b', head, h-.018, h, black, .0015, 2, axes='yzx'))
    K.join(ob, K.sweep('bar', [(-h+.010, 0, a), (0, 0, a), (h-.010, 0, a)], K.circle(bar, 16), black, (0, 0, 1)))
    return [ob]


@K.model
def open_marker(r=.0088, length=.122):
    """Whiteboard marker without its cap, lying along x on z = 0, its black tip at +x: white barrel with a black print."""
    white, black = K.material('marker_marker_white', (.88, .88, .87), .35), K.material('marker_marker_black', (.03, .03, .033), .4)
    h, n = length/2, 24
    line = [(0, -h), (r-.0008, -h), (r, -h+.0008), (r, -h+.020), (r, h-.046), (r, h-.034), (r-.0016, h-.0335),
            (r-.0022, h-.018), (r-.0045, h-.012), (.0032, h-.0045), (.0014, h-.0002), (0, h)]
    ob = K.revolve('marker', line, white, n)
    K.paint(ob, black, lambda c, _: -h+.020 < c.z < h-.046 and c.y > -.3*r or c.z > h-.008)
    return [K.move(ob, (0, 0, r), (0, 90, 0))]


@K.model
def black_marker_cap(r=.0092, length=.031):
    """The black cap of a marker, lying along x on z = 0."""
    black = K.material('marker_marker_black', (.03, .03, .033), .4)
    h = length/2
    return [K.move(K.revolve('cap',
                             [(0, -h), (r-.001, -h), (r, -h+.001), (r, h-.009), (r-.0022, h-.0085), (r-.0030, h-.001), (r-.0040, h), (0, h)],
                             black, 24), (0, 0, r), (0, 90, 0))]


def _badge(path):
    """White lacquer with a red letter badge on the side, unrolled. Our own drawing: a red eight-sided shield with a white tree."""
    from PIL import Image, ImageDraw
    w, h = 2048, 1600
    im = Image.new('RGB', (w, h), (240, 240, 240))
    d = ImageDraw.Draw(im)
    x, y, a, b = w//2, 760, 230, 330
    shield = [(x-a, y-b+110), (x-a+110, y-b), (x+a-110, y-b), (x+a, y-b+110), (x+a, y+b-110), (x+a-110, y+b), (x-a+110, y+b), (x-a, y+b-110)]
    d.polygon(shield, fill=(205, 52, 18))
    d.polygon([(x, y-b+40), (x+110, y+120), (x+36, y+100), (x+40, y+b), (x-40, y+b), (x-36, y+100), (x-110, y+120)], fill=(240, 240, 240))
    d.polygon([(x+a+4, y-60), (x+a-160, y-60), (x+a-160, y-20), (x+a+4, y-20)], fill=(240, 240, 240))
    d.polygon([(x-a-4, y+80), (x-a+160, y+80), (x-a+160, y+120), (x-a-4, y+120)], fill=(240, 240, 240))
    im.save(path)
    return path


@K.model
def pale_board_room(ground=-.80, wall=.800, h=1.75):
    """Meeting corner: at x = `wall` a pale wall with a big whiteboard and its little tray, a window front with dark blinds at -y, black carpet, one black mesh chair."""
    pale, white = K.material('marker_wall', (.70, .69, .66), .85), K.material('marker_board', (.80, .80, .83), .22)
    alu, black = K.material('marker_tray', (.72, .72, .73), .35, .5), K.material('marker_carpet', (.040, .042, .045), .97)
    frame, net = K.material('marker_frame', (.03, .03, .033), .5), K.material('marker_net', (.075, .078, .085), .85)
    glass, dark = K.material('marker_window', (.62, .74, .86), .5, emit=1.6), K.material('marker_blind', (.10, .13, .19), .6)
    lamp, wood = K.material('marker_lamp', (1., .985, .95), .5, emit=11.), K.material('marker_door', (.50, .30, .14), .55)
    x0, y0, y1 = -2.2, -2.4, 1.35
    parts = [K.box('floor', (x0-.1, y0-.1, ground-.06), (wall+.1, y1+.1, ground), black), K.box('ceiling', (x0-.1, y0-.1, h), (wall+.1, y1+.1, h+.06), white),
             K.box('wall_board', (wall, y0, ground+.0002), (wall+.1, y1+.1, h-.0002), pale),
             K.box('wall_side', (x0, y1, ground+.0002), (wall-.0002, y1+.1, h-.0002), pale),
             K.box('wall_back', (x0-.1, y0, ground+.0002), (x0-.0002, y1+.1, h-.0002), pale),
             K.box('board', (wall-.020, -.62, .045), (wall-.0002, .66, 1.24), white, .003, 1),
             K.box('tray', (wall-.075, -.49, .135), (wall-.0202, -.15, .143), alu, .002, 1),
             K.box('tray_back', (wall-.028, -.49, .1432), (wall-.0202, -.15, .175), alu, .002, 1)]
    parts += [K.box('window', (x0, y0-.1, ground+.0002), (wall-.0002, y0-.02, h-.0002), glass),
              K.box('sill', (x0, y0-.0198, ground+.0002), (wall-.0002, y0+.02, -.10), dark),
              K.box('post_a', (-.05, y0-.0198, -.0998), (.03, y0+.02, h-.0002), frame),
              K.box('post_b', (-1.25, y0-.0198, -.0998), (-1.15, y0+.02, h-.0002), wood),
              K.box('blind', (.0302, y0-.0198, .95), (wall-.0002, y0+.01, h-.0002), dark)]
    parts += [K.box(f'lamp_{i}', (x-.15, y-.6, h-.04), (x+.15, y+.6, h-.0005), lamp) for i, (x, y) in enumerate(((.0, .3), (.0, -1.4), (-1.3, -.3)))]
    chair = [K.box('seat', (-.24, -.24, -.33), (.24, .24, -.27), net, .02, 2), K.sweep('back',
                   K.smooth([(-.26, 0, -.26), (-.29, 0, -.05), (-.30, 0, .28)], 4),
                   K.rounded_rect((-.21, -.008), (.21, .008), .004, 2), net, (0, 1, 0)),
             K.box('column', (-.025, -.025, ground+.0702), (.025, .025, -.3302), frame, .004, 1),
             K.box('foot_a', (-.27, -.03, ground+.0002), (.27, .03, ground+.07), frame, .01, 1),
             K.sweep('spine', [(-.18, 0, -.345), (-.31, 0, -.345), (-.325, 0, -.10)], K.circle(.012, 10), frame, (0, 1, 0))]
    parts += [K.move(o, (.52, -1.42, 0), (0, 0, 100)) for o in chair]
    return K.cut_up(parts)


@K.model
def marker_black_cart(ground=-.80, x0=-.62, x1=.165, y0=-.355, y1=.355):
    """The arm's black cart: a perforated plate with its upper side at z = 0 on two posts that stand well back, so that a table's edge can go under the plate."""
    black, steel = K.material('marker_cart', (.030, .032, .036), .5), K.material('marker_cart_post', (.10, .10, .11), .4, .4)
    parts = [K.box('plate', (x0, y0, -.018), (x1, y1, -.0006), black, .004, 2), K.box('frame', (x0+.05, -.20, -.075), (.02, .20, -.0182), steel, .003, 1)]
    parts += [K.box(f'post_{i}', (x, -.05, ground+.0502), (x+.08, .05, -.0752), steel, .003, 1) for i, x in enumerate((x0+.10, -.09))]
    parts.append(K.box('foot', (x0, -.24, ground+.0002), (.05, .24, ground+.05), black, .004, 1))
    return parts


def _block(name, size, mat, step=.005, r=.0012):
    """An upright box with points about every `step` on its four sides, standing on z = 0; the top and the foot are plain."""
    x, y, h = size
    line = K.subdivide([(-x/2+r, -y/2), (x/2-r, -y/2), (x/2, -y/2+r), (x/2, y/2-r), (x/2-r, y/2), (-x/2+r, y/2), (-x/2, y/2-r), (-x/2, -y/2+r)], step)
    k = lambda a: [(u*(1-2*a/x), v*(1-2*a/y)) for u, v in line]
    z = [(.0006, 0), (0, .0008), *((0, b) for b in np.linspace(.0008, h-.0008, max(2, round(h/step)+1))[1:-1]), (0, h-.0008), (.0006, h)]
    return K.loft(name, [[(u, v, b) for u, v in k(a)] for a, b in z], mat)


def _cocoa(path):
    """Print of a chocolate box: dark brown with a splash of milk, cream lettering below. Our own drawing."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1024, 620                                                               # long along u
    im = Image.new('RGB', (w, h), (84, 56, 44))
    d = ImageDraw.Draw(im)
    for i in range(660):
        d.line([(i, 0), (i, h)], fill=tuple(int(a+(b-a)*i/660) for a, b in zip((52, 34, 30), (150, 104, 82))))
    d.rectangle([660, 0, w, h], fill=(34, 20, 18))
    r = np.random.default_rng(4)
    for x, y, s in zip(170+150*r.random(60), 90+440*r.random(60), 6+26*r.random(60)**2):
        d.ellipse([x-s, y-s*.7, x+s, y+s*.7], fill=(226, 226, 228))
    d.polygon([(200, 130), (290, 230), (300, 330), (270, 460), (220, 500), (200, 400), (170, 330), (180, 220)], fill=(226, 226, 228))
    for x, y in ((400, 180), (440, 330), (500, 250), (380, 430), (540, 420)):
        d.ellipse([x-26, y-18, x+26, y+18], fill=(196, 150, 84))
    t = Image.new('RGB', (h, 364), (34, 20, 18))
    e = ImageDraw.Draw(t)
    e.text((h//2, 90), 'MILK', fill=(214, 184, 120), font=ImageFont.load_default(56), anchor='mm')
    e.text((h//2, 180), 'CHOCOLATE', fill=(232, 222, 205), font=ImageFont.load_default(88), anchor='mm')
    e.line([(90, 250), (h-90, 250)], fill=(214, 184, 120), width=6)
    im.paste(t.rotate(90, expand=True), (660, 0))
    im.save(path)
    return path


@K.model
def chocolate_box(size=(.0760, .0480, .0150)):
    """Small flat brown cardboard box of chocolate, lying on z = 0, long along x: printed top, plain copper-brown ends and pale sides."""
    top = K.material('marker_cocoa', rough=.42, image=_cocoa(K.TEX/'marker_cocoa.jpg'))
    side, end = K.material('marker_cocoa_side', (.62, .50, .43), .6), K.material('marker_cocoa_end', (.55, .33, .22), .55)
    ob = _block('chocolate', size, top)
    K.fit_uv(ob, (-size[0]/2, -size[1]/2), (size[0]/2, size[1]/2))
    K.paint(ob, side, lambda c, n: abs(n.y) > .7)
    K.paint(ob, end, lambda c, n: abs(n.x) > .7)
    return [ob]


@K.model
def marker_cream_bowl(r=.0410, foot=.0190, height=.0400, wall=.0024):
    """Small round bowl of cream-coloured plastic, standing on z = 0."""
    m = K.material('marker_cream', (.90, .86, .62), .22)
    out = K.smooth([(foot, 0), (.74*r, .12*height), (.905*r, .36*height), (.975*r, .66*height), (r, height-.0010)], 5)
    inn = K.smooth([(foot-.002, .0030), (.74*r-wall, .12*height+.0022), (.905*r-wall, .36*height+.0014),
                    (.975*r-wall, .66*height+.0006), (r-wall, height-.0010)], 5)
    return [K.revolve('bowl', [(0, 0)]+[tuple(p) for p in out]+[(r-wall/2, height)]+[tuple(p) for p in inn[::-1]]+[(0, .0030)], m, 64)]


def _bat_skin(path, dents=True):
    """Red foam rubber with a dark round badge and a row of dark bars, unrolled round the bat, and the dark holes of the handle. Our own drawing, no words."""
    from PIL import Image, ImageDraw
    w, h = 1024, 2816                                                              # round the bat, along it (0 to 560 mm: 5 px a mm)
    im = Image.new('RGB', (w, h), (222, 62, 12))
    d = ImageDraw.Draw(im)
    x, dark, s = w//2, (62, 22, 16), 5
    d.ellipse((x-125, 45*s, x+125, 45*s+230), outline=dark, width=16)
    d.ellipse((x-85, 45*s+37, x+85, 45*s+193), outline=dark, width=12)
    d.polygon([(x-50, 45*s+145), (x, 45*s+70), (x+50, 45*s+145)], fill=dark)
    y = 105*s
    for k, b in enumerate((26, 18, 30, 24, 0, 18, 26, 22, 30, 0, 28, 24, 30, 26)):
        if b:
            d.rectangle((x-42, y, x+42, y+b), fill=dark)
            if k % 2:
                d.rectangle((x-14, y+6, x+20, y+b-6), fill=(222, 62, 12))
        y += b+14 if b else 24
    for row in range(12):
        for k in range(8):
            u, v = (k+.5*(row % 2))*w/8, (358+13*row)*s
            d.ellipse((u-34, v-14, u+34, v+14), fill=dark)
    im.save(path)
    return path


@K.model
def red_bat(length=.530, fat=.0310, held=.0245, neck=.0200, handle=.0130):
    """Red toy baseball bat of firm foam, lying on the plane z = 0 along +x: the middle of its fat end at x = 0, silver cap, barrel getting thinner (radius `held` at 19 cm), silver collar, thin handle with
    dark holes. Points every 5 mm where a hand takes it."""
    red = K.material('marker_bat', rough=.75, image=_bat_skin(K.TEX/'marker_bat.jpg'))
    silver = K.material('marker_bat_silver', (.52, .53, .55), .35, .6)
    at, r = zip(*[(0, fat-.0012), (.10, fat-.0012), (.19, held), (.305, neck)])
    f = lambda x: float(np.interp(x, at, r))
    line = [(0, 0), (fat-.010, 0), (fat-.0045, .0015), (fat-.001, .006), (fat, .012), (fat, .030), (fat, .060)]
    line += [(min(fat, f(x)+.0012*max(0, 1-x/.19)), x) for x in np.arange(.080, .2901, .005)]+[(neck, .300),
            (neck-.002, .3045), (handle+.0010, .306), (handle+.0010, .322), (handle+.0010, .340), (handle, .341)]
    line += [(handle, x) for x in np.arange(.36, length-.011, .02)]+[(handle, length-.010), (handle+.0010, length-.0095),
            (handle+.0010, length-.001), (handle, length), (0, length)]
    ob = K.revolve('bat', line, red, 64)
    uv = ob.data.uv_layers['UVMap'].data
    for l in ob.data.loops:
        uv[l.index].uv = uv[l.index].uv[0], 1-min(max(ob.data.vertices[l.vertex_index].co.z/.5632, .002), .998)
    K.paint(ob, silver, lambda c, n: c.z < .0012 or .3055 < c.z < .3405 or c.z > length-.0094)
    rests = [((q[0]-p[0])/(q[1]-p[1]), p) for p in line for q in line if p[1] < .20 < q[1]]       # the two rings it lies on, before and behind its middle
    slope, p = next((k, p) for k, p in rests if all(r <= p[0]+k*(x-p[1])+1e-7 for r, x in line))
    ob = K.move(K.move(ob, rot=(0, 90, 0)), rot=(0, -degrees(np.arctan(slope)), 0))
    return [K.move(ob, (0, 0, -min(v.co.z for v in ob.data.vertices)))]


def _plaid(path):
    """One repeat of the bed cover, 225 mm along the bed by 310 mm across it: navy, grey and cream checks, four white lines in the dark band across, thin lines in the light ones."""
    from models import textures as T
    w, h = 450, 620
    x, y = (np.arange(w)+.5)/w*.225, (np.arange(h)+.5)/h*.310
    a, b = (abs(x-.1125) < .055)[None, :], (abs(y-.155) < .070)[:, None]
    c = np.where((a & b)[..., None], (.050, .060, .085), np.where((a | b)[..., None], (.285, .275, .245), (.80, .73, .50)))
    for k in (-.018, -.006, .006, .018):
        c = np.where((abs(y-.155-k) < .0016)[:, None, None] & np.ones((1, w, 1), bool), (.83, .82, .74), c)
    line = ((np.minimum(y, .310-y) < .0035)[:, None] | (np.minimum(x, .225-x) < .0025)[None, :])[..., None]
    c = np.where(line, c*.50+.03, c)
    c = np.where((abs(x-.1125) < .0012)[None, :, None], c*.6+.12, c)
    return T._save(path, np.clip(c*(.92+.16*T._noise(h, w, (150, 110), 77)[..., None]), 0, 1))


@K.model
def grey_bedroom(bed=-.128, ground=-.72, h=1.65):
    """Dim grey bedroom around a wide bed with a plaid cover (a flat firm top at z = `bed`), turned 20 degrees to the arm: cream pillow at the foot, plaid pillows and a dark headboard, black chest of drawers,
    window with blinds, white door, wooden floor, a white clothes hanger and a folded grey shirt on the cover."""
    plaid, wall = K.material('marker_plaid', rough=.93, image=_plaid(K.TEX/'marker_plaid.jpg')), K.material('marker_bed_wall', (.27, .28, .26), .85)
    floor, black = K.material('marker_bed_floor', (.42, .30, .16), .45), K.material('marker_chest', (.018, .018, .022), .40)
    cream, white = K.material('marker_pillow', (.86, .83, .70), .9), K.material('marker_white', (.80, .80, .77), .5)
    head, blind = K.material('marker_headboard', (.085, .025, .018), .35), K.material('marker_bed_blind', (.80, .90, 1.0), .5, emit=6.0)
    grey, lamp = K.material('marker_shirt', (.46, .46, .44), .95), K.material('marker_bed_lamp', (1., .94, .80), .4, emit=17.)
    # local frame: x across the bed, away from the arm, y towards the head
    top = [(.125, -.95), (2.10, -.95), (2.10, 1.15), (.20, 1.15), (.20, .02), (.125, -.10)]
    cover = K.extrude('bed', top, ground+.10, bed, plaid, .022, 3)
    pillow = K.box('head_pillow', (.30, .72, bed+.0005), (1.10, 1.12, bed+.20), plaid, .07, 4)
    for ob in (cover, pillow):
        uv = ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')
        for f in ob.data.polygons:
            for i in f.loop_indices:
                p = ob.data.vertices[ob.data.loops[i].vertex_index].co
                side = max(0., bed-p.z) if ob is cover else 0.
                x = p.x-side if abs(f.normal.x) > .7 else p.x
                uv.data[i].uv = (-p.y-.071)/.225+.5, (x-.250)/.310+.5
    x0, x1, y0, y1, g = -1.70, 3.40, -2.00, 1.60, ground
    parts = [cover, pillow, K.box('pillow', (1.08, -.87, bed+.0005), (1.56, -.22, bed+.115), cream, .05, 4),
             K.box('headboard', (.05, 1.16, g+.0004), (2.15, 1.24, .62), head, .02, 2),
             K.box('floor', (x0-.1, y0-.1, g-.06), (x1+.1, y1+.1, g), floor), K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.06), white),
             K.box('wall_foot', (x0, y0-.1, g+.0004), (x1, y0, h-.0004), wall), K.box('wall_head', (x0, y1, g+.0004), (x1, y1+.1, h-.0004), wall),
             K.box('wall_window', (x1, y0-.1, g+.0004), (x1+.1, y1+.1, h-.0004), wall),
             K.box('wall_arm', (x0-.1, y0-.1, g+.0004), (x0-.0004, y1+.1, h-.0004), wall),
             K.box('skirting', (.42, y0+.0004, g+.0004), (2.2, y0+.02, g+.10), white, .003, 1),
             K.box('skirting_b', (x1-.02, y0+.55, g+.0004), (x1-.0004, y1-.0004, g+.10), white, .003, 1),
             K.box('chest', (2.45, y0+.03, g+.0004), (3.25, y0+.50, .52), black, .008, 1)]
    parts += [K.box(f'drawer_{i}', (2.49, y0+.5004, g+.10+.225*i), (3.21, y0+.515, g+.30+.225*i), black, .004, 1) for i in range(5)]
    parts += [K.box('window', (x1-.03, -1.05, .30), (x1-.0004, -.25, 1.35), blind),
              K.box('sill', (x1-.06, -1.12, .24), (x1-.0004, -.18, .2996), white, .004, 1),
              K.box('door', (-.55, y0+.0004, g+.0004), (.38, y0+.035, 1.35), white, .004, 1),
              K.box('door_glass', (-.40, y0+.0354, g+.25), (.24, y0+.039, 1.20), floor, .001, 1),
              K.box('sofa', (2.40, -.75, g+.0004), (3.20, 1.10, -.12), black, .05, 2),
              K.box('basket', (2.75, -1.32, g+.0004), (3.15, -.92, -.02), head, .02, 2)]
    parts += [K.box(f'lamp_{i}', (x-.18, y-.18, h-.03), (x+.18, y+.18, h-.0005), lamp) for i, (x, y) in enumerate(((.15, .45), (1.6, .5)))]
    parts = [K.move(o, rot=(0, 0, 19.9)) for o in K.cut_up(parts)]
    # in the arm's frame: hanger and shirt
    z = bed+.0042
    parts.append(K.sweep('hanger', [(*p, z) for p in ((.360, .215), (.300, .285), (.395, .435), (.560, .560), (.632, .555),
            (.628, .520), (.375, .222), (.361, .2151))][:7], K.circle(.0036, 10), white, (0, 0, 1)))
    parts.append(K.sweep('hook',
                         [(*p, z+.0002) for p in K.smooth([(.394, .4465), (.360, .470), (.335, .505), (.300, .500), (.302, .470)], 4)],
                         K.circle(.0020, 8), white, (0, 0, 1)))
    parts.append(K.extrude('shirt', [(.625, .020), (.785, -.095), (.885, .000), (.900, .100), (.830, .195), (.655, .200)],
                           bed+.0004, bed+.0144, grey, .005, 2))
    parts.append(K.extrude('shirt_fold', [(.650, .020), (.785, -.080), (.865, .000), (.872, .050), (.700, .055)], bed+.0146, bed+.0240, grey, .004, 2))
    return parts


@K.model
def grey_case(size=(.105, .190, .030)):
    """Flat grey box like a film case, its label with dark bars at -y, +x. On z = 0."""
    grey, white = K.material('marker_case', (.33, .32, .29), .5), K.material('marker_white', (.80, .80, .77), .5)
    dark = K.material('marker_case_print', (.10, .10, .10), .6)
    a, b, h = size[0]/2, size[1]/2, size[2]
    parts = [K.box('case', (-a, -b, 0), (a, b, h), grey, .0015, 2), K.box('label', (.005, -b+.010, h-.001), (.042, -b+.040, h+.0004), white)]
    return parts+[K.box(f'bar_{i}', (.010+.005*i, -b+.014, h-.0005), (.0125+.005*i, -b+.036, h+.0006), dark) for i in range(6)]


@K.model
def marker_steel_pan(r=.0495, height=.021, wall=.0016, reach=.115):
    """Small low steel pan like a toy one, its handle, a loop of wire, towards +x. Stands on z = 0."""
    steel = K.material('marker_steel', (.64, .63, .60), .24, .9)
    q = r-wall
    ob = K.revolve('pan', [(0, 0), (r-.0065, 0), (r-.0035, .0007), (r-.0008, .0035), (r, .008), (r, height-.0030),
                           (r+.0016, height-.0012), (r+.0014, height), (r-.0004, height-.0002), (q, height-.0030),
                           (q, .008), (q-.0010, .0042), (q-.0035, .0022), (q-.0070, .0016), (0, .0016)], steel, 80)
    for s in (-1, 1):
        K.join(ob, K.sweep(f'wire_{s}',
                           [(r-.0006, s*.0105, height-.008), (r+.012, s*.0095, height-.0055), (reach-.010, s*.0062, height-.0065)],
                           K.circle(.0013, 8), steel, (0, 0, 1)))
    K.join(ob, K.sweep('bow', K.smooth([(reach-.0115, -.0064, height-.0065), (reach-.004, -.0056, height-.0067),
            (reach, 0, height-.0068), (reach-.004, .0056, height-.0067),
            (reach-.0115, .0064, height-.0065)], 4), K.circle(.0014, 8), steel, (0, 0, 1)))
    ob.name = 'pan'
    return [ob]


@K.model
def marker_steel_pot(r=.049, height=.074, wall=.0016):
    """Small steel pot with its steel lid on, a knob in the middle, a loop of wire on both sides along x. One closed piece, on z = 0."""
    steel, lid = K.material('marker_steel', (.64, .63, .60), .24, .9), K.material('marker_steel_lid', (.50, .49, .47), .14, .9)
    line = [(0, 0), (r-.004, 0), (r-.001, .0010), (r, .004), (r, height-.004), (r+.0020, height-.0030),
            (r+.0020, height-.0008), (r-.004, height+.0004), (r-.010, height-.0002), (r*.45, height+.004),
            (.0055, height+.0052), (.0045, height+.009), (.0070, height+.0120), (.0070, height+.0150),
            (.0045, height+.0170), (0, height+.0172)]
    ob = K.revolve('pot', line, steel, 72)
    K.paint(ob, lid, lambda c, n: c.z > height-.0012)
    for s in (-1, 1):
        z = height*.80
        K.join(ob, K.sweep(f'loop_{s}', K.smooth([(s*(r-.0006), -.014, z), (s*(r+.009), -.0135, z-.001),
                (s*(r+.0135), 0, z-.002), (s*(r+.009), .0135, z-.001),
                (s*(r-.0006), .014, z)], 5), K.circle(.0013, 8), steel, (0, 0, 1)))
    ob.name = 'pot'
    return [ob]


@K.model
def red_fork(length=.192, handle=.094):
    """Steel fork with a red plastic handle, lying along x on z = 0, tines up and towards +x, its middle at 0."""
    red, steel = K.material('marker_fork_red', (.72, .055, .015), .30), K.material('marker_steel', (.64, .63, .60), .24, .9)
    x0 = -length/2
    n = lambda x: K.oval(0, 0, x[0], x[1], x[1], 2.3, 20)
    grip = K.loft('grip', [[(x0+x, a, .0052+b) for a, b in n(w)] for x, w in ((.0004, (.0030, .0022)),
            (.002, (.0052, .0036)), (.007, (.0069, .0049)), (.030, (.0072, .0052)), (.065, (.0062, .0048)),
            (.085, (.0050, .0042)), (handle, (.0046, .0040)))], red)
    f = lambda x: .0052+.0045*np.exp(-((x-.125)/.018)**2)-.0040*np.clip((x-.125)/.030, 0, 1)+.0022*np.clip((x-.165)/.027, 0, 1)
    neck = K.loft('neck', [[(x0+x, a*w, f(x)+b*t) for a, b in K.circle(1., 16)] for x, w, t in ((handle-.004, .0036, .0030),
            (handle+.010, .0036, .0026), (handle+.018, .0028, .0016), (handle+.032, .0030, .0014), (.133, .0070, .0011),
            (.140, .0100, .0010), (.150, .0114, .0009), (.1535, .0113, .0009))], steel)
    K.join(grip, neck)
    for i in range(4):
        y = (i-1.5)*.0062
        K.join(grip, K.loft(f'tine_{i}', [[(x0+x, y+a*w, f(x)+b*t) for a, b in K.circle(1., 10)] for x, w, t in ((.146, .0019, .0008),
                (.160, .0018, .0010), (.175, .0016, .0009), (length-.001, .0009, .0006), (length, .0005, .0004))], steel))
    ob = K.move(grip, (0, 0, -min(v.co.z for v in grip.data.vertices)))
    ob.name = 'fork'
    return [ob]


@K.model
def marker_grey_shaker(r=.0200, height=.074):
    """Salt shaker of grey plastic: a body that gets thinner, a paler cap. On z = 0."""
    grey, pale = K.material('marker_shaker', (.36, .37, .40), .45), K.material('marker_shaker_cap', (.52, .53, .55), .5)
    ob = K.revolve('shaker', [(0, 0), (r-.0015, 0), (r, .0015), (r, .012), (r-.0020, .015), (r-.0022, .040),
                              (r-.0050, .056), (r-.0052, .060), (r-.0068, .062), (r-.0080, height-.002), (r-.0100, height),
                              (0, height)], grey, 48)
    K.paint(ob, pale, lambda c, n: c.z > .0605)
    return [ob]


def _dots(path):
    """Pale mug, unrolled: a small bunch of dark dots and a short row of dark strokes, on both sides. Our own drawing."""
    from PIL import Image, ImageDraw
    w, h = 2048, 768
    im = Image.new('RGB', (w, h), (205, 208, 214))
    d = ImageDraw.Draw(im)
    dark = (52, 40, 78)
    for m in (w//4, 3*w//4):
        for k, (a, b) in enumerate(((0, 0), (34, -22), (34, 22), (0, 44), (0, -44), (68, 0), (34, 66), (34, -66))):
            d.ellipse((m-150+a-13, 400+b-13, m-150+a+13, 400+b+13), fill=dark)
        for k, t in enumerate((70, 44, 70, 38)):
            d.rounded_rectangle((m-20+44*k, 436-t, m-6+44*k, 436), 6, fill=dark)
            if k in (0, 3):
                d.rounded_rectangle((m-20+44*k, 436-t if k == 0 else 422, m+18+44*k, 450-t if k == 0 else 436), 6, fill=dark)
    im.save(path)
    return path


@K.model
def print_mug(r=.0410, height=.094, wall=.0038):
    """Pale grey mug with a handle towards +x and a small dark print on both sides. Stands on z = 0."""
    skin = K.material('marker_mug', rough=.30, image=_dots(K.TEX/'marker_mug.png'))
    line = [(0, .0018), (r-.011, .0018), (r-.010, 0), (r-.004, 0), (r-.0008, .0025),
            (r, .007)]+[(r, z) for z in np.linspace(.02, height-.0022, 6)]+[(r-.0010, height-.0004), (r-wall/2, height),
            (r-wall+.0010, height-.0006), (r-wall, height-.003), (r-wall, .012), (r-wall-.004, .0062), (0, .0055)]
    ob = K.revolve('mug', line, skin, 72)
    uv = ob.data.uv_layers['UVMap'].data
    for l in ob.data.loops:
        p = ob.data.vertices[l.vertex_index].co
        uv[l.index].uv = (uv[l.index].uv[0], min(max(p.z/height, .01), .99)) if p.x**2+p.y**2 > (r-.0006)**2 else (.01, .5)
    ear = K.sweep('ear', K.smooth([(r-.0015, 0, height*.80), (r+.016, 0, height*.82), (r+.0265, 0, height*.62),
                                   (r+.0215, 0, height*.36), (r-.0012, 0, height*.20)], 6), K.rounded_rect((-.0055,
                                   -.0034), (.0055, .0034), .0028, 3), K.material('marker_mug_ear', (.78, .79,
                                   .81), .3), (0, 1, 0))
    K.join(ob, ear)
    ob.name = 'mug'
    return [ob]


@K.model
def marker_room(ground=-.87, h=1.80):
    """The small meeting room of `small_room` with its chairs elsewhere: two against the wall on the right."""
    from models import pot_and_towels
    parts = [p for p in pot_and_towels.small_room(ground=ground, h=h) if not p.name.startswith('chair')]
    pale, wood = K.material('cart_seat', (.80, .80, .79), .5), K.material('cart_chair_wood', (.075, .058, .045), .5)
    return parts+pot_and_towels._seat('chair_a', (.56, -1.12), 150, ground, pale, wood)+pot_and_towels._seat('chair_b', (.20, -1.60), 135, ground, pale, wood)


@K.model
def marker_wine_glass(r=.0395, belly=.0410, foot=.0402, height=.2096, wall=.0030, nuts=.0400):
    """Stem glass on z = 0 with a handful of half peanuts lying in it (one piece with the glass; nuts: how deep they lie, 0 for none). Drawn solid, in the pale colour of a table seen through it."""
    glass, food = K.material('marker_glass', (.70, .67, .58), .07), K.material('marker_nuts', (.78, .60, .33), .55)
    h, low = height, .0920
    line = [(0, .0015), (foot-.010, .0015), (foot-.006, 0), (foot-.0012, 0), (foot, .0012), (foot-.0008, .0028),
            (.0200, .0056), (.0085, .0100), (.0047, .0180), (.0040, .0400), (.0043, .0680), (.0075, .0815),
            (.0165, .0915), (.0275, .1045), (.0358, .1215), (belly-.0010, .1420), (belly, .1620), (belly-.0004, h-.0250), (r, h-.0015), (r-.0010, h)]
    inner = [(r-wall+.0006, h), (r-wall, h-.0015), (belly-.0004-wall, h-.0250), (belly-wall, .1620),
             (belly-.0010-wall, .1420), (.0358-wall, .1225), (.0275-wall-.0006, .1068), (.0125, .0960), (0, low)]
    top = low+nuts
    if nuts:                                                                       # the lower part of the bowl is filled
        side = np.interp(top, [z for _, z in inner[::-1]], [x for x, _ in inner[::-1]])
        inner = [q for q in inner if q[1] > top+.002]+[(side, top), (0, top)]
    ob = K.revolve('glass', line+inner, glass, 72)
    if nuts:
        K.paint(ob, food, lambda c, n: low+.004 < c.z < top-.001 and n.x*c.x+n.y*c.y > 0 or n.z > .95 and abs(c.z-top) < .001)
        rng = np.random.default_rng(3)
        for i in range(17):                                                        # half nuts look out of the heap
            a, d = 2.4*i, (side-.0095)*((i+.5)/17)**.5
            nut = _blob(f'nut_{i}', (0, 0, 0), (.0088, .0049, .0042), food, 12, 6)
            K.join(ob, K.move(nut, (d*cos(a), d*sin(a), top+.0012+.0030*(1-i/17)),
                              (float(rng.uniform(-25, 25)), float(rng.uniform(-25, 25)), float(rng.uniform(0, 360)))))
    return [ob]


@K.model
def toaster_table():
    """What stands fixed on the table with the toaster: a tea bottle, a green bowl on a sheet of paper, white food boxes, a tall can and a paper bag. Origin: the arm's base, on the table's top."""
    green, tea = K.material('marker_green', (.10, .62, .16), .35), K.material('marker_tea', (.18, .66, .10), .25)
    cap = K.material('marker_cap', (.92, .93, .92), .4)
    paper, foam = K.material('marker_paper', (.90, .90, .89), .8), K.material('marker_foam', (.93, .93, .92), .6)
    foil = K.material('marker_foil', (.80, .81, .82), .3, .6)
    print_ = K.material('marker_print', (.42, .43, .44), .7)
    bottle = K.revolve('bottle',
                       [(0, 0), (.030, 0), (.033, .004), (.033, .120), (.031, .142), (.024, .163), (.0165, .177), (.0150, .186), (0, .186)],
                       tea, 32)
    parts = [K.move(bottle, (1.150, .208, 0)), K.move(K.revolve('cap', [(0, .1865), (.0165, .1865), (.0165, .205), (0, .205)], cap, 24), (1.150, .208, 0))]
    parts.append(K.move(K.revolve('bowl', [(0, .002), (.040, .002), (.052, .010), (.062, .024), (.075, .056), (.080, .070),
            (.077, .070), (.071, .056), (.058, .026), (.049, .013), (.038, .006), (0, .006)], green, 48), (1.165, .085, 0)))
    parts.append(K.move(K.box('sheet', (-.105, -.148, .0002), (.105, .148, .0009), paper), (1.020, .115, 0), (0, 0, 35)))
    parts.append(K.move(K.box('food_box', (-.115, -.110, .0012), (.115, .110, .055), foam, .014, 3), (1.080, -.130, 0), (0, 0, 20)))
    parts.append(K.move(K.box('food_box_2', (-.100, -.090, .0555), (.090, .100, .098), foam, .014, 3), (1.085, -.125, 0), (0, 0, 34)))
    parts.append(K.move(K.revolve('can', [(0, 0), (.0360, 0), (.0370, .001), (.0370, .205), (.0350, .212), (0, .212)], foam, 32), (.578, -.338, 0)))
    parts.append(K.move(K.box('can_print', (-.0378, -.016, .020), (-.0350, .016, .150), print_), (.578, -.338, 0), (0, 0, -25)))
    parts.append(K.move(K.revolve('can_foil', [(0, .2125), (.0365, .2125), (.0330, .225), (0, .228)], foil, 20), (.578, -.338, 0)))
    bag = K.loft('bag', [[(k*a*x, m*b*y+.012*(z > .1), z) for x, y in K.oval(0, 0, 1, 1, 1, 3., 24)] for z, k, m, a, b in ((0, .86, .80, .056, .034),
            (.006, .97, .95, .056, .034), (.060, 1, 1, .058, .036), (.105, .96, .62, .058, .036),
            (.135, .90, .20, .058, .036), (.158, .92, .07, .058, .036))], paper)
    parts.append(K.move(bag, (.360, -.322, 0), (0, 0, 25)))
    parts.append(K.move(K.box('bag_print', (-.018, .0350, .030), (.020, .0372, .072), print_), (.360, -.322, 0), (0, 0, 25)))
    return parts


def _felt(path, lined=True):
    """Yellow-green felt, unrolled round a ball, with the pale seam of a tennis ball."""
    from models import textures as T
    w, h = 1024, 512
    u, v = (np.arange(w)+.5)/w*2*pi, (.5-(np.arange(h)+.5)/h)*pi
    c = np.stack([np.cos(v)[:, None]*np.cos(u)[None], np.cos(v)[:, None]*np.sin(u)[None], np.sin(v)[:, None]*np.ones((1, w))], -1)
    t = np.linspace(0, 2*pi, 400, endpoint=False)
    a, b = .75, .25
    line = np.stack([a*np.cos(t)+b*np.cos(3*t), a*np.sin(t)-b*np.sin(3*t), 2*(a*b)**.5*np.sin(2*t)], -1)
    line /= np.linalg.norm(line, axis=1)[:, None]
    near = np.max(c.reshape(-1, 3) @ line.T, axis=1).reshape(h, w)
    n = T._noise(h, w, (160, 260), 5)[..., None]
    im = np.array([.70, .83, .10])*(.86+.26*n)
    im = np.where((near > cos(.040))[..., None] & bool(lined), np.array([.80, .84, .66]), im)
    return T._save(path, np.clip(im, 0, 1))


@K.model
def marker_tennis_ball(r=.0323, flat=.0004):
    """Tennis ball on z = 0, firm, with a flat spot of a few mm so that it lies still."""
    felt = K.material('marker_felt', rough=.95, image=_felt(K.TEX/'marker_felt.jpg'))
    n = 36
    ob = K.revolve('ball', [(0, -r)]+[(r*sin(pi*k/n), -r*cos(pi*k/n)) for k in range(1, n)]+[(0, r)], felt, 72)
    uv = ob.data.uv_layers['UVMap'].data
    for l in ob.data.loops:
        uv[l.index].uv = uv[l.index].uv[0], .5+np.arcsin(np.clip(ob.data.vertices[l.vertex_index].co.z/r, -1, 1))/pi
    for v in ob.data.vertices:
        v.co.z = max(v.co.z+r-flat, 0)
    return [ob]


def _can_skin(path):
    """Label of a can of tennis balls, unrolled: black, two red bands, a picture of a ball, a white bar field; clear plastic below and above it. Our own drawing, no name."""
    from PIL import Image, ImageDraw
    w, h = 1536, 1340                                                              # 208 mm high
    s = h/.208
    im = Image.new('RGB', (w, h), (92, 98, 88))
    d = ImageDraw.Draw(im)
    y = lambda z: h-z*s
    d.rectangle((0, y(.034), w, h), fill=(104, 128, 34))
    d.rectangle((0, y(.182), w, y(.034)), fill=(16, 14, 16))
    red = (206, 34, 14)
    d.rectangle((0, y(.128), w, y(.118)), fill=(150, 24, 12))
    d.rectangle((0, y(.0385), w, y(.0365)), fill=(120, 120, 116))
    for k in range(2):
        x = w//4+k*w//2
        for j, (a, b) in enumerate(((-250, -150), (-130, -40), (-20, 70), (90, 180))):          # slanted red strokes in place of the name
            d.polygon([(x+a+30, y(.172)), (x+b+30, y(.172)), (x+b-20, y(.140)), (x+a-20, y(.140))], fill=red)
            d.polygon([(x+a+55, y(.163)), (x+b-10, y(.163)), (x+b-25, y(.150)), (x+a+40, y(.150))], fill=(16, 14, 16))
        d.ellipse((x-150, y(.088)-150, x+150, y(.088)+150), fill=(128, 142, 74), outline=(190, 190, 180), width=8)
        d.arc((x-220, y(.088)-60, x+90, y(.088)+230), 280, 350, fill=(210, 212, 196), width=12)
        d.rectangle((x-110, y(.052), x+110, y(.046)), fill=(190, 190, 184))
        d.rectangle((x+w//4-50, y(.078), x+w//4+50, y(.050)), fill=(200, 200, 196))
        for i in range(9):
            d.rectangle((x+w//4-42+10*i, y(.076), x+w//4-38+10*i, y(.054)), fill=(30, 30, 30))
    im.save(path)
    return path


@K.model
def ball_can(r=.0382, height=.208, wall=.0016, ball=.0325, second=.0980):
    """Can of clear plastic with a black and red label, open above, on z = 0; two tennis balls lie in it, fixed: of the upper one (its middle at `second`) one sees the round top. Clear plastic is drawn pale and solid."""
    skin = K.material('marker_can', rough=.28, image=_can_skin(K.TEX/'marker_can.png'))
    clear, felt = K.material('marker_can_clear', (.52, .54, .52), .12), K.material('marker_can_ball', (.70, .83, .10), .95)
    q = r-wall
    line = [(0, .0030), (r-.012, .0030), (r-.010, 0), (r-.0035, 0), (r-.0008, .0016), (r, .005)]+[(r, z) for z in np.linspace(.020, height-.0030, 12)]
    line += [(r+.0013, height-.0022), (r+.0015, height-.0010), (r+.0010, height), (q+.0004, height),
             (q, height-.0006)]+[(q, z) for z in np.linspace(height-.010, second+.006, 14)]
    line += [(q, second+.002), (ball+.0002, second+.0018)]+[(ball*cos(a), second+ball*sin(a)) for a in np.linspace(.16, pi/2, 14)[:-1]]+[(0, second+ball)]
    ob = K.revolve('can', line, skin, 64)
    uv = ob.data.uv_layers['UVMap'].data
    for l in ob.data.loops:
        p = ob.data.vertices[l.vertex_index].co
        uv[l.index].uv = uv[l.index].uv[0], min(max(p.z/height, .003), .997)
    K.paint(ob, clear, lambda c, n: c.x*n.x+c.y*n.y < -1e-6 and c.z > second+.003 or c.z > height-.0025)
    K.paint(ob, felt, lambda c, n: (c.x**2+c.y**2)**.5 < ball+.0001 and c.z > .05 and n.z > 0)
    return [ob]


@K.model
def dark_flat(ground=-.763, h=1.62):
    """The flat with the round black table in the evening, the other way round than `wide_room`: beige carpet, pale walls, white doors, a dark passage, a rack, a printed carton, shoes, a grey sofa with a blue and white
    cover, the window with its blinds on the right. In the arm's frame."""
    from models import dining_tableware as I
    g = ground
    wall, white = K.material('marker_flat_wall', (.60, .59, .55), .85), K.material('marker_flat_white', (.80, .80, .78), .45)
    dark = K.material('marker_flat_dark', (.03, .03, .033), .5)
    carpet, plank = K.material('marker_flat_carpet', (.50, .44, .35), .97), K.material('dining_floor', rough=.45, image=I._planks(K.TEX/'dining_floor.jpg'))
    lamp, sofa = K.material('marker_flat_lamp', (1., .97, .90), .4, emit=16.), K.material('marker_flat_sofa', (.42, .42, .39), .95)
    blue = K.material('marker_flat_cover', (.10, .16, .55), .9)
    box, red = K.material('marker_flat_carton', (.62, .60, .44), .8), K.material('marker_flat_red', (.45, .10, .06), .7)
    night, steel = K.material('marker_flat_night', (.10, .11, .12), .3), K.material('marker_flat_steel', (.52, .53, .54), .35, .7)
    x0, x1, y1 = -1.6, 6.15, 4.2
    near = K.box('floor_near', (x0-.1, -1.6, g-.06), (.92, y1+.1, g), plank)
    K.box_uv(near, 1.3)
    parts = [near, K.box('floor', (.9202, -1.6, g-.06), (x1+.1, y1+.1, g), carpet), K.box('ceiling', (x0-.1, -1.6, h), (x1+.1, y1+.1, h+.06), white),
             K.box('wall_back', (x0-.1, -1.6, g+.0002), (x0, y1, h-.0002), wall), K.box('wall_far', (x1, -1.6, g+.0002), (x1+.1, y1, h-.0002), wall),
             K.box('wall_left', (x0+.0002, 1.86, g+.0002), (.24, 1.96, h-.0002), wall),
             K.box('wall_passage', (.14, 1.9602, g+.0002), (.24, y1-.0002, h-.0002), wall),
             K.box('passage_end', (.2402, y1, g+.0002), (1.80, y1+.1, h-.0002), dark),
             K.box('wall_shelf', (1.80, 2.46, g+.0002), (x1-.0002, 2.56, h-.0002), wall),
             K.box('wall_side', (1.80, 2.5602, g+.0002), (1.90, y1, h-.0002), white),
             K.box('door_left', (-.86, 1.835, g+.01), (.02, 1.8598, 1.30), white, .003, 1),
             K.box('skirting', (.03, 1.848, g+.0004), (.24, 1.8598, g+.10), white),
             K.box('skirting_b', (1.80, 2.448, g+.0004), (3.2, 2.4598, g+.10), white)]
    parts += [K.box(f'panel_{i}{j}', (-.76+.42*i, 1.826, a), (-.40+.42*i, 1.8349, b), white, .003,
                    1) for i in range(2) for j, (a, b) in enumerate(((g+.15, -.10), (.0, 1.18)))]
    parts += [K.box('door_far', (3.45, 2.43, g+.01), (4.35, 2.4598, 1.30), white, .003, 1),
              K.box('door_entry', (x1-.03, .95, g+.01), (x1-.0004, 1.90, 1.30), white, .003, 1)]
    parts += [K.box(f'entry_panel_{i}{j}', (x1-.04, 1.03+.43*i, a), (x1-.0304, 1.38+.43*i, b), white, .003,
                    1) for i in range(2) for j, (a, b) in enumerate(((g+.15, -.10), (.0, 1.18)))]
    parts += [K.box('mat', (4.7, .9, g+.0002), (6.0, 1.95, g+.006), K.material('marker_flat_mat', (.20, .16, .13), .95))]
    # rack with things, carton, bins, shoe rack
    parts += [K.box(f'rack_post_{i}', (x, y, g+.0002), (x+.025, y+.025, .75),
                    dark) for i, (x, y) in enumerate(((2.05, 2.05), (2.95, 2.05), (2.05, 2.40), (2.95, 2.40)))]
    parts += [K.box(f'rack_shelf_{i}', (2.0752, 2.06, z), (2.9498, 2.415, z+.02), dark) for i, z in enumerate((-.55, -.15, .25, .62))]
    parts += [K.box('rack_box_a', (2.15, 2.10, -.5298), (2.45, 2.38, -.36), red, .01,
                    1), K.move(K.revolve('football', [(0, -.11)]+[(.11*sin(pi*k/12), -.11*cos(pi*k/12)) for k in range(1, 12)]+[(0, .11)], white, 24),
                    (2.70, 2.22, -.4196)),
              K.box('rack_box_b', (2.30, 2.10, -.1298), (2.80, 2.38, .04), steel, .01, 1),
              K.box('rack_box_c', (2.20, 2.10, .2702), (2.60, 2.38, .42), blue, .02, 1)]
    parts += [K.box('carton', (1.92, 1.58, g+.0002), (2.22, 1.84, g+.34), box, .004, 1),
              K.box('carton_print', (1.912, 1.60, g+.05), (1.9198, 1.82, g+.28), red),
              K.box('bin_a', (.38, 2.02, g+.0002), (.66, 2.34, g+.62), dark, .03, 2), K.box('bin_b', (.76, 2.00, g+.0002), (1.00, 2.20, g+.33), wall, .02, 2)]
    parts += [K.box(f'shoe_rack_{i}', (5.70, -.40, z), (6.08, .55, z+.015), steel) for i, z in enumerate((g+.12, g+.42, g+.72))]
    parts += [K.box(f'shoe_{i}{j}', (5.72, -.35+.15*j, z), (5.98, -.25+.15*j, z+.09), (white, dark)[(i+j) % 2], .02,
                    2) for i, z in enumerate((g+.1352, g+.4352)) for j in range(6)]
    # sofa and window wall, which runs 8 degrees askew
    parts += [K.box('sofa', (2.55, -1.10, g+.0002), (4.30, -.34, g+.42), sofa, .05, 2),
              K.box('sofa_arm', (2.40, -1.12, g+.0002), (2.545, -.32, g+.66), sofa, .05, 2),
              K.box('sofa_back', (2.56, -1.24, g+.4202), (4.30, -1.02, g+.86), sofa, .05, 2),
              K.box('cover', (2.36, -1.00, g+.6602), (2.60, -.42, g+.685), blue, .01, 1),
              K.box('cover_side', (2.36, -1.00, g+.18), (2.392, -.42, g+.6600), blue, .008, 1)]
    w = [K.box('wall_low', (-1.4, -.10, g+.001), (2.6, 0, .022), wall),
         K.box('sill', (-.55, -.10, .0222), (1.35, .05, .052), white, .004, 2),
         K.box('wall_a', (-1.4, -.10, .0222), (-.5502, 0, h-.02), wall),
         K.box('wall_b', (1.3502, -.10, .0222), (2.6, 0, h-.02), wall),
         K.box('pane', (-.5498, -.09, .0522), (1.3498, -.075, h-.02), night)]
    w += [K.box(f'blind_{i}', (-.53+.085*i, -.060, .07), (-.462+.085*i, -.056, 1.35), white) for i in range(22)]
    parts += [K.move(o, (.44, -.965, 0), (0, 0, -8)) for o in w]
    parts += [K.box(f'lamp_{i}', (x-.16, y-.16, h-.03), (x+.16, y+.16, h-.0005), lamp) for i, (x, y) in enumerate(((1.35, -.35), (4.2, 1.2)))]
    return K.cut_up(parts)
