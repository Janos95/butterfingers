"""The small office of DROID RAIL+eh61f232+2023-10-26-17h-43m-45s by day: the desk of meeting_desk with its things standing elsewhere, a blue bottle of chewing gum, a mouse, a green pen holder with pens.
Desk: x to the wall, y to the left along the front edge, z = 0 on its top, x = 0 at the front edge."""
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from models import kit as K
from models.crate_and_blocks import _desk_wood, _keys, green_pen_holder


def _gum(path, w=1200, h=600, seed=6):
    """What is printed round the bottle: blue with light bubbles, a red oval, no words."""
    r = np.random.default_rng(seed)
    im = Image.new('RGB', (w, h), (26, 60, 176))
    d = ImageDraw.Draw(im)
    for k in range(46):
        x, y, a = r.uniform(0, w), r.uniform(60, h-40), r.uniform(14, 52)
        g = int(r.integers(0, 60))
        for o in (-w, 0, w):
            d.ellipse([x+o-a, y-a, x+o+a, y+a], fill=(110+g, 160+g//2, 235))
            d.ellipse([x+o-a*.5, y-a*.7, x+o+a*.1, y-a*.1], fill=(225, 238, 252))
    for x in (.22*w, .72*w):
        d.rounded_rectangle([x-46, 70, x+46, h-60], 40, fill=(24, 40, 120))
        d.ellipse([x-34, 84, x+34, 190], fill=(205, 30, 40))
        for i in range(5):
            d.rounded_rectangle([x-22, 220+i*62, x+22, 262+i*62], 8, fill=(236, 240, 250))
    im.filter(ImageFilter.GaussianBlur(1.6)).save(path)
    return path


@K.model
def gum_bottle(r=.0282, height=.0915, foot=.0235):
    """Blue bottle of chewing gum, 92 mm high: a wide smooth lid of 26 mm, below it a wavy body. Rings every 3.5 mm where the jaws hold it."""
    blue, body = K.material('bedroom_gum_lid', (.045, .20, .72), .30), K.material('bedroom_gum_body', rough=.28, image=_gum(K.TEX/'bedroom_gum.png'))
    disc, red = K.material('bedroom_gum_disc', (.55, .72, .93), .35), K.material('bedroom_gum_red', (.80, .06, .10), .35)
    z1 = height-.0262
    wave = lambda z: .0252+.0010*cos(2*pi*(z-.013)/.024)
    side = [(0, .0014), (foot-.004, .0014), (foot-.003, 0), (foot-.0008, 0),
            (foot+.0007, .0016)]+[(wave(z), float(z)) for z in np.arange(.006, z1-.002, .0035)]+[(.0240, z1-.0008)]
    lid = [(r-.0012, z1),
           (r-.0002, z1+.0012)]+[(r, float(z)) for z in np.arange(z1+.0035, height-.0060, .0035)]+[(r-.0004, height-.0050),
           (r-.0022, height-.0018), (r-.0050, height-.0004), (r-.0075, height), (.0115, height), (0, height)]
    b = K.revolve('gum', side+lid, blue, 48)
    K.paint(b, body, lambda c, n: .003 < c.z < z1-.001)
    K.paint(b, disc, lambda c, n: c.z > height-.0003)
    uv = b.data.uv_layers['UVMap'].data
    for f in b.data.polygons:
        if f.material_index == 1:
            for li in f.loop_indices:
                uv[li].uv = uv[li].uv[0], b.data.vertices[b.data.loops[li].vertex_index].co.z/z1
    oval = K.extrude('oval', [(.0088*cos(q)-.007, .0052*sin(q)) for q in np.linspace(0, 2*pi, 24, endpoint=False)], height+.00005, height+.0003, red)
    return [b, oval]


@K.model
def dark_mouse(length=.108, width=.070, height=.040):
    """Dark grey computer mouse, its front with the wheel towards +x; the thumb side (+y) is hollowed."""
    grey, dark = K.material('dark_mouse', (.115, .118, .125), .5), K.material('bedroom_mouse_side', (.035, .036, .040), .55)
    steel = K.material('bedroom_wheel', (.55, .56, .58), .3, .6)
    a, b = length/2, width/2
    q = np.linspace(0, 2*pi, 40, endpoint=False)

    def ring(k, up, shift):
        o = []
        for t in q:
            x, y = np.sign(cos(t))*abs(cos(t))**.80, np.sign(sin(t))*abs(sin(t))**.80
            o.append((a*k*x+shift, b*k*y*(1-.10*x)-(.007*k*max(0, 1-(x/.75)**2) if y > .3 else 0), up*(1-.14*max(0, x)) if up > .012 else up))
        return o
    m = K.loft('mouse', [ring(.90, 0, 0), ring(.97, .0030, 0), ring(1., .0110, 0), ring(.96, .0190, 0),
                         ring(.84, .0285, -.001), ring(.62, .0360, -.003), ring(.34, height-.0006, -.005),
                         ring(.10, height, -.006)], grey)
    K.paint(m, dark, lambda c, n: c.z < .021 and abs(n.z) < .75)
    wheel = K.move(K.revolve('wheel', [(0, -.0035), (.0095, -.0035), (.0105, 0), (.0095, .0035), (0, .0035)], steel, 24), (a*.52, 0, .0290), (90, 0, 0))
    return [m, wheel]


@K.model
def full_holder():
    """The green pen holder from crate_and_blocks.py with what stood in it: two pencils, two black pens, a crayon, a green marker, a rolled black band. One thing: they lean where they lean."""
    parts = green_pen_holder()
    M = K.material
    yellow, black, wood, orange, green, white, eraser, brown = M('bedroom_pencil', (.88, .66, .06), .4), M('bedroom_pen',
            (.04, .04, .045), .35), M('bedroom_pencil_wood', (.80, .62, .40), .7), M('bedroom_crayon', (.90, .30, .03),
            .5), \
        M('bedroom_marker_green', (.01, .30, .16), .35), M('bedroom_marker_white', (.86, .87, .85),
          .35), M('bedroom_eraser', (.80, .55, .50), .7), M('bedroom_brown_pen', (.10, .05, .04), .4)

    def rod(name, foot, top, r, m, cap=None, part=.86, n=12):
        """Round stick from foot to top."""
        p, q = np.array(foot, float), np.array(top, float)
        out = [K.sweep(name, [tuple(p), tuple(p+(q-p)*(part if cap else 1.))], K.circle(r, n), m, (1, 0, 0))]
        if cap:
            out.append(K.sweep(name+'_cap', [tuple(p+(q-p)*(part+.002)), tuple(q)], K.circle(r*1.08, n), cap, (1, 0, 0)))
        return out
    # tubes: large ones at x = +-25, y = 0; second row at x = 0, y = 43 (60 mm high); small ones at y = 77, x = -37.5, -12.5, 12.5, 37.5 (48 mm)
    parts += rod('pencil_a', (-.030, -.006, .0045), (-.014, .012, .150), .0036, yellow, eraser, .93)
    parts += rod('pen_a', (-.037, .008, .0045), (-.036, -.012, .132), .0045, black, white, .72)
    parts += rod('crayon', (.020, .002, .0065), (.036, -.002, .108), .0068, orange, wood, .90)
    parts += rod('pen_b', (.030, .012, .0065), (.012, -.012, .142), .0052, brown, black, .55)
    parts += rod('pencil_b', (.010, .050, .0045), (-.008, .034, .128), .0040, black, yellow, .80)
    parts += rod('marker', (-.0375, .0770, .0095), (-.0385, .0745, .112), .0086, white, green, .66, 20)
    band = K.revolve('band', [(.006, -.009), (.019, -.009), (.019, .009), (.006, .009)], black, 28)
    parts.append(K.move(band, (.003, .037, .0560), (62, 0, 20)))
    return parts


@K.model
def office_desk(front=0., back=.745, right=-.625, left=.815, ground=-.7475):
    """The desk with what never moves on it: a large black screen on a silver foot, a curved keyboard, a camera ball on a stalk, a grey laptop shut with a white cable, a black kettle, a cloth."""
    M = K.material
    wood = M('crate_desk', rough=.4, image=_desk_wood(K.TEX/'crate_desk.jpg'))
    dark, black = M('crate_grey_leg', (.45, .46, .47), .5), M('crate_black_plastic', (.030, .030, .033), .45)
    glass, shiny = M('crate_screen', (.008, .009, .010), .12), M('crate_shiny', (.03, .03, .035), .1)
    alu, cloth = M('crate_laptop', (.66, .67, .69), .35, .5), M('bedroom_cloth', (.80, .81, .86), .95)
    white, silver = M('crate_white', (.88, .88, .87), .6), M('bedroom_silver', (.62, .63, .65), .3, .6)
    parts = [K.box_uv(K.extrude('desk', K.rounded_rect((front, right), (back, left), .035, 6), -.026, 0, wood, .003, 2), .9)]
    for i, y in enumerate((right+.18, left-.30)):
        parts += [K.box(f'post_{i}', (.36, y, ground+.03), (.44, y+.08, -.0262), dark, .004, 1),
                  K.box(f'foot_{i}', (.06, y, ground+.0002), (.74, y+.08, ground+.0298), dark, .006, 1)]
    parts.append(K.box('drawers', (.20, .235, ground+.02), (.65, .515, -.10), white, .006, 1))
    key = M('crate_keys', rough=.55, image=_keys(K.TEX/'crate_keys.png'))
    y0, y1, n = -.208, .240, 24                          # the keyboard, as in meeting_desk
    row = []
    for q in np.linspace(0, 1, n+1):
        y, bend = y0+(y1-y0)*q, .030*np.sin(pi*q)
        row.append((y, .206+.0156*np.cos(2*pi*q)-bend*.2+.020*(2*q-1)**2, .440-.045*(2*q-1)**2))
    loops = [[((a if x_ == 'f' else b), y, z_) for y, a, b in row] for x_, z_ in (('f', .003), ('f', .016), ('b', .034), ('b', .003))]
    bm = K.loft('keyboard', [[loops[j][i] for j in range(4)] for i in range(n+1)], black)
    K.paint(bm, key, lambda c, nn: nn.z > .5)
    uv = bm.data.uv_layers.new(name='UVMap').data
    for f in bm.data.polygons:
        for li in f.loop_indices:
            p = bm.data.vertices[bm.data.loops[li].vertex_index].co
            uv[li].uv = (y1-p.y)/(y1-y0), np.clip((p.x-.275)/(.420-.275), 0, 1)
    parts.append(bm)
    # screen
    S = .483
    parts += [K.box('screen', (S, -.383, .083), (S+.036, .332, .505), black, .005, 2),
              K.box('panel', (S-.0010, -.373, .097), (S-.0002, .322, .496), glass),
              K.box('neck', (S+.0362, -.06, .03), (S+.075, .01, .30), silver, .004, 1),
              K.sweep('screen_foot', K.smooth([(.430, -.222, .0072), (.500, -.160, .0072), (.555, -.075, .0072),
                      (.560, -.025, .0072), (.545, .040, .0072), (.480, .110, .0072), (.420, .165, .0072)], 6), [(-.007,
                      -.016), (.007, -.016), (.007, .016), (-.007, .016)], silver, (0, 0, 1)),
              K.box('neck_low', (S+.037, -.055, .0146), (S+.074, .005, .0298), silver)]
    # camera ball
    cx, cy = .503, .413
    parts += [K.move(K.revolve('cam_foot', [(0, 0), (.066, 0), (.072, .006), (.070, .022), (.040, .038), (0, .042)], black, 40), (cx, cy, .0002)),
              K.move(K.revolve('cam_stalk', [(0, .0424), (.007, .0424), (.0045, .1200), (.006, .2680), (0, .2680)], black, 16), (cx, cy, 0)),
              K.move(K.revolve('cam_ball', [(0, .2682), (.018, .2730), (.029, .2850), (.032, .299), (.029, .3130), (.018, .3250), (0, .330)], shiny, 28),
                     (cx, cy, 0))]
    parts += [K.box('laptop', (.262, .498, .0002), (.478, .800, .016), alu, .004, 2), K.box('plug', (.345, .530, .0163), (.367, .555, .050), black, .004, 2),
              K.sweep('white_cable', K.smooth([(.345, .560, .0190), (.400, .545, .0190), (.420, .600, .0190),
                      (.350, .720, .0190), (.310, .740, .0190), (.300, .690, .0190),
                      (.340, .600, .0190)], 7), K.circle(.0024, 8), white, (0, 0, 1))]
    kx, ky = .575, .725
    parts += [K.move(K.revolve('kettle', [(0, 0), (.075, 0), (.077, .008), (.064, .185), (.060, .205), (.050, .212), (0, .214)], shiny, 40), (kx, ky, .0002)),
              K.sweep('kettle_handle', K.smooth([(kx-.010, ky-.056, .190), (kx-.020, ky-.110, .190),
                      (kx-.022, ky-.122, .160), (kx-.018, ky-.105, .070),
                      (kx-.010, ky-.068, .055)], 6), K.oval(0, 0, .010, .008, .008, 2.4, 12), black, (1, 0, 0))]
    # cables behind the keyboard
    for i, line in enumerate((((.60, -.10), (.52, -.22), (.62, -.36), (.70, -.50), (.60, -.58), (.50, -.52)),
                              ((.62, .02), (.50, -.10), (.47, -.27), (.56, -.42), (.68, -.33)),
                              ((.60, .10), (.56, .24), (.60, .33), (.58, .36)))):
        parts.append(K.sweep(f'cable_{i}', K.smooth([(x, y, .0032+.0066*i) for x, y in line], 7), K.circle(.0028, 8), black, (0, 0, 1)))
    parts += [K.sweep('white_lead',
                      K.smooth([(.56, -.21, .0230), (.50, -.25, .0230), (.455, -.285, .0230), (.415, -.320, .0230)], 6),
                      K.circle(.0032, 8), white, (0, 0, 1)), K.box('white_plug', (.378, -.338, .0002), (.420, -.318, .0098),
                      white, .002, 1)]
    # the cloth, a stiff low heap here: two flaps, clear of where the bottle and the cup stand
    g = np.random.default_rng(4)
    for i, line in enumerate((((.142, -.018), (.158, -.112), (.066, -.128), (.062, -.060), (.085, -.045)),
                              ((.058, -.054), (.060, -.112), (.022, -.092), (.014, -.080), (.022, -.052)))):
        p = K.subdivide(list(line), .009)
        mid = np.mean(p, 0)
        parts.append(K.loft(f'cloth_{i}', [[(x, y, .0002) for x, y in p], [(x, y, .0022+.0016*g.random()) for x, y in p],
                [(mid[0]+.6*(x-mid[0]), mid[1]+.6*(y-mid[1]), .0050+.0016*g.random()) for x, y in p],
                [(mid[0]+.2*(x-mid[0]), mid[1]+.2*(y-mid[1]), .0060) for x, y in p]], cloth))
    return K.cut_up(parts)


def _town(path, w=1400, h=1000, seed=3):
    """Out of the window: pale sky, wooded hills, blocks of flats, a street, all far and hazy."""
    r = np.random.default_rng(seed)
    im = Image.new('RGB', (w, h), (214, 236, 250))
    d = ImageDraw.Draw(im)
    for k in range(3):
        y = 330+60*k
        line = [(0, h)]+[(x, y+26*sin(x/170+k*2)+14*sin(x/61+k)) for x in range(0, w+20, 20)]+[(w, h)]
        d.polygon(line, fill=((150, 190, 205), (120, 165, 172), (96, 142, 140))[k])
    for k in range(260):
        x, y, a = r.uniform(0, w), r.uniform(440, 980), r.uniform(14, 46)
        g = int(r.integers(-14, 14))
        d.ellipse([x-a, y-a*.8, x+a, y+a*.8], fill=(84+g, 130+g, 118+g))
    for k in range(34):
        x, y, a, b = r.uniform(0, w), r.uniform(420, 860), r.uniform(40, 120), r.uniform(26, 90)
        c = ((188, 200, 210), (150, 160, 176), (210, 206, 200), (120, 132, 150))[k % 4]
        d.rectangle([x-a, y-b, x+a, y+b], fill=c)
        for i in range(int(a/9)):
            for j in range(int(b/12)):
                d.rectangle([x-a+8+i*18, y-b+8+j*24, x-a+17+i*18, y-b+18+j*24], fill=(94, 112, 136))
    d.polygon([(500, h), (760, h), (900, 640), (860, 640)], fill=(160, 172, 184))
    im.filter(ImageFilter.GaussianBlur(3)).save(path)
    return path


@K.model
def day_office(ground=-.7475, h=1.75, x0=-1.7, x1=.765, y0=-.80, y1=3.2):
    """The room in the desk's frame (z = 0 the desk's top): white wall behind the desk, a window from floor to ceiling at the right with a town below, a grey door that stands open at the left end of the desk, a second screen on a low white cupboard, a corridor."""
    M = K.material
    carpet, white, frame = M('crate_carpet', (.24, .25, .25), .95), M('crate_wall', (.86, .87, .87), .85), M('bedroom_sill', (.50, .53, .55), .5)
    town = M('bedroom_town', (.62, .80, .95), .6, image=_town(K.TEX/'bedroom_town.jpg'), emit=.16)
    door, black = M('crate_door', (.42, .42, .41), .6), M('crate_black_plastic', (.030, .030, .033), .45)
    lamp, brown = M('bedroom_day', (1., .99, .97), .5, emit=9.), M('bedroom_corridor', (.40, .34, .25), .8)
    parts = [K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), carpet),
             K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), white),
             K.box('wall_far', (x1, y0-.1, ground), (x1+.1, y1+.1, h), white),
             K.box('wall_back', (x0-.1, y0-.1, ground), (x0, y1+.1, h), white), K.box('wall_left', (x0, y1, ground), (x1, y1+.1, h), brown)]
    pane = K.box('town', (x0, y0-.1, ground), (x1, y0, h), town)
    uv = (pane.data.uv_layers.get('UVMap') or pane.data.uv_layers.new(name='UVMap')).data
    for f in pane.data.polygons:
        for li in f.loop_indices:
            p = pane.data.vertices[pane.data.loops[li].vertex_index].co
            uv[li].uv = 1-(p.x-x0)/(x1-x0), (p.z-ground)/(h-ground)
    parts += [pane, K.box('rail', (x0, y0+.0002, .175), (x1-.0002, y0+.045, .205), frame, .004, 1),
              K.box('sill', (x0, y0+.0002, ground+.0002), (x1-.0002, y0+.05, ground+.06), frame)]
    parts += [K.box(f'post_{i}', (x-.025, y0+.0002, ground+.0602), (x+.025, y0+.04, .1748),
                    frame) for i, x in enumerate((-.6, .60))]+[K.box(f'post_up_{i}', (x-.025, y0+.0002, .2052),
                    (x+.025, y0+.04, h-.0002), frame) for i, x in enumerate((-.6, .60))]
    parts += [K.box('door', (.085, .870, ground+.004), (.165, 1.70, h-.05), door, .004,
                    1), K.move(K.revolve('handle', [(0, 0), (.026, 0), (.026, .012), (.010, .014), (.010, .050), (0, .050)], black, 20),
                    (.0848, .905, .286), (0, -90, 0)), K.box('grip', (.030, .845, .277), (.0345, .965, .295), black),
              K.box('cupboard', (.36, 1.25, ground+.0002), (x1-.0004, 2.15, -.21), white, .004, 1),
              K.box('screen_2', (.60, 1.34, -.2098), (.64, 1.94, .170), black, .006, 2)]
    for i, (x, y) in enumerate(((-.9, .1), (-.1, -.35), (-.5, 1.4))):
        parts.append(K.box(f'lamp_{i}', (x-.3, y-.3, h-.03), (x+.3, y+.3, h-.0004), lamp))
    return K.cut_up(parts)
