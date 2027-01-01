"""What stood on the round black table of DROID's IPRL recordings on 2 January 2024."""
from math import cos, pi, radians, sin

from models import kit as K


@K.model
def flask(r=.0405, height=.209):
    """Open insulated steel flask, dark satin steel, with a wide bright mouth of 66 mm."""
    dark, bright = K.material('skillet_flask_steel', (.21, .205, .20), .42, .45), K.material('skillet_flask_mouth', (.66, .65, .62), .22, .95)
    h = height
    line = [(0, 0), (r-.004, 0), (r-.001, .0012), (r, .004), *((r, .025+(h-.049)*k/6) for k in range(7)), (r-.0008, h-.018),
            (.0374, h-.0135), (.0370, h-.0120), (.0376, h-.0110), (.0376, h-.0012), (.0366, h), (.0341, h),
            (.0330, h-.0011), *((.0330, z) for z in (h-.008, h-.015, h-.022)), (.0360, h-.034), (.0360, .016), (.032, .011), (0, .011)]
    flask = K.revolve('flask', line, dark, 72)
    return [K.paint(flask, bright, lambda c, n: c.z > h-.0125 or (c.z > .005 and (c.x*n.x+c.y*n.y < -1e-6 or n.z > .5)))]


@K.model
def flask_lid(wide=.0210, half=.0340, top=.0715, plug=.0190):
    """Black plastic lid of the flask with a stiff loop to carry it, the loop's plane along x, its strap `wide` across (y). z = 0 is what lies on the mouth's rim; the plug below it wears a bright band of thread and has 2 mm room in the mouth."""
    black, steel = K.material('skillet_lid_black', (.028, .028, .030), .42), K.material('skillet_lid_thread', (.60, .60, .59), .3, .9)
    line = [(0, -plug), (.0265, -plug), (.0298, -plug+.0035), *((.0308, -plug+z) for z in (.0060, .0110, .0160)),
            (.0308, 0), (.0380, 0), (.0388, .0010), (.0388, .0140), (.0376, .0178), (.0335, .0245), (.0290, .0325),
            (.0262, .0372), (.0240, .0390), (.012, .0390), (0, .0390)]
    lid = K.revolve('lid', line, black, 72)
    K.paint(lid, steel, lambda c, n: -plug+.004 < c.z < -.0005 and c.x*n.x+c.y*n.y > 0)
    t, w = .0095, wide/2
    x, z = half-t/2, top-t/2                             # the strap's middle line: up, round the corner, across; points every 5 mm where the jaws may touch
    arc = [(x-.0145+.0145*sin(radians(a)), z-.0145+.0145*cos(radians(a))) for a in (0, 18, 36, 54, 72, 90)]
    side = [(x-.0145-.0048*k, z) for k in (3, 2, 1)]+arc+[(x+.0006, .0420), (x+.0012, .0320), (x+.0014, .0190)]
    path = [(-a, 0, b) for a, b in side[::-1]]+[(0, 0, z)]+[(a, 0, b) for a, b in side]
    cut = [(w, -.0030), (w, 0), (w, .0030), (w-.0018, t/2), (0, t/2), (-w+.0018, t/2), (-w, .0030), (-w, 0), (-w, -.0030),
           (-w+.0018, -t/2), (0, -t/2), (w-.0018, -t/2)]
    lid = K.join(lid, K.sweep('loop', path, cut, black, up=(0, 1, 0)))
    lid.name = 'lid'
    return [lid]


@K.model
def covered_skillet(r=.127, height=.052, handle=.303):
    """Grey frying pan, cream inside, under its glass lid (drawn pale and solid) with a grey knob; the handle towards +x."""
    grey, cream = K.material('skillet_skillet_grey', (.10, .10, .11), .5), K.material('skillet_skillet_glass', (.60, .58, .47), .12)
    steel, knob = K.material('skillet_skillet_band', (.6, .6, .6), .25, .9), K.material('skillet_skillet_knob', (.13, .13, .15), .55)
    pan = K.revolve('skillet', [(0, 0), (.095, 0), (.105, .003), (r-.003, height-.004), (r-.002, height), (r-.010, height), (0, height)], grey, 72)
    dome = [(r-.012-.115*k/8, height+.0065+.020*(1-(1-k/8)**2)) for k in range(9)]
    lid = K.revolve('lid', [(0, height+.0002), (r-.004, height+.0002), (r-.002, height+.003), (r-.004, height+.006)]+dome+[(0, height+.0268)], cream, 72)
    K.paint(lid, steel, lambda c, n: (c.x**2+c.y**2)**.5 > r-.011)
    top = height+.0264
    return [pan, lid, K.move(K.revolve('knob', [(0, 0), (.012, 0), (.013, .008), (.023, .014), (.025, .022), (.021, .030), (0, .033)], knob, 32),
                             (0, 0, top)),
            K.extrude('skillet_handle', [(r-.004, -.011), (r+.03, -.009), (handle-.06, -.014), (handle-.008, -.014),
                                         (handle, -.006), (handle, .006), (handle-.008, .014), (handle-.06, .014),
                                         (r+.03, .009), (r-.004, .011)], height-.024, height-.008, grey, .004, 2)]


@K.model
def spoon_crock(r=.054, height=.150):
    """Steel pot full of cooking spoons: three of wood, a red and a light blue one."""
    steel, wood = K.material('skillet_crock_steel', (.55, .55, .54), .25, .9), K.material('skillet_crock_wood', (.55, .37, .20), .6)
    red, blue = K.material('skillet_crock_red', (.55, .05, .04), .5), K.material('skillet_crock_blue', (.30, .68, .68), .5)
    crock = K.revolve('crock',
                      [(0, 0), (r-.002, 0), (r, .002), (r, height-.001), (r-.001, height), (r-.002, height-.001), (r-.002, .003), (0, .003)],
                      steel, 48)
    parts = [crock]
    for i, (a, lean, n, m) in enumerate(((10, 17, .255, wood), (95, 15, .27, blue), (165, 18, .25, wood), (230, 12, .28, red), (310, 16, .26, wood))):
        x, y, s, c = cos(radians(a)), sin(radians(a)), sin(radians(lean)), cos(radians(lean))
        at = lambda q, o=0.: (x*(q*s-.022)-y*o, y*(q*s-.022)+x*o, .006+q*c)
        ring = lambda q, w, t: [tuple(p+d for p, d in zip(at(q, w*cos(2*pi*k/10)), (x*t*sin(2*pi*k/10), y*t*sin(2*pi*k/10), 0))) for k in range(10)]
        parts.append(K.loft(f'spoon_{i}', [ring(0, .0045, .0045), ring(n-.07, .0055, .0050), ring(n-.055, .016, .0045),
                ring(n-.030, .025, .0040), ring(n-.008, .018, .0035), ring(n, .008, .003)], m))
    return parts


@K.model
def saute_pot(r=.140, height=.092):
    """Wide low steel pot under a glass lid (drawn pale and solid) with steel handles."""
    steel, glass = K.material('skillet_saute_steel', (.42, .41, .39), .22, .95), K.material('skillet_saute_glass', (.50, .46, .36), .10)
    pot = K.revolve('pot', [(0, 0), (r-.012, 0), (r-.002, .006), (r, .014), (r, height-.003), (r+.004, height), (0, height)], steel, 72)
    dome = [((r-.008)*(1-k/8), height+.007+.022*(1-(1-k/8)**2)) for k in range(9)]
    lid = K.revolve('lid', [(0, height+.0002), (r+.003, height+.0002), (r+.004, height+.004), (r+.001, height+.0070)]+dome, glass, 72)
    K.paint(lid, steel, lambda c, n: (c.x**2+c.y**2)**.5 > r-.009)
    ring = K.circle(.0036, 10)
    bow = lambda n, pts, up: K.sweep(n, K.smooth(pts, 4), ring, steel, up)
    q = height+.027
    parts = [pot, lid, bow('lid_bow', [(-.034, 0, q), (-.030, 0, q+.022), (-.016, 0, q+.036), (.016, 0, q+.036), (.030, 0, q+.022), (.034, 0, q)], (0, 1, 0))]
    for i, s in enumerate((1, -1)):
        parts.append(bow(f'ear_{i}', [(s*(r-.010), -.045, .066), (s*(r+.022), -.043, .067), (s*(r+.036), -.020, .070),
                                      (s*(r+.036), .020, .070), (s*(r+.022), .043, .067), (s*(r-.010), .045, .066)], (0, 0,
                                      1)))
    return parts


skillet_FLOOR = -.97                                           # of the shower room, under the arm's base


@K.model
def flask_shower(width=.684, end=1.47, deep=.80, top=1.15, grip=.605, bar=.0580, low=.1468, high=.3624):
    """Corner of a white bathroom with a shower behind glass. The glass stands along x at y = 0, the room is at y > 0; its door hangs on the wall at x = 0 and opens into the room. z = 0 is the arm's base.
    Our pictures know no glass: door and pane are pale and solid."""
    from models.kitchen_robot_stand import _oak_floor
    from models.range_kitchen import _tile_wall
    g, h, far = skillet_FLOOR, 1.48, 2.6
    glass, edge = K.material('skillet_shower_glass', (.56, .60, .595), .10), K.material('skillet_shower_edge', (.24, .37, .34), .3)
    steel, white = K.material('skillet_shower_steel', (.56, .55, .53), .28, .95), K.material('skillet_shower_wall', (.82, .81, .78), .8)
    shade = K.material('skillet_shower_corner', (.60, .56, .50), .8)
    tile = K.material('skillet_shower_tile', rough=.3, image=_tile_wall(K.TEX/'cream_tiles17.jpg'))
    wood = K.material('skillet_shower_floor', rough=.4, image=_oak_floor(K.TEX/'oak.jpg'))
    dark, lamp = K.material('skillet_shower_skirting', (.10, .07, .05), .5), K.material('skillet_shower_lamp', (1., .97, .92), .5, emit=16.)
    leaf = K.box('door', (.006, -.010, g+.020), (width, 0, top-.004), glass)
    K.paint(leaf, edge, lambda c, n: abs(n.y) < .5)
    ring = K.circle(.0105, 16)
    for s, o in ((1, 0.), (-1, -.010)):                  # the same bow outside and inside
        y = lambda d: o+s*d
        path = K.smooth([(grip, y(-.003), low), (grip, y(.012), low), (grip, y(bar-.016), low+.001),
                         (grip, y(bar-.004), low+.007), (grip, y(bar), low+.022), (grip, y(bar), (low+high)/2),
                         (grip, y(bar), high-.022), (grip, y(bar-.004), high-.007), (grip, y(bar-.016), high-.001),
                         (grip, y(.012), high), (grip, y(-.003), high)], 4)
        leaf = K.join(leaf, K.sweep('bow', path, ring, steel, up=(1, 0, 0)))
        for z in (low, high):
            leaf = K.join(leaf, K.move(K.revolve('collar', [(0, -.002), (.0165, -.002), (.0165, .006), (.0150, .008), (0, .008)], steel, 24),
                                       (grip, o, z), (-90*s, 0, 0)))
    for z in (g+.24, top-.30):
        leaf = K.join(leaf, K.box('clamp', (.0062, -.017, z), (.060, .007, z+.09), steel, .002, 1))
    leaf.name = 'door'
    parts = [leaf, K.box('pane', (width+.006, -.010, g+.012), (end-.0004, 0, top-.0004), glass),
             K.box('sill', (.0002, -.022, g+.0002), (end-.0004, .012, g+.0118), steel, .002, 1),
             K.box('header', (.0002, -.022, top), (end-.0004, .012, top+.035), steel, .002, 1),
             K.slab('floor', (-.335, -.0225, g-.05), (end+.1, far+.1, g), wood, 1.15, 0),
             K.box('tray', (-.0002, -deep, g-.05), (end+.1, -.0227, g-.002), white),
             K.box('wall_near', (-.335, -deep-.1, g+.0002), (0, 0, h), tile),
             K.box('wall_out', (-.435, .0002, g+.0002), (-.3352, far, h), white),
             K.box('corner', (-.3350, .0002, g+.0002), (-.0002, .0050, h), shade),
             K.box('wall_far', (end, -deep-.1, g+.0002), (end+.1, .012, h), tile),
             K.box('wall_side', (end, .0122, g+.0002), (end+.1, far, h), white),
             K.box('wall_shower', (.0002, -deep-.1, g+.0002), (end-.0002, -deep-.0002, h), tile),
             K.box('wall_back', (-.435, far+.0002, g), (end+.1, far+.1, h), white),
             K.box('ceiling', (-.435, -deep-.1, h+.0002), (end+.1, far+.1, h+.05), K.material('skillet_shower_ceiling', (.86, .82, .70), .9)),
             K.box('skirt_corner', (-.3350, .0052, g+.0004), (-.004, .018, g+.10), dark, .002, 1),
             K.box('skirt_side', (end-.014, .06, g+.0004), (end-.0002, far-.01, g+.10), dark, .002, 1),
             K.box('lamp', (.35, .95, h-.05), (1.15, 1.20, h-.0002), lamp, .01, 2), K.box('lamp_back', (.2, 1.9, h-.05), (1.0, 2.15, h-.0002), lamp, .01, 2)]
    rail = [K.sweep('towel_rail', [(end-.065, .42, .345), (end-.065, 1.02, .345)], K.circle(.010, 16), steel, (0, 0, 1))]
    rail += [K.box(f'rail_foot_{i}', (end-.077, y-.011, .334), (end-.0002, y+.011, .356), steel, .003, 1) for i, y in enumerate((.408, 1.032))]
    return parts+rail, {'door': K.hinged(leaf, (0, 0, 0), (0., 1.7), radians(25.4))}


@K.model
def leather_chair(width=.80, deep=.76, seat=.46, arm=.655, back=1.00):
    """Square tan leather armchair with a high back; it looks towards -x, its middle is at the origin."""
    tan, foot = K.material('skillet_chair_tan', (.40, .27, .135), .5), K.material('skillet_chair_foot', (.07, .05, .04), .5)
    a, b, w = deep/2, width/2, .125
    parts = [K.box(f'arm_{i}', (-a, s*b if s < 0 else b-w, .10), (a-.02, -b+w if s < 0 else b, arm), tan, .022, 3) for i, s in enumerate((-1, 1))]
    parts += [K.box('base', (-a+.012, -b+w+.0005, .12), (a-.03, b-w-.0005, .285), tan, .012, 2),
              K.box('cushion', (-a+.006, -b+w+.001, .2855), (a-.232, b-w-.001, seat), tan, .035, 4),
              K.box('back', (a-.230, -b+w+.001, .2855), (a, b-w-.001, back), tan, .04, 4)]
    return parts+[K.box(f'foot_{i}', (x-.03, y-.03, .0002), (x+.03, y+.03, .0998), foot, .003,
                        1) for i, (x, y) in enumerate(((-a+.07, -b+.06), (-a+.07, b-.06), (a-.09, -b+.06), (a-.09, b-.06)))]


# ---- the brown shelf of 18 December 2023, with food on it

def _skillet_walnut(path):
    """Dark brown printed wood, the grain along x."""
    import numpy as np
    from models import textures as T
    grain = np.clip(.55*T._noise(768, 768, (60, 3), 5)+.45*T._noise(768, 768, (200, 8), 4), 0, 1)
    return T._save(path, T._mix([.175, .120, .088], [.330, .240, .180], np.clip((grain-.25)*1.7, 0, 1)))


def _spice_print46(path, w=.0615, d=.041):
    """What is printed round the tin: grey-violet scrollwork with orange flowers, a red label on both broad faces and a red text field on both narrow ones. Not the brand's picture, only like it. u goes once round from the middle of the front."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    s, h = 9000, .078                                    # pixels per metre
    W, H = int(2*(w+d)*s), int(h*s)
    im = Image.new('RGB', (W, H), (92, 80, 92))
    q = ImageDraw.Draw(im)
    step = W/round(2*(w+d)/.0214)
    pale, plum, lime = (158, 156, 140), (112, 44, 68), (168, 170, 92)
    for j in range(-1, 5):
        for i in range(-1, int(W/step)+2):
            for k, (x, y) in enumerate((((i+.5*(j % 2))*step, (j+.5)*step*.92),)):
                r = step*.5
                for a in range(4):
                    c, t = np.cos(a*np.pi/2+.78), np.sin(a*np.pi/2+.78)
                    q.arc([x+c*r*.62-r*.34, y+t*r*.62-r*.34, x+c*r*.62+r*.34, y+t*r*.62+r*.34], a*90-60, a*90+150, fill=pale, width=7)
                    q.ellipse([x+c*r*.98-9, y+t*r*.98-9, x+c*r*.98+9, y+t*r*.98+9], fill=(170, 46, 50))
                q.ellipse([x-r*.52, y-r*.24, x+r*.52, y+r*.24], fill=plum, outline=lime, width=6)
    def flower(x, y):
        q.regular_polygon((x, y, 52), 8, fill=(64, 46, 92))
        q.regular_polygon((x, y, 40), 6, fill=(226, 176, 84))
        q.ellipse([x-27, y-27, x+27, y+27], fill=(216, 78, 28))
        q.ellipse([x-8, y-8, x+8, y+8], fill=(240, 190, 120))
    f = lambda n: ImageFont.load_default(n)
    for m in (0, W/2, W):                                # the middle of a broad face
        for x in (-.0125, .0120):
            for y in (.018, .062):
                flower(m+x*s, y*s)
        a, b = m-.0195*s, m+.0190*s
        q.rectangle([a, .0275*s, b, .0480*s], fill=(206, 42, 22), outline=(96, 84, 40), width=6)
        q.text((m, .0355*s), 'SMOKED', fill=(240, 232, 222), font=f(70), anchor='mm')
        q.text((m, .0432*s), 'PAPRIKA', fill=(240, 232, 222), font=f(70), anchor='mm')
    for m in (W/4, 3*W/4):
        a, b = m-.0135*s, m+.0135*s
        q.rectangle([a, .0185*s, b, .0700*s], fill=(196, 48, 32))
        for k in range(8):
            q.line([a+20, (.0215+.0030*k)*s, b-20-(k % 3)*18, (.0215+.0030*k)*s], fill=(236, 150, 130), width=8)
        q.rectangle([a, .0490*s, b, .0640*s], fill=(228, 226, 230))
        for k in range(17):
            q.rectangle([a+38+k*10, .0510*s, a+38+k*10+(3 if k % 3 else 6), .0620*s], fill=(40, 42, 60))
    im.save(path)
    return path


@K.model
def spice_tin(w=.0615, d=.041, height=.078, lid=.0115):
    """Small tin of ground paprika, the broad face towards -x (w along y), with a red plastic lid that stays on."""
    print_ = K.material('skillet_tin_print', rough=.38, image=_spice_print46(K.TEX/'skillet_tin.png'))
    red, base = K.material('skillet_tin_lid', (.80, .10, .045), .45), K.material('skillet_tin_base', (.55, .52, .42), .35, .8)
    ring = lambda g, z, q: [(x, y, z) for x, y in _skillet_dense(K.rounded_rect((-d/2-g, -w/2-g), (d/2+g, w/2+g), q, 6), .0095)]
    z = height-lid
    body = K.loft('tin', [ring(-.0020, .0008, .0055), ring(-.0012, 0, .0063), ring(-.0002, .0004, .0073),
                          ring(0, .0012, .0075), *(ring(0, .0012+(z-.0016)*k/7, .0075) for k in range(1, 8))], print_)
    K.paint(body, base, lambda c, n: c.z < .0013 or abs(n.z) > .7)
    around, t = 2*(w+d), .0012
    uv = (body.data.uv_layers.get('UVMap') or body.data.uv_layers.new(name='UVMap')).data
    def along(x, y):                                     # from the middle of the front, seen from outside to the right (towards -y)
        if x <= -d/2+.0040 and abs(y) < w/2+1e-6:
            return -y
        if y <= -w/2+.0040:
            return w/2+(x+d/2)
        if x >= d/2-.0040:
            return w/2+d+(y+w/2)
        return w/2+d+w+(d/2-x)
    for f in body.data.polygons:
        us = []
        for li in f.loop_indices:
            c = body.data.vertices[body.data.loops[li].vertex_index].co
            us.append((along(c.x, c.y)/around, c.z/height))
        m = us[0][0]
        for li, (u, v) in zip(f.loop_indices, us):
            uv[li].uv = u-round(u-m), v
    cap = K.loft('cap', [ring(.0004, z-.0012+t, .0079), ring(.0013, z-.0010+t, .0088), ring(.0015, z+.0010, .0090),
                         ring(.0015, height-.0022, .0090), ring(.0010, height-.0005, .0085), ring(0, height, .0075),
                         ring(-.0030, height, .0045), ring(-.0036, height-.0012, .0040)], red)
    return [K.join(body, cap)]


def _skillet_dense(outline, step):
    """More points on the straight sides, for the fingers."""
    out = []
    for (a, b), (c, e) in zip(outline, outline[1:]+outline[:1]):
        n = max(1, round(((c-a)**2+(e-b)**2)**.5/step))
        out += [(a+(c-a)*k/n, b+(e-b)*k/n) for k in range(n)]
    return out


@K.model
def clear_spice_jar(r=.0273, height=.1355, cap=(.03, .03, .032), body=(.42, .22, .08), label=(.07, .06, .06), lower=.030, upper=.098, capped=.024):
    """Clear plastic jar full of spice with a printed sleeve from `lower` to `upper` and a screw cap."""
    key = '%02x%02x%02x' % tuple(int(255*c) for c in body)
    inside, sleeve = K.material(f'skillet_spice_{key}', body, .22), K.material(f'skillet_spice_sleeve_{key}', label, .4)
    top = K.material('skillet_spice_cap_%02x%02x%02x' % tuple(int(255*c) for c in cap), cap, .45)
    z = height-capped
    jar = K.revolve('jar', [(0, .002), (r*.78, .002), (r*.88, 0), (r*.97, .0015), (r, .006), (r, lower), (r, upper),
                            (r, z-.012), (r*.95, z-.005), (r*.84, z-.001), (r*.84, z+.002), (0, z+.002)], inside, 48)
    K.paint(jar, sleeve, lambda c, n: lower < c.z < upper and abs(n.z) < .2)
    return [K.join(jar, K.revolve('cap', [(0, z), (r*.93, z), (r*.97, z+.001), (r*.97, height-.0015), (r*.92, height), (0, height)], top, 48))]


def _can_print46(path, tub=False):
    """Paper round a can: a pink oval with lettering, or grey lines and a teal field."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (1440, 640), (226, 224, 220))
    q, f = ImageDraw.Draw(im), lambda n: ImageFont.load_default(n)
    for x in (0, 720):
        if tub:
            q.rectangle([x+520, 290, x+719, 640], fill=(22, 140, 146))
            for k in range(26):
                q.line([x+40, 60+k*20, x+430-(k*37 % 90), 60+k*20], fill=(150, 150, 156), width=5)
            q.text((x+230, 34), 'OAT DRINK POWDER', fill=(70, 76, 96), font=f(34), anchor='mm')
        else:
            q.ellipse([x+90, 170, x+560, 420], fill=(226, 150, 170), outline=(196, 90, 120), width=8)
            q.text((x+325, 260), 'Baking', fill=(70, 34, 40), font=f(96), anchor='mm')
            q.text((x+325, 350), 'Powder', fill=(70, 34, 40), font=f(96), anchor='mm')
            q.rectangle([x+230, 460, x+420, 600], fill=(112, 88, 60))
            for k in range(5):
                q.ellipse([x+235+k*36, 440, x+275+k*36, 500], fill=(160, 126, 84))
    im.save(path)
    return path


@K.model
def paper_can(r=.0289, height=.096, tub=False):
    """Can in printed paper: baking powder with a gold rim, or a white tub with a white lid."""
    paper = K.material('skillet_tub_print' if tub else 'skillet_can_print', rough=.5,
                       image=_can_print46(K.TEX/('skillet_tub.png' if tub else 'skillet_can.png'), tub))
    rim = K.material('skillet_tub_lid', (.88, .88, .87), .4) if tub else K.material('skillet_can_gold', (.62, .50, .26), .35, .7)
    a, b = (.004, height-.020) if tub else (.006, height-.013)
    can = K.revolve('can', [(0, .002), (r-.004, .002), (r-.003, 0), (r-.0006, 0), (r, .0012), (r, a),
                            *((r, a+(b-a)*k/4) for k in range(1, 5)), (r+(.0010 if tub else 0), b+.0006),
                            (r+(.0010 if tub else 0), height-.0012), (r-.0010, height), (r-.0035, height),
                            (r-.0045, height-.002), (0, height-.002)], rim, 64)
    K.paint(can, paper, lambda c, n: a < c.z < b and abs(n.z) < .2)
    uv = can.data.uv_layers['UVMap'].data
    for f in can.data.polygons:
        if f.material_index:
            for li in f.loop_indices:
                uv[li].uv = uv[li].uv[0], (can.data.vertices[can.data.loops[li].vertex_index].co.z-a)/(b-a)
    return [can]


@K.model
def drink_bottle(r=.0365, height=.245, grey=False):
    """White steel bottle with a blue leaf print and a loop lid, or a grey see-through shaker (drawn solid)."""
    if grey:
        dark, top = K.material('skillet_shaker', (.12, .125, .13), .25), K.material('skillet_shaker_lid', (.20, .205, .21), .5)
        jar = K.revolve('shaker', [(0, 0), (.027, 0), (.030, .003), (.030, .060), (.040, .175), (.041, .196), (0, .196)], dark, 48)
        return [jar,
                K.revolve('lid', [(0, .1962), (.0425, .1962), (.0435, .198), (.0435, .222), (.041, .226), (0, .226)], top, 48),
                K.sweep('loop', K.smooth([(-.036, 0, .222), (-.058, 0, .235), (-.062, 0, .205), (-.043, 0, .190)], 5), K.circle(.005, 10), top, (0, 1, 0))]
    white, ink = K.material('skillet_bottle_white', (.86, .87, .87), .35), K.material('skillet_bottle_blue', (.16, .34, .55), .4)
    steel = K.material('skillet_bottle_steel', (.6, .6, .6), .3, .9)
    h = height
    body = K.revolve('bottle', [(0, 0), (r-.003, 0), (r-.001, .004), (r-.001, .010), (r, .0105),
                                *((r, .0105+(h-.066)*k/44) for k in range(1, 45)), (r-.004, h-.043), (r-.010, h-.035),
                                (r-.010, h-.024), (0, h-.024)], white, 72)
    K.paint(body, steel, lambda c, n: c.z < .0100 or c.z > h-.034)
    K.paint(body, ink, lambda c, n: .060 < c.z < h-.075 and sin(c.x*310+c.z*170)+sin(c.y*270-c.z*230)+sin(c.z*420) > .55)
    lid = K.revolve('lid', [(0, h-.0238), (r-.006, h-.0238), (r-.005, h-.022), (r-.005, h-.004), (r-.008, h), (0, h)], white, 48)
    return [body, lid]


@K.model
def avocado(a=.047, b=.0325, c=.0672):
    """Dark avocado lying on a small flat of its skin, the thin end towards +x; `c` is its height."""
    skin = K.material('avocado', (.075, .070, .055), .7)
    rows, n = [], 14
    for i in range(n+1):
        t = pi*i/n
        x, s = -a*cos(t), sin(t) if 0 < i < n else .06
        s *= 1-.16*x/a
        rows.append([(x, b*s*sin(2*pi*k/28), max(.0, c/2+c/2*s*cos(2*pi*k/28)*(1+.012*sin(9*k+5*i)) - .0009)) for k in range(28)])
    ob = K.loft('avocado', rows, skin)
    return [ob]


@K.model
def flask_tomato(r=.031, height=.054):
    """Ripe tomato on its stem end."""
    red = K.material('flask_tomato', (.80, .16, .045), .3)
    side = [(0, 0),
            (r*.36, 0)]+[(r*sin(t)**.92, height/2-height/2*cos(t)*.985) for t in (pi*k/14 for k in range(3, 14))]+[(r*.10, height-.0025),
            (0, height-.0035)]
    return [K.revolve('tomato', side, red, 48)]


skillet_SHELF = .671, .323, -.028                             # tops of the three boards in sight, above the arm's base
skillet_GROUND = -.92


@K.model
def food_shelf(length=.597, depth=.296, thick=.010, inset=.030, post=.0145):
    """Open shelf: dark wood boards with black edges on four black tubes, the long side along y; heights are above the arm's base. A checked cloth lies on the third board."""
    from models.storage import _checks
    wood = K.material('skillet_shelf_wood', rough=.5, image=_skillet_walnut(K.TEX/'skillet_walnut.jpg'))
    edge, tube = K.material('skillet_shelf_edge', (.045, .042, .045), .5), K.material('skillet_shelf_tube', (.030, .030, .032), .35)
    parts, tops = [], [*skillet_SHELF, -.380, -.732]
    for i, z in enumerate(tops):
        b = K.extrude(f'board_{i}', K.rounded_rect((-depth/2, -length/2), (depth/2, length/2), .0195, 6), z-thick, z, edge, .0008, 1)
        K.paint(b, wood, lambda c, n: abs(n.z) > .9)
        K.box_uv(b, .45)
        for d in b.data.uv_layers['UVMap'].data:
            d.uv = d.uv[1], d.uv[0]
        parts.append(b)
        low = tops[i+1] if i+1 < len(tops) else skillet_GROUND
        for j, (s, t) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            x, y = s*(depth/2-inset), t*(length/2-inset)
            parts.append(K.move(K.revolve(f'tube_{i}{j}', [(0, low+.0002), (post, low+.0002), (post, z-thick-.0002), (0, z-thick-.0002)], tube, 24),
                                (x, y, 0)))
    cloth = K.extrude('cloth', [(.060, -.165), (.135, -.135), (.135, .230), (.045, .150)], skillet_SHELF[2]+.0002,
                      skillet_SHELF[2]+.010,
                      K.material('skillet_cloth', rough=.95, image=_checks(K.TEX/'skillet_cloth.jpg', (.4, .4), .010, (.004, .004))),
                      .004, 2)
    return parts+[K.box_uv(cloth, .4)]


@K.model
def noodle_bag(length=.20, width=.115, height=.036):
    """Flat bag of yellow noodles, pale green ends, lying along y."""
    gold, green = K.material('skillet_bag_gold', (.62, .50, .16), .45), K.material('skillet_bag_green', (.45, .62, .36), .4)
    rows, n = [], 12
    for i in range(n+1):
        u = -1+2*i/n
        w, h = width/2*(1-.12*u*u*u*u), .0012+height*max(0, 1-abs(u)**5)**.6
        rows.append([(w*(abs(cos(t))**.7)*(1 if cos(t) > 0 else -1), u*length/2,
                      h/2+h/2*sin(t)*abs(sin(t))**-.25 if abs(sin(t)) > 1e-6 else h/2) for t in (2*pi*(k+.5)/24 for k in range(24))])
    bag = K.loft('bag', rows, gold)
    K.paint(bag, green, lambda c, n: abs(c.y) > length*.36)
    return [bag]


@K.model
def round_hall(light=9.):
    """The room round the shelf, in the arm's frame: a grey-beige wall behind the shelf, white panel doors to the right, a dim hall with a door to the left, brown boards and grey carpet, a chrome wire rack with odds and ends."""
    from models.dining_tableware import _planks
    g, h, w = skillet_GROUND, 1.52, 1.17
    wall, white = K.material('skillet_hall_wall', (.70, .69, .68), .85), K.material('skillet_hall_white', (.84, .85, .86), .45)
    shade = K.material('skillet_hall_dim', (.36, .36, .37), .85)
    carpet = K.material('skillet_hall_carpet', (.42, .40, .38), .95)
    wood = K.material('skillet_hall_floor', rough=.45, image=_planks(K.TEX/'dining_floor.jpg'))
    steel = K.material('skillet_hall_chrome', (.62, .62, .62), .25, .95)
    lamp, brass = K.material('skillet_hall_lamp', (1., .95, .88), .5, emit=light), K.material('skillet_hall_knob', (.6, .58, .55), .3, .9)
    dark = K.material('skillet_hall_dark', (.05, .05, .055), .6)
    x0, y0, y1 = -2.6, -1.9, 3.9
    parts = [K.slab('floor', (x0, y0, g-.05), (2.5, -.45, g), wood, 1.3, 0),
             K.box('carpet', (x0, -.4498, g-.05), (2.5, y1, g), carpet),
             K.box('ceiling', (x0-.1, y0-.1, h), (2.6, y1+.1, h+.05), white),
             K.box('wall_shelf', (w, y0, g+.0002), (w+.10, 1.42, h-.0002), wall),
             K.box('wall_doors', (x0, y0-.1, g+.0002), (2.5, y0-.0002, h-.0002), wall),
             K.box('wall_far', (x0, y1+.0002, g+.0002), (2.5, y1+.1, h-.0002), shade),
             K.box('wall_hall', (2.5002, y0-.1, g), (2.6, y1+.1, h-.0002), shade), K.box('wall_back', (x0-.1, y0-.1, g), (x0-.0002, y1+.1, h-.0002), wall),
             K.box('skirting', (w-.013, y0+.016, g+.0002), (w-.0002, 1.40, g+.09), white, .003, 1),
             K.box('switch', (1.20, y1-.006, .42), (1.27, y1-.0002, .53), white, .002, 1)]
    def door(n, a, b, y, s):                             # a white door with six panels in a wall along x; s: the side it is seen from
        o = [K.box(f'{n}_leaf', (a, min(y+.0002*s, y+.030*s), g+.012), (b, max(y+.0002*s, y+.030*s), 1.10), white, .002, 1),
             K.box(f'{n}_frame_l', (a-.07, min(y+.0002*s, y+.04*s), g+.0002), (a-.004, max(y+.0002*s, y+.04*s), 1.17), white, .004, 1),
             K.box(f'{n}_frame_r', (b+.004, min(y+.0002*s, y+.04*s), g+.0002), (b+.07, max(y+.0002*s, y+.04*s), 1.17), white, .004, 1),
             K.box(f'{n}_frame_t', (a-.0038, min(y+.0002*s, y+.04*s), 1.104), (b+.0038, max(y+.0002*s, y+.04*s), 1.17), white, .004, 1)]
        m = (b-a-.30)/2
        for i in (0, 1):
            for j, (p, q) in enumerate(((g+.18, g+.72), (g+.86, g+1.42), (g+1.54, 1.00))):
                x = a+.10+i*(m+.10)
                o.append(K.box(f'{n}_panel_{i}{j}', (x, min(y+.0302*s, y+.038*s), p), (x+m, max(y+.0302*s, y+.038*s), q), white, .006, 2))
        return o+[K.move(K.revolve(f'{n}_knob', [(0, 0), (.012, 0), (.010, .025), (.026, .040), (.026, .055), (0, .062)], brass, 24),
                         (a+.055, y+.0302*s, g+.95), (-90*s, 0, 0))]
    parts += door('door', .06, .86, y0, 1)+door('door_far', -.12, .62, y1, -1)
    # chrome rack to the left of the shelf
    a, b, c, d = .80, 1.13, .46, 1.32
    for i, (x, y) in enumerate(((a, c), (b, c), (a, d), (b, d))):
        parts.append(K.move(K.revolve(f'rack_post_{i}', [(0, g+.0002), (.0125, g+.0002), (.0125, .035), (.010, .040), (0, .040)], steel, 16), (x, y, 0)))
    for k, z in enumerate((-.02, -.34, -.62)):
        parts += [K.box(f'rack_{k}_x{i}', (x-.003, c+.0127, z-.025), (x+.003, d-.0127, z), steel) for i, x in enumerate((a, b))]
        parts += [K.box(f'rack_{k}_y{i}', (a+.0127, y-.003, z-.025), (b-.0127, y+.003, z), steel) for i, y in enumerate((c, d))]
        parts += [K.box(f'rack_{k}_w{i}', (a+.0032, c+.03+i*.0333-.0014, z-.0032), (b-.0032, c+.03+i*.0333+.0014, z-.0004), steel) for i in range(25)]
    red, green = K.material('skillet_hall_red', (.45, .06, .05), .5), K.material('skillet_hall_green', (.38, .50, .10), .5)
    pale, blue = K.material('skillet_hall_pale', (.74, .72, .66), .7), K.material('skillet_hall_shoe', (.32, .25, .24), .7)
    parts += [K.box('odds_0', (.84, .52, -.3398), (1.09, .80, -.24), blue, .03, 2),
              K.box('odds_1', (.86, .86, -.3398), (1.10, 1.24, -.20), dark, .03, 2),
              K.box('odds_2', (.85, .52, -.6198), (1.08, .74, -.45), pale, .03, 2),
              K.box('odds_3', (.85, .80, -.6198), (1.08, 1.22, -.42), red, .04, 2),
              K.box('green_box', (.36, 1.05, g+.0002), (.56, 1.40, g+.30), green, .002, 1),
              K.box('bin', (.95, 2.55, g+.0002), (1.25, 2.95, g+.55), dark, .02, 2),
              K.box('bin_small', (.60, 2.65, g+.0002), (.85, 2.90, g+.28), K.material('skillet_hall_bin', (.30, .30, .31), .5), .01, 2)]
    parts += [K.box('lamp', (-.75, -.55, h-.04), (-.05, .15, h-.0002), lamp, .01, 2), K.box('lamp_far', (.2, 2.2, h-.04), (.7, 2.7, h-.0002), lamp, .01, 2)]
    return parts
