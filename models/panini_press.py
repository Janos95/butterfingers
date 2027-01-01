"""Things whose handle, knob or cap the jaws hold: a panini press on a granite counter, a washer's dial, a spout, a toy cupboard door, caps and lids."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T
from models.microwave_and_mugs import shell

PRESS = dict(axis=.096, arm=.2556, shut=24.6, wide=106.2)          # height of the hinge over the counter, hinge to bar (m), angle of the bar over the horizontal when shut, way to wide open (degrees)


def _ribs(path, across=17):
    n = 512
    u = np.arange(n)*across/n % 1
    rgb = np.where((u < .55)[None, :, None], [.030, .031, .033], [.006, .006, .007])*np.ones((n, 1, 1))
    return T._save(path, rgb)


@K.model
def panini_press():
    """Steel contact grill (Cuisinart Griddler): a grey base with a steel front, the lower ribbed plate, and an upper plate that hangs in a grey frame with a round steel bar.
    z = 0 is the counter, x lies along the hinge (the arm's grip is at 0), y points to the front. Joint `lid`: 0 = shut, plus = open. Upper plate and frame are one piece here; the real plate also
    rocks in the frame by some 29 degrees, so when wide open it leans back where the real one leans forward."""
    grey, steel = K.material('panini_grey', (.38, .39, .41), .45), K.material('panini_steel', (.66, .65, .63), .26, .85)
    plate, dark = K.material('panini_ribs', rough=.45, image=_ribs(K.TEX/'panini_ribs.png')), K.material('panini_black', (.022, .022, .024), .5)
    a, b = -.083, .183                                    # sides of the housing
    zc, R, shut = PRESS['axis'], PRESS['arm'], radians(PRESS['shut'])
    ring = lambda q, r, y0=.004, y1=.226: K.rounded_rect((a+q, y0+q), (b-q, y1-q), r, 5)
    parts = [K.loft('base', [[(x, y, z) for x, y in K.rounded_rect((a-e, -.030), (b+e, .234+f), .030, 5)] for z, e, f in ((.006, .006, .004),
            (.012, .010, .010), (.040, .008, .008), (.0560, .004, .002))], steel),
             K.loft('housing', [[(x, y, z) for x, y in K.rounded_rect((a-e, -.026+.028*(z > .07)), (b+e, y1), .026, 5)] for z, e, y1 in ((.0562, .002, .232),
                     (.0685, 0, .229))]+[[(x, y, z) for x, y in K.rounded_rect((a, .002), (b, .2285), .0195, 5)] for z in (.0705,
                     .0820)], grey),
             K.extrude('lower', ring(.003, .022), .0822, .0935, dark, .002, 2)]
    low = K.extrude('ribs_low', ring(.012, .018), .0937, .0955, plate)
    K.fit_uv(low, (a, 0), (b, .23), (0, 1))
    parts.append(low)
    parts += [K.box(f'foot_{i}', (x-.012, y-.012, 0), (x+.012, y+.012, .0058),
                    dark) for i, (x, y) in enumerate(((a+.02, 0), (b-.02, 0), (a+.02, .205), (b-.02, .205)))]
    parts += [K.box('front_plate', (-.045, .2425, .016), (.040, .2465, .046), dark, .0015, 1)]
    knob = K.revolve('knob', [(0, 0), (.0135, 0), (.0135, .012), (.012, .014), (0, .014)], steel, 24)
    parts.append(K.move(knob, (-.062, .2445, .032), (-90, 0, 0)))
    # Lid, built shut, around its hinge.
    side = [(0, 0), (.060, .010), (.110, .028), (.160, .056), (.205, .086), (R*cos(shut), R*sin(shut))]
    line = K.smooth(side, 4)
    lid = K.extrude('lid', [(x, y) for x, y in ring(0, .032)], .1020-zc, .1125-zc, dark, .002, 2)
    top = K.loft('cover', [[(x, y, z-zc) for x, y in ring(q, r)] for z, q, r in ((.1110, -.0002, .032), (.1190, 0, .032),
            (.1240, .002, .031), (.1480, .030, .020), (.1510, .036, .016))], steel)
    K.join(lid, top)
    face = K.extrude('ribs', ring(.010, .022), .1006-zc, .1030-zc, plate)
    K.fit_uv(face, (a, 0), (b, .23), (0, 1))
    K.join(lid, face)
    for i, (x0, x1) in enumerate(((a-.0150, a-.0035), (b+.0035, b+.0150))):
        up, down = [], []
        for k, (y, z) in enumerate(line):
            p, q = line[max(k-1, 0)], line[min(k+1, len(line)-1)]
            t = np.array([q[0]-p[0], q[1]-p[1]])
            t /= np.hypot(*t)
            h = .0125-.0045*k/(len(line)-1)
            up.append((y-t[1]*h, z+t[0]*h))
            down.append((y+t[1]*h, z-t[0]*h))
        back = [(-.0125*sin(s)-.0, .0125*cos(s)) for s in np.linspace(.25, pi-.25, 6)]
        end = [(R*cos(shut)+.0118*cos(s), R*sin(shut)+.0118*sin(s)) for s in np.linspace(shut-1.25, shut+1.25, 6)]
        outline = down+end+up[::-1]+back
        K.join(lid, K.extrude(f'arm_{i}', outline, x0, x1, grey, axes='yzx'))
        K.join(lid, K.box(f'pin_{i}', (x0+.002 if i == 0 else b-.012, .100, .018), (a+.012 if i == 0 else x1-.002, .118, .030), grey))
    xs = [a-.0060, -.070]+list(np.arange(-.050, .0501, .005))+[.080, .110, .140, .165, b+.0060]
    bar = K.loft('bar', [[(x, R*cos(shut)+.0115*cos(s), R*sin(shut)+.0115*sin(s)) for s in np.arange(28)*2*pi/28] for x in xs], steel)
    K.join(lid, bar)
    lid.name = 'lid'
    lid.location = (0, 0, zc)
    return parts+[lid], dict(lid=dict(joint='hinge', axis=[1., 0., 0.], limits=[0., radians(PRESS['wide'])], q0=0.))


def _granite(path):
    """Yellow granite with dark grains and pale clouds, 60 x 60 cm."""
    n = 1536
    base = np.clip(.5*T._noise(n, n, (34, 38), 141)+.5*T._noise(n, n, (110, 100), 142), 0, 1)
    rgb = T._mix([.40, .30, .14], [.80, .71, .47], np.clip(1.8*base-.35, 0, 1))
    grey, dark, pale = T._noise(n, n, (46, 50), 143), T._noise(n, n, (120, 110), 144), T._noise(n, n, (40, 44), 145)
    rgb = np.where((pale > .66)[..., None], [.84, .80, .66], rgb)
    rgb = np.where((grey > .69)[..., None], [.34, .30, .24], rgb)
    rgb = np.where((dark > .69)[..., None], [.055, .045, .04], rgb)
    return T._save(path, rgb)


def _staves(path):
    """End-glued board: short staves of light and dark acacia along u."""
    n, r = 1024, np.random.default_rng(120)
    y, x = np.mgrid[0:n, 0:n]
    row = y*8//n
    k = ((x/n+r.random(8)[row]) % 1*3).astype(int)
    tone = r.random((8, 3))[row, k]
    grain = T._noise(n, n, (120, 4), 146)
    return T._save(path, T._mix([.42, .22, .08], [.84, .60, .30], np.clip(.75*tone+.35*grain, 0, 1)))


@K.model
def granite_kitchen(ground=-.90, lamp=16., low=9.):
    """Kitchen at night (IPRL, 30 June 2023) around a counter of yellow granite. x runs into the wall behind the counter, y to the left along it, z = 0 is the stone, origin on its front edge.
    Sink to the right, window over it, wall cupboards with a lamp under them on the left, a big wooden board at the left end, a dark fridge behind it."""
    g, h, wall_x = ground, 1.55, .700
    stone = K.material('panini_granite', rough=.24, image=_granite(K.TEX/'panini_granite.jpg'))
    maple, wall = K.material('panini_maple', (.49, .345, .20), .42), K.material('panini_wall', (.80, .74, .60), .85)
    white, dark = K.material('panini_white', (.80, .80, .78), .45), K.material('panini_dark', (.030, .028, .030), .3)
    steel = K.material('panini_sink', (.56, .56, .55), .3, .8)
    night, wood = K.material('panini_night', (.012, .014, .022), .08), K.material('panini_board', rough=.45, image=_staves(K.TEX/'panini_staves.jpg'))
    from models.kitchen_robot_stand import _oak_floor
    floor = K.material('panini_oak', rough=.35, image=_oak_floor(K.TEX/'oak.jpg'))
    light, strip = K.material('panini_lamp', (1., .93, .80), .5, emit=lamp), K.material('panini_strip', (1., .90, .70), .5, emit=low)
    parts = shell('', -2.4, wall_x, -2.2, 1.9, h, g, wall, floor, 1.2, wall)
    top = K.box('stone', (0, -2.1, -.034), (wall_x-.0002, .760, 0), stone, .008, 3)
    K.cut(top, K.extrude('hole', K.rounded_rect((.130, -1.230), (.470, -.620), .05, 6), -.1, .1, stone))
    K.box_uv(top, .60)
    parts.append(top)
    outer, inner = K.rounded_rect((.122, -1.238), (.478, -.612), .05, 6), K.rounded_rect((.134, -1.226), (.466, -.624), .048, 6)
    small = K.rounded_rect((.150, -1.210), (.450, -.640), .045, 6)
    parts.append(K.loft('sink', [[(x, y, -.200) for x, y in outer], [(x, y, -.0342) for x, y in outer],
                                 [(x, y, -.0342) for x, y in inner], [(x, y, -.170) for x, y in inner],
                                 [(x, y, -.186) for x, y in small]], steel))
    splash = K.box('splash', (wall_x-.022, -2.1, .0002), (wall_x-.0002, .760, .100), stone, .002, 1)
    K.box_uv(splash, .60)
    parts.append(splash)
    f = .030
    parts += [K.box('carcass', (f+.0202, -2.1, g+.10), (wall_x-.001, .755, -.215), maple),
              K.box('rail_a', (f, -2.1, -.0342-.050), (f+.020, .755, -.0344), maple),
              K.box('plinth', (f+.07, -2.1, g+.0002), (f+.09, .755, g+.0998), dark),
              K.box('washer_front', (f-.012, -.400, g+.12), (f+.0200, .200, -.0860), dark, .004, 2)]
    pull = K.smooth([(f-.0125, -.370, -.150), (f-.040, -.330, -.150), (f-.062, -.200, -.150), (f-.068, -.100, -.150),
                     (f-.062, 0, -.150), (f-.040, .130, -.150), (f-.0125, .170, -.150)], 4)
    parts.append(K.sweep('washer_pull', pull, K.circle(.011, 12), steel, (0, 0, 1)))
    for i, (y0, y1) in enumerate(((.206, .750), (-1.02, -.406), (-1.64, -1.026))):
        parts += [K.box(f'drawer_{i}', (f-.002, y0+.003, -.245), (f+.0200, y1-.003, -.088), maple, .003, 2),
                  K.box(f'door_{i}', (f-.002, y0+.003, g+.115), (f+.0200, y1-.003, -.251), maple, .003, 2)]
        m = (y0+y1)/2
        parts.append(K.sweep(f'pull_{i}', K.smooth([(f-.0025, m-.05, -.165), (f-.024, m-.035, -.165), (f-.028, m, -.165),
                (f-.024, m+.035, -.165), (f-.0025, m+.05, -.165)], 4), K.circle(.005, 10), steel, (0, 0, 1)))
    # over the counter
    u = .455
    parts += [K.box('wall_cupboard', (wall_x-.330, -.230, u), (wall_x-.0002, 1.30, h-.0002), maple, .003, 1),
              K.box('wall_cupboard_b', (wall_x-.330, -2.1, u), (wall_x-.0002, -1.62, h-.0002), maple, .003, 1)]
    parts += [K.box(f'wall_door_{i}', (wall_x-.3505, y+.004, u+.006), (wall_x-.3303, y+.374, h-.010), maple, .004,
                    2) for i, y in enumerate((-.230, .150, .530, .910))]
    parts += [K.box('strip', (wall_x-.120, .000, u-.028), (wall_x-.060, .470, u-.0004), strip, .003, 1),
              K.box('outlet', (wall_x-.0062, .055, .165), (wall_x-.0002, .125, .280), white, .002, 1),
              K.box('plug', (wall_x-.036, .072, .180), (wall_x-.0064, .108, .214), dark, .004, 2)]
    w0, w1, z0, z1 = -1.56, -.300, .150, 1.10
    parts += [K.box('pane', (wall_x-.010, w0+.04, z0+.04), (wall_x-.0002, w1-.04, z1-.04), night),
              K.box('sill', (wall_x-.050, w0-.02, z0-.022), (wall_x-.0002, w1+.02, z0), white, .003, 1)]
    parts += [K.box(f'sash_{i}', lo, hi, white, .003, 1) for i, (lo, hi) in enumerate((((wall_x-.026, w0, z0+.0002), (wall_x-.0002, w0+.0398, z1)),
            ((wall_x-.026, w1-.0398, z0+.0002), (wall_x-.0002, w1, z1)),
            ((wall_x-.026, w0+.04, z0+.0002), (wall_x-.0002, w1-.04, z0+.0398)),
                                                                             ((wall_x-.026, w0+.04, z1-.0398), (wall_x-.0002, w1-.04, z1)),
                                                                             ((wall_x-.030, (w0+w1)/2-.03, z0+.04), (wall_x-.0102, (w0+w1)/2+.03, z1-.04))))]
    # what stands on the counter, all fixed
    board = K.box('board', (0, -.012, 0), (.560, .012, .330), wood, .004, 2)
    K.fit_uv(board, (0, 0), (.56, .33), (0, 2))
    parts.append(K.move(board, (.110, .530, .004), (-9, 0, 0)))
    wire = [K.sweep(f'wire_{i}', K.smooth([(x, .470, .004), (x, .500, .004), (x, .5120, .016), (x, .5080, .085)], 4),
                    K.circle(.0022, 8), dark, (1, 0, 0)) for i, x in enumerate((.24, .52))]
    parts += wire+[K.box('fridge', (-.12, .860, g+.0002), (.66, 1.70, h-.05), K.material('panini_fridge', (.075, .075, .080), .3, .5), .01, 2),
                   K.box('fridge_gap', (-.1225, 1.27, g+.05), (-.1202, 1.282, h-.09), dark)]
    parts.append(K.sweep('fridge_pull',
                         [(-.1205, 1.225, -.30), (-.160, 1.225, -.29), (-.165, 1.225, -.27), (-.165, 1.225, .77), (-.160, 1.225, .79), (-.1205, 1.225, .80)],
                         K.circle(.010, 12), steel, (0, 1, 0)))
    parts.append(K.revolve('tap_foot', [(0, .0004), (.027, .0004), (.027, .010), (.018, .016), (.015, .060), (0, .060)], steel, 28))
    K.move(parts[-1],
            (.560, -.930, 0))
    parts.append(K.sweep('tap', K.smooth([(.560, -.930, .058), (.560, -.930, .250), (.545, -.930, .310),
            (.500, -.930, .345), (.450, -.930, .330), (.425, -.930, .270),
            (.420, -.930, .200)], 5), K.circle(.0125, 16), steel, (0, 1, 0)))
    clear, black = K.material('panini_bottle', (.70, .72, .74), .35), K.material('panini_bottle_black', (.018, .018, .020), .35)
    lab = K.material('panini_label', (.72, .20, .06), .5)

    def sport(name, x, y, r, high, body, tag=None):
        out = [K.move(K.revolve(name, [(0, .0004), (r-.003, .0004), (r, .004), (r, high*.42), (r*.90, high*.52),
                                       (r*.90, high*.60), (r, high*.68), (r, high*.80), (r*.7, high*.80),
                                       (0, high*.80)], body, 32), (x, y, 0)),
               K.move(K.revolve(f'{name}_cap',
                                [(0, high*.8002), (r*1.02, high*.8002), (r*1.02, high*.89), (r*.45, high*.93), (r*.32, high), (0, high)],
                                black, 28), (x, y, 0))]
        if tag:
            out.append(K.move(K.revolve(f'{name}_tag', [(r-.002, high*.14), (r+.0006, high*.14), (r+.0006, high*.36), (r-.002, high*.36)], tag, 32),
                              (x, y, 0)))
        return out
    parts += sport('sport_a', .585, -.400, .036, .245, clear, lab)+sport('sport_b', .500, -.440, .036, .215, clear,
                   lab)+sport('sport_c', .455, -.520, .034, .200, black)+sport('sport_d', .580, -.530, .036, .220, clear)
    parts += sport('soap', .560, -.720, .034, .190, clear, K.material('panini_soap', (.80, .80, .82), .5))
    # a frying strainer of wire, drawn as a thin steel bowl with its long handle
    bowl = K.revolve('strainer', [(0, .0010), (.018, .0014), (.038, .0060), (.046, .0140), (.0475, .0140), (.039, .0046), (.019, .0002), (0, 0)], steel, 36)
    parts += [K.move(bowl, (.430, -.385, 0)),
              K.move(K.box('strainer_grip', (-.200, -.0065, .004), (-.040, .0065, .013), steel, .002, 2), (.260, -.345, 0), (0, 0, -13)),
              K.move(K.box('strainer_neck', (-.045, -.0030, .008), (.090, .0030, .012), steel, .001, 1), (.303, -.355, .002), (0, 0, -13))]
    glass = K.material('panini_glass', (.92, .94, .94), .05, clear=.95)
    parts.append(K.move(K.revolve('wine_glass', [(0, .0004), (.022, .0004), (.034, .010), (.041, .040), (.038, .080),
            (.031, .108), (.0295, .108), (.0365, .080), (.0392, .040), (.0325, .012), (.021, .0040),
            (0, .0040)], glass, 40), (.268, -.500, 0)))
    parts += [K.move(K.revolve('towel_roll', [(.020, .012), (.058, .012), (.058, .280), (.020, .280)], K.material('panini_towel', (.82, .80, .76), .9), 36),
                     (.560, -1.33, 0)), K.box('machine', (.36, -1.95, .0004), (.66, -1.70, .34), black, .01,
                     2), K.box('rack', (.10, -1.62, .0004), (.46, -1.28, .010), black, .002, 1)]
    parts += [K.box(f'lamp_{i}', (x-.15, y-.15, h-.02), (x+.15, y+.15, h-.0004), light, .01,
                    2) for i, (x, y) in enumerate(((-.55, .30), (-.55, -1.1), (-1.7, -.2)))]
    return K.cut_up(parts)


# Lab at KAIST (CLVR), 30 May 2023: a black office table, a tall spray can with a loose frosted cap.
def _can_label(path):
    """Print of the can, seen from outside: left to right all round (207 mm), 150 mm high, 5 px per mm."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1035, 750
    im = Image.new('RGB', (w, h), (232, 234, 238))
    d, blue, ink = ImageDraw.Draw(im), (52, 30, 140), (40, 42, 52)
    font = lambda s: ImageFont.load_default(s)
    d.rectangle((0, 0, 9, h), fill=ink)
    d.rectangle((24, 120, 330, 320), fill=blue)
    d.text((180, 215), 'AIR', fill=(236, 238, 242), font=font(110), anchor='mm')
    d.text((180, 370), 'DUSTER', fill=ink, font=font(56), anchor='mm')
    d.polygon(((70, 430), (300, 420), (320, 600), (180, 640)), fill=(30, 34, 52))
    d.rectangle((345, 0, 352, h), fill=ink)
    d.text((560, 50), 'SPRAY 450 ml', fill=ink, font=font(34), anchor='mm')
    for y in (110, 140, 170, 230):
        d.rectangle((430, y, 860, y+9), fill=blue)
    for y in range(300, 640, 24):
        d.line((430, y, 430+300+(y*37) % 130, y), fill=(150, 152, 165), width=4)
    d.rectangle((900, 560, 990, 680), fill=ink)
    im.save(path)
    return path


@K.model
def tall_spray_can(r=.0325):
    """Tall white tin can with a blue print, its silver dome with the valve; z = 0 is the table. The seam stands .165 high, the valve .190."""
    tin, silver = K.material('panini_can_white', (.86, .87, .89), .3), K.material('panini_can_silver', (.70, .71, .72), .28, .85)
    white = K.material('panini_valve', (.88, .88, .87), .45)
    line = [(0, .0030), (r-.006, .0020), (r-.0035, 0), (r-.0010, .0004),
            (r, .0024)]+[(r, z) for z in np.linspace(.006, .158, 20)]+[(r-.0008, .1605), (r-.0010, .1620), (r+.0002, .1630),
            (r+.0004, .1648), (r-.0010, .1660), (r-.0026, .1655)]
    dome = [(.0275, .1690), (.0235, .1735), (.0190, .1775), (.0160, .1795), (.0156, .1810), (.0163, .1830), (.0158, .1846),
            (.0142, .1848), (.0134, .1825), (.0070, .1815), (0, .1815)]
    can = K.revolve('can', line+dome, tin, 64)
    K.paint(can, silver, lambda c, n: c.z > .1612 or c.z < .0035)
    skin = K.revolve('print', [(r+.0001, .006), (r+.0003, .0061), (r+.0003, .1559), (r+.0001, .156)],
                     K.material('panini_can_print', rough=.35, image=_can_label(K.TEX/'panini_can.png')), 64)
    uv = (skin.data.uv_layers.get('UVMap') or skin.data.uv_layers.new(name='UVMap')).data
    for f in skin.data.polygons:
        a = [(np.arctan2(skin.data.vertices[skin.data.loops[li].vertex_index].co.y,
                         skin.data.vertices[skin.data.loops[li].vertex_index].co.x)/(2*pi)) % 1 for li in f.loop_indices]
        if max(a)-min(a) > .5:
            a = [q+1 if q < .5 else q for q in a]
        for li, q in zip(f.loop_indices, a):
            uv[li].uv = q, (skin.data.vertices[skin.data.loops[li].vertex_index].co.z-.006)/.150
    K.join(can, skin)
    K.join(can, K.revolve('valve', [(0, .1816), (.0028, .1816), (.0028, .1900), (.0018, .1904), (0, .1904)], white, 20))
    can.name = 'can'
    return [can]


@K.model
def frosted_cap(r=.0325, top=.0298, high=.0550, wall=.0012, tube=.0170):
    """Hollow cap of milky plastic, open below (z = 0 is its rim): a little narrower on top, a round tube inside that ends `tube` over the rim. Rings of points every 4 mm, for the jaws."""
    milk = K.material('panini_milk', (.93, .95, .96), .4, clear=.45)
    zs = np.linspace(.0020, high-.0045, 13)
    out = lambda z: r+(top-r)*z/high
    line = [(r-wall+.0002, 0), (r-.0002, 0), (r, .0008)]+[(out(z), z) for z in zs]+[(top-.0010, high-.0018), (top-.0035, high), (0, high)]
    inner = [(0, high-wall)]+[(.0165, z) for z in np.linspace(high-wall, tube+.0006, 9)]+[(.0168, tube),
            (.0175, tube)]+[(.0178, z) for z in np.linspace(tube+.0006, high-wall, 9)]
    ins = [(top-.0040, high-wall), (top-wall-.0008, high-.0040)]+[(out(z)-wall, z) for z in zs[::-1]]
    cap = K.revolve('cap', line+inner+ins, milk, 72)
    return [cap]


@K.model
def panini_black_table(top=.025, ground=-.74):
    """Black office table with round corners, its top at z = 0, in the arm's frame; the edge towards the arm runs a little askew."""
    lack, leg = K.material('panini_table_black', (.060, .062, .068), .5), K.material('panini_leg_black', (.03, .03, .032), .4)
    corners, ring = ((.262, -.555), (.948, -.575), (.944, .800), (.142, .790)), []
    for i, p in enumerate(corners):
        p, a, b = np.array(p), np.array(corners[i-1]), np.array(corners[(i+1) % 4])
        a, b = (a-p)/np.linalg.norm(a-p), (b-p)/np.linalg.norm(b-p)
        ring += [tuple(p+.05*(a*(1-t)**2+b*t**2)) for t in np.linspace(0, 1, 9)]
    parts = [K.extrude('table_top', ring, -top, 0, lack, .002, 2)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, ground+.0002), (x+.025, y+.025, -top-.0002), leg, .003,
                    1) for i, (x, y) in enumerate(((.33, -.47), (.88, -.49), (.88, .70), (.24, .70)))]
    return K.cut_up(parts)


@K.model
def kaist_lab(ground=-.785, h=1.9, light=8.):
    """The room round the black table, only roughly: pale wooden floor, white walls with a grey sill and dark windows on the right, a green curtain far left, a long wooden desk with cartons, black chairs. Arm's frame."""
    from models.kitchen_robot_stand import _oak_floor
    g = ground
    white, grey = K.material('panini_lab_white', (.80, .80, .79), .85), K.material('panini_lab_grey', (.44, .45, .46), .7)
    green = K.material('panini_curtain', (.02, .34, .12), .85)
    wood, box = K.material('panini_desk', (.70, .55, .36), .5), K.material('panini_carton', (.58, .40, .24), .8)
    black = K.material('panini_chair', (.05, .05, .055), .6)
    mesh_, pane = K.material('panini_mesh', (.58, .62, .62), .7), K.material('panini_pane', (.16, .19, .21), .15)
    lamp = K.material('panini_lab_lamp', (1., .99, .96), .5, emit=light)
    x0, x1, y0, y1 = -1.5, 3.1, -1.75, 2.3
    parts = shell('', x0, x1, y0, y1, h, g, white, K.material('panini_lab_floor', rough=.45, image=_oak_floor(K.TEX/'oak.jpg')), 1.1, white)
    folds = [(1.55+.035*sin(9*t)+.10*t, 1.05+t) for t in np.linspace(0, 1.2, 40)]
    parts.append(K.extrude('curtain', folds+[(x+.012, y) for x, y in folds[::-1]], g+.02, 1.55, green))
    parts += [K.box('desk', (1.95, -.55, -.055), (2.75, 1.05, -.015), wood, .003, 1)]+[K.box(f'desk_leg_{i}',
                    (x, y, g+.0002), (x+.05, y+.05, -.0552),
                    black) for i, (x, y) in enumerate(((1.98, -.52), (2.67, -.52), (1.98, .97), (2.67, .97)))]
    parts += [K.box('carton_0', (1.55, .95, g+.0004), (2.05, 1.50, -.02), box, .004, 1),
              K.box('carton_1', (2.15, .55, -.0148), (2.50, .95, .22), K.material('panini_green_box', (.16, .50, .12), .6), .004, 1),
              K.box('carton_2', (2.2, -.35, -.0148), (2.5, .05, .12), box, .004, 1),
              K.box('screen', (2.60, .05, .05), (2.64, .50, .36), black, .004, 1),
              K.box('sill', (1.1, y0+.0002, g+.0002), (x1-.0002, y0+.30, -.02), grey, .004, 1),
              K.box('window', (1.2, y0+.0004, .16), (2.9, y0+.03, 1.2), pane, .004, 1),
              K.box('drawers', (2.05, -1.35, g+.0004), (2.55, -.85, -.13), white, .006, 1),
              K.box('drawers_low', (2.0498, -1.30, g+.32), (2.0499, -.90, g+.34), black)]
    parts += [K.box('back', (1.20, -.14, -.30), (1.235, .52, .14), mesh_, .016, 3),
              K.box('seat', (1.24, -.16, -.36), (1.66, .54, -.31), mesh_, .02, 2),
              K.box('back_2', (1.35, -.98, -.20), (1.41, -.56, .20), black, .02, 3),
              K.box('seat_2', (1.42, -1.0, -.34), (1.80, -.54, -.27), black, .02, 2)]
    for i, (x, y) in enumerate(((1.45, .19), (1.62, -.77))):
        parts += [K.move(K.revolve(f'post_{i}', [(0, g+.05), (.22, g+.05), (.22, g+.08), (.025, g+.10), (.025, -.3602), (0, -.3602)], black, 20), (x, y, 0))]
    parts += [K.box(f'lamp_{i}', (x-.35, y-.10, h-.03), (x+.35, y+.10, h-.0004), lamp, .008,
                    1) for i, (x, y) in enumerate(((-.3, -.9), (-.3, .9), (1.4, -.9), (1.4, .9)))]
    return K.cut_up(parts)
