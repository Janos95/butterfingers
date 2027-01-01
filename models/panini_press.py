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


# The laundry from dark_sink.py once more, at 17:18 of the same day: the timer of the left machine turns, a white bag lies before it.
DIAL = dict(y=.116, w=.092, pointer=-19., r=.0330, disc=.0135, top=.0400)


def _dial_print(path, w=960, h=900):
    """Print round the timer, 160 x 150 mm, 6 px per mm, seen from before it."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (w, h), (176, 173, 160))
    d, ink = ImageDraw.Draw(im), (62, 64, 68)
    font = lambda s: ImageFont.load_default(s)
    cx, cy = w/2, h-6e3*.080
    blue, green, teal, grey = (44, 58, 104), (52, 88, 74), (30, 74, 92), (116, 118, 120)
    for a, b, c in ((-14, -4, grey), (4, 20, blue), (22, 30, blue), (32, 42, blue), (50, 58, blue), (84, 104, green),
                    (106, 113, green), (115, 122, green), (133, 145, green),
                    (174, 208, teal), (210, 216, teal), (218, 222, teal), (228, 236, teal), (252, 276, grey),
                    (278, 284, grey), (286, 290, grey), (300, 324, grey)):
        d.arc((cx-258, cy-258, cx+258, cy+258), a-90, b-90, fill=c, width=40)
    for a, t, r, s in ((-10, 'OFF', 285, 17), (12, 'HEAVY 15', 300, 17), (27, 'NORMAL 9', 308, 17),
                       (38, 'LIGHT 6', 300, 17), (54, 'EXTRA RINSE', 320, 15), (66, 'OFF', 280, 15),
                       (94, '9 NORMAL', 315, 17), (110, '6 LIGHT', 308, 17), (119, 'RINSE', 300, 15),
                       (139, 'EXTRA RINSE', 318, 15),
                       (160, 'OFF', 280, 15), (190, 'NORMAL 9', 285, 17), (213, 'RINSE', 290, 15),
                       (232, 'EXTRA RINSE', 318, 15), (243, 'OFF', 284, 15), (281, 'RINSE', 300, 15), (292, 'OFF', 284, 15),
                       (330, 'OFF', 284, 15)):
        b = radians(a)
        d.text((cx+r*sin(b), cy-r*cos(b)), t, fill=ink, font=font(s), anchor='mm')
    for x, y, t in ((cx-20, cy-330, 'DOUBLE WASH'), (cx+300, cy-215, 'REGULAR'), (cx+385, cy+90, 'PERMANENT'),
                    (cx+385, cy+122, 'PRESS/KNITS'), (cx-150, cy+330, 'DELICATE'), (cx-385, cy+15, 'QUICK WASH'),
                    (cx-290, cy-190, 'SOAK')):
        d.text((x, y), t, fill=ink, font=font(28), anchor='mm')
    im.save(path)
    return path


def _dial(name, pointer):
    """The timer's knob on z = 0: a dish in a bevelled ring and across it a tall blade, a white leaf on top, its flanks blue and running out to a diamond at the foot."""
    white, blue = K.material('panini_knob', (.80, .81, .80), .28), K.material('panini_flank', (.13, .19, .33), .45)
    seam = K.material('panini_groove', (.30, .30, .29), .6)
    r, disc, top = DIAL['r'], DIAL['disc'], DIAL['top']
    d = K.revolve(name, [(0, .0004), (r+.0012, .0004), (r+.0012, .0030), (r, .0050), (r-.0022, .0136), (r-.0035, .0146),
                         (r-.0056, .0146), (r-.0060, .0138), (r-.0066, .0138), (r-.0070, .0146), (.010, disc-.0008),
                         (0, disc-.0008)], white, 64)
    K.paint(d, seam, lambda c, n: r-.0067 < c.xy.length < r-.0059 and c.z > .0125)
    a, b, wide = -.0175, .0275, .0098
    ts = (a+b)/2-(b-a)/2*np.cos(np.linspace(0, np.pi, 22))
    leaf = lambda t: wide*np.sqrt(max(0., 1-((t-(a+b)/2)/((b-a)/2))**2))
    foot = lambda t: .0172*max(0., 1-abs(t-.001)/(.0265 if t > .001 else .0185))
    rows = []
    for z, k, s in ((disc-.0014, 1., .985), (.018, .78, .99), (.024, .47, .995), (.030, .20, 1.), (.0350, .03, 1.),
                    (.0385, 0., 1.), (.0396, 0., .975), (top, 0., .93)):
        side = [(t*s, max(.0006, ((1-k)*leaf(t)+k*max(leaf(t)*.9, foot(t)))*(s if k == 0 else 1.))) for t in ts]
        rows.append([(t, w, z) for t, w in side]+[(t, -w, z) for t, w in side[::-1]])
    fin = K.loft('blade', rows, white)
    K.paint(fin, blue, lambda c, n: c.z < .0345 and n.z < .75)
    K.join(d, fin)
    d.name = name
    return K.move(d, rot=(0, 0, pointer))


@K.model
def panini_laundry(ground=-.93):
    """machines whose left machine's timer turns: joint `washer_dial` about the panel's normal, 0 where it stands in the recording, plus = to the left (counterclockwise for somebody before it)."""
    from models.dark_sink import LEFT, machines
    parts, joints = machines(ground)
    parts = [p for p in parts if p.name.split('.')[0] != 'timer']
    out, up, turn = np.array([-cos(radians(LEFT)), 0, sin(radians(LEFT))]), np.array([sin(radians(LEFT)), 0, cos(radians(LEFT))]), (0, -(90-LEFT), 0)
    y, w = DIAL['y'], DIAL['w']
    label = K.box('dial_print', (w-.080, y-.080, 0), (w+.070-.0002, y+.080, .0004), K.material('panini_dial_print', rough=.4, image=_dial_print(K.TEX/'panini_dial.png')))
    K.fit_uv(label, (w-.080, y-.080), (w+.070, y+.080), (0, 1))
    uv = label.data.uv_layers['UVMap'].data
    for f in label.data.polygons:
        for li in f.loop_indices:
            p = label.data.vertices[label.data.loops[li].vertex_index].co
            uv[li].uv = 1-(p.y-y+.080)/.160, (p.x-w+.080)/.150
    parts.append(K.move(label, tuple(out*.0009+np.array([0, 0, .0014])), turn))
    k = K.move(_dial('washer_dial', DIAL['pointer']), rot=turn)
    joints['washer_dial'] = K.hinged(k, tuple(float(q) for q in np.array([0, y, .0014])+up*w+out*.0014), (radians(-170), radians(170)), 0., tuple(float(q) for q in out))
    return parts+[k], joints


BAG = ((-.062, .401), (-.110, .383), (-.140, .362), (-.190, .310), (-.238, .243), (-.258, .167), (-.255, .098),
       (-.205, .078), (-.155, .066), (-.080, .050), (-.028, .040), (-.022, .070), (-.020, .140), (-.022, .230),
       (-.030, .330))


@K.model
def white_bag(high=.092):
    """A thin white laundry bag as it lies crumpled between the lid and the foot of the panel, in the machines' axes with the lid at z = 0. Fixed."""
    white = K.material('panini_bag', (.90, .91, .94), .9)
    p = np.array(BAG)
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[p, p[:1]], axis=0), axis=1))]
    n, m = 84, 15
    s = np.linspace(0, at[-1], n, endpoint=False)
    ring = np.stack([np.interp(s, at, np.r_[p[:, k], p[:1, k]]) for k in (0, 1)], 1)
    top = np.array([-.150, .200])
    r = np.random.default_rng(12)
    ph = r.uniform(0, 6.28, 8)
    rows = []
    for j in range(m):
        k = 1-j/(m-1+.4)
        u = 1-k
        row = []
        for i, q in enumerate(ring):
            a = 2*pi*i/n
            x, y = top+(q-top)*k
            low = .25+.75*min(1., max(0., (y-.075)/.10))   # a flat flap towards the dryer
            z = high*(1-(1-u)**2.6)*low*(.78+.16*sin(3*a+ph[0]+3*u)+.11*sin(5*a+ph[1]+7*u))+.007*sin(9*a+ph[2]+4*u)*sin(pi*u)*low+.0030
            if x > -.045:
                z = min(z, .055)
            row.append((x, y, .0004 if j == 0 else z))
        rows.append(row)
    return K.cut_up([K.loft('white_bag', rows, white)])


@K.model
def toy_counter():
    """What lies on the toy kitchen of playroom_kitchen in the recording 09h-53m-05s, fixed, in the kitchen's axes (x into it, y to its left, z = 0 the table): a red and a yellow cup on their sides by the sink,
    a cream bowl with a teal band on the left burner with a green and an orange toy fruit in it, a white cloth on the fridge."""
    from models.toy_kitchen import toy_tumbler
    cream, teal, white = K.material('panini_cream', (.84, .82, .74), .4), K.material('panini_teal', (.04, .42, .42), .4), K.material('panini_cloth', (.80, .80, .78), .9)
    parts = []
    for rgb, at, rot in (((.80, .13, .03), (.110, -.052, .5192), (0, 58, 160)), ((.80, .70, .05), (.105, -.190, .5150), (0, 82, -75))):
        for k in toy_tumbler(rgb=rgb):
            parts.append(K.move(K.move(k, (0, 0, -.045)), at, rot))
    bowl = K.revolve('cream_bowl', [(0, 0), (.066, 0), (.078, .012), (.082, .036), (.084, .068), (.084, .078), (.080, .078), (.079, .040), (.066, .010), (0, .008)], cream, 64)
    K.paint(bowl, teal, lambda c, n: .054 < c.z < .072 and c.xy.length > .0815)
    parts.append(K.move(bowl, (.135, -.318, .4890)))
    for name, rgb, at, r in (('green_ball', (.10, .72, .30), (.128, -.300, .5640), .038), ('orange_ball', (.92, .45, .06), (.120, -.345, .5480), .034)):
        parts.append(K.move(K.revolve(name, [(0, -r)]+[(r*cos(a), r*sin(a)) for a in np.linspace(-pi/2, pi/2, 17)[1:-1]]+[(0, r)], K.material(f'panini_{name}', rgb, .5), 32), at))
    from models.window_table import _crumple
    parts.append(K.move(_crumple('cloth', 0, 0, .080, .100, .060, white, 4), (.120, .120, .8492)))
    return parts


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


@K.model
def square_shaker(half=.0222, high=.1105, neck=.0184):
    """Square clear jar for spices, almost empty, with a grey sifter in its neck and a paper label on one side (-y); drawn as pale solid glass. Mesh points every 4 to 5 mm."""
    glass, grey = K.material('panini_shaker_glass', (.36, .33, .27), .12), K.material('panini_sifter', (.66, .66, .62), .5)
    paper, ink, hole = K.material('spice_label', (.86, .86, .82), .6), K.material('spice_print', (.17, .20, .17), .6), K.material('spice_hole', (.10, .09, .08), .8)
    base = np.array(K.subdivide(K.rounded_rect((-half, -half), (half, half), .0055, 4), .0044))
    ang = np.arctan2(base[:, 1], base[:, 0])
    sq = lambda s, z: [(x*s, y*s, z) for x, y in base]
    ci = lambda q, z, k=1.: [((1-k)*x+k*q*cos(a), (1-k)*y+k*q*sin(a), z) for (x, y), a in zip(base, ang)]
    body = high-.0260
    loops = [sq(.5, .0006), sq(.90, 0), sq(.965, .0008)]+[sq(1, z) for z in np.linspace(.0035, body, 19)]+[ci(neck+.0035, body+.0040, .45), ci(neck+.0008, body+.0068, .85), ci(neck, body+.0085)]
    loops += [ci(neck, z) for z in np.linspace(body+.0120, high-.0032, 4)]+[ci(neck-.0012, high-.0012), ci(neck-.0024, high-.0004), ci(neck*.5, high-.0002), ci(.0010, high-.0002)]
    jar = K.loft('square_shaker', loops, glass)
    K.paint(jar, grey, lambda c, n: c.z > body+.0105)
    K.paint(jar, paper, lambda c, n: n.y < -.9 and abs(c.x) < .0165 and .012 < c.z < body-.012)
    K.paint(jar, ink, lambda c, n: n.y < -.9 and abs(c.x) < .0120 and .036 < c.z < .046)
    for q, k in ((0, 1), (.0060, 5), (.0115, 9)):
        for i in range(k):
            K.join(jar, K.move(K.revolve('hole', [(0, high-.0004), (.0012, high-.0004), (.0012, high+.0001), (0, high+.0001)], hole, 8), (q*cos(2*pi*i/k), q*sin(2*pi*i/k), 0)))
    return [jar]


@K.model
def shaker_cap(r=.0220, high=.0125, inside=.0206, deep=.0105):
    """White painted metal cap, 44 mm, hollow: it goes over the neck of square_shaker with 2 mm of play, without a thread. Stands on z = 0 with its open side down, mesh points every 4 mm round its rim."""
    white = K.material('panini_cap_white', (.80, .80, .77), .33, .15)
    side = [(inside, .0004), (inside+.0006, 0), (r-.0006, 0), (r, .0008), (r, .0040), (r, .0075), (r, high-.0018), (r-.0006, high-.0006), (r-.0020, high)]
    return [K.revolve('shaker_cap', [(0, deep), (.010, deep), (inside-.0010, deep), (inside, deep-.0010), (inside, .0050)]+side+[(.012, high+.0002), (0, high+.0002)], white, 40)]


@K.model
def panini_dining():
    """dark_dining, the same table two days on: without the spoons and the jar that lay where this task's jar and cap stand, the straw hat farther back."""
    from models.play_kitchen import dark_dining
    parts = [p for p in dark_dining() if not p.name.startswith(('spoon', 'jar'))]
    for p in parts:
        if p.name.startswith('hat'):
            K.move(p, (.10, -.02, 0))
    return parts


def _maple(path, n=768):
    f, g = T._noise(n, n, (7, 170), 21), T._noise(n, n, (3, 40), 22)
    return T._save(path, T._mix((.68, .58, .41), (.80, .72, .55), np.clip(.55*f+.45*g, 0, 1)))


@K.model
def wood_maple_table(ground=-.72):
    """Dining table of light wood with a rounded pale edge and grey legs, its top at z = 0, in the arm's frame: the near corner at (.435, .391), the short end stands at a wall."""
    wood, edge, grey = K.material('panini_maple', rough=.35, image=_maple(K.TEX/'panini_maple.jpg')), K.material('panini_edge', (.74, .58, .38), .4), K.material('panini_leg_grey', (.25, .27, .30), .6)
    u, v = np.array([cos(radians(-3.8)), sin(radians(-3.8))]), np.array([-sin(radians(-3.8)), cos(radians(-3.8))])
    A, X, Y = np.array([.435, .391]), .770, 1.232                                      # x along the near edge, y back towards the wall
    at = lambda a, b: tuple(A+a*u-b*v)
    top = K.extrude('table_top', [at(*p) for p in K.rounded_rect((0, 0), (X, Y), .022, 6)][::-1], -.032, 0, wood, .010, 3)
    K.box_uv(top, 1.1)
    K.paint(top, edge, lambda c, n: n.z < .8)
    parts = [top]
    for i, (a, b) in enumerate(((.02, .02), (X-.08, .02), (.02, Y-.08), (X-.08, Y-.08))):
        parts.append(K.move(K.box(f'table_leg_{i}', (0, -.06, ground+.0002), (.06, 0, -.0322), grey, .004, 1), (*at(a, b), 0), (0, 0, -3.8)))
    for i, (a, b, s, d) in enumerate(((.082, .03, X-.164, .02), (.082, Y-.05, X-.164, .02), (.03, .082, .02, Y-.164), (X-.05, .082, .02, Y-.164))):
        parts.append(K.move(K.box(f'table_rail_{i}', (0, -d, -.105), (s, 0, -.0324), grey, .002, 1), (*at(a, b), 0), (0, 0, -3.8)))
    return K.cut_up(parts)


@K.model
def maple_room(ground=-.72, h=1.55, light=6.):
    """The flat round the maple table, z = 0 its top, the arm's frame: oak floor, white walls, a grey door with a notice, a kitchen with an oven, five chairs, a cloth bag, a desk; all fixed."""
    from models.kitchen_robot_stand import _oak_floor
    g = ground
    white, wood, dark = K.material('panini_flat_white', (.70, .71, .70), .85), K.material('panini_chair_wood', (.60, .40, .20), .45), K.material('panini_seat', (.045, .055, .055), .7)
    door, black, steel = K.material('panini_door', (.62, .66, .66), .5), K.material('panini_flat_black', (.03, .03, .032), .5), K.material('panini_flat_steel', (.42, .42, .42), .35, .7)
    unit, stone, lamp = K.material('panini_unit', (.60, .44, .26), .5), K.material('panini_stone', (.20, .21, .20), .4), K.material('panini_flat_lamp', (1., .97, .92), .5, emit=light)
    canvas, green, paper = K.material('panini_canvas', (.72, .69, .60), .9), K.material('panini_green', (.0, .22, .10), .8), K.material('panini_paper', (.86, .86, .84), .8)
    x0, x1, y0, y1 = -1.7, 3.25, -.955, 3.2
    parts = shell('', x0, x1, y0, y1, h, g, white, K.material('panini_flat_floor', rough=.45, image=_oak_floor(K.TEX/'oak.jpg')), 1.1, white)
    parts += [K.box('door', (x1-.03, -.85, g+.01), (x1-.0004, .02, 1.25), door, .004, 1), K.box('door_lock', (x1-.055, -.12, .45), (x1-.0304, -.05, .72), black, .006, 1), K.box('door_grip', (x1-.08, -.22, .36), (x1-.0304, -.06, .38), steel, .004, 1),
              K.box('door_notice', (x1-.0312, -.62, .60), (x1-.0302, -.40, .95), paper)]
    # The kitchen on the left: a stack of drawers, the oven, more units.
    parts += [K.box('unit_drawers', (2.60, .42, g+.08), (x1-.0004, .74, .15), unit, .003, 1), K.box('unit_top', (2.58, .41, .1504), (x1-.0004, .75, .19), stone, .003, 1), K.box('oven', (2.60, .75, g+.02), (x1-.0004, 1.50, .16), steel, .006, 1),
              K.box('oven_window', (2.5985, .84, -.38), (2.5998, 1.41, -.05), black), K.box('oven_grip', (2.555, .82, .015), (2.575, 1.43, .035), steel, .004, 1), K.box('oven_top', (2.58, .752, .1604), (x1-.0004, 1.498, .185), black, .003, 1),
              K.box('unit_left', (2.60, 1.51, g+.08), (x1-.0004, 3.1, .15), unit, .003, 1), K.box('unit_left_top', (2.58, 1.505, .1504), (x1-.0004, 3.1, .19), stone, .003, 1), K.box('unit_upper', (2.9, 1.6, .62), (x1-.0004, 3.1, 1.35), unit, .003, 1),
              K.box('oven_towel', (2.548, .86, -.36), (2.5546, 1.02, .045), K.material('panini_pale_yellow', (.80, .78, .42), .9), .002, 1)]
    parts += [K.box(f'unit_grip_{i}', (2.575, .48, z), (2.5996, .68, z+.012), steel, .003, 1) for i, z in enumerate((-.25, -.02, .09))]
    parts += [K.box('rack', (2.72, .06, g+.33), (3.12, .38, g+.35), unit, .003, 1), K.box('rack_low', (2.72, .06, g+.12), (3.12, .38, g+.14), unit, .003, 1)]
    parts += [K.box(f'rack_leg_{i}', (x, y, g+.0002), (x+.03, y+.03, g+.3298), unit) for i, (x, y) in enumerate(((2.68, .06), (2.68, .35), (3.13, .06), (3.13, .35)))]
    parts += [_heap_at('shoes', 2.92, .22, .15, .12, .12, K.material('panini_shoes', (.30, .32, .36), .8), 5, g+.3502), _heap_at('shoes_floor', 2.75, -.10, .14, .10, .10, K.material('panini_shoes_grey', (.40, .41, .42), .8), 6, g)]
    post = K.sweep('coat_stand', [(2.75, -.80, g+.0002), (2.75, -.80, 1.35)], K.circle(.02, 10), K.material('panini_stand', (.06, .035, .03), .4), (1, 0, 0))
    for i, z in enumerate((-.05, .25, .5, .75, 1.0)):
        K.join(post, K.sweep('hook', [(2.75, -.80, z), (2.75-.07, -.80+(.13 if i % 2 else -.08), z+.10)], K.circle(.011, 8), K.material('panini_stand', (.06, .035, .03), .4), (1, 0, 0)))
    parts.append(post)
    # Chairs: turned so that +x is the back.
    for i, (x, y, turn, tall) in enumerate(((.755, .500, 84, .125), (1.225, .010, -6, .120), (1.205, -.470, -6, .120), (.385, -.450, 176, .075))):
        P = [K.box(f'chair_{i}_seat', (-.20, -.21, g+.42), (.17, .21, g+.45), dark, .008, 2), K.box(f'chair_{i}_frame', (-.195, -.205, g+.36), (.165, .205, g+.4198), wood, .004, 1)]
        P += [K.box(f'chair_{i}_leg_{j}', (a-.017, b-.017, g+.0002), (a+.017, b+.017, g+.3598), wood, .003, 1) for j, (a, b) in enumerate(((-.17, -.185), (-.17, .185), (.145, -.185), (.145, .185)))]
        bent = lambda b: .185+.045*(1-(b/.215)**2)
        rail = [(bent(b)-.011, b) for b in np.linspace(-.215, .215, 13)]
        P.append(K.extrude(f'chair_{i}_top', rail+[(a+.024, b) for a, b in rail[::-1]], tall-.075, tall, wood, .004, 1))
        P.append(K.extrude(f'chair_{i}_low', rail+[(a+.020, b) for a, b in rail[::-1]], g+.50, g+.53, wood))
        P += [K.box(f'chair_{i}_slat_{j}', (bent(b)-.006, b-.012, g+.5302), (bent(b)+.004, b+.012, tall-.0752), wood) for j, b in enumerate(np.linspace(-.14, .14, 5))]
        P += [K.box(f'chair_{i}_post_{j}', (bent(b)-.012, b-.016, g+.4502), (bent(b)+.012, b+.016, g+.4998), wood) for j, b in enumerate((-.195, .195))]
        P += [K.box(f'chair_{i}_side_{j}', (bent(b)-.012, b-.016, g+.5302), (bent(b)+.012, b+.016, tall-.0752), wood) for j, b in enumerate((-.195, .195))]
        parts += [K.move(p, (x, y, 0), (0, 0, turn)) for p in P]
    bag = K.loft('cloth_bag', [[(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), .03, 5)] for z, a, b in ((g+.4504, .125, .06), (g+.50, .135, .075), (-.10, .145, .08), (.055, .150, .085), (.057, .146, .081), (-.02, .13, .065))], canvas)
    K.paint(bag, green, lambda c, n: c.y > .05 and -.05 < c.x and -.22 < c.z < -.08)
    parts.append(K.move(bag, (.745, .560, 0), (0, 0, -6)))
    # Behind the arm's left: a small desk.
    parts += [K.box('desk', (-.50, .62, -.045), (.27, 1.30, -.015), wood, .004, 1), K.box('desk_side', (-.48, .64, g+.0002), (-.45, 1.28, -.0454), wood), K.box('desk_side_2', (.22, .64, g+.0002), (.25, 1.28, -.0454), wood),
              K.box('desk_box', (-.02, .70, -.0148), (.14, .80, .045), K.material('panini_blue_grey', (.12, .17, .26), .5), .004, 1), K.box('desk_screen', (-.36, .92, -.0148), (.05, .95, .20), paper, .003, 1),
              K.box('bin', (2.15, 1.75, g+.0002), (2.45, 2.05, -.25), steel, .03, 2)]
    parts += [K.box(f'lamp_{i}', (x-.30, y-.30, h-.03), (x+.30, y+.30, h-.0004), lamp, .008, 1) for i, (x, y) in enumerate(((.2, 1.1), (1.9, .5), (1.6, 2.2)))]
    return K.cut_up(parts)


def _heap_at(name, x, y, rx, ry, high, mat, seed, z=0.):
    from models.window_table import _crumple
    return K.move(_crumple(name, 0, 0, rx, ry, high, mat, seed), (x, y, z+.0002))


@K.model
def maple_things():
    """What lies on the maple table and is not touched, z = 0 the table, the arm's frame: a pale yellow towel, a white cap, a red panda of plush, a paper roll on a stand, a cereal box, a bag, a tub. Fixed."""
    from models.wall_tap import heap
    yellow, gold, cloth = K.material('panini_towel', (.86, .80, .40), .95), K.material('panini_towel_dark', (.78, .56, .06), .95), K.material('panini_white_cloth', (.84, .84, .80), .9)
    fur, belly, paper = K.material('panini_fur', (.42, .13, .035), .95), K.material('panini_belly', (.84, .80, .80), .9), K.material('panini_roll', (.88, .88, .87), .9)
    steel, box, bag = K.material('panini_roll_steel', (.6, .6, .6), .25, .8), K.material('panini_cereal', (.20, .03, .13), .5), K.material('panini_bag_grey', (.66, .70, .74), .35)
    towel = [(.597, .026), (.692, -.031), (.690, -.120), (.700, -.200), (.684, -.282), (.677, -.348), (.557, -.330), (.545, -.250), (.507, -.180), (.512, -.100), (.514, -.046)]
    fold = lambda x, y, s: .010*min(1, 6*s)+.012*min(1, 4*s)*(.5+.5*sin(38*x+17*y))+.006*min(1, 4*s)*sin(61*y-23*x)
    parts = [heap('towel', towel, yellow, fold), heap('towel_under', [(.700, -.105), (.735, -.150), (.738, -.250), (.722, -.340), (.7015, -.330), (.7105, -.200)], gold, lambda x, y, s: .006*min(1, 6*s))]
    crown = K.loft('cap_crown', [[(x, y, z) for x, y in K.oval(0, 0, a, b, b, 2., 40)] for z, a, b in ((.0006, .078, .086), (.018, .080, .088), (.046, .070, .078), (.066, .046, .052), (.074, .015, .018))], cloth)
    parts.append(K.move(crown, (1.060, -.100, 0), (0, 0, 20)))
    parts.append(K.extrude('cap_brim', [(.930, .058), (.958, .082), (.992, .080), (1.016, .045), (1.020, -.004), (.985, -.024), (.948, .000), (.932, .028)][::-1], .0012, .0052, cloth, .001, 1))
    body = K.loft('plush', [[(x, y, z) for x, y in K.oval(0, 0, a, b, b, 2.2, 36)] for z, a, b in ((.0006, .040, .056), (.012, .052, .070), (.028, .050, .068), (.042, .036, .050), (.049, .012, .016))], fur)
    K.paint(body, belly, lambda c, n: n.z > .35 and abs(c.x) < .034 and c.y < .030)
    parts.append(K.move(body, (.955, -.262, 0), (0, 0, 28)))
    parts.append(K.move(K.revolve('plush_ear', [(0, .0006), (.018, .0006), (.022, .012), (.012, .026), (0, .028)], fur, 20), (1.022, -.262, 0)))
    roll = K.revolve('roll', [(0, .010), (.062, .010), (.063, .012), (.063, .268), (.062, .270), (0, .270)], paper, 40)
    K.join(roll, K.revolve('roll_foot', [(0, .0004), (.082, .0004), (.082, .006), (.078, .0096), (0, .0096)], steel, 40))
    parts.append(K.move(roll, (.930, -.590, 0)))
    parts.append(K.move(K.box('cereal', (-.095, -.030, .0006), (.095, .030, .275), box, .002, 1), (.880, -.785, 0), (0, 0, -6)))
    sack = K.loft('snack_bag', [[(x, y, z) for x, y in K.oval(0, 0, a, b, b, 2.4, 32)] for z, a, b in ((.0006, .060, .028), (.020, .074, .040), (.075, .070, .034), (.130, .064, .016), (.150, .062, .004))], bag)
    parts.append(K.move(sack, (.755, -.735, 0), (0, 0, 8)))
    parts.append(K.move(K.revolve('tub', [(0, .0006), (.034, .0006), (.040, .070), (.043, .072), (.043, .077), (0, .078)], K.material('panini_tub', (.60, .68, .72), .4), 32), (.625, -.760, 0)))
    return parts


@K.model
def pill_bottle(high=.0915):
    """Brown-black bottle for tablets with a label, its neck without the cap; drawn full, the mouth is a black disc. Mesh points every 4 to 5 mm."""
    dark, label, black = K.material('panini_bottle', (.030, .017, .012), .15), K.material('panini_bottle_label', (.42, .34, .20), .6), K.material('panini_mouth', (.004, .004, .004), .9)
    side = [(.0205, 0), (.0222, .0014)]+[(.0226, z) for z in np.linspace(.0050, .0560, 12)]+[(.0215, .0610), (.0185, .0660), (.0164, .0700)]+[(.0160, z) for z in np.linspace(.0730, high-.0022, 5)]+[(.0155, high-.0008), (.0145, high)]
    ob = K.revolve('pill_bottle', [(0, .0008), (.010, .0008), (.017, .0004)]+side+[(.0070, high+.0001), (0, high+.0001)], dark, 40)
    K.paint(ob, label, lambda c, n: .012 < c.z < .050 and np.hypot(c.x, c.y) > .021)
    return [K.paint(ob, black, lambda c, n: c.z > high-.0002)]


@K.model
def brown_cap(r=.0195, high=.018, inside=.0180, deep=.0103):
    """Dark brown cap of pill_bottle, hollow, without a thread: it rests on the bottle's mouth some 5 mm higher than a cap that is screwed down, as in the video. Stands on z = 0 with its open side down."""
    brown = K.material('panini_cap_brown', (.13, .030, .036), .6)
    side = [(inside, .0005), (inside+.0006, 0), (r-.0006, 0), (r, .0008)]+[(r, z) for z in (.0045, .0085, .0125)]+[(r, high-.0016), (r-.0005, high-.0005), (r-.0016, high)]
    return [K.revolve('brown_cap', [(0, deep), (.009, deep), (inside-.0010, deep), (inside, deep-.0010), (inside, .0050)]+side+[(.010, high+.0001), (0, high+.0001)], brown, 40)]


@K.model
def flat_red_lid(r=.0215, high=.0070):
    """Flat red lid of a jar, printed white."""
    red, pale = K.material('panini_lid_red', (.62, .02, .03), .4), K.material('panini_lid_print', (.80, .60, .58), .5)
    ob = K.revolve('flat_red_lid', [(0, 0), (.010, 0), (r-.0008, 0), (r, .0008), (r, .0035), (r, high-.0012), (r-.0012, high), (.012, high), (0, high)], red, 40)
    return [K.paint(ob, pale, lambda c, n: n.z > .9 and abs(c.y) < .0035 and abs(c.x) < .0105)]


@K.model
def wipes(x=.066, y=.030, high=.020):
    """Small blue packet of wipes, a flat soft pillow with crimped ends, drawn stiff."""
    blue, pale = K.material('wipes', (.02, .12, .50), .35), K.material('panini_wipes_print', (.35, .62, .85), .4)
    row = lambda u: [(u*x, y*cos(a)*(1-.10*abs(u)**4), high/2+(high/2*(1-abs(u)**3.2)+.0008)*sin(a)) for a in np.linspace(0, 2*pi, 25)[:-1]]
    ob = K.loft('wipes', [row(u) for u in np.linspace(-1, 1, 25)], blue)
    return [K.paint(ob, pale, lambda c, n: n.z > .6 and abs(c.x) < .026 and abs(c.y) < .012)]
