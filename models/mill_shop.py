"""Series I vertical mill, Blue Ridge CC, wc7/9 at 555–590 s.

Fixed parts of the head and shop. Coordinates in mm from the spindle nose.
Dimensions away from the spindle inferred from the vise and quill. The
back of the drive and the right-hand side are mostly out of shot.
"""
from math import cos, sin, pi, radians

from models import kit as K
from mathutils import Vector
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def mm(x):
    return np.asarray(x) * .001


def print_stock(name, image, rough=.42, metal=.15):
    path = K.TEX / f'earbud_mill_{name}.png'
    image.save(path)
    return K.material(name, rough=rough, metal=metal, image=path)


def surface(name, rgb, rough, metal, rng, grain=False):
    """Pebbled paint or oily tool steel with fine directional grinding marks."""
    size = 384
    def noise(w, h):
        return np.array(Image.fromarray(rng.standard_normal((h, w)).astype('f')).resize((size, size)))
    wear = noise(8, 8)*3 + noise(32, 32)*2 + noise(size, size)*4
    if grain:
        wear += noise(6, size)*4 + noise(2, 60)*2
        # Irregular films and wiped patches across the ground table.
        if name == 'ways':
            oil = np.clip((noise(4, 6)+noise(31, 14)*.14-.85)*4, 0, 1)
            wear -= 22*oil
    pixels = np.array(rgb) + wear[:, :, None]
    im = Image.fromarray(pixels.clip(0, 255).astype('uint8'))
    d = ImageDraw.Draw(im)
    for _ in range(130 if grain else 50):
        x, y = rng.integers(size, size=2)
        dx = rng.integers(5, 90) if grain else rng.integers(1, 8)
        col = rng.choice([-1, 1])*rng.integers(10, 40)
        d.line((x, y, x+dx, y+rng.integers(-5, 6)), tuple(np.array(rgb)+col))
    return print_stock(name, im, rough, metal)


def label(kind):
    """Original plate artwork. Small type and readout values inferred."""
    ink, paper = '#191c1c', '#ebeae1'
    def start(w, h, colour):
        nonlocal im, d
        im = Image.new('RGB', (w, h), colour)
        d = ImageDraw.Draw(im)
    def text(x, y, s, size, colour=ink, anchor='mm', face='Sans-Bold'):
        font = ImageFont.truetype(f'Liberation{face}.ttf', size)
        d.text((x, y), s, font=font, fill=colour, anchor=anchor)
    im = d = None
    if kind == 'speed':
        start(520, 380, '#606767')
        d.rounded_rectangle((4, 4, 515, 375), 14, outline='#b2b7b3', width=6)
        d.rectangle((16, 16, 504, 98), ink)
        text(260, 56, 'S E R I E S   I', 62, paper)
        d.rectangle((16, 98, 504, 148), '#c0c4bd')
        text(260, 122, '2 HP     VARIABLE SPEED', 33)
        d.rounded_rectangle((67, 173, 453, 263), 8, fill='#212524', outline='#acafaa', width=5)
        for i in range(33):
            x = 84+11*i
            d.line((x, 184, x, 199 if i%4 else 209), paper, 3)
            if i%8 == 0:
                text(x+2, 231, str(6+6*(i//8)), 25, paper)
        d.polygon([(194, 260), (216, 260), (205, 188)], '#ea4d25')
        text(260, 294, 'SPINDLE     R.P.M.   × 100', 24, paper)
        text(260, 340, 'CHANGE  SPEED  ONLY  WHEN  RUNNING', 18, paper)
    elif kind == 'scale':
        start(104, 840, '#d3d2c9')
        for i in range(121):
            y = 24+6.6*i
            length = 41 if i%10 == 0 else 29 if i%5 == 0 else 16
            d.line((4, y, length, y), ink, 2)
            if not i%10:
                text(71, y, str(i//10), 28)
        d.line((97, 0, 97, 840), '#6c6861', 5)
    elif kind == 'index':
        start(960, 80, '#c8c7bc')
        for i in range(120):
            x = i*8
            d.line((x, 0, x, 30 if i%5 == 0 else 16), ink, 2)
            if not i%10:
                text(x, 52, str(abs(i-60)), 25)
    elif kind == 'readout':
        start(672, 352, '#343b3c')
        for i, axis in enumerate('XY'):
            y = 92+142*i
            d.rounded_rectangle((42, y-54, 420, y+54), 12, fill='#111919', outline='#777e7b', width=4)
            text(84, y, axis, 36, '#abab9d')
            text(271, y, ('-1.2675', ' 0.0000')[i], 60, '#b15c48', face='Mono-Bold')
            for k in range(8):
                x, v = 472+k%4*47, y-23+k//4*46
                d.rectangle((x-18, v-18, x+18, v+18), '#abae9e' if k < 7 else '#538c80')
                text(x, v, str(k+1) if k < 7 else '0', 22)
        text(225, 320, 'P O S I T I O N      •      I N C H', 20, paper)
        d.ellipse((590, 306, 606, 322), '#89ff9a')
    elif kind == 'warning':
        start(660, 518, paper)
        d.rectangle((0, 0, 659, 517), outline=ink, width=7)
        d.rectangle((6, 65, 118, 512), ink)
        for k, heading in enumerate(['WARNING', 'ADVERTENCIA']):
            x = 6+324*k
            d.rectangle((x, 6, x+322, 71), '#ed8237')
            d.polygon([(x+42, 13), (x+16, 62), (x+68, 62)], ink)
            text(x+42, 43, '!', 32, paper)
            text(x+191, 40, heading, 31)
        notes = [
            (('Flying chips can injure eyes.', 'Wear eye protection when', 'operating this machine.'),
             ('Las virutas pueden lesionar', 'los ojos. Use protección', 'ocular al operar la máquina.')),
            (('Keep hands clear of rotating', 'tools. Secure loose clothing', 'and tie back long hair.'),
             ('Aleje las manos de la fresa.', 'Recoja el cabello y evite', 'la ropa suelta.')),
            (('Keep clear of the table and', 'workpiece during travel.', 'Watch for pinch points.'),
             ('Manténgase alejado de la', 'mesa y de la pieza durante', 'el desplazamiento.')),
            (('Read the operating manual', 'before using this machine.', 'Authorized operators only.'),
             ('Lea el manual antes de usar', 'la máquina. Solo personal', 'autorizado.'))]
        for j, (a, b) in enumerate([('EYE PROTECTION', 'PROTECCIÓN OCULAR'),
                                   ('ROTATING CUTTER', 'FRESA GIRATORIA'),
                                   ('MOVING TABLE', 'MESA EN MOVIMIENTO'),
                                   ('READ MANUAL', 'LEA EL MANUAL')]):
            y = 84+107*j
            for (x, line), body in zip([(134, a), (392, b)], notes[j]):
                text(x, y+12, line, 19, anchor='lm')
                for k, row in enumerate(body):
                    text(x, y+38+21*k, row, 18, anchor='lm', face='Sans-Regular')
            d.line((126, y+99, 650, y+99), ink, 2)
            if j == 0:
                for x in (25, 65):
                    d.ellipse((x, y+34, x+36, y+64), outline=paper, width=6)
                d.line((25, y+35, 99, y+35), paper, 6)
            elif j == 1:
                d.arc((20, y+6, 102, y+86), 40, 320, paper, 6)
                for k in range(3):
                    d.line((43, y+25+k*17, 76, y+40+k*17), paper, 8)
            elif j == 2:
                d.rectangle((26, y+21, 98, y+44), paper)
                d.line((20, y+65, 105, y+65), paper, 6)
                for x, sign in [(20, 1), (105, -1)]:
                    d.polygon([(x, y+65), (x+15*sign, y+52), (x+15*sign, y+78)], paper)
            else:
                for x in (24, 65):
                    d.rectangle((x, y+22, x+34, y+72), outline=paper, width=5)
    else:
        raise ValueError(kind)
    return print_stock(kind, im)


class Mill:
    def __init__(self):
        self.parts = []
        rng = np.random.default_rng(81)
        self.paint = surface('mill enamel', (112, 130, 139), .29, .16, rng)
        self.iron = surface('cast iron', (69, 78, 77), .52, .34, rng)
        self.ground = surface('ways', (123, 120, 114), .31, .72, rng, True)
        self.bright = surface('turned steel', (184, 185, 186), .24, .72, rng, True)
        self.black = K.material('bakelite', (.093, .097, .098), .25, .06)
        self.dark = K.material('oxide', (.21, .216, .205), .36, .58)
        self.cord = K.material('insulation', (.113, .122, .122), .58)
        self.lacquer = K.material('drive enamel', (.47, .50, .51), .39, .19)
        self.brass = K.material('oiler', (.68, .51, .24), .32, .7)
        self.index = label('index')

    def add(self, part):
        self.parts.append(part)
        if part.data.materials[0] in (self.paint, self.iron, self.ground, self.bright):
            K.box_uv(part, .195)
        return part

    def block(self, name, lo, hi, mat, radius=0, steps=2):
        return self.add(K.box(name, mm(lo), mm(hi), mat, .001*radius, steps))

    def spin(self, name, origin, section, mat, count=24, axis=(0, 0, 1)):
        part = K.revolve(name, mm(section), mat, count)
        rot = Vector((0, 0, 1)).rotation_difference(Vector(axis))
        part.data.transform(rot.to_matrix().to_4x4())
        return self.add(K.move(part, mm(origin)))

    def rod(self, name, a, b, r, mat, count=16):
        v = Vector(b)-Vector(a)
        return self.spin(name, a, [(0, 0), (r, 0), (r, v.length), (0, v.length)], mat, count, v)

    def ball(self, name, at, r):
        return self.spin(name, at, [(r*sin(i*pi/8), -r*cos(i*pi/8)) for i in range(9)], self.black, 16)

    def lever(self, a, b, r, grip):
        self.rod('lever', a, b, r, self.dark)
        self.ball('handle', b, grip)

    def wire(self, name, points, r, up=(1, 0, 0)):
        path = K.smooth(mm(points), 5)
        return self.add(K.sweep(name, path, K.circle(.001*r, 8), self.cord, up))

    def plate(self, name, x, y, z, w, h, depth, material):
        p = self.block(name, (x-w/2, y, z-h/2), (x+w/2, y+depth, z+h/2), material)
        return K.fit_uv(p, mm((x-w/2, z-h/2)), mm((x+w/2, z+h/2)), (0, 2))

    def screw(self, x, y, z, r=4):
        # Turn a chamfered head and broach the hex socket.
        if r < 4:
            return self.rod('fastener', (x, y, z), (x, y-.66*r, z), r, self.ground, 8)
        head = K.revolve('fastener', mm([(0, 0), (r, 0), (r, r*.61),
                                         (.8*r, r*.8), (0, r*.8)]), self.ground, 10)
        key = K.extrude('socket', K.circle(.00047*r, 6), .00031*r, .001*r, self.dark)
        K.cut(head, key)
        self.add(K.move(head, mm((x, y, z)), (90, 0, 0)))

    def dial(self, name, at, r, h, axis=(0, 0, 1)):
        p = self.spin(name, at, [(r-2, 0), (r, 0), (r, h), (r-2, h)], self.index, 32 if r < 45 else 48, axis)
        for t in p.data.uv_layers.active.data:
            t.uv.y = (t.uv.y*(h+4)-2)/h

    def casting(self, name, sections, mat):
        # The curved front blends into two tapered cheeks and a half-round rear.
        rings = []
        for z, front, rear, span, tail in sections:
            ring = [(front*sin(t), -front*cos(t), z) for t in np.linspace(-pi/2, pi/2, 21)]
            ring += [(rear*cos(t), span+rear*tail*sin(t), z) for t in np.linspace(0, pi, 17)]
            rings.append(mm(ring))
        shell = K.loft(name, rings, mat)
        hole = K.revolve('clearance', mm([(0, 30), (43.35, 30), (43.35, 480), (0, 480)]), mat, 40)
        return self.add(K.cut(shell, hole))

    def head(self):
        p, steel, black, dark = self.paint, self.bright, self.black, self.dark
        # The quill projects below the casting through a locknut and wiper.
        self.spin('bearing cap', (0, 0, 0), [(43.2, 29), (48, 29), (51, 31), (51, 37),
                                            (54, 39), (54, 44), (43.2, 44)], self.ground, 56)
        self.spin('wiper', (0, 0, 0), [(43.2, 44), (54, 44), (54, 47), (43.2, 47)], dark, 48)
        self.casting('quill housing', [(47, 50, 54, 38, .56), (50, 58, 57, 45, .65),
                                       (56, 61, 66, 60, .72), (79, 63, 74, 74, .8),
                                       (103, 65, 78, 84, .85), (212, 68, 78, 84, .85),
                                       (225, 72, 78, 84, .85), (238, 76, 77, 74, .84)], p)
        self.spin('gearbox', (0, 0, 0), [(43.3, 238), (87, 238), (96, 241), (99, 245),
                                         (99, 258), (93, 262), (86, 268), (83, 290),
                                         (88, 295), (94, 297), (94, 306), (43.3, 306)], p, 52)
        self.spin('split line', (0, 0, 0), [(43.4, 306), (96, 306), (96, 309), (43.4, 309)], dark, 48)
        # Belt drive has a cast pan and a removable pressed cover.
        self.casting('drive pan', [(309, 99, 92, 247, 1), (313, 110, 100, 247, 1),
                                   (319, 115, 106, 247, 1), (332, 115, 106, 247, 1)], p)
        self.casting('gasket', [(332, 113, 104, 247, 1), (334, 113, 104, 247, 1)], dark)
        self.casting('belt guard', [(334, 116, 107, 247, 1), (340, 116, 107, 247, 1),
                                     (344, 113, 104, 247, 1), (434, 110, 101, 247, 1),
                                     (444, 108, 99, 247, 1), (450, 102, 93, 247, 1),
                                     (453, 93, 84, 247, 1)], self.lacquer)
        self.spin('drawbar collar', (0, 0, 0), [(43.2, 453), (68, 453), (68, 457),
                                                (63, 461), (43.2, 461)], self.ground, 48)
        for i in range(6):
            x, y = 58*cos(pi*i/3), 58*sin(pi*i/3)
            self.rod('cap screw', (x, y, 461), (x, y, 464), 4.5, self.dark, 6)
        for sign in (-1, 1):
            for y in (33, 183):
                x = sign*(84 if y == 33 else 78)
                self.rod('cover screw', (x, y, 453), (x, y, 456), 5, self.dark, 6)
        self.block('variator', (-64, -146, 318), (64, -83, 421), p, 9, 3)
        self.plate('speed chart', 0, -147, 370, 117, 86, 1.4, label('speed'))
        for x in (-54, 54):
            for z in (332, 408):
                self.screw(x, -147, z, 2.8)
        self.spin('speed crank hub', (64, -113, 362),
                  [(0, 0), (25, 0), (25, 15), (19, 21), (13, 21), (13, 44), (10, 47), (0, 47)], self.ground, 28, (1, 0, 0))
        self.dial('micrometer', (78, -113, 362), 25.2, 12, (1, 0, 0))
        self.wheel((104, -113, 362), 42, 3, 24)
        self.rod('brake boss', (-73, -66, 363), (-98, -91, 363), 12, self.ground)
        self.lever((-97, -90, 363), (-110, -114, 291), 4.5, 12)
        for x in (-1, 1):
            self.rod('shift stem', (x*81, 0, 277), (x*113, 0, 277), 11, dark)
            self.lever((x*109, 0, 277), (149 if x > 0 else -109, -56, 283), 5, 12)
            for y in (-52, 54):
                self.rod('flange nut', (x*69, y, 232), (x*69, y, 242), 9, self.ground, 6)
        # Motor is offset behind the drawbar hand.
        self.spin('motor', (0, 245, 453), [(0, 0), (87, 0), (87, 11), (78, 15),
                                            (78, 117), (89, 122), (89, 143),
                                            (85, 150), (70, 153), (0, 153)], p, 40)
        for t in np.arange(18)*pi/9:
            f = K.box('cooling fin', mm((76, -2.5, 473)), mm((85, 2.5, 566)), p)
            self.add(K.move(f, (0, .245, 0), (0, 0, np.degrees(t))))
        self.block('motor terminals', (-112, 211, 472), (-68, 282, 543), self.iron, 5)
        self.block('disconnect', (-157, 41, 353), (-101, 138, 433), self.lacquer, 6)
        self.block('switch plate', (-160, 51, 362), (-157, 128, 424), self.iron, 1)
        self.rod('switch', (-160, 87, 393), (-174, 87, 393), 17, black)
        self.block('paddle', (-183, 59, 386), (-171, 115, 400), black, 4)
        self.wire('supply lead', [(-104, 237, 483), (-145, 236, 449), (-167, 220, 247),
                                  (-220, 234, 58), (-210, 259, 9), (-175, 297, 12), (-133, 341, 32)], 8, (0, 1, 0))
        self.controls()

    def wheel(self, center, radius, spokes, angle):
        x, y, z = center
        self.spin('wheel', center, [(radius+5*cos(t), 5*sin(t)) for t in np.arange(8)*pi/4],
                  self.black, 32, (1, 0, 0))
        for i in range(spokes):
            a = radians(angle)+2*pi*i/spokes
            tip = (x, y+radius*cos(a), z+radius*sin(a))
            self.rod('spoke', center, tip, 3.7, self.ground, 10)
        self.spin('spinner', tip, [(0, 0), (5, 0), (5, 10), (8, 14), (8, 38), (6, 41), (0, 41)],
                  self.black, 14, (1, 0, 0))

    def controls(self):
        p, steel, dark, black = self.paint, self.bright, self.dark, self.black
        # Quill stop, lock rings, scale and pointer.
        for z in (62, 211):
            self.block('end stop', (-37, -100, z), (40, -45, z+20), p, 5)
            self.screw(-25, -100, z+10)
            self.screw(29, -100, z+10)
        screw = self.rod('depth stop', (14, -81, 82), (14, -81, 211), 7, self.ground, 24)
        # Shallow etched witness marks down the side of the depth gauge.
        ticks = Image.new('RGB', (128, 512), '#747476')
        d = ImageDraw.Draw(ticks)
        for y in range(0, 512, 8):
            d.line((0, y, 128, y), '#bebbb4', 2)
            d.line((0, y+4, 128, y+4), '#33322e', 2)
        screw.data.materials[0] = print_stock('stop markings', ticks, .35, .61)
        K.box_uv(screw, .128)
        self.rod('guide', (-15, -81, 82), (-15, -81, 211), 6, steel)
        self.block('travel indicator', (-28, -96, 145), (32, -56, 162), dark, 3)
        for z in (167, 185):
            self.spin('stop nut', (14, -81, z), [(7, 0), (15, 0), (17, 2), (17, 13), (15, 15), (7, 15)],
                      steel, 20)
            self.dial('graduations', (14, -81, z+3), 17.3, 9)
        self.plate('rule', -15, -102, 146, 19, 165, 4, label('scale'))
        self.block('pointer', (-8, -104, 153), (13, -95, 155), steel)
        self.screw(-15, -102, 69, 2.5)
        self.screw(-15, -102, 223, 2.5)
        # Feed selector, clutch and quill lock.
        self.block('feed box', (-87, -61, 102), (-31, 24, 220), p, 11, 3)
        for x, z, r in [(-58, 187, 24), (-53, 127, 16), (52, 204, 14), (51, 106, 13)]:
            self.spin('feed selector', (x, -31, z), [(0, 0), (r, 0), (r, 41), (.82*r, 44),
                       (.77*r, 46), (.77*r, 57), (.62*r, 60), (0, 60)], black, 18, (0, -1, 0))
            self.screw(x, -91, z, r*.31)
        self.rod('clutch', (-93, -31, 184), (-75, -31, 184), 26, self.ground, 28)
        self.spin('fine feed', (-91, -31, 184), [(0, 0), (31, 0), (33, 3), (33, 12),
                  (29, 14), (25, 14), (22, 9), (14, 9), (11, 16), (0, 16)], black, 32, (-1, 0, 0))
        self.rod('crank', (-103, -19, 167), (-117, -19, 167), 6, steel)
        self.lever((-57, -81, 188), (-93, -112, 119), 4.5, 12)
        self.lever((52, -72, 205), (84, -101, 160), 4, 10)
        self.lever((50, -78, 107), (73, -105, 91), 3.5, 9)
        self.spin('feed pinion', (62, 13, 163), [(0, 0), (47, 0), (47, 22), (43, 28),
                   (36, 31), (36, 43), (23, 44), (23, 69), (19, 75), (0, 75)], p, 36, (1, 0, 0))
        self.dial('feed index', (93, 13, 163), 36.3, 12, (1, 0, 0))
        self.rod('pivot', (137, 13, 163), (142, 13, 163), 13, self.ground, 6)
        self.rod('quill handle', (118, 13, 163), (166, -72, 303), 6.5, steel)
        self.spin('quill grip', (166, -72, 303), [(0, 0), (10, 0), (13, 4), (14, 44),
                  (12, 51), (7, 54), (0, 54)], black, 18, (48, -85, 140))
        for x in (-1, 1):
            self.rod('oil cup', (x*53, -35, 74), (x*59, -42, 76), 5, self.brass)

    def turret(self):
        p, iron, steel = self.paint, self.iron, self.bright
        # Tapered casting, rotating turret and the dovetail beneath the ram.
        self.block('base', (-247, -196, -1440), (247, 579, -1110), p, 21, 1)
        self.block('pillar', (-153, 220, -1110), (153, 538, -292), p, 21, 1)
        self.rod('lift screw', (0, 20, -1110), (0, 20, -470), 43, self.ground, 20)
        loops = []
        for z, w, depth, r in [(-301, 153, 159, 36), (-180, 151, 158, 37),
                               (-14, 145, 152, 49), (40, 141, 149, 56), (62, 126, 135, 65)]:
            points = K.rounded_rect((-w, 379-depth), (w, 379+depth), r, 5)
            loops.append(mm([(x, y, z) for x, y in points]))
        self.add(K.loft('column', loops, p))
        self.spin('turret', (0, 379, 62), [(0, 0), (135, 0), (142, 4), (142, 31),
                  (137, 35), (137, 39), (147, 41), (147, 59), (142, 63), (0, 63)], p, 44)
        self.dial('turret scale', (0, 379, 76), 142.4, 16)
        self.block('saddle', (-110, 241, 125), (110, 488, 158), p, 7, 1)
        for sign in (-1, 1):
            self.block('slide', (sign*68-20, 220, 154), (sign*68+20, 512, 173), iron, 3)
        shape = [(143, 120), (195, 141), (248, 168), (533, 168), (550, 184),
                 (550, 240), (513, 257), (196, 257), (145, 239)]
        self.add(K.extrude('ram', mm(shape), -.094, .094, p, .009, 3, axes='yzx'))
        self.rod('knuckle', (0, 123, 175), (0, 175, 175), 90, p, 36)
        for sign in (-1, 1):
            self.spin('swivel', (sign*92, 214, 202), [(0, 0), (46, 0), (46, 8),
                      (41, 13), (28, 13), (27, 17), (0, 17)], p, 20, (sign, 0, 0))
            self.rod('trunnion bolt', (sign*109, 214, 202), (sign*122, 214, 202), 16, self.ground, 6)
            for y in (275, 427):
                self.rod('gib lock', (sign*93, y, 196), (sign*111, y, 196), 10, self.ground, 6)
        self.block('front boss', (-107, 210, -162), (107, 240, 24), p, 12)
        self.plate('precautions', 0, 209, -69, 185, 148, 1.5, label('warning'))
        for x in (-95, 95):
            for z in (12, -149):
                self.screw(x, 210, z, 3)
        # The tool shelf and tapered shanks just left of the column.
        shelf = self.block('tool shelf', (-272, 291, -31), (-134, 379, -23), p, 2)
        for x in (-246, -201):
            hole = K.extrude('bore', K.circle(.012, 20), -.033, -.019, p)
            K.cut(shelf, K.move(hole, mm((x, 324, 0))))
            self.spin('spare arbor', (x, 324, -23),
                      [(0, -81), (11, -81), (11, 0), (17, 0), (17, 7), (12, 13), (10, 36), (0, 36)],
                      self.ground, 14)
        # Two-axis readout, swing arm and looped scale cables.
        self.rod('pivot post', (122, 328, -12), (122, 328, 149), 13, iron)
        self.rod('bracket', (122, 328, 142), (326, 110, 142), 13, self.dark)
        first = len(self.parts)
        self.rod('stand', (239, 154, 142), (239, 154, 167), 16, self.dark)
        self.block('counter', (148, 113, 162), (330, 201, 270), p, 6)
        self.block('bezel', (151, 101, 165), (327, 116, 267), self.black, 4)
        self.plate('display', 239, 99.8, 216, 164, 88, 1.5, label('readout'))
        for x in (159, 319):
            for z in (177, 255):
                self.screw(x, 100, z, 2.3)
        for i in range(2):
            self.wire('readout lead', [(274+i*22, 192, 202), (281+i*24, 242, 156),
                      (270+i*24, 231, -39-i*35), (208, 220, -69-i*38),
                      (90+i*13, 261, 50), (52, 359, 52)], 2.5+i, (0, 1, 0))
        for part in self.parts[first:]:
            K.move(part, (.087, -.044, 0))

    def table(self):
        iron, ground, p = self.iron, self.ground, self.paint
        self.block('knee', (-174, -145, -454), (174, 226, -309), p, 11, 1)
        self.block('cross slide', (-219, -133, -337), (219, 151, -300), iron, 5)
        self.block('bed', (-391, -140, -307), (391, 140, -290), iron, 4)
        # Mushroom-section lands leave three open, undercut T slots.
        for start, end in [(-140, -90), (-70, -10), (10, 70), (90, 140)]:
            a = start+8 if start > -140 else start
            b = end-8 if end < 140 else end
            outline = [(a, -290), (b, -290)]
            if b != end:
                outline.extend([(b, -279), (end, -279)])
            outline += [(end, -268), (end-1, -267), (start+1, -267), (start, -268)]
            if start != a:
                outline.extend([(start, -279), (a, -279)])
            self.add(K.extrude('way', mm(outline), -.391, .391, ground, axes='yzx'))
        self.block('way cover', (-391, -151, -307), (391, -140, -275), p, 2)
        self.block('stop rail', (-378, -155, -294), (378, -151, -285), self.bright)
        for x in (-260, 167):
            self.block('table stop', (x-14, -165, -302), (x+14, -155, -277), iron, 2)
            self.screw(x, -165, -289, 7)
        # The fixed and sliding jaws stand on two ground rails.
        self.block('vise base', (-99, -137, -267), (99, 160, -237), iron, 4)
        for x in (-1, 1):
            self.block('lug', (x*104-26, -27, -267), (x*104+26, 27, -246), iron, 4)
            self.rod('hold down', (x*114, 0, -246), (x*114, 0, -240), 15, self.dark)
            self.rod('nut', (x*114, 0, -240), (x*114, 0, -226), 13, ground, 6)
            self.rod('stud', (x*114, 0, -226), (x*114, 0, -220), 7, self.dark)
            self.block('vise rail', (x*57-23, -122, -237), (x*57+23, 141, -208), ground, 1)
        self.block('bearing', (-72, -134, -237), (72, -99, -195), iron, 4)
        self.rod('screw', (0, -150, -217), (0, 131, -217), 15, self.dark, 24)
        self.rod('screw collar', (0, -152, -217), (0, -134, -217), 20, ground, 24)
        self.rod('screw head', (0, -185, -217), (0, -150, -217), 13, self.dark, 6)
        # A shifted palm can touch the vise at reset. Keep the original jaw
        # faces and table height so the same starting poses fit.
        for y in (-54, 73):
            self.block('jaw', (-95, y, -202), (95, y+32, -157), ground, 2)
            self.block('jaw seat', (-82, y, -208), (82, y+32, -202), iron, 1)
        for y, end in [(-87, -54), (105, 138)]:
            jaw = self.block('jaw support', (-82, y, -208), (82, end, -165), iron, 3)
            if y < 0:
                for x in (-59, 59):
                    counterbore = K.extrude('recess', K.circle(.01, 20), -.002, .013, self.dark)
                    K.cut(jaw, K.move(counterbore, mm((x, y, -183)), (-90, 0, 0)))
                    self.screw(x, y+13, -183, 8)
        stock = K.material('oiled stock', (.415, .376, .319), .31, .64)
        self.block('blank', (-60, -22, -208), (60, 73, -171), stock, 1)
        self.swarf()

    def swarf(self):
        rng = np.random.default_rng(550)
        for i in range(17):
            # Broken, curled slivers of stock on the top lands.
            x = rng.choice([-1, 1])*rng.uniform(143, 312)
            y = rng.choice([-115, -40, 40, 115])+rng.uniform(-11, 11)
            r = rng.uniform(.8, 2.1)
            path = [(1.4*t, r*sin(t), r*(1-cos(t))) for t in np.linspace(-2, rng.uniform(1, 4), 7)]
            chip = K.sweep('swarf', mm(path), mm([(-.5, 0), (.5, 0), (.5, .18), (-.5, .18)]), self.bright)
            self.add(K.move(chip, mm((x, y, -266.95)), (0, 0, rng.uniform(-180, 180))))

    def shop(self):
        linen = surface('partition cloth', (162, 166, 164), .83, 0., np.random.default_rng(73))
        wall = K.material('plaster', (.83, .79, .685), .84)
        trim = K.material('partition frame', (.81, .81, .78), .36, .27)
        self.block('workshop', (-2400, 1160, -1450), (2000, 1192, 1960), wall)
        self.block('end wall', (-1950, -2080, -1450), (-1920, 1160, 1960), wall)
        # This return fills the view beyond the vise from the left wrist.
        self.block('return', (1920, -2080, -1450), (1950, 1160, 1960), wall)
        self.block('rail', (1896, -2080, 626), (1920, 1160, 650), trim)
        for y in (-660, 240):
            self.block('screen frame', (1896, y, -1441), (1920, y+22, 626), trim)
        self.block('floor', (-1920, -2080, -1460), (1920, 1160, -1440), self.iron)
        self.block('plinth', (368, -430, -1440), (715, -93, -1160), self.iron, 8)
        for x in range(-1850, 1750, 900):
            panel = self.block('screen', (x, 810, -1160), (x+900, 849, 626), linen)
            K.box_uv(panel, .53)
            self.block('upright', (x-11, 799, -1441), (x+11, 857, 650), trim)
        self.block('top rail', (-1861, 798, 626), (1751, 858, 650), trim, 2)
        self.block('conduit', (-1920, 1122, 905), (1900, 1160, 942), trim, 2)
        for x in (-1360, -640, 580):
            self.rod('drop', (x, 1136, 905), (x, 1136, 50), 11, self.ground, 10)
        self.block('ceiling', (-1920, -2080, 1810), (1920, 1160, 1860), wall)
        for y in (-1450, 50, 800):
            self.block('roof joist', (-1920, y, 1640), (1920, y+42, 1810), self.iron)
        # A single large bank of fluorescent tubes over the operator.
        for x in (-680, 270):
            self.rod('hanger', (x, -727, 1371), (x, -727, 1811), 6, self.dark, 8)
        self.block('luminaire', (-924, -1178, 1331), (514, -276, 1374), trim, 6)
        self.block('diffuser', (-907, -1162, 1312), (497, -292, 1332),
                   K.material('fluorescent', (.984, .992, 1.), emit=18.5))


def surroundings(spindle, pin):
    mill = Mill()
    spindle.data.materials[0] = mill.bright
    for loop in spindle.data.uv_layers.active.data:
        loop.uv.y *= 15
    mill.head()
    mill.turret()
    mill.table()
    mill.shop()
    return [spindle, pin, *mill.parts]
