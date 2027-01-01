"""Serving hatch kitchen counter, press, microwave (690, 773-785 s), study desk and bicycle (HD-EPIC P01-20240203-132119; unseen details estimated)."""
from math import cos, pi, radians, sin
import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
from models.processor_labels import ink, write


def material(name, color, rough=.4, metal=0., **kw):
    return K.material('c3_'+name, color, rough, metal, **kw)


def oak():
    """Metre-square edge-glued oak staves with growth rings, pores and wear."""
    rng = np.random.default_rng(132119)
    n = 2048
    rgb = np.empty((n, n, 3))
    for row in range(32):
        y, x = np.mgrid[:64, :n]
        phase = rng.uniform(0, 2*pi, 6)
        h = (y+3*np.sin(x*.014+phase[0])+9*np.sin(x*.004+phase[1])
             + 1.4*np.sin(x*.031+phase[2]+y*.1)+.35*np.sin(x*.09+phase[4]))
        r = np.hypot(h+rng.uniform(-70, 75), 32*np.sin(x*.004+phase[2])+20)
        rings = (1+np.cos(r*rng.uniform(.48, .93)+.005*x))*.5
        pore = rng.standard_normal((64, n//8)).repeat(8, axis=1)[h.astype(int) % 64, x]
        grain = rng.normal(0, 3, (64, n))
        grain += 6*np.cos(h*.54+phase[3])+4*np.sin(h*1.33)+4*pore-13*rings**6
        grain += 3*np.sin(x*.034+phase[5])+rng.uniform(-9, 9)
        start = 0
        for length in (rng.integers(1, 440), *rng.integers(360, 940, 6)):
            end = start+length
            if start >= n:
                break
            grain[:, start:end] += rng.uniform(-10, 10)
            grain[:, start] -= 15
            start = end
        grain[0] -= 12
        rgb[row*64:(row+1)*64] = [170, 106, 65]+grain[..., None]*[1, .93, .74]
    im = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    d = ImageDraw.Draw(im, 'RGBA')
    for _ in range(840):
        x, y = rng.integers(0, n, 2)
        d.line((x, y, x+rng.normal(0, 39), y+rng.normal(0, 34)), (241, 200, 161, 19))
    path = K.TEX/'c3_oak.jpg'
    im.save(path, quality=94)
    return material('oak', (1, 1, 1), .345, image=path)


def woodwork(wood, white, trim):
    parts = [K.box_uv(K.box('top', (-.750, -.300, -.038), (.750, .208, 0), wood, .002, 2), 1.08),
             K.box_uv(K.box('ledge', (-.750, .200, .030), (.750, .750, .060), wood, .002, 2), 1.08),
             K.box('riser', (-.749, .204, -.880), (.749, .740, .030), trim),
             K.box('base', (-.731, -.250, -.783), (.731, .204, -.038), trim),
             K.box('plinth', (-.727, -.206, -.880), (.727, .203, -.783), trim)]
    navy = material('lacquer', (.095, .135, .21), .29)
    brass = material('brass', (.71, .50, .28), .32, .75)
    for i in range(8):
        x = i*.1875-.750
        parts.append(K.box('riser_tile', (x+.001, .202, .0004), (x+.1865, .206, .0296), white, .0008, 1))
    pull_prof = K.mm([(0, 0), (9, 0), (7, 8), (6, 15), (15, 19), (16, 23), (14, 27), (8, 29), (0, 29)])
    for x in (-.487, 0, .487):
        for z, h in ((-.780, .570), (-.207, .166)):
            parts.append(K.box('front', (x-.242, -.270, z), (x+.242, -.250, z+h), navy, .002, 2))
            parts.append(K.move(K.revolve('pull', pull_prof, brass, 16), (x, -.270, z+h-.061), (90, 0, 0)))
    return parts


def press(black, steel):
    """Low clamshell grill with domed speckled cover."""
    shell = material('graphite', (.172, .17, .19), .405, .28)
    resin = material('press_edge', (.066, .063, .078), .23)
    rng = np.random.default_rng(725)
    im = Image.new('RGB', (512, 512), (43, 43, 48))
    d = ImageDraw.Draw(im)
    for _ in range(880):
        x, y = rng.integers(0, 512, 2)
        d.point((x, y), fill=(84, 86, 90))
    for _ in range(63):
        x, y = rng.normal((297, 233), (117, 104))
        d.ellipse((x, y, x+rng.uniform(.5, 3.5), y+2), fill=(145, 123, 88))
    enamel = ink('press', im, .39, .25)

    def shell_part(name, mat, sections):
        return K.loft(name, [[(x, y, z*.001) for x, y in K.oval(0, cy*.001, a*.001, b*.001, b*.001, p, 48)]
                             for z, a, b, p, cy in sections], mat)

    lower = shell_part('grill', resin, [(5, 114, 123, 6, 0), (11, 133, 128, 6, 0),
                                        (32, 140, 132, 6, 0), (37, 139, 131, 6, 0), (39, 135, 127, 6, 0)])
    rim = shell_part('pan', black, [(38, 133, 124, 6, 0), (44, 133, 124, 6, 0)])
    upper = shell_part('hood', shell, [(43, 135, 128, 6, 0), (46, 141, 134, 6, 0),
                                       (57, 143, 135, 5, 0), (68, 140, 131, 4, 1), (76, 134, 125, 4, 1)])
    crown = shell_part('crown', enamel, [(73, 135, 124, 4, 2), (78, 134, 125, 4, 3),
                                         (86, 124, 119, 4, 6), (96, 102, 99, 3.5, 12),
                                         (104, 65, 70, 3, 19), (107, 32, 40, 2, 24), (108, 12, 18, 2, 24)])
    K.fit_uv(crown, (-.145, -.145), (.145, .145))
    parts = [lower, rim, upper, crown]
    for x in (-.092, .092):
        for y in (-.099, .099):
            parts.append(K.box('grill_foot', (x-.014, y-.008, 0), (x+.014, y+.008, .007), black, .002, 1))
        parts.append(K.tube('hinge', 0, .016, 0, .044, resin, 20, (x-.022, .126, .042), (0, 90, 0)))
        parts.append(K.tube('axle', 0, .006, 0, .046, steel, 12, (x-.023, .126, .042), (0, 90, 0)))
    parts += [K.box('latch', (-.044, -.140, .031), (.044, -.128, .055), black, .004, 2),
              K.box('lightwell', (-.019, .070, .101), (.019, .085, .105), resin, .002, 2)]
    for x, color in ((-8, (.45, .06, .025)), (8, (.09, .27, .14))):
        parts.append(K.box('lens', K.mm((x-5, 73, 104)), K.mm((x+5, 81, 106)), material('lens'+str(x), color, .18), .0009, 2))
    return [K.move(p, (-.342, .378, .060), (0, 0, -5)) for p in parts]


def microwave_panel():
    im = Image.new('RGB', (320, 1024), (171, 170, 167))
    d = ImageDraw.Draw(im)
    fg = (45, 42, 42)
    for y, label, numbers in [(266, 'POWER', ('Low', '180', '300', '450', '600', 'Max')),
                              (751, 'TIME  •  min', ('0', '1', '2', '3', '4', '5', '10', '15', '20', '25', '30'))]:
        write(d, (160, y-174), label, 21, fg)
        for i, text in enumerate(numbers):
            a = radians(285*i/(len(numbers)-1)-(142 if y == 266 else 0))
            d.line([(160+r*sin(a), y-r*cos(a)) for r in (92, 101)], fg, 3)
            write(d, (160+123*sin(a), y-123*cos(a)), text, 16, fg)
    return ink('microwave', im, .37, .58)


def microwave(black, steel):
    door = material('oven_trim', (.66, .64, .62), .29, .72)
    liner = material('inner', (.073, .064, .07), .3)
    note = material('card', (.83, .78, .72), .72)
    shell = K.box('oven', (.004, .020, .009), (.423, .313, .244), steel, .010, 3)
    slots = [K.box('slot', (-.002, .076+k*.041, .052+j*.010), (.013, .107+k*.041, .057+j*.010), black, .001, 1)
             for k in range(5) for j in range(4 if k in (0, 4) else 9)]
    K.cut(shell, K.group('vents', slots))
    K.paint(shell, liner, lambda p, n: .005 < p.x < .015 and .07 < p.y < .28 and .05 < p.z < .142)
    y, x = np.mgrid[:384, :640]
    holes = ((x+(y//6 % 2)*3) % 6-3)**2+(y % 6-3)**2 < 5
    grille = ink('grille', Image.fromarray(np.uint8(np.where(holes[:, :, None], [17, 14, 16], [36, 31, 34]))), .15, .19)
    screen = K.fit_uv(K.box('screen', (.038, -.004, .046), (.295, .002, .203), grille, .002, 2), (.038, .046), (.295, .203), (0, 2))
    panel = K.fit_uv(K.box('switches', (.346, 0, .010), (.425, .023, .246), microwave_panel(), .003, 2), (.346, .01), (.425, .246), (0, 2))
    parts = [shell,
             K.box('oven_face', (0, 0, .010), (.342, .027, .246), door, .005, 2),
             K.box('glass', (.022, -.003, .032), (.317, .008, .218), liner, .002, 2),
             screen, panel,
             K.box('notice', (.099, -.0045, .086), (.226, -.00405, .151), note),
             K.box('seal', (.340, .004, .013), (.349, .022, .243), black)]
    for z in (.072, .184):
        for tag, mat, profile in [('recess', black, [(0, -2), (24, -2), (24, 2), (22, 4), (0, 4)]),
                                  ('wheel', door, [(0, 3), (21, 3), (21, 15), (19, 18), (0, 18)])]:
            parts.append(K.move(K.revolve(tag, K.mm(profile), mat, 32), (.385, 0, z), (90, 0, 0)))
        parts.append(K.box('thumb', (.366, -.025, z-.004), (.404, -.017, z+.004), steel, .003, 2))
    for z in (.043, .210):
        parts.append(K.tube('mount', 0, .010, -.001, .030, steel, 16, (.320, 0, z), (90, 0, 0)))
    parts.append(K.move(K.revolve('bar', K.mm([(0, 0), (8, 0), (9, 1), (9, 210), (8, 211), (0, 211)]), door, 32),
                        (.320, -.030, .021)))
    for x in (.042, .381):
        for y in (.049, .275):
            parts.append(K.box('foot', (x-.013, y-.010, 0), (x+.013, y+.010, .013), black, .003, 1))
    return [K.move(p, (.236, .363, .060)) for p in parts]


def baking():
    bowl = material('mixing', (.91, .91, .915), .235)
    bowl_prof = K.mm([(0, 4), (53, 4), (54, 0), (60, 0), (61, 4), (64, 9), (81, 21), (99, 45),
                      (110, 79), (114, 104), (115, 119), (118, 121), (121, 121), (122, 123),
                      (121, 125), (114, 125), (111, 122), (110, 104), (106, 79), (95, 47),
                      (78, 24), (59, 11), (42, 8), (0, 8)])
    parts = [K.move(K.revolve('mixing_bowl', bowl_prof, bowl, 56), (.441, -.139, 0))]
    rng = np.random.default_rng(690)
    peel = np.clip(rng.normal(0, 1, (256, 512, 1))*[9, 14, 6]+[234, 97, 22], 0, 255)
    orange = ink('peel', Image.fromarray(np.uint8(peel)), .51)
    green = material('leaf', (.26, .25, .095), .77)
    fruit_prof = K.mm([(0, 1), (9, 0), (18, 3), (27, 10), (33, 19), (35, 31),
                       (34, 42), (30, 52), (21, 60), (12, 63), (6, 63), (0, 60)])
    calyx_prof = K.mm([(0, 0), (6, 1), (3, 2), (1, 4), (0, 4)])
    for x, y in ((.392, .092), (.466, .122), (.388, .163)):
        parts += [K.move(K.revolve('orange', fruit_prof, orange, 24), (x, y, 0)),
                  K.move(K.revolve('calyx', calyx_prof, green, 9), (x, y, .061))]
    paper = material('paper', (.88, .868, .82), .81)
    brown = material('brown', (.44, .319, .21), .76)
    parts += [K.move(K.revolve('roll', K.mm([(21, 0), (56, 0), (56, 224), (55, 225), (21, 225)]), paper, 48), (.571, .501, .306)),
              K.tube('core', .019, .021, 0, .224, brown, 32, (.571, .501, .306))]
    return parts


def tins(steel, black):
    """Red baking-powder canister, ring-pull can and flour packet."""
    red, cream = (168, 28, 34), (245, 219, 179)
    im = Image.new('RGB', (768, 320), red)
    d = ImageDraw.Draw(im)
    for x in (192, 576):
        d.ellipse((x-135, 55, x+135, 257), fill=(92, 22, 24), outline=cream, width=4)
        write(d, (x, 123), 'BAKING', 34, cream)
        write(d, (x, 170), 'POWDER', 43, cream)
        write(d, (x, 218), '170 g', 17, cream)
    for y in (10, 18, 300, 308):
        d.line((0, y, 768, y), cream, 2)
    label = ink('tin', im, .49)
    parts = [
        K.move(K.revolve('tin', K.mm([(0, 0), (35, 0), (36, 3), (36, 100), (35, 102), (0, 102)]), label, 36), (-.395, .126, 0)),
        K.move(K.revolve('cap', K.mm([(0, 96), (37.5, 96), (37.5, 104), (36, 106), (34, 106), (33, 104), (0, 104)]), black, 36), (-.395, .126, 0)),
        K.move(K.revolve('can', K.mm([(0, 0), (38, 0), (39, 2), (38, 4), (38, 41), (39, 43), (39, 45),
                                      (37, 45), (36, 43), (34, 43), (32, 42), (28, 42), (27, 43), (0, 43)]), steel, 40), (-.280, .129, 0)),
        K.move(K.revolve('pull_tab', K.mm([(5, 0), (8, 0), (9, 1), (7, 2), (5, 2)]), steel, 16), (-.280, .117, .043)),
    ]
    K.paint(parts[-2], material('coral', (.69, .136, .094), .5), lambda p, n: .004 < p.z < .041)
    im = Image.new('RGB', (768, 456), (244, 236, 218))
    d = ImageDraw.Draw(im)
    navy = (30, 65, 108)
    for y in (0, 425):
        d.rectangle((0, y, 767, y+30), (42, 111, 156))
    write(d, (249, 124), 'PLAIN FLOUR', 44, navy)
    write(d, (249, 174), '500 g', 24, navy)
    rng = np.random.default_rng(691)
    for x0 in (95, 255, 511):
        for y in range(221, 381, 10):
            x = x0
            for _ in range(6):
                end = x+rng.integers(6, 27)
                d.line((x, y, end, y), navy, 3)
                x = end+4
    for x in range(514, 684, 4):
        d.line((x, 72, x, 171), (35, 31, 35), int(rng.integers(1, 4)))
    write(d, (599, 186), '5  018670  012311', 16, navy)
    wrapper = ink('wrapper', im, .53)
    sections = [(-111, 57, 1), (-101, 56, 2), (-88, 54, 14), (-60, 54, 17),
                (3, 54, 16), (69, 55, 17), (89, 54, 14), (100, 56, 1), (110, 56, 1)]
    loops = [[(x*.001, y*.001, (17+h)*.001) for y, h in K.rounded_rect((-w, -z), (w, z), min(6, z*.8), 2)]
             for x, w, z in sections]
    package = K.fit_uv(K.loft('packet', loops, wrapper), (-.111, -.058), (.111, .058))
    parts.append(K.move(package, (-.318, -.044, 0), (0, 0, -69)))
    return parts


@K.model
def processor_room_counter():
    white, trim = material('tile', (.893, .87, .838), .24), material('grout', (.24, .218, .203), .81)
    steel = material('steel', (.64, .63, .615), .37, .64)
    black = material('bakelite', (.053, .051, .068), .31)
    return woodwork(oak(), white, trim) + press(black, steel) + microwave(black, steel) + baking() + tins(steel, black)


def sockets(white, black):
    """Running-bond splashback with switched wall sockets."""
    grout = material('joint', (.32, .305, .29), .8)
    parts = [K.box('mortar', (-1.360, .216, .0602), (-.536, .348, .532), grout)]
    for j in range(5):
        for i in range(4+j % 2):
            x = -1360+206*i-103*(j % 2)
            parts.append(K.box('subway', K.mm((max(x, -1360)+1.4, 205, max(60.2, j*106+1.5))),
                               K.mm((min(x+206, -536)-1.4, 217, j*106+104.5)), white, .002, 1))
    ivory = material('ivory', (.91, .894, .863), .33)
    parts.append(K.box('socket', (-.744, .194, .181), (-.598, .207, .266), ivory, .003, 2))
    for x in (-708, -634):
        parts.append(K.box('switch', K.mm((x-6, 191, 242)), K.mm((x+6, 196, 258)), ivory, .001, 1))
        for a, b, w, h in ((-11, 205, 4, 7), (11, 205, 4, 7), (0, 227, 7, 4)):
            parts.append(K.box('slot', K.mm((x+a-w/2, 193.6, b-h/2)), K.mm((x+a+w/2, 195, b+h/2)), black))
    screw_prof = K.mm([(0, 0), (3, 0), (3, 1.9), (0, 2)])
    for x in (-.736, -.606):
        parts.append(K.move(K.revolve('screw', screw_prof, material('zinc', (.53, .51, .47), .37, .7), 10),
                            (x, .195, .223), (90, 0, 0)))
    return parts


def study(black, white, maple, colors):
    """Trestle desk, monitor, open laptop and notebooks."""
    parts = [K.box('desk', (-.156, 1.790, -.142), (1.144, 2.430, -.105), maple, .004, 2)]
    for x in (-.110, 1.040):
        parts.extend([K.box('leg', (x, 2.020, -.848), (x+.058, 2.110, -.142), white, .003, 1),
                      K.box('foot', (x-.008, 1.802, -.880), (x+.066, 2.400, -.844), white, .005, 1)])
    silver = material('desk_metal', (.56, .55, .54), .43, .5)
    parts += [K.box('stand', (.380, 2.110, -.105), (.670, 2.300, -.094), silver),
              K.box('post', (.499, 2.180, -.095), (.550, 2.227, .080), silver),
              K.box('display', (.252, 2.150, .007), (.802, 2.200, .330), black, .012, 2),
              K.box('screen', (.265, 2.145, .031), (.789, 2.151, .318), colors[-1]),
              K.box('laptop', (.281, 1.839, -.105), (.631, 2.070, -.090), silver, .005, 1),
              K.move(K.box('lid', (-.175, 0, 0), (.175, .012, .239), silver, .005, 2), (.456, 2.066, -.09), (-15, 0, 0)),
              K.move(K.revolve('pot', K.mm([(0, 0), (43, 0), (46, 112), (42, 112), (39, 6), (0, 6)]), white, 20),
                     (.064, 2.060, -.105))]
    for i in range(6):
        parts.append(K.tube('pen', 0, .005, 0, .149+i*.006, colors[i % 5], 6, (.046+i*.007, 2.053+i*.003, -.090),
                            (i*5-11, i*4-12, 0)))
        parts.append(K.move(K.box('notebook', (-.120, -.090, 0), (.120, .090, .026), colors[i % 5], .003, 1),
                            (.927, 1.95, -.105+.026*i), (0, 0, 7*i-15)))
    return parts


def bicycle(black):
    """Blue bicycle along the back wall."""
    blue = material('enamel', (.055, .22, .505), .26, .36)
    alloy = material('alloy', (.57, .585, .61), .31, .77)
    tyre_prof = K.mm([(291, -9), (306, -20), (321, -18), (331, -7), (331, 7), (321, 18), (306, 20), (291, 9)])
    rim_prof = K.mm([(278, -8), (293, -10), (293, 10), (278, 8)])
    parts = []
    for x in (-1.310, -.285):
        parts.append(K.move(K.revolve('tyre', tyre_prof, black, 40), (x, 2.250, -.549), (90, 0, 0)))
        parts.append(K.move(K.revolve('rim', rim_prof, alloy, 40), (x, 2.250, -.549), (90, 0, 0)))
        parts.append(K.tube('hub', 0, .023, 0, .100, alloy, 10, (x, 2.300, -.549), (90, 0, 0)))
        spokes = []
        for i in range(20):
            a = i*pi/10
            path = [(x+.019*cos(a), 2.250+(-1)**i*.029, -.549+.019*sin(a)), (x+.280*cos(a), 2.250, -.549+.280*sin(a))]
            spokes.append(K.sweep('wire', path, K.circle(.0015, 4), alloy, (0, 1, 0)))
        parts.append(K.group('spokes', spokes))
    front, back, seat, head, crank = (-1310, -549), (-285, -549), (-605, -116), (-1090, -55), (-720, -615)
    frame = [(front, head, 19, blue), (head, crank, 25, blue), (seat, head, 16, blue),
             (seat, crank, 17, blue), (back, crank, 12, blue), (back, seat, 11, blue),
             (seat, (-557, 83), 14, alloy), (head, (-1041, 76), 17, alloy), ((-1041, 76), (-1167, 76), 16, black)]
    for a, b, r, mat in frame:
        parts.append(K.sweep('tube', [(x*.001, 2.25, z*.001) for x, z in (a, b)], K.circle(r*.001, 8), mat, (0, 1, 0)))
    parts += [K.box('saddle', (-.689, 2.178, .076), (-.445, 2.322, .134), black, .026, 2),
              K.tube('handlebars', 0, .017, 0, .500, black, 12, (-1.160, 2.500, .076), (90, 0, 0)),
              K.tube('crank', 0, .086, .030, .045, black, 24, (-.720, 2.250, -.615), (90, 0, 0))]
    return parts


@K.model
def processor_kitchen_room():
    """Kitchen room with serving hatch, shelves, study desk, bicycle and lighting."""
    paint = material('plaster', (.81, .776, .74), .85)
    white = material('wall_tile', (.905, .895, .89), .175)
    black = material('iron', (.08, .076, .09), .42)
    maple = material('maple', (.59, .413, .266), .51)
    floor = material('boards', (.69, .571, .438), .43)
    parts = [K.box(n, K.mm(lo), K.mm(hi), m, r*.001, 2) for n, lo, hi, m, r in [
        ('floor', (-2200, -2400, -990), (2200, 2860, -880), floor, 0),
        ('ceiling', (-2200, -2400, 1700), (2200, 2860, 1820), paint, 0),
        ('back', (-2200, 2760, -880), (2200, 2860, 1700), paint, 0),
        ('front', (-2200, -2400, -880), (2200, -2260, 1700), paint, 0),
        ('left', (-2200, -2260, -880), (-2060, 2760, 1700), paint, 0),
        ('right', (2060, -2260, -880), (2200, 2760, 1700), paint, 0),
        ('pier', (-2060, 216, 531), (-536, 348, 1700), paint, 0),
        ('reveal', (-2060, 216, -880), (-1360, 348, 531), paint, 0),
        ('lintel', (-536, 216, 1210), (2060, 348, 1700), paint, 0),
        ('shelf', (-1290, 6, 663), (-559, 216, 692), maple, 4),
    ]]
    parts.extend(sockets(white, black))
    for x in (-1.189, -.650):
        parts.append(K.box('brace', (x-.011, .205, .532), (x+.011, .216, .663), black, .002, 2))
        parts.append(K.box('support', (x-.011, .043, .652), (x+.011, .205, .663), black, .002, 2))
    parts.append(K.box('bookcase', (.550, 2.590, -.880), (1.450, 2.700, .950), black))
    for x in (.550, 1.432):
        parts.append(K.box('side', (x, 2.316, -.880), (x+.018, 2.590, .950), maple))
    colors = [material('book'+str(i), c, .59) for i, c in enumerate(
        [(.48, .15, .11), (.26, .37, .45), (.73, .54, .26), (.69, .665, .59), (.18, .23, .23)])]
    rng = np.random.default_rng(690)
    for z in range(-850, 950, 350):
        parts.append(K.box('shelf', K.mm((568, 2316, z)), K.mm((1432, 2590, z+22)), maple))
        x = 570
        while x < 1350:
            w, h = rng.integers(39, 81), rng.integers(195, 302)
            parts.append(K.box('book', K.mm((x, rng.integers(2320, 2370), z+22)),
                               K.mm((x+w, 2570, z+h)), colors[rng.integers(5)]))
            x += w+4
    parts.extend(study(black, white, maple, colors))
    parts.extend(bicycle(black))
    cool = material('skylight', (.77, .88, 1.), .62, emit=14.)
    warm = material('downlight', (1., .933, .89), .55, emit=39.)
    for x in (-.385, .675):
        parts.append(K.box('sky', (x-.265, .445, 1.678), (x+.265, 1.340, 1.698), cool))
    for x, y in ((-.450, -.534), (.722, -.331), (0, 1.850)):
        parts.append(K.box('spot', (x-.112, y-.112, 1.635), (x+.112, y+.112, 1.699), warm))
    return [K.move(p, (0, 0, .88)) for p in parts]
