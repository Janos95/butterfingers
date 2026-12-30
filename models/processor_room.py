"""Through the serving hatch in HD-EPIC P01-20240203-132119.
The warm stave top, press and microwave are from 690 and 773–785 s.
Unseen details and distances to the sides are estimates. Dimensions in mm.
"""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
from models.kit import model
from models.processor_labels import ink, write
from models.processor_and_chess import mm


def material(name, color, rough=.4, metal=0., **kw):
    return K.material('c3_'+name, color, rough, metal, **kw)


def box(name, lo, hi, mat, r=0, n=2):
    return K.box(name, np.array(lo)/1000, np.array(hi)/1000, mat, r/1000, n)


def turn(name, at, profile, mat, n=32, rot=(0, 0, 0)):
    return K.move(K.revolve(name, mm(profile), mat, n), np.array(at)/1000, rot)


def oak():
    """A metre square of edge-glued staves. Each has its own growth rings
    cut at a different angle, with flecks, pores and fine cross-grain wear.
    """
    rng = np.random.default_rng(132119)
    n = 2048
    rgb = np.empty((n, n, 3))
    for row in range(32):
        y, x = np.mgrid[:64, :n]
        phase = rng.uniform(0, 2*pi, 6)
        h = (y+3*np.sin(x*.014+phase[0])+9*np.sin(x*.004+phase[1])+
             1.4*np.sin(x*.031+phase[2]+y*.1)+.35*np.sin(x*.09+phase[4]))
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
    for i in range(840):
        x, y = rng.integers(0, n, 2)
        d.line((x, y, x+rng.normal(0, 39), y+rng.normal(0, 34)), (241, 200, 161, 19))
    path = K.TEX/'c3_oak.jpg'
    im.save(path, quality=94)
    return material('oak', (1, 1, 1), .345, image=path)


def woodwork(wood, white, trim):
    # Keep the two original support meshes including their radiused edges.
    parts = [K.box_uv(box('top', (-750, -300, -38), (750, 208, 0), wood, 2), 1.08),
             K.box_uv(box('ledge', (-750, 200, 30), (750, 750, 60), wood, 2), 1.08),
             box('riser', (-749, 204, -880), (749, 740, 30), trim),
             box('base', (-731, -250, -783), (731, 204, -38), trim),
             box('plinth', (-727, -206, -880), (727, 203, -783), trim)]
    navy = material('lacquer', (.095, .135, .21), .29)
    brass = material('brass', (.71, .50, .28), .32, .75)
    for i in range(8):
        x = i*187.5-750
        parts.append(box('riser_tile', (x+1, 202, .4), (x+186.5, 206, 29.6), white, .8, 1))
    for x in (-487, 0, 487):
        for z, h in ((-780, 570), (-207, 166)):
            parts.append(box('front', (x-242, -270, z), (x+242, -250, z+h), navy, 2))
            parts.append(turn('pull', (x, -270, z+h-61), [(0, 0), (9, 0), (7, 8), (6, 15),
                               (15, 19), (16, 23), (14, 27), (8, 29), (0, 29)], brass, 16, (90, 0, 0)))
    return parts


def press(black, steel):
    """Low clamshell grill with a raised, gently domed, speckled cover."""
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
        return K.loft(name, [[(x, y, z/1000) for x, y in K.oval(0, cy/1000, a/1000, b/1000, b/1000, p, 48)]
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
    for x in (-92, 92):
        for y in (-99, 99):
            parts.append(box('grill_foot', (x-14, y-8, 0), (x+14, y+8, 7), black, 2, 1))
        parts.append(turn('hinge', (x-22, 126, 42), [(0, 0), (16, 0), (16, 44), (0, 44)], resin, 20, (0, 90, 0)))
        parts.append(turn('axle', (x-23, 126, 42), [(0, 0), (6, 0), (6, 46), (0, 46)], steel, 12, (0, 90, 0)))
    parts += [box('latch', (-44, -140, 31), (44, -128, 55), black, 4),
              box('lightwell', (-19, 70, 101), (19, 85, 105), resin, 2)]
    for x, color in ((-8, (.45, .06, .025)), (8, (.09, .27, .14))):
        parts.append(box('lens', (x-5, 73, 104), (x+5, 81, 106), material('lens'+str(x), color, .18), .9))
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
    # Recess the ventilation slots in the side visible from the counter.
    shell = box('oven', (4, 20, 9), (423, 313, 244), steel, 10, 3)
    slots = []
    for k in range(5):
        y = 76+k*41
        for j in range(4 if k in (0, 4) else 9):
            z = 52+j*10
            slots.append(box('slot', (-2, y, z), (13, y+31, z+5), black, 1, 1))
    K.cut(shell, K.group('vents', slots))
    K.paint(shell, liner, lambda p, n: .005 < p.x < .015 and .07 < p.y < .28 and .05 < p.z < .142)
    # Door screen, visible through the dark lacquer of the window.
    y, x = np.mgrid[:384, :640]
    holes = ((x+(y//6%2)*3)%6-3)**2+(y%6-3)**2 < 5
    mesh = np.where(holes[:, :, None], [17, 14, 16], [36, 31, 34])
    grille = ink('grille', Image.fromarray(np.uint8(mesh)), .15, .19)
    screen = box('screen', (38, -4, 46), (295, 2, 203), grille, 2)
    K.fit_uv(screen, (.038, .046), (.295, .203), axes=(0, 2))
    panel = box('switches', (346, 0, 10), (425, 23, 246), microwave_panel(), 3)
    K.fit_uv(panel, (.346, .01), (.425, .246), axes=(0, 2))
    parts = [shell, box('oven_face', (0, 0, 10), (342, 27, 246), door, 5),
             box('glass', (22, -3, 32), (317, 8, 218), liner, 2), screen, panel,
             box('notice', (99, -4.5, 86), (226, -4.05, 151), note),
             box('seal', (340, 4, 13), (349, 22, 243), black)]
    for z in (72, 184):
        for tag, mat, profile in [('recess', black, [(0, -2), (24, -2), (24, 2), (22, 4), (0, 4)]),
                                   ('wheel', door, [(0, 3), (21, 3), (21, 15), (19, 18), (0, 18)])]:
            parts.append(turn(tag, (385, 0, z), profile, mat, 32, (90, 0, 0)))
        parts.append(box('thumb', (366, -25, z-4), (404, -17, z+4), steel, 3))
    for z in (43, 210):
        parts.append(turn('mount', (320, 0, z), [(0, -1), (10, -1), (10, 30), (0, 30)], steel, 16, (90, 0, 0)))
    parts.append(turn('bar', (320, -30, 21), [(0, 0), (8, 0), (9, 1), (9, 210), (8, 211), (0, 211)], door))
    for x in (42, 381):
        for y in (49, 275):
            parts.append(box('foot', (x-13, y-10, 0), (x+13, y+10, 13), black, 3, 1))
    return [K.move(p, (.236, .363, .060)) for p in parts]


def baking():
    bowl = material('mixing', (.91, .91, .915), .235)
    parts = [turn('mixing_bowl', (441, -139, 0), [(0, 4), (53, 4), (54, 0), (60, 0), (61, 4),
                  (64, 9), (81, 21), (99, 45), (110, 79), (114, 104), (115, 119), (118, 121),
                  (121, 121), (122, 123), (121, 125), (114, 125), (111, 122), (110, 104), (106, 79),
                  (95, 47), (78, 24), (59, 11), (42, 8), (0, 8)], bowl, 56)]
    # Dimpled citrus, with a small recessed button and dried sepals.
    rng = np.random.default_rng(690)
    peel = np.clip(rng.normal(0, 1, (256, 512, 1))*[9, 14, 6]+[234, 97, 22], 0, 255)
    orange = ink('peel', Image.fromarray(np.uint8(peel)), .51)
    green = material('leaf', (.26, .25, .095), .77)
    for x, y in ((392, 92), (466, 122), (388, 163)):
        p = [(0, 1), (9, 0), (18, 3), (27, 10), (33, 19), (35, 31), (34, 42), (30, 52),
             (21, 60), (12, 63), (6, 63), (0, 60)]
        parts += [turn('orange', (x, y, 0), p, orange, 24),
                  turn('calyx', (x, y, 61), [(0, 0), (6, 1), (3, 2), (1, 4), (0, 4)], green, 9)]
    # Paper towel roll and cardboard core.
    paper = material('paper', (.88, .868, .82), .81)
    parts += [turn('roll', (571, 501, 306), [(21, 0), (56, 0), (56, 224), (55, 225), (21, 225)], paper, 48),
              turn('core', (571, 501, 306), [(19, 0), (21, 0), (21, 224), (19, 224)],
                   material('brown', (.44, .319, .21), .76))]
    return parts


def tins(steel, black):
    """The red canister, the squat ring-pull can and the wrapped ingredients."""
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
    parts = [turn('tin', (-395, 126, 0), [(0, 0), (35, 0), (36, 3), (36, 100), (35, 102), (0, 102)], label, 36),
             turn('cap', (-395, 126, 0), [(0, 96), (37.5, 96), (37.5, 104), (36, 106),
                                       (34, 106), (33, 104), (0, 104)], black, 36),
             turn('can', (-280, 129, 0), [(0, 0), (38, 0), (39, 2), (38, 4), (38, 41), (39, 43), (39, 45),
                   (37, 45), (36, 43), (34, 43), (32, 42), (28, 42), (27, 43), (0, 43)], steel, 40),
             turn('pull_tab', (-280, 117, 43), [(5, 0), (8, 0), (9, 1), (7, 2), (5, 2)], steel, 16)]
    coral = material('coral', (.69, .136, .094), .5)
    K.paint(parts[-2], coral, lambda p, n: .004 < p.z < .041)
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
            for i in range(6):
                end = x+rng.integers(6, 27)
                d.line((x, y, end, y), navy, 3)
                x = end+4
    for x in range(514, 684, 4):
        d.line((x, 72, x, 171), (35, 31, 35), int(rng.integers(1, 4)))
    write(d, (599, 186), '5  018670  012311', 16, navy)
    wrapper = ink('wrapper', im, .53)
    loops = []
    for x, w, z in [(-111, 57, 1), (-101, 56, 2), (-88, 54, 14), (-60, 54, 17),
                    (3, 54, 16), (69, 55, 17), (89, 54, 14), (100, 56, 1), (110, 56, 1)]:
        loops.append([(x/1e3, y/1e3, (17+h)/1e3) for y, h in K.rounded_rect((-w, -z), (w, z), min(6, z*.8), 2)])
    package = K.loft('packet', loops, wrapper)
    K.fit_uv(package, (-.111, -.058), (.111, .058))
    parts.append(K.move(package, (-.318, -.044, 0), (0, 0, -69)))
    return parts


@model
def processor_room_counter():
    white, trim = material('tile', (.893, .87, .838), .24), material('grout', (.24, .218, .203), .81)
    steel = material('steel', (.64, .63, .615), .37, .64)
    black = material('bakelite', (.053, .051, .068), .31)
    return (woodwork(oak(), white, trim)+press(black, steel)+microwave(black, steel)
            +baking()+tins(steel, black))


def sockets(white, black):
    """Running-bond splashback with a pair of switched wall sockets."""
    grout = material('joint', (.32, .305, .29), .8)
    parts = [box('mortar', (-1360, 216, 60.2), (-536, 348, 532), grout)]
    for j in range(5):
        for i in range(4+j%2):
            x = -1360+206*i-103*(j%2)
            parts.append(box('subway', (max(x, -1360)+1.4, 205, max(60.2, j*106+1.5)),
                             (min(x+206, -536)-1.4, 217, j*106+104.5), white, 2, 1))
    ivory = material('ivory', (.91, .894, .863), .33)
    parts.append(box('socket', (-744, 194, 181), (-598, 207, 266), ivory, 3))
    for x in (-708, -634):
        parts.append(box('switch', (x-6, 191, 242), (x+6, 196, 258), ivory, 1, 1))
        for a, b, w, h in ((-11, 205, 4, 7), (11, 205, 4, 7), (0, 227, 7, 4)):
            parts.append(box('slot', (x+a-w/2, 193.6, b-h/2), (x+a+w/2, 195, b+h/2), black))
    for x in (-736, -606):
        parts.append(turn('screw', (x, 195, 223), [(0, 0), (3, 0), (3, 1.9), (0, 2)],
                          material('zinc', (.53, .51, .47), .37, .7), 10, (90, 0, 0)))
    return parts


def study(black, white, maple, colors):
    """White trestles, screen, open laptop and a short stack of books."""
    parts = [box('desk', (-156, 1790, -142), (1144, 2430, -105), maple, 4)]
    for x in (-110, 1040):
        parts.extend([box('leg', (x, 2020, -848), (x+58, 2110, -142), white, 3, 1),
                      box('foot', (x-8, 1802, -880), (x+66, 2400, -844), white, 5, 1)])
    silver = material('desk_metal', (.56, .55, .54), .43, .5)
    parts += [box('stand', (380, 2110, -105), (670, 2300, -94), silver),
              box('post', (499, 2180, -95), (550, 2227, 80), silver),
              box('display', (252, 2150, 7), (802, 2200, 330), black, 12),
              box('screen', (265, 2145, 31), (789, 2151, 318), colors[-1]),
              box('laptop', (281, 1839, -105), (631, 2070, -90), silver, 5, 1),
              K.move(box('lid', (-175, 0, 0), (175, 12, 239), silver, 5), (.456, 2.066, -.09), (-15, 0, 0)),
              turn('pot', (64, 2060, -105), [(0, 0), (43, 0), (46, 112), (42, 112), (39, 6), (0, 6)], white, 20)]
    for i in range(6):
        parts.append(turn('pen', (46+i*7, 2053+i*3, -90), [(0, 0), (5, 0), (5, 149+i*6), (0, 149+i*6)],
                          colors[i%5], 6, (i*5-11, i*4-12, 0)))
        parts.append(K.move(box('notebook', (-120, -90, 0), (120, 90, 26), colors[i%5], 3, 1),
                            (.927, 1.95, -.105+.026*i), (0, 0, 7*i-15)))
    return parts


def bicycle(black):
    """Blue bicycle along the back wall. Tubes and spokes share the mesh."""
    blue = material('enamel', (.055, .22, .505), .26, .36)
    alloy = material('alloy', (.57, .585, .61), .31, .77)
    parts = []
    for x in (-1310, -285):
        parts.append(turn('tyre', (x, 2250, -549), [(291, -9), (306, -20), (321, -18), (331, -7),
                          (331, 7), (321, 18), (306, 20), (291, 9)], black, 40, (90, 0, 0)))
        parts.append(turn('rim', (x, 2250, -549), [(278, -8), (293, -10), (293, 10), (278, 8)],
                          alloy, 40, (90, 0, 0)))
        parts.append(turn('hub', (x, 2300, -549), [(0, 0), (23, 0), (23, 100), (0, 100)], alloy, 10, (90, 0, 0)))
        spokes = []
        for i in range(20):
            a = i*pi/10
            path = [(x+19*cos(a), 2250+(-1)**i*29, -549+19*sin(a)), (x+280*cos(a), 2250, -549+280*sin(a))]
            spokes.append(K.sweep('wire', np.array(path)/1000, K.circle(.0015, 4), alloy, (0, 1, 0)))
        parts.append(K.group('spokes', spokes))
    front, back, seat, head, crank = (-1310, -549), (-285, -549), (-605, -116), (-1090, -55), (-720, -615)
    for a, b, r, mat in [(front, head, 19, blue), (head, crank, 25, blue), (seat, head, 16, blue),
                         (seat, crank, 17, blue), (back, crank, 12, blue), (back, seat, 11, blue),
                         (seat, (-557, 83), 14, alloy), (head, (-1041, 76), 17, alloy),
                         ((-1041, 76), (-1167, 76), 16, black)]:
        path = [(x/1000, 2.25, z/1000) for x, z in (a, b)]
        parts.append(K.sweep('tube', path, K.circle(r/1000, 8), mat, (0, 1, 0)))
    parts += [box('saddle', (-689, 2178, 76), (-445, 2322, 134), black, 26, 2),
              turn('handlebars', (-1160, 2500, 76), [(0, 0), (17, 0), (17, 500), (0, 500)], black, 12, (90, 0, 0)),
              turn('crank', (-720, 2250, -615), [(0, 30), (86, 30), (86, 45), (0, 45)], black, 24, (90, 0, 0))]
    return parts


@model
def processor_kitchen_room():
    """Kitchen counter datum. Warm downlights in front, cool skylights beyond."""
    paint = material('plaster', (.81, .776, .74), .85)
    white = material('wall_tile', (.905, .895, .89), .175)
    black = material('iron', (.08, .076, .09), .42)
    maple = material('maple', (.59, .413, .266), .51)
    floor = material('boards', (.69, .571, .438), .43)
    parts = [box('floor', (-2200, -2400, -990), (2200, 2860, -880), floor),
             box('ceiling', (-2200, -2400, 1700), (2200, 2860, 1820), paint),
             box('back', (-2200, 2760, -880), (2200, 2860, 1700), paint),
             box('front', (-2200, -2400, -880), (2200, -2260, 1700), paint),
             box('left', (-2200, -2260, -880), (-2060, 2760, 1700), paint),
             box('right', (2060, -2260, -880), (2200, 2760, 1700), paint),
             box('pier', (-2060, 216, 531), (-536, 348, 1700), paint),
             box('reveal', (-2060, 216, -880), (-1360, 348, 531), paint),
             box('lintel', (-536, 216, 1210), (2060, 348, 1700), paint),
             box('shelf', (-1290, 6, 663), (-559, 216, 692), maple, 4)]
    parts.extend(sockets(white, black))
    for x in (-1189, -650):
        parts.append(box('brace', (x-11, 205, 532), (x+11, 216, 663), black, 2))
        parts.append(box('support', (x-11, 43, 652), (x+11, 205, 663), black, 2))
    # The bookcase and desk beyond the hatch are distant, mainly reflected.
    parts.append(box('bookcase', (550, 2590, -880), (1450, 2700, 950), black))
    for x in (550, 1432):
        parts.append(box('side', (x, 2316, -880), (x+18, 2590, 950), maple))
    colors = [material('book'+str(i), c, .59) for i, c in enumerate(
        [(.48, .15, .11), (.26, .37, .45), (.73, .54, .26), (.69, .665, .59), (.18, .23, .23)])]
    rng = np.random.default_rng(690)
    for z in range(-850, 950, 350):
        parts.append(box('shelf', (568, 2316, z), (1432, 2590, z+22), maple))
        x = 570
        while x < 1350:
            w, h = rng.integers(39, 81), rng.integers(195, 302)
            parts.append(box('book', (x, rng.integers(2320, 2370), z+22),
                             (x+w, 2570, z+h), colors[rng.integers(5)]))
            x += w+4
    parts.extend(study(black, white, maple, colors))
    parts.extend(bicycle(black))
    cool = material('skylight', (.77, .88, 1.), .62, emit=14.)
    warm = material('downlight', (1., .933, .89), .55, emit=39.)
    for x in (-385, 675):
        parts.append(box('sky', (x-265, 445, 1678), (x+265, 1340, 1698), cool))
    for x, y in ((-450, -534), (722, -331), (0, 1850)):
        parts.append(box('spot', (x-112, y-112, 1635), (x+112, y+112, 1699), warm))
    return [K.move(p, (0, 0, .88)) for p in parts]
