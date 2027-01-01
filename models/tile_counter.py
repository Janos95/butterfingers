"""Toaster oven kitchen in DROID TRI+52ca9b6a+2023-10-23-11h-28m-00s (CC BY 4.0).

The loose items are in tray_table.py. All prints generated here.
"""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K


def _print(name, im, rough=.35, metal=0.):
    path = K.TEX/f'tray_table_{name}.png'
    im.save(path)
    return K.material(f'tray_table_{name}', rough=rough, metal=metal, image=path)


def _label(draw, at, text, size, ink, serif=False):
    family = 'DejaVuSerif' if serif else 'DejaVuSans'
    font = ImageFont.truetype(f'/usr/share/fonts/truetype/dejavu/{family}.ttf', size)
    draw.text(at, text, fill=ink, font=font, anchor='mm')


def _noise(n, size, seed):
    v = np.random.default_rng(seed).standard_normal((n, n)).astype('f')
    return np.asarray(Image.fromarray(v).resize((size, size), Image.Resampling.BICUBIC))


def lining():
    # Galvanized lining, browned towards the two ends, brushed across its width.
    y, x = np.mgrid[:512, :512]/512
    stain = np.clip(_noise(16, 512, 73)*.1 + (2*x-1)**6 + .3*(2*y-1)**6, 0, 1)
    shade = 94 + 5*_noise(12, 512, 54) + 3*_noise(512, 512, 4) + 2*_noise(512, 512, 9)[:, :1]
    im = shade[..., None] - stain[..., None]*[17, 32, 48]
    return _print('lining', Image.fromarray(im.astype('uint8')), .58, .36)


def panel(side):
    # Front print on the enamel fascia, 8 pixels/mm. Wording inferred.
    im = Image.new('RGB', (456, 1384), '#eeede1')
    d = ImageDraw.Draw(im)
    ink = '#493e32'
    for z, words, heading in [(336, ['WARM', '200', '250', '300', '350', '400', '450', 'BROIL'], 'TEMP  °F'),
                              (1000, ['ON', 'OFF', '5', '10', '15', '20', '25', '30'], 'TIMER')]:
        _label(d, (84, z-255), heading, 27, ink)
        for i in range(29):
            a = radians(-140+i*10)
            def point(r):
                return (226+r*sin(a), z-r*cos(a))
            d.line([point(149), point(168 if i % 4 == 0 else 156)], ink, 5 if i % 4 == 0 else 3)
            if i % 4 == 0:
                _label(d, point(191), words[i//4], 21, ink)
    _label(d, (337, 66), 'POWER', 25, ink)
    _label(d, (227, 1250), 'TOAST', 23, ink)
    for i, color in enumerate(['#e3c274', '#bf8744', '#733611']):
        x = 172+55*i
        d.rounded_rectangle([x, 1284, x+26, 1306], 4, fill=color, outline=ink, width=2)
    # The blade passes within millimetres. The enamel is printed directly.
    K.paint(side, _print('fascia', im, .56), lambda c, n: n.y < -.99)
    K.fit_uv(side, (.279, .024), (.336, .197), (0, 2))


def _controls(white, black):
    p = []
    for i, (z, a) in enumerate(((.155, -34), (.072, 87))):
        x = .30725
        knob = K.revolve(f'dial_{i}', [(0, 0), (.018, 0), (.019, .0012), (.0186, .011),
                                        (.0179, .012), (.016, .0127), (0, .013)], white, 32)
        p.append(K.move(knob, (x, -.001, z), (90, 0, 0)))
        tab = K.extrude(f'grip_{i}', K.rounded_rect((-.019, -.0055), (.019, .0055), .005, 5),
                        -.022, -.013, white, .0014, 2, 'xzy')
        p.append(K.move(tab, (x, 0, z), (0, a, 0)))
        p.append(K.move(K.revolve(f'collar_{i}', [(0, 0), (.018, 0), (.018, .001), (0, .001)], black, 20),
                        (x, 0, z), (90, 0, 0)))
    for name, m, y, r in [('bezel', black, 0, .009), ('lens', K.material('tray_table_pilot', (.47, .063, .02), .15), -.001, .0076)]:
        ob = K.revolve(name, [(0, 0), (r, 0), (r*.93, .001), (r*.72, .0015), (0, .0018)], m, 16)
        for v in ob.data.vertices:
            v.co.y *= .53
        p.append(K.move(ob, (.321, y, .182), (90, 0, 0)))
    return p


def _door(white, brass, chrome):
    glass = K.material('tray_table_tempered', (.951, .972, .961), .069, clear=.97)
    edge = K.material('tray_table_polished_edge', (.40, .475, .446), .14, clear=.77)
    pane = K.box('pane', (.013, -.162, .034), (.280, -.012, .038), glass)
    K.paint(pane, edge, lambda c, n: abs(n.z) < .5)
    p = [pane, K.box('sill', (.018, -.0115, .030), (.281, -.0002, .042), brass, .002, 2)]
    # Bow curves down to rest on the counter. Screw bosses on the inside of the glass.
    bow = [(.051, .0338), (.057, .025), (.072, .016), (.098, .006), (.125, .0008),
           (.149, .0002), (.174, .0008), (.201, .006), (.227, .016), (.242, .025), (.248, .0338)]
    p.append(K.extrude('bow', bow, -.160, -.146, white, .0018, 3, 'xzy'))
    p.append(K.extrude('rail', K.rounded_rect((.051, -.160), (.248, -.146), .0068, 6),
                       .038, .0425, white, .0016, 1))
    for i, x in enumerate((.092, .207)):
        for name, r, z, h, m in [('boss', .0064, .038, .0049, white), ('head', .003, .0429, .001, chrome)]:
            p.append(K.move(K.revolve(f'{name}_{i}', [(0, 0), (r, 0), (r, h*.7), (r*.8, h), (0, h)], m, 16),
                            (x, -.148, z)))
    # Both clamps bear on the outer edge of the pane, clear of the chamber.
    for i, x in enumerate((.015, .2805)):
        p.append(K.extrude(f'strap_{i}', [(-.046, .0381), (-.006, .0381), (.001, .046),
                                          (-.005, .052), (-.024, .043), (-.046, .041)], x-.003, x+.003, brass, axes='yzx'))
        p.append(K.move(K.revolve(f'pivot_{i}', [(0, 0), (.005, 0), (.005, .010), (0, .010)], chrome, 20),
                        (x-(.007 if i == 0 else .003), -.0055, .046), (0, 90, 0)))
        p.append(K.box(f'clamp_{i}', (x-.003, -.046, .031), (x+.003, -.010, .034), brass, .0005, 1))
    return p


def fittings(white, brass, chrome):
    rubber = K.material('tray_table_rubber', (.085, .078, .069), .47)
    red = K.material('tray_table_lacquer', (.625, .064, .039), .28)
    p = _controls(white, rubber) + _door(white, brass, chrome)
    p += [K.box('jamb', (0, -.004, .024), (.020, -.0002, .197), white, .0017, 1),
          K.box('head', (.001, -.004, .1972), (.335, 0, .205), white, .0016, 1),
          K.box('crumb_tray', (.021, -.003, .024), (.278, -.0001, .0459), white, .0012, 1),
          K.box('tray_lip', (.031, -.005, .041), (.269, -.0031, .045), brass, .0007, 1),
          K.box('plinth', (.013, .011, .018), (.328, .218, .0239), rubber, .002, 1)]
    for i, (x, y) in enumerate(((.025, .03), (.311, .03), (.025, .2), (.311, .2))):
        foot = K.revolve(f'foot_{i}', [(0, 0), (.009, 0), (.010, .001), (.011, .014),
                                       (.013, .015), (.013, .018), (0, .018)], rubber, 10)
        p.append(K.move(foot, (x, y, 0)))

    # The folded side skin stands away from a dark inner baffle. Two rows of punched slots.
    side = K.box('vent_panel', (.338, .004, .025), (.3392, .221, .200), white, .00045, 2)
    punches = []
    for z in (.058, .151):
        for j in range(11):
            y = .042+j*.014
            punches.append(K.extrude('punch', K.rounded_rect((y, z), (y+.004, z+.024), .0019, 1),
                                     .3365, .341, white, axes='yzx'))
    p.append(K.cut(side, K.group('punches', punches)))
    p.extend([K.box('baffle', (.3361, .035, .05), (.3366, .2, .18), rubber),
              K.box('fold', (.332, .004, .2001), (.3392, .221, .204), white, .001, 1),
              K.box('return', (.336, .0002, .025), (.339, .0039, .200), white, .0009, 1)])
    for i, (y, z) in enumerate(((.015, .037), (.21, .037), (.015, .188), (.21, .188))):
        screw = K.revolve(f'screw_{i}', [(0, 0), (.0033, 0), (.0033, .0007), (.002, .0016), (0, .0016)], chrome, 12)
        p.append(K.move(screw, (.3392, y, z), (0, 90, 0)))
    path = [(.286, .225, .035), (.32, .25, .053), (.365, .246, .062), (.389, .204, .042),
            (.391, .147, .01), (.373, .104, .0036), (.35, .1, .0036), (.32, .129, .0036)]
    p.append(K.sweep('cord', K.smooth(path, 3), K.circle(.0032, 7), rubber, (.5, .1, 1)))
    p.append(K.box('plug', (.297, .124, .0002), (.323, .15, .014), rubber, .002, 1))

    # Red canister on the roof, rolled lip and a small recessed pull.
    lid = K.material('tray_table_lid', (.68, .103, .074), .25)
    # Dark red circular print on the front of the tin.
    enamel = Image.new('RGB', (688, 114), '#9f100a')
    ImageDraw.Draw(enamel).ellipse((496, 31, 540, 75), fill='#780d09')
    red_print = _print('tin', enamel, .29)
    for name, z, m, profile in [
        ('tin', .205, red_print, [(0, 0), (.051, 0), (.054, .001), (.055, .003), (.055, .047), (0, .047)]),
        ('lid', .2522, lid, [(0, 0), (.0555, 0), (.056, .001), (.056, .011), (.054, .013), (.049, .013),
                             (.047, .012), (0, .012)]),
        ('pull', .2642, red, [(0, 0), (.022, 0), (.023, .002), (.023, .009), (.022, .010), (.019, .010),
                             (.018, .008), (0, .008)])]:
        part = K.revolve(name, profile, m, 32 if name == 'pull' else 44)
        if name == 'tin':
            # The side occupies just the centre third of the revolved profile UV.
            for loop in part.data.uv_layers.active.data:
                loop.uv.y = .5 + (loop.uv.y-.5)*2.6
        p.append(K.move(part, (.242, .111, z)))
    return p


OVEN = dict(w=.336, d=.225, h=.205, x0=.022, x1=.277, z0=.046, z1=.193, rack=.070)


@K.model
def tile_white_oven():
    """White toaster oven, its glass door folded down before it, everything fixed. Origin: the lower left corner of its front, on the counter; x to the right, y goes into it. The wire rack's top is 70 mm above the counter.
    The height of the rack from the pictures, +-5; what is in the dark behind, and the wires' number, are guesses."""
    w, d, h, x0, x1, z0, z1, rack = OVEN.values()
    white = K.material('tray_table_oven_white', (.912, .915, .89), .56)
    frame = K.material('tray_table_oven_frame', (.70, .63, .48), .38, .3)
    wire = K.material('tray_table_wire', (.75, .73, .69), .22, .85)
    dark = lining()
    f = .024
    p = [K.box('left', (0, 0, f), (x0-.002, d, h-.0082), white), K.box('right', (x1+.002, 0, f), (w, d, h-.0082), white),
         K.box('roof', (0, 0, h-.008), (w, d, h), white, .003, 2),
         K.box('bottom', (x0-.0018, 0, f), (x1+.0018, d, z0), frame),
         K.box('back', (x0-.0018, d-.010, z0+.0002), (x1+.0018, d, h-.0082), white), K.box('lintel', (x0-.0018, 0, z1), (x1+.0018, .012, h-.0082), frame)]
    p += [K.box('in_left', (x0-.0018, .003, z0+.0002), (x0, d-.0102, h-.0084), dark),
          K.box('in_right', (x1, .003, z0+.0002), (x1+.0018, d-.0102, h-.0084), dark),
          K.box('in_back', (x0+.0002, d-.0120, z0+.0002), (x1-.0002, d-.0102, h-.0084), dark),
          K.box('in_floor', (x0+.0002, .003, z0+.0002), (x1-.0002, d-.0122, z0+.0014), dark)]
    r = .0013
    ys, ye = .012, d-.0140
    p += [K.box(f'wire_{i}', (x-r, ys, rack-2*r), (x+r, ye, rack), wire) for i, x in enumerate(np.linspace(x0+.012, x1-.012, 14))]
    p += [K.box(f'bar_{i}', (x0+.0004, y-.002, rack-2*r-.0042), (x1-.0004, y+.002, rack-2*r-.0002), wire) for i, y in enumerate((.014, .110, d-.018))]
    for ob in p:
        if ob.name == 'right':
            panel(ob)
        elif ob.name.startswith('in_'):
            K.box_uv(ob, .255)
    return p + fittings(white, frame, wire)


def _dial():
    y, x = np.mgrid[:640, :640]-320
    r = np.hypot(y, x)
    patina = 3*_noise(25, 640, 109) + 2*_noise(640, 640, 12) - 45*(r/324)**4
    im = Image.fromarray(np.clip(patina[..., None]+[202, 187, 161], 0, 255).astype('uint8'))
    d = ImageDraw.Draw(im)
    ink = '#392820'
    for k in (295, 271, 269, 191):
        d.ellipse((320-k, 320-k, 320+k, 320+k), outline='#73563c', width=2)
    for i in range(60):
        a = i*pi/30
        def point(r):
            return 320+r*sin(a), 320-r*cos(a)
        d.line((point(290), point(272 if i % 5 else 264)), ink, 2 if i % 5 else 5)
    for i, roman in enumerate('XII I II III IV V VI VII VIII IX X XI'.split()):
        letter = Image.new('RGBA', (152, 72))
        _label(ImageDraw.Draw(letter), (76, 36), roman, 58, ink, serif=True)
        letter = letter.resize((96, 72)).rotate(-30*i, expand=True, resample=Image.Resampling.BICUBIC)
        im.paste(letter, (round(320+225*sin(i*pi/6)-letter.width/2), round(320-225*cos(i*pi/6)-letter.height/2)), letter)
    _label(d, (320, 220), 'QUARTZ', 16, ink, True)
    _label(d, (320, 433), '•••', 14, ink)
    return _print('parchment', im, .56)


def _clock():
    # Curled ends of the four pieces of steam above a black coffee cup.
    black = K.material('tray_table_coffee', (.079, .054, .053), .25, .2)
    iron = K.material('tray_table_iron', (.13, .11, .106), .27, .55)
    gold = K.material('tray_table_bead', (.52, .36, .17), .24, .75)
    p = [K.loft('saucer', [[(x, y, z) for x, y in K.oval(0, 0, a, b, b, n=28)]
                          for a, b, z in [(.079, .033, 0), (.12, .051, .017), (.12, .051, .021),
                                          (.113, .047, .022), (.084, .04, .014)]], black)]
    half = [(0, .013), (.052, .013), (.068, .021), (.083, .04), (.098, .078), (.106, .124),
            (.107, .151), (.105, .166), (.100, .175), (.094, .179), (.084, .182), (.053, .185)]
    outline = half+[(0, .186)]+[(-x, z) for x, z in half[:0:-1]]
    p.append(K.loft('case', [[(x*s, y, .1+(z-.1)*s) for x, z in outline]
                            for y, s in [(-.033, .93), (-.03, .98), (-.021, 1), (.025, 1), (.034, .94)]], black))
    handle = [(.103, .147), (.134, .155), (.144, .137), (.128, .104), (.086, .075)]
    p.append(K.sweep('loop', K.smooth([(x, 0, z) for x, z in handle], 4), K.circle(.008, 8), iron, (0, 1, 0)))
    for i, x in enumerate((-.086, -.034, .017, .066)):
        s = 1 if i < 2 else -1
        spiral = [(x, -.002, .18), (x+.003*s, -.002, .192)]
        for a in np.linspace(0, 2.35*pi, 26):
            r = (.017-.00155*a)*(1 if i in (0, 3) else .78)
            spiral.append((x+s*(.011+r*sin(a-.5)), -.002, .211+.010*(i in (0, 3))-r*cos(a-.5)))
        p.append(K.sweep(f'curl_{i}', spiral, [(-.005, -.002), (.005, -.002), (.005, .002), (-.005, .002)], iron, (0, 1, 0)))
    for name, m, profile in [
        ('bezel', iron, [(.074, .033), (.081, .033), (.081, .036), (.078, .039), (.074, .039)]),
        ('bead', gold, [(.073, .035), (.074, .035), (.074, .038), (.073, .038)]),
        ('dial', _dial(), [(0, .033), (.074, .033), (.074, .034), (0, .034)])]:
        part = K.revolve(name, profile, m, 44)
        if name == 'dial':
            K.fit_uv(part, (-.074, -.074), (.074, .074))
        p.append(K.move(part, (0, 0, .099), (90, 0, 0)))
    for name, length, w, angle, y in [('hour', .048, .004, -92, -.035), ('minute', .066, .002, -5, -.036)]:
        hand = K.extrude(name, [(-w, -.009), (w, -.009), (.43*w, length-.017), (1.5*w, length-.011),
                               (0, length), (-1.5*w, length-.011), (-.43*w, length-.017)], y, y+.0007, black, axes='xzy')
        p.append(K.move(hand, (0, 0, .099), (0, angle, 0)))
    p.append(K.move(K.revolve('pin', [(0, 0), (.004, 0), (.003, .004), (0, .004)], gold, 18), (0, -.034, .099), (90, 0, 0)))
    second = [(.002, -.0367, .099), (.015, -.0367, .098), (.021, -.0367, .095), (.026, -.0367, .096),
              (.034, -.0367, .091), (.041, -.0367, .091), (.047, -.0367, .087)]
    for t in np.linspace(0, 4*pi, 23):
        r = .007-.00046*t
        second.append((.052-r*cos(t), -.0367, .081+r*sin(t)))
    p.append(K.sweep('seconds', second, K.circle(.00081, 4), iron, (0, 1, 0)))
    return [K.move(ob, (.526, .552, .0001), (0, 0, -7)) for ob in p]


def _wrapper():
    # Mint packets with little scattered nuts and lettering, no legible brand.
    im = Image.new('RGB', (512, 384), '#42bf89')
    d = ImageDraw.Draw(im)
    for i in range(0, 36, 4):
        for x in [i, 511-i]:
            d.line((x, 0, x, 384), fill='#269763', width=2)
    for x, y, angle in ((112, 105, 40), (137, 267, -30), (372, 127, 112), (310, 295, -34), (408, 230, 91)):
        nut = Image.new('RGBA', (58, 74))
        a = ImageDraw.Draw(nut)
        a.ellipse((12, 6, 43, 64), fill='#914d2c', outline='#eee1bc', width=3)
        a.arc((21, 12, 38, 57), 111, 236, '#db9950', 4)
        nut = nut.rotate(angle, resample=Image.Resampling.BICUBIC)
        im.paste(nut, (x-29, y-37), nut)
        d.ellipse((x-50, y+15, x-40, y+24), '#ffecc4')
    d.ellipse((207, 102, 305, 200), '#faf0c1')
    d.ellipse((217, 112, 295, 190), '#348452')
    d.arc((233, 123, 279, 177), 40, 243, '#fffddd', width=7)
    _label(d, (256, 221), 'ROASTED', 24, '#fff6da')
    _label(d, (256, 249), 'ALMONDS', 15, '#fff6da')
    return _print('packets', im, .38)


def _snack(i, at, rot, m):
    rng = np.random.default_rng(i+73)
    loops = []
    for u, height in [(-1, .0006), (-.88, .0008), (-.62, .012), (-.4, .019), (-.08, .024),
                      (.21, .022), (.56, .016), (.83, .0013), (1, .0006)]:
        # Fold both faces together at the crimp, keeping a single positive thickness.
        cross = []
        for v in np.linspace(-1, 1, 9):
            x = .052*u + .003*v*v*(1-u*u)
            y = (.038-height*.29)*v
            z = .001 + .003*(u+.4*v)**2 + rng.uniform(0, .0025)
            h = height*(.21+.79*(1-v*v))
            cross.append(((x, y, z), (x, y, z+h)))
        loops.append([a for a, b in cross] + [b for a, b in reversed(cross)])
    bag = K.fit_uv(K.loft(f'pouch_{i}', loops, m), (-.054, -.04), (.056, .04))
    return K.move(bag, (*at, -min(v.co.z for v in bag.data.vertices)+.0001), (0, 0, rot))


@K.model
def counter_clutter():
    """Coffee cup mantel clock and mint green packets behind the plate."""
    m = _wrapper()
    return _clock()+[_snack(i, at, rot, m) for i, (at, rot) in enumerate([
        ((.427, .374), 24), ((.620, .421), -13), ((.717, .358), 48)])]


PITCH = .1128


def _tile(name, color, grout, rough):
    # Three by three tiles per repeat. Ground-in dirt gathers in the mortar.
    n = 768
    y, x = np.mgrid[:n, :n]/256
    fine, cloud = _noise(n, n, 99), _noise(22, n, 27)
    dist = np.minimum(abs(x-np.round(x)), abs(y-np.round(y))) + .0009*fine+.0019*cloud
    join = np.clip((.014-dist)*170, 0, 1)[..., None]
    shades = np.random.default_rng(23).normal(0, 2, (3, 3))[y.astype(int), x.astype(int)]
    face = color+(shades+.85*fine+1.1*cloud-9*np.exp(-((dist-.016)/.004)**2))[..., None]
    seam = grout+(10*fine+9*cloud)[..., None]
    im = Image.fromarray(np.clip(face*(1-join)+seam*join, 0, 255).astype('uint8'))
    return _print(name, im, rough)


def _cabinets(paint, chrome):
    p = [K.box('lower', (-.76, .041, -.815), (1.35, .66, -.041), paint),
         K.box('toe', (-.74, .109, -.8998), (1.34, .655, -.8151), paint),
         K.box('upper', (-.76, .366, .493), (1.35, .660, 1.32), paint, .004, 1),
         K.box('rail', (-.76, .375, .476), (1.35, .402, .4929), paint, .002, 1)]
    for i in range(6):
        x = -.759+.351*i
        for name, y, bottom, top in [('drawer', .041, -.197, -.05), ('door', .041, -.81, -.202),
                                     ('upper', .366, .494, 1.32)]:
            key = f'{name}_{i}'
            # Raised centre with two stepped mouldings around a recessed field.
            if name == 'drawer':
                p.append(K.box(key, (x, y-.02, bottom), (x+.347, y-.0002, top), paint, .003, 1))
            else:
                loops = []
                for d, f in [(0, 0), (0, .016), (.004, .020), (.043, .020), (.053, .012),
                             (.063, .012), (.075, .019), (.080, .020)]:
                    loops.append([(u, y-f, v) for u, v in [(x+d, bottom+d), (x+.347-d, bottom+d),
                                                           (x+.347-d, top-d), (x+d, top-d)]])
                p.append(K.loft(key, loops, paint))
            cx = x+(.173 if name == 'drawer' else (.314 if i % 2 == 0 else .033))
            z = bottom+.05 if name == 'upper' else top-.067
            knob = K.revolve(f'knob_{key}', [(0, 0), (.011, 0), (.005, .012), (.014, .018),
                                             (.015, .023), (.009, .029), (0, .031)], chrome, 10 if i in (2, 3, 4) else 8)
            p.append(K.move(knob, (cx, y-.020, z), (90, 0, 0)))
    return p


def _outlet():
    im = Image.new('RGB', (210, 324), '#e6e5de')
    d = ImageDraw.Draw(im)
    for y in (96, 228):
        d.rounded_rectangle((40, y-56, 170, y+56), radius=39, fill='#f7f5ef', outline='#b5aea2', width=3)
        for x in (85, 125):
            d.rectangle((x-4, y-30, x+4, y-6), '#383634')
        d.rounded_rectangle((96, y+15, 114, y+34), 7, '#47453c')
    d.ellipse((98, 155, 112, 169), fill='#aaaaa5')
    d.line((101, 158, 109, 166), '#49453c', width=2)
    return K.fit_uv(K.box('socket', (-.224, .653, .074), (-.15, .66, .188), _print('socket', im), .003, 2),
                    (-.224, .074), (-.15, .188), (0, 2))


def _sink(tile, edge, paint, chrome):
    # Short return to the left, with a drop-in enamel basin and nickel mixer.
    p = [K.box('sink_base', (-.76, -.96, -.8998), (-.154, .0409, -.186), paint),
         K.box('sink_front', (-.154, -.96, -.81), (-.142, .015, -.042), paint, .005, 1)]
    deck = K.box('sink_top', (-.76, -.98, -.041), (-.126, .0481, 0), tile)
    outline = K.rounded_rect((-.619, -.745), (-.188, -.064), .045, 5)
    K.cut(deck, K.extrude('cutout', outline, -.05, .01, tile))
    p.append(K.box_uv(deck, 3*PITCH))
    p.append(K.box('sink_trim', (-.126, -.98, -.041), (-.079, .048, 0), edge, .011, 3))
    loops = []
    for z, d in [(-.177, .043), (-.166, .019), (-.025, .002), (.001, .002), (.001, -.022),
                 (.011, -.023), (.015, -.018), (.015, .001), (.011, .009), (-.115, .024),
                 (-.151, .032), (-.166, .057)]:
        loops.append([(x, y, z) for x, y in K.rounded_rect((-.619+d, -.745+d), (-.188-d, -.064-d), .044, 4)])
    p.append(K.loft('basin', loops, edge))
    p.append(K.move(K.revolve('drain', [(0, 0), (.043, 0), (.043, .003), (.022, .004), (.021, .001), (0, .001)],
                              chrome, 24), (-.461, -.392, -.166)))
    tap = K.material('tray_table_brushed_nickel', (.61, .577, .51), .29, .77)
    p.append(K.extrude('escutcheon', K.rounded_rect((-.701, -.52), (-.633, -.28), .032, 5), .0001, .006, tap))
    p.append(K.move(K.revolve('mixer', [(0, 0), (.032, 0), (.027, .071), (.024, .085), (.018, .091), (0, .092)],
                              tap, 24), (-.667, -.4, .006)))
    spout = [(-.66, -.4, .051), (-.595, -.4, .091), (-.534, -.4, .111), (-.492, -.4, .108), (-.479, -.4, .088)]
    p.append(K.sweep('spout', K.smooth(spout, 3), K.circle(.014, 9), tap, (0, 1, 0)))
    p.append(K.sweep('lever', K.smooth([(-.667, -.4, .09), (-.666, -.414, .119), (-.651, -.467, .132)], 4),
                     K.circle(.007, 7), tap))
    cap = K.revolve('sprayer', [(0, 0), (.021, 0), (.018, .036), (.012, .04), (0, .04)], chrome, 16)
    p.append(K.move(cap, (-.663, -.181, .0001)))
    return p


def _pin():
    x = np.arange(512)
    line = 3*_noise(512, 512, 73)+6*_noise(18, 512, 52)
    grain = line+4*np.sin(x*.63+line*.3)
    wood = _print('maple', Image.fromarray((grain[..., None]+[217, 181, 136]).astype('uint8')), .46)
    half = [(0, .215), (.009, .213), (.013, .201), (.014, .173), (.011, .147), (.008, .129),
            (.006, .125), (.006, .12), (.027, .12), (.029, .118)]
    pin = K.revolve('rolling_pin', [(r, -z) for r, z in half]+half[::-1], wood, 18)
    return K.move(K.move(pin, rot=(0, 90, 0)), (-.273, .049, .0291), (0, 0, -12))


def _washing_up():
    # The dark sponge in a two-tone tub and a tall white dispenser beside it.
    mint = K.material('tray_table_caddy', (.38, .72, .425), .36)
    lemon = K.material('tray_table_lemon', (.967, .771, .215), .38)
    foam = K.material('tray_table_scrubber', (.208, .141, .085), .89)
    loops = []
    for z, w, h in [(.0001, .032, .052), (.004, .035, .055), (.054, .043, .064),
                    (.057, .044, .065), (.057, .040, .061), (.005, .031, .051)]:
        loops.append([(x, y, z) for x, y in K.rounded_rect((-w, -h), (w, h), .018, 3)])
    tub = K.loft('tub', loops, mint)
    K.paint(tub, lemon, lambda c, n: c.y < .004)
    sponge = K.box('sponge', (-.028, -.049, .005), (.029, .049, .059), foam, .007, 1)
    bottle = K.material('tray_table_soap', (.95, .948, .907), .32)
    dispenser = K.revolve('dispenser', [(0, 0), (.031, 0), (.035, .003), (.035, .109),
                           (.033, .115), (.016, .124), (.013, .125), (.013, .139), (0, .139)], bottle, 16)
    pump = K.box('pump', (-.427, .152, .138), (-.374, .164, .146), bottle, .003, 1)
    return [K.move(tub, (-.685, -.015, 0)), K.move(sponge, (-.685, -.015, 0)),
            K.move(dispenser, (-.414, .158, .0001)), pump]


@K.model
def tile_counter():
    """Tiled workplane at z=0 with a segmented bullnose, sink return and panelled cabinetry."""
    tile = _tile('worktop', [239, 236, 227], [155, 146, 128], .135)
    wall = _tile('splash', [232, 229, 220], [199, 194, 182], .56)
    edge = K.material('tray_table_glaze', (.934, .925, .89), .22)
    paint = K.material('tray_table_cabinet', (.913, .902, .872), .59)
    chrome = K.material('tray_table_chrome', (.805, .805, .802), .145, .93)
    p = [K.box_uv(K.box('top', (-.75, .0482, -.040), (1.35, .660, 0), tile), 3*PITCH),
         K.box_uv(K.box('wall', (-.76, .6602, -.04), (1.35, .673, .493), wall), 3*PITCH),
         K.box_uv(K.box('end', (-.775, -.98, -.04), (-.7602, .673, .493), wall), 3*PITCH),
         K.box('caulk', (-.760, .0482, -.04), (-.7501, .660, -.0003), edge),
         _outlet(), _pin()]
    profile = [(.004, -.040), (.048, -.040), (.048, 0), (.020, 0), (.012, -.0015),
               (.006, -.005), (.002, -.010), (0, -.017), (0, -.036)]
    for j in range(-1, 12):
        x = max(-.079, PITCH*j)
        p.append(K.extrude(f'edge_{j}', profile, x+.0008, PITCH*(j+1)-.0008, edge, .00065, 1, 'yzx'))
    p.append(K.box('mortar', (-.079, .001, -.039), (1.35, .0479, -.017), K.material('tray_table_grout', (.67, .64, .59))))
    return p+_cabinets(paint, chrome)+_sink(tile, edge, paint, chrome)+_washing_up()


def _curtain():
    # Floral cafe curtain above the sink. A repeat is roughly one handspan.
    im = Image.new('RGB', (384, 384), '#efe3cd')
    d = ImageDraw.Draw(im)
    for i, x in enumerate((95, 287)):
        for j, y in enumerate((95, 287)):
            color = '#9a4240' if (i+j) % 2 else '#4c5866'
            for a in np.arange(8)*pi/4:
                def petal(r, w):
                    return (x+r*cos(a)-w*sin(a), y+r*sin(a)+w*cos(a))
                d.polygon([petal(17, 0), petal(43, -17), petal(62, 0), petal(43, 17)], color)
                d.ellipse([*np.subtract(petal(43, 0), 6), *np.add(petal(43, 0), 6)], '#f4dfc1')
                for s in (-1, 1):
                    d.line([petal(71, 0), petal(93, 16*s)], '#795a3a', 4)
            d.ellipse((x-17, y-17, x+17, y+17), '#b4893f')
            d.ellipse((x-9, y-9, x+9, y+9), color)
    m = _print('curtain', im, .88)
    parts = []
    for j, y in enumerate((-.93, -.385)):
        loops = []
        for k in range(43):
            u = k/42
            x = -.717+.015*sin(14*pi*u)+.005*sin(30*pi*u)
            z = .30+.016*cos(6*pi*u)
            loops.append([(a, y+.475*u, b) for a, b in [(x, z), (x+.002, z), (x+.002, 1.19), (x, 1.19)]])
        parts.append(K.fit_uv(K.loft(f'curtain_{j}', loops, m), (y, .3), (y+.14, .44), (1, 2)))
    return parts


@K.model
def tile_kitchen():
    """Kitchen around the sink. Origin 30 cm back from the counter lip."""
    floor = _tile('stone', [189, 180, 158], [130, 125, 117], .63)
    wall = K.material('tray_table_plaster', (.79, .747, .66), .73)
    day = K.material('tray_table_day', (.67, .81, 1.), .4, emit=4.9)
    panel_light = K.material('tray_table_softbox', (.949, .961, 1.), .38, emit=9.2)
    p = [K.box_uv(K.box('floor', (-.80, -2.4, -.96), (2.4, .68, -.90), floor), .92),
         K.box('behind', (-.80, -2.42, -.90), (2.4, -2.4, 1.91), wall),
         K.box('hall', (2.4, -2.4, -.90), (2.45, .68, 1.91), wall),
         K.box('back', (-.80, .674, -.90), (2.4, .7, 1.91), wall),
         K.box('end_wall', (-.8, -2.4, -.90), (-.776, .67, 1.91), wall),
         K.box('ceiling', (-.80, -2.4, 1.91), (2.4, .70, 1.95), wall),
         K.box('window', (-.758, -.94, .313), (-.749, .133, 1.29), day),
         K.box('sill', (-.756, -.966, .285), (-.697, .156, .312), wall, .003, 1),
         K.box('key', (-.36, -.88, 1.86), (.56, .045, 1.905), panel_light)]
    return [K.move(o, (0, -.3, 0)) for o in p+_curtain()]
