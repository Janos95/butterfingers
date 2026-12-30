"""DeskJet and workstation in HoloAssist z153, 148–168 s. Dimensions below in mm.
The service opening and working parts come from pressure_cooker.py. Print drawn here on
the existing faces. Hidden feed and cable routes and small print are estimates.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models.pressure_cooker import printer_ink, white_printer


def material(name, rgb, rough=.45, metal=0, emit=0):
    return K.material('deskjet_'+name, tuple(c/255 for c in rgb), rough, metal, emit=emit)


def printed(name, im, rough=.46, metal=0):
    path = K.TEX/('deskjet_'+name+'.png')
    im.save(path)
    return K.material('deskjet_'+name, image=path, rough=rough, metal=metal)


def text(draw, pos, label, size, color='#232932', bold=False, anchor='mm'):
    font = ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)
    draw.text(pos, label, fill=color, font=font, anchor=anchor)


def box(name, lo, hi, mat, r=0, n=2):
    return K.box(name, np.multiply(lo, .001), np.multiply(hi, .001), mat, r*.001, n)


def plate(name, lo, hi, r, mat, bevel=0, axes='xyz', n=4):
    loop = K.rounded_rect(np.multiply(lo[:2], .001), np.multiply(hi[:2], .001), .001*r, n)
    return K.extrude(name, loop, lo[2]*.001, hi[2]*.001, mat, bevel*.001, 2, axes)


def disc(name, x, y, z, r, height, mat, n=24):
    return K.move(K.revolve(name, [(0, 0), (.001*r, 0), (.001*r, .001*height),
                                   (0, .001*height)], mat, n), np.multiply((x, y, z), .001))


def code(d, x, y, unit):
    rng = np.random.default_rng(145)
    for i, j in np.argwhere(rng.random((25, 25)) < .48):
        a, b = x+i*unit, y+j*unit
        d.rectangle((a, b, a+unit-1, b+unit-1), '#191f20')
    for i, j in ((0, 0), (18, 0), (0, 18)):
        for k, c in enumerate(('black', 'white', 'black')):
            d.rectangle((x+(i+k)*unit, y+(j+k)*unit, x+(i+7-k)*unit-1, y+(j+7-k)*unit-1), c)


def label(colour):
    im = Image.new('RGB', (300, 420), '#f7f7f3')
    d = ImageDraw.Draw(im)
    ink = '#c81471' if colour else '#1e2026'
    d.rectangle((0, 0, 300, 62), ink)
    text(d, (150, 31), 'Tri-color' if colour else 'Black', 36, 'white', True)
    text(d, (150, 135), '305', 108, bold=True)
    for i, c in enumerate(('#00a4da', '#db0b71', '#ffce00') if colour else (ink,)*3):
        d.rectangle((15+90*i, 195, 104+90*i, 208), c)
    text(d, (150, 235), 'Original Ink', 27, bold=True)
    code(d, 20, 275, 4)
    text(d, (207, 296), '3YM6'+('0AE' if colour else '1AE'), 24)
    text(d, (207, 330), 'A  17  08  22', 18)
    text(d, (207, 361), 'Made in Ireland', 17)
    d.polygon([(130, 391), (170, 391), (150, 410)], ink)
    return printed('colour' if colour else 'black', im)


def contacts(carriage=False):
    im = Image.new('RGB', (240, 260), '#18191b')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((38, 12, 202, 250), 9, '#905324')
    for i in range(8):
        for j in range(7):
            x, y = 56+18*i, 36+j*26+(i%2)*9
            d.line((x, y, x, 248), '#b5804b', 3)
            d.ellipse((x-6, y-6, x+6, y+6), '#f3ce85')
    if carriage:
        d.rectangle((214, 0, 239, 259), '#d1d2ce')
    return printed('springs' if carriage else 'contacts', im, .35, .15)


def project(ob, select, solid_uv):
    # Leave material groups (and therefore physics triangle order) intact.
    uv = ob.data.uv_layers.active.data
    for f in ob.data.polygons:
        if f.material_index == 0 and not select(f.center, f.normal):
            for k in f.loop_indices:
                uv[k].uv = solid_uv(f.center)


@K.model
def deskjet_ink(colour=False):
    ob, = printer_ink(colour)
    ob.data.materials[0] = contacts()
    ob.data.materials[1] = material('pink', (203, 18, 126), .31) if colour else material('cap', (30, 31, 35), .29)
    ob.data.materials[2] = label(colour)
    K.fit_uv(ob, (-.010, .006), (.010, .034))
    uv = ob.data.uv_layers.active.data
    for f in ob.data.polygons:
        if f.material_index:
            continue
        pads = f.normal.y > .99 and f.center.y > .045 and f.center.z < .026
        for k in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[k].vertex_index].co
            uv[k].uv = (p.x/.024+.5, p.z/.026) if pads else (.04, .5)
    return [ob]


def flap_print():
    im = Image.new('RGB', (1542, 381), '#e4e8e8')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((95, 225, 661, 348), 6, '#f9f9f7', '#bac0c3', 3)
    code(d, 545, 237, 4)
    for j, line in enumerate(('HP DeskJet 2700e series', 'Product No. 26K67B', 'Serial No.  CN  27  052  321')):
        text(d, (120, 252+33*j), line, 23, bold=j==0, anchor='lm')
    d.rectangle((585, 65, 950, 161), '#fcfcfc', '#a7b4bf', 2)
    d.rectangle((585, 65, 662, 161), '#2375a4')
    text(d, (623, 112), 'i', 55, 'white', True)
    for i in range(3):
        x = 675+90*i
        d.rounded_rectangle((x, 106, x+71, 145), 5, '#444c53')
        d.rectangle((x, 102, x+71, 111), '#d0267b' if i == 0 else '#1a1d23')
        d.line((x+14, 86, x+55, 86), '#2482ae', 5)
        d.polygon([(x+55, 77), (x+55, 95), (x+68, 86)], '#2482ae')
    for x in (80, 161, 1345, 1426):
        d.rounded_rectangle((x, 16, x+34, 75), 4, '#454e55')
        d.rectangle((x+9, 33, x+25, 59), '#ced4d6')
    return printed('service', im)


def badge():
    # The slanted lettering in the silver disc is visible from above at 172 s.
    im = Image.new('RGB', (400, 400), '#868b8b')
    d = ImageDraw.Draw(im)
    for x, y, end in ((98, -10, 285), (163, 130, 285), (236, 130, 410), (301, 130, 285)):
        a, b = x+(200-y)*.34, x+(200-end)*.34
        d.polygon([(a-19, y), (a+19, y), (b+19, end), (b-19, end)], 'white')
    for x, y in ((98, 130), (236, 130), (236, 257)):
        a, b = x+(200-y)*.34, x+(172-y)*.34
        d.polygon([(a, y), (a+65, y), (b+65, y+28), (b, y+28)], 'white')
    return printed('medallion', im, .29, .35)


def controls(parts, panel, seam):
    # Order from back to front, with LCD between power and cancel.
    x = -195
    parts.append(plate('keywell', (-207, 16, 146), (-183, 210, 146.4), 8, seam))
    parts.append(plate('control_strip', (-206.5, 16.5, 146.4), (-183.5, 209.5, 146.7), 7.6, panel))
    im = Image.new('RGB', (220, 568), '#576761')
    d = ImageDraw.Draw(im)
    text(d, (112, 124), '0', 172, '#111e1c')
    for r in (45, 86, 128):
        d.arc((110-r, 350-r, 110+r, 350+r), 227, 313, '#15211f', 11)
    for a in (36, 130):
        d.rectangle((a, 394, a+49, 521), outline='#131c1c', width=6)
        d.rectangle((a+9, 470, a+40, 510), '#132020')
    lcd = plate('lcd', (-202, 135, 146.7), (-188, 171, 147), 2.6, printed('lcd', im, .2))
    parts.append(K.fit_uv(lcd, (-.202, .135), (-.188, .171)))
    for j, y in enumerate((191, 119, 101, 83, 65, 47, 29)):
        im = Image.new('RGB', (180, 180), '#c3c6c7')
        d = ImageDraw.Draw(im)
        c = '#434a4d'
        if j == 0:
            d.arc((43, 43, 137, 137), 300, 600, 'white', 14)
            d.line((90, 29, 90, 89), 'white', 15)
        elif j == 1:
            for a in (45, 135):
                d.line((a, 45, 180-a, 135), '#c02343', 10)
        elif j == 2:
            d.rectangle((49, 42, 131, 138), outline=c, width=6)
            text(d, (90, 84), '↓', 84, c)
        elif j == 3:
            for r in (36, 62, 88):
                d.arc((90-r, 128-r, 90+r, 128+r), 220, 320, c, 9)
            d.ellipse((81, 119, 99, 137), c)
        elif j == 4:
            text(d, (90, 91), 'i', 121, c, True)
        else:
            for a in (53, 74):
                d.rectangle((a, 127-a+1, a+55, 127-a+66), '#c3c6c7', c, 6)
            for i, col in enumerate(('#009aca', '#d21b70', '#ffd420') if j == 5 else (c,)*3):
                d.arc((2, 2, 178, 178), 65+i*120, 185+i*120, col, 14)
        parts.append(disc('key_seam', x, y, 146.7, 7.65, .2, seam, 16))
        button = disc('key', x, y, 146.9, 7.1, .6, printed('key'+str(j), im), 18)
        parts.append(K.fit_uv(button, (-.2021, y*.001-.0071), (-.1879, y*.001+.0071)))
    for y in (101, 83, 65):
        led = material('wifi', (49, 174, 249), emit=1.6) if y == 83 else seam
        parts.append(disc('led', -204.5, y, 146.7, .88, .24, led, 10))


def housing(parts, white, dark, seam):
    def ring(width, front, back, radius, z):
        return [(x, y, z*.001) for x, y in K.rounded_rect((-.001*width, .001*front),
                                                           (.001*width, .001*back), radius*.001, 10)]
    # Rolled bottom edge and sides tapering to the foot. Front stays planar
    # across the opening, including its complete 4 mm deep return.
    shell = K.loft('housing', [ring(*args) for args in (
        (184, 9, 293, 24, 4), (189, 4, 298, 26, 5.5), (192, 1, 301, 27, 9),
        (193, 0, 302, 27, 14), (212.5, 0, 304, 30, 139), (212.5, 0, 304, 30, 147),
        (212.2, .3, 303.7, 29.7, 147.7), (211.5, 1, 303, 29, 148))], white)
    K.cut(shell, K.loft('cavity', [ring(188, 4, 298, 23, 8), ring(208, 4, 300, 26, 138)], dark))
    K.cut(shell, K.extrude('opening', K.rounded_rect((-.1565, .028), (.1145, .113), .012, 4),
                            -.01, .03, white, axes='xzy'))
    K.cut(shell, K.box('notch', (-.0295, -.01, .113-.004), (.0035, .010, .113+.004), white))
    K.cut(shell, plate('reveal', (-210.5, 2, 144), (210.5, 302, 150), 28, seam, n=10))
    # Vent slots in the rear panel.
    holes = [box('slot', (137+3*j, 294, 71), (138.6+3*j, 307, 106), dark) for j in range(14)]
    K.cut(shell, K.group('vent', holes))
    parts.append(shell)
    for x in (-166, 166):
        for y in (36, 265):
            parts.append(disc('foot', x, y, 0, 10, 4, dark, 16))
    im = Image.new('RGB', (500, 100), '#e6e6e3')
    text(ImageDraw.Draw(im), (250, 49), 'HP DeskJet 2720e', 43, '#61686a')
    name = plate('nameplate', (-190, 121, -.25), (-129, 133, 0), 1.4, printed('name', im), axes='xzy')
    parts.append(K.fit_uv(name, (-.19, .121), (-.129, .133), (0, 2)))


def scanner(parts, white, dark, seam):
    surround = material('surround', (157, 162, 163), .46)
    top = plate('bed', (-209.6, 2.9, 144), (209.6, 301, 146), 27, surround, .75, n=10)
    K.cut(top, plate('feed', (-139, 264, 143), (139, 288, 150), 5, dark))
    parts.extend([top, plate('platen', (-167, 10, 146), (201, 250, 148.4), 18, seam, .7),
                  plate('scanner_lid', (-170, 7, 148.4), (204, 253, 154), 21, white, 2.1, n=10)])
    parts.append(K.fit_uv(disc('badge', 17, 130, 154, 19.5, .12, badge(), 48), (-.0025, .1105), (.0365, .1495)))
    controls(parts, material('panel', (180, 184, 184)), seam)
    for x in (-116, 110):
        parts.append(box('hinge', (x-13, 252, 146), (x+13, 263, 153), surround, 1.8))
    parts.append(plate('feed_mouth', (-139, 264, 144), (139, 288, 144.5), 5, dark))
    paper = material('paper', (252, 252, 251), .76)
    for i, (y, z, h, width, mat) in enumerate(((280, 144.5, 134, 118, surround),
                                              (274, 144.5, 166, 105, paper), (273, 144.5, 151, 105.8, paper),
                                              (272, 144.5, 164, 104, paper), (265, 144.5, 13, 136, surround))):
        thickness = (4, 4.7, .8, .8, 5)[i]
        r = 9 if i == 0 else 5 if i == 4 else .18
        part = plate('input', (-width, 0, 0), (width, h, thickness), r, mat, axes='xzy')
        parts.append(K.move(part, (0, y*.001, z*.001), (-12, 0, 0)))
    parts.append(box('paper_guide', (-121, 263, 145), (-107, 279, 158), surround, 1.4))


def tray(parts, white):
    # As in pressure_cooker.py, retain the two slopes on which the path rests the ink.
    profile = [(.0035, .010), (.0035, .022), (-.050, .0185), (-.110, .0165), (-.110, .0055), (-.050, .007)]
    leaf = K.extrude('output', profile, -.1525, .1105, white, axes='yzx')
    K.cut(leaf, plate('pocket', (-138, -120, 7), (82, -81, 14.6), 6, white))
    K.cut(leaf, plate('access', (-7, -120, 14), (79, -90, 20), 5, white))
    parts.append(leaf)
    for x in (-106, -75, -44, -12):
        parts.append(box('web', (x, -109, 7), (x+1.6, -81, 14.6), white))
    arm = plate('extension', (2, -195, 6), (72, -84, 10.5), 4, white, .8)
    K.cut(arm, plate('inset', (5, -192, 9), (69, -90, 12), 3, white))
    parts.append(arm)
    parts.append(plate('stop', (61, -184, 9), (68, -136, 12.8), 3, white, .7))
    parts.append(disc('pivot', 36, -103, 9, 8, 2, white))
    for x in (-147, 101):
        parts.append(box('tray_cheek', (x, -18, 20), (x+5, 0, 29), white, 1))


def mechanism(parts, white, dark, seam):
    # Drive behind the 123.5 mm back face, paper handling below and outside the stalls.
    steel = material('rail', (176, 181, 187), .26, .8)
    parts.extend([box('chassis', (-178, 157, 10), (178, 161, 134), dark),
                  box('belt', (-168, 138, 87), (168, 140, 94), seam),
                  box('belt_return', (-168, 149, 87), (168, 151, 94), dark),
                  box('encoder', (-170, 132, 102), (170, 132.4, 108), steel),
                  box('feed_pan', (-171, 106, 48.5), (161, 149, 52), dark)])
    for x in (-168, 168):
        parts.append(disc('idler', x, 144.5, 81, 6, 17, seam, 16))
    for x in range(-140, 135, 31):
        roller = disc('feed_roller', 0, 0, 0, 8, 14, seam, 16)
        parts.append(K.move(roller, (x*.001, .112, .051), (0, 90, 0)))
    path = K.smooth([(-.17, .155, .071), (.11, .155, .071), (.14, .144, .071),
                     (.115, .138, .071), (-.033, .138, .071)], 6)
    parts.append(K.sweep('flex', path, [(-.006, -.0004), (.006, -.0004), (.006, .0004), (-.006, .0004)],
                         material('ribbon', (166, 158, 143)), up=(0, 0, 1)))
    for x in (-156.5, 110.5):
        parts.append(box('jamb', (x, 4, 32), (x+4, 29, 109), white, 1.3))
    for x in (-136, -86, 43, 94):
        parts.append(box('hinge_block', (x, 23.6, 37), (x+9, 28.5, 48), seam, 1, 1))


@K.model
def deskjet_printer():
    source, joints = white_printer()
    parts = [p for p in source if p.name in joints or p.name in ('sill', 'deck') or p.name.startswith(('rib_', 'rod_'))]
    white = material('ceramic', (231, 233, 232), .35)
    dark = material('graphite', (31, 33, 36), .54)
    seam = material('shadow', (77, 82, 84), .4)
    for p in parts:
        if p.name == 'flap':
            p.data.materials[0] = flap_print()
            K.fit_uv(p, (-.1495, -.065), (.1075, -.0015))
            project(p, lambda c, n: n.z > .99 and c.z < .0021, lambda c: (.01, .5))
        if p.name == 'carriage':
            p.data.materials[0] = contacts(True)
            K.fit_uv(p, (0, .061), (.034, .099), axes=(0, 2))
            project(p, lambda c, n: c.y > .095 and n.y < -.99, lambda c: (.04 if c.y > .095 else .95, .5))
        if p.name.startswith('pawl'):
            p.data.materials[0] = material('catch', (138, 144, 149), .36)
    housing(parts, white, dark, seam)
    scanner(parts, white, dark, seam)
    tray(parts, white)
    mechanism(parts, white, dark, seam)
    return parts, joints


def monitor(parts, x, y, turn, name):
    alloy = material('aluminium', (151, 151, 149), .38, .62)
    edge = material('bezel', (25, 26, 28), .37)
    screen = material('screen', (15, 20, 24), .18, .15)
    base = plate('base', (-121, -91, 1), (121, 55, 9), 13, alloy, 2)
    post = box('stand', (-34, -5, 9), (34, 42, 250), alloy, 4)
    K.cut(post, plate('cord_slot', (-13, 129, -10), (13, 193, 50), 12, edge, axes='xzy'))
    frame = plate('frame', (-261, 107, -42), (261, 414, -16), 4, edge, 1.6, 'xzy')
    glass = box('screen', (-256, -42.7, 125), (256, -42, 409), screen)
    items = [base, post, frame, glass, box('hub', (-96, -16, 174), (96, 0, 353), edge, 6, 1),
             box('rubber', (-110, -84, 0), (110, 44, 1), edge)]
    if name == 'left':
        im = Image.new('RGB', (240, 75), '#191a1c')
        text(ImageDraw.Draw(im), (120, 37), 'DELL', 61, '#c8cbca', True)
        mark = box('mark', (-13, -42.2, 111), (13, -42, 119), printed('mark', im))
        items.append(K.fit_uv(mark, (-.013, .111), (.013, .119), (0, 2)))
    for item in items:
        if item in (frame, glass) or item.name.startswith(('mark', 'hub')):
            K.move(item, (0, 0, .069))
        item.name = name+'_'+item.name
        parts.append(K.move(item, (x, y, 0), (0, 0, turn)))


def worksheet():
    im = Image.new('RGB', (800, 1080), '#fcfaf4')
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(276)
    text(d, (60, 70), 'Printer setup', 30, bold=True, anchor='lm')
    d.line((60, 95, 740, 95), '#5d6468', 3)
    for i, line in enumerate(('Load plain paper', 'Install the ink cartridges', 'Align the print heads',
                              'Connect to the network', 'Print a test page')):
        y = 130+181*i
        text(d, (60, y), str(i+1)+'.   '+line, 21, bold=True, anchor='lm')
        for j in range(5):
            x = 95
            while x < (630 if j != 4 else 350):
                w = int(rng.integers(12, 65))
                for a in range(x, x+w, 4):
                    b = y+28+j*23
                    d.rectangle((a, b-int(rng.integers(7, 13)), a+2, b), '#686761')
                x += w+9
    return printed('instructions', im, .78)


def wiring(parts):
    black = material('cord', (24, 23, 24), .48)
    cream = material('strip', (242, 234, 217))
    parts.append(plate('power_strip', (345, 325, 0), (680, 388, 35), 18, cream, 4))
    for x in range(400, 650, 48):
        for dx in (-6, 6):
            parts.append(box('socket', (x+dx-1.2, 350, 35), (x+dx+1.2, 357, 35.3), black))
        parts.append(disc('earth', x, 364, 35, 2.5, .3, black, 10))
    for x in (400, 448):
        parts.append(box('plug', (x-13, 341, 35), (x+13, 371, 59), black, 4))
        parts.append(disc('boot', x, 356, 59, 5, 10, black, 12))
    parts.append(box('switch', (358, 343, 35), (373, 369, 39), material('red', (204, 77, 43), emit=.6), 2))
    paths = [
        [(400,356,68), (394,357,94), (356,347,102), (310,324,19), (274,298,4), (184,327,6), (161,306,28)],
        [(448,356,68), (435,384,125), (258,401,47), (122,434,96), (89,428,187)],
        [(179,304,46), (224,322,29), (240,280,5), (297,208,3), (394,226,3), (479,201,3), (535,277,8), (541,308,3), (523,316,3), (500,298,3), (468,311,3), (457,319,19), (449,325,21)],
        [(-453,314,185), (-438,365,71), (-315,388,7), (-130,439,11), (33,451,81), (70,427,161)]]
    for pts in paths:
        path = K.smooth(np.array(pts)*.001, 4)
        parts.append(K.sweep('cable', [(x, y, max(z, .003)) for x, y, z in path], K.circle(.0029, 6), black, up=(0, 1, 0)))


@K.model
def deskjet_counter():
    rng = np.random.default_rng(527)
    noise = rng.normal(0, 2, (512, 512, 1))
    laminate = Image.fromarray(np.uint8([210, 210, 201]+noise))
    top = box('worktop', (-750, -475, -30), (750, 475, 0), printed('laminate', laminate, .39), 3)
    parts = [K.box_uv(top, .34)]
    steel = material('desk_frame', (103, 101, 97), .45, .31)
    for x in (-680, 680):
        parts.extend([box('leg', (x-35, -40, -877), (x+35, 50, -30), steel, 5, 1),
                      box('foot', (x-36, -375, -900), (x+36, 375, -877), steel, 5, 1),
                      box('brace', (x-37, -350, -60), (x+37, 350, -30), steel, 3, 1)])
    parts.append(box('beam', (-645, 1, -110), (645, 50, -30), steel, 2, 1))
    monitor(parts, -.441, .301, 14, 'left')
    monitor(parts, .083, .413, -4, 'right')
    # The keyboard is tucked away against the bases of the two stands.
    black = material('keyboard', (31, 32, 33))
    parts.append(plate('keyboard', (-394, 368, 0), (-53, 468, 12), 6, black, 2))
    keys = [box('row', (-389, 371+19*j, 12), (-68, 388+19*j, 16), black) for j in range(5)]
    parts.append(K.group('keys', keys))
    wiring(parts)
    sheet = box('guide', (-106, -145, 0), (106, 145, .22), worksheet())
    K.fit_uv(sheet, (-.106, -.145), (.106, .145))
    parts.append(K.move(sheet, (.365, -.034, 0), (0, 0, -7)))
    return parts


@K.model
def deskjet_room():
    wall = material('linen', (216, 209, 197), .89)
    base = material('skirt', (108, 98, 86))
    floor = material('floor', (113, 106, 95), .83)
    parts = [box('floor', (-2400, -2600, -950), (2400, 790, -900), floor),
             box('wall', (-2400, 680, -900), (2400, 750, 2100), wall),
             box('baseboard', (-2400, 665, -900), (2400, 680, -810), base),
             box('left', (-2400, -2600, -900), (-2350, 680, 2100), wall),
             box('right', (2350, -2600, -900), (2400, 680, 2100), wall),
             box('front', (-2350, -2600, -900), (2350, -2550, 2100), wall),
             box('ceiling', (-2400, -2600, 2100), (2400, 780, 2200), wall)]
    for x, y in ((-770, -670), (870, -470)):
        light = material('daylight', (234, 245, 255), emit=21) if x < 0 else material('warm', (255, 248, 234), emit=16)
        parts.append(box('tube', (x-88, y-646, 1990), (x+88, y+646, 2010), light))
    return parts
