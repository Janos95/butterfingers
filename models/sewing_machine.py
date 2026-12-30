"""Sewing machine whose holder snaps onto the pin of a loose presser foot.
All parts share one frame: the tip of the needle stands over x = y = 0, the needle plate is z = 0, the user sits at -y. Drawn with the holder raised by LIFT."""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models.furniture import _dense
from models.kit import model
from models.slot_board import slot_white_table

DOG, PIN_H, LIFT = .0008, .0043, .0065                 # feed dogs above the plate, pin above the sole, way of the holder
PIN_Y, SEAT = .007, DOG+PIN_H+LIFT                     # the groove's middle, holder raised
PIVOT = (.022, .062)                                   # of the lever, y and z
BED = .085                                             # height of the plate above the table


def box(name, lo, hi, mat, r=0., seg=2):
    return K.box(name, [v/1000 for v in lo], [v/1000 for v in hi], mat, r/1000, seg)


def rod(name, a, b, r, mat, n=24):
    """Round bar from a to b along one axis, mm."""
    a, b = np.array(a, float), np.array(b, float)
    i = int(np.argmax(abs(b-a)))
    ob = K.extrude(name, K.circle(r/1000, n), min(a[i], b[i])/1000, max(a[i], b[i])/1000, mat, axes=('yzx', 'xzy', 'xyz')[i])
    c = a/1000
    c[i] = 0
    return K.move(ob, c)


def side(name, outline, x0, x1, mat, r=0.):
    """Outline in y and z (mm), drawn out along x."""
    return K.extrude(name, [(a/1000, b/1000) for a, b in outline], x0/1000, x1/1000, mat, r/1000, 2, axes='yzx')


# The printed areas are drawn in mm on the same solids the fingers touch.
IVORY = (239, 238, 235)
INK = (54, 61, 68)


def _print(name, image, rough=.32, metal=0.):
    path = K.TEX/f'workshop_{name}.png'
    image.save(path)
    return K.material(f'workshop_{name}', rough=rough, metal=metal, image=path)


def _type(size):
    return ImageFont.truetype('DejaVuSans.ttf', size)


def _plate():
    # Horizontal grain from grinding, with flush slotted fasteners.
    rng = np.random.default_rng(83)
    w, h = 1100, 680
    grain = rng.normal(0, 4, (h, 1)) + rng.normal(0, 2, (h, w))
    im = Image.fromarray(np.uint8(np.array([172, 173, 179]) + grain[:, :, None]))
    d = ImageDraw.Draw(im)

    def xy(x, y):
        return (480+10*x, 340-10*y)

    d.rounded_rectangle((3, 3, w-4, h-4), 18, outline=(112, 112, 116), width=5)
    for s in (-1, 1):
        for mm, frac in zip((10, 15, 20), ('3/8', '5/8', '3/4')):
            x = s*mm
            for y0, y1 in ((-29, -24), (-18, 9), (16, 26)):
                d.line([xy(x, y0), xy(x, y1)], fill=INK, width=4)
                d.line([xy(x+.3, y0), xy(x+.3, y1)], fill='#dedee0', width=2)
            for label, y in [(str(mm), -21), (frac, 12.5)]:
                d.text(xy(x, y), label, font=_type(27), anchor='mm', fill=INK)
        d.line([xy(10*s, -29), xy(20*s, -29)], fill=INK, width=3)
    for x in (-4.5, 6.5):
        d.rounded_rectangle([xy(x-2, 18), xy(x+2, -16)], 6, '#292833', '#e4e3e1', 3)
    d.rounded_rectangle([xy(-3, 1.4), xy(5, -1.4)], 13, '#282731', '#eeeeec', 4)
    for x, y in [(-25, -12), (26, -4), (-12, 21)]:
        d.ellipse([xy(x-1.9, y+1.9), xy(x+1.9, y-1.9)], '#393743', '#e3e2de', 3)
    for x, y in [(-34, -3), (37, 18)]:
        for r, fill in [(5.1, '#dcdadb'), (4.7, '#35323b'), (4.1, '#cdcac7')]:
            d.ellipse([xy(x-r, y+r), xy(x+r, y-r)], fill)
        d.line([xy(x-3.8, y+1.3), xy(x+3.8, y-1.8)], '#f1efeb', 10)
        d.line([xy(x-3.8, y+1.6), xy(x+3.8, y-1.5)], '#343238', 8)
    plate = box('plate', (-48, -34, -3), (62, 34, 0), _print('plate', im, .32, .72), .5)
    return K.fit_uv(plate, (-.048, -.034), (.062, .034))


def _bed(white):
    bed = box('bed', (-100, -72, -85), (290, 100, -.6), white, 8, 3)
    # Accessory box, bobbin door and plinth joints wrap around the existing bevels.
    atlas = Image.new('RGB', (1560, 1368), IVORY)
    offsets = [1028, 688, 0]
    for axis, width, height, edges in [
        (2, 390, 172, [[(256, 0), (256, 43), (164, 78), (164, 134), (256, 134), (256, 172)], [(35, 134), (35, 65), (52, 65)]]),
        (1, 390, 85, [[(256, 0), (256, 78)], [(0, 77), (390, 77)]]),
        (0, 172, 85, [[(0, 77), (172, 77)]])
    ]:
        im = Image.new('RGB', (4*width, 4*height), IVORY)
        d = ImageDraw.Draw(im)
        for line in edges:
            d.line([(4*x, 4*y) for x, y in line], '#afaba6', 4)
            d.line([(4*x+2, 4*y+2) for x, y in line], '#ffffff', 2)
        if axis == 2:
            d.rounded_rectangle((203, 260, 652, 540), 12, outline='#b6b4af', width=5)
        else:
            d.rectangle((0, 312, width*4, 340), '#d4d3cf')
        atlas.paste(im, (0, offsets[axis]))
    bed.data.materials[0] = _print('base', atlas, .25)
    uv = bed.data.uv_layers.new().data
    for face in bed.data.polygons:
        axis = np.argmax(np.abs(face.normal))
        i, j = [(1, 2), (0, 2), (0, 1)][axis]
        for k in face.loop_indices:
            p = bed.data.vertices[bed.data.loops[k].vertex_index].co
            u = 4*(1000*p[i]+(100, 72)[i])
            v = offsets[axis]+4*((100 if j == 1 else 0)-1000*p[j])
            uv[k].uv = u/atlas.width, 1-v/atlas.height
    return bed


def _casting(white, dark):
    # Offset the curved C profile in successive sections to roll the rim into
    # the two broad faces. A shallow parting line runs around the mould halves.
    def arc(x, z, r, a, b):
        return [(x+r*cos(t), z+r*sin(t)) for t in np.linspace(radians(a), radians(b), 6)]

    outline = np.array([*arc(-35, 85, 20, 180, 270), (26, 65), (35, 66), (41, 69),
                        (46, 75), (50, 84), (56, 111), (60, 119), (66, 125), (74, 129), (85, 130),
                        *arc(167, 94, 36, 90, 0), (203, 23), (202, 15), (201, 9), (200.2, 4), (200, -.6),
                        (285, -.6), (285, 203), *arc(243, 203, 42, 0, 90)[1:],
                        *arc(-25, 215, 30, 90, 180)])
    edges = np.roll(outline, -1, axis=0)-outline
    normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)/np.linalg.norm(edges, axis=1)[:, None]
    bisect = normals+np.roll(normals, 1, axis=0)
    inset = bisect/(normals*bisect).sum(axis=1)[:, None]
    inset[(outline[:, 0] >= 200) & (outline[:, 1] < 30)] = (1, 0)       # the fillet at the bed runs all the way to the face
    inset[outline[:, 0] == 285] = (-1, 0)

    def section(y, d):
        return [(x*.001, y*.001, z*.001) for x, z in outline+d*inset]

    lip = [(0, 14), (1, 8.8), (4, 4), (8.8, 1), (14, 0)]
    front = K.loft('fascia', [section(-50+y, d) for y, d in lip]+[section(1.5, 0), section(2, .65)], white)
    back = K.loft('rear_cover', [section(2.3, .65), section(3, 0)]+[section(53-y, d) for y, d in lip[::-1]], white)
    K.cut(back, box('cover_joint', (44, 50, 54), (45.1, 55, 247), dark))
    K.cut(back, box('pocket', (-12, 8, 40), (17, 80, 100), dark))
    K.cut(front, box('take_up_slot', (10, -62, 92), (31, -33, 252), dark, 2))
    K.cut(front, box('face_joint', (9.3, -58, 60), (10.8, -43, 248), dark))
    K.cut(front, box('ledge', (-65, -52, 50), (65, -45, 124), white))
    for i in range(7):
        z = 40+i*6
        K.cut(back, box('vent', (220, 46, z), (264, 60, z+2.6), dark))
    return front, back


def _wheel(name, centre, section, mat, rotation=(90, 0, 0), n=36):
    wheel = K.revolve(name, [(r/1000, z/1000) for r, z in section], mat, n)
    return K.move(wheel, np.array(centre)*.001, rotation)


def _controls(front, white, trim, dark, steel):
    # The stitch key and the length scale share the front panel print.
    im = Image.new('RGB', (1400, 1000), IVORY)
    d = ImageDraw.Draw(im)

    def xy(x, z):
        return 4*(x+60), 4*(250-z)

    parts = []
    flutes = Image.new('RGB', (720, 16), (171, 181, 185))
    for i in range(45):
        ImageDraw.Draw(flutes).rectangle((16*i, 0, 16*i+3, 15), '#7b878e')
    grip = _print('flutes', flutes)
    for x, count, r in [(131, 12, 30), (231, 6, 24)]:
        centre = (x, -50, 185)
        parts += [_wheel('dial_bezel', centre, [(0, -1), (r+2, -1), (r+2, 1), (r, 2), (0, 2)], dark),
                  _wheel('selector', centre, [(0, 1), (r, 1), (r, 18), (r-1, 20), (r-3, 21), (0, 21)], grip),
                  _wheel('dial_cap', centre, [(0, 21), (r-6, 21), (r-7, 22), (0, 22)], white)]
        for j in range(count):
            t = (2*pi*j/count if count == 12 else (j-2)*pi/4)
            u, v = sin(t), cos(t)
            cx, cz = x+(r+10)*u, 185+(r+10)*v
            d.line([xy(cx-u*6, cz-v*6), xy(cx-u*4, cz-v*4)], INK, 3)
            if count == 6:
                d.text(xy(cx, cz), ['S', '0', '1', '2', '3', '4'][j], fill=INK, font=_type(24), anchor='mm')
            else:
                pattern = [(0,), (-1, 1), (0, -1, 0, 1), (-1, -1, 1, 1), (-1, -1, -1, 1), (0, 1, 0, 0)][j % 6]
                d.line([xy(cx+1.7*pattern[k % len(pattern)], cz-3+k*.75) for k in range(9)],
                       '#9e5950' if j >= 6 else INK, 3)
        parts.append(box('index', (x-1, -71.5, 185+r-7), (x+1, -70.5, 185+r-2), dark, .35, 1))
    for x, z, s in [(39, 218, '1'), (1, 161, '3'), (39, 140, '2')]:
        d.text(xy(x, z), s, font=_type(21), anchor='mm', fill=INK)
        d.line([xy(x, z-4), xy(x, z-10), xy(x-1, z-8)], INK, 2)
    K.paint(front, _print('stitches', im), lambda p, n: n.y < -.995 and p.y < -.049)
    K.fit_uv(front, (-.060, 0), (.290, .250), (0, 2))
    mark = Image.new('RGB', (152, 320), (151, 165, 167))
    pen = ImageDraw.Draw(mark)
    pen.rounded_rectangle((32, 108, 120, 280), 42, outline='#dadfdf', width=5)
    pen.text((76, 191), '2', font=_type(68), anchor='mm', fill='#edf0eb')
    switch = box('reverse', (12, -53, 93), (29, -34, 132), trim, 2)
    K.paint(switch, _print('reverse_key', mark), lambda p, n: n.y < -.999)
    parts.append(K.fit_uv(switch, (.012, .093), (.029, .132), (0, 2)))
    parts.append(_wheel('handwheel', (284, 3, 182), [(0, -4), (38, -4), (43, 2), (46, 4), (47, 7),
                         (47, 23), (46, 26), (43, 28), (36, 28), (33, 24), (0, 24)], white, (0, 90, 0), 48))
    parts.append(_wheel('clutch', (284, 3, 182), [(0, 24), (19, 24), (19, 29), (17, 31), (0, 31)], trim, (0, 90, 0)))
    parts += [box('take_up', (17, -49, 178), (23, -31, 192), steel, 2),
              rod('eyelet', (16, -47, 187), (24, -47, 187), 2, dark, 12)]
    return parts


def _hardware(back, white, trim, dark, steel):
    # Rear service screws, recessed power switch, carrying handle, spool and bobbin winder.
    parts = []
    label = Image.new('RGB', (660, 245), '#dad9d6')
    d = ImageDraw.Draw(label)
    d.rounded_rectangle((3, 3, 656, 241), 17, outline='#797a7b', width=4)
    d.text((24, 21), 'HOUSEHOLD SEWING MACHINE', font=_type(36), fill=INK)
    d.line([(23, 72), (631, 72)], INK, 3)
    d.text((24, 92), 'ZIGZAG      /      FREE ARM', font=_type(28), fill=INK)
    for i in range(105):
        x = 25+i*4
        d.line([(x, 156), (x, 214)], INK, 1+(i*17 % 7) % 3)
    for x in (0, 8):
        d.rectangle((575+x, 156+x, 630-x, 211-x), outline=INK, width=3)
    panel = Image.new('RGB', (1750, 1250), IVORY)
    panel.paste(label.resize((330, 122)), (605, 370))
    K.paint(back, _print('rating', panel), lambda p, n: n.y > .999 and p.y > .052)
    K.fit_uv(back, (-.060, 0), (.290, .250), (0, 2), flip=True)
    for x, z in [(-27, 106), (-27, 207), (247, 205), (242, 24)]:
        K.cut(back, rod('well', (x, 49, z), (x, 58, z), 4.5, dark, 16))
        screw = rod('fastener', (x, 49, z), (x, 51, z), 3.4, steel, 16)
        parts.append(K.cut(screw, box('slot', (x-2.6, 50, z-.5), (x+2.6, 52, z+.5), dark)))
    K.cut(back, box('socket', (220, 46, 91), (265, 65, 117), dark, 3))
    parts += [box('rocker', (224, 47, 94), (239, 54, 114), trim, 1.5),
              box('inlet', (242, 46, 96), (261, 51, 111), dark, 2)]
    for x in (247, 256):
        parts.append(rod('prong', (x, 51, 104), (x, 52, 104), 1.4, steel, 10))
    outline = [(60, 244), (60, 260), (62, 265), (68, 267), (183, 267), (189, 265), (191, 260),
               (191, 244), (176, 244), (176, 252), (173, 255), (78, 255), (75, 252), (75, 244)]
    parts.append(K.extrude('handle', np.array(outline)*.001, -.012, .009, white, .002, 2, axes='xzy'))
    for x, y, h in [(222, 26, 287), (246, -19, 264)]:
        parts += [rod('boss', (x, y, 244), (x, y, 248), 8, trim, 20),
                  rod('pin', (x, y, 248), (x, y, h), 2.9, steel, 12)]
    parts += [rod('spool_end', (222, 26, z), (222, 26, z+2), 14, white) for z in (248, 281)]
    parts.append(rod('spool', (222, 26, 250), (222, 26, 281), 12,
                     K.material('workshop_coral', (.75, .35, .29), .7)))
    for x in (6, 48):
        path = [(x, -14, 244), (x, -14, 251), (x+2, -14, 253), (x+8, -14, 253), (x+10, -14, 251), (x+10, -14, 244)]
        parts.append(K.sweep('thread_guide', np.array(path)*.001, K.circle(.0011, 8), steel, up=(0, 1, 0)))
    # Needle clamp and its black fluted thumb nut fit inside the old envelope.
    nut = [(.004 if i % 2 else .00355)*np.array(p) for i, p in enumerate(K.circle(1, 32))]
    parts += [rod('needle_bar', (0, 0, 41), (0, 0, 70), 3, steel),
              rod('bushing', (0, 0, 63), (0, 0, 66), 5, dark),
              box('clamp', (-5, -5, 40), (5.5, 5, 50), steel, 1.8, 3),
              rod('clamp_screw', (5, 0, 46), (12, 0, 46), 1.5, steel),
              K.move(K.extrude('clamp_knob', nut, .012, .019, dark, axes='yzx'), (0, 0, .046)),
              rod('needle', (0, 0, 16), (0, 0, 41), .55, steel, 12),
              K.revolve('point', [(0, .012), (.00055, .0162), (0, .0162)], steel, 12)]
    return parts


@model
def sewing_machine():
    white = K.material('workshop_shell', np.array(IVORY)/255, .28)
    trim = K.material('workshop_mist', (.65, .69, .71), .35)
    steel = K.material('workshop_chrome', (.73, .73, .75), .17, .9)
    dark = K.material('workshop_dark', (.1, .1, .13), .46)
    front, back = _casting(white, dark)
    parts = [_bed(white), _plate(), front, back, *_controls(front, white, trim, dark, steel),
             *_hardware(back, white, trim, dark, steel),
             *[box('dog', (x, -13, -2), (x+3, 13, 1000*DOG), steel, .3) for x in (-6, 5)]]

    # the holder: ankle with the groove, shank, bar and the lug that the lever carries
    s, y = 1000*SEAT, 1000*PIN_Y
    arc = [(y-1.1*cos(pi*k/8), s+1.1*sin(pi*k/8)) for k in range(9)]
    # y and z, once around: front of the ankle up to the shank, down its back, along the bottom with the groove
    ankle = side('ankle', [(y-2.2, s-1.9), (y-1.1, s-.5), *arc, (y+1.1, s-.5), (y+2.2, s-1.9), (y+3.6, s-1.9), (y+4.6, s+1.6), (14, s+8), (14, s+24), (11, s+24), (11, s+9.4), (y-1.5, s+2.8), (y-3.4, s+1.2), (y-3.4, s-1.9)],
                 -3.75, 3.75, steel, .25)
    K.cut(ankle, box('slot', (-2.7, y-.0, s-6), (2.7, 20, s-1.0), steel))
    bar = K.group('bar', [ankle, rod('rod', (-1, 17, s+14), (-1, 17, 95), 3, steel), box('thumb', (-7, 13, s+15), (4, 20.5, s+24), steel, .5),
                          rod('screw', (-19, 17, s+19), (-7, 17, s+19), 4, steel), box('lug', (-4, 13, 1e3*PIVOT[1]+11), (12.5, 31, 1e3*PIVOT[1]+16), steel, .3)])
    # what closes the groove under the pin: a sprung nose with a slanted underside, pushed back by the pin and by the button behind
    latch = side('latch', [(y-.4, s-1.05), (y-.4, s-1.35), (y+1.9, s-3.6), (y+2.8, s-3.6), (y+4.4, s-1.9), (16, s-1.9), (16, s-1.05)], -2.4, 2.4, steel)
    return [*parts, bar, latch], dict(bar=dict(joint='slide', axis=[0., 0., 1.], limits=[-.0092, .0008]),
                                      latch=dict(joint='slide', axis=[0., 1., 0.], limits=[0., .003], on='bar'))


@model
def presser_lifter():
    """Presser lever: it turns about x, its cam carries the lug of the bar on a flat 5 mm wide. Origin as sewing_machine; drawn raised."""
    steel, grey = K.material('workshop_chrome', (.68, .68, .69), .22, .8), K.material('workshop_knob', (.80, .80, .80), .4)
    a = [(4*cos(t), 4*sin(t)) for t in np.linspace(pi-.24, 2*pi+.24, 21)]        # hull of the round part and the flat on top
    cam = side('cam', [*a, (2.9, 10.3), (2.5, 11), (0, 11), (-2.5, 11), (-2.9, 10.3)], 4, 12, steel)
    arm = K.move(box('arm', (5.5, 1, -1.25), (10.5, 46, 1.25), steel, .3), rot=(20, 0, 0))
    knob = box('knob', (1, 40, -3), (15, 58, 3), grey, 1.2)
    _dense(knob, (.001, .040, -.003), (.015, .058, .003), (.005, .005, .006))
    lever = K.group('lever', [cam, arm, K.move(knob, rot=(20, 0, 0))])
    lever.location = (0, *PIVOT)
    return [box('bracket', (12.4, 18, 58), (17, 26, 72), steel, .4), lever], dict(lever=dict(joint='hinge', axis=[-1., 0., 0.], limits=[-.04, 1.5]))


@model
def presser_foot():
    """Metal presser foot, 19 x 35 mm. Origin on the sole below the middle of the pin (between the left cheek and the inner ear), toes towards -y."""
    steel = K.material('workshop_foot', (.76, .755, .77), .16, .91)
    p = 1000*PIN_H
    sole = box('sole', (-6.2, -9, 0), (12.8, 15.5, 1.4), steel, .3)
    K.cut(sole, box('open', (-4.9, -2.5, -2), (4.4, 12, 4), steel))
    cheek = [(-7, .2), (15.5, .2), (15.5, 6), (14, 7), (-3.5, 8.3), (-5.2, 7.8)]
    left, right = side('left', cheek, -6.2, -4.95, steel, .15), side('right', cheek, 11.55, 12.8, steel, .15)
    for ob, x in ((left, -.0062), (right, .01155)):
        _dense(ob, (x, -.007, 0), (x+.00125, .0155, .0083), (.002, .003, .003))
    ear = side('ear', [(-2.6, .2), (2.6, .2), (1.6, p+1.6), (-1.6, p+1.6)], 4.25, 5.6, steel, .3)
    toes = []
    for x0, x1 in ((-6.2, 1.2), (4.2, 12.8)):
        toes.append(side('toe', [(-8, 0), (-8, 1.4), (-12, 1.6), (-16, 3.0), (-19, 4.9), (-19.3, 3.9), (-16.4, 1.7), (-12.5, .1)][::-1], x0, x1, steel, .2))
    pin = K.extrude('pin', K.circle(.001, 16), -.0055, .0120, steel, axes='yzx')
    K.move(pin, (0, 0, PIN_H))
    ob = sole
    for q in (left, right, ear, *toes, box('back', (-6, 12.5, 0), (12.6, 15.3, 3.5), steel, .3), pin):
        ob = K.join(ob, q)
    return [ob]


def _weave(name, color, depth):
    """Alternating strands and small gaps in a repeating square of basket weave."""
    y, x = np.mgrid[:384, :384]*pi/16
    warp, weft = np.sin(x), np.sin(y)
    shade = np.maximum(abs(warp)*(.85+.15*np.cos(y)*np.sign(warp)),
                       abs(weft)*(.85-.15*np.cos(x)*np.sign(weft)))
    nap = np.random.default_rng(8).normal(0, .018, x.shape)
    value = 1+depth*(shade-.83)+nap
    image = Image.fromarray(np.uint8(np.clip(value[:, :, None]*color, 0, 255)))
    return _print(name, image, .78)


@model
def sewing_table():
    """Same pedestal and worktop with the woven covering seen in the sewing lesson."""
    top, leg = slot_white_table()
    top.data.materials[0] = _weave('linen', (224, 205, 180), .68)
    K.fit_uv(top, (0, 0), (.068, .068))
    return [top, leg]


@model
def sewing_studio():
    """Furniture is positioned relative to the centre of the worktop. The storage opposite the shelf is inferred."""
    oak = K.material('workshop_beech', (.83, .66, .49), .52)
    cream = K.material('workshop_cotton', (.97, .90, .82), .74)
    wicker = _weave('wicker', (200, 132, 91), .56)
    stripes = Image.new('RGB', (16, 48), '#f6ebe3')
    ImageDraw.Draw(stripes).rectangle((0, 0, 16, 21), '#634b4d')
    stripe = _print('stripe', stripes, .83)
    wall = K.material('workshop_plaster', (.92, .854, .818), .84)
    parts = [box('panel', (-2270, 1529, -740), (2310, 1549, 2250), wall),
             box('shelf', (-485, 545, 2), (735, 842, 29), oak, 4),
             box('cabinet', (-466, 566, -740), (716, 831, 2), cream, 6)]
    for i in range(3):
        cloth = box('fold', (-232, -105, 0), (232, 105, 41), stripe if i == 2 else cream, 16, 3)
        K.box_uv(cloth, .016)
        parts.append(K.move(cloth, (-.167, .673, .029+i*.041), rot=(0, 0, (3, -4, 1)[i])))
    # The broad brim and band of the summer hat on the striped fabric.
    straw = _weave('straw', (222, 167, 104), .25)
    for name, profile, mat in [
        ('hat', [(0, 0), (169, 0), (178, 7), (175, 10), (105, 7), (96, 77), (84, 90), (0, 94)], straw),
        ('ribbon', [(104, 15), (106, 15), (103, 39), (100, 39)], stripe)
    ]:
        parts.append(_wheel(name, (-164, 665, 152), profile, mat, (0, 0, 0), 32))
    basket = _wheel('basket', (225, 685, 29), [(0, 0), (103, 0), (126, 143), (130, 148), (128, 154),
                    (120, 154), (115, 145), (94, 12), (0, 12)], wicker, (0, 0, 0), 32)
    parts.append(K.box_uv(basket, .124))
    for j, x in enumerate((181, 269)):
        cloth = box('bundle', (-49, -74, -88), (49, 74, 88), cream if j else stripe, 39, 3)
        parts.append(K.move(K.box_uv(cloth, .022), (x/1000, .68, .146), rot=(5, 9*j-6, 3)))
    # Opposite wall, seen from the robot's side. Two drawer bays flank
    # open shelves with folded fabrics. All are well beyond the arm.
    parts.extend([box('skirting', (-2270, -2648, -740), (2310, -2630, -630), cream),
                  box('counter', (-992, -2624, 3), (992, -2170, 36), oak, 6),
                  box('plinth', (-931, -2604, -740), (931, -2230, -651), oak),
                  box('shelf_bottom', (-970, -2623, -651), (970, -2185, -623), cream),
                  box('shelf_middle', (-399, -2623, -319), (399, -2185, -298), cream),
                  box('lining', (-400, -2624, -623), (400, -2604, 3), oak)])
    for sign in (-1, 1):
        x = 684*sign
        parts.append(box('carcass', (x-286, -2623, -623), (x+286, -2206, 3), cream))
        for i in range(3):
            z = -520+208*i
            parts.extend([box('drawer_front', (x-278, -2206, z-99), (x+278, -2185, z+99), cream, 3, 1),
                          rod('pull', (x, -2185, z+46), (x, -2158, z+46), 20, oak, 12)])
    for i, mat in enumerate((cream, stripe, cream, wicker, cream)):
        cloth = box('fabric', (-260, -160, 0), (260, 160, 65), mat, 29, 2)
        parts.append(K.move(K.box_uv(cloth, .046 if i == 1 else .145),
                            (.06*i-.13, -2.394, -.623+.065*i if i < 3 else -.298+.065*(i-3)), rot=(0, 0, i*3-5)))
    return parts
