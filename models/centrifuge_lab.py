"""Mobilefuge finishes and tabletop set. Sizes in mm. Mohini Bhupathi and
Ganga Chinna Rao Devarapu, zenodo.org/records/7011493, 56–94 s (CC BY 4.0).
The paper sweep follows the film. Equipment beyond
the portrait crop is inferred. Surface maps drawn here, no external artwork.
"""
from math import atan2, cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models.kit import model


def _map(name, image, rough, metal=0., clear=0.):
    path = K.TEX/f'chess_{name}.png'
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.clip(image, 0, 255).astype('uint8'))
    image.save(path)
    return K.material(f'chess_{name}', rough=rough, metal=metal, clear=clear, image=path)


def _font(size, bold=False):
    return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)


def _wrap(ob, period, height, offset=0., phase=0.):
    """Cylindrical UVs. Unwrap each polygon across the seam before interpolating."""
    mesh = ob.data
    uv = (mesh.uv_layers.active or mesh.uv_layers.new()).data
    for face in mesh.polygons:
        mid = atan2(face.center.y, face.center.x)
        for k in face.loop_indices:
            p = mesh.vertices[mesh.loops[k].vertex_index].co
            a = atan2(p.y, p.x)
            u = a/(2*pi) + round((mid-a)/(2*pi))
            uv[k].uv = u*period+phase, (p.z*1000+offset)/height


def filament(blue=False):
    # Spool colour, slightly irregular .24 mm layers and the print's start seam.
    rng = np.random.default_rng(47)
    y, x = np.mgrid[:512, :512]/512
    layer = 48*y + .035*np.sin(12*pi*x) + .04*np.sin(4*pi*x+10*pi*y)
    value = (1 + .044*np.cos(2*pi*layer) - .14*np.exp(-((layer % 1-.5)/.14)**2)
             + rng.normal(0, .024, x.shape) + rng.normal(0, .022, 48)[layer.astype(int) % 48])
    if blue:
        # Variation along the extrusion path of the silk filament.
        value += .058*np.cos(2*pi*x*5) + .047*np.sin(28*pi*x) + .018*np.cos(94*pi*x)
        value -= .12*np.exp(-((x-.818-.0009*np.cos(layer))/.0018)**2)
        return _map('silk_blue', value[..., None]*[81, 133, 255], .25, .20)
    return _map('abs', value[..., None]*[19, 18, 20], .25, .14)


def layers(ob):
    _wrap(ob, 1, 11.52, phase=.5)


def deck(ob):
    # Flat extrusion runs on the motor deck, and a black surround at the cable entry.
    y, x = (np.mgrid[:512, :512]-255.5)*.18
    r = np.hypot(x, y)
    trace = np.where((r > 43) | (r < 21), r, (x-y)*.707)/.45
    v = .98 + .046*np.cos(2*pi*trace) + .015*np.sin(4*pi*r)
    color = v[..., None]*[85, 135, 252]
    color[(abs(x) < 10.1) & (y > 32)] = [23, 22, 29]
    ob.data.materials[0] = _map('motor_deck', color, .33, .12)
    K.fit_uv(ob, (-.04608, -.04608), (.04608, .04608))


def knurl():
    # Dark grooves across the existing upright teeth, 96 diamonds around the cup.
    y, x = np.mgrid[:256, :768]
    a, b = (x/32+y/42) % 1, (x/32-y/42) % 1
    k = 5 + 21*np.minimum(1-abs(2*a-1), 1-abs(2*b-1)) + 48*(a < .19)*(b < .8) + 18*(b < .18)*(a < .68)
    k += 2*np.cos(2*pi*y/3)
    # Flat first layer, diagonal raster inside five perimeter passes.
    y, x = (np.mgrid[:768, :768]-383.5)*(.106496*1000/768)
    r = np.hypot(x, y)
    trace = np.where(r < 48.5, (x+y)*.707, r-48.5)/.43
    v = (23 + 13*np.cos(trace*2*pi) - 8*np.exp(-((trace % 1-.5)/.11)**2)
         + 3.8*np.sin(1.1*x+1.1*y) + np.random.default_rng(71).normal(0, 2, r.shape))
    v += 9*np.exp(-((r-48.5)/.17)**2)
    # Uneven sheen and a few scuffs on the flat face.
    v += 6*np.exp(-((x-21)**2/56+(y-24)**2/124))
    for tx, ty, slope, length in [(6, -35, .3, 12), (19, 8, 1.28, 6), (-32, -7, -.48, 9)]:
        v += 14*np.exp(-((y-ty-slope*(x-tx))/.12)**2-((x-tx)/length)**2)
    # Pack both patterns into one map to keep even face order unchanged.
    atlas = np.vstack((k, v))
    return _map('crosscut', np.rint(atlas/2)[..., None]*[1.8, 1.8, 2.0], .31, .32)


def cup_finish(cup):
    _wrap(cup, 4, 80)
    mesh = cup.data
    for f in mesh.polygons:
        for k in f.loop_indices:
            p = mesh.vertices[mesh.loops[k].vertex_index].co
            uv = mesh.uv_layers.active.data[k].uv
            if abs(f.normal.z) > .98:
                uv[:] = .5+p.x/.106496, .375+.75*p.y/.106496
            else:
                uv.y = .76+uv.y*.92
    return cup


def motor():
    y, x = (np.mgrid[:384, :384]-191.5)/24
    r = np.hypot(x, y)
    v = 218 + 9*np.sin(47*r) + np.random.default_rng(81).normal(0, 6, r.shape)
    a = v[..., None]*[1., .985, .952]
    a[r < 2.9] = [75, 61, 49]
    a[r < 2.62] = [203, 147, 74]
    a[r < 1.55] = [56, 43, 40]
    a[(r > 6.14) & (r < 6.44)] *= .54
    for s in (-1, 1):
        a[(x-4.6*s)**2 + (y-.8*s)**2 < .48] = [40, 37, 38]
    return _map('bearing', a, .32, .49)


def graduated():
    # Graduations on two frosted write-on strips. Use opaque ink on the existing
    # faces of the barrel. The clear plastic between them has no printing.
    im = Image.new('RGB', (768, 900), (237, 238, 238))
    d = ImageDraw.Draw(im)
    for x in (257, 481):
        for i in range(1, 16):
            y = round(24*(3.4 + (15-i)*1.24 + max(0, 6-i)**1.55*.74))
            w = 45 if i % 5 == 0 else 22
            d.line((x-w, y, x, y), fill=(115, 131, 143), width=6)
            if not i % 5:
                d.text((x+6, y), f'{i/10:g}', font=_font(27, True), fill=(99, 114, 126), anchor='lm')
    d.rectangle((0, 31, 767, 36), (190, 199, 208))
    return _map('measure', im, .41)


def tube_finish(body, lid):
    pp = K.material('chess_polypropylene', (.98, .99, .99), .215, clear=.8)
    def plain(c, n):
        a = abs(atan2(c.y, c.x))*180/pi
        return not (-.0265 < c.z < -.0008 and 97.5 < a < 150)
    K.paint(body, pp, plain)
    _wrap(body, 1, 37.5, 36)
    im = Image.new('RGB', (256, 256), (247, 245, 241))
    d = ImageDraw.Draw(im)
    for r, v in [(110, 186), (104, 255), (86, 223), (15, 204), (12, 255)]:
        d.ellipse((128-r, 128-r, 128+r, 128+r), outline=(v, v, v), width=4)
    d.text((128, 73), '1.5', font=_font(32, True), fill=(182, 182, 181), anchor='mm')
    top = _map('frosted_top', im, .41)
    K.paint(lid, top, lambda c, n: n.z > .98)
    K.fit_uv(lid, (-.0066, -.0066), (.0066, .0066))


def _box(name, lo, hi, mat, r=0, n=2):
    return K.box(name, np.divide(lo, 1000), np.divide(hi, 1000), mat, r/1000, n)


def _turn(name, profile, mat, n=24, at=(0, 0, 0), rot=(0, 0, 0)):
    part = K.revolve(name, [(r/1000, z/1000) for r, z in profile], mat, n)
    return K.move(part, np.divide(at, 1000), rot)


def _paper():
    rng = np.random.default_rng(18)
    y, x = np.mgrid[:1024, :1024]/1024
    # Broad shallow creases where the paper roll was folded, with fine fibres.
    field = rng.normal(0, 1.9, x.shape)
    for w, h, scale in [(14, 12, 1.65), (45, 51, .85), (7, 135, .9), (110, 6, .5)]:
        noise = Image.fromarray(rng.standard_normal((h, w)).astype('f'))
        field += scale*np.asarray(noise.resize(x.shape, Image.Resampling.BICUBIC))
    for y0, slope, width in [(.19, -.031, .009), (.44, .018, .013), (.78, -.014, .006)]:
        s = (y-y0-slope*x-.003*np.sin(x*14))/width
        field += 9*s*np.exp(-s*s)
    return _map('buff_paper', field[..., None]+[227, 202, 184], .77)


def _bench():
    from models.furniture import white_leg_table
    parts = white_leg_table()
    top = parts[0]
    # Keep the original support vertices and table frame.
    paper = _paper()
    top.data.materials[1] = paper
    K.box_uv(top, .78)
    # Rear leaf with a quarter-round sweep up the wall.
    parts.append(_box('leaf', (-350, -345, -25), (350, 0, -1), top.data.materials[0], 1))
    def sweep(r):
        return [(-.19-r*sin(a), .12-r*cos(a)) for a in np.linspace(0, pi/2, 20)]
    profile = [(.0012, 0)] + sweep(.12) + [(-.310, .53), (-.311, .53)] + sweep(.121)[::-1] + [(0, -.001), (.00035147, -.00035147)]
    back = K.extrude('sweep', profile, -.45, .45, paper, axes='yzx')
    uv = back.data.uv_layers.new().data
    for loop in back.data.loops:
        x, y, z = back.data.vertices[loop.vertex_index].co
        dist = -y if y >= -.19 else .19+.12*atan2(-y-.19, max(0, .12-z))+max(z-.12, 0)
        uv[loop.index].uv = x/.78, -dist/.78
    return parts+[back]


@model
def centrifuge_bench():
    """Worktop with a paper roll and lab supplies, origin at its rear edge."""
    parts = _bench()
    equipment = _rack()+_pipette()+_gloves()
    return parts+[K.move(ob, (0, .22, 0), (0, 0, 180)) for ob in equipment]


@model
def centrifuge_room():
    """Small studio with a bank of lights over the work and a cool fill strip."""
    wall = K.material('chess_limewash', (.91, .87, .81), .87)
    rng = np.random.default_rng(23)
    grain = rng.normal(0, 5, (512, 512))
    grain[rng.random(grain.shape)<.03] -= 40
    grain[:2] -= 34
    grain[:, :2] -= 34
    floor = _map('linoleum', grain[..., None]+[150, 147, 135], .5)
    parts = [K.box('floor', (-2.8, -2.8, -.15), (2.8, 1.6, 0), floor),
             K.box('ceiling', (-2.6, -2.6, 3), (2.6, 1.4, 3.15), wall)]
    K.box_uv(parts[0], .54)
    base = K.material('chess_plinth', (.32, .32, .30), .54)
    for x in (-2.59, 2.59):
        parts.append(K.box('skirting', (x-.01, -2.6, 0), (x+.01, 1.4, .09), base, .004, 1))
    for y in (-2.7, 1.5):
        parts.append(K.box('wall', (-2.6, y-.1, 0), (2.6, y+.1, 3), wall))
    for x in (-2.7, 2.7):
        parts.append(K.box('wall', (x-.1, -2.6, 0), (x+.1, 1.4, 3), wall))
    # Low cupboard at the edge of the wrist view.
    paint = K.material('chess_enamel', (.8, .855, .84), .38)
    chrome = K.material('chess_pulls', (.8, .79, .75), .28, .78)
    parts.extend([K.box('toe', (-2.56, -1.4, 0), (-2.12, 1., .1), base),
                  K.box('case', (-2.59, -1.4, .1), (-2.04, 1., .81), paint, .006, 2),
                  K.box('counter', (-2.6, -1.416, .81), (-1.99, 1.016, .848), base, .006, 2)])
    for i in range(6):
        y = -1.2+i*.4
        parts.append(K.box('door', (-2.04, y-.197, .104), (-2.02, y+.197, .805), paint, .003, 1))
        x = y+(.156 if i%2==0 else -.156)
        parts.append(K.box('pull', (-2.02, x-.008, .56), (-1.992, x+.008, .74), chrome, .006, 2))
    for i, (x, y, w, h, rgb, power) in enumerate([
            (.10, -1.55, .86, .44, (1., .958, .905), 31.),
            (-1.24, -.36, .32, 1.18, (1., .99, .97), 13.),
            (.94, .46, .36, 1.16, (.90, .94, 1.), 11.),
            (-.16, .66, .88, .27, (1., .944, .89), 10.)]):
        diffuser = K.material(f'chess_diffuser{i}', rgb, .6, emit=power)
        parts.append(K.box('fixture', (x-w/2-.02, y-h/2-.02, 2.86), (x+w/2+.02, y+h/2+.02, 3.), wall, .012, 2))
        parts.append(K.box('light', (x-w/2, y-h/2, 2.85), (x+w/2, y+h/2, 2.86), diffuser))
    return parts


def _rack():
    """Two decks with open bores and capped conical sample tubes, back left."""
    frame = K.material('chess_rack', (.96, .69, .28), .45)
    cream = K.material('chess_rim', (.99, .86, .57), .39)
    label = Image.new('RGB', (336, 600), '#fcfcfc')
    ink = ImageDraw.Draw(label)
    ink.rounded_rectangle((65, 76, 143, 386), 17, fill='#f5f6f7', outline='#a3b1be', width=4)
    for i in range(1, 15):
        y = 515 - 31*i
        ink.line((160, y, 226 if i%5 else 244, y), fill='#425372', width=5)
        if i % 5 == 0:
            ink.text((252, y), str(i), font=_font(33, True), anchor='lm', fill='#394568')
    pp = _map('vial', label, .4)
    clear = K.material('chess_sample_pp', (.99, .994, 1.), .24, clear=.89)
    caps = [K.material('chess_teal', (.14, .57, .59), .33),
            K.material('chess_berry', (.78, .33, .38), .35)]
    holes = [(x*22, y*22) for y in (1, 0, -1) for x in range(-3, 4)]
    parts = [_box('rack_foot', (-84, -38, 0), (84, 38, 4), frame, 1.7)]
    for s in (-1, 1):
        parts.append(_box('rack_side', (s*80-2, -36, 3), (s*80+2, 36, 54), frame, 1))
    for z, r in [(15, 7.6), (51, 8.7)]:
        shelf = _box('deck', (-79, -36, z), (79, 36, z+3), cream if z < 20 else frame, 1)
        for x, y in holes:
            K.cut(shelf, _turn('bore', [(0, 0), (r, 0), (r, 6), (0, 6)], frame, 16, (x, y, z-1)))
        parts.append(shelf)
    # Translucent polypropylene, write-on patches, ribbed screw caps.
    for i in (0, 1, 4, 7, 9, 12, 17):
        x, y = holes[i]
        parts.append(_turn('sample', [(0, 4), (2, 4), (7.25, 19), (7.25, 85), (6.68, 85),
                                      (6.68, 19), (1.7, 5), (0, 5)], pp, 16))
        K.paint(parts[-1], clear, lambda c, n: c.z < .019 or c.y > -.005 or n.y > -.5)
        _wrap(parts[-1], 1, 84, -3, .78)
        K.move(parts[-1], (x/1000, y/1000, 0))
        cap = caps[int(i in (4, 12))]
        parts.append(_turn('cap_lip', [(0, 82), (8.8, 82), (9.25, 82.55), (9.25, 84), (0, 84)],
                           cap, 20, (x, y, 0)))
        def rim(z, r, teeth):
            return [((x+(r-teeth*(j % 2))*cos(pi*j/24))/1000,
                     (y+(r-teeth*(j % 2))*sin(pi*j/24))/1000, z/1000) for j in range(48)]
        parts.append(K.loft('sample_lid', [rim(84, 9, .45), rim(92, 9, .45), rim(92.5, 8.4, 0),
                                           rim(92.5, 7.45, 0), rim(92, 7, 0)], cap))
    return [K.move(part, (-.209, .247, 0), (0, 0, -8)) for part in parts]


def _pipette():
    """Adjustable pipette lying across the back of the bench."""
    blue = K.material('chess_blue_trim', (.078, .30, .45), .34)
    trim = K.material('chess_charcoal', (.153, .176, .195), .4)
    white = K.material('chess_pipette', (.965, .963, .926), .37)
    metal = K.material('chess_ejector', (.73, .74, .75), .27, .77)
    parts = []
    def piece(name, profile, mat):
        parts.append(_turn(name, profile, mat, 24, rot=(0, 90, 0)))
    piece('tip_cone', [(0, 0), (1.3, 0), (2.5, 1), (3, 18), (2.7, 20), (3, 22), (3, 30), (0, 30)], white)
    piece('ejector', [(0, 30), (3.6, 30), (4, 31), (5.5, 74), (0, 74)], metal)
    piece('ferrule', [(0, 74), (6, 74), (8, 83), (8, 88), (0, 88)], trim)
    piece('trim', [(0, 88), (9, 88), (9.8, 89), (10, 93), (0, 93)], blue)
    piece('barrel', [(0, 93), (10, 93), (11, 97), (11.8, 118), (12.4, 159), (13, 164),
                     (13, 170), (12.2, 171), (0, 171)], white)
    piece('dial', [(0, 171), (11, 171), (11, 176), (10, 177), (0, 177)], blue)
    piece('shaft', [(0, 177), (4, 177), (4, 196), (0, 196)], trim)
    piece('button', [(0, 196), (7.5, 196), (8.5, 197), (8.5, 202), (8, 203), (0, 203)], blue)
    parts += [_box('guard', (154, 6, -5), (171, 25, 5), white, 4, 3),
              _box('hook', (161, 19, -5), (180, 27, 5), white, 3.7, 3),
              _box('eject', (170, -12, -4), (187, -6, 4), white, 2),
              _box('eject_key', (185, -14, -5), (190, -5, 5), blue, 2)]
    im = Image.new('RGB', (384, 144), '#1b2b32')
    d = ImageDraw.Draw(im)
    d.text((18, 71), 'µL', font=_font(62), anchor='lm', fill='white')
    for i, val in enumerate('100'):
        x = 130+i*80
        d.rounded_rectangle((x, 16, x+72, 127), 8, '#f6f5ed')
        d.text((x+36, 72), val, font=_font(84, True), anchor='mm', fill='#111a27' if i < 2 else '#c33c31')
    window = _box('volume', (119, -6, 10), (149, 6, 12.9), _map('volume', im, .24), .95)
    parts.append(K.fit_uv(window, (.119, -.006), (.149, .006)))
    # The grip tapers from 11.8 to 12.4 mm over 41 mm. Rest that section flat.
    for ob in parts:
        K.move(ob, rot=(0, -np.degrees(np.arctan(.6/41)), 0))
    lift = -min(v.co.z for ob in parts for v in ob.data.vertices)
    return [K.move(ob, (.083, .129, lift), (0, 0, 14)) for ob in parts]


def _carton_print():
    im = Image.new('RGB', (1080, 360), '#fbfaf3')
    d = ImageDraw.Draw(im)
    teal, ink = '#35848b', '#223f50'
    d.polygon([(0, 0), (195, 0), (285, 360), (0, 360)], teal)
    for i in range(15):
        d.arc((-420+i*24, -40, 12+i*19, 530), 236, 337, '#76b2b5', width=2)
    d.rectangle((0, 320, 1080, 360), ink)
    d.text((310, 91), 'NITRILE', font=_font(96, True), fill=ink, anchor='lm')
    d.text((318, 175), 'Examination gloves', font=_font(47), fill=teal, anchor='lm')
    d.text((318, 257), 'POWDER FREE     •     NON-STERILE', font=_font(24, True), fill=ink, anchor='lm')
    d.rounded_rectangle((873, 52, 1020, 198), 18, '#d87846')
    d.text((946, 126), 'M', font=_font(105, True), fill='white', anchor='mm')
    d.text((946, 260), '100 pcs', font=_font(33, True), fill=ink, anchor='mm')
    return _map('carton', im, .6)


def _gloves():
    """Folded paperboard with an oval dispensing hole and crumpled blue nitrile."""
    card = K.material('chess_card', (.955, .941, .902), .72)
    teal = K.material('chess_glove_trim', (.21, .50, .54), .6)
    nitrile = K.material('chess_nitrile', (.43, .68, .88), .53)
    shade = K.material('chess_fold', (.27, .47, .72), .54)
    box = _box('gloves', (-108, -55, 0), (108, 55, 65), card, 1.8)
    K.paint(box, _carton_print(), lambda c, n: n.y < -.8)
    K.paint(box, teal, lambda c, n: abs(n.x) > .8)
    K.fit_uv(box, (-.108, 0), (.108, .065), axes=(0, 2))
    lid = _box('tear_panel', (-108, -55, 65), (108, 55, 66), card, .4, 1)
    hole = K.oval(0, 0, .074, .032, .032, 2.3, 40)
    K.cut(lid, K.extrude('opening', hole, .064, .068, card))
    im = Image.new('RGB', (864, 440), '#faf8f0')
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 150, 440), '#35848b')
    d.text((74, 220), 'M', font=_font(82, True), fill='white', anchor='mm')
    d.text((815, 380), 'NITRILE   /   100', font=_font(26, True), fill='#35848b', anchor='rm')
    for t in np.arange(0, 360, 5):
        d.arc((118, 80, 746, 360), t, t+2.6, '#36717d', width=2)
    lid.data.materials[0] = _map('perforation', im, .68)
    parts = [box, K.fit_uv(lid, (-.108, -.055), (.108, .055))]
    # Irregular ridges run along the folds of the top glove.
    for i in range(5):
        rings = []
        for j in range(17):
            t = j/8-1
            f = max(.04, 1-t*t)**.5
            x = t*(64-6*abs(i-2))
            y = (i-2)*9.6*f+3*sin(5*t+i)
            h = (10+4*sin(7*t-i)+2*cos(15*t+i))*f+.5
            rings.append([((x+2*sin(k*pi/4)*f)/1000, (y+7.9*f*cos(k*pi/4)+.27*h*sin(k*pi/4))/1000,
                           (65+h*(.45+.55*sin(k*pi/4)))/1000) for k in range(8)])
        parts.append(K.loft('fold', rings, shade if i == 3 else nitrile))
    return [K.move(ob, (.218, .310, 0), (0, 0, 6)) for ob in parts]
