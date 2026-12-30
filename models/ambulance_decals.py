"""Surface printing and Assembly101 capture bench for the c08c take-apart van.

All artwork is generated in millimetres, including the schematic on the handout.
Small lettering is inferred from its placement in C10118.
"""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K

LIME = '#58b417'
MILK = '#fcfbf3'
GREY = '#767877'
INK = '#202122'
JADE = '#2b794b'


def plastic(name, colour, rough=.285, metal=0., emit=0.):
    rgb = tuple(c / 255 for c in bytes.fromhex(colour[1:]))
    return K.material('ambulance_' + name, rgb, rough, metal, emit=emit)


def printed(name, im, rough=.34):
    path = K.TEX / ('ambulance_' + name + '.png')
    im.save(path)
    return K.material('ambulance_' + name, rough=rough, image=path)


def font(px):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', px)


class Print:
    """One atlas per moulding. Preserve face order, including across paint edges."""
    def __init__(self, w, h, base, scale=9):
        self.s = scale
        self.im = Image.new('RGB', (round(w*scale), round(h*scale)), base)
        self.draw = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, r, colour, rim=None, line=.18):
        s = self.s
        self.draw.rounded_rectangle((x*s, y*s, (x+w)*s, (y+h)*s), r*s,
                                    colour, rim, max(1, round(line*s)))

    def disc(self, x, y, r, colour):
        self.draw.ellipse(tuple(self.s*t for t in (x-r, y-r, x+r, y+r)), colour)

    def label(self, x, y, size, text, colour):
        self.draw.text((x*self.s, y*self.s), text, fill=colour,
                       font=font(round(size*self.s)), anchor='mm')

    def screw(self, x, y, r=4.8):
        for k, colour in [(1, '#4e524b'), (.94, '#c3c4ba'), (.82, '#737574'),
                          (.7, '#929594'), (.47, '#6b6d6b')]:
            self.disc(x, y, r*k, colour)
        for a, b in ((.50, .13), (.13, .50)):
            self.rect(x-a*r, y-b*r, 2*a*r, 2*b*r, .18, '#242625')

    def apply(self, name, parts, project, rough=.32):
        mat = printed(name, self.im, rough)
        w, h = self.im.size
        for ob in parts:
            data = ob.data
            data.materials[0] = mat
            uv = (data.uv_layers.get('UVMap') or data.uv_layers.new(name='UVMap')).data
            for f in data.polygons:
                for j in f.loop_indices:
                    p = data.vertices[data.loops[j].vertex_index].co * 1000
                    u, v = project(f.center*1000, f.normal, *p) or (.45, .45)
                    uv[j].uv = u*self.s/w, 1-v*self.s/h


def box_print(shell):
    a = Print(84, 148, MILK)
    for side in (0, 1):
        b = side*40
        a.rect(18.9, b+11.9, 46.2, 16.2, .7, '#e6e6da', '#c1c3b3')
        a.rect(19.4, b+12.5, 45.2, 15.1, .4, '#fafbf1')
        a.label(42, b+7, 2.55, 'EMERGENCY  MEDICAL  SERVICE', JADE)
        for i in range(25):
            x = (6+3*i if side == 0 else 78-3*i)
            sign = 1-2*side
            pts = [(x+sign*dx, b+34+dy) for dx, dy in
                   [(0, 0), (1.3, -1.6), (2.56, -1.6), (1.3, 0), (2.56, 1.6), (1.3, 1.6)]]
            a.draw.polygon([(u*a.s, v*a.s) for u, v in pts], JADE)
        for x in (5.4, 73.6):
            a.rect(x, b+4, 5, 25, .9, None, '#deded4')
            for y in (7, 8, 9):
                a.rect(x+.6, b+y, 3.8, .48, .15, '#caced0')
    a.rect(5, 85, 74, 58, 3, None, '#dedfce', .45)
    a.rect(5, 98, 12, 32, 4, '#eeeee6', '#cbcdc1')
    for x in (12, 72):
        for y in (92, 136):
            a.screw(x, y, 4.85)
    a.disc(55, 114, 2, '#c7c7be')
    a.disc(55, 114, 1.55, '#555555')

    def project(c, n, x, y, z):
        if abs(n.y) > .99 and abs(c.y) > 30.9:
            return (42+x, 40-z) if n.y < 0 else (42-x, 80-z)
        if n.z > .99 and c.z > 37.9:
            return 42+x, 114-y

    a.apply('coachwork', [shell], project)


def roof_print(cap, ears):
    a = Print(60, 73, GREY)
    a.rect(11, 3, 38, 52, 4, None, '#909491', .6)
    a.rect(26.8, 13.6, 12.4, 30.8, 4, '#e8e9dd', '#52575b', .46)
    a.rect(27.5, 14.6, 11, 28.8, 3, MILK)
    a.label(30, 64, 2.4, 'EMERGENCY', MILK)

    def project(c, n, x, y, z):
        if n.z > .99:
            return 34+x, 29-y
        if abs(n.y) > .99:
            return (27+x if n.y < 0 else 33-x), 69.5-z

    a.apply('visor', [cap], project)
    a = Print(14, 14, GREY, 16)
    a.screw(7, 7, 5.46)
    a.apply('roof_screws', ears, lambda c, n, x, y, z:
            (x+23, 12.5-z) if abs(n.y) > .99 else None)


def hatch_print(cap):
    a = Print(50, 50, LIME)
    a.rect(3, 4, 44, 42, 2, '#5fb31b', '#529e21', .55)
    a.rect(5, 6, 18, 38, 1.5, LIME, '#92d737', .6)
    for y in range(10, 43, 3):
        a.rect(7, y, 14, .68, .22, '#53a824')
    a.disc(34, 25, 7, '#4e9625')
    a.disc(34, 25, 6.3, '#86ce31')
    a.screw(34, 25, 5.4)
    a.apply('hatch', [cap], lambda c, n, x, y, z:
            (x+18.5, 25-y) if n.z > .99 else None)


def cab_print(parts):
    a = Print(60, 49, LIME)
    a.disc(8.2, 15, 4.1, '#ddf0ca')
    a.disc(8.2, 15, 3.68, '#7cc532')
    a.disc(8.2, 15, 3.35, '#e8f1d6')
    a.rect(7.4, 12.5, 1.6, 5, .15, JADE)
    a.rect(5.7, 14.2, 5, 1.6, .15, JADE)
    for i in range(3):
        a.rect(4+i*5, 29, 2.8, 6, 1.2, '#4a9f1e')
        a.rect(4+i*5, 29, 2.45, 5.8, 1.2, '#83cd27')
    for x in (14.5, 48):
        a.rect(x, 4, .6, 30, .1, '#56aa24')
    a.apply('doors', [p for p in parts if p.name.split('.')[0] in ('side_low', 'b_pillar')],
            lambda c, n, x, y, z: (x+26, 48-z) if abs(n.y) > .99 and abs(c.y) > 27 else None)
    a = Print(54, 21, LIME)
    for x in (3, 42):
        a.rect(x, 3, 9, 6.5, 1.4, '#c7d0c4', '#51733d', .4)
        a.rect(x+.8, 3.7, 7.4, 5, 1, MILK)
        for i in range(5):
            a.rect(x+1.5+i*1.36, 4, .45, 4.4, .1, '#d2dccd')
    for y in (3, 5.2, 7.4):
        a.rect(14, y, 26, 1.35, .5, '#397e1e')
    a.apply('nose', [parts[-1]], lambda c, n, x, y, z:
            (27+y, 20-z) if n.x > .99 and c.x > 33 else None)


def bumper_print(bar):
    a = Print(62, 21, GREY)
    a.rect(3.2, 3, 55.6, 15, 2, '#818485', '#555757', .45)
    for y in (5, 7.5, 10, 12.5, 15):
        a.rect(12, y, 38, 1.4, .5, '#414444')
        a.rect(12, y+1.25, 38, .35, .1, '#b4b6b0')
    for x in (5, 51):
        a.rect(x, 5, 6, 11, 1.3, '#595e5d')
        a.rect(x+.7, 5.8, 4.6, 9.4, .8, '#a4aaa5')
    a.screw(31, 10.5, 7)
    a.apply('grille', [bar], lambda c, n, x, y, z: (31+y, 19.25-z) if n.x > .99 else None)


def deck_print(deck, chassis=False):
    base = INK if chassis else LIME
    shade = '#101012' if chassis else '#4b991b'
    edge = '#37363a' if chassis else '#92d43c'
    w, h = (132, 48) if chassis else (86, 68)
    a = Print(w, h+46, base, 7)
    a.rect(4, 4, w-8, h-8, 3.5, None, shade, 1.2)
    a.rect(5, 5, w-10, h-10, 3.3, None, edge, .5)
    if chassis:
        for i in range(7):
            a.rect(50+i*5, 6, 2.5, 36, .4, shade, edge)
        for x in (10, 64, 122):
            for y in (12, 36):
                a.disc(x, y, 3, edge)
                a.disc(x, y, 2.4, '#0a0909')
    else:
        for x in (36.5, 49.5):
            for y in (27.5, 40.5):
                a.disc(x, y, 3.5, edge)
                a.disc(x, y, 2.85, shade)
                a.disc(x, y, 2, '#274514')
        a.screw(43, 34, 4.1)
        for x in (8, 66):
            a.rect(x, 13, 12, 42, 2, None, shade, .45)
    if chassis:
        for centre in (28, 98):
            a.disc(centre, h+27, 23, '#161619')
            a.disc(centre, h+27, 20.6, '#19191c')
            a.disc(centre, h+27, 11.2, '#101012')
            a.disc(centre, h+27, 9.3, '#252527')
        for y in (h+8, h+37):
            a.rect(5, y, 118, .5, .2, '#303035')
    else:
        a.rect(4, h+4, 78, 6, 1.3, None, shade, .42)
        a.rect(60, h+5, 19, 4, .65, '#68aa23')
        for x in range(62, 79, 3):
            a.rect(x, h+5.6, 1, 2.8, .1, '#8ebd27')
        for y, colour in ((h+11, shade), (h+11.6, edge)):
            pts = [(2, y), (18, y), (23, y-4), (54, y-4), (59, y), (84, y)]
            a.draw.line([(u*a.s, v*a.s) for u, v in pts], colour, 4)

    def project(c, n, x, y, z):
        u = x+(64 if chassis else 43)
        if n.z > .99 and c.z > (37 if chassis else 9):
            return u, h/2-y
        if abs(n.y) > .99 and abs(c.y) > (21.9 if chassis else 31.9):
            return u, h+(41 if chassis else 13)-z

    a.apply('frame' if chassis else 'tray', [deck], project)


def laminate():
    """Painted grain, scuffs and two amber adhesive marks on the filming table."""
    rng = np.random.default_rng(9035)
    h, w = 1200, 1800

    def field(x, y):
        grain = Image.fromarray(rng.standard_normal((y, x)).astype('f'))
        return np.array(grain.resize((w, h), Image.Resampling.BICUBIC))

    y, x = np.mgrid[-400:400:h*1j, -600:600:w*1j].astype('f')
    fine = field(82, 1100)
    blotch = field(31, 26)
    base = 1.7*fine + field(1800, 1200)*1.8 + field(5, 4)*1.3 + blotch*1.4
    stain = np.zeros_like(base)
    for u, v, a, b in ((-413, 195, 37, 126), (-459, 227, 60, 47),
                       (-499, 120, 12, 69), (-42, -222, 6, 86), (-9, -251, 15, 36)):
        stroke = ((x-u+.12*(y-v))/a)**2+((y-v)/b)**2
        stain += np.clip(1.45-stroke+.29*blotch+.14*fine, 0, 1)
    colour = np.array([222, 221, 202])+base[:, :, None]-np.minimum(stain, 1)[:, :, None]*[6, 23, 79]
    im = Image.fromarray(colour.clip(0, 255).astype('uint8'))
    d = ImageDraw.Draw(im, 'RGBA')
    for i in range(1350):
        u, v = rng.uniform(0, w), rng.uniform(0, h)
        d.line((u, v, u+rng.exponential(7), v+rng.normal(0, 1.8)), (79, 63, 35, int(rng.uniform(5, 40))))
    for v in (19, h-13):
        for u in range(70, w, 236):
            d.ellipse((u-4, v-4, u+4, v+4), '#aaa493', '#75746d')
            d.line((u-2, v, u+2, v), '#686863')
            d.line((u, v-2, u, v+2), '#686863')
    return printed('laminate', im, .56)


def instructions():
    """Draw a small exploded assembly diagram and parts key in the kit colours."""
    im = Image.new('RGB', (840, 1100), '#fffef7')
    d = ImageDraw.Draw(im)
    ink = '#414951'
    blue = '#3182a0'
    d.line((57, 86, 780, 86), blue, 4)
    d.text((60, 45), 'RESCUE     /     ASSEMBLY', font=font(24), fill=ink)
    d.text((770, 45), '08 C', font=font(23), fill=blue, anchor='ra')

    def iso(x, y, w, h, depth, top, side):
        a, b = (x, y), (x+w, y+w*.25)
        c, e = (x+depth, y-depth*.57), (x+w+depth, y+w*.25-depth*.57)
        d.polygon([a, b, e, c], top, ink, 2)
        for p, q in ((a, b), (b, e)):
            d.polygon([p, q, (q[0], q[1]+h), (p[0], p[1]+h)], side, ink, 2)

    for x, y in ((242, 239), (429, 292), (591, 380)):
        for k in range(y, 772, 17):
            d.line((x, k, x, k+9), '#93a4a3', 2)
    for x, y in ((403, 628), (660, 696), (182, 775), (440, 842)):
        d.ellipse((x-52, y-58, x+52, y+58), INK, ink, 4)
        for r, c in ((39, LIME), (16, GREY), (6, INK)):
            d.ellipse((x-r-5, y-r, x+r-5, y+r), c)
    iso(246, 675, 329, 67, 98, '#545660', INK)
    iso(207, 521, 217, 22, 109, '#9bd346', '#65b327')
    iso(209, 339, 210, 104, 109, '#f3f5ed', '#d8dfdb')
    iso(220, 344, 32, 22, 47, '#3d79a2', '#255479')
    d.polygon([(236, 368), (389, 406), (389, 452), (236, 413)], ink)
    iso(244, 193, 153, 27, 91, '#9bd346', LIME)
    iso(459, 549, 133, 75, 94, LIME, '#75b631')
    iso(462, 412, 132, 83, 98, '#abdf62', '#6cbb2c')
    d.polygon([(475, 434), (565, 456), (569, 505), (475, 481)], ink)
    iso(460, 304, 129, 30, 92, '#a4a6ac', GREY)
    iso(540, 290, 32, 24, 58, '#337ba0', '#bf3955')
    for k, (x, y, name) in enumerate([(209, 696, 'FRAME'), (615, 618, 'BUMPER'),
                                     (595, 433, 'CAB'), (570, 302, 'LIGHTS'),
                                     (224, 532, 'BASE'), (220, 359, 'BODY'),
                                     (250, 196, 'COVER'), (387, 853, 'WHEELS')]):
        sign = 1 if x > 400 else -1
        u, v = (702 if sign > 0 else 57), y-42
        d.line((x, y, x+sign*32, v, u+40, v), ink, 2)
        d.rectangle((u, v-13, u+95, v+13), blue)
        d.text((u+47, v), f'{k+1}  {name}', font=font(14), fill='white', anchor='mm')
    d.line((55, 932, 785, 932), ink, 2)
    for i in range(4):
        x = 116+i*183
        d.ellipse((x-16, 985, x+16, 1017), GREY)
        d.rectangle((x, 992, x+58+i*6, 1010), GREY)
        d.text((x, 1046), str([4, 2, 5, 1][i])+' ×', font=font(18), fill=ink, anchor='mm')
    return printed('manual', im, .8)



def tank_print(tanks):
    a = Print(22, 16, INK, 12)
    a.rect(2, 2, 18, 12, .9, '#242428', '#111114', .6)
    for x in (4, 16):
        a.rect(x, 1, 2, 14, .35, '#141418')
        a.rect(x, 1, .45, 14, .22, '#363639')
    for y in (3, 5, 12):
        a.rect(7, y, 8, .6, .22, '#151518')
    a.apply('tank', tanks, lambda c, n, x, y, z:
            (11+x, 25-z) if abs(n.y) > .99 and abs(c.y) > 25 else None, .43)


def spin(name, profile, mat, n=24):
    return K.revolve(name, [(r*.001, z*.001) for r, z in profile], mat, n)


def place(parts, x, y, z, yaw=0):
    for ob in parts:
        K.move(ob, (x*.001, y*.001, z*.001), (0, 0, yaw))
    return parts


def block(name, centre, size, mat, r=0):
    return K.box(name, [(c-d/2)*.001 for c, d in zip(centre, size)],
                 [(c+d/2)*.001 for c, d in zip(centre, size)], mat, r*.001, 2)


def _wheel_ring(name, profile, mat, segments):
    """Double angular sampling. Keep each extra point within 95 µm of its chord."""
    ring = spin(name, profile, mat, 2*segments)
    for v in ring.data.vertices:
        # spin emits complete rings in order, starting at angle zero.
        if v.index % 2:
            r = v.co.xy.length
            v.co.xy *= min(1., cos(pi/segments) + .000095/r)
    return ring


def tools(m):
    out = []
    tyre = plastic('tyre', '#1e1e20', .26)
    for x, y in ((278, -56), (324, -47), (265, -12), (307, -3)):
        casing = _wheel_ring('tyre', [(14, .8), (17.7, .05), (19.6, .4), (21, 2.7),
                                      (21, 15.4), (20.3, 17.4), (18.5, 18.6), (14, 18.6)], tyre, 32)
        rim = _wheel_ring('hub', [(6, 1), (14.2, 1), (14.2, 18.3), (13, 18.9),
                                  (11.8, 18.9), (11.3, 17.7), (7.4, 17.7), (7, 19), (6, 19)], m['green'], 24)
        out.extend(place([casing, rim], x, y, 0))

    # The short black driver is laid on its side. The flutes are in the grip itself.
    rubber = plastic('rubber', '#222126', .49)
    section = [(0, 11), (1.2, 13), (4, 14), (12, 14.5), (46, 14.5),
               (51, 13), (56, 10), (59, 10), (60, 13), (63, 13), (64, 12)]
    grip = K.loft('grip', [[(.001*r*cos(i*pi/12), .001*r*sin(i*pi/12), .001*z)
                            for i in range(24) for r in [radius-(1.6 if i % 3 == 0 and 10 < z < 50 else 0)]]
                           for z, radius in section], rubber)
    badge = Print(37, 30, '#222126', 9)
    badge.label(18.5, 15, 5, 'STANLEY', '#fac837')
    badge.apply('handle', [grip], lambda c, n, x, y, z:
                (z-10, y+15) if c.x < -8 and 11 < c.z < 47 else None, .49)
    steel = plastic('steel', '#bcbcb4', .36, .7)
    bit = spin('driver', [(0, 62), (4.6, 62), (4.6, 94), (3.7, 96), (0, 96)], steel, 12)
    tip = [block('blade', (0, 0, 98), sz, steel, .35) for sz in ((7, 2, 7), (2, 7, 7))]
    tail = spin('end', [(0, -1), (6, -1), (7, 0), (0, 0)], m['red'], 6)
    out += place([K.move(o, rot=(0, 90, 0)) for o in (grip, bit, *tip, tail)], 307, 154, 14.5, -105)

    # Grey toy bolts, tilted so both head and tip lie on the laminate.
    for x, y, yaw in [(264, 17, 50), (339, 34, 146), (250, -124, -27),
                      (317, -86, 85), (230, 202, 131), (-239, -86, -72),
                      (-235, 81, 110), (-267, 48, 44)]:
        profile = [(0, 0), (6.6, 0), (7.6, .9), (7.6, 4), (8.5, 4), (8.5, 5.5), (4.2, 5.5)]
        for z in (7, 10.6, 14.2, 17.8):
            profile.extend([(4.2, z), (5.25, z+.6), (4.2, z+1.9)])
        profile.extend([(3.8, 21), (0, 21)])
        screw = spin('fastener', profile, m['grey'], 12)
        a = Print(18, 18, GREY, 6)
        a.screw(9, 9, 7.6)
        a.apply('recess', [screw], lambda c, n, x, y, z: (9+x, 9-y) if n.z < -.99 else None)
        out.extend(place([K.move(screw, rot=(0, 103, 0))], x, y, 9.52, yaw))
    return out


def bench(m):
    desk = K.box('top', (-.60, -.40, -.03), (.60, .40, 0), laminate(), .003, 2)
    K.fit_uv(desk, (-.60, -.40), (.60, .40))
    P = [desk, *tools(m)]
    paper = plastic('paper', '#f5f4e8', .8)
    for i, (dx, dy, yaw) in enumerate([(0, 2, -5), (3, -3, 3), (-9, -2, 18)]):
        page = block('leaf', (0, 0, .14+i*.28), (184, 244, .28), paper if i < 2 else instructions())
        K.fit_uv(page, (-.092, -.122), (.092, .122))
        P.extend(place([page], -414+dx, 35+dy, 0, yaw+180))

    tape = plastic('tape', '#353336', .56)
    orange = plastic('foam', '#e57c31', .69)
    yellow = plastic('rail', '#ffcb16', .26)
    zinc = plastic('coupling', '#a7a9a6', .33, .68)
    wire = plastic('cord', '#97291a', .42)
    P.append(block('padding', (0, 403, -11), (1196, 26, 33), orange, 7))
    for x in range(-540, 560, 180):
        P.append(block('strap', (x, 403, -10), (18, 28, 34), tape, 4))
    P.append(K.move(spin('crossbar', [(0, -110), (16, -110), (16, 110), (0, 110)], yellow, 20),
                    (0, .523, .097), (0, 90, 0)))
    # Break the long diagonal faces into ten spans for the ray and contact searches.
    def brace_profile(radius):
        return [(0, 0), *((radius, k*76.7) for k in range(11)), (0, 767)]

    for s in (-1, 1):
        # Tubular yellow brace with a loom on its outside, held by black straps.
        rail = [spin('rail', brace_profile(16), yellow, 20)]
        for z in (10, 158, 361, 561, 748):
            mat = zinc if z == 10 else tape
            rail.append(spin('strap', [(0, z), (19, z), (19, z+16), (0, z+16)], mat, 20))
        for x in (-4, 4):
            rail.append(K.move(spin('loom', brace_profile(3), wire, 8),
                               (.001*x, s*.016, 0)))
        P.extend(place([K.move(o, rot=(0, 90, 0)) for o in rail], s*660, 0, 97, 90+s*47))
        P.append(K.move(spin('upright', [(0, -740), (16, -740), (16, 890), (0, 890)], yellow, 16),
                        (s*.66, 0, 0)))
        P.append(block('clamp', (s*660, 0, 97), (46, 49, 45), zinc, 4))
        for y in (-345, 345):
            P.append(block('leg', (s*540, y, -385), (45, 45, 710), tape, 4))

    # The edge of the recording bay, beyond the robot pedestal.
    floor = plastic('carpet', '#484649', .93)
    wall = plastic('wall', '#5e5b58', .88)
    P.extend([block('ground', (0, 0, -755), (3600, 3600, 30), floor),
              block('wall', (0, -1600, 365), (3600, 30, 2250), wall)])
    for s in (-1, 1):
        P.append(block('bench', (s*990, -1080, -45), (1130, 640, 44), tape, 6))
        for x in (505, 1470):
            for y in (-810, -1330):
                P.append(block('leg', (s*x, y, -400), (42, 42, 673), tape))
    carton = plastic('kraft', '#ad7d54', .85)
    for x, y, w, h in [(788, -985, 300, 180), (1143, -1120, 390, 318), (-834, -1128, 404, 190)]:
        for s in (-1, 1):
            P.append(block('carton', (x+s*w/2, y, h/2-23), (5, 270, h), carton))
            P.append(block('carton', (x, y+s*132, h/2-23), (w-5, 6, h), carton))
        P.append(block('box_floor', (x, y, -20), (w, 264, 6), carton))
    key = plastic('softbox', '#fffef7', emit=6.8)
    P.append(block('key', (-96, -45, 1170), (1620, 1370, 24), key))
    return P
