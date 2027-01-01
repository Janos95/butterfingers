"""Mobile mapping cart in HoloAssist R115, 316–327 s. Dimensions below in mm.
Original drawings, including the black version of the V98 label seen in the film.
"""
from math import cos, sin, pi

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K


def print_map(name, im, rough=.46, grain=0):
    if grain:
        noise = np.random.default_rng(98).normal(0, grain, (im.height, im.width, 1))
        im = Image.fromarray(np.clip(np.asarray(im) + noise, 0, 255).astype('uint8'))
    path = K.TEX / f'nav_{name}.jpg'
    im.save(path, quality=94, subsampling=0)
    return K.material('nav_'+name, rough=rough, image=path)


def text(draw, pos, line, size, color, bold=False):
    font = 'DejaVuSans'+('-Bold' if bold else '')+'.ttf'
    draw.text(pos, line, font=ImageFont.truetype(font, size), fill=color, anchor='mm')


def fastener(d, x, y, r):
    for i, c in ((1, '#090a0b'), (.75, '#727476'), (.60, '#353538')):
        a = i*r
        d.ellipse((x-a, y-a, x+a, y+a), fill=c)
    for a in [-.4, pi/2-.4]:
        u, v = r*.42*cos(a), r*.42*sin(a)
        d.line((x-u, y-v, x+u, y+v), '#08090a', max(1, r//5))


def battery_print(body, label):
    ink, small = '#e2e3e5', '#c4c7c9'
    im = Image.new('RGB', (910, 1200), '#191a1d')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((54, 12, 856, 1188), 38, '#2f3033', '#060709', 11)
    d.rounded_rectangle((67, 22, 842, 1178), 33, '#0d0e11', '#454648', 3)
    d.rounded_rectangle((85, 44, 825, 1160), 24, '#131417', '#232427', 3)
    text(d, (455, 330), 'V98', 116, ink, True)
    text(d, (455, 459), 'LI-ION BATTERY', 53, ink, True)
    text(d, (455, 521), '14.4 V    6.8 Ah    98 Wh', 36, ink)
    d.line((165, 581, 745, 581), '#888b8e', 3)
    for i, line in enumerate(['Read instructions before use.', 'Use only approved chargers.', 'Do not short circuit or open.',
                              'Keep dry and away from heat.', 'Do not expose to fire.', 'Recycle used batteries.']):
        d.ellipse((170, 622+44*i, 180, 632+44*i), small)
        d.text((202, 610+44*i), line, fill=small, font=ImageFont.truetype('DejaVuSans.ttf', 30))
    text(d, (455, 940), 'CE   ♻   Li-ion', 52, small)
    text(d, (404, 1085), 'NAV', 40, ink, True)
    text(d, (503, 1085), 'VIS', 40, '#55a4ce', True)
    K.paint(body, print_map('v98', im, .35, 2.5), lambda p, n: n.y < -.9)
    K.fit_uv(body, (-.0455, 0), (.0455, .12), (0, 2))

    im = Image.new('RGB', (910, 550), '#191b1e')
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((7, 35, 903, 496), 32, '#282a2c', '#08090b', 10)
    d.rounded_rectangle((54, 55, 856, 481), 24, '#1e2022', '#383a3c', 5)
    for x in [28, 882]:
        d.line((x, 29, x, 507), '#08090a', 9)
    for x in [82, 681]:
        d.rounded_rectangle((x, 20, x+148, 59), 8, '#101113', '#414245', 4)
    # The satin end cap catches light along the joint. A few nicks cross it.
    rng = np.random.default_rng(325)
    for _ in range(52):
        x, y = int(rng.integers(33, 866)), int(rng.choice([34, 492])+rng.normal(0, 5))
        d.line((x, y, x+int(rng.integers(2, 15)), y-2), '#737374', 2)
    K.paint(body, print_map('cap', im, .51, 5), lambda p, n: n.z > .99)
    im = Image.new('RGB', (910, 1200), '#18191b')
    d = ImageDraw.Draw(im)
    for x in [40, 870]:
        for y in [43, 606, 1157]:
            fastener(d, x, y, 30)
    for x in [224, 686]:
        d.rounded_rectangle((x-26, 4, x+26, 392), 23, '#08090b', '#323336', 5)
    d.rounded_rectangle((260, 810, 650, 1080), 13, '#101112', '#343638', 5)
    d.rectangle((312, 878, 598, 999), '#d2d0c9')
    text(d, (455, 918), 'V98  01814', 34, '#161619', True)
    text(d, (455, 966), '14.4 V   98 Wh', 24, '#272829')
    K.paint(body, print_map('back', im, .47, 3), lambda p, n: n.y > .99)
    im = Image.new('RGB', (550, 1200), '#212325')
    d = ImageDraw.Draw(im)
    for x in [35, 460]:
        d.line((x, 0, x, 1200), '#08090b', 12)
        d.line((x+10, 0, x+10, 1200), '#494b4e', 3)
    for i in range(11):
        d.rounded_rectangle((44, 360+51*i, 450, 383+51*i), 8, '#0c0d0f', '#323436', 3)
    d.rounded_rectangle((173, 957, 349, 1105), 20, '#0b0c0e', '#343639', 6)
    for i in range(4):
        d.rectangle((211+i*26, 998, 224+i*26, 1068), '#79818a')
    K.paint(body, print_map('side', im, .46, 3), lambda p, n: abs(n.x) > .99)
    uv = body.data.uv_layers.active.data
    for f in body.data.polygons:
        for li in f.loop_indices:
            x, y, z = body.data.vertices[body.data.loops[li].vertex_index].co
            if f.material_index == 2:
                uv[li].uv = .5+x/.091, 1+y/.055
            elif f.material_index == 3:
                uv[li].uv = .5-x/.091, z/.12
            elif f.material_index == 4:
                uv[li].uv = 1+y/.055, z/.12
    im = Image.new('RGB', (480, 150), '#deddd8')
    d = ImageDraw.Draw(im)
    text(d, (240, 48), 'NAVVIS', 68, '#18191b', True)
    text(d, (240, 114), 'B T   M 6   4 0 1 4', 32, '#202020')
    label.data.materials[0] = print_map('asset', im)
    K.fit_uv(label, (-.016, .104), (.016, .114), (0, 2), flip=True)



def box(name, lo, hi, material, radius=0, segments=2):
    return K.box(name, K.mm(lo), K.mm(hi), material, radius*.001, segments)


def turn(name, at, profile, mat, n=36, rot=(0, 0, 0)):
    return K.move(K.revolve(name, [K.mm(p) for p in profile], mat, n), K.mm(at), rot)


def cord(name, route, radius, mat, up):
    return K.sweep(name, K.smooth([K.mm(p) for p in route], 4), K.circle(radius*.001, 8), mat, up)


def wheel(parts, at, radius, white, black, metal):
    # Dished composite rim, rolled bead and moulded tyre with a centre groove.
    r = radius
    parts.append(turn('tyre', at, [(r-28, -21), (r-14, -21), (r-6, -18), (r-1, -11),
                                   (r, -2), (r-2, 0), (r, 2), (r-1, 11), (r-6, 18),
                                   (r-14, 21), (r-28, 21)], black, 56, (90, 0, 0)))
    parts.append(turn('wheel', at, [(0, -29), (r*.62, -29), (r*.73, -17), (r-26, -19),
                                    (r-26, 19), (r-31, 21), (r*.74, 16), (r*.66, 21),
                                    (r*.62, 28), (r*.58, 30), (0, 30)], white, 52, (90, 0, 0)))
    x, y, z = at
    for a in np.arange(3)*2*pi/3 + .37:
        p = (x+(r-47)*cos(a), y-18, z+(r-47)*sin(a))
        parts.append(turn('rim_screw', p, [(0, 0), (4, 0), (4, 2), (3, 3), (0, 3)], metal, 10, (90, 0, 0)))


def lidar(parts, center, black, graphite, blue, lens):
    x, y, z = center
    warning = Image.new('RGB', (260, 210), '#15161a')
    d = ImageDraw.Draw(warning)
    d.rectangle((31, 29, 229, 181), '#f2c525')
    d.rectangle((39, 37, 221, 173), outline='black', width=6)
    d.polygon([(130, 48), (81, 119), (179, 119)], outline='black', width=5)
    text(d, (130, 91), '✳', 38, 'black')
    text(d, (130, 146), 'LASER', 26, 'black', True)
    base = box('laser', (-3, -36, -39), (23, 36, 39), black, 3)
    K.paint(base, print_map('caution', warning), lambda p, n: n.z > .99)
    K.fit_uv(base, (-.003, -.036), (.023, .036))
    parts.append(K.move(base, K.mm(center)))
    parts.append(box('electronics', (x+20, y-32, z-36), (x+29, y+32, z+36), graphite, 2))
    parts.append(turn('laser_window', center, [(0, 26), (32, 26), (31, 73), (0, 73)], lens, 40, (0, 90, 0)))
    parts.append(turn('blue_seal', center, [(0, 68), (45, 68), (46, 69), (46, 72), (0, 72)], blue, 48, (0, 90, 0)))
    parts.append(turn('lid', center, [(0, 72), (46, 72), (46, 88), (44, 90), (0, 90)], black, 48, (0, 90, 0)))
    for i in range(3):
        parts.append(box('cooler', (x+2, y-37, z+14+5*i), (x+21, y-34, z+16+5*i), graphite))
    tag = Image.new('RGB', (180, 230), '#bdbebc')
    d = ImageDraw.Draw(tag)
    text(d, (90, 26), 'CLASS 1', 26, 'black', True)
    for i in range(6):
        d.rectangle((14, 54+14*i, 160-11*(i%3), 60+14*i), '#444549')
    for i in range(30):
        d.rectangle((12+5*i, 149, 12+5*i+i%4, 210), 'black')
    parts.append(K.fit_uv(box('laser_tag', (x+3, y-36.4, z-29), (x+21, y-35, z-6),
                              print_map('serial', tag)), K.mm((x+3, z-29)), K.mm((x+21, z-6)), (0, 2)))


def refine_cover(cover):
    """Split the exposed chords of the 12 mm edge roll. Preserve the planar
    parking surface, handle opening, mating edges and all original vertices.
    """
    import bmesh
    from mathutils import Vector

    def radial(p):
        # Centre of the nearest rolling sphere, clipped to its travel box.
        centre = Vector(min(max(t, a), b) for t, a, b in
                        zip(p, (.0805, .012, -.018), (.318, .153, 0.)))
        return p-centre

    bm = bmesh.new()
    bm.from_mesh(cover.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    # Split shared edges once, without moving either endpoint. Only the
    # outboard end is exposed in the wrist view, well past the battery.
    mid = {}
    for e in list(bm.edges):
        a, b = (v.co for v in e.verts)
        if min(a.x, b.x) < .31799:
            continue
        p = (a+b)*.5
        r = radial(p)
        if r.length < .011999:
            mid[e] = bm.verts.new(p+r.normalized()*min(.000097, .012-r.length))
    for f in list(bm.faces):
        corners = list(f.verts)
        splits = [mid.get(loop.edge) for loop in f.loops]
        count = sum(v is not None for v in splits)
        if not count:
            continue
        # Rotate so AB is always split, then BC if there are two.
        i = next(j for j in range(3) if splits[j] and (count == 3 or not splits[j-1]))
        a, b, c = corners[i:]+corners[:i]
        u, v, w = splits[i:]+splits[:i]
        bm.faces.remove(f)
        if count == 1:
            children = [(a, u, c), (u, b, c)]
        elif count == 2:
            children = [(a, u, c), (u, v, c), (u, b, v)]
        else:
            children = [(a, u, w), (u, b, v), (w, v, c), (u, v, w)]
        for triangle in children:
            bm.faces.new(triangle)
    bmesh.ops.delete(bm, geom=[e for e in mid if not e.link_faces], context='EDGES')
    bm.to_mesh(cover.data)
    bm.free()


def cart(parts, white, black):
    rubber = K.material('nav_rubber', (.084, .081, .078), .64)
    graphite = K.material('nav_graphite', (.175, .181, .19), .39, .38)
    metal = K.material('nav_chrome', (.74, .74, .72), .25, .84)
    blue = K.material('nav_blue', (.13, .43, .70), .32, .2)
    lens = K.material('nav_lens', (.049, .066, .09), .135, .35)
    # Extruded centre column. The battery side of the column ends at x=-56.5.
    outline = K.rounded_rect((-.144, -.112), (-.0565, .325), .042, 8)
    parts.append(K.extrude('mast', outline, -.184, .822, white))
    # Identification printed on the forward panel, above the sensor.
    paint = Image.new('RGB', (512, 1024), '#f0efea')
    d = ImageDraw.Draw(paint)
    text(d, (206, 135), 'NAV', 46, '#33383b', True)
    text(d, (306, 135), 'VIS', 46, '#3892c1', True)
    mast = parts[-1]
    K.paint(mast, print_map('column', paint, .34, 1.3), lambda p, n: n.x > .999)
    K.fit_uv(mast, (-.109, -.184), (.325, .822), (1, 2))
    for z, h, mat in [(-.183, .012, white), (.819, .003, graphite), (.822, .011, white)]:
        parts.append(K.extrude('end_cap', outline, z, z+h, mat, .001, 2))
    parts.append(turn('column_lock', (-56.6, 14, 54), [(0, 0), (11, 0), (11, 2), (10, 3),
                                                     (7, 3), (7, 1), (0, 1)], metal, 28, (0, 90, 0)))
    parts.append(turn('socket', (-56.6, 14, 54), [(0, 1), (6, 1), (6, 1.5), (0, 1.5)], black, 6, (0, 90, 0)))
    lidar(parts, (-57, 165, 93), black, graphite, blue, lens)

    # Fork and wheel covers. The right one has an open, rubber-lined lifting slot.
    parts.append(box('pan', (-93, -112, -185), (62, 138, -168), white, 6))
    parts.append(K.extrude('port_fork', [K.mm(p) for p in ((-111, 127), (-63, 119), (-69, 204),
                            (-239, 369), (-270, 369), (-111, 184))], -.185, -.012, white, .005, 3))
    for y in (-400, 369):
        wheel(parts, (-304, y, -182), 203, white, rubber, metal)
        side = 1 if y < 0 else -1
        # The two support brackets attach to the inboard faces of the wheels.
        a, b = sorted((y+24*side, y+61*side))
        parts.append(K.extrude('cheek', [K.mm(p) for p in ((-325, -203), (-156, -178),
                                (-156, -27), (-326, -155))], a*.001, b*.001, white, .009, 3, 'xzy'))
        parts.append(turn('axle', (-304, y, -182), [(0, 0), (17, 0), (17, 65), (0, 65)],
                          metal, 20, (-90*side, 0, 0)))
    for y in (39, 126):
        wheel(parts, (287, y, -214), 171, white, rubber, metal)
    parts.append(box('caster_fork', (247, 70, -235), (320, 95, -27), white, 9))
    parts.append(turn('pivot', (277, 82, -44), [(0, 0), (42, 0), (44, 3), (44, 15), (0, 15)], graphite))
    parts.append(turn('caster_axle', (287, 126, -214), [(0, 0), (16, 0), (16, 87), (0, 87)], metal, 18, (90, 0, 0)))
    parts.append(K.extrude('neck_casting', [K.mm(p) for p in ((64, -55), (115, -30), (133, -27),
                            (89, 9), (79, 8), (66, 1))], .006, .154, white, .0025, 3, 'xzy'))
    K.cut(parts[-1], box('opening', (82, 25, -71), (107, 135, 35), white))
    parts.append(box('cover_return', (119, 8, -34), (320, 157, -29), white, 2))
    parts.append(box('cover_joint', (119, 11, -34.9), (317, 154, -33.8), graphite))
    for y in (9, 155):
        parts.append(turn('flange_bolt', (78, y, 6), [(0, 0), (3, 0), (3, 1), (0, 1)], metal, 12))
    for y in (25, 132):
        parts.append(box('liner_end', (81, y, -24), (108, y+3, 12), black, 1))
    for x in (83, 106):
        parts.append(box('grip_liner', (x-1, 25, -23), (x+1, 135, 12), black, .75))
    for i in range(13):
        y = 32+8*i
        parts.append(box('grip_rib', (103, y, -19), (106, y+3, 9), graphite, 1))
    # The thin white sheet between the two packs has a pair of spot fixings.
    for x in (-30, 30):
        for z in (-14, -21):
            parts.append(turn('rivet', (x, -108, z), [(0, 0), (1.55, 0), (1.4, .6), (0, .6)], metal, 10, (90, 0, 0)))
    parts.append(box('indicator', (-56.8, -65, -3.9), (-55.1, -36, 1), black, .6))
    for y in (-52, -45):
        parts.append(box('run_led', (-56.7, y, .9), (-55.2, y+4, 1.4),
                         K.material('nav_green', (.24, .87, .28), .28, emit=2)))

    # Rear steering bar, display, exposed leads and the camera bridge above the work.
    parts.append(cord('steering_bar', [(-132, -35, 623), (-243, -85, 571), (-295, -64, 555),
                                      (-305, 32, 554), (-305, 201, 554), (-295, 287, 555),
                                      (-243, 307, 571), (-132, 269, 623)], 16, rubber, (0, 0, 1)))
    for y in (-36, 269):
        parts.append(box('handle_clamp', (-165, y-29, 592), (-133, y+29, 651), graphite, 7))
    parts.append(box('display_mount', (-187, 55, 750), (-127, 174, 814), white, 7))
    for name, lo, hi, mat in [('console', (-15, -160, -95), (15, 160, 95), white),
                               ('bezel', (-18, -158, -91), (-13, 158, 91), black),
                               ('screen', (-19, -142, -76), (-17, 142, 76), lens)]:
        parts.append(K.move(box(name, lo, hi, mat, 4), K.mm((-202, 114, 823)), (0, 39, 0)))
    parts.append(cord('lead', [(-195, 66, 748), (-208, 64, 699), (-192, 48, 659),
                               (-168, 36, 670), (-144, 36, 712)], 4, black, (0, 1, 0)))
    for y in (-57, 285):
        parts.append(turn('riser', (-100, y, 830), [(0, 0), (31, 0), (31, 598), (0, 598)], graphite, 24))
        for z in (829, 1397):
            parts.append(turn('collar', (-100, y, z), [(0, 0), (35, 0), (35, 27), (0, 27)], black, 24))
    parts.append(K.extrude('bridge', [K.mm(p) for p in [(-237, -174), (-69, -174), (37, -68),
                     (37, 296), (-69, 402), (-237, 402)]], 1.422, 1.572, white, .012, 3))
    for x, y, yaw in [(35, -17, 0), (35, 114, 0), (35, 245, 0), (-18, -120, -45),
                      (-18, 348, 45), (-236, 114, 180)]:
        parts.append(K.move(turn('camera', (0, 0, 0), [(0, -4), (47, -4), (47, 18),
                            (35, 18), (35, 28), (0, 28)], black, 12, (0, 90, 0)), K.mm((x, y, 1498)), (0, 0, yaw)))
        parts.append(K.move(turn('glass', (0, 0, 0), [(0, 28), (27, 28), (24, 33), (0, 36)],
                                 lens, 24, (0, 90, 0)), K.mm((x, y, 1498)), (0, 0, yaw)))
    parts.append(turn('top_scanner', (-100, 114, 1570), [(0, 0), (69, 0), (69, 69), (0, 69)], lens))
    parts.append(turn('top_trim', (-100, 114, 1635), [(0, 0), (71, 0), (71, 7), (0, 7)], blue))


def carpet():
    # Uneven bunches of light tufts on charcoal carpet tiles, in parallel bands.
    rng = np.random.default_rng(115)
    n = 1024
    y, x = np.mgrid[:n, :n]
    x = (x+60) % 512
    pile = rng.normal(0, 23, (512, n)).repeat(2, 0)
    lane = np.clip(1-np.abs(x-290)/72, 0, 1)**.5
    warp = rng.normal(0, 6, n)[x] + 6*np.cos(x*2*pi/7.11)
    strand = (x//6 % 4 != 0)*rng.uniform(.32, 1.28, 172)[x//6]
    value = 49 + warp + pile + lane*strand*(119+pile*.6)
    value[:, :2] *= .73
    value[:2] *= .73
    rgb = value[..., None]*np.array([1.035, 1.012, .969])
    return print_map('carpet', Image.fromarray(np.clip(rgb, 0, 255).astype('uint8')), .94)


def transit_case():
    black = K.material('nav_resin', (.067, .07, .075), .39)
    edge = K.material('nav_seal', (.135, .133, .128), .57)
    foam = K.material('nav_foam', (.69, .66, .615), .85)
    dark = K.material('nav_insert', (.14, .13, .12), .88)
    # Clamshell with wheel-shaped recess in the foam and recessed tool tray.
    def tray(name, mat, w, h, z, top, wall):
        ob = box(name, (-w, -h, z), (w, h, top), mat, 13, 3)
        K.cut(ob, box('hollow', (wall-w, wall-h, z+wall), (w-wall, h-wall, top+30), mat, 9))
        return ob
    lip = box('lip', (-371, -248, 201), (371, 248, 212), edge, 5)
    K.cut(lip, box('open', (-355, -232, 190), (355, 232, 225), edge, 7))
    parts = [tray('shell', black, 370, 247, 6, 208, 14), lip]
    inset = box('insert', (-354, -231, 71), (354, 231, 198), foam, 5)
    skin = box('facing', (-354, -231, 189), (354, 231, 201), dark, 4)
    for item in (inset, skin):
        K.cut(item, turn('wheel_cut', (92, 0, 95), [(0, 0), (197, 0), (197, 140), (0, 140)], foam, 44))
        K.cut(item, box('slot', (-290, -145, 160), (-249, 155, 230), foam, 12))
        K.cut(item, box('tool', (-235, -42, 157), (-139, 41, 230), foam, 9))
    parts.extend([inset, skin, box('key', (-222, -11, 161), (-151, 9, 186), K.material('nav_key', (.74, .18, .12)), 6)])
    metal = K.material('nav_steel', (.53, .54, .54), .34, .72)
    parts.append(box('wrench', (-278, -113, 161), (-263, 138, 173), metal, 4))
    lid = tray('case_lid', black, 370, 247, 0, 86, 16)
    inner = box('padding', (-350, -228, 18), (350, 228, 82), foam, 7)
    K.cut(inner, turn('dish', (92, 0, 39), [(0, 0), (201, 0), (201, 80), (0, 80)], foam, 40))
    for p in (lid, inner):
        parts.append(K.move(p, K.mm((0, 330, 450)), (90, 0, 0)))
    parts.append(cord('lanyard', [(-40, 252, 651), (-20, 227, 517), (-11, 222, 393),
                                  (17, 209, 333), (68, 216, 344), (53, 238, 413),
                                  (37, 242, 550), (25, 242, 655)], 3, black, (0, 1, 0)))
    for x in (-246, 246):
        parts.append(box('latch_base', (-43+x, -255, 127), (43+x, -243, 210), edge, 3))
        parts.append(box('toggle', (-32+x, -266, 138), (32+x, -252, 197), black, 6))
        parts.append(box('catch_pin', (-24+x, -268, 153), (24+x, -262, 159), metal, 2))
        parts.append(box('hinge', (x-46, 235, 193), (x+46, 269, 223), black, 7))
        for y in (-194, 194):
            parts.append(box('pad', (x-30, y-22, 0), (x+30, y+22, 9), black, 3))
    parts.append(cord('carry', [(-98, -245, 113), (-83, -291, 113), (-52, -298, 113),
                               (52, -298, 113), (83, -291, 113), (98, -245, 113)], 12, edge, (0, 0, 1)))
    return parts


@K.model
def navvis_lab():
    """Pack-out area. Room bounds and off-camera lights estimated."""
    wall = K.material('nav_wall', (.84, .827, .803), .84)
    parts = [K.box_uv(box('floor', (-2300, -2700, -100), (2500, 1900, 0), carpet()), .64),
             box('ceiling', (-2300, -2700, 2790), (2500, 1900, 2900), wall)]
    for dim, a in [(0, -2200), (0, 2400), (1, -2600), (1, 1800)]:
        lo, hi = [-2300, -2700, 0], [2500, 1900, 2790]
        lo[dim], hi[dim] = sorted((a, a+int(np.sign(a))*100))
        parts.append(box('wall', lo, hi, wall))
    # Rotary floor diffuser beside the rear wheel. The curved vanes are open.
    grille = K.material('nav_grille', (.10, .105, .11), .47, .16)
    center = (-507, 551, 0)
    parts.append(turn('grille', center, [(77, 0), (88, 0), (88, 3), (85, 5), (77, 5)], grille, 48))
    parts.append(turn('boss', center, [(0, 0), (21, 0), (21, 5), (0, 5)], grille, 24))
    blades = []
    for yaw in range(0, 360, 15):
        path = [(r*cos(t), r*sin(t), .0025) for t, r in zip(np.linspace(0, .85, 8), np.linspace(.019, .079, 8))]
        vane = K.sweep('vane', path, [(-.002, -.002), (.002, -.002), (.002, .002), (-.002, .002)], grille, (0, 0, 1))
        blades.append(K.move(vane, K.mm(center), (0, 0, yaw)))
    parts.append(K.group('vanes', blades))
    for p in transit_case():
        parts.append(K.move(p, K.mm((592, 850, 0)), (0, 0, 4)))
    # Two fluorescent diffusers, one directly over the pack-out area.
    for x, y, rgb, power in [(.44, -.43, (1, .968, .915), 19), (-.45, .85, (.95, .978, 1), 11)]:
        parts.append(K.box('diffuser', (x-.23, y-.6, 2.69), (x+.23, y+.6, 2.73),
                           K.material(f'nav_light_{power}', rgb, emit=power)))
    return parts
