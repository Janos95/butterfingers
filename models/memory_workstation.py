"""HoloAssist R159, R160, R132. Desktop workstation opened on a repair mat.
All dimensions below in mm. The original DIMM, its support and all four
sockets come directly from memory_slot. Only their surface finishes change.
"""
from math import cos, pi, sin
from types import SimpleNamespace

from models import kit as K, memory_slot as original, memory_module_labels as art


def mm(p):
    return tuple(v*.001 for v in p)


def finish(name, rgb, rough=.5, metal=0., image=None):
    return K.material('workstation_'+name, rgb, rough, metal, image)


def printed(name, image, rough=.52, metal=0.):
    return finish(name, (1, 1, 1), rough, metal, image)


def fit(ob, lo, hi, axes=(0, 1)):
    return K.fit_uv(ob, mm(lo), mm(hi), axes)


def box(name, lo, hi, mat, bevel=0., segments=1):
    return K.box(name, mm(lo), mm(hi), mat, bevel*.001, segments)


def plate(name, contour, bottom, top, mat, axes='xyz', bevel=0.):
    return K.extrude(name, [mm(p) for p in contour], bottom*.001, top*.001, mat,
                     axes=axes, r=bevel*.001, segments=1)


def lathe(name, xyz, profile, mat, n=16, rotation=(0, 0, 0)):
    return K.move(K.revolve(name, [mm(p) for p in profile], mat, n), mm(xyz), rotation)


def cylinder(name, xyz, r, h, mat, n=16, rotation=(0, 0, 0)):
    return lathe(name, xyz, [(0, 0), (r, 0), (r, h), (0, h)], mat, n, rotation)


def fastener(m, x, y, z, r=3.4):
    screw = lathe('phillips', (x, y, z), [(0, 0), (r, 0), (.8*r, 1.3), (0, 1.3)], m.screw, 10)
    return fit(screw, (x-r, y-r), (x+r, y+r))


def palette():
    return SimpleNamespace(
        zinc=printed('zinc', art.grain('metal'), .38, .55),
        nickel=finish('nickel', (.91, .90, .86), .31, .5),
        gunmetal=finish('gunmetal', (.39, .39, .38), .4, .55),
        alloy=finish('alloy', (.83, .82, .78), .34, .46),
        spring=finish('spring', (.56, .52, .42), .35, .5),
        brass=finish('brass', (.92, .57, .18), .22, .64),
        copper=finish('copper', (.78, .37, .16), .27, .55),
        fan=finish('fan', (.093, .092, .091), .42),
        nylon=finish('nylon', (.106, .099, .092), .46),
        blades=finish('blades', (.105, .099, .09), .29),
        green=finish('release', (.105, .45, .31), .43),
        black=finish('black', (.062, .057, .058), .56),
        screw=printed('cross', art.fastener(), .33, .56),
        ivory=finish('ivory', (.87, .85, .76), .44))


def memory(ob, maps, seat=0.):
    # One continuous board print, different finishes on the actual ICs and gold fingers.
    for i, mat in enumerate(ob.data.materials):
        ob.data.materials[i] = maps[mat.name]
    K.fit_uv(ob, (-.067, seat), (.067, seat+.032), (1, 2))
    uv = ob.data.uv_layers.active.data
    for f in ob.data.polygons:
        # Use the same lettering on the reverse side of each memory package.
        reverse = f.normal.x < -.9 and ob.data.materials[f.material_index] == maps['grinder_chip']
        if reverse:
            mid = min((-.05325+k*.0132+(.0106 if k > 3 else 0) for k in range(8)), key=lambda y: abs(y-f.center.y))
        for li in f.loop_indices:
            p = ob.data.vertices[ob.data.loops[li].vertex_index].co
            if reverse:
                uv[li].uv.x = (2*mid-p.y+.067)/.134
            if ob.data.materials[f.material_index] == maps['grinder_label']:
                uv[li].uv = (p.y+.040)/.076, (p.z-seat-.011)/.008
    return ob


def markings():
    board = art.dimm()
    return dict(grinder_pcb=printed('fibreglass', board, .44),
                grinder_gold=printed('gold', board, .34, .5),
                grinder_chip=printed('ic', board, .57),
                grinder_label=printed('paper', art.sticker(), .71))


@K.model
def workstation_memory_module():
    return [memory(original._module(), markings())]


def cooler(m, x, z):
    """92 mm axial fan blowing along X. Open bore, struts and seven pitched blades."""
    parts = []
    for s in (-1, 1):
        parts.append(box('brace', (x, -7, z-46 if s < 0 else z+42), (x+25, 7, z-42 if s < 0 else z+46), m.nylon))
        parts.append(box('side', (x, s*44-2, z-7), (x+25, s*44+2, z+7), m.nylon))
    for x0 in (x, x+22):
        for i in range(4):
            # Four mitred quarters, concave on the inside.
            p = [(46, -46), (46, 46)]
            for j in range(9):
                a = (4-j)*pi/16
                p.append((42*cos(a), 42*sin(a)))
            c, s = round(cos(i*pi/2)), round(sin(i*pi/2))
            parts.append(plate('fan_frame', [(c*u-s*v, z+s*u+c*v) for u, v in p], x0, x0+3, m.fan, 'yzx'))
    parts.append(lathe('duct', (x+3, 0, z), [(42, 0), (44, 0), (44, 19), (42, 19)], m.nylon, 32, (0, 90, 0)))
    parts.append(cylinder('motor', (x+1, 0, z), 15.5, 22, m.fan, 28, (0, 90, 0)))
    for i in range(4):
        bar = box('motor_strut', (0, 10, -1.6), (2.4, 45, 1.6), m.nylon)
        parts.append(K.move(bar, mm((x+.1, 0, z)), (45+90*i, 0, 0)))
    for i in range(7):
        rings = []
        for r, offset, width in [(13, -.2, .36), (26, -.12, .39), (39, .16, .29), (40.8, .21, .22)]:
            a = i*2*pi/7+offset
            rings.append([mm((x+12+t*6+d, r*cos(a+t*width), z+r*sin(a+t*width)))
                          for t, d in [(-1, 0), (1, 0), (1, 1), (-1, 1)]])
        parts.append(K.loft('blade', rings, m.blades))
    return parts


def heatsink(m):
    parts = cooler(m, -68, 52)
    parts += [box('socket_plate', (-130, -33, .01), (-70, 33, 3), m.gunmetal, 1),
              box('copper_base', (-123, -28, 3), (-75, 28, 8), m.copper, .7),
              box('spine', (-115, -22, 8), (-80, 22, 99), m.gunmetal)]
    contour = [(-128, -26), (-116, -26), (-113, -29), (-113, -42), (-69, -42),
               (-69, 42), (-113, 42), (-113, 29), (-116, 26), (-128, 26)]
    for j in range(23):
        h = 12+j*3.9
        parts.append(plate('fin', contour, h, h+.65, m.alloy))
    parts += [plate('cap', contour, 101, 103.5, m.nickel, bevel=.55),
              box('fold', (-94, -42, 103.5), (-69, 42, 104), finish('passivated', (.82, .77, .61), .35, .49), .2)]
    for x, y in [(-118, 18), (-80, 30), (-80, -30), (-118, -18)]:
        parts.append(lathe('heatpipe', (x, y, 8), [(0, 0), (3.5, 0), (3.5, 96), (4, 96), (4, 96.6),
                                                    (3, 97), (2.3, 98.8), (1.7, 99), (0, 99)], m.brass, 14))
    for y in (-35, 35):
        parts.append(box('mount', (-135, y-5, .02), (-46, y+5, 2.5), m.alloy, .8))
        for x in (-130, -52):
            parts += [cylinder('washer', (x, y, 2.5), 5.6, 1.4, m.nickel, 14),
                      cylinder('spring', (x, y, 3.9), 3.9, 5.2, m.gunmetal, 12), fastener(m, x, y, 9.1, 4.1)]
    return parts


def cards(m):
    pcb = printed('video', art.pcb(True))
    stripe = printed('quadro', art.card_edge())
    parts = []
    for y in (-96, -136):
        ob = box('video_board', (-222, y-.8, 8), (-116, y+.8, 104), pcb)
        parts += [fit(ob, (-222, 8), (-116, 104), (0, 2)),
                  box('pci', (-209, y-4, .01), (-67, y+4, 8), m.fan),
                  box('retainer', (-74, y-5, 7), (-63, y+5, 12), m.nylon),
                  box('backplate', (-229, y-13, 2), (-223, y+5, 119), m.nickel, .55),
                  box('lug', (-228, y-13, 119), (-214, y+5, 120), m.nickel), fastener(m, -218, y-6, 120),
                  box('gpu', (-188, y-14, 22), (-118, y-1, 95), m.fan, 2, 2),
                  box('rail', (-190, y-14, 94), (-117, y-2, 97), m.alloy, .7),
                  fit(box('shroud', (-185, y-14, 97), (-118, y-5, 101), stripe), (-185, y-14), (-118, y-5))]
        for x in (-211, -198, -155, -142, -129):
            parts.append(box('vram', (x, y+.81, 55), (x+10, y+2.4, 68), m.nylon))
        for j in range(9):
            parts.append(box('gpu_fin', (-188+j*3, y-15, 27), (-186.6+j*3, y-14, 88), m.gunmetal))
        for z in (18, 55, 87):
            parts.append(box('display_socket', (-223, y-10, z), (-207, y-1, z+17), m.nickel))
    return parts


def components(m):
    blue = finish('sleeve', (.11, .32, .46), .45, .25)
    parts = []
    for x, y in [(-216, -160), (-216, 70), (32, 70), (32, -160), (-58, -79), (-107, -81), (-204, -61), (-18, -137)]:
        parts.append(fastener(m, x, y, .02))
    coin = printed('coin', art.cell(), .34, .6)
    parts += [cylinder('battery_clip', (-105, -61, .02), 12, 4.4, m.black, 24),
              fit(cylinder('cr2032', (-105, -61, 4.4), 10, 2.4, coin, 28), (-115, -71), (-95, -51)),
              box('battery_contact', (-115, -64, 6.8), (-112, -58, 7.15), m.spring)]
    for x, y, n, dx, dy in [(12, -119, 4, 0, 9), (29, -25, 5, 0, 9), (20, 49, 2, 9, 0),
                           (-184, 51, 5, 9, 0), (-167, -75, 5, 0, 9), (-49, -66, 3, 0, 9),
                           (-203, -47, 4, 0, 9), (-76, 61, 3, 10, 0), (-188, -120, 4, 9, 0)]:
        for i in range(n):
            u, v = x+i*dx, y+i*dy
            cap = cylinder('capacitor', (u, v, .01), 3.45, 8.6, blue if i%3 == 0 else m.nylon, 10)
            parts.append(K.paint(cap, m.nickel, lambda p, n: n.z > .99))
    for x, y, w, h in [(-196, -21, 20, 20), (-151, 3, 11, 12), (-51, -116, 17, 18),
                       (-24, -152, 15, 15), (19, -52, 11, 10), (-67, 48, 14, 12)]:
        parts.append(box('chipset', (x, y, .02), (x+w, y+h, 2.2), m.nylon, .35))
    for x, y, n in [(-149, -35, 7), (-119, 50, 4), (-56, -154, 3)]:
        for i in range(n):
            u, v = (x, y+i*11) if n == 7 else (x+i*11, y)
            parts.append(box('choke', (u, v, .01), (u+9.4, v+9.4, 8.4), m.gunmetal))
    for y, w, h in [(-79, 15, 15), (-59, 18, 31), (-35, 19, 23), (23, 22, 20), (52, 16, 29)]:
        parts.append(box('io', (-229, y, 0), (-205, y+w, h), m.nickel, .58))
    for x, y in [(-91, -148), (-31, -125), (-208, -119), (14, -72), (-135, 46), (5, -158)]:
        parts.append(box('controller', (x, y, .01), (x+13, y+12, 2), m.fan, .26))
    for i in range(7):
        parts.append(box('southbridge_fin', (8+i*2.8, -155, 2), (9+i*2.8, -132, 10), m.fan))
    parts.append(box('southbridge', (6, -156, .02), (27, -131, 2), m.nylon))
    for y in (-114, -77, -28, 22):
        x = -57 if y == -114 else -177
        parts.append(box('header', (x, y, .01), (x+6, y+24, 5), m.black))
        for j in range(8):
            parts.append(box('pin', (x+1, y+2+j*2.5, 5), (x+1.6, y+2.6+j*2.5, 7.5), m.brass))
    for i in range(3):
        parts += [box('sata', (22, -111+11*i, .01), (41, -102+11*i, 9), m.black),
                  box('sata_plug', (25, -110+11*i, 9), (39, -103+11*i, 17), m.nylon)]
    parts += [box('atx', (29, 24, .01), (41, 54, 11.5), m.fan),
              box('atx_plug', (30, 25, 11.5), (40, 53, 21), m.ivory),
              box('cpu_plug', (-124, 63, .01), (-111, 75, 17), m.black)]
    return parts


def chassis(m):
    """Folded pan, rubber feet, punched rear lip and grille, front fascia and speaker."""
    parts = [box('floor', (-232, -180, -11.8), (222, 237, -9.8), m.zinc, .8),
             box('base', (-230, -180, -9.79), (219, -177.5, 156), m.zinc, .85),
             box('return', (-230, -182, 153), (219, -180, 156), m.nickel, .6),
             box('sill', (-231, -182, 156), (220, -177.5, 158), m.nylon, .8),
             box('rim', (-230, 234, -9.79), (219, 237, 158), m.zinc, 1),
             box('return', (-230, 229, 155), (219, 234, 158), m.nickel, .8),
             box('front', (217, -180, -9.79), (222, 237, 158), m.nylon, 2, 2),
             box('fascia', (222.1, -177, -9), (232, 234, 155), m.fan, 3, 2),
             box('front_trim', (212, -176, 153), (217, 234, 157), m.gunmetal, 1),
             box('back_lower', (-232, -180, -9.79), (-230, 237, 36), m.zinc),
             box('back_upper', (-232, -180, 129), (-230, 237, 156), m.zinc)]
    for y0, y1 in [(-180, -46), (46, 237)]:
        parts.append(box('back', (-232, y0, 36), (-230, y1, 129), m.zinc))
    # Rear exhaust, open through the back panel.
    parts += [K.move(ob, (0, 0, .030)) for ob in cooler(m, -229.9, 52)]
    for j in range(12):
        parts.append(box('grille', (-232, -46, 37+j*8), (-230, 46, 39+j*8), m.zinc))
    for j in range(5):
        parts.append(box('grille_web', (-233, -40+20*j, 36), (-232, -38+20*j, 129), m.alloy))
    lip = box('rear_lip', (-232, -180, 156), (-216, 237, 158), m.alloy)
    for j in range(11):
        y = -152+j*35
        slot = K.rounded_rect((-226.8, y), (-221.2, y+19), 2.6, 2)
        K.cut(lip, plate('punch', slot, 155, 159, m.gunmetal))
    parts.append(lip)
    sticker = printed('inventory', art.inventory(), .71)
    parts += [fit(box('service_tag', (-159, -180.2, 81), (-97, -180, 100), sticker), (-159, 81), (-97, 100), (0, 2)),
              fit(box('serial_tag', (-157, -177.5, 73), (-95, -177.25, 92), sticker), (-95, 73), (-157, 92), (0, 2))]
    for x in (-197, 185):
        for z in (15, 129):
            parts += [lathe('foot', (x, -180, z), [(0, 0), (12, 0), (11, 4.3), (9.5, 5.4), (0, 5.4)], m.fan, 20, (90, 0, 0)),
                      cylinder('plug', (x, -185.4, z), 4.8, .5, m.nylon, 12, (90, 0, 0))]
    for x in (-214, 203):
        for z in (42, 103):
            parts.append(K.move(fastener(m, 0, 0, 0), mm((x, -180, z)), (90, 0, 0)))
    for z in (12, 134):
        rib = K.rounded_rect((-145, z-4), (128, z+4), 3.8, 3)
        parts.append(plate('pressed_rib', rib, -181.8, -180, m.zinc, 'xzy', .65))
    for y in (86, 108, 214, -165, -130, -63):
        parts.append(box('pan_rib', (-58 if y > 0 else 48, y, -9.79), (181, y+7, -6), m.zinc, 1.8))
    for x, y in [(43, -168), (-54, 196), (200, 74)]:
        parts.append(fastener(m, x, y, -9.78))
    for y in (-162, 219):
        parts.append(fastener(m, -220, y, 158))
    parts += [box('catch', (208, -53, 150), (221, -25, 158), m.fan, 1),
              box('green_key', (210, -46, 158), (214, -32, 159), m.green, .45)]
    for y in (91, 147, 191):
        parts.append(box('bezel', (221, y, 0), (234, y+40, 148), m.black, 1.5))
    parts += [box('speaker_carrier', (192, -164, 7), (216, -77, 95), m.nylon, 3),
              lathe('speaker', (192, -121, 50), [(0, 0), (38, 0), (38, 5), (35, 7), (31, 4), (18, 1), (11, 3),
                                                  (7, 7), (0, 8)], m.fan, 24, (0, -90, 0))]
    return parts


def supply(m):
    label = printed('supply', art.power(), .66)
    parts = [box('psu_core', (-228, 123, -9.75), (-86, 229, 140), m.gunmetal, 2),
             box('psu_top', (-229, 120, 140), (-82, 230, 142), m.zinc, .65),
             box('psu_side', (-229, 120, -9), (-83, 122, 140), m.zinc, .65),
             fit(box('rating', (-210, 142, 142.02), (-102, 206, 142.23), label), (-210, 142), (-102, 206))]
    for x in (-229, -85):
        for y in (120, 209):
            parts.append(box('psu_seam', (x, y, 142), (x+3, y+21, 142.85), m.alloy, .3))
    for y in (121, 226):
        parts.append(box('psu_flange', (-84, y, -9), (-82, y+4, 140), m.zinc))
    for i in range(16):
        y = 125+i*6.2
        parts.append(box('psu_vent', (-84, y, -9), (-82, y+1.6, 140), m.zinc))
    for i in range(18):
        z = -9+i*8.45
        parts.append(box('psu_web', (-85.4, 125, z), (-84, 226, z+2), m.alloy))
    for x in (-216, -96):
        parts.append(fastener(m, x, 131, 142))
    return parts


def bays(m):
    """U-section guide rails, two full-height drives, a half bay and tool-free green tabs."""
    parts = []
    for y in (-38, -4, 33, 78):
        side = [(71, -9), (216, -9), (216, 119), (202, 119), (202, 111), (166, 111),
                (160, 117), (131, 117), (126, 112), (76, 112), (71, 107)]
        web = plate('cage_web', side, y, y+1.8, m.zinc, 'xzy')
        for j in range(4):
            x = 88+j*30
            K.cut(web, box('window', (x, y-1, 10), (x+19, y+3, 31), m.zinc))
        parts += [web, box('rolled_edge', (72, y-1, 111), (211, y+2.8, 113), m.nickel, .7),
                  box('rib', (89, y-1.6, 49), (191, y, 56), m.alloy, .75)]
    for i, y in enumerate((-21, 14, 55)):
        z = 101 if i else 88
        parts += [box('disk', (76, y-11, 1), (212, y+11, z), m.black, 1.5),
                  box('disk_shell', (79, y+11, 2), (208, y+12, z-1), m.gunmetal),
                  box('disk_spine', (82, y-9, z), (209, y+7, z+3), m.nylon, .9),
                  box('disk_rear', (77, y-6, z+3), (205, y+5, z+6), m.black),
                  box('disk_trim', (81, y+7, z+2), (208, y+9, z+4), m.alloy),
                  box('sata_power', (73, y-12, 53), (77, y-3, 78), m.nylon)]
        for x, w in ((104, 24), (132, 40)):
            parts += [box('sata_socket', (x, y-6, z+6), (x+w, y+3, z+9), m.fan, .55),
                      box('tongue', (x+2, y-3, z+9), (x+w-2, y-1, z+10.4), m.gunmetal)]
        if i < 2:
            parts.append(box('power_end', (132, y-7, z+9), (172, y+4, z+17), m.nylon, 1.1))
        for x in (78, 198):
            parts += [box('caddy', (x, y-15, z-2), (x+10, y+15, z+9), m.fan, 1.4),
                      box('clip', (x+2, y-8, z+9), (x+7, y+8, z+10.6), m.green, .7)]
    for y in (80, 230):
        parts.append(box('optical_wall', (62, y-1, -9.79), (216, y+.9, 140), m.zinc, .6))
    parts += [box('optical', (65, 82, 0), (215, 228, 110), m.gunmetal, 2),
              box('optical_end', (62, 80, -9), (65, 229, 140), m.zinc, .65),
              box('optical_fold', (65, 80, 138), (70, 230, 140), m.nickel, .65)]
    for x in (71, 208):
        parts.append(box('optical_support', (x, 82, 110), (x+5, 228, 137), m.alloy))
    for j in range(3):
        y = 84+48*j
        lid = box('optical_bay', (71, y, 137), (214, y+46, 139), m.zinc)
        for x in (147, 184):
            K.cut(lid, box('keyhole', (x, y+4, 136), (x+6, y+13, 140), m.zinc))
        parts.append(lid)
        parts += [box('stamping', (132, y+22, 139), (203, y+32, 141), m.zinc, .85),
                  fastener(m, 191, y+27, 141)]
    for y in (111, 182):
        latch = box('cam_lock', (75, y-34, 139), (132, y+34, 144), m.nylon, 1.4)
        for dy in (-9, 9):
            K.cut(latch, box('cut', (83, y+dy-1, 139), (121, y+dy+1, 145), m.nylon))
        parts += [latch, box('tab', (82, y-12, 144), (94, y+12, 149), m.fan, 1.2),
                  box('tab_marker', (84, y-9, 149), (88, y+9, 150), m.green, .4)]
    for j in range(4):
        x = 145+j*10
        parts.append(lathe('spare_screw', (x, 220, 139), [(0, 0), (3.2, 0), (3.2, 3), (0, 3)], m.fan, 8))
    return parts


def cables(m):
    yellow = finish('yellow', (.95, .72, .08), .44)
    brown = finish('brown', (.45, .215, .105), .45)
    blue = finish('blue', (.075, .17, .42), .42)
    red = finish('red', (.65, .12, .06), .48)
    parts = []

    def harness(p, colours, spacing, axis, r=1.38):
        for k, mat in enumerate(colours):
            q = [mm([x+(k-(len(colours)-1)/2)*spacing*u for x, u in zip(pt, axis)]) for pt in p]
            # Keep the bends, drop rings along straight runs.
            smooth = K.smooth(q, 3)
            path = [smooth[0]]
            for b, c in zip(smooth[1:-1], smooth[2:]):
                if (b-path[-1]).normalized().dot((c-b).normalized()) < .986:
                    path.append(b)
            parts.append(K.sweep('lead', path+[smooth[-1]], K.circle(r*.001, 6), mat, up=(.2, .3, 1)))
    harness([(-83, 160, 57), (-54, 156, 34), (-34, 131, 18), (0, 149, 25), (35, 117, 38),
             (49, 83, 49), (44, 47, 47), (35, 36, 33), (35, 36, 21)],
            [m.fan, yellow, m.nylon, m.fan, yellow, m.black], 2.7, (.39, .75, .42))
    harness([(-83, 165, 51), (-63, 152, 64), (-54, 116, 59), (-78, 93, 35), (-111, 77, 27), (-117, 69, 17)],
            [m.fan, brown, m.nylon, brown], 2.6, (1, 0, .25))
    harness([(-83, 151, 42), (-48, 152, 24), (-22, 184, 12), (21, 169, 20), (45, 131, 26), (57, 85, 37),
             (65, 49, 61), (73, 49, 66)], [m.black, yellow, m.fan, brown], 2.6, (0, 0, 1))
    for x, y, z, rad, mat in [(-54, 116, 59, 6.5, m.ivory), (49, 83, 49, 6, m.nylon)]:
        parts.append(lathe('cable_tie', (x, y-1.8, z), [(rad-1, 0), (rad, 0), (rad, 3.6), (rad-1, 3.6)],
                           mat, 12, (-90, 0, 0)))
        parts.append(box('tie_head', (x-2, y-2, z+rad-1), (x+2, y+2, z+rad+1.3), mat))
    for i in range(3):
        y = -107.5+11*i
        v = [-27, 8, 49][i]
        q = [(32, y, 17), (36, y-4, 27), (53+i*4, y-3, 32+i*6), (94+i*9, -87-i*7, 37+i*5),
             (78-i*4, -60-i*3, 60+i*2), (61+i*2, v-8, 81), (73, v, 68)]
        parts.append(K.sweep('sata_lead', K.smooth([mm(pt) for pt in q], 5),
                             [mm(p) for p in [(-3.3, -1), (3.3, -1), (3.3, 1), (-3.3, 1)]], m.fan, up=(1, -.25, .4)))
        parts.append(box('plug', (70, v-5, 55), (73, v+5, 80), m.nylon, 1))
    harness([(28, -148, 3), (38, -156, 18), (93, -153, 31), (135, -125, 20), (168, -115, 27), (190, -116, 32)],
            [m.fan, m.black, m.nylon], 2.85, (0, 0, 1))
    # The dark runs turn back over the cage, clipped into two of the drive headers.
    for i, y in enumerate((-21, 14)):
        z = 101 if i else 88
        harness([(152, y, z+17), (151, y-6, z+23), (140, y-26, z+28), (137+19*i, -64, 97),
                 (144+17*i, -88, 63), (101, -109, 31), (72, -80, 21), (68, -37, 9)],
                [m.black, m.nylon, m.fan], 3.6, (1, 0, .25), 1.58)
    parts.append(box('loom_clip', (62, -44, -8), (74, -34, 13), m.nylon, 1.5))
    harness([(35, 48, 21), (37, 49, 35), (48, 53, 39), (55, 61, 34), (66, 95, 20)],
            [red, m.ivory, blue, m.fan], 1.7, (0, 1, 0), .85)
    harness([(-218, -40, 43), (-185, -65, 26), (-166, -72, 15), (-174, -65, 5)],
            [m.black, m.nylon], 2, (0, 0, 1), 1)
    return parts


@K.model
def memory_workstation():
    m = palette()
    parts, joints = original.four_slot_computer()
    maps = markings()
    keep = []
    for ob in parts:
        name = ob.name
        if name.startswith('other_'):
            memory(ob, maps, original.SEAT*.001+.00001)
        elif name.startswith(('shut_', 'latch_')):
            ob.data.materials[0] = m.ivory
        elif name.startswith('slot_'):
            ob.data.materials[0] = m.fan if int(name[5])%2 == 0 else m.ivory
        elif name == 'board':
            ob.data.materials[0] = printed('main_board', art.pcb(), .59)
            fit(ob, (-222, -168), (42, 76))
        else:
            continue
        keep.append(ob)
    parts = keep + components(m) + heatsink(m) + cards(m) + chassis(m) + supply(m) + bays(m) + cables(m)
    for ob in parts:
        if ob.data.materials[0] == m.zinc:
            K.box_uv(ob, .185)
    return parts, joints


@K.model
def memory_tray():
    # The module rests against the turned lip of the cover. Keep that whole solid.
    mat, _, _, cover, _ = original.bench_mat()
    mat.data.materials[0] = printed('mat', art.grain('mat'), .96)
    cover.data.materials[0] = printed('enamel', art.grain('enamel'), .69, .42)
    K.box_uv(mat, .149)
    K.box_uv(cover, .39)
    wood = printed('plywood', art.grain('wood'), .64)
    edge = finish('ply_edge', (.55, .39, .22), .76)
    black = finish('handle', (.08, .071, .066), .47)
    steel = finish('tab', (.49, .47, .44), .38, .45)
    parts = [mat, cover]
    for x in (-351, 372):
        rail = box('side_rail', (-806, -9, .03), (275, 9, 49), wood, 3.5, 2)
        parts.append(K.move(K.box_uv(rail, .385), mm((x, 0, 0)), (0, 0, 90)))
        parts.append(box('veneer', (x-9.1, -802, 34), (x+9.1, 272, 35), edge))
    for y in (284, -815):
        parts.append(K.box_uv(box('cross_rail', (-360, y-9, .03), (381, y+9, 49), wood, 3.5, 2), .365))
        parts.append(box('lamination', (-356, y-9.1, 34), (377, y+9.1, 35), edge))
    # Two open handholds along the end of the equipment cart.
    parts.append(K.box_uv(box('handle_rail', (-410, -301, 28), (-392, 293, 49), wood, 5, 3), .28))
    for y in (-290, -4, 282):
        parts.append(K.box_uv(box('bridge', (-392, y-11, 28), (-360, y+11, 49), wood, 2), .28))
        parts.append(K.move(cylinder('rivet', (0, 0, 0), 4, 1, steel, 12), mm((-342, y, 27)), (0, 90, 0)))
    # Moulded over-centre release at the back end of the panel.
    parts += [plate('surround', K.rounded_rect((-137, -572), (-68, -477), 11, 4), 12, 16, black, bevel=1.6),
              plate('handle', K.rounded_rect((-132, -564), (-90, -485), 8, 4), 16, 24, black, bevel=2.8),
              plate('flap', K.rounded_rect((-129, -561), (-93, -488), 6, 4), 24, 25, cover.data.materials[0], bevel=.35)]
    for x in (-180, 245):
        for y in (-392, -524, -660):
            parts.append(box('tang', (x-2, y, 1.5), (x+6, y+19, 6), steel, .7))
    return parts


@K.model
def workstation_room():
    from models.assembly_room import assembly_room
    parts = assembly_room(wall=(.72, .69, .64), ground=(.25, .235, .22))[:-2]
    legs = finish('table_leg', (.22, .21, .20), .55)
    for x in (-640, 640):
        for y in (-835, 443):
            parts.append(box('support', (x-22, y-22, -750), (x+22, y+22, -30), legs))
    # A broad overhead strip, slightly warm like the highlight on the cooler cover.
    light = K.material('workstation_lamp', (1., .971, .912), emit=19.5)
    return parts + [box('work_light', (-694, -540, 1800), (516, 0, 1830), light)]
