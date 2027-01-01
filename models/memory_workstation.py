"""Desktop workstation opened on a repair mat (HoloAssist R159, R160, R132).
DIMM, support and four sockets come from memory_slot; only finishes change.
"""
from math import cos, pi, sin
from types import SimpleNamespace

from models import kit as K, memory_slot as original, memory_module_labels as art


def finish(name, rgb, rough=.5, metal=0., image=None):
    return K.material('workstation_'+name, rgb, rough, metal, image)


def printed(name, image, rough=.52, metal=0.):
    return finish(name, (1, 1, 1), rough, metal, image)


def plate(name, contour, bottom, top, mat, axes='xyz', bevel=0.):
    return K.extrude(name, K.mm(contour), bottom*.001, top*.001, mat, r=bevel*.001, segments=1, axes=axes)


def fastener(m, x, y, z, r=3.4):
    screw = K.move(K.revolve('phillips', K.mm([(0, 0), (r, 0), (.8*r, 1.3), (0, 1.3)]), m.screw, 10), K.mm((x, y, z)))
    return K.fit_uv(screw, K.mm((x-r, y-r)), K.mm((x+r, y+r)))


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
    for i, mat in enumerate(ob.data.materials):
        ob.data.materials[i] = maps[mat.name]
    K.fit_uv(ob, (-.067, seat), (.067, seat+.032), (1, 2))
    uv = ob.data.uv_layers.active.data
    for f in ob.data.polygons:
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
    """92 mm axial fan blowing along X (x, z in mm)."""
    parts = []
    for s in (-1, 1):
        parts.append(K.box('brace', K.mm((x, -7, z-46 if s < 0 else z+42)), K.mm((x+25, 7, z-42 if s < 0 else z+46)), m.nylon))
        parts.append(K.box('side', K.mm((x, s*44-2, z-7)), K.mm((x+25, s*44+2, z+7)), m.nylon))
    quarter = [(46, -46), (46, 46), *K.arc(0, 0, 42, 45, -45, 9)]
    for x0 in (x, x+22):
        for i in range(4):
            c, s = round(cos(i*pi/2)), round(sin(i*pi/2))
            parts.append(plate('fan_frame', [(c*u-s*v, z+s*u+c*v) for u, v in quarter], x0, x0+3, m.fan, 'yzx'))
    parts.append(K.tube('duct', .042, .044, 0, .019, m.nylon, 32, K.mm((x+3, 0, z)), (0, 90, 0)))
    parts.append(K.tube('motor', 0, .0155, 0, .022, m.fan, 28, K.mm((x+1, 0, z)), (0, 90, 0)))
    for i in range(4):
        bar = K.box('motor_strut', (0, .010, -.0016), (.0024, .045, .0016), m.nylon)
        parts.append(K.move(bar, K.mm((x+.1, 0, z)), (45+90*i, 0, 0)))
    for i in range(7):
        rings = []
        for r, offset, width in [(13, -.2, .36), (26, -.12, .39), (39, .16, .29), (40.8, .21, .22)]:
            a = i*2*pi/7+offset
            rings.append(K.mm([(x+12+t*6+d, r*cos(a+t*width), z+r*sin(a+t*width))
                               for t, d in ((-1, 0), (1, 0), (1, 1), (-1, 1))]))
        parts.append(K.loft('blade', rings, m.blades))
    return parts


def heatsink(m):
    parts = cooler(m, -68, 52)
    parts += [K.box('socket_plate', (-.130, -.033, .00001), (-.070, .033, .003), m.gunmetal, .001, 1),
              K.box('copper_base', (-.123, -.028, .003), (-.075, .028, .008), m.copper, .0007, 1),
              K.box('spine', (-.115, -.022, .008), (-.080, .022, .099), m.gunmetal)]
    contour = [(-128, -26), (-116, -26), (-113, -29), (-113, -42), (-69, -42),
               (-69, 42), (-113, 42), (-113, 29), (-116, 26), (-128, 26)]
    for j in range(23):
        h = 12+j*3.9
        parts.append(plate('fin', contour, h, h+.65, m.alloy))
    parts += [plate('cap', contour, 101, 103.5, m.nickel, bevel=.55),
              K.box('fold', (-.094, -.042, .1035), (-.069, .042, .104),
                    finish('passivated', (.82, .77, .61), .35, .49), .0002, 1)]
    pipe_prof = K.mm([(0, 0), (3.5, 0), (3.5, 96), (4, 96), (4, 96.6), (3, 97), (2.3, 98.8), (1.7, 99), (0, 99)])
    for x, y in ((-.118, .018), (-.080, .030), (-.080, -.030), (-.118, -.018)):
        parts.append(K.move(K.revolve('heatpipe', pipe_prof, m.brass, 14), (x, y, .008)))
    for y in (-35, 35):
        parts.append(K.box('mount', K.mm((-135, y-5, .02)), K.mm((-46, y+5, 2.5)), m.alloy, .0008, 1))
        for x in (-130, -52):
            parts += [K.tube('washer', 0, .0056, 0, .0014, m.nickel, 14, K.mm((x, y, 2.5))),
                      K.tube('spring', 0, .0039, 0, .0052, m.gunmetal, 12, K.mm((x, y, 3.9))),
                      fastener(m, x, y, 9.1, 4.1)]
    return parts


def cards(m):
    pcb = printed('video', art.pcb(True))
    stripe = printed('quadro', art.card_edge())
    parts = []
    for y in (-96, -136):
        ob = K.box('video_board', K.mm((-222, y-.8, 8)), K.mm((-116, y+.8, 104)), pcb)
        shroud = K.box('shroud', K.mm((-185, y-14, 97)), K.mm((-118, y-5, 101)), stripe)
        parts += [K.fit_uv(ob, (-.222, .008), (-.116, .104), (0, 2)),
                  K.box('pci', K.mm((-209, y-4, .01)), K.mm((-67, y+4, 8)), m.fan),
                  K.box('retainer', K.mm((-74, y-5, 7)), K.mm((-63, y+5, 12)), m.nylon),
                  K.box('backplate', K.mm((-229, y-13, 2)), K.mm((-223, y+5, 119)), m.nickel, .00055, 1),
                  K.box('lug', K.mm((-228, y-13, 119)), K.mm((-214, y+5, 120)), m.nickel),
                  fastener(m, -218, y-6, 120),
                  K.box('gpu', K.mm((-188, y-14, 22)), K.mm((-118, y-1, 95)), m.fan, .002, 2),
                  K.box('rail', K.mm((-190, y-14, 94)), K.mm((-117, y-2, 97)), m.alloy, .0007, 1),
                  K.fit_uv(shroud, K.mm((-185, y-14)), K.mm((-118, y-5)))]
        for x in (-211, -198, -155, -142, -129):
            parts.append(K.box('vram', K.mm((x, y+.81, 55)), K.mm((x+10, y+2.4, 68)), m.nylon))
        for j in range(9):
            parts.append(K.box('gpu_fin', K.mm((-188+j*3, y-15, 27)), K.mm((-186.6+j*3, y-14, 88)), m.gunmetal))
        for z in (18, 55, 87):
            parts.append(K.box('display_socket', K.mm((-223, y-10, z)), K.mm((-207, y-1, z+17)), m.nickel))
    return parts


def components(m):
    blue = finish('sleeve', (.11, .32, .46), .45, .25)
    parts = [fastener(m, x, y, .02) for x, y in [
        (-216, -160), (-216, 70), (32, 70), (32, -160), (-58, -79), (-107, -81), (-204, -61), (-18, -137)]]
    coin = printed('coin', art.cell(), .34, .6)
    parts += [K.tube('battery_clip', 0, .012, 0, .0044, m.black, 24, (-.105, -.061, .00002)),
              K.fit_uv(K.tube('cr2032', 0, .010, 0, .0024, coin, 28, (-.105, -.061, .0044)), (-.115, -.071), (-.095, -.051)),
              K.box('battery_contact', (-.115, -.064, .0068), (-.112, -.058, .00715), m.spring)]
    caps = [(12, -119, 4, 0, 9), (29, -25, 5, 0, 9), (20, 49, 2, 9, 0),
            (-184, 51, 5, 9, 0), (-167, -75, 5, 0, 9), (-49, -66, 3, 0, 9),
            (-203, -47, 4, 0, 9), (-76, 61, 3, 10, 0), (-188, -120, 4, 9, 0)]
    for x, y, n, dx, dy in caps:
        for i in range(n):
            cap = K.tube('capacitor', 0, .00345, 0, .0086, blue if i % 3 == 0 else m.nylon, 10, K.mm((x+i*dx, y+i*dy, .01)))
            parts.append(K.paint(cap, m.nickel, lambda p, n: n.z > .99))
    for x, y, w, h in [(-196, -21, 20, 20), (-151, 3, 11, 12), (-51, -116, 17, 18),
                       (-24, -152, 15, 15), (19, -52, 11, 10), (-67, 48, 14, 12)]:
        parts.append(K.box('chipset', K.mm((x, y, .02)), K.mm((x+w, y+h, 2.2)), m.nylon, .00035, 1))
    for x, y, n in [(-149, -35, 7), (-119, 50, 4), (-56, -154, 3)]:
        for i in range(n):
            u, v = (x, y+i*11) if n == 7 else (x+i*11, y)
            parts.append(K.box('choke', K.mm((u, v, .01)), K.mm((u+9.4, v+9.4, 8.4)), m.gunmetal))
    for y, w, h in [(-79, 15, 15), (-59, 18, 31), (-35, 19, 23), (23, 22, 20), (52, 16, 29)]:
        parts.append(K.box('io', K.mm((-229, y, 0)), K.mm((-205, y+w, h)), m.nickel, .00058, 1))
    for x, y in [(-91, -148), (-31, -125), (-208, -119), (14, -72), (-135, 46), (5, -158)]:
        parts.append(K.box('controller', K.mm((x, y, .01)), K.mm((x+13, y+12, 2)), m.fan, .00026, 1))
    for i in range(7):
        parts.append(K.box('southbridge_fin', K.mm((8+i*2.8, -155, 2)), K.mm((9+i*2.8, -132, 10)), m.fan))
    parts.append(K.box('southbridge', (.006, -.156, .00002), (.027, -.131, .002), m.nylon))
    for y in (-114, -77, -28, 22):
        x = -57 if y == -114 else -177
        parts.append(K.box('header', K.mm((x, y, .01)), K.mm((x+6, y+24, 5)), m.black))
        for j in range(8):
            parts.append(K.box('pin', K.mm((x+1, y+2+j*2.5, 5)), K.mm((x+1.6, y+2.6+j*2.5, 7.5)), m.brass))
    for i in range(3):
        parts += [K.box('sata', K.mm((22, -111+11*i, .01)), K.mm((41, -102+11*i, 9)), m.black),
                  K.box('sata_plug', K.mm((25, -110+11*i, 9)), K.mm((39, -103+11*i, 17)), m.nylon)]
    parts += [K.box('atx', (.029, .024, .00001), (.041, .054, .0115), m.fan),
              K.box('atx_plug', (.030, .025, .0115), (.040, .053, .021), m.ivory),
              K.box('cpu_plug', (-.124, .063, .00001), (-.111, .075, .017), m.black)]
    return parts


def chassis(m):
    """Folded pan, rubber feet, punched rear lip and grille, front fascia and speaker."""
    walls = [
        ('floor', (-232, -180, -11.8), (222, 237, -9.8), m.zinc, .8, 1),
        ('base', (-230, -180, -9.79), (219, -177.5, 156), m.zinc, .85, 1),
        ('return', (-230, -182, 153), (219, -180, 156), m.nickel, .6, 1),
        ('sill', (-231, -182, 156), (220, -177.5, 158), m.nylon, .8, 1),
        ('rim', (-230, 234, -9.79), (219, 237, 158), m.zinc, 1, 1),
        ('return', (-230, 229, 155), (219, 234, 158), m.nickel, .8, 1),
        ('front', (217, -180, -9.79), (222, 237, 158), m.nylon, 2, 2),
        ('fascia', (222.1, -177, -9), (232, 234, 155), m.fan, 3, 2),
        ('front_trim', (212, -176, 153), (217, 234, 157), m.gunmetal, 1, 1),
        ('back_lower', (-232, -180, -9.79), (-230, 237, 36), m.zinc, 0, 1),
        ('back_upper', (-232, -180, 129), (-230, 237, 156), m.zinc, 0, 1),
    ]
    parts = [K.box(n, K.mm(lo), K.mm(hi), mat, r*.001, seg) for n, lo, hi, mat, r, seg in walls]
    for y0, y1 in ((-.180, -.046), (.046, .237)):
        parts.append(K.box('back', (-.232, y0, .036), (-.230, y1, .129), m.zinc))
    parts += [K.move(ob, (0, 0, .030)) for ob in cooler(m, -229.9, 52)]
    for j in range(12):
        parts.append(K.box('grille', (-.232, -.046, .037+j*.008), (-.230, .046, .039+j*.008), m.zinc))
    for j in range(5):
        parts.append(K.box('grille_web', (-.233, -.040+.020*j, .036), (-.232, -.038+.020*j, .129), m.alloy))
    lip = K.box('rear_lip', (-.232, -.180, .156), (-.216, .237, .158), m.alloy)
    for j in range(11):
        y = -152+j*35
        K.cut(lip, plate('punch', K.rounded_rect((-226.8, y), (-221.2, y+19), 2.6, 2), 155, 159, m.gunmetal))
    parts.append(lip)
    sticker = printed('inventory', art.inventory(), .71)
    parts += [K.fit_uv(K.box('service_tag', (-.159, -.1802, .081), (-.097, -.180, .100), sticker), (-.159, .081), (-.097, .100), (0, 2)),
              K.fit_uv(K.box('serial_tag', (-.157, -.1775, .073), (-.095, -.17725, .092), sticker), (-.095, .073), (-.157, .092), (0, 2))]
    foot_prof = K.mm([(0, 0), (12, 0), (11, 4.3), (9.5, 5.4), (0, 5.4)])
    for x in (-.197, .185):
        for z in (.015, .129):
            parts += [K.move(K.revolve('foot', foot_prof, m.fan, 20), (x, -.180, z), (90, 0, 0)),
                      K.tube('plug', 0, .0048, 0, .0005, m.nylon, 12, (x, -.1854, z), (90, 0, 0))]
    for x in (-.214, .203):
        for z in (.042, .103):
            parts.append(K.move(fastener(m, 0, 0, 0), (x, -.180, z), (90, 0, 0)))
    for z in (12, 134):
        parts.append(plate('pressed_rib', K.rounded_rect((-145, z-4), (128, z+4), 3.8, 3), -181.8, -180, m.zinc, 'xzy', .65))
    for y in (86, 108, 214, -165, -130, -63):
        parts.append(K.box('pan_rib', K.mm((-58 if y > 0 else 48, y, -9.79)), K.mm((181, y+7, -6)), m.zinc, .0018, 1))
    for x, y in ((43, -168), (-54, 196), (200, 74)):
        parts.append(fastener(m, x, y, -9.78))
    for y in (-162, 219):
        parts.append(fastener(m, -220, y, 158))
    parts += [K.box('catch', (.208, -.053, .150), (.221, -.025, .158), m.fan, .001, 1),
              K.box('green_key', (.210, -.046, .158), (.214, -.032, .159), m.green, .00045, 1)]
    for y in (.091, .147, .191):
        parts.append(K.box('bezel', (.221, y, 0), (.234, y+.040, .148), m.black, .0015, 1))
    spk_prof = K.mm([(0, 0), (38, 0), (38, 5), (35, 7), (31, 4), (18, 1), (11, 3), (7, 7), (0, 8)])
    parts += [K.box('speaker_carrier', (.192, -.164, .007), (.216, -.077, .095), m.nylon, .003, 1),
              K.move(K.revolve('speaker', spk_prof, m.fan, 24), (.192, -.121, .050), (0, -90, 0))]
    return parts


def supply(m):
    label = printed('supply', art.power(), .66)
    parts = [K.box('psu_core', (-.228, .123, -.00975), (-.086, .229, .140), m.gunmetal, .002, 1),
             K.box('psu_top', (-.229, .120, .140), (-.082, .230, .142), m.zinc, .00065, 1),
             K.box('psu_side', (-.229, .120, -.009), (-.083, .122, .140), m.zinc, .00065, 1),
             K.fit_uv(K.box('rating', (-.210, .142, .14202), (-.102, .206, .14223), label), (-.210, .142), (-.102, .206))]
    for x in (-.229, -.085):
        for y in (.120, .209):
            parts.append(K.box('psu_seam', (x, y, .142), (x+.003, y+.021, .14285), m.alloy, .0003, 1))
    for y in (.121, .226):
        parts.append(K.box('psu_flange', (-.084, y, -.009), (-.082, y+.004, .140), m.zinc))
    for i in range(16):
        y = .125+i*.0062
        parts.append(K.box('psu_vent', (-.084, y, -.009), (-.082, y+.0016, .140), m.zinc))
    for i in range(18):
        z = -.009+i*.00845
        parts.append(K.box('psu_web', (-.0854, .125, z), (-.084, .226, z+.002), m.alloy))
    for x in (-216, -96):
        parts.append(fastener(m, x, 131, 142))
    return parts


def bays(m):
    """Drive cage rails, three drives, optical bay and green latches."""
    parts = []
    side = [(71, -9), (216, -9), (216, 119), (202, 119), (202, 111), (166, 111),
            (160, 117), (131, 117), (126, 112), (76, 112), (71, 107)]
    for y in (-38, -4, 33, 78):
        web = plate('cage_web', side, y, y+1.8, m.zinc, 'xzy')
        for j in range(4):
            x = 88+j*30
            K.cut(web, K.box('window', K.mm((x, y-1, 10)), K.mm((x+19, y+3, 31)), m.zinc))
        parts += [web,
                  K.box('rolled_edge', K.mm((72, y-1, 111)), K.mm((211, y+2.8, 113)), m.nickel, .0007, 1),
                  K.box('rib', K.mm((89, y-1.6, 49)), K.mm((191, y, 56)), m.alloy, .00075, 1)]
    for i, y in enumerate((-21, 14, 55)):
        z = 101 if i else 88
        parts += [K.box('disk', K.mm((76, y-11, 1)), K.mm((212, y+11, z)), m.black, .0015, 1),
                  K.box('disk_shell', K.mm((79, y+11, 2)), K.mm((208, y+12, z-1)), m.gunmetal),
                  K.box('disk_spine', K.mm((82, y-9, z)), K.mm((209, y+7, z+3)), m.nylon, .0009, 1),
                  K.box('disk_rear', K.mm((77, y-6, z+3)), K.mm((205, y+5, z+6)), m.black),
                  K.box('disk_trim', K.mm((81, y+7, z+2)), K.mm((208, y+9, z+4)), m.alloy),
                  K.box('sata_power', K.mm((73, y-12, 53)), K.mm((77, y-3, 78)), m.nylon)]
        for x, w in ((104, 24), (132, 40)):
            parts += [K.box('sata_socket', K.mm((x, y-6, z+6)), K.mm((x+w, y+3, z+9)), m.fan, .00055, 1),
                      K.box('tongue', K.mm((x+2, y-3, z+9)), K.mm((x+w-2, y-1, z+10.4)), m.gunmetal)]
        if i < 2:
            parts.append(K.box('power_end', K.mm((132, y-7, z+9)), K.mm((172, y+4, z+17)), m.nylon, .0011, 1))
        for x in (78, 198):
            parts += [K.box('caddy', K.mm((x, y-15, z-2)), K.mm((x+10, y+15, z+9)), m.fan, .0014, 1),
                      K.box('clip', K.mm((x+2, y-8, z+9)), K.mm((x+7, y+8, z+10.6)), m.green, .0007, 1)]
    for y in (.080, .230):
        parts.append(K.box('optical_wall', (.062, y-.001, -.00979), (.216, y+.0009, .140), m.zinc, .0006, 1))
    parts += [K.box('optical', (.065, .082, 0), (.215, .228, .110), m.gunmetal, .002, 1),
              K.box('optical_end', (.062, .080, -.009), (.065, .229, .140), m.zinc, .00065, 1),
              K.box('optical_fold', (.065, .080, .138), (.070, .230, .140), m.nickel, .00065, 1)]
    for x in (.071, .208):
        parts.append(K.box('optical_support', (x, .082, .110), (x+.005, .228, .137), m.alloy))
    for j in range(3):
        y = 84+48*j
        lid = K.box('optical_bay', K.mm((71, y, 137)), K.mm((214, y+46, 139)), m.zinc)
        for x in (147, 184):
            K.cut(lid, K.box('keyhole', K.mm((x, y+4, 136)), K.mm((x+6, y+13, 140)), m.zinc))
        parts += [lid, K.box('stamping', K.mm((132, y+22, 139)), K.mm((203, y+32, 141)), m.zinc, .00085, 1),
                  fastener(m, 191, y+27, 141)]
    for y in (111, 182):
        latch = K.box('cam_lock', K.mm((75, y-34, 139)), K.mm((132, y+34, 144)), m.nylon, .0014, 1)
        for dy in (-9, 9):
            K.cut(latch, K.box('cut', K.mm((83, y+dy-1, 139)), K.mm((121, y+dy+1, 145)), m.nylon))
        parts += [latch,
                  K.box('tab', K.mm((82, y-12, 144)), K.mm((94, y+12, 149)), m.fan, .0012, 1),
                  K.box('tab_marker', K.mm((84, y-9, 149)), K.mm((88, y+9, 150)), m.green, .0004, 1)]
    for j in range(4):
        parts.append(K.tube('spare_screw', 0, .0032, 0, .003, m.fan, 8, (.145+j*.010, .220, .139)))
    return parts


def cables(m):
    yellow = finish('yellow', (.95, .72, .08), .44)
    brown = finish('brown', (.45, .215, .105), .45)
    blue = finish('blue', (.075, .17, .42), .42)
    red = finish('red', (.65, .12, .06), .48)
    parts = []

    def harness(p, colours, spacing, axis, r=1.38):
        for k, mat in enumerate(colours):
            q = [K.mm([x+(k-(len(colours)-1)/2)*spacing*u for x, u in zip(pt, axis)]) for pt in p]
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
        parts.append(K.tube('cable_tie', (rad-1)*.001, rad*.001, 0, .0036, mat, 12, K.mm((x, y-1.8, z)), (-90, 0, 0)))
        parts.append(K.box('tie_head', K.mm((x-2, y-2, z+rad-1)), K.mm((x+2, y+2, z+rad+1.3)), mat))
    for i, v in enumerate((-27, 8, 49)):
        y = -107.5+11*i
        q = [(32, y, 17), (36, y-4, 27), (53+i*4, y-3, 32+i*6), (94+i*9, -87-i*7, 37+i*5),
             (78-i*4, -60-i*3, 60+i*2), (61+i*2, v-8, 81), (73, v, 68)]
        parts.append(K.sweep('sata_lead', K.smooth(K.mm(q), 5),
                             K.mm([(-3.3, -1), (3.3, -1), (3.3, 1), (-3.3, 1)]), m.fan, up=(1, -.25, .4)))
        parts.append(K.box('plug', K.mm((70, v-5, 55)), K.mm((73, v+5, 80)), m.nylon, .001, 1))
    harness([(28, -148, 3), (38, -156, 18), (93, -153, 31), (135, -125, 20), (168, -115, 27), (190, -116, 32)],
            [m.fan, m.black, m.nylon], 2.85, (0, 0, 1))
    for i, y in enumerate((-21, 14)):
        z = 101 if i else 88
        harness([(152, y, z+17), (151, y-6, z+23), (140, y-26, z+28), (137+19*i, -64, 97),
                 (144+17*i, -88, 63), (101, -109, 31), (72, -80, 21), (68, -37, 9)],
                [m.black, m.nylon, m.fan], 3.6, (1, 0, .25), 1.58)
    parts.append(K.box('loom_clip', (.062, -.044, -.008), (.074, -.034, .013), m.nylon, .0015, 1))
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
            ob.data.materials[0] = m.fan if int(name[5]) % 2 == 0 else m.ivory
        elif name == 'board':
            ob.data.materials[0] = printed('main_board', art.pcb(), .59)
            K.fit_uv(ob, (-.222, -.168), (.042, .076))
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
    for x in (-.351, .372):
        rail = K.box('side_rail', (-.806, -.009, .00003), (.275, .009, .049), wood, .0035, 2)
        parts.append(K.move(K.box_uv(rail, .385), (x, 0, 0), (0, 0, 90)))
        parts.append(K.box('veneer', (x-.0091, -.802, .034), (x+.0091, .272, .035), edge))
    for y in (.284, -.815):
        parts.append(K.box_uv(K.box('cross_rail', (-.360, y-.009, .00003), (.381, y+.009, .049), wood, .0035, 2), .365))
        parts.append(K.box('lamination', (-.356, y-.0091, .034), (.377, y+.0091, .035), edge))
    parts.append(K.box_uv(K.box('handle_rail', (-.410, -.301, .028), (-.392, .293, .049), wood, .005, 3), .28))
    for y in (-.290, -.004, .282):
        parts.append(K.box_uv(K.box('bridge', (-.392, y-.011, .028), (-.360, y+.011, .049), wood, .002, 1), .28))
        parts.append(K.tube('rivet', 0, .004, 0, .001, steel, 12, (-.342, y, .027), (0, 90, 0)))
    parts += [plate('surround', K.rounded_rect((-137, -572), (-68, -477), 11, 4), 12, 16, black, bevel=1.6),
              plate('handle', K.rounded_rect((-132, -564), (-90, -485), 8, 4), 16, 24, black, bevel=2.8),
              plate('flap', K.rounded_rect((-129, -561), (-93, -488), 6, 4), 24, 25, cover.data.materials[0], bevel=.35)]
    for x in (-.180, .245):
        for y in (-.392, -.524, -.660):
            parts.append(K.box('tang', (x-.002, y, .0015), (x+.006, y+.019, .006), steel, .0007, 1))
    return parts


@K.model
def workstation_room():
    from models.assembly_room import assembly_room
    parts = assembly_room(wall=(.72, .69, .64), ground=(.25, .235, .22))[:-2]
    legs = finish('table_leg', (.22, .21, .20), .55)
    for x in (-.640, .640):
        for y in (-.835, .443):
            parts.append(K.box('support', (x-.022, y-.022, -.750), (x+.022, y+.022, -.030), legs))
    light = K.material('workstation_lamp', (1., .971, .912), emit=19.5)
    return parts + [K.box('work_light', (-.694, -.540, 1.800), (.516, 0, 1.830), light)]
