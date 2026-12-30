"""TRI small-house furniture and kitchen/wardrobe .

Dimensions measured from calibrated DROID room cameras on TRI+52ca9b6a (2023-12-12, 2024-01-04, 2024-01-11).
All meshes are closed watertight solids with dense rings/vertices on gripped faces and cut_up() on large static surfaces.
"""
from math import cos, pi, radians, sin

import numpy as np
from PIL import Image

from models import kit as K, textures as T
from models.lab_tableware import cut_up
from models.kitchen_island import gather
from models.kit import TEX, model


def _pine_tex(path):
    """Warm honey-pine lacquered wood grain with occasional knots."""
    n = 1024
    warp = T._noise(n, n, (5, 2), 4)
    v = np.linspace(0, 1, n, endpoint=False)[:, None] + .05 * warp
    ring = .5 + .5 * np.sin(2 * pi * 17 * v + 5 * T._noise(n, n, (4, 1), 3))
    t = .5 * ring + .3 * T._noise(n, n, (80, 3), 4) + .2 * T._noise(n, n, (240, 6), 2)
    rgb = T._mix([.72, .47, .19], [.56, .34, .12], np.clip(t, 0, 1)) * (.93 + .12 * T._noise(n, n, (3, 3), 3))[..., None]
    y, x = np.mgrid[0:n, 0:n]
    rng = np.random.default_rng(31)
    for _ in range(9):
        a, b, s = rng.uniform(0, n, 2).tolist() + [rng.uniform(5, 10)]
        d = np.exp(-(((x - a) / (1.7 * s)) ** 2 + ((y - b) / s) ** 2))[..., None]
        rgb = rgb * (1 - .72 * d) + np.array([.20, .09, .035]) * .72 * d
    return T._save(path, rgb)


def _herbs_tex(path, dark=False):
    """Dried herbs / crushed red pepper inside a clear glass spice jar (drawn solid)."""
    n = 256
    base = np.array([.28, .16, .10] if dark else [.46, .40, .24])
    speck = np.array([.14, .08, .05] if dark else [.24, .28, .12])
    f = T._noise(n, n, (42, 42), 11 if dark else 5)
    rgb = T._mix(base, speck, np.clip(f, 0, 1))
    return T._save(path, rgb)


def _ring(name, r, z, wire, mat, n=64, m=8):
    return K.revolve(name, [(r + wire * cos(2 * pi * k / m), z + wire * sin(2 * pi * k / m)) for k in range(m)], mat, n)


@model
def spice_rack_jar(r=.0225, height=.088, dark=False, body=.0208, segs=64):
    """Cylindrical glass spice jar (41.6 mm body, 45 mm black screw cap; z = 0 bottom; glass drawn solid)."""
    cap = K.material('wardrobe_spice_cap', (.028, .028, .030), .38)
    glass = K.material('wardrobe_spice_glass', (.52, .54, .52), .12)
    z = height - .0165
    b = body
    line = [
        (0, .0012), (b - .006, .0012), (b - .0045, 0), (b - .0022, 0),
        (b - .0004, .0018), (b, .0045), (b, z * .35), (b, z * .68),
        (b, z - .0070), (b - .0012, z - .0030), (b - .0024, z - .0006), (b - .0024, z),
    ]
    # Dense 4 mm rings along the black cap so jaws never sink into smooth sides
    top = [
        (r - .0006, z), (r, z + .0012), (r, z + .0050), (r, z + .0090),
        (r, z + .0130), (r - .0002, height - .0014), (r - .0014, height), (0, height),
    ]
    jar = K.revolve('spice_rack_jar', line + top, glass, segs)
    K.paint(jar, cap, lambda c, n: c.z > z - .0002)
    side = K.material('wardrobe_herbs_dark' if dark else 'wardrobe_herbs', (.85, .85, .85), .18,
                      image=_herbs_tex(TEX / f'wardrobe_spice_{"dark" if dark else "herbs"}.png', dark))
    K.paint(jar, side, lambda c, n: .0046 < c.z < z - .0072)
    return [jar]


@model
def chrome_spice_rack(jars=(0, 45, 90, 135, 180, 225, 270, 315), low=tuple(range(8)), first=-20., upper=.1445, at=.074, hoop_deg=-109., spin=False):
    """Two-tier chrome wire rotating carousel spice rack with seated spice jars.

    Origin (0, 0, 0) is on the supporting surface under its center.
    spin=True: base ring/legs are static and the upper carousel + seated jars rotate about +z (counterclockwise = +q).
    """
    steel = K.material('wardrobe_rack_chrome', (.72, .73, .75), .16, .92)
    w = .0015
    base_parts = [_ring('foot', .066, .0018, .0018, steel, 32, 6)]
    for i in range(3):
        a = radians(first + 22.5 + 120 * i)
        base_parts.append(K.move(K.extrude(f'leg_{i}', K.circle(.0016, 6), .0038, .0060, steel), (.066 * cos(a), .066 * sin(a), 0.)))
    base_parts.append(K.extrude('axle', K.circle(.0045, 12), .0004, .0058, steel))

    # Moving carousel: two wire tiers + spokes + handle hoops + seated jars (disjoint by >= 0.2 mm before gather)
    car = []
    for s, z, rim, guard, up in (('low', .0080, .0815, .0895, .048), ('up', upper - w, .0910, .1010, upper + .0240)):
        car += [
            _ring(f'{s}_rim', rim, z, w, steel, 36, 6),
            _ring(f'{s}_ctr', .0755, z, w, steel, 32, 6),
            _ring(f'{s}_mid', .0605, z, w, steel, 28, 6),
            _ring(f'{s}_in', .0330, z, w, steel, 24, 6),
            _ring(f'{s}_guard', guard, up, w, steel, 36, 6),
        ]
        for i in range(8):
            a = radians(first + 22.5 + 45 * i)
            # Radial bar under rings (z - 2.3*w) and vertical post outside guard ring (no self-intersection)
            car.append(K.move(K.box(f'{s}_rad_{i}', (.031, -w, z - 3.3 * w), (guard + .0015, w, z - 1.3 * w), steel), (0., 0., 0.), (0., 0., first + 22.5 + 45 * i)))
            car.append(K.move(K.box(f'{s}_post_{i}', (guard + .0017, -w, z - 2.3 * w), (guard + .0017 + 2 * w, w, up + .002), steel), (0., 0., 0.), (0., 0., first + 22.5 + 45 * i)))
    # Two vertical handle hoops near center (r <= 0.028 < inner ring 0.033)
    for i, off in enumerate((-.012, .012)):
        for sx in (-.026, .026):
            car.append(K.move(K.box(f'hoop_p_{i}_{sx > 0}', (sx - .0015, off - .0015, .0098), (sx + .0015, off + .0015, .250), steel), (0., 0., 0.), (0., 0., hoop_deg)))
        car.append(K.move(K.box(f'hoop_t_{i}', (-.0275, off - .0015, .2504), (.0275, off + .0015, .254), steel), (0., 0., 0.), (0., 0., hoop_deg)))

    cap = K.material('wardrobe_spice_cap', (.028, .028, .030), .38)
    glass = K.material('wardrobe_spice_glass', (.52, .54, .52), .12)
    herb_l = K.material('wardrobe_herbs', (.85, .85, .85), .18, image=_herbs_tex(TEX / 'wardrobe_spice_herbs.png', False))
    herb_d = K.material('wardrobe_herbs_dark', (.85, .85, .85), .18, image=_herbs_tex(TEX / 'wardrobe_spice_dark.png', True))
    r_j, h_j, b_j = .0225, .088, .0208
    z_j = h_j - .0165
    j_prof = [(0, 0), (b_j, 0), (b_j, .005), (b_j, z_j - .006), (b_j - .002, z_j),
              (r_j, z_j + .001), (r_j, h_j - .001), (0, h_j)]

    def _add_jar(name, a_deg, z0, dark):
        j = K.revolve(name, j_prof, glass, 16)
        K.paint(j, cap, lambda c, n: c.z > z_j - .0002)
        K.paint(j, herb_d if dark else herb_l, lambda c, n: .0045 < c.z < z_j - .0065)
        return K.move(j, (at * cos(radians(a_deg)), at * sin(radians(a_deg)), z0), (0., 0., (40 * a_deg) % 360))

    for i in low:
        car.append(_add_jar(f'jar_low_{i}', first + 45 * i, .0100, i % 3 == 1))
    for i, a_deg in enumerate(jars):
        car.append(_add_jar(f'jar_up_{i}', a_deg, upper + .0004, i % 2 == 0))

    if not spin:
        return [gather(base_parts + car, 'chrome_spice_rack')]

    base_ob = gather(base_parts, 'base')
    car_ob = gather(car, 'carousel')
    return [base_ob, car_ob], {'carousel': dict(joint='hinge', axis=[0., 0., 1.], limits=[-6.28, 6.28], q0=0.)}


@model
def dark_ironing_board(length=1.18, width=.34, ground=-.80):
    """Dark-blue cloth-covered ironing board (z = 0 top, tapered nose toward +x, centered in y)."""
    blue = K.material('wardrobe_board_blue', (.10, .24, .44), .78)
    metal = K.material('wardrobe_board_leg', (.18, .19, .20), .45, .5)
    hw = width / 2
    outline = [
        (-.62, -hw), (.22, -hw), (.40, -hw * .72), (.52, -hw * .32), (.56, 0.),
        (.52, hw * .32), (.40, hw * .72), (.22, hw), (-.62, hw),
    ]
    parts = [
        K.extrude('board_top', outline, -.026, 0., blue, .005, 2),
        K.box('leg_a', (-.28, -.10, ground), (-.25, -.07, -.0264), metal),
        K.box('leg_b', (-.28, .07, ground), (-.25, .10, -.0264), metal),
        K.box('leg_c', (.24, -.10, ground), (.27, -.07, -.0264), metal),
        K.box('leg_d', (.24, .07, ground), (.27, .10, -.0264), metal),
    ]
    return cut_up(parts)


@model
def spice_bedroom(ground=-.80, light=18.):
    """Bright TRI bedroom around the ironing board (warm beige walls, sunlit blinds, wooden nightstand & bed)."""
    g, h = ground, 1.70
    wall = K.material('wardrobe_bed_wall', (.68, .66, .60), .85)
    floor = K.material('wardrobe_bed_floor', (.48, .44, .38), .75)
    ceil = K.material('wardrobe_bed_ceil', (.88, .88, .86), .9)
    wood = K.material('wardrobe_nightstand', (.52, .34, .18), .45)
    bed_m = K.material('wardrobe_bed_plaid', (.32, .38, .46), .85)
    lamp = K.material('wardrobe_bed_lamp', (1., .98, .94), .4, emit=light)
    blinds = K.material('wardrobe_blinds', (.95, .96, .98), .3, emit=10.)
    parts = [
        K.box('floor', (-1.8, -1.8, g - .08), (1.8, 1.8, g), floor),
        K.box('ceiling', (-1.8, -1.8, h), (1.8, 1.8, h + .08), ceil),
        K.box('wall_px', (1.70, -1.8, g), (1.80, 1.8, h), wall),
        K.box('wall_nx', (-1.80, -1.8, g), (-1.70, 1.8, h), wall),
        K.box('wall_py', (-1.7, 1.70, g), (1.7, 1.80, h), wall),
        K.box('wall_ny', (-1.7, -1.80, g), (1.7, -1.70, h), wall),
        K.box('window', (1.68, -.3, .05), (1.698, 1.1, 1.25), blinds),
        K.box('nightstand', (.95, .45, g + .0004), (1.50, 1.05, g + .62), wood, .005, 1),
        K.box('bed', (.20, 1.08, g + .0004), (1.55, 1.69, g + .52), bed_m, .01, 2),
        K.box('lamp_0', (-.3, -.3, h - .03), (.3, .3, h - .0005), lamp),
        K.box('lamp_1', (.4, .4, h - .03), (1.0, 1.0, h - .0005), lamp),
    ]
    return cut_up(parts)


@model
def wardrobe(tray_w=.59, tray_d=.44, tray_h=.095, shelf_z=.136, tray_q0=.260):
    """Narrow beige wardrobe closet with slotted metal rails, wooden top shelf, adjacent right tray, and sliding left wire tray.

    Origin (0, 0, 0) is at the front-center-top of the left wire tray when FLUSH CLOSED (q = 0);
    +x goes INTO the wardrobe (back wall), +y is left, -y is right (adjacent tray), +z is up.
    The wire tray slides outward along -x (`axis=[-1, 0, 0]`, `limits=[0, 0.34]`, `q0=tray_q0`).
    """
    wall = K.material('wardrobe_cl_wall', (.78, .77, .72), .82)
    wood = K.material('wardrobe_cl_wood', (.76, .66, .48), .40)
    rail = K.material('wardrobe_cl_rail', (.55, .56, .58), .30, .85)
    wire = K.material('wardrobe_cl_wire', (.68, .70, .72), .22, .90)
    floor = K.material('wardrobe_cl_floor', (.46, .32, .18), .55)
    ceil = K.material('wardrobe_cl_ceil', (.88, .88, .85), .9)
    lamp = K.material('wardrobe_cl_lamp', (1., .97, .90), .4, emit=16.)

    hw = tray_w / 2
    g, h = -.90, 1.30
    parts = [
        # Back wall, left wall, outer hall wall behind camera 1, right wall, floor, ceiling
        K.box('back_wall', (tray_d + .015, -1.2, g), (tray_d + .10, hw + .75, h), wall),
        K.box('left_wall', (-.02, hw + .035, g), (tray_d + .0146, hw + .14, h), wall),
        K.box('hall_wall', (-1.75, hw + .75, g), (tray_d + .10, hw + .85, h), wall),
        K.box('right_wall', (-.60, -1.25, g), (tray_d + .0146, -1.15, h), wall),
        K.box('front_wall', (-1.80, -1.25, g), (-1.70, hw + .75, h), wall),
        K.box('floor', (-1.75, -1.25, g - .08), (tray_d + .10, hw + .75, g), floor),
        K.box('ceiling', (-1.75, -1.25, h), (tray_d + .10, hw + .75, h + .08), ceil),
        K.box('lamp_0', (-.7, -.5, h - .03), (.1, .2, h - .0005), lamp),
        # Slotted metal wall standards along back wall
        K.box('std_l', (tray_d - .002, hw + .005, g + .05), (tray_d + .0146, hw + .029, h - .05), rail),
        K.box('std_m', (tray_d - .002, -hw - .025, g + .05), (tray_d + .0146, -hw - .001, h - .05), rail),
        K.box('std_r', (tray_d - .002, -hw - tray_w - .035, g + .05), (tray_d + .0146, -hw - tray_w - .011, h - .05), rail),
        # Fixed wooden shelf above the left wire tray
        K.box('top_shelf', (.005, -hw - .010, shelf_z), (tray_d - .003, hw + .032, shelf_z + .022), wood, .003, 2),
        # Static lower wire tray below (z around -0.24)
        K.box('low_tray_f', (.000, -hw + .012, -.24 - tray_h), (.020, hw - .012, -.24), wood, .003, 1),
        K.box('low_tray_b', (.0204, -hw + .012, -.24 - tray_h), (tray_d - .006, hw - .012, -.24 - tray_h + .010), wire),
        # Adjacent right-side shelf/tray (flush at x >= 0.005)
        K.box('right_tray_f', (.005, -hw - tray_w - .015, shelf_z - .020), (.025, -hw - .018, shelf_z + .002), wood, .003, 1),
        K.box('right_tray_top', (.0254, -hw - tray_w - .015, shelf_z - .016), (tray_d - .006, -hw - .018, shelf_z + .002), wire),
        # Left & right fixed side runner rails for the sliding tray
        K.box('run_l', (.002, hw + .004, -.024), (tray_d - .004, hw + .024, -.004), rail),
        K.box('run_r', (.002, -hw - .016, -.024), (tray_d - .004, -hw - .004, -.004), rail),
    ]

    # Sliding left pull-out wire tray with solid wooden front bar (front face at x = 0, top at z = 0)
    # Dense vertices along wooden front face (every ~12 mm -> robotiq points=.005 also guarantees zero sinking)
    t_parts = [
        K.box('tray_front', (0., -hw + .004, -tray_h), (.020, hw - .004, 0.), wood, .003, 2),
        K.box('tray_back', (tray_d - .014, -hw + .004, -tray_h), (tray_d - .006, hw - .004, 0.), wire),
        K.box('tray_l', (.0204, hw - .012, -tray_h), (tray_d - .0144, hw - .004, 0.), wire),
        K.box('tray_r', (.0204, -hw + .004, -tray_h), (tray_d - .0144, -hw + .012, 0.), wire),
    ]
    # Wire grid bottom bars (disjoint by 0.2 mm)
    for i, x in enumerate(np.linspace(.045, tray_d - .035, 8)):
        t_parts.append(K.box(f'gw_y{i}', (float(x) - .0016, -hw + .0124, -tray_h + .002), (float(x) + .0016, hw - .0124, -tray_h + .0052), wire))
    for i, y in enumerate(np.linspace(-hw + .045, hw - .045, 7)):
        t_parts.append(K.box(f'gw_x{i}', (.0204, float(y) - .0016, -tray_h + .0056), (tray_d - .0144, float(y) + .0016, -tray_h + .0088), wire))

    tray_ob = gather(t_parts, 'tray')
    parts = cut_up(parts)
    parts.append(tray_ob)
    return parts, {'tray': dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .34], q0=tray_q0)}
