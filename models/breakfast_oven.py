"""3-in-1 retro breakfast station oven, wire rack, PennPAL white lab table, and tabletop kitchen toys ().

Measured by triangulating calibrated DROID room cameras on PennPAL+acda9df3 (2023-07-10, 2023-06-20, 2023-07-07).
All models stand on z = 0 with closed watertight solids and real wall thickness.
"""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.doors import hinged
from models.lab_tableware import cut_up
from models.kit import model


def _aqua():
    return K.material('breakfast_aqua', (.46, .72, .76), .32)


def _dark_metal():
    return K.material('breakfast_dark_metal', (.10, .11, .12), .35, .4)


def _steel():
    return K.material('breakfast_steel', (.68, .70, .72), .25, .85)


def _wire_parts(prefix, x0, x1, y0, y1, z, mat, r_outer=.0025, r_inner=.0016):
    """Build a closed rectangular chrome wire rack lying flat at height z (all bars disjoint by 0.2 mm when joined)."""
    parts = [
        # Front and back full-width bars (along y)
        K.box(f'{prefix}_f', (x0, y0, z - r_outer), (x0 + 2 * r_outer, y1, z + r_outer), mat, .0008, 1),
        K.box(f'{prefix}_b', (x1 - 2 * r_outer, y0, z - r_outer), (x1, y1, z + r_outer), mat, .0008, 1),
        # Left and right side bars (along x, stopping cleanly between front and back bars)
        K.box(f'{prefix}_l', (x0 + 2 * r_outer + .0002, y1 - 2 * r_outer, z - r_outer),
              (x1 - 2 * r_outer - .0002, y1, z + r_outer), mat, .0008, 1),
        K.box(f'{prefix}_r', (x0 + 2 * r_outer + .0002, y0, z - r_outer),
              (x1 - 2 * r_outer - .0002, y0 + 2 * r_outer, z + r_outer), mat, .0008, 1),
    ]
    # 5 interior wires along y (parallel to front bar)
    for i, x in enumerate(np.linspace(x0 + .024, x1 - .024, 5)):
        parts.append(K.box(f'{prefix}_y{i}', (float(x) - r_inner, y0 + 2 * r_outer + .0002, z - r_inner),
                           (float(x) + r_inner, y1 - 2 * r_outer - .0002, z + r_inner), mat))
    # 3 interior cross-bars along x, slightly below the y-wires so zero self-intersection
    zc = z - r_inner - r_inner * .9
    for i, y in enumerate(np.linspace(y0 + .042, y1 - .042, 3)):
        parts.append(K.box(f'{prefix}_x{i}', (x0 + 2 * r_outer + .0002, float(y) - r_inner, zc - r_inner * .8),
                           (x1 - 2 * r_outer - .0002, float(y) + r_inner, zc + r_inner * .8), mat))
    whole = parts[0]
    for p in parts[1:]:
        K.join(whole, p)
    return whole


@model
def breakfast_oven(rack='fixed', rack_q0=.0, door_limit=1.60, door_fixed=False):
    """Light-blue 3-in-1 retro breakfast station (toaster oven + top griddle + right-side coffee maker).

    Origin (0, 0, 0) is on the table under the front-center of the oven cavity;
    +x goes into the oven (back), +y is left, -y is right (control column & coffee maker).
    Door is bottom-hinged at (x=-0.004, z=0.028) about axis (0, -1, 0): q=0 closed vertical, q=pi/2 horizontal open.
    rack: 'fixed' (baked inside oven at z=0.072), 'slide' (sliding joint along -x), or None (omitted for loose rack).
    door_fixed: if True, door is closed and welded as static scenery (no joint).
    """
    aqua = _aqua()
    dark = _dark_metal()
    steel = _steel()
    black = K.material('breakfast_black_plastic', (.04, .04, .045), .30)
    red = K.material('breakfast_switch_red', (.72, .08, .06), .35)
    yellow = K.material('breakfast_sticker_yellow', (.88, .78, .12), .45)
    glass = K.material('breakfast_oven_glass', (.70, .77, .78), .08)  # pale solid (no glass in renderer)

    # Outer oven housing: x in [0, 0.182], y in [-0.183, +0.129] (width 0.312 m), z in [0.014, 0.186]
    # Cavity opening: y in [-0.107, +0.107] (width 0.214 m), z in [0.032, 0.166], x in [0.000, 0.165]
    D, H, Z0 = .182, .186, .014
    y_l, y_r = .129, -.183
    cy_l, cy_r = .107, -.107
    cz0, cz1 = .032, .166

    # Construct oven shell out of clean non-overlapping closed blocks (no coplanar faces -> zero z-fighting)
    parts = [
        K.box('oven_left', (0., cy_l, Z0), (D, y_l, H), aqua, .004, 2),
        K.box('oven_ctrl', (0., y_r, Z0), (D, cy_r, H), aqua, .004, 2),
        K.box('oven_roof', (0., cy_r + .0004, cz1), (D, cy_l - .0004, H), aqua, .003, 2),
        K.box('oven_floor', (0., cy_r + .0004, Z0), (D, cy_l - .0004, cz0), aqua, .002, 2),
        K.box('oven_back', (.165, cy_r + .0004, cz0 + .0004), (D, cy_l - .0004, cz1 - .0004), dark),
        # Interior dark cavity liners + left/right rack support rails at z = 0.068
        K.box('cav_l', (.005, cy_l - .003, cz0 + .0006), (.1645, cy_l - .0004, cz1 - .0006), dark),
        K.box('cav_r', (.005, cy_r + .0004, cz0 + .0006), (.1645, cy_r + .003, cz1 - .0006), dark),
        K.box('cav_bot', (.005, cy_r + .0034, cz0 + .0004), (.1645, cy_l - .0034, cz0 + .004), dark),
        K.box('rail_l', (.012, cy_l - .011, .064), (.161, cy_l - .0034, .070), steel),
        K.box('rail_r', (.012, cy_r + .0034, .064), (.161, cy_r + .011, .070), steel),
        # Top griddle tray sitting cleanly above oven roof (z >= H + 0.0004)
        K.box('griddle_rim', (.018, -.100, H + .0004), (.164, .112, H + .007), steel, .002, 2),
        K.box('griddle_pan', (.026, -.092, H + .0074), (.156, .104, H + .0095), dark),
        # Right-side coffee maker unit: y in [-0.365, y_r - 0.0004]
        K.box('coffee_base', (.005, -.365, Z0), (.178, y_r - .0004, .042), aqua, .005, 2),
        K.move(K.extrude('hotplate', K.circle(.046, 28), .0424, .046, dark), (.082, -.276, 0.)),
        K.box('coffee_back', (.115, -.362, .0424), (.180, y_r - .0004, .1476), aqua, .005, 2),
        K.box('coffee_top', (.010, -.365, .148), (.180, y_r - .0004, H), aqua, .005, 2),
        K.move(K.extrude('sticker', K.circle(.030, 24), H + .0004, H + .0016, yellow), (.090, -.268, 0.)),
        K.move(K.revolve('basket', [(0, 0), (.052, 0), (.056, .051), (.051, .051), (.047, .005), (0, .005)], aqua, 32), (.078, -.276, .096)),
    ]

    # 4 rubber feet under oven + 2 under coffee maker (z in [0, Z0 - 0.0004])
    for i, (fx, fy) in enumerate(((.025, y_l - .025), (.158, y_l - .025), (.025, y_r + .025), (.158, y_r + .025), (.032, -.335), (.150, -.335))):
        parts.append(K.move(K.extrude(f'foot_{i}', K.circle(.009, 12), 0., Z0 - .0004, black), (fx, fy, 0.)))

    # Control column details (y in [-0.183, -0.107], center y = -0.145)
    yc = -.145
    parts.append(K.box('sw_bezel', (-.005, yc - .012, .148), (-.0004, yc + .012, .168), black, .001, 1))
    parts.append(K.box('sw_red', (-.009, yc - .009, .151), (-.0054, yc + .009, .165), red, .001, 1))
    for i, kz in enumerate((.118, .070)):
        parts.append(K.move(K.revolve(f'knob_{i}', [(0, 0), (.017, 0), (.015, .014), (.012, .016), (0, .016)], black, 24), (-.0004, yc, kz), (0, -90, 0)))
    parts.append(K.move(K.revolve('led', [(0, 0), (.005, 0), (.005, .004), (0, .004)], red, 16), (-.0004, yc, .036), (0, -90, 0)))

    joints = {}

    # Optional baked or sliding wire rack inside the oven (sits on rails at z = 0.072)
    if rack == 'fixed':
        parts.append(_wire_parts('rack', .014, .158, -.103, .103, .072, steel))
    elif rack == 'slide':
        r_ob = _wire_parts('rack', .014, .158, -.103, .103, .072, steel)
        r_ob.name = 'rack'
        parts.append(r_ob)
        joints['rack'] = dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .155], q0=rack_q0)

    # Bottom-hinged glass door: modelled in door frame with origin at hinge (hx=-0.004, hy=0, hz=0.028)
    hx, hz = -.004, .028
    # Glass pane: y in [-0.114, +0.114], z_local in [0.002, 0.145] (world z 0.030..0.173), x_local in [-0.005, 0.0]
    door = K.box('door', (-.005, -.114, .002), (0., .114, .145), glass, .001, 1)
    # Bottom aqua trim bar (flush on inner face x <= 0)
    K.join(door, K.box('door_bot', (-.007, -.115, .000), (0., .115, .014), aqua, .0015, 1))
    # Top aqua mounting bracket (flush on inner face x <= 0 so fingers slide smoothly down the glass)
    K.join(door, K.box('handle_plate', (-.008, -.058, .125), (0., .058, .139), aqua, .0015, 2))
    # Arched black handle projecting outward (-x) from top of glass door (~26 mm projection so door opens flat to ~86 deg)
    h_pts = K.smooth([(-.006, -.054, .132), (-.014, -.044, .132), (-.022, -.022, .132), (-.025, 0., .132),
                      (-.022, .022, .132), (-.014, .044, .132), (-.006, .054, .132)], 6)
    handle = K.sweep('door_handle', [(p.x, p.y, p.z) for p in h_pts], K.rounded_rect((-.0045, -.0040), (.0045, .0040), .0018, 2), black, (0, 0, 1))
    K.join(door, handle)

    if door_fixed:
        parts.append(K.move(door, (hx, 0., hz)))
        return parts, joints
    parts.append(door)
    joints['door'] = hinged(door, (hx, 0., hz), (0., door_limit), 0., (0., -1., 0.))
    return parts, joints


@model
def chrome_oven_rack():
    """Loose removable chrome wire rack for the breakfast toaster oven (0.156 x 0.204 m, z=0 is bottom of wire)."""
    steel = _steel()
    return [_wire_parts('oven_rack', -.078, .078, -.102, .102, .0022, steel, r_outer=.0022, r_inner=.0014)]


@model
def breakfast_table(depth=.82, y0=-1.10, y1=1.10, ground=-.72, h=1.80):
    """White PennPAL lab table (top z = 0, near edge at x = 0, extending to +depth) with grey pleated curtain and lab room."""
    white = K.material('breakfast_table_white', (.89, .89, .86), .35)
    leg = K.material('breakfast_table_leg', (.10, .10, .11), .5)
    curtain = K.material('breakfast_curtain_grey', (.42, .43, .43), .9)
    floor_m = K.material('breakfast_floor_dark', (.18, .18, .19), .75)
    wall_m = K.material('breakfast_wall_grey', (.52, .53, .53), .9)
    ceil_m = K.material('breakfast_ceiling', (.86, .86, .85), .9)
    lamp_m = K.material('breakfast_lamp', (1., .99, .97), .5, emit=14.)

    parts = [K.box('table', (0., y0, -.030), (depth, y1, 0.), white, .003, 2)]
    parts += [K.box(f'leg_{i}', (x - .022, y - .022, ground + .0002), (x + .022, y + .022, -.0302), leg)
              for i, (x, y) in enumerate(((.05, y0 + .06), (.05, y1 - .06), (depth - .05, y0 + .06), (depth - .05, y1 - .06)))]
    X, Y0, Y1 = -1.7, y0 - .8, y1 + .8
    n = 160
    wave = [(depth + .30 + .018 * sin(2 * pi * k / 6) + .008 * sin(2 * pi * k / 17), Y0 + (Y1 - Y0) * k / n) for k in range(n + 1)]
    parts.append(K.extrude('curtain', wave[::-1] + [(depth + .38, Y0), (depth + .38, Y1)], ground + .01, h - .001, curtain))
    parts += [
        K.box('floor', (X - .1, Y0 - .1, ground - .08), (depth + .48, Y1 + .1, ground), floor_m),
        K.box('wall_l', (X, Y1 + .0003, ground), (depth + .48, Y1 + .1, h), wall_m),
        K.box('wall_r', (X, Y0 - .1, ground), (depth + .48, Y0 - .0003, h), wall_m),
        K.box('wall_front', (X - .1, Y0 - .1, ground), (X - .0003, Y1 + .1, h), wall_m),
        K.box('wall_rear', (depth + .3803, Y0, ground), (depth + .48, Y1, h), wall_m),
        K.box('ceiling', (X - .1, Y0 - .1, h), (depth + .48, Y1 + .1, h + .08), ceil_m),
    ]
    return cut_up(parts + [K.box(f'lamp_{i}', lo, hi, lamp_m) for i, (lo, hi) in enumerate((
        ((-.25, -.75, h - .04), (.35, -.15, h - .0005)),
        ((-.25, .35, h - .04), (.35, .95, h - .0005)),
        ((-1.2, -.2, h - .04), (-.6, .4, h - .0005)),
    ))])


@model
def breakfast_black_tray(length=.220, width=.138, height=.034):
    """Black rectangular plastic roasting/oven tray (z = 0 is bottom, centered in x, y)."""
    black = K.material('breakfast_tray_black', (.04, .042, .048), .28)
    hx, hy = length / 2, width / 2
    ring = lambda d, z, r=.026: [(x, y, z) for x, y in K.rounded_rect((-hx + d, -hy + d), (hx - d, hy - d), max(.004, r - d * .5), 6)]
    return [K.loft('breakfast_black_tray', [
        ring(.012, 0.), ring(.004, height - .006), ring(-.003, height - .002),
        ring(-.003, height), ring(.005, height), ring(.009, height - .007), ring(.016, .004),
    ], black)]


@model
def grey_plate(r=.108, height=.020):
    """Dark slate-grey plastic toy plate (z = 0 is bottom)."""
    slate = K.material('breakfast_slate_plate', (.22, .25, .26), .42)
    return [K.revolve('grey_plate', [(0, 0), (.072, 0), (r, height - .002), (r - .002, height), (.071, .0045), (0, .0045)], slate, 64)]


@model
def small_toy_cup(r=.034, foot=.025, height=.082, rgb=(.06, .48, .18)):
    """Small coloured plastic kitchen cup (z = 0 is bottom)."""
    mat = K.material(f'breakfast_cup_{int(rgb[0]*99)}_{int(rgb[1]*99)}_{int(rgb[2]*99)}', rgb, .32)
    return [K.revolve('small_toy_cup', [(0, 0), (foot, 0), (r, height), (r - .0025, height), (foot - .002, .004), (0, .004)], mat, 40)]


@model
def toy_burger(r=.034, height=.050):
    """Plastic toy burger (bottom bun, red tomato, green lettuce, brown patty, domed top bun), one solid piece (z = 0 bottom)."""
    bun = K.material('breakfast_bun', (.78, .54, .22), .55)
    patty = K.material('breakfast_patty', (.26, .14, .08), .65)
    lettuce = K.material('breakfast_lettuce', (.18, .58, .16), .45)
    tomato = K.material('breakfast_tomato', (.78, .14, .10), .35)
    h = height
    p = K.revolve('toy_burger', [
        (0, 0), (r * .85, 0), (r * .95, .004), (r * .96, h * .24),
        (r * .98, h * .28), (r * .98, h * .40),
        (r * 1.02, h * .44), (r * 1.02, h * .54),
        (r * .96, h * .58), (r * .96, h * .66),
        (r * .94, h * .72), (r * .82, h * .88), (r * .50, h * .97), (0, h),
    ], bun, 40)
    K.paint(p, tomato, lambda c, n: h * .25 <= c.z < h * .42)
    K.paint(p, lettuce, lambda c, n: h * .42 <= c.z < h * .56)
    K.paint(p, patty, lambda c, n: h * .56 <= c.z < h * .69)
    return [p]


@model
def blue_pot(r=.0595, height=.070, wall=.0045):
    """Small teal-blue plastic toy stockpot with two opposite grey ear handles (z = 0 bottom)."""
    teal = K.material('breakfast_pot_teal', (.03, .36, .45), .22)
    grey = K.material('breakfast_pot_grey', (.52, .53, .56), .45)
    pot = K.revolve('blue_pot', [
        (0, 0), (r - .007, 0), (r - .003, .003), (r - .0005, height - .006),
        (r, height - .0015), (r - .0008, height), (r - wall + .0004, height),
        (r - wall, height - .0015), (r - wall - .003, .006), (r - wall - .007, .0032), (0, .0032),
    ], teal, 72)
    for s in (-1, 1):
        loop = K.sweep(
            f'ear_{s}',
            K.smooth([(s * (r - .001), -.022, height - .012), (s * (r + .011), -.018, height - .012),
                      (s * (r + .017), 0., height - .012), (s * (r + .011), .018, height - .012),
                      (s * (r - .001), .022, height - .012)], 5),
            K.rounded_rect((-.0026, -.0026), (.0026, .0026), .0009, 2), grey, (0, 0, 1),
        )
        K.join(pot, loop)
    return [pot]
