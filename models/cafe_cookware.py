"""(DROID REAL lab round white cafe table, batches E11 and E30).

All table objects have z = 0 at their resting bottom (except steel_silver_lid where z = 0 is
the lower face of its outer rim and its inner centering ring extends to z = -0.0035).
"""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


@K.model
def cafe_stand(top=-.012, ground=-.87, x_front=.220):
    """Black optical breadboard table and aluminum mounting rail under the Franka base."""
    black = K.material('cafe_pot_breadboard', (.04, .04, .045), .45)
    alu = K.material('cafe_pot_rail_alu', (.72, .73, .75), .30, .85)
    orange = K.material('cafe_pot_clamp_orange', (.78, .22, .05), .50)
    parts = [
        K.box('board', (-.36, -.22, top - .030), (x_front, .28, top), black, .003, 2),
        K.box('subtop', (-.42, -.28, top - .060), (x_front + .01, .34, top - .030), black, .004, 2),
        K.box('pedestal', (-.30, -.20, ground), (.12, .22, top - .060), black),
        K.box('rail_l', (-.12, .12, top), (x_front - .02, .16, top + .032), alu, .002, 1),
        K.box('rail_r', (-.12, -.16, top), (x_front - .02, -.12, top + .032), alu, .002, 1),
        K.box('clamp_l', (x_front - .08, .16, top), (x_front + .01, .21, top + .018), orange, .002, 1),
        K.box('clamp_r', (x_front - .08, -.21, top), (x_front + .01, -.16, top + .018), orange, .002, 1),
    ]
    return parts


@K.model
def cafe_table(r=.465, ground=-.70):
    """Round white cafe table (~93 cm diameter) on a central white pedestal."""
    white = K.material('cafe_pot_table_white', (.86, .86, .85), .28)
    edge = K.material('cafe_pot_table_edge', (.80, .80, .79), .35)
    top = K.extrude('top', K.circle(r, 128), -.026, 0., white, .003, 2)
    K.paint(top, edge, lambda c, n: abs(n.z) < .5)
    col = K.revolve('pedestal', [
        (0, ground), (.24, ground), (.24, ground + .018), (.20, ground + .035),
        (.052, ground + .055), (.052, -.035), (.16, -.035), (.16, -.0262), (0, -.0262),
    ], white, 48)
    return [top, col]


@K.model
def cafe_room(ground=-.92, x0=-1.6, x1=2.4, y0=-2.0, y1=1.8, h=2.4):
    """Mila / REAL lab room: concrete floor, off-white walls, whiteboards, glass door, back shelf."""
    floor_m = K.material('cafe_pot_floor', (.42, .41, .38), .72)
    wall_m = K.material('cafe_pot_wall', (.74, .74, .72), .85)
    ceil_m = K.material('cafe_pot_ceiling', (.84, .84, .82), .90)
    board_m = K.material('cafe_pot_whiteboard', (.88, .89, .88), .25)
    frame_m = K.material('cafe_pot_board_frame', (.55, .56, .57), .40, .5)
    dark_m = K.material('cafe_pot_dark_trim', (.10, .10, .11), .50)
    door_m = K.material('cafe_pot_door_white', (.80, .80, .78), .55)
    glass_m = K.material('cafe_pot_door_glass', (.52, .55, .54), .18)
    wood_m = K.material('cafe_pot_shelf_wood', (.55, .44, .31), .65)
    lamp_m = K.material('cafe_pot_lamp', (1., .98, .95), .5, emit=9.)
    t = .08
    parts = [
        K.box('floor', (x0 - t, y0 - t, ground - t), (x1 + t, y1 + t, ground), floor_m),
        K.box('ceiling', (x0 - t, y0 - t, ground + h), (x1 + t, y1 + t, ground + h + t), ceil_m),
        K.box('lamp_0', (.10, -.55, ground + h - .03), (1.05, .35, ground + h - .001), lamp_m),
        K.box('lamp_1', (1.35, -.75, ground + h - .03), (2.05, .55, ground + h - .001), lamp_m),
        K.box('wall_back', (x1, y0 - t, ground), (x1 + t, y1 + t, ground + h), wall_m),
        K.box('wall_front', (x0 - t, y0 - t, ground), (x0, y1 + t, ground + h), wall_m),
        K.box('wall_left', (x0, y1, ground), (x1, y1 + t, ground + h), wall_m),
        K.box('wall_right', (x0, y0 - t, ground), (x1, y0, ground + h), wall_m),
        # Large whiteboard on right wall (-y) and marker tray
        K.box('wb_right', (.20, y0 + .005, ground + .85), (2.10, y0 + .025, ground + 2.05), board_m),
        K.box('wb_right_tray', (.85, y0 + .025, ground + .82), (1.10, y0 + .085, ground + .88), dark_m),
        # Whiteboard on back wall (+x)
        K.box('wb_back', (x1 - .025, -.95, ground + .90), (x1 - .005, .95, ground + 2.05), board_m),
        K.box('wb_back_frame', (x1 - .028, -.97, ground + .88), (x1 - .004, .97, ground + .90), frame_m),
        # White office door on +x / +y corner with frosted window panel
        K.box('door', (x1 - .035, 1.02, ground), (x1 - .005, 1.72, ground + 2.05), door_m),
        K.box('door_glass', (x1 - .040, 1.15, ground + .95), (x1 - .030, 1.58, ground + 1.88), glass_m),
        # Wooden storage shelf against right-back corner
        K.box('shelf', (x1 - .42, y0 + .04, ground), (x1 - .04, y0 + .95, ground + .75), wood_m),
    ]
    return parts


@K.model
def silver_pot(r=.0489, height=.066, wall=.0022, lip=.0512):
    """Small stainless steel toy stockpot (~9.8 cm dia x 6.6 cm tall) with two wire loop handles at +/-x."""
    steel = K.material('cafe_pot_steel', (.60, .60, .59), .22, .92)
    inside = K.material('cafe_pot_steel_in', (.52, .52, .51), .32, .80)
    wire = K.material('cafe_pot_steel_wire', (.72, .72, .71), .16, .95)
    q = r - wall
    rb = r - .0025
    prof = [
        (0, 0), (rb - .006, 0), (rb, .003), (r, .012), (r, height - .004),
        (lip, height - .002), (lip, height), (q + .001, height),
        (q, height - .003), (q, .007), (rb - .006, .003), (0, .003),
    ]
    pot = K.revolve('pot', prof, steel, 72)
    K.paint(pot, inside, lambda c, n: (c.x * n.x + c.y * n.y < -.005 or n.z > .5) and c.z > .002)
    for i, s in enumerate((1, -1)):
        half = .016
        x0 = (r**2 - half**2)**.5 - .001
        path = K.smooth([
            (s * x0, -half, height - .014),
            (s * (x0 + .009), -half - .001, height - .013),
            (s * (x0 + .018), -.008, height - .011),
            (s * (x0 + .018), .008, height - .011),
            (s * (x0 + .009), half + .001, height - .013),
            (s * x0, half, height - .014),
        ], 5)
        pot = K.join(pot, K.sweep(f'ear_{i}', path, K.circle(.0016, 10), wire, (0, 0, 1)))
    pot.name = 'pot'
    return [pot]


@K.model
def steel_silver_lid(r=.0520, dome=.010, handle_h=.023, handle_span=.015, thick=.0032, lip_r=.0440, lip_drop=.0035):
    """Domed stainless steel pot lid (~10.4 cm dia) with arched loop handle along y.

    z = 0 is the flat lower face of the outer rim; an inner centering lip drops to -lip_drop
    so it centers cleanly inside silver_pot (inner radius ~0.0467).
    """
    steel = K.material('cafe_pot_lid_steel', (.66, .66, .65), .18, .94)
    handle_m = K.material('cafe_pot_lid_handle', (.74, .74, .73), .14, .95)
    t = .0018

    def h(q):
        return .0022 + dome * max(0., 1. - (q / (r - .005))**2)

    inner_r = lip_r - .0020
    prof = [
        (0, h(0) - t),
        *((q, h(q) - t) for q in np.linspace(.008, inner_r - .002, 7)),
        (inner_r, -lip_drop), (lip_r, -lip_drop), (lip_r, 0.),
        (r - .001, 0.), (r, .0010), (r, .0024), (r - .003, .0028),
        *((q, h(q)) for q in np.linspace(r - .006, .006, 8)),
        (0, h(0)),
    ]
    lid = K.revolve('lid', prof, steel, 72)
    z0 = h(handle_span) - .001
    path = K.smooth([
        (0, -handle_span, z0),
        (0, -handle_span * .95, z0 + .009),
        (0, -handle_span * .65, handle_h - .003),
        (0, 0., handle_h),
        (0, handle_span * .65, handle_h - .003),
        (0, handle_span * .95, z0 + .009),
        (0, handle_span, z0),
    ], 6)
    # Rectangular rounded strap cross-section: thick along x (pinched by jaws), 4.5 mm along z/path normal
    hw, hh = thick / 2., .0022
    sec = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    lid = K.join(lid, K.sweep('handle', path, sec, handle_m, (1, 0, 0)))
    lid.name = 'lid'
    return [lid]


@K.model
def cafe_red_bowl(r=.085, height=.050, wall=.0042, foot=.046, beans=True):
    """Red plastic bowl (~17 cm dia x 5 cm tall), optionally filled with a fixed dark coffee-bean layer."""
    red = K.material('cafe_pot_bowl_red', (.68, .08, .05), .30)
    bean = K.material('cafe_pot_beans', (.09, .05, .03), .75)
    q = r - wall
    prof = [
        (0, 0), (foot, 0), (foot + .008, .005), (r - .010, .024), (r, height - .005),
        (r, height), (q, height), (q - .008, .024), (foot - .002, .006), (0, .006),
    ]
    bowl = K.revolve('bowl', prof, red, 64)
    parts = [bowl]
    if beans:
        fill_z = height * .52
        fill_r = foot + (q - foot) * .50
        parts.append(K.extrude('beans', K.circle(fill_r, 48), .007, fill_z, bean))
    return parts


@K.model
def ceramic_red_mug(r=.041, height=.090, wall=.0045, rgb=(.68, .08, .06)):
    """Ceramic mug (~8.2 cm dia x 9.0 cm tall) with a D-shaped side handle at +x."""
    mat = K.material('cafe_pot_mug', rgb, .22)
    q = r - wall
    zs_out = list(np.linspace(.008, height - .005, 18))
    zs_in = list(np.linspace(height - .005, .010, 18))
    prof = (
        [(0, 0), (r - .003, 0), (r, .004)]
        + [(r, z) for z in zs_out]
        + [(r, height - .002), (r - .001, height), (q + .001, height), (q, height - .002)]
        + [(q, z) for z in zs_in]
        + [(q - .003, .006), (0, .006)]
    )
    mug = K.revolve('mug', prof, mat, 64)
    path = K.smooth([
        (r - .002, 0, height * .78),
        (r + .018, 0, height * .80),
        (r + .027, 0, height * .55),
        (r + .025, 0, height * .30),
        (r + .015, 0, height * .18),
        (r - .002, 0, height * .20),
    ], 6)
    sec = [(a * .0045, b * .0065) for a, b in K.circle(1., 16)]
    mug = K.join(mug, K.sweep('handle', path, sec, mat, (0, 1, 0)))
    mug.name = 'mug'
    return [mug]


@K.model
def meas_cup(r=.041, height=.082, wall=.0030, beans=True):
    """Frosted translucent measuring cup (~8.2 cm dia x 8.2 cm tall) with handle and dark coffee beans."""
    frost = K.material('cafe_pot_frost', (.76, .77, .76), .35)
    bean = K.material('cafe_pot_meas_beans', (.10, .07, .05), .75)
    q = r - wall
    rb = r - .007
    prof = [
        (0, 0), (rb, 0), (r, height - .002), (r, height), (q, height),
        (rb - wall, .005), (0, .005),
    ]
    cup = K.revolve('cup', prof, frost, 56)
    path = K.smooth([
        (r - .002, 0, height * .88),
        (r + .028, 0, height * .86),
        (r + .032, 0, height * .52),
        (r + .018, 0, height * .24),
    ], 5)
    cup = K.join(cup, K.sweep('handle', path, [(-.003, -.006), (.003, -.006), (.003, .006), (-.003, .006)], frost, (0, 1, 0)))
    cup.name = 'cup'
    parts = [cup]
    if beans:
        parts.append(K.extrude('beans', K.circle(rb - wall - .001, 40), .006, height * .68, bean))
    return parts


@K.model
def cafe_cloth(size=(.28, .20), thick=.008):
    """Folded white dishcloth with two red woven stripes near one end."""
    white = K.material('cafe_pot_cloth_white', (.88, .88, .86), .92)
    stripe = K.material('cafe_pot_cloth_red', (.68, .15, .14), .90)
    lx, ly = size[0] / 2., size[1] / 2.
    cloth = K.box('cloth', (-lx, -ly, 0), (lx, ly, thick), white, .003, 2)
    s1 = K.box('stripe1', (-lx + .040, -ly + .001, thick - .001), (-lx + .050, ly - .001, thick + .0004), stripe)
    s2 = K.box('stripe2', (-lx + .056, -ly + .001, thick - .001), (-lx + .064, ly - .001, thick + .0004), stripe)
    return [cloth, s1, s2]


@K.model
def small_shaker(r=.021, height=.066, rgb=(.60, .61, .62)):
    """Small matte-grey cylindrical seasoning shaker (~4.2 cm dia x 6.6 cm tall)."""
    mat = K.material('small_shaker', rgb, .55)
    prof = [(0, 0), (r - .002, 0), (r, .003), (r, height - .004), (r - .003, height), (0, height)]
    return [K.revolve('shaker', prof, mat, 48)]


@K.model
def cafe_tomato(r=.030):
    """Glossy red-orange plastic toy tomato (~6.0 cm dia)."""
    red = K.material('cafe_pot_tomato_red', (.84, .18, .05), .25)
    green = K.material('cafe_pot_tomato_stem', (.12, .45, .10), .50)
    h = r * 1.68
    pts = [(0, 0)] + [(r * sin(a), h * .5 * (1 - cos(a))) for a in np.linspace(.15, pi - .12, 16)] + [(0, h)]
    body = K.revolve('tomato', pts, red, 48)
    stem = K.extrude('stem', K.circle(.006, 12), h - .002, h + .006, green)
    return [K.join(body, stem)]


@K.model
def brown_box(size=(.24, .18, .17)):
    """Open brown corrugated cardboard box on the far side of the table."""
    card = K.material('cafe_pot_cardboard', (.46, .34, .21), .88)
    lx, ly, h = size[0] / 2., size[1] / 2., size[2]
    t = .005
    return [
        K.box('bottom', (-lx, -ly, 0), (lx, ly, t), card),
        K.box('w1', (-lx, -ly, t), (lx, -ly + t, h), card),
        K.box('w2', (-lx, ly - t, t), (lx, ly, h), card),
        K.box('w3', (-lx, -ly + t, t), (-lx + t, ly - t, h), card),
        K.box('w4', (lx - t, -ly + t, t), (lx, ly - t, h), card),
    ]


@K.model
def cafe_black_pot(r=.1185, height=.098, wall=.0035, beans=True):
    """Black non-stick stockpot (~23.7 cm dia x 9.8 cm tall) with two bakelite side loop handles at +/-x."""
    black = K.material('cafe_pot_pot_black', (.045, .045, .048), .32, .35)
    rim_m = K.material('cafe_pot_pot_rim', (.72, .72, .71), .22, .90)
    handle_m = K.material('cafe_pot_pot_handle', (.03, .03, .032), .45)
    bean_m = K.material('cafe_pot_pot_beans', (.08, .045, .028), .78)
    q = r - wall
    rb = r - .014
    prof = [
        (0, 0), (rb - .01, 0), (rb, .006), (r - .002, .028), (r, height - .004),
        (r + .002, height - .002), (r + .002, height), (q, height),
        (q - .002, .028), (rb - .01, .008), (0, .008),
    ]
    pot = K.revolve('pot', prof, black, 96)
    K.paint(pot, rim_m, lambda c, n: c.z > height - .004)
    for i, s in enumerate((1, -1)):
        # Bakelite side loop handle sticking out ~38 mm
        half = .028
        x0 = (r**2 - half**2)**.5 - .002
        path = K.smooth([
            (s * x0, -half, height - .022),
            (s * (x0 + .018), -half - .004, height - .015),
            (s * (x0 + .038), -.014, height - .006),
            (s * (x0 + .038), .014, height - .006),
            (s * (x0 + .018), half + .004, height - .015),
            (s * x0, half, height - .022),
        ], 6)
        sec = [(a * .007, b * .005) for a, b in K.circle(1., 14)]
        pot = K.join(pot, K.sweep(f'ear_{i}', path, sec, handle_m, (0, 0, 1)))
    if beans:
        fill = K.extrude('beans', K.circle(rb - .005, 48), .009, .032, bean_m)
        pot = K.join(pot, fill)
    pot.name = 'pot'
    return [pot]


@K.model
def cafe_glass_lid(r=.128, dome=.018):
    """Domed glass pot lid (~25.6 cm dia) with steel rim band and round black knob (drawn pale solid)."""
    glass = K.material('cafe_pot_lid_glass', (.74, .77, .76), .12)
    steel = K.material('cafe_pot_lid_band', (.70, .70, .69), .22, .92)
    knob_m = K.material('cafe_pot_lid_knob', (.035, .035, .038), .40)
    a = r - .007

    def h(q):
        return .006 + dome * max(0., 1. - (q / a)**2)

    prof = [
        (0, h(0) - .004), *((q, h(q) - .004) for q in np.linspace(.015, a - .012, 7)),
        (a - .006, 0), (r - .002, 0), (r, .002), (r, .007), (a, .008),
        *((q, h(q)) for q in np.linspace(a - .005, .012, 8)), (0, h(0)),
    ]
    lid = K.revolve('lid', prof, glass, 80)
    K.paint(lid, steel, lambda c, n: (c.x**2 + c.y**2)**.5 > a - .001)
    kz = h(0) - .002
    knob = K.revolve('knob', [
        (0, kz), (.014, kz), (.014, kz + .012), (.024, kz + .018), (.026, kz + .026),
        (.024, kz + .034), (.018, kz + .037), (0, kz + .037),
    ], knob_m, 36)
    lid = K.join(lid, knob)
    lid.name = 'lid'
    return [lid]


@K.model
def cafe_black_spoon(length=.30, thin=False):
    """Black kitchen serving spoon lying flat on the table along +x, `length` over all. thin: its bowl is a thin shell really, so it has a material of its own for the scene's `dense`."""
    black = K.material('cafe_pot_spoon_black', (.05, .05, .055), .38)
    steel = K.material('cafe_pot_spoon_steel', (.72, .72, .71), .22, .90)
    a = length/2                                         # the bowl is the last 10 cm
    handle = K.box('handle', (-a, -.009, .002), (a-.10, .009, .013), black, .004, 2)
    collar = K.box('collar', (.3*length-a-.02, -.010, .0015), (.3*length-a+.02, .010, .0135), steel, .003, 2)
    bowl = K.extrude('bowl',
                     [(a-.10 + .05 * (1 + cos(w)), .032 * sin(w)) for w in np.linspace(0, 2 * pi, 32, endpoint=False)],
                     .001, .016, K.material('cafe_pot_spoon_bowl', (.05, .05, .055), .38) if thin else black, .004, 2)
    return [K.join(K.join(handle, collar), bowl)]


@K.model
def blue_box(length=.205, width=.150, height=.170, open_deg=0., stop_deg=170.):
    """Teal corrugated cardboard box (~20.5 x 15.0 x 17.0 cm) with hinged top lid along -y edge.

    Closed at q = 0 (lid extends from hinge y = -width/2 to y = +width/2); positive q rotates
    around +x so the lid swings up (+z) and back (-y). Origin is at bottom center of box.
    """
    teal = K.material('cafe_pot_box_teal', (.16, .52, .60), .68)
    card = K.material('cafe_pot_box_card', (.52, .39, .24), .88)
    white_edge = K.material('cafe_pot_box_edge', (.88, .88, .86), .75)
    lx, ly, t = length / 2., width / 2., .0045
    bot = K.box('bottom', (-lx, -ly, 0), (lx, ly, t), card)
    checkerboard_front = K.box('checkerboard_front', (-lx, -ly, t), (-lx + t, ly, height), teal)
    checkerboard_back = K.box('checkerboard_back', (lx - t, -ly, t), (lx, ly, height), teal)
    checkerboard_right = K.box('checkerboard_right', (-lx + t, -ly, t), (lx - t, -ly + t, height - .002), teal)
    checkerboard_left = K.box('checkerboard_left', (-lx + t, ly - t, t), (lx - t, ly, height - .002), teal)
    for w, ncheck in ((checkerboard_front, lambda c, n: n.x > .5), (checkerboard_back, lambda c, n: n.x < -.5),
                      (checkerboard_right, lambda c, n: n.y > .5), (checkerboard_left, lambda c, n: n.y < -.5)):
        K.paint(w, card, ncheck)
        K.paint(w, white_edge, lambda c, n: n.z > .5)
    # Hinged lid in local frame around hinge (0, -ly, height + .003), subdivided every 5 mm along perimeter
    lid_t = .0045
    lid_poly = K.subdivide([(-lx + .001, .003), (lx - .001, .003), (lx - .001, width - .002), (-lx + .001, width - .002)], .005)
    lid = K.extrude('lid', lid_poly, 0., lid_t, teal)
    K.paint(lid, card, lambda c, n: n.z < -.5)
    # Short front tuck lip at free edge (y = width - .002) extending slightly down so gripper hooks it cleanly
    lip_poly = K.subdivide([(-lx + .006, width - .005), (lx - .006, width - .005), (lx - .006, width - .001), (-lx + .006, width - .001)], .005)
    lip = K.extrude('lid_lip', lip_poly, -.010, .001, teal)
    lid = K.join(lid, lip)
    lid.name = 'lid'
    joint = K.hinged(lid, (0., -ly, height + .0025), (0., radians(stop_deg)), radians(open_deg), axis=(1., 0., 0.))
    return [bot, checkerboard_front, checkerboard_back, checkerboard_right, checkerboard_left, lid], {'lid': joint}


@K.model
def cafe_white_tray(size=(.60, .44), rim=.022, thick=.006):
    """Rectangular white plastic cafeteria serving tray with raised perimeter rim."""
    white = K.material('cafe_pot_tray_white', (.87, .87, .86), .30)
    lx, ly, rw = size[0] / 2., size[1] / 2., .012
    floor = K.box('floor', (-lx, -ly, 0), (lx, ly, thick), white, .002, 1)
    r1 = K.box('rim_l', (-lx, ly - rw, thick), (lx, ly, rim), white, .003, 2)
    r2 = K.box('rim_r', (-lx, -ly, thick), (lx, -ly + rw, rim), white, .003, 2)
    r3 = K.box('rim_f', (-lx, -ly + rw, thick), (-lx + rw, ly - rw, rim), white, .003, 2)
    r4 = K.box('rim_b', (lx - rw, -ly + rw, thick), (lx, ly - rw, rim), white, .003, 2)
    return [floor, r1, r2, r3, r4]


@K.model
def cafe_white_mug(r=.0388, height=.096, wall=.0045):
    """White ceramic Mila coffee mug (~7.8 cm dia x 9.6 cm tall) with side D-handle at +x."""
    mat = K.material('cafe_pot_mug_white', (.86, .86, .85), .18)
    q = r - wall
    zs_out = list(np.linspace(.008, height - .005, 19))
    zs_in = list(np.linspace(height - .005, .012, 19))
    prof = (
        [(0, 0), (r - .002, 0), (r, .004)]
        + [(r, z) for z in zs_out]
        + [(r, height - .002), (r - .001, height), (q + .001, height), (q, height - .002)]
        + [(q, z) for z in zs_in]
        + [(q - .003, .006), (0, .006)]
    )
    mug = K.revolve('mug', prof, mat, 64)
    path = K.smooth([
        (r - .002, 0, height * .80),
        (r + .018, 0, height * .82),
        (r + .028, 0, height * .54),
        (r + .026, 0, height * .28),
        (r + .015, 0, height * .16),
        (r - .002, 0, height * .18),
    ], 6)
    sec = [(a * .0045, b * .0065) for a, b in K.circle(1., 16)]
    mug = K.join(mug, K.sweep('handle', path, sec, mat, (0, 1, 0)))
    mug.name = 'mug'
    return [mug]


@K.model
def cafe_red_plate(r=.112, height=.018):
    """Glossy red plastic round dinner plate (~22.4 cm dia)."""
    red = K.material('cafe_pot_plate_red', (.70, .08, .05), .22)
    prof = [
        (0, 0), (.072, 0), (.084, .004), (r - .006, height - .003), (r, height - .001),
        (r, height), (r - .008, height), (.082, .007), (.070, .004), (0, .004),
    ]
    return [K.revolve('plate', prof, red, 64)]


@K.model
def button_board(size=(.195, .155, .024)):
    """Wooden Montessori switchboard with colorful buttons (fixed prop on Room B table)."""
    wood = K.material('cafe_pot_board_wood', (.76, .66, .48), .60)
    red = K.material('cafe_pot_btn_red', (.78, .12, .08), .35)
    green = K.material('cafe_pot_btn_green', (.12, .52, .22), .35)
    blue = K.material('cafe_pot_btn_blue', (.12, .26, .62), .35)
    dark = K.material('cafe_pot_btn_dark', (.08, .08, .09), .45)
    lx, ly, h = size[0] / 2., size[1] / 2., size[2]
    return [
        K.box('board', (-lx, -ly, 0), (lx, ly, h), wood, .004, 2),
        K.move(K.extrude('b1', K.circle(.016, 20), 0, .012, red), (0, 0, h)),
        K.move(K.extrude('b2', K.circle(.012, 20), 0, .010, green), (-.045, .030, h)),
        K.move(K.extrude('b3', K.circle(.012, 20), 0, .010, blue), (.045, .028, h)),
        K.move(K.extrude('b4', K.circle(.014, 20), 0, .014, dark), (.035, -.035, h)),
    ]
