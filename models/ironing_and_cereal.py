"""(DROID TRI: ironing board, round lounge table, microwave corner)."""
from math import cos, pi, sin
import numpy as np

from models import kit as K
from models.lab_tableware import cut_up

model = K.model


def _revolve_dense(name, prof, mat, seg=32, step=.005):
    """Subdivide every segment of a revolve profile to <= step so jaws never sink into tall smooth walls."""
    out = [prof[0]]
    for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
        n = max(1, int(np.ceil(np.hypot(r1 - r0, z1 - z0) / step)))
        for k in range(1, n + 1):
            t = k / n
            out.append((r0 + (r1 - r0) * t, z0 + (z1 - z0) * t))
    return K.revolve(name, out, mat, seg)


def _loft_box_dense(name, lo, hi, mat, rad=.004, step=.005):
    """Axis-aligned rounded box with vertex rings every <= step along z and <= step around perimeter."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    ring = K.subdivide(K.rounded_rect((x0, y0), (x1, y1), rad, 4), step)
    nz = max(2, int(np.ceil((z1 - z0) / step)))
    zs = np.linspace(z0, z1, nz + 1)
    loops = []
    for i, z in enumerate(zs):
        e = min(rad * .5, .0015) if (i == 0 or i == nz) else 0.
        if e > 0:
            r2 = K.subdivide(K.rounded_rect((x0 + e, y0 + e), (x1 - e, y1 - e), max(.001, rad - e), 4), step)
            if len(r2) != len(ring):
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                sx, sy = (x1 - x0 - 2 * e) / (x1 - x0), (y1 - y0 - 2 * e) / (y1 - y0)
                r2 = [(cx + (x - cx) * sx, cy + (y - cy) * sy) for x, y in ring]
            loops.append([(x, y, float(z)) for x, y in r2])
        else:
            loops.append([(x, y, float(z)) for x, y in ring])
    return K.loft(name, loops, mat)


# ---------------------------------------------------------------------------
# Room 2: Blue bedroom ironing board + green/white trigger spray bottle
# ---------------------------------------------------------------------------

@model
def green_spray_bottle(head_w=.0183, body_d=.066, height=.248):
    """Green-and-white plastic trigger spray bottle (Meyer's style). Origin at center-bottom.
    Nozzle head width = head_w (18.3 mm) for in-place turn; neck/collar = 37.9 mm for upright lift.
    Every gripped surface has <= 5 mm vertex spacing; label painted on body (zero extra shell)."""
    white = K.material('cereal_spray_white', (.91, .91, .89), .30)
    green = K.material('cereal_spray_green', (.58, .73, .42), .36)
    black = K.material('cereal_spray_black', (.09, .09, .10), .35)
    r = body_d / 2
    body = _revolve_dense('bottle_body', [
        (0, 0), (r - .003, 0), (r, .004), (r, .018), (r, .112), (r, .118),
        (r * .88, .135), (.020, .155), (.017, .172), (0, .172),
    ], white, 32, .005)
    K.paint(body, green, lambda c, n: .018 < c[2] < .112 and abs(n[2]) < .4)
    # Black threaded collar (~39 mm OD for 37.9–40.3 mm grasp in spray_upright)
    collar = _revolve_dense('collar', [
        (0, .170), (.0195, .170), (.0195, .196), (.015, .202), (0, .202),
    ], black, 32, .004)
    # Trigger spray head: width = head_w (18.3 mm along y), length 68 mm along x (+x nozzle tip, -x back)
    hw = head_w / 2
    head = _loft_box_dense('nozzle_head', (-.026, -hw, .200), (.042, hw, height), black, .003, .0045)
    trigger = _loft_box_dense('trigger', (.018, -.0055, .174), (.038, .0055, .206), black, .002, .005)
    return [body, collar, head, trigger]


@model
def ironing_room(board_z=.074, props=True):
    """Bedroom corner with blue padded ironing board (surface at z=board_z), potholder, spoon, glass, bed, nightstand, lamp, walls, and ceiling lights."""
    blue = K.material('cereal_board_blue', (.14, .26, .48), .78)
    beige = K.material('cereal_wall_beige', (.72, .69, .62), .85)
    floor_m = K.material('cereal_floor_carpet', (.58, .54, .47), .90)
    wood = K.material('cereal_nightstand', (.42, .26, .14), .50)
    pad = K.material('cereal_potholder', (.68, .62, .52), .88)
    steel = K.material('cereal_spoon', (.75, .77, .79), .22, .90)
    glass = K.material('cereal_glass', (.82, .88, .90), .08)
    bed_m = K.material('cereal_bed', (.28, .32, .40), .90)
    lamp_m = K.material('cereal_lamp', (.86, .82, .72), .65)
    dark = K.material('cereal_leg', (.15, .15, .16), .40, .60)
    light_m = K.material('cereal_room_light', (1., .98, .94), .5, emit=14.)

    cx = .38
    outline = [
        (cx - .07, -.62), (cx + .07, -.62),
        (cx + .13, -.42), (cx + .16, -.15), (cx + .17, .55),
        (cx - .17, .55), (cx - .16, -.15), (cx - .13, -.42),
    ]
    board = K.extrude('ironing_board', K.subdivide(K.smooth([(x, y, 0) for x, y in outline], 3, True), .04), board_z - .032, board_z, blue, .008, 2)
    leg1 = K.box('board_leg1', (cx - .02, -.25, -.75), (cx + .02, -.21, board_z - .03), dark)
    leg2 = K.box('board_leg2', (cx - .02, .25, -.75), (cx + .02, .29, board_z - .03), dark)

    z_fl = -.78
    struct = [
        board, leg1, leg2,
        K.box('floor', (-1.5, -2.0, z_fl - .04), (2.5, 2.2, z_fl), floor_m),
        K.box('ceiling', (-1.5, -2.0, 1.80), (2.5, 2.2, 1.86), beige),
        K.box('wall_x', (1.85, -2.0, z_fl), (1.95, 2.2, 1.8), beige),
        K.box('wall_y1', (-1.5, 1.85, z_fl), (1.95, 1.95, 1.8), beige),
        K.box('wall_y0', (-1.5, -2.0, z_fl), (1.95, -1.90, 1.8), beige),
        K.box('wall_x0', (-1.5, -2.0, z_fl), (-1.40, 2.2, 1.8), beige),
        K.box('bed', (.95, -1.45, z_fl), (1.82, .55, -.18), bed_m, .04, 2),
        K.box('nightstand', (1.15, .65, z_fl), (1.75, 1.25, -.12), wood, .01, 2),
    ]
    small = [
        K.box('light_0', (.05, -.45, 1.76), (.75, .45, 1.795), light_m),
        K.box('light_1', (.85, -.45, 1.76), (1.45, .45, 1.795), light_m),
        K.move(K.revolve('lamp_base', [(0, 0), (.065, 0), (.045, .18), (.02, .22), (0, .22)], dark, 20), (1.42, .95, -.12)),
        K.move(K.revolve('lamp_shade', [(.13, .20), (.15, .20), (.09, .44), (.07, .44)], lamp_m, 24), (1.42, .95, -.12)),
    ]
    if props:
        small.append(K.box('potholder', (.29, .05, board_z + .001), (.45, .23, board_z + .009), pad, .003, 1))
        small.append(K.box('spoon_handle', (.25, -.40, board_z + .001), (.275, -.30, board_z + .005), steel, .001, 1))
        small.append(K.move(K.revolve('spoon_bowl', [(0, 0), (.016, 0), (.018, .005), (0, .005)], steel, 16), (.262, -.285, board_z + .001)))
        small.append(K.move(K.revolve('glass', [(0, 0), (.034, 0), (.042, .055), (.036, .105), (.032, .105), (.037, .055), (.029, .008), (0, .008)], glass, 24), (.38, -.47, board_z + .001)))
    return cut_up(struct) + small


# ---------------------------------------------------------------------------
# Room 1: Round dark walnut lounge table + spice jar + blue scoop + bowl + box
# ---------------------------------------------------------------------------

@model
def square_spice_jar(w=.0445, h=.120):
    """Square glass spice bottle with round brown screw cap, width = 44.5 mm (matches 44.9 mm recorded grip), height = 120 mm.
    Origin at center-bottom when standing upright; label painted on body (zero extra shell)."""
    glass = K.material('cereal_spice_body', (.74, .71, .60), .28)
    cap_m = K.material('cereal_spice_cap', (.36, .18, .10), .35)
    label_m = K.material('cereal_spice_label', (.88, .85, .74), .55)
    hw = w / 2
    body = _loft_box_dense('spice_body', (-hw, -hw, 0.), (hw, hw, h - .030), glass, .005, .0045)
    K.paint(body, label_m, lambda c, n: .018 < c[2] < h - .038 and abs(n[2]) < .4)
    # Narrow rounded screw cap (44.5 mm OD at crown) matching real lid so jar pivots under gravity when lifted by cap
    cap = _revolve_dense('spice_cap', [
        (0, h - .026), (.017, h - .026), (.0205, h - .020), (.0222, h - .015),
        (.0222, h - .007), (.0195, h - .002), (.016, h), (0, h),
    ], cap_m, 32, .0035)
    return [body, cap]


@model
def ironing_blue_scoop(cup_r=.030, cup_h=.040, handle_l=.082, handle_w=.0115, handle_t=.0055):
    """Cyan-blue plastic measuring scoop with flat handle extending along +x.
    Origin at center-bottom of the cup (resting upright on z=0); rim thickness 5.2 mm, handle width 11.5 mm."""
    cyan = K.material('cereal_scoop_cyan', (.20, .70, .78), .28)
    grey = K.material('cereal_scoop_grey', (.24, .26, .28), .45)
    cup = _revolve_dense('scoop_cup', [
        (0, 0), (cup_r * .78, 0), (cup_r * .95, .012), (cup_r, cup_h),
        (cup_r - .0052, cup_h), (cup_r * .88 - .0050, .014), (cup_r * .72, .005), (0, .005),
    ], cyan, 32, .0045)
    handle = _loft_box_dense('scoop_handle', (cup_r - .004, -handle_w / 2, cup_h - handle_t), (cup_r + handle_l, handle_w / 2, cup_h), cyan, .002, .0045)
    K.paint(handle, grey, lambda c, n: c[0] > cup_r + .010 and abs(c[1]) < handle_w * .45 and abs(n[2]) > .5)
    return [cup, handle]


@model
def yellow_cereal_bowl(r_top=.090, r_bot=.056, h=.064, fill_z=.031):
    """Yellow plastic bowl containing a flat-topped rigid colorful-speckled cereal bed up to fill_z."""
    yellow = K.material('cereal_bowl_yellow', (.82, .76, .16), .30)
    mound = K.material('cereal_cereal', (.56, .34, .42), .75)
    bowl = _revolve_dense('yellow_bowl', [
        (0, 0), (r_bot, 0), (r_top, h), (r_top - .004, h), (r_bot - .003, .005), (0, .005),
    ], yellow, 36, .008)
    r_fill = r_bot + (r_top - r_bot) * (fill_z / h) - .004
    heap = _revolve_dense('cereal_heap', [
        (0, .006), (r_bot - .004, .006), (r_fill, fill_z), (0, fill_z),
    ], mound, 28, .010)
    return [bowl, heap]


@model
def wood_box(lx=.152, ly=.152, h=.058, wall=.009):
    """Open pale birch Melissa & Doug style wooden box with two fixed toy blocks tucked against one wall."""
    wood = K.material('cereal_box_wood', (.82, .74, .58), .52)
    red = K.material('cereal_block_red', (.84, .22, .12), .40)
    green = K.material('cereal_block_green', (.12, .54, .24), .40)
    hx, hy = lx / 2, ly / 2
    box = K.box('wood_box', (-hx, -hy, 0.), (hx, hy, h), wood, .002, 1)
    K.cut(box, K.box('hollow', (-hx + wall, -hy + wall, .008), (hx - wall, hy - wall, h + .02), wood))
    b_red = K.box('block_red', (-hx + wall + .006, hy - wall - .036, .008), (-hx + wall + .064, hy - wall - .006, .036), red, .002, 1)
    b_grn = K.move(K.revolve('block_green', [(0, 0), (.014, 0), (.014, .054), (0, .054)], green, 18), (.022, hy - wall - .022, .022), (0, 90, 0))
    return [box, b_red, b_grn]


@model
def round_lounge_room(cx=.62, cy=.00, r=.39, top_z=.110, extras=()):
    """Round dark-walnut lounge café table (top at z=top_z) with black pedestal, booth seats, window sill, and walls."""
    walnut = K.material('cereal_walnut', (.30, .20, .13), .38)
    black = K.material('cereal_metal_black', (.10, .10, .11), .40, .50)
    booth = K.material('cereal_booth_grey', (.24, .25, .27), .78)
    wall = K.material('cereal_lounge_wall', (.86, .85, .82), .82)
    floor_m = K.material('cereal_lounge_floor', (.12, .12, .13), .85)
    sky = K.material('cereal_window_light', (.92, .94, .96), .30)
    cyan = K.material('cereal_blue_bowl', (.18, .52, .68), .30)
    cup_m = K.material('cereal_paper_cup', (.84, .82, .75), .65)
    plate_m = K.material('cereal_paper_plate', (.88, .88, .86), .60)

    ring = K.subdivide([(cx + r * cos(2 * pi * k / 48), cy + r * sin(2 * pi * k / 48)) for k in range(48)], .04)
    top = K.extrude('table_top', ring, top_z - .026, top_z, walnut, .003, 2)
    z_fl = -.78
    stem = K.move(K.revolve('table_leg', [(0, z_fl), (.035, z_fl), (.035, top_z - .026), (0, top_z - .026)], black, 20), (cx, cy, 0.))
    light_m = K.material('cereal_lounge_light', (1., .98, .95), .5, emit=14.)
    struct = [
        top, stem,
        K.box('floor', (-1.5, -1.8, z_fl - .04), (2.2, 1.8, z_fl), floor_m),
        K.box('ceiling', (-1.5, -1.8, 1.80), (2.2, 1.8, 1.86), wall),
        K.box('booth_l', (.35, .45, z_fl), (1.05, 1.15, .22), booth, .03, 2),
        K.box('booth_r', (.35, -1.15, z_fl), (1.05, -.45, .22), booth, .03, 2),
        K.box('wall_far', (1.20, -1.8, z_fl), (1.30, 1.8, 1.8), wall),
        K.box('wall_y1', (-1.5, 1.65, z_fl), (1.30, 1.75, 1.8), wall),
        K.box('wall_y0', (-1.5, -1.75, z_fl), (1.30, -1.65, 1.8), wall),
        K.box('wall_x0', (-1.5, -1.75, z_fl), (-1.40, 1.75, 1.8), wall),
    ]
    small = [
        K.box('window', (1.185, -.9, .25), (1.196, 1.2, 1.35), sky),
        K.box('light_0', (.15, -.45, 1.76), (.85, .45, 1.795), light_m),
        K.box('light_1', (.85, -.45, 1.76), (1.15, .45, 1.795), light_m),
    ]
    for kind, x, y in extras:
        if kind == 'blue_bowl':
            small.append(K.move(K.revolve('blue_bowl', [(0, 0), (.052, 0), (.084, .070), (.080, .070), (.049, .005), (0, .005)], cyan, 28), (x, y, top_z + .001)))
        elif kind == 'cup':
            small.append(K.move(K.revolve('paper_cup', [(0, 0), (.028, 0), (.040, .110), (.038, .110), (.026, .004), (0, .004)], cup_m, 24), (x, y, top_z + .001)))
        elif kind == 'plate':
            small.append(K.move(K.revolve('paper_plate', [(0, 0), (.055, 0), (.072, .018), (.069, .018), (.053, .003), (0, .003)], plate_m, 28), (x, y, top_z + .001)))
        elif kind == 'napkin':
            small.append(K.box('napkin', (x - .06, y - .06, top_z + .001), (x + .06, y + .06, top_z + .005), plate_m))
    return cut_up(struct) + small


# ---------------------------------------------------------------------------
# Room 3: White corner table + white microwave + blue cleaner bottle
# ---------------------------------------------------------------------------

@model
def blue_bottle(d=.0545, h=.195):
    """Cylindrical blue-labeled cleaner bottle (diameter 54.5 mm matching recorded grip, height 195 mm).
    Origin at center-bottom when standing upright; <= 5 mm rings along full body; label painted on body."""
    white = K.material('cereal_bot_white', (.90, .91, .90), .28)
    teal = K.material('cereal_bot_teal', (.22, .52, .62), .36)
    black = K.material('cereal_bot_cap', (.10, .10, .11), .35)
    r = d / 2
    body = _revolve_dense('bottle', [
        (0, 0), (r - .004, 0), (r, .005), (r, .032), (r, h - .038), (r, h - .030),
        (r * .85, h - .020), (.014, h - .016), (.014, h - .014), (0, h - .014),
    ], white, 32, .0045)
    K.paint(body, teal, lambda c, n: .032 < c[2] < h - .038 and abs(n[2]) < .4)
    cap = _revolve_dense('bottle_cap', [
        (0, h - .016), (.011, h - .016), (.010, h), (0, h),
    ], black, 20, .004)
    return [body, cap]


@model
def microwave_room(mw_at=(.688, .098), mw_yaw=-105.2, mw_top=.292, table_z=-.045):
    """White kitchen corner table + white Whirlpool countertop microwave (top at mw_top, table at table_z) + walls + lights."""
    white = K.material('cereal_mw_white', (.91, .91, .89), .28)
    glass = K.material('cereal_mw_glass', (.24, .26, .28), .15)
    dark = K.material('cereal_mw_dark', (.14, .15, .16), .35)
    table_m = K.material('cereal_table_white', (.92, .92, .91), .35)
    wall = K.material('cereal_kitchen_wall', (.78, .77, .72), .85)
    floor_m = K.material('cereal_kitchen_floor', (.42, .40, .37), .80)
    light_m = K.material('cereal_mw_light', (1., .98, .94), .5, emit=14.)

    mw_w, mw_d = .485, .355
    mw = K.move(K.box('microwave', (-mw_w / 2, -mw_d / 2, table_z), (mw_w / 2, mw_d / 2, mw_top), white, .006, 2), (mw_at[0], mw_at[1], 0.), (0, 0, mw_yaw))
    win = K.move(K.box('mw_window', (-mw_w / 2 + .04, -mw_d / 2 - .005, table_z + .045), (.085, -mw_d / 2 - .001, mw_top - .045), glass), (mw_at[0], mw_at[1], 0.), (0, 0, mw_yaw))
    disp = K.move(K.box('mw_display', (.115, -mw_d / 2 - .005, mw_top - .095), (.215, -mw_d / 2 - .001, mw_top - .045), dark), (mw_at[0], mw_at[1], 0.), (0, 0, mw_yaw))

    tbl = K.box('table', (.15, -.65, table_z - .035), (1.15, .75, table_z), table_m, .004, 2)
    towel = K.move(K.revolve('paper_towel', [(0, 0), (.058, 0), (.058, .28), (0, .28)], white, 24), (.50, -.23, table_z + .001))

    z_fl = -.78
    struct = [
        mw, tbl,
        K.box('floor', (-1.5, -1.8, z_fl - .04), (2.2, 1.8, z_fl), floor_m),
        K.box('ceiling', (-1.5, -1.8, 1.80), (2.2, 1.8, 1.86), wall),
        K.box('wall_x', (1.25, -1.8, z_fl), (1.35, 1.8, 1.8), wall),
        K.box('wall_y1', (-1.5, 1.15, z_fl), (1.35, 1.25, 1.8), wall),
        K.box('wall_y0', (-1.5, -1.75, z_fl), (1.35, -1.65, 1.8), wall),
        K.box('wall_x0', (-1.5, -1.75, z_fl), (-1.40, 1.25, 1.8), wall),
    ]
    small = [
        win, disp, towel,
        K.box('light_0', (.05, -.45, 1.76), (.75, .45, 1.795), light_m),
        K.box('light_1', (.75, -.45, 1.76), (1.20, .45, 1.795), light_m),
    ]
    return cut_up(struct) + small


@model
def ironing_black_bowl(r_top=.092, r_bot=.062, h=.050, rim=.0060):
    """Black plastic bowl with 6.0 mm rim wall (matches 6.1 mm recorded grip) and silver popcorn foil pouch inside.
    Origin at center-bottom when sitting upright; <= 5 mm rings along the rim for clean pinching."""
    black = K.material('cereal_bowl_black', (.09, .09, .10), .32)
    foil = K.material('cereal_foil_bag', (.62, .64, .66), .30, .65)
    bowl = _revolve_dense('black_bowl', [
        (0, 0), (r_bot, 0), (r_top, h), (r_top - rim, h), (r_bot - rim * .8, .006), (0, .006),
    ], black, 40, .0045)
    # Rigid folded foil pouch nestled below the rim inside the bowl
    pouch = K.box('foil_pouch', (-.048, -.038, .007), (.042, .034, .036), foil, .006, 2)
    return [bowl, pouch]


@model
def open_microwave_room(mw_at=(.90, .24), mw_yaw=-105.2, mw_top=.294, table_z=-.045, door_deg=100.):
    """White kitchen corner table + open-door hollow white Whirlpool countertop microwave + blue bottle + walls + lights.
    Microwave local frame: center at (0,0), width along x (-0.242..+0.242), depth along y (-0.178..+0.178), front at -y.
    Door hinged on left (-x, -y) and fixed wide open by door_deg so the hollow cavity (turntable at z=table_z+0.085) is open."""
    white = K.material('cereal_mw_white', (.91, .91, .89), .28)
    inner = K.material('cereal_mw_inner', (.86, .87, .86), .38)
    glass = K.material('cereal_mw_glass', (.76, .80, .82), .18)
    dark = K.material('cereal_mw_dark', (.14, .15, .16), .35)
    table_m = K.material('cereal_table_white', (.92, .92, .91), .35)
    wall = K.material('cereal_kitchen_wall', (.78, .77, .72), .85)
    floor_m = K.material('cereal_kitchen_floor', (.42, .40, .37), .80)
    light_m = K.material('cereal_mw_light', (1., .98, .94), .5, emit=14.)
    teal = K.material('cereal_bot_teal', (.22, .52, .62), .36)

    mw_w, mw_d = .485, .355
    hx, hy = mw_w / 2, mw_d / 2
    cav_z0 = table_z + .075   # cavity floor ~0.030 m (turntable at 0.038 m)
    cav_z1 = mw_top - .034    # cavity ceiling ~0.260 m
    cav_x0, cav_x1 = -hx + .022, .150  # matches real narrow (~9.2 cm) Whirlpool keypad in crop_1353.png
    # Build hollow shell as 5 clean boxes (top, bottom, back, left wall, right keypad block)
    shell = [
        K.box('mw_top', (-hx, -hy, cav_z1), (hx, hy, mw_top), white, .003, 1),
        K.box('mw_bot', (-hx, -hy, table_z), (hx, hy, cav_z0), white, .003, 1),
        K.box('mw_back', (-hx, hy - .035, cav_z0), (hx, hy, cav_z1), inner),
        K.box('mw_left', (-hx, -hy, cav_z0), (cav_x0, hy - .035, cav_z1), inner),
        K.box('mw_right', (cav_x1, -hy, cav_z0), (hx, hy - .035, cav_z1), white),
    ]
    # Turntable plate inside cavity (+1 mm to avoid z-fighting with cavity floor)
    tt = K.move(K.revolve('turntable', [(0, 0), (.115, 0), (.115, .007), (0, .007)], glass, 28), ((cav_x0 + cav_x1) / 2, .01, cav_z0 + .001))
    # Open door hinged at (-hx, -hy) swung open by -door_deg (outward toward -y/-x)
    dw = cav_x1 - (-hx)
    door_panel = K.box('mw_door', (0., -.024, table_z + .010), (dw, 0., mw_top - .008), white, .004, 1)
    door_panel = K.move(door_panel, (-hx, -hy, 0.), (0, 0, -door_deg))
    disp = K.box('mw_display', (cav_x1 + .014, -hy - .004, mw_top - .095), (hx - .014, -hy - .0005, mw_top - .040), dark)
    # Upright blue cleaner bottle prop + tape roll on top of microwave (matches crop_1353.png)
    bot_prop = K.move(K.revolve('bottle_prop', [(0, 0), (.027, 0), (.027, .175), (.011, .185), (.011, .195), (0, .195)], teal, 20), (-.06, .09, mw_top + .001))
    tape = K.move(K.revolve('tape_roll', [(.038, 0), (.058, 0), (.058, .048), (.038, .048)], dark, 24), (.18, -.06, mw_top + .001))

    mw_struct = [K.move(o, (mw_at[0], mw_at[1], 0.), (0, 0, mw_yaw)) for o in shell + [door_panel]]
    mw_small = [K.move(o, (mw_at[0], mw_at[1], 0.), (0, 0, mw_yaw)) for o in [tt, disp, bot_prop, tape]]

    tbl = K.box('table', (.15, -.65, table_z - .035), (1.35, .85, table_z), table_m, .004, 2)
    z_fl = -.78
    struct = mw_struct + [
        tbl,
        K.box('floor', (-1.5, -1.8, z_fl - .04), (2.4, 1.8, z_fl), floor_m),
        K.box('ceiling', (-1.5, -1.8, 1.80), (2.4, 1.8, 1.86), wall),
        K.box('wall_x', (1.45, -1.8, z_fl), (1.55, 1.8, 1.8), wall),
        K.box('wall_y1', (-1.5, 1.25, z_fl), (1.55, 1.35, 1.8), wall),
        K.box('wall_y0', (-1.5, -1.75, z_fl), (1.55, -1.65, 1.8), wall),
        K.box('wall_x0', (-1.5, -1.75, z_fl), (-1.40, 1.35, 1.8), wall),
    ]
    small = mw_small + [
        K.box('light_0', (.05, -.45, 1.76), (.75, .45, 1.795), light_m),
        K.box('light_1', (.75, -.45, 1.76), (1.35, .45, 1.795), light_m),
    ]
    return cut_up(struct) + small
