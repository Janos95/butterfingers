"""(iliad-workshop: bathroom 5e938e3b, tables 7ae1bcff & sbd7d2c6)."""
from math import cos, pi, sin

from models import kit as K


def _dense_box(name, lo, hi, mat, step=.0045, bevel=.001, seg=1, faces=('x', 'y')):
    """Box with subdivided faces along the gripped axes so Robotiq pads always find vertices."""
    import bmesh
    o = K.box(name, lo, hi, mat, bevel, seg)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    dx, dy, dz = hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]
    # Subdivide long edges on the requested faces/dimensions
    for _ in range(4):
        edges = []
        for e in bm.edges:
            v = e.verts[1].co - e.verts[0].co
            if v.length > step * 1.35:
                edges.append(e)
        if not edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()
    return o


@K.model
def blue_toothbrush(length=.186, grip_w=.0126, handle_r=.0056):
    """Blue-and-white adult toothbrush standing along +z (z=0 handle butt, z=length head tip).
    Dense ~4.5 mm rings on the upper neck and head where the Robotiq jaws pinch (width 12.6 mm)."""
    white = K.material('dental_tb_white', (.92, .93, .94), .30)
    blue = K.material('dental_tb_blue', (.10, .28, .72), .34)
    bristle = K.material('dental_tb_bristle', (.22, .48, .88), .60)
    # Cross-sections (z, rx, ry, x_off): handle tapers to neck then widens to oval head (width=grip_w)
    hw = grip_w / 2.0
    rows = [
        (0.000, .0030, .0025, 0.0),
        (0.004, .0048, .0042, 0.0),
        (0.025, .0058, .0048, 0.0),
        (0.055, .0062, .0052, 0.0),
        (0.085, .0056, .0048, 0.0),
        (0.105, .0046, .0042, 0.0),
    ]
    # Dense 4.5 mm rings from z=0.110 to 0.184 (upper neck + head where jaws grip)
    z = 0.110
    while z <= length - 0.003:
        if z < 0.145:
            # Neck widening gently toward head
            t = (z - 0.110) / 0.035
            rx = .0045 + .0016 * t
            ry = .0040 + .0020 * t
        else:
            # Oval head + rigid bristle block: width = grip_w (12.6 mm) across both axes
            t = (z - 0.145) / max(length - 0.148, 1e-3)
            s = max(0.35, (1.0 - max(0.0, 2.0 * t - 1.0) ** 2) ** 0.5) if t > 0.65 else 1.0
            rx = hw * s
            ry = hw * 0.96 * s
        rows.append((z, rx, ry, 0.0))
        z += 0.0045
    rows.append((length, .0020, .0018, 0.0))
    n = 24
    loops = [[(xo + rx * cos(2 * pi * k / n), ry * sin(2 * pi * k / n), zz) for k in range(n)] for zz, rx, ry, xo in rows]
    body = K.loft('toothbrush', loops, white)
    K.paint(body, blue, lambda c, nrm: c.z < .098)
    K.paint(body, bristle, lambda c, nrm: c.z > .152 and c.y > 0.0)
    return [body]


@K.model
def small_floss_box(sx=.042, sy=.052, sz=.022):
    """Small bright-blue dental floss dispenser resting on z=0."""
    blue = K.material('dental_floss_blue', (.08, .28, .78), .28)
    white = K.material('dental_floss_lbl', (.90, .91, .92), .45)
    box = K.box('floss', (-sx / 2, -sy / 2, 0.), (sx / 2, sy / 2, sz), blue, .003, 2)
    K.paint(box, white, lambda c, nrm: c.z > sz - .002 and abs(c.x) < sx * .3 and abs(c.y) < sy * .3)
    return [box]


@K.model
def toothbrush_tan_table(x0=.22, x1=.95, y0=-.55, y1=.65, ground=-.72, mat_y=-.08):
    """Warm tan/mustard wood table (sbd7d2c6) with white paper mat on the back-left, dark grey room & overhead lamps."""
    tan = K.material('dental_tan_wood', (.62, .50, .28), .48)
    paper = K.material('dental_white_mat', (.88, .88, .87), .78)
    leg_m = K.material('dental_leg', (.14, .14, .15), .45, .5)
    floor_m = K.material('dental_floor', (.20, .21, .23), .85)
    dark_wall = K.material('dental_dark_wall', (.18, .18, .19), .85)
    wall = K.material('dental_room_wall', (.74, .74, .72), .85)
    top = K.box('top', (x0, y0, -.032), (x1, y1, 0.), tan, .002, 1)
    # Paint the white paper mat flat on the tabletop (zero thickness, no false overlap!)
    K.paint(top, paper, lambda c, nrm: nrm.z > .5 and c.y < mat_y)
    parts = [top]
    for i, (lx, ly) in enumerate(((x0 + .06, y0 + .06), (x1 - .06, y0 + .06), (x0 + .06, y1 - .06), (x1 - .06, y1 - .06))):
        parts.append(K.box(f'leg_{i}', (lx - .022, ly - .022, ground), (lx + .022, ly + .022, -.0325), leg_m))
    parts += [
        K.box('floor', (-1.8, -1.8, ground - .05), (2.2, 2.2, ground), floor_m),
        K.box('wall_b', (1.55, -1.8, ground), (1.65, 2.2, 1.7), wall),
        K.box('wall_f', (-1.75, -1.8, ground), (-1.65, 2.2, 1.7), wall),
        K.box('wall_l', (-1.8, 1.35, ground), (1.65, 1.45, 1.7), dark_wall),
        K.box('wall_r', (-1.8, -1.75, ground), (1.65, -1.65, 1.7), wall),
        K.box('ceiling', (-1.8, -1.8, 1.70), (2.2, 2.2, 1.75), wall),
    ]
    lamp = K.material('dental_lamp', (1., .98, .94), .5, emit=16.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((
        ((-.10, -.40, 1.65), (.40, .10, 1.698)),
        ((.50, -.40, 1.65), (1.00, .10, 1.698)),
        ((-.10, .30, 1.65), (.40, .80, 1.698)),
        ((.50, .30, 1.65), (1.00, .80, 1.698)),
    ))]
    return parts


@K.model
def toothbrush_black_cup(r=.0425, height=.098, wall=.0055, reach=.032, strap=.013, thick=.007):
    """Matte-black ceramic mug standing on z=0 with dense ~4.5 mm rim rings for clean rim grasp."""
    black = K.material('dental_matte_black', (.055, .055, .058), .45)
    # Outer wall with dense rings in upper 40 mm, inner wall with dense rings in upper 40 mm
    prof = [(0., .0012), (r - .008, .0012), (r - .006, 0.), (r - .002, .002), (r, .007)]
    for k in range(1, 6):
        prof.append((r, .007 + (.052 - .007) * k / 5))
    # Dense 4.5 mm rings from z=0.055 to height
    z = .056
    while z < height - .002:
        prof.append((r, z))
        z += .0045
    prof += [(r, height - .0012), (r - .0012, height), (r - wall + .0012, height), (r - wall, height - .0012)]
    z = height - .0055
    while z > .055:
        prof.append((r - wall, z))
        z -= .0045
    prof += [(r - wall, .012), (r - wall - .004, .007), (0., .0065)]
    mug = K.revolve('black_cup', prof, black, 72)
    # Rectangular-loop handle towards +x
    high, low = height - .018, .022
    e = r + reach - thick / 2
    line = K.smooth([
        (r - .002, 0., high), (e - .004, 0., high), (e, 0., high - .005),
        (e, 0., low + .005), (e - .004, 0., low), (r - .002, 0., low),
    ], 3)
    sec = [(strap / 2 * cos(2 * pi * k / 12), thick / 2 * sin(2 * pi * k / 12)) for k in range(12)]
    handle = K.sweep('handle', line, sec, black, (0, 1, 0))
    return [K.join(mug, handle)]


@K.model
def silver_sharpie(r=.0062, length=.136):
    """Silver-grey Sharpie marker with bright blue cap, along +z (z=0 bottom butt, z=length cap tip)."""
    silver = K.material('dental_sh_silver', (.70, .72, .74), .32, .25)
    blue = K.material('dental_sh_blue', (.06, .18, .72), .30)
    dark = K.material('dental_sh_ink', (.12, .14, .18), .40)
    prof = [
        (0., 0.), (r * .75, 0.), (r * .88, .004), (r, .015), (r, .088),
        (r * 1.06, .090), (r * 1.04, .124), (r * .85, .134), (r * .55, length), (0., length),
    ]
    pen = K.revolve('sharpie', prof, silver, 28)
    K.paint(pen, blue, lambda c, nrm: c.z > .089)
    K.paint(pen, dark, lambda c, nrm: .035 < c.z < .072)
    return [pen]


@K.model
def toothbrush_small_pot(r=.056, height=.062):
    """Small stainless steel pot with two side loop handles (prop on white mat)."""
    steel = K.material('dental_pot_steel', (.68, .70, .72), .22, .90)
    prof = [(0., .001), (r - .004, .001), (r, .005), (r, height), (r - .003, height), (r - .003, .005), (0., .004)]
    pot = K.revolve('small_pot', prof, steel, 48)
    return [pot]


@K.model
def toothbrush_wood_block(length=.118, width=.0391, height=.022, hole_r=.0085):
    """Natural wood 3-hole toy block centered at x=0, y=0, resting on z=0.
    Length along +x, gripped width (39.1 mm) along y, dense ~4.5 mm mesh on side faces."""
    wood = K.material('dental_block_wood', (.68, .51, .31), .52)
    dark = K.material('dental_block_hole', (.52, .37, .20), .62)
    blk = _dense_box('wood_block', (-length / 2, -width / 2, 0.), (length / 2, width / 2, height), wood, step=.0045, bevel=.0015, seg=1)
    # Cut 3 evenly spaced vertical through-holes along x
    for hx in (-length * .28, 0., length * .28):
        cyl = K.extrude('h', K.circle(hole_r, 20), -.005, height + .005, dark)
        cyl.location = (hx, 0., 0.)
        K.cut(blk, cyl)
    return [blk]


@K.model
def black_case(sx=.180, sy=.225, h=.046, wall=.010, floor_z=.018, slot_x0=-.068, slot_x1=-.008, slot_y0=-.088, slot_y1=.052):
    """Open black tool organizer case with white molded interior tray and translucent-pale lid open flat behind it (-x).
    Origin at center of black case bottom on z=0; top-left rectangular slot is along y in [slot_y0, slot_y1], x in [slot_x0, slot_x1]."""
    black = K.material('dental_case_black', (.09, .09, .10), .38)
    white = K.material('dental_case_white', (.88, .89, .91), .32)
    red = K.material('dental_case_latch', (.78, .12, .10), .35)
    lid_m = K.material('dental_case_lid', (.84, .85, .86), .42)
    # Build solid tray + walls cleanly from non-overlapping boxes (avoids fragile deep booleans & ensures flat slot floor!)
    x0, x1 = -sx / 2, sx / 2
    y0, y1 = -sy / 2, sy / 2
    parts = [
        # Solid bottom base up to floor_z
        K.box('case_base', (x0, y0, 0.), (x1, y1, floor_z), black, .003, 1),
        # White floor inside the target slot (just 0.5 mm thick visual surface? No, paint top of base white!)
    ]
    K.paint(parts[0], white, lambda c, nrm: nrm.z > .5 and x0 + wall < c.x < x1 - wall and y0 + wall < c.y < y1 - wall)
    # 4 outer black shell walls around perimeter
    parts += [
        K.box('wall_nx', (x0, y0, floor_z + .0002), (x0 + wall, y1, h), black, .002, 1),
        K.box('wall_px', (x1 - wall, y0, floor_z + .0002), (x1, y1, h), black, .002, 1),
        K.box('wall_ny', (x0 + wall + .0002, y0, floor_z + .0002), (x1 - wall - .0002, y0 + wall, h), black, .002, 1),
        K.box('wall_py', (x0 + wall + .0002, y1 - wall, floor_z + .0002), (x1 - wall - .0002, y1, h), black, .002, 1),
    ]
    # White interior molded walls framing the target slot [slot_x0..slot_x1, slot_y0..slot_y1] cleanly!
    th = h - .002
    # Left filler (between x0+wall and slot_x0)
    if slot_x0 > x0 + wall + .003:
        parts.append(K.box('tray_l', (x0 + wall + .0003, y0 + wall + .0003, floor_z + .0002), (slot_x0, y1 - wall - .0003, th), white, .002, 1))
    # Divider wall on +x side of the slot (from slot_x1 to slot_x1 + 0.014) + raised molded right compartments
    div_x1 = min(x1 - wall - .0003, slot_x1 + .016)
    parts.append(K.box('tray_div', (slot_x1, y0 + wall + .0003, floor_z + .0002), (div_x1, y1 - wall - .0003, th), white, .002, 1))
    # End caps of slot along y
    if slot_y0 > y0 + wall + .003:
        parts.append(K.box('tray_ny', (slot_x0 + .0003, y0 + wall + .0003, floor_z + .0002), (slot_x1 - .0003, slot_y0, th), white, .002, 1))
    if slot_y1 < y1 - wall - .003:
        parts.append(K.box('tray_py', (slot_x0 + .0003, slot_y1, floor_z + .0002), (slot_x1 - .0003, y1 - wall - .0003, th), white, .002, 1))
    # Right side molded white tray deck (lowered pocket + cross divider for visual match)
    if div_x1 + .001 < x1 - wall - .002:
        parts.append(K.box('tray_r_low', (div_x1 + .0003, y0 + wall + .0003, floor_z + .0002),
                           (x1 - wall - .0003, y1 - wall - .0003, floor_z + .012), white, .002, 1))
        parts.append(K.box('tray_r_mid', (div_x1 + .0003, -.010, floor_z + .0122), (x1 - wall - .0003, .008, th), white, .002, 1))
    # Two red front latches on +x face
    for ly in (-.058, .058):
        parts.append(K.box(f'latch_{ly:.2f}', (x1 + .0003, ly - .014, .010), (x1 + .012, ly + .014, .036), red, .002, 1))
    # Open clear/pale hinged lid lying flat on table on -x side
    lx0, lx1 = x0 - sx - .008, x0 - .006
    parts += [
        K.box('lid_base', (lx0, y0 + .004, 0.), (lx1, y1 - .004, .012), lid_m, .003, 1),
        K.box('lid_r1', (lx0, y0 + .004, .0122), (lx0 + .010, y1 - .004, .028), lid_m, .002, 1),
        K.box('lid_r2', (lx1 - .010, y0 + .004, .0122), (lx1, y1 - .004, .028), lid_m, .002, 1),
        K.box('lid_r3', (lx0 + .0102, y0 + .004, .0122), (lx1 - .0102, y0 + .014, .028), lid_m, .002, 1),
        K.box('lid_r4', (lx0 + .0102, y1 - .014, .0122), (lx1 - .0102, y1 - .004, .028), lid_m, .002, 1),
    ]
    return parts


@K.model
def red_teapot(r=.048, h=.082):
    """Small bright-red toy plastic teapot on the workshop table (prop)."""
    red = K.material('dental_tp_red', (.82, .10, .06), .28)
    prof = [(0., 0.), (r * .75, 0.), (r, .024), (r * .98, .052), (r * .72, .072), (r * .58, h), (0., h)]
    body = K.revolve('teapot', prof, red, 36)
    spout = K.sweep('spout', [(r * .85, 0., .032), (r * 1.45, 0., .068)], K.circle(.009, 12), red, (0, 1, 0))
    return [K.join(body, spout)]


@K.model
def toothbrush_whiteboard(w=.34, h=.24, tilt=20.):
    """Mini tabletop whiteboard standing on black table legs (prop at back of 7ae1bcff table)."""
    white = K.material('dental_wb_white', (.92, .93, .94), .25)
    frame = K.material('dental_wb_frame', (.14, .14, .15), .45)
    parts = [
        K.box('stand_top', (-.09, -w / 2, .115), (.09, w / 2, .130), frame, .002, 1),
    ]
    for i, (lx, ly) in enumerate(((-.075, -w / 2 + .02), (.075, -w / 2 + .02), (-.075, w / 2 - .02), (.075, w / 2 - .02))):
        parts.append(K.box(f'wb_leg_{i}', (lx - .010, ly - .010, 0.), (lx + .010, ly + .010, .1148), frame))
    board = K.box('board', (-.008, -w / 2 + .01, 0.), (.008, w / 2 - .01, h), white, .002, 1)
    parts.append(K.move(board, (0., 0., .132), (0., -tilt, 0.)))
    return parts
