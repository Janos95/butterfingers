"""Reusable rooms and props (WEIRD office kitchens and island hall)."""
from math import cos, pi, sin

from models import kit as K
from models.lab_tableware import cut_up
from models.kit import model


def _dense_box(name, lo, hi, mat, step=.005):
    """Closed box with mesh vertices at most `step` m apart along every edge."""
    import bmesh
    from mathutils import Vector
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    lo, hi = Vector(lo), Vector(hi)
    for v in bm.verts:
        v.co = [(lo[i]+hi[i])/2 + v.co[i]*(hi[i]-lo[i]) for i in range(3)]
    for axis in range(3):
        n = int((hi[axis] - lo[axis]) / step)
        if n >= 2:
            edges = [e for e in bm.edges if abs((e.verts[0].co - e.verts[1].co)[axis]) > .5 * (e.verts[0].co - e.verts[1].co).length]
            bmesh.ops.subdivide_edges(bm, edges=edges, cuts=n - 1, use_grid_fill=True)
    return K._object(name, bm, mat)


def _hollow_round(name, r_bot, r_top, h, wall, n, mat, inner_mat=None):
    """Closed hollow round bowl/basket built from n convex trapezoidal wall slabs + bottom disk (origin z=0)."""
    parts = [K.revolve(f'{name}_bot', [(0., 0.), (r_bot, 0.), (r_bot, .006), (0., .006)], inner_mat or mat, n)]
    ang_deg = 57.2957795 * (r_top - r_bot) / h
    checkerboard_seg = 2.0 * r_top * sin(pi / n) + .002
    r_mid = 0.5 * (r_bot + r_top) - wall * 0.5
    h_sl = ((h - .005)**2 + (r_top - r_bot)**2)**0.5
    for k in range(n):
        th = 2.0 * pi * k / n
        slab = K.box(f'{name}_w{k}', (-wall/2, -checkerboard_seg/2, -h_sl/2), (wall/2, checkerboard_seg/2, h_sl/2), mat)
        K.move(slab, rot=(0., ang_deg, 0.))
        K.move(slab, rot=(0., 0., 360.0 * k / n))
        K.move(slab, (r_mid * cos(th), r_mid * sin(th), .005 + (h - .005) / 2))
        parts.append(slab)
    return parts


@model
def dark_kitchen_counter(drawer_q0=None, dw_y=0., dr_y=-.38, dr_w=.44, dr_h=.145, depth=.64, counter_h=.90, up_x=.24, up_z=.52, sink_y=.60):
    """WEIRD office kitchen counter (dark grey stone top, grey tile backsplash, honey-wood cabinets & microwave tower, stainless dishwasher & sink).

    Origin (0, 0, 0) at front edge top surface of countertop: +x toward backsplash wall, +y left along counter toward sink, -y right toward microwave tower.
    When drawer_q0 is not None, creates a sliding top honey-wood drawer at y = dr_y with silver U-bar pull (joint 'drawer', axis [-1, 0, 0], q0=drawer_q0).
    """
    stone = K.material('island_stone', (.20, .21, .21), .26)
    tile = K.material('island_tile', (.27, .29, .31), .48)
    wood = K.material('island_wood', (.66, .45, .21), .44)
    wood_d = K.material('island_wood_dark', (.48, .31, .14), .48)
    steel = K.material('island_steel', (.58, .60, .62), .26, .88)
    chrome = K.material('island_chrome', (.76, .78, .80), .16, .94)
    black = K.material('island_black', (.08, .08, .09), .38)
    wall = K.material('island_wall', (.80, .80, .78), .78)
    floor = K.material('island_floor', (.32, .33, .34), .68)
    lamp = K.material('island_lamp', (1., .985, .95), .5, emit=18.)

    y0, y1 = -1.60, 2.20
    t = .036
    parts = [
        # Dark-grey quartz countertop slab (front edge at x=0, backsplash at x=depth)
        K.box('top', (0., y0, -t), (depth, y1, 0.), stone, .003, 2),
        # Dark-grey subway tile backsplash + wall behind counter
        K.box('backsplash', (depth, y0, 0.), (depth + .04, y1, .52), tile),
        K.box('wall_back', (depth + .04, y0 - .8, -counter_h), (depth + .10, y1 + .8, 1.75), wall),
        # Honey-wood upper cabinets above backsplash (left of microwave tower)
        K.box('up_cab', (up_x, -.64, up_z), (depth, 1.90, 1.38), wood, .003, 1),
        # Microwave cabinet tower on right (-y < -0.66)
        K.box('mw_tower_l', (.06, -.68, 0.), (depth, -.64, 1.38), wood_d),
        K.box('mw_shelf_1', (.06, -1.26, .40), (depth, -.64, .43), wood_d),
        K.box('mw_shelf_2', (.06, -1.26, .84), (depth, -.64, .87), wood_d),
        K.box('mw_tower_r', (.06, -1.30, 0.), (depth, -1.26, 1.38), wood_d),
        K.box('mw_low', (.10, -1.22, .001), (.52, -.70, .33), steel, .004, 1),
        K.box('mw_low_win', (.095, -1.10, .06), (.105, -.84, .27), black),
        K.box('mw_hi', (.10, -1.22, .435), (.52, -.70, .77), steel, .004, 1),
        K.box('mw_hi_win', (.095, -1.10, .50), (.105, -.84, .71), black),
        # Stainless dishwasher front panel (left of drawer bay, y in [dw_y - 0.14, dw_y + 0.46])
        K.box('dw_panel', (.015, dw_y - .14, -counter_h + .08), (.05, dw_y + .46, -t - .008), steel, .003, 1),
        # Sink visual cue further left (+y in [sink_y, sink_y + 0.60]); 30 mm thick so top/bottom never z-fight
        K.box('sink_rim', (.08, sink_y, -.025), (.54, sink_y + .60, .005), steel),
        # Room shell (floor, ceiling, side walls, back wall far behind robot so no black void)
        K.box('floor', (-2.4, y0 - .8, -counter_h - .05), (depth + .10, y1 + .8, -counter_h), floor),
        K.box('ceiling', (-2.4, y0 - .8, 1.75), (depth + .10, y1 + .8, 1.82), wall),
        K.box('wall_far_y1', (-2.4, y1 + .74, -counter_h), (depth + .10, y1 + .80, 1.75), wall),
        K.box('wall_far_y0', (-2.4, y0 - .80, -counter_h), (depth + .10, y0 - .74, 1.75), wall),
        K.box('wall_behind', (-2.46, y0 - .8, -counter_h), (-2.40, y1 + .8, 1.75), wall),
        K.box('lamp_0', (-1.0, -.5, 1.72), (.3, 1.0, 1.749), lamp),
    ]

    # Lower cabinet carcass: either solid wood or with open recessed drawer bay at y in [dr_y - dr_w/2, dr_y + dr_w/2]
    if drawer_q0 is None:
        parts.append(K.box('cab_low_r', (.02, y0, -counter_h), (depth, dw_y - .145, -t - .002), wood, .002, 1))
        parts.append(K.box('cab_low_l', (.02, dw_y + .465, -counter_h), (depth, y1, -t - .002), wood, .002, 1))
        parts.append(K.box('cab_dw_back', (.055, dw_y - .145, -counter_h), (depth, dw_y + .465, -t - .002), black))
        return cut_up(parts)

    ya, yb = dr_y - dr_w / 2, dr_y + dr_w / 2
    z_top = -t - .006
    z_bot = z_top - dr_h
    parts += [
        K.box('cab_low_r', (.02, y0, -counter_h), (depth, ya - .008, -t - .002), wood, .002, 1),
        K.box('cab_low_mid', (.02, yb + .008, -counter_h), (depth, dw_y - .145, -t - .002), wood, .002, 1) if yb + .008 < dw_y - .145 else K.box('cab_sep', (.02, yb + .002, -counter_h), (depth, yb + .012, -t - .002), wood_d),
        K.box('cab_low_l', (.02, dw_y + .465, -counter_h), (depth, y1, -t - .002), wood, .002, 1),
        K.box('cab_dw_back', (.055, dw_y - .145, -counter_h), (depth, dw_y + .465, -t - .002), black),
        # Lower door below drawer bay + back wall of drawer bay
        K.box('cab_under_dr', (.02, ya - .008, -counter_h), (depth, yb + .008, z_bot - .010), wood, .002, 1),
        K.box('cab_dr_back', (.52, ya - .008, z_bot - .010), (depth, yb + .008, -t - .002), black),
    ]
    # Single closed sliding drawer body (local origin at center of closed drawer front face x=0.02, y=dr_y, z=(z_top+z_bot)/2)
    cz = 0.5 * (z_top + z_bot)
    hh = dr_h / 2
    hw = dr_w / 2
    ft = .020
    # Dense front face so open-jaw pushing has plenty of mesh points
    d_front = _dense_box('drawer', (-ft, -hw, -hh), (0., hw, hh), wood, .012)
    # Dark interior drawer tray (behind front panel, x in [0, 0.42])
    bw = hw - .022
    bh = hh - .014
    d_bot = K.box('d_bot', (0., -bw, -bh), (.40, bw, -bh + .012), black)
    d_l = K.box('d_l', (0., bw - .012, -bh + .012), (.40, bw, bh - .012), black)
    d_r = K.box('d_r', (0., -bw, -bh + .012), (.40, -bw + .012, bh - .012), black)
    d_back = K.box('d_back', (.388, -bw + .012, -bh + .012), (.40, bw - .012, bh - .012), black)
    # Horizontal brushed-silver U-bar handle centered on drawer front (protruding -x by 34 mm)
    bar_r = .0065
    bar_hy = .062
    bar_z = .012
    u_pts = [(-ft + .002, -bar_hy, bar_z), (-ft - .032, -bar_hy, bar_z), (-ft - .032, bar_hy, bar_z), (-ft + .002, bar_hy, bar_z)]
    handle = K.sweep('d_handle', u_pts, K.circle(bar_r, 12), chrome, up=(0, 0, 1))
    drawer = d_front
    for sub in (d_bot, d_l, d_r, d_back, handle):
        drawer = K.join(drawer, sub)
    drawer.name = 'drawer'
    drawer.location = (.02, dr_y, cz)
    joints = dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .28], q0=float(drawer_q0)))
    return cut_up(parts) + [drawer], joints


@model
def island_counter(drawer_q0=None, dr_y=0., dr_w=.48, dr_h=.150, depth=.92, counter_h=.90, length=3.4):
    """WEIRD long glossy dark-grey office island counter with honey-wood lower drawers before tall glass hall windows.

    Origin (0, 0, 0) at front edge top surface of countertop (+x across island, +y left along island, z=0 top).
    When drawer_q0 is not None, adds a sliding top drawer at y = dr_y with 14 mm horizontal U-bar pull (joint 'drawer', axis [-1, 0, 0]).
    """
    stone = K.material('island_isl_stone', (.22, .23, .23), .20)
    wood = K.material('island_isl_wood', (.58, .37, .17), .45)
    wood_d = K.material('island_isl_wood_d', (.42, .26, .12), .50)
    chrome = K.material('island_isl_chrome', (.78, .80, .82), .16, .94)
    black = K.material('island_isl_black', (.08, .08, .09), .38)
    wall = K.material('island_isl_wall', (.86, .87, .86), .75)
    win = K.material('island_isl_win', (.88, .92, .96), .20, emit=2.0)
    floor = K.material('island_isl_floor', (.28, .29, .30), .68)
    lamp = K.material('island_isl_lamp', (1., .99, .95), .5, emit=18.)

    hl = length / 2
    t = .038
    parts = [
        K.box('top', (0., -hl, -t), (depth, hl, 0.), stone, .003, 2),
        # Hall enclosure far enough away so no camera sees void
        K.box('floor', (-2.4, -hl - 1.4, -counter_h - .05), (depth + 2.6, hl + 1.4, -counter_h), floor),
        K.box('ceiling', (-2.4, -hl - 1.4, 2.10), (depth + 2.6, hl + 1.4, 2.18), wall),
        K.box('wall_win', (depth + 2.50, -hl - 1.4, -counter_h), (depth + 2.60, hl + 1.4, 2.10), wall),
        K.box('win_pane', (depth + 2.46, -hl - .8, -.20), (depth + 2.495, hl + .8, 1.90), win),
        K.box('wall_behind', (-2.46, -hl - 1.4, -counter_h), (-2.40, hl + 1.4, 2.10), wall),
        K.box('wall_y0', (-2.4, -hl - 1.46, -counter_h), (depth + 2.6, -hl - 1.40, 2.10), wall),
        K.box('wall_y1', (-2.4, hl + 1.40, -counter_h), (depth + 2.6, hl + 1.46, 2.10), wall),
        K.box('lamp_0', (-1.0, -.8, 2.07), (1.0, .8, 2.099), lamp),
    ]
    if drawer_q0 is None:
        parts.append(K.box('cab', (.03, -hl + .02, -counter_h), (depth - .02, hl - .02, -t - .002), wood, .002, 1))
        return cut_up(parts)

    ya, yb = dr_y - dr_w / 2, dr_y + dr_w / 2
    z_top = -t - .006
    z_bot = z_top - dr_h
    parts += [
        K.box('cab_r', (.03, -hl + .02, -counter_h), (depth - .02, ya - .008, -t - .002), wood, .002, 1),
        K.box('cab_l', (.03, yb + .008, -counter_h), (depth - .02, hl - .02, -t - .002), wood, .002, 1),
        K.box('cab_under', (.03, ya - .008, -counter_h), (depth - .02, yb + .008, z_bot - .010), wood, .002, 1),
        K.box('cab_back', (.52, ya - .008, z_bot - .010), (depth - .02, yb + .008, -t - .002), black),
    ]
    # Single closed sliding island drawer with dense 14 mm horizontal U-bar handle (origin at center of closed front face x=0.03, y=dr_y, z=cz)
    cz = 0.5 * (z_top + z_bot)
    hh = dr_h / 2
    hw = dr_w / 2
    ft = .020
    d_front = K.box('drawer', (-ft, -hw, -hh), (0., hw, hh), wood, .002, 1)
    bw = hw - .022
    bh = hh - .014
    d_bot = K.box('d_bot', (0., -bw, -bh), (.40, bw, -bh + .012), wood_d)
    d_l = K.box('d_l', (0., bw - .012, -bh + .012), (.40, bw, bh - .012), wood_d)
    d_r = K.box('d_r', (0., -bw, -bh + .012), (.40, -bw + .012, bh - .012), wood_d)
    d_back = K.box('d_back', (.388, -bw + .012, -bh + .012), (.40, bw - .012, bh - .012), wood_d)
    # Dense 14 mm cylindrical U-bar handle (points every ~5 mm along the grip bar)
    bar_r = .0070
    bar_hy = .068
    bar_stand = .034
    bar_z = .012
    bar_pts = [(-ft + .002, -bar_hy, bar_z)]
    for k in range(30):
        y_p = -bar_hy + (2.0 * bar_hy) * k / 29
        bar_pts.append((-ft - bar_stand, y_p, bar_z))
    bar_pts.append((-ft + .002, bar_hy, bar_z))
    handle = K.sweep('d_handle', bar_pts, K.circle(bar_r, 14), chrome, up=(0, 0, 1))
    drawer = d_front
    for sub in (d_bot, d_l, d_r, d_back, handle):
        drawer = K.join(drawer, sub)
    drawer.name = 'drawer'
    drawer.location = (.03, dr_y, cz)
    joints = dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .28], q0=float(drawer_q0)))
    return cut_up(parts) + [drawer], joints


@model
def dishwasher_kitchen(q0=.88, dw_w=.59, dw_h=.68, depth=.64, counter_h=.86):
    """WEIRD dark office kitchen with bottom-hinged brushed stainless-steel dishwasher door.

    Origin (0, 0, 0) at front edge top surface of countertop, y = 0 centered on dishwasher (+x toward wall, +y left toward whiteboard/chair, -y right toward sink).
    Hinged door body 'door' pivots about its bottom edge at (0.02, 0, -dw_h - 0.046), axis [0, 1, 0]: q = 0 is vertical shut, q > 0 tilts outward & down.
    """
    stone = K.material('island_dw_stone', (.18, .19, .19), .26)
    tile = K.material('island_dw_tile', (.22, .24, .26), .50)
    wood = K.material('island_dw_wood', (.62, .41, .19), .46)
    steel = K.material('island_dw_steel', (.60, .62, .64), .24, .90)
    dark_st = K.material('island_dw_dark', (.16, .17, .18), .40, .60)
    teal = K.material('island_dw_teal', (.10, .38, .44), .65)
    wall = K.material('island_dw_wall', (.84, .85, .84), .78)
    floor = K.material('island_dw_floor', (.34, .35, .36), .68)
    lamp = K.material('island_dw_lamp', (1., .985, .95), .5, emit=18.)

    t = .036
    hw = dw_w / 2
    z_hinge = -t - .010 - dw_h
    parts = [
        K.box('top', (0., -1.80, -t), (depth, .90, 0.), stone, .003, 2),
        K.box('backsplash', (depth, -1.80, 0.), (depth + .04, .90, .54), tile),
        K.box('up_cab', (.24, -1.80, .54), (depth, .75, 1.38), wood, .003, 1),
        # Lower cabinets right (-y) and left (+y) of dishwasher bay
        K.box('cab_r', (.06, -1.80, -counter_h), (depth, -hw - .010, -t - .002), wood, .002, 1),
        K.box('cab_l', (.02, hw + .010, -counter_h), (depth, .85, -t - .002), wood, .002, 1),
        # Dark recessed dishwasher interior tub + bottom kickplate below hinge
        K.box('dw_back', (.54, -hw - .010, z_hinge - .04), (depth, hw + .010, -t - .002), dark_st),
        K.box('dw_kick', (.04, -hw - .010, -counter_h), (.54, hw + .010, z_hinge - .025), dark_st),
        # Sink visual cue on right (-y) and teal chair on left (+y, clear of robot stand)
        K.box('sink_rim', (.08, -1.15, -.025), (.54, -.52, .005), steel),
        K.box('chair_l', (.00, .74, -counter_h), (.44, 1.18, -.18), teal, .02, 2),
        # Enclosed room shell
        K.box('floor', (-2.4, -2.2, -counter_h - .05), (depth + .10, 2.2, -counter_h), floor),
        K.box('ceiling', (-2.4, -2.2, 1.85), (depth + .10, 2.2, 1.92), wall),
        K.box('wall_back', (depth + .04, -2.2, -counter_h), (depth + .10, 2.2, 1.85), wall),
        K.box('wall_behind', (-2.46, -2.2, -counter_h), (-2.40, 2.2, 1.85), wall),
        K.box('wall_y0', (-2.4, -2.26, -counter_h), (depth + .10, -2.20, 1.85), wall),
        K.box('wall_y1', (-2.4, 2.20, -counter_h), (depth + .10, 2.26, 1.85), wall),
        K.box('lamp_0', (-1.0, -.8, 1.82), (.4, .8, 1.849), lamp),
    ]
    # Single closed bottom-hinged stainless dishwasher door (local origin at bottom hinge axis; extends z = 0..dw_h)
    dt = .044
    door = _dense_box('door', (-dt/2, -hw, 0.), (dt/2, hw, dw_h), steel, .025)
    # Dark control strip along top edge
    K.paint(door, dark_st, lambda c, n: c.z > dw_h - .065 and c.x < 0.)
    door.location = (.022, 0., z_hinge)
    joints = dict(door=dict(joint='hinge', axis=[0., -1., 0.], limits=[0., 1.48], q0=float(q0)))
    return cut_up(parts) + [door], joints


@model
def purple_spoon(length=.185, handle_l=.115, handle_r=.0030):
    """Silver metal spoon with cylindrical purple plastic handle (origin at handle-neck junction, +x along handle, -x toward bowl, z=0 bottom of handle)."""
    purple = K.material('island_spoon_purple', (.42, .16, .58), .34)
    silver = K.material('island_spoon_silver', (.74, .76, .78), .18, .92)
    # Cylindrical handle along +x with dense ~5 mm rings so jaws never sink in
    pts = [(handle_l * k / 24, 0., handle_r) for k in range(25)]
    h_prof = [(0., 0.)] + [(handle_r * (.85 + .15 * sin(pi * k / 24)), handle_l * k / 24) for k in range(25)] + [(0., handle_l)]
    handle = K.revolve('spoon', h_prof, purple, 18)
    K.move(handle, rot=(0., 90., 0.))
    K.move(handle, (0., 0., handle_r))
    # Neck + oval silver bowl along -x
    neck = K.box('s_neck', (-.028, -.004, handle_r - .002), (.004, .004, handle_r + .002), silver)
    bowl_l = length - handle_l - .022
    bowl = K.revolve('s_bowl', [(0., 0.), (.017, .002), (.019, .006), (.015, .008), (0., .006)], silver, 20)
    sx = bowl_l / .038
    for v in bowl.data.vertices:
        v.co.x *= sx
    K.move(bowl, (-.026 - bowl_l / 2, 0., handle_r - .004))
    ob = K.join(K.join(handle, neck), bowl)
    return [ob]


@model
def woven_basket(r_bot=.080, r_top=.108, h=.056, wall=.006, n=16):
    """Shallow round golden-straw woven basket (origin at bottom center z=0)."""
    straw = K.material('island_straw', (.76, .62, .34), .68)
    return _hollow_round('basket', r_bot, r_top, h, wall, n, straw)


@model
def toy_carrot(length=.145, d_max=.038, d_tip=.010):
    """Rigid bright-orange plastic toy carrot with stiff green leafy crown (origin at bottom resting plane z=0, length along +x from crown to tip)."""
    orange = K.material('island_carrot_orange', (.94, .42, .05), .36)
    green = K.material('island_carrot_green', (.16, .52, .14), .48)
    r_max, r_tip = d_max / 2, d_tip / 2
    # Dense rings every ~5 mm along the tapered carrot body
    prof = [(0., 0.), (r_max * .72, .004)]
    for k in range(28):
        u = k / 27.0
        r = r_max * (1.0 - u) + r_tip * u
        if u < .12:
            r = r_max * (.78 + .22 * (u / .12))
        prof.append((r, .008 + u * (length - .012)))
    prof.append((0., length))
    body = K.revolve('carrot', prof, orange, 20)
    K.move(body, rot=(0., 90., 0.))
    K.move(body, (0., 0., r_max))
    # Compact stiff green leaf tuft at x = -0.028..0.004
    crown = K.revolve('crown', [(0., 0.), (.014, .004), (.020, .022), (.012, .034), (0., .036)], green, 12)
    K.move(crown, rot=(0., -90., 0.))
    K.move(crown, (.004, 0., r_max))
    return [K.join(body, crown)]


@model
def toy_strawberry(d=.044, h=.054):
    """Chunky bright red-orange plastic toy strawberry with green calyx (origin at bottom resting plane z=0, axis along +x)."""
    red = K.material('island_berry_red', (.86, .16, .10), .35)
    green = K.material('island_berry_green', (.16, .52, .14), .48)
    r = d / 2
    prof = [(0., 0.)]
    for k in range(13):
        u = k / 12.0
        rad = r * sin(pi * (.12 + .84 * u)) * (1.05 - .28 * u)
        prof.append((max(.003, rad), u * h))
    prof.append((0., h + .002))
    berry = K.revolve('strawberry', prof, red, 20)
    K.move(berry, rot=(0., 90., 0.))
    K.move(berry, (-h/2, 0., r))
    cap = K.revolve('cap', [(0., 0.), (.015, .002), (.014, .006), (0., .007)], green, 12)
    K.move(cap, rot=(0., -90., 0.))
    K.move(cap, (-h/2 + .003, 0., r))
    return [K.join(berry, cap)]


@model
def toy_pepper(d=.052, h=.058):
    """Green plastic toy bell pepper prop inside basket (origin at z=0)."""
    green = K.material('island_pepper_green', (.14, .48, .12), .34)
    r = d / 2
    prof = [(0., 0.), (r*.85, .005), (r, .020), (r*.95, .042), (r*.75, h-.005), (0., h)]
    return [K.revolve('pepper', prof, green, 16)]


@model
def island_toaster(lx=.20, ly=.28, h=.18):
    """Brushed stainless 4-slice toaster prop on WEIRD kitchen counter (origin at bottom center z=0)."""
    steel = K.material('island_toast_steel', (.68, .70, .72), .22, .92)
    dark = K.material('island_toast_dark', (.10, .10, .11), .45)
    return [
        K.box('body', (-lx/2, -ly/2, .008), (lx/2, ly/2, h), steel, .012, 2),
        K.box('base', (-lx/2 - .004, -ly/2 - .004, 0.), (lx/2 + .004, ly/2 + .004, .012), dark),
    ]
