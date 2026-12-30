"""Reusable kitchen rooms and props Rooms 2 & 3 (TRI+52ca9b6a white quartz counter sims)."""
from math import cos, pi, sin

from models import kit as K
from models.lab_tableware import cut_up
from models.kit import model


@model
def window_paper_cup(r_bot=.028, r_top=.039, h=.108, wall=.005, n=12, rim=.004, dense=False):
    """Hollow white paper coffee cup built from solid closed convex wall slabs + bottom disk (origin at bottom center z = 0)."""
    white = K.material('sorter_cup_white', (.92, .91, .88), .62)
    band = K.material('sorter_cup_band', (.16, .34, .22), .62)
    mk = (lambda nm, lo, hi, m: _dense_box(nm, lo, hi, m, .0045)) if dense else K.box
    parts = [K.revolve('cup_bot', [(0., 0.), (r_bot, 0.), (r_bot, .006), (0., .006)], white, n)]
    # 12 closed trapezoidal wall slabs tilting outward from r_bot to r_top so thin stirrers never tunnel
    ang_deg = 57.2957795 * (r_top - r_bot) / h
    checkerboard_seg = 2.0 * r_top * sin(pi / n) + .0025
    r_mid = 0.5 * (r_bot + r_top) - wall * 0.5
    h_sl = ((h - .005)**2 + (r_top - r_bot)**2)**0.5
    for k in range(n):
        th = 2.0 * pi * k / n
        slab = mk(f'cup_w{k}', (-wall/2, -checkerboard_seg/2, -h_sl/2), (wall/2, checkerboard_seg/2, h_sl/2), white)
        K.paint(slab, band, lambda c, _n: -.030 < c.z < .036 and c.x > 0.)
        K.move(slab, rot=(0., ang_deg, 0.))
        K.move(slab, rot=(0., 0., 360.0 * k / n))
        K.move(slab, (r_mid * cos(th), r_mid * sin(th), .005 + (h - .005) / 2))
        parts.append(slab)
    # Rolled white rim ring (12 closed segments)
    for k in range(n):
        th = 2.0 * pi * k / n
        seg = mk(f'cup_rim{k}', (-rim, -checkerboard_seg/2, -.0025), (rim, checkerboard_seg/2, .0025), white)
        K.move(seg, rot=(0., 0., 360.0 * k / n))
        K.move(seg, ((r_top - .001) * cos(th), (r_top - .001) * sin(th), h - .002))
        parts.append(seg)
    return parts


@model
def stirrer(length=.232, w=.006, t=.0026):
    """Flat wooden coffee stirrer with warm wood tone and ~4.5 mm mesh points along shaft (origin at bottom end z = 0)."""
    wood = K.material('sorter_stir_wood', (.62, .42, .20), .58)
    return [_dense_box('stirrer', (-t/2, -w/2, 0.), (t/2, w/2, length), wood, .0045)]


@model
def window_counter(length=2.4, depth=.85, counter_h=.91, drawer=False, drawer_y=-.06, drawer_pull=.28):
    """TRI+52ca9b6a white quartz window kitchen counter: origin at front-center top surface (x = 0 front edge, +x goes across counter to window, z = 0 top)."""
    quartz = K.material('sorter_w_quartz', (.90, .90, .88), .22)
    cab_dark = K.material('sorter_w_cab', (.18, .11, .07), .48)
    floor_m = K.material('sorter_w_floor', (.32, .32, .34), .65)
    wall_m = K.material('sorter_w_wall', (.88, .88, .86), .75)
    win_m = K.material('sorter_w_window', (.95, .97, 1.0), .18, emit=2.6)
    mull_m = K.material('sorter_w_mullion', (.86, .86, .84), .45)
    lamp_m = K.material('sorter_w_lamp', (1., .985, .95), .5, emit=16.)
    t = .038
    y0, y1 = -length / 2, length / 2
    parts = [
        # Countertop slab: front edge at x = 0, back edge at x = depth
        K.box('top', (0., y0, -t), (depth, y1, 0.), quartz, .003, 2),
        # Dark espresso lower cabinets recessed 2 cm behind front edge
        K.box('lower_cab', (.02, y0, -counter_h), (depth - .02, y1, -t), cab_dark),
        # Floor & ceiling & bright window wall beyond counter (+x)
        K.box('floor', (-2.0, y0 - 1.0, -counter_h - .04), (depth + 1.8, y1 + 1.0, -counter_h), floor_m),
        K.box('ceiling', (-2.0, y0 - 1.0, 1.80), (depth + 1.8, y1 + 1.0, 1.86), wall_m),
        K.box('lamp_0', (-.8, -.6, 1.77), (.5, .6, 1.799), lamp_m),
        # Bright sunlit window wall behind counter (x = depth + 0.55)
        K.box('win_wall', (depth + .55, y0 - 1.0, -counter_h), (depth + .62, y1 + 1.0, 1.80), wall_m),
        K.box('win_pane', (depth + .51, y0 - .6, -.30), (depth + .545, y1 + .6, 1.65), win_m),
        K.box('win_mull_0', (depth + .49, -.03, -.30), (depth + .55, .03, 1.65), mull_m),
        K.box('win_mull_1', (depth + .49, .75, -.30), (depth + .55, .81, 1.65), mull_m),
        K.box('win_mull_h', (depth + .49, y0 - .6, .55), (depth + .55, y1 + .6, .60), mull_m),
        # Side end walls far out to close room (no black void)
        K.box('side_ny', (-2.0, y0 - 1.0, -counter_h), (depth + .62, y0 - .94, 1.80), wall_m),
        K.box('side_py', (-2.0, y1 + .94, -counter_h), (depth + .62, y1 + 1.0, 1.80), wall_m),
        K.box('back_nx', (-2.06, y0 - 1.0, -counter_h), (-2.0, y1 + 1.0, 1.80), wall_m),
    ]
    if drawer:
        # Open under-counter drawer pulled out in front of counter (x in [-drawer_pull, +0.02], top rim at z = -0.068, floor at z = -0.180)
        dw_w = .42
        dw_t = .014
        dw_m = K.material('sorter_drawer_white', (.90, .89, .86), .50)
        dw_in = K.material('sorter_drawer_wood', (.55, .36, .20), .58)
        z_bot, z_top = -.180, -.068
        x0, x1 = -drawer_pull, .02
        ya, yb = drawer_y - dw_w / 2, drawer_y + dw_w / 2
        parts += [
            K.box('dw_bot', (x0, ya, z_bot), (x1, yb, z_bot + dw_t), dw_in),
            K.box('dw_front', (x0, ya, z_bot), (x0 + dw_t, yb, z_top), dw_m),
            K.box('dw_ny', (x0, ya, z_bot), (x1, ya + dw_t, z_top), dw_m),
            K.box('dw_py', (x0, yb - dw_t, z_bot), (x1, yb, z_top), dw_m),
        ]
    return cut_up(parts)


@model
def utensil_box(lx=.15, ly=.15, h=.34):
    """Tall natural-wood vertical cup/utensil dispenser standing on the TRI window counter."""
    wood = K.material('sorter_utensil_wood', (.72, .56, .34), .55)
    trim = K.material('sorter_utensil_trim', (.56, .41, .24), .60)
    return [
        K.box('body', (-lx/2, -ly/2, 0.), (lx/2, ly/2, h), wood, .004, 2),
        K.box('base_trim', (-lx/2 - .006, -ly/2 - .006, 0.), (lx/2 + .006, ly/2 + .006, .018), trim),
    ]


@model
def round_tray(r=.185, h=.022, wall=.010, n=24):
    """Round white-rimmed grey-center lazy-Susan tray on the TRI window counter (origin at bottom center z = 0)."""
    white = K.material('sorter_tray_white', (.92, .92, .90), .35)
    grey = K.material('sorter_tray_grey', (.32, .34, .36), .65)
    parts = [K.revolve('tray_base', [(0., 0.), (r, 0.), (r, .008), (0., .008)], grey, n)]
    checkerboard_seg = 2.0 * r * sin(pi / n) + .002
    for k in range(n):
        th = 2.0 * pi * k / n
        seg = K.box(f'tray_rim{k}', (-wall/2, -checkerboard_seg/2, .0081), (wall/2, checkerboard_seg/2, h), white)
        K.move(seg, rot=(0., 0., 360.0 * k / n))
        K.move(seg, ((r - wall/2) * cos(th), (r - wall/2) * sin(th), 0.))
        parts.append(seg)
    return parts


def _dense_box(name, lo, hi, mat, step=.0045):
    """Closed box with mesh vertices at most `step` m apart along every edge so gripper pads never sink in."""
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


@model
def orange_bar(lx=.185, ly=.0110, h=.014):
    """Bright-orange wrapped stick/packet resting in the round tray (origin at center of bottom z = 0, mesh points every ~4.5 mm)."""
    orange = K.material('sorter_orange_wrap', (.92, .34, .06), .42)
    return [_dense_box('bar', (-lx/2, -ly/2, 0.), (lx/2, ly/2, h), orange, .0045)]
