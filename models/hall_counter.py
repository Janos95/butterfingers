"""WEIRD hallway dark-grey counter (1290 drawer shut, 1432 yellow cup upright)."""
from math import cos, pi, radians, sin

import bmesh
from mathutils import Vector

from models import kit as K
from models.kit import model


def _subdiv_box(name, lo, hi, mat, step=.005, r=0., segments=2):
    """Box with vertices spaced <= step along faces where fingers push or grip (prevents jaw sinking)."""
    ob = K.box(name, lo, hi, mat, r=r, segments=segments)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for _ in range(4):
        long_edges = [e for e in bm.edges if e.calc_length() > step * 1.45]
        if not long_edges:
            break
        bmesh.ops.subdivide_edges(bm, edges=long_edges, cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


@model
def hall_counter(with_drawer=True, y0=-1.60, y1=1.60, depth=.86, ground=-.92, daylight=False):
    """Long glossy dark-grey stone counter with warm-wood lower drawers in WEIRD open hallway lounge.
    Origin (0, 0, 0) at closed target drawer front center horizontally, and at COUNTERTOP TOP SURFACE (z=0).
    -x points into the room (toward the robot), +x across the counter depth, +y left along counter.
    When with_drawer=True, part `drawer` slides along -x (q=0 flush closed, q>0 pulled out toward robot)."""
    stone = K.material('wh_stone', (.25, .26, .27), .14)
    wood = K.material('wh_wood', (.48, .28, .12), .36)
    chrome = K.material('wh_chrome', (.76, .78, .80), .15, .94)
    dark = K.material('wh_dark', (.11, .11, .12), .55)
    white = K.material('wh_white', (.86, .87, .86), .75)
    carpet = K.material('wh_carpet', (.28, .29, .32), .85)
    sofa = K.material('wh_sofa', (.14, .17, .26), .80)
    win = K.material('wh_win', (.58, .72, .86) if daylight else (.14, .17, .22), .25, emit=2.5 if daylight else 0.)
    knife_m = K.material('wh_knife', (.90, .90, .88), .35)
    label_m = K.material('wh_label', (.92, .92, .90), .65)

    # Countertop slab: overhang 25 mm in front of drawer face (x=-0.025..depth), thickness 38 mm (z=-0.038..0)
    top = K.box('counter_top', (-.025, y0, -.038), (depth, y1, 0.), stone, .003, 2)

    # Lower wooden cabinet carcass (hollowed out for target top drawer bay: y in [-0.252, +0.252], z in [-0.225, -0.042])
    cab = K.box('cabinet', (.020, y0, ground + .001), (depth - .015, y1, -.0385), wood, .002, 1)
    if with_drawer:
        K.cut(cab, K.box('bay_cut', (.005, -.248, -.220), (.56, .248, -.042), dark))

    parts = [top, cab]

    # Adjacent closed wooden drawer fronts & silver bar handles (51 cm column spacing)
    for yc in (-1.02, -.51, .51, 1.02):
        # Top row drawer front (z = -0.215..-0.055)
        parts.append(K.box(f'dfront_t_{yc:.2f}', (.000, yc - .248, -.215), (.0195, yc + .248, -.055), wood, .002, 1))
        parts.append(K.sweep(f'pull_t_{yc:.2f}', [
            (.000, yc - .055, -.095), (-.024, yc - .055, -.095),
            (-.024, yc + .055, -.095), (.000, yc + .055, -.095)
        ], K.circle(.0045, 10), chrome, up=(0, 0, 1)))
    # Lower drawer/cabinet doors across all columns including under target drawer
    for yc in (-1.02, -.51, 0., .51, 1.02):
        parts.append(K.box(f'dfront_m_{yc:.2f}', (.000, yc - .248, -.420), (.0195, yc + .248, -.222), wood, .002, 1))
        parts.append(K.sweep(f'pull_m_{yc:.2f}', [
            (.000, yc - .055, -.268), (-.024, yc - .055, -.268),
            (-.024, yc + .055, -.268), (.000, yc + .055, -.268)
        ], K.circle(.0045, 10), chrome, up=(0, 0, 1)))
        parts.append(K.box(f'dfront_b_{yc:.2f}', (.000, yc - .248, ground + .08), (.0195, yc + .248, -.428), wood, .002, 1))

    if not with_drawer:
        parts.append(K.box('dfront_t_0', (.000, -.248, -.215), (.0195, .248, -.055), wood, .002, 1))
        parts.append(K.sweep('pull_t_0', [
            (.000, -.055, -.095), (-.024, -.055, -.095),
            (-.024, .055, -.095), (.000, .055, -.095)
        ], K.circle(.0045, 10), chrome, up=(0, 0, 1)))

    # Open hallway background: whiteboard wall behind, tall windows, lounge sofas, floor, ceiling, lights
    parts += [
        K.box('floor', (-2.40, -2.60, ground - .05), (3.40, 2.60, ground), carpet),
        K.box('ceiling', (-2.40, -2.60, 1.95), (3.40, 2.60, 2.02), white),
        K.box('wall_far', (3.32, -2.60, ground), (3.40, 2.60, 1.95), white),
        K.box('wall_l', (-2.40, 2.52, ground), (3.40, 2.60, 1.95), white),
        K.box('wall_r', (-2.40, -2.60, ground), (3.40, -2.52, 1.95), white),
        K.box('wall_back', (-2.40, -2.60, ground), (-2.32, 2.60, 1.95), white),
        # Tall windows on far wall & left wall
        K.box('win_far', (3.28, -.60, ground + .15), (3.32, 2.20, 1.85), win),
        # Dark blue lounge chairs in background
        K.box('sofa_1', (1.75, .15, ground + .01), (2.45, .95, ground + .72), sofa, .03, 2),
        K.box('sofa_2', (1.75, 1.25, ground + .01), (2.45, 2.05, ground + .72), sofa, .03, 2),
        K.box('sofa_3', (1.75, -1.20, ground + .01), (2.45, -.40, ground + .72), sofa, .03, 2),
    ]
    lamp = K.material('wh_lamp', (1., .98, .94), .5, emit=16. if not daylight else 20.)
    for i, (lo, hi) in enumerate((
        ((-.70, -.60, 1.90), (-.10, .00, 1.948)),
        ((.30, -.60, 1.90), (.90, .00, 1.948)),
        ((.30, .40, 1.90), (.90, 1.00, 1.948)),
        ((-.70, .40, 1.90), (-.10, 1.00, 1.948)),
    )):
        parts.append(K.box(f'lamp_{i}', lo, hi, lamp))

    if not with_drawer:
        return parts

    # Sliding wooden drawer (`drawer`): local origin at closed position (0, 0, 0)
    # Front face at x = 0.000..0.0195, y in [-0.244, +0.244], z in [-0.212, -0.056]
    # Subdivide front face so closed finger tips never sink in!
    front = _subdiv_box('drawer', (.000, -.244, -.212), (.0195, .244, -.056), wood, step=.012, r=.002, segments=1)
    pull = K.sweep('dpull', [
        (.000, -.055, -.095), (-.024, -.055, -.095),
        (-.024, .055, -.095), (.000, .055, -.095)
    ], K.circle(.0045, 10), chrome, up=(0, 0, 1))
    # Black interior drawer box (4 walls + bottom, stays clear of bay walls by 6 mm on each side)
    box_l = K.box('dbox_l', (.019, .220, -.208), (.46, .238, -.085), dark)
    box_r = K.box('dbox_r', (.019, -.238, -.208), (.46, -.220, -.085), dark)
    box_b = K.box('dbox_b', (.44, -.238, -.208), (.46, .238, -.085), dark)
    box_f = K.box('dbox_f', (.019, -.238, -.208), (.46, .238, -.195), dark)
    # Two decorative white plastic cutlery handles inside drawer
    k1 = K.box('knife_1', (.08, .06, -.194), (.22, .085, -.176), knife_m, .004, 1)
    k2 = K.box('knife_2', (.08, .12, -.194), (.22, .145, -.176), knife_m, .004, 1)
    # Small white label on top of drawer front
    lbl = K.box('dlabel', (.004, -.03, -.0565), (.016, .03, -.055), label_m)
    drawer = front
    for piece in (pull, box_l, box_r, box_b, box_f, k1, k2, lbl):
        drawer = K.join(drawer, piece)
    parts.append(drawer)

    # Slide along -x: q=0 flush closed, q>0 pulled out toward robot (up to 0.30 m)
    joints = dict(drawer=dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .32], q0=0.))
    return parts, joints


@model
def hall_yellow_cup(r=.0370, foot=.0265, height=.084, wall=.0022, rgb=(.76, .84, .18)):
    """Tapered yellow-green plastic tumbler cup (IKEA Kalas size: 7.4 cm mouth, 5.3 cm foot, 8.4 cm tall) with dense rim mesh (<=4 mm vertices) for clean rim pinch."""
    mat = K.material('wyc_mat', rgb, .24)
    # Profile with dense points every ~4 mm along outer & inner walls and rounded lip
    prof = [(0., 0.), (.016, 0.), (foot, 0.), (foot + .001, .004)]
    n_side = 24
    for i in range(1, n_side):
        f = i / n_side
        prof.append((foot + (r - foot) * f, .004 + (height - .008) * f))
    # Rolled rim ~3.8 mm thick
    prof += [(r + .0004, height - .002), (r - .0004, height), (r - wall + .0004, height), (r - wall, height - .002)]
    for i in range(n_side - 1, 0, -1):
        f = i / n_side
        prof.append((foot - wall + (r - foot) * f, .006 + (height - .010) * f))
    prof += [(foot - wall, .006), (.015, .006), (0., .006)]
    return [K.revolve('cup', prof, mat, 64)]


@model
def orange_btn():
    """Black square push-button box with orange dome button (11 x 11 x 11.5 cm, common WEIRD lab prop)."""
    blk = K.material('wob_blk', (.09, .09, .10), .30)
    org = K.material('wob_org', (.88, .30, .06), .22)
    base = K.box('btn_base', (-.055, -.055, 0.), (.055, .055, .072), blk, .005, 2)
    dome = K.revolve('btn_dome', [
        (0, .070), (.042, .070), (.044, .084), (.040, .098), (.030, .110), (.016, .116), (0, .118)
    ], org, 32)
    return [K.join(base, dome)]


@model
def tan_basket(r=.090, foot=.064, height=.062, narrow=1.):
    """Woven tan wicker basket. narrow < 1: oval, that much narrower along y."""
    tan = K.material('wbk_tan', (.66, .52, .30), .75)
    prof = [
        (0, 0), (foot, 0), (foot + .008, .012), (r - .006, height - .012),
        (r, height), (r - .007, height), (r - .012, height - .012),
        (foot - .006, .008), (0, .007),
    ]
    ob = K.revolve('basket', prof, tan, 36)
    for v in ob.data.vertices if narrow != 1. else ():
        v.co.y *= narrow
    return [ob]
