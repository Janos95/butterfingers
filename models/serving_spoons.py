"""IRIS office tables, markers, black spoon, grey bowl, and ceramic mug .

Dimensions measured from calibrated DROID room cameras on IRIS+7dfa2da3 (2023-04-18, 2023-04-27, 2023-06-07).
All meshes are closed watertight solids with dense 4-5 mm rings on gripped faces and cut_up() on static furniture/rooms.
"""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import slab
from models.lab_tableware import _oak_ply, _weave, cut_up
from models.kitchen_island import gather
from models.kit import TEX, model


def _doily_ring(name, center, r, z0, t, mat):
    """Thin scalloped white paper doily mat flush on the tablecloth."""
    n = 64
    pts = [(center[0] + (r * (1 + .035 * sin(16 * 2 * pi * k / n))) * cos(2 * pi * k / n),
            center[1] + (r * (1 + .035 * sin(16 * 2 * pi * k / n))) * sin(2 * pi * k / n)) for k in range(n)]
    return K.extrude(name, pts, z0, z0 + t, mat)


@model
def serving_black_spoon(length=.192, grip_w=.0125, grip_h=.0095):
    """Matte-black serving/soup spoon lying flat on z = 0 (+x toward bowl, -x toward handle tail, origin centered).

    Dense 4 mm cross-section stations along the gripped neck/handle with flat vertical sides prevent jaw flipping or sinking.
    """
    black = K.material('serving_spoon_black', (.025, .025, .028), .28)
    # Parametric loft from handle tail (-length/2) to spoon bowl tip (+length/2)
    # Cross-section: 16-point superellipse (flat vertical sides on handle/neck) at every ~4 mm station
    xs = np.concatenate([
        np.linspace(-length / 2, .048, 36),              # handle + neck every ~4 mm
        np.linspace(.052, length / 2, 14),               # spoon bowl every ~3.5 mm
    ])
    rings = []
    for x in xs:
        if x <= .048:
            # Handle widens gently from tail (10 mm) to mid-handle (12.5 mm) and flat-sided neck (12.5 mm)
            u = (x + length / 2) / (.048 + length / 2)
            hw = .0050 + .0014 * sin(pi * min(1., u * 1.1))
            if -.005 <= x <= .048:
                hw = grip_w / 2
            hh = grip_h / 2
            zc = hh + .0002
            ring = []
            for k in range(16):
                a = 2 * pi * k / 16
                ca, sa = cos(a), sin(a)
                # Superellipse (p=0.55) gives crisp flat vertical walls so parallel jaws hold the spoon level
                yc = hw * (abs(ca) ** .55) * (1 if ca >= 0 else -1)
                zz = zc + hh * (abs(sa) ** .55) * (1 if sa >= 0 else -1)
                ring.append((float(x), float(yc), float(zz)))
            rings.append(ring)
        else:
            # Shallow concave-looking closed spoon bowl (up to 36 mm wide, 11 mm tall)
            u = (x - .048) / (length / 2 - .048)         # 0 .. 1
            s = sin(pi * u) ** .72
            hw = max(.0022, .0180 * s)
            z_bot = .0002 + .0040 * (1 - s)
            z_top = z_bot + .0060 + .0040 * s
            zc = (z_bot + z_top) / 2
            hh = (z_top - z_bot) / 2
            ring = []
            for k in range(16):
                a = 2 * pi * k / 16
                # Slight dish depression on top middle of bowl
                dz = -.0018 * s * max(0., sin(a)) ** 2
                ring.append((float(x), float(hw * cos(a)), float(zc + hh * sin(a) + dz)))
            rings.append(ring)
    # Cap both ends cleanly with tiny end rings
    x0, x1 = float(xs[0]) - .0012, float(xs[-1]) + .0012
    c0 = [(x0, .0006 * cos(2 * pi * k / 16), grip_h / 2 + .0002 + .0006 * sin(2 * pi * k / 16)) for k in range(16)]
    c1 = [(x1, .0006 * cos(2 * pi * k / 16), .0075 + .0006 * sin(2 * pi * k / 16)) for k in range(16)]
    spoon = K.loft('serving_black_spoon', [c0] + rings + [c1], black)
    return [spoon]


@model
def serving_spoon(length=.250, grip_w=.0125, thick=.0095):
    """The same black spoon measured with both cameras fitted together: 250 mm long, a bowl of 80 x 58 mm that stands on the table, its rim 15 mm up; the handle lies on its tail and climbs to the
    neck, whose middle is 9 to 12 mm up. +x toward the bowl, origin half way along, z = 0 the table. Flat upright sides where jaws hold it."""
    black = K.material('serving_spoon_black', (.025, .025, .028), .28)
    n, neck, top, wall = 24, .043, .0150, .0026
    turn = [2 * pi * k / n for k in range(n)]
    def handle(x):
        u = x + length / 2
        z = np.interp(u, [0, .06, .10, .125, .145, .155, .168], [.0052, .0052, .0056, .0068, .0092, .0108, .0128])
        hw, hh = np.interp(u, [0, .02, .12, .14, .168], [.0060, .0068, .0066, grip_w / 2, .0085]), np.interp(u, [0, .15, .168], [thick / 2, thick / 2, .0030])
        return [(x, hw * np.sign(cos(a)) * abs(cos(a)) ** .55, z + hh * np.sign(sin(a)) * abs(sin(a)) ** .55) for a in turn]
    def bowl(x):
        u = np.clip((x - neck) / (length / 2 - neck), 0, 1)
        s = (1 - (2 * u ** .85 - 1) ** 2) ** .5
        hw, deep = .0085 + .0205 * s if u < .5 else .0290 * max(s, .10), max((top - .0002) * s ** .8, .0035)
        ring = []
        for a in turn:
            inner = sin(a) > 1e-6
            w, d = (max(hw - wall, .001), max(deep - wall, .0005)) if inner else (hw, deep)
            ring.append((x, w * cos(a), top - d * abs(sin(a))))
        return ring
    rings = [handle(x) for x in np.linspace(-length / 2, neck, 44)] + [bowl(x) for x in np.linspace(neck + .005, length / 2, 20)]
    ends = [[(x, .0006 * cos(a), z + .0006 * sin(a)) for a in turn] for x, z in ((-length / 2 - .0012, .0052), (length / 2 + .0012, top - .0018))]
    return [K.loft('serving_spoon', [[tuple(map(float, p)) for p in r] for r in [ends[0]] + rings + [ends[1]]], black)]


@model
def wide_white_marker(r=.0094, length=.127, green=False):
    """Thick whiteboard marker (18.8 mm wide, 127 mm long) lying along +x with cap at +x, resting on z = 0.

    Dense 4 mm rings along the barrel & cap keep jaw contact crisp; a subtle flat side ridge prevents endless rolling.
    """
    body_m = K.material('serving_mkr_white', (.88, .88, .86), .28)
    cap_rgb = (.04, .34, .20) if green else (.03, .03, .035)
    cap_m = K.material('serving_mkr_green' if green else 'serving_mkr_black', cap_rgb, .30)
    a, b = -length / 2, length / 2
    cap_x = b - .036
    # Dense 4 mm stations along axis z (revolved, then rotated +90 about y so axis lies along +x)
    zs = list(np.linspace(a + .004, cap_x - .002, 22)) + list(np.linspace(cap_x + .001, b - .004, 9))
    line = [(0, a), (r - .0018, a), (r - .0004, a + .0015)]
    for z in zs:
        rad = r if z >= cap_x else r - .0003
        line.append((float(rad), float(z)))
    line += [(r - .0015, b - .0012), (r - .0030, b), (0, b)]
    ob = K.revolve('serving_marker', line, body_m, 32)
    K.paint(ob, cap_m, lambda c, n: c.z > cap_x - .0005)
    if green:
        # Green end plug + label band like Expo green dry-erase marker
        K.paint(ob, cap_m, lambda c, n: c.z < a + .012 or (-.025 < c.z < .018))
    ob = K.move(ob, (0., 0., r), (0., 90., 0.))
    ob.name = 'serving_marker'
    return [ob]


@model
def serving_grey_bowl(r=.082, height=.068, wall=.0055, foot=.052):
    """Matte light-grey round bowl (164 mm wide, 68 mm tall; z = 0 bottom; 10 mm thick base)."""
    grey = K.material('serving_bowl_grey', (.48, .50, .52), .32)
    inside = K.smooth([(0, .010), (.038, .0105), (.058, .014), (.068, .032), (.073, .050), (r - wall - .0003, height - .004)], 5)
    lip = [(r - wall - .0003, height - .0018), (r - wall * .5, height), (r, height - .0018)]
    outside = K.smooth([(r, height - .004), (r - .003, .048), (.072, .028), (.062, .012), (foot + .002, .003)], 5)
    base = [(foot, 0.), (0., 0.)]
    line = [(0., .010)] + [tuple(p) for p in inside[1:]] + lip + [tuple(p) for p in outside] + base
    return [K.revolve('serving_grey_bowl', line, grey, 64)]


@model
def serving_white_mug(r=.043, height=.098, wall=.0075):
    """White ceramic mug (86 mm outer diameter, 98 mm tall, 7.5 mm rim wall with 4 mm vertical rings, D-handle on -y)."""
    white = K.material('serving_mug_white', (.82, .82, .80), .18)
    # Dense 4 mm vertical rings on top 36 mm of both inner and outer wall so rim grasps never sink in
    in_z = list(np.linspace(.012, height - .003, 18))
    out_z = list(np.linspace(height - .003, .006, 18))
    ri = r - wall
    line = [(0., .012), (ri - .004, .012)]
    for z in in_z:
        line.append((float(ri), float(z)))
    line += [(ri + wall * .25, height - .0005), (ri + wall * .5, height), (r - wall * .25, height - .0005)]
    for z in out_z:
        line.append((float(r), float(z)))
    line += [(r - .003, 0.), (0., 0.)]
    cup = K.revolve('serving_mug', line, white, 48)
    # Closed solid D-handle on -y side (disjoint by 0.2 mm before join -> clean closed)
    h_parts = [
        K.box('h_top', (-.0055, -r - .028, height - .022), (.0055, -r + .002, height - .011), white, .002, 1),
        K.box('h_bot', (-.0055, -r - .028, .022), (.0055, -r + .002, .033), white, .002, 1),
        K.box('h_out', (-.0055, -r - .030, .022), (.0055, -r - .019, height - .011), white, .002, 1),
    ]
    mug = gather([cup] + h_parts, 'serving_white_mug')
    return [mug]


@model
def white_meeting_room(table_z=-.218, ground=-.92, yaw=-10., again=False):
    """IRIS conference room with two white meeting tables, small whiteboard, cutlery holder, and green sponge.
    again: tables and things where both cameras, fitted together, see them, a third table and the cup with the black lid."""
    white = K.material('serving_tbl_white', (.84, .85, .86), .28)
    frame = K.material('serving_wb_frame', (.62, .64, .66), .30, .7)
    dark = K.material('serving_dark_trim', (.06, .06, .07), .45)
    green = K.material('serving_sponge_g', (.14, .62, .22), .75)
    wall = K.material('serving_meet_wall', (.42, .43, .42), .85)
    floor = K.material('serving_meet_floor', (.20, .20, .22), .85)
    ceil = K.material('serving_meet_ceil', (.80, .80, .80), .9)
    lamp = K.material('serving_meet_lamp', (1., .98, .95), .4, emit=22.)

    g, h = ground, 1.55
    parts = [
        # Main white conference table (z = table_z top, level in sim frame)
        K.box('table_main', (.22, -.82, table_z - .030), (1.18, .18, table_z), white, .005, 2),
        # Adjacent white table to the left (+y)
        K.box('table_left', (.22, .195, table_z - .030), (1.18, .92, table_z), white, .005, 2),
        # Table legs
        K.box('leg_0', (.30, -.76, g), (.35, -.71, table_z - .0304), dark),
        K.box('leg_1', (1.10, -.76, g), (1.15, -.71, table_z - .0304), dark),
        K.box('leg_2', (.30, .12, g), (.35, .17, table_z - .0304), dark),
        K.box('leg_3', (1.10, .12, g), (1.15, .17, table_z - .0304), dark),
        # Background props on the main table (all clear of spoon motion!)
        K.move(K.box('wb_border', (-.145, -.105, .0005), (.145, .105, .0065), frame, .001, 1), (.52, -.34, table_z), (0., 0., -36.)),
        K.move(K.box('whiteboard', (-.136, -.096, .0070), (.136, .096, .0115), white, .001, 1), (.52, -.34, table_z), (0., 0., -36.)),
        K.move(K.box('cutlery_box', (-.045, -.12, .0003), (.045, .12, .080), dark, .003, 1), (.62, -.56, table_z), (0., 0., -36.)),
        K.move(K.box('green_sponge', (-.045, -.025, .0003), (.045, .025, .022), green, .002, 1), (.63, .14, table_z), (0., 0., -15.)),
        # Room enclosure + ceiling lights
        K.box('floor', (-1.8, -2.0, g - .08), (2.4, 2.0, g), floor),
        K.box('ceiling', (-1.8, -2.0, h), (2.4, 2.0, h + .08), ceil),
        K.box('wall_px', (2.30, -2.0, g), (2.40, 2.0, h), wall),
        K.box('wall_nx', (-1.80, -2.0, g), (-1.70, 2.0, h), wall),
        K.box('wall_py', (-1.7, 1.90, g), (2.3, 2.00, h), wall),
        K.box('wall_ny', (-1.7, -2.00, g), (2.3, -1.90, h), wall),
        K.box('lamp_0', (.1, -.6, h - .03), (1.1, .6, h - .0005), lamp),
        K.box('lamp_1', (-1.0, -.5, h - .03), (-.2, .5, h - .0005), lamp),
    ]
    if again:
        cup = K.material('serving_cup', (.62, .64, .70), .5)
        keep = [ob for ob in parts if ob.name.split('.')[0] in ('floor', 'ceiling', 'wall_px', 'wall_nx', 'wall_py', 'wall_ny', 'lamp_0', 'lamp_1')]
        tables = []
        for i, k in enumerate((0, 1, -1)):               # 885 x 925 mm each, turned by -3.7 degrees, 1.5 cm apart
            at = (.7115 + .0645 * .94 * k, -.225 + .998 * .94 * k, table_z)
            tables += [K.move(K.box(f'table_{i}', (-.4425, -.4625, -.030), (.4425, .4625, 0), white, .005, 2), at, (0, 0, -3.7))]
            tables += [K.move(K.box(f'leg_{i}_{x}_{y}', (.36 * x - .025, .38 * y - .025, g - table_z), (.36 * x + .025, .38 * y + .025, -.0304), dark), at, (0, 0, -3.7)) for x in (-1, 1) for y in (-1, 1)]
        parts = keep + tables + [
            K.move(K.box('board_frame', (-.1745, -.1345, .0005), (.1745, .1345, .0065), frame, .001, 1), (.5235, -.3375, table_z), (0, 0, 82.)),
            K.move(K.box('board_white', (-.1665, -.1265, .0070), (.1665, .1265, .0085), white, .0005, 1), (.5235, -.3375, table_z), (0, 0, 82.)),
            K.move(K.box('holder', (-.036, -.118, .0003), (.036, .118, .085), dark, .006, 2), (.700, -.518, table_z), (0, 0, -41.2)),
            K.move(K.box('eraser', (-.048, -.0237, .0003), (.048, .0237, .022), green, .002, 1), (.685, .162, table_z), (0, 0, -45.7)),
            K.move(K.revolve('paper_cup', [(0, 0), (.027, 0), (.038, .088), (0, .088)], cup, 32), (.550, .190, table_z + .0003)),
            K.move(K.revolve('cup_lid', [(0, 0), (.041, 0), (.041, .010), (.036, .017), (0, .017)], dark, 32), (.550, .190, table_z + .0885)),
        ]
    return cut_up(parts)


@model
def blue_round_table(r=.37, ground=-.78):
    """Round table covered in a dark-blue woven tablecloth (z = 0 top, origin at table center)."""
    blue = K.material('serving_cloth_blue', rough=.92, image=_weave(TEX / 'serving_blue_cloth.jpg', [.10, .16, .30], [.06, .10, .20], 8))
    parts = [
        K.extrude('table_top', K.circle(r, 64), -.040, 0., blue, .006, 2),
        K.extrude('table_skirt', K.circle(r - .002, 48), ground + .06, -.0404, blue),
    ]
    return cut_up(parts)


@model
def yellow_room(ground=-.86):
    """Bright IRIS office corner with yellow back wall, whiteboard, wooden stool, and dark grey carpet."""
    yellow = K.material('serving_wall_yellow', (.76, .58, .08), .80)
    wall = K.material('serving_wall_offwhite', (.78, .77, .74), .85)
    wb = K.material('serving_wb_big', (.88, .90, .92), .30)
    floor = K.material('serving_carpet', (.22, .22, .24), .90)
    orange = K.material('serving_tile_orange', (.72, .28, .06), .85)
    wood = K.material('serving_stool_wood', (.46, .36, .20), .45)
    ceil = K.material('serving_ceil_y', (.88, .88, .86), .9)
    lamp = K.material('serving_lamp_y', (1., .98, .94), .4, emit=20.)

    g, h = ground, 1.60
    parts = [
        K.box('floor', (-1.8, -1.8, g - .08), (2.2, 1.8, g), floor),
        K.box('orange_mat', (.55, -.95, g + .004), (1.35, -.35, g + .009), orange),
        K.box('ceiling', (-1.8, -1.8, h), (2.2, 1.8, h + .08), ceil),
        K.box('wall_px', (2.10, -1.8, g), (2.20, 1.8, h), wall),
        K.box('wall_nx', (-1.80, -1.8, g), (-1.70, 1.8, h), wall),
        K.box('wall_ny', (-1.7, -1.80, g), (2.1, -1.70, h), yellow),
        K.box('wall_py', (-1.7, 1.70, g), (2.1, 1.80, h), wall),
        K.box('wall_wb', (.1, -1.688, .15), (1.9, -1.674, 1.15), wb),
        # Wooden stool to the right-back of the round table
        K.move(K.extrude('stool_top', K.circle(.17, 28), -.025, 0., wood, .003, 1), (1.30, -.38, -.28)),
        K.move(K.extrude('stool_leg', K.circle(.06, 16), g, -.306, wood), (1.30, -.38, 0.)),
        K.box('lamp_0', (-.2, -.6, h - .03), (1.0, .6, h - .0005), lamp),
        K.box('lamp_1', (-1.2, -.4, h - .03), (-.4, .4, h - .0005), lamp),
    ]
    return cut_up(parts)


@model
def serving_wood_table(ground=-.66):
    """Light natural wood corner table with flat white paper doily and folded dark-blue cloth off to the side.

    z = 0 is the tabletop; origin (0, 0, 0) is near table center.
    """
    oak = K.material('serving_wood_oak', rough=.35, image=_oak_ply(TEX / 'oak_ply.jpg'))
    dark = K.material('serving_wood_leg', (.06, .06, .07), .45)
    doily = K.material('serving_doily_w', (.92, .92, .91), .70)
    blue = K.material('serving_cloth_d', rough=.95, image=_weave(TEX / 'serving_blue_cloth.jpg', [.07, .11, .22], [.04, .07, .14], 8))
    parts = [
        slab('wood_top', (-.34, -.62, -.028), (.42, .92, 0.), oak, .9, .003, 1),
        K.box('leg_0', (-.30, -.56, ground), (-.25, -.51, -.0284), dark),
        K.box('leg_1', (.31, -.56, ground), (.36, -.51, -.0284), dark),
        K.box('leg_2', (-.30, .82, ground), (-.25, .87, -.0284), dark),
        K.box('leg_3', (.31, .82, ground), (.36, .87, -.0284), dark),
        # Flat thin white doily mat on table (clear of bowl & marker)
        _doily_ring('doily', (.02, .22), .12, .0020, .0015, doily),
        # Folded dark-blue cloth off to the back-right (+x, -y/+y edge, clear of hand path!)
        K.box('cloth_fold', (.18, -.28, .0020), (.40, .14, .024), blue, .008, 2),
    ]
    return cut_up(parts)


@model
def wood_corner_room(ground=-.92):
    """IRIS office corner around the wood table: brown cork pinboard on wall, grey walls, dark carpet with orange tiles."""
    wall = K.material('serving_cor_wall', (.68, .68, .66), .85)
    cork = K.material('serving_cork', (.44, .31, .19), .85)
    trim = K.material('serving_cork_trim', (.72, .73, .75), .35, .5)
    floor = K.material('serving_cor_floor', (.18, .18, .20), .90)
    orange = K.material('serving_cor_orange', (.76, .34, .06), .85)
    ceil = K.material('serving_cor_ceil', (.86, .86, .84), .9)
    lamp = K.material('serving_cor_lamp', (1., .98, .95), .4, emit=20.)

    g, h = ground, 1.55
    parts = [
        K.box('floor', (-1.8, -1.8, g - .08), (2.2, 2.0, g), floor),
        K.box('tile_o1', (.2, -.7, g + .004), (.7, -.2, g + .009), orange),
        K.box('tile_o2', (-.4, .4, g + .004), (.1, .9, g + .009), orange),
        K.box('ceiling', (-1.8, -1.8, h), (2.2, 2.0, h + .08), ceil),
        K.box('wall_px', (1.28, -1.8, g), (1.38, 2.0, h), wall),
        K.box('wall_nx', (-1.80, -1.8, g), (-1.70, 2.0, h), wall),
        K.box('wall_py', (-1.7, 1.90, g), (1.3, 2.00, h), wall),
        K.box('wall_ny', (-1.7, -1.80, g), (1.3, -1.70, h), wall),
        # Large brown cork pinboard on the +x wall behind the table
        K.box('cork_board', (1.248, -.90, -.12), (1.268, .90, .82), cork),
        K.box('cork_frame', (1.244, -.92, -.14), (1.268, .92, -.122), trim),
        K.box('lamp_0', (-.2, -.6, h - .03), (.9, .6, h - .0005), lamp),
        K.box('lamp_1', (-1.2, -.4, h - .03), (-.4, .4, h - .0005), lamp),
    ]
    return cut_up(parts)


@model
def doily_table(ground=-.76, left_xy=(-.14, -.06), right_xy=(.16, .00), far_xy=(.16, .32)):
    """Dark-blue cloth-covered table with three bright white scalloped paper mats (doilies) flush on top (z = 0 top)."""
    blue = K.material('serving_d_cloth', rough=.92, image=_weave(TEX / 'serving_blue_cloth.jpg', [.09, .14, .28], [.05, .09, .18], 8))
    doily = K.material('serving_d_doily', (.92, .92, .91), .68)
    dark = K.material('serving_d_leg', (.06, .06, .07), .45)
    parts = [
        K.box('cloth_top', (-.42, -.34, -.032), (.48, .58, 0.), blue, .006, 2),
        K.box('leg_0', (-.36, -.28, ground), (-.31, -.23, -.0324), dark),
        K.box('leg_1', (.40, -.28, ground), (.45, -.23, -.0324), dark),
        K.box('leg_2', (-.36, .50, ground), (-.31, .55, -.0324), dark),
        K.box('leg_3', (.40, .50, ground), (.45, .55, -.0324), dark),
        _doily_ring('doily_left', left_xy, .115, .0020, .0015, doily),
        _doily_ring('doily_right', right_xy, .115, .0020, .0015, doily),
        _doily_ring('doily_far', far_xy, .105, .0020, .0015, doily),
    ]
    return cut_up(parts)
