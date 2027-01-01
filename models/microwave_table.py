"""(DROID TRI small house: white microwave table, tiled bar, black table, white gas stove).

All loose table objects have z = 0 at their resting bottom (except microwave_glass_lid where z = 0 is the lower
outer rim and its inner centering lip drops to -0.003). All gripped/pushed surfaces have mesh points every
4-5 mm so gripper jaws register contacts cleanly without sinking in.
"""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


@K.model
def microwave_table_room(ground=-.76, x0=-2.2, x1=1.6, y0=-2.0, y1=1.8, h=1.80):
    """TRI small house kitchen room shell: beige walls, tiled floor, white cabinets, bright ceiling lights."""
    beige = K.material('oven_table_wall', (.64, .60, .49), .85)
    ceil = K.material('oven_table_ceil', (.84, .82, .74), .85)
    floor = K.material('oven_table_floor', (.56, .47, .37), .55)
    white = K.material('oven_table_cab_white', (.82, .81, .77), .40)
    tile = K.material('oven_table_counter_tile', (.86, .84, .78), .28)
    wood = K.material('oven_table_frame_wood', (.28, .19, .12), .55)
    art = K.material('oven_table_art_bg', (.58, .66, .76), .50)
    lamp = K.material('oven_table_lamp', (1., .97, .91), .5, emit=9.)
    sky = K.material('oven_table_window_sky', (.92, .96, 1.), .3, emit=4.)
    t = .08
    parts = [
        K.box('floor', (x0 - t, y0 - t, ground - t), (x1 + t, y1 + t, ground), floor),
        K.box('ceiling', (x0 - t, y0 - t, h), (x1 + t, y1 + t, h + t), ceil),
        K.box('lamp_0', (.05, -.50, h - .03), (1.05, .45, h - .001), lamp),
        K.box('lamp_1', (-1.0, -.50, h - .03), (-.10, .60, h - .001), lamp),
        K.box('wall_x1', (x1, y0 - t, ground), (x1 + t, y1 + t, h), beige),
        K.box('wall_x0', (x0 - t, y0 - t, ground), (x0, y1 + t, h), beige),
        K.box('wall_y1', (x0, y1, ground), (x1, y1 + t, h), beige),
        K.box('wall_y0', (x0, y0 - t, ground), (x1, y0, h), beige),
        # White kitchen counter & window along +y wall
        K.box('counter_cab', (x0 + .05, y1 - .56, ground + .001), (x1 - .05, y1 - .005, .10), white),
        K.box('counter_top', (x0 + .05, y1 - .58, .10), (x1 - .05, y1 - .005, .13), tile),
        K.box('window_sky', (-1.2, y1 - .02, .22), (.45, y1 - .001, 1.15), sky),
        # Framed picture on +x wall
        K.box('pic_frame', (x1 - .025, -.45, .42), (x1 - .001, .02, 1.05), wood),
        K.box('pic_inner', (x1 - .028, -.38, .49), (x1 - .025, -.05, .98), art),
        # White fridge on -y side
        K.box('fridge', (.10, y0 + .05, ground + .01), (.82, y0 + .72, .80), white, .012, 2),
    ]
    return parts


@K.model
def microwave_white_table(front=.20, back=1.18, left=.65, right=-.55, ground=-.68):
    """White rectangular folding kitchen table; z = 0 is its top surface."""
    top = K.material('oven_table_wtable_top', (.84, .84, .83), .32)
    leg = K.material('oven_table_wtable_leg', (.06, .05, .05), .50)
    parts = [K.extrude('top', K.rounded_rect((front, right), (back, left), .08, 12), -.028, 0., top, .004, 2)]
    mx = (front + back) / 2.
    for i, y in enumerate((left - .12, right + .12)):
        parts += [
            K.box(f'leg_{i}', (mx - .025, y - .025, ground + .03), (mx + .025, y + .025, -.029), leg),
            K.box(f'foot_{i}', (front + .10, y - .028, ground + .001), (back - .10, y + .028, ground + .03), leg),
        ]
    return parts


@K.model
def white_microwave(width=.513, depth=.348, height=.312, door_w=.420, open_deg=0., proud=.030):
    """White countertop microwave (51.3 x 34.8 x 31.2 cm).

    Local frame: x along front (0 = left/hinge side, width = right/panel side), y into microwave
    (0 = front face, depth = back), z up from table (0 = feet bottom, height = flat top).
    """
    white = K.material('oven_table_mw_white', (.86, .865, .85), .28)
    inside = K.material('oven_table_mw_in', (.65, .66, .64), .38)
    dark = K.material('oven_table_mw_dark', (.08, .09, .10), .35)
    pane = K.material('oven_table_mw_pane', (.42, .44, .45), .18)
    panel_m = K.material('oven_table_mw_panel', (.78, .79, .78), .32)
    foot_m = K.material('oven_table_mw_foot', (.06, .06, .06), .80)
    z0, x1 = .010, door_w + .004
    # Build body from 5 walls around hollow cavity (cavity x in [.030, .375], y in [0, .315], z in [.046, height-.034])
    cw0, cw1, cz0, cz1, cd = .032, .378, .046, height - .034, depth - .028
    parts = [
        K.box('bottom', (0., 0., z0), (width, depth, cz0), white, .003, 1),
        K.box('top', (0., 0., cz1), (width, depth, height), white, .004, 2),
        K.box('left_wall', (0., 0., cz0), (cw0, depth, cz1), white),
        K.box('right_block', (cw1, -proud, z0), (width, depth, height), white, .004, 2),
        K.box('back_wall', (cw0, cd, cz0), (cw1, depth, cz1), inside),
        K.box('panel_face', (x1 + .008, -proud - .001, .025), (width - .008, -proud + .001, height - .015), panel_m),
        K.box('display', (x1 + .018, -proud - .002, height - .070), (width - .018, -proud - .0005, height - .035), dark),
        # Turntable glass plate inside cavity (drawn pale solid)
        K.move(K.extrude('turntable', K.circle(.122, 48), 0., .008, K.material('oven_table_mw_plate', (.72, .75, .74), .22)),
               ((cw0 + cw1) / 2., .155, cz0 + .001)),
    ]
    for i, (fx, fy) in enumerate(((.045, .045), (width - .045, .045), (.045, depth - .045), (width - .045, depth - .045))):
        parts.append(K.move(K.extrude(f'foot_{i}', K.circle(.012, 16), 0., z0, foot_m), (fx, fy, 0.)))
    # Hinged door around left hinge (0, 0, 0) about +z; negative q opens door outward (-y)
    door_outer = K.box('door', (0., -proud, .012), (door_w, -.002, height - .002), white, .005, 2)
    win = K.box('door_win', (.048, -proud - .001, .058), (door_w - .055, -proud + .002, height - .048), pane)
    door_ob = K.join(door_outer, win)
    door_ob.name = 'door'
    joint = dict(joint='hinge', origin=[-.0005, -.0005, 0.], axis=[0., 0., 1.], limits=[-2.05, 0.], q0=radians(-open_deg))
    door_ob.location = joint['origin']
    return parts + [door_ob], {'door': joint}


@K.model
def microwave_scrub_brush(length=.102, width=.040, height=.046):
    """Small white-and-green handheld scrub brush with black grip spine on top, standing on stiff bristles.

    Subdivided every 4.5 mm along the side walls (along +/-x width) where the gripper pinches.
    """
    white = K.material('oven_table_brush_white', (.88, .88, .86), .30)
    green = K.material('oven_table_brush_green', (.22, .62, .26), .42)
    black = K.material('oven_table_brush_black', (.08, .08, .09), .50)
    bristle = K.material('oven_table_brush_bristle', (.78, .84, .76), .85)
    hx, hy = width / 2., length / 2.
    # Stiff green/white bristle base at z in [0, .019]
    bpoly = K.subdivide(K.rounded_rect((-hx * .90, -hy * .90), (hx * .90, hy * .90), .008, 6), .0045)
    bristles = K.extrude('bristles', bpoly, 0., .019, bristle)
    K.paint(bristles, green, lambda c, n: abs(c.x) < hx * .35)
    # Rigid white/green plastic body at z in [.018, .042], subdivided every 4.5 mm on +/-x sides
    poly = K.subdivide(K.rounded_rect((-hx, -hy), (hx, hy), .010, 6), .0045)
    body = K.extrude('brush', poly, .018, .042, white)
    K.paint(body, green, lambda c, n: c.z > .032)
    # Black rubber grip spine along top center
    spine = K.box('spine', (-hx * .48, -hy * .75, .041), (hx * .48, hy * .75, height), black, .002, 2)
    ob = K.join(K.join(bristles, body), spine)
    ob.name = 'brush'
    return [ob]


@K.model
def microwave_black_bowl(r=.074, height=.060, wall=.0048, foot=.044, popcorn=True):
    """Black plastic cereal/snack bowl (~14.8 cm dia x 6.0 cm tall) with dense rim rings (every ~4 mm)."""
    black = K.material('oven_table_bowl_black', (.06, .06, .065), .28)
    pop = K.material('oven_table_popcorn', (.84, .79, .62), .80)
    q = r - wall
    # Dense points along upper outer/inner wall (z from 0.025 to height) every 4 mm
    zs_out = list(np.linspace(.020, height - .003, 10))
    zs_in = list(np.linspace(height - .003, .020, 10))
    def r_at(z):
        t = (z / height) ** .75
        return foot + (r - foot) * t
    prof = (
        [(0, 0), (foot, 0), (foot + .005, .005)]
        + [(r_at(z), z) for z in zs_out]
        + [(r, height - .001), (r - .001, height), (q + .001, height), (q, height - .001)]
        + [(r_at(z) - wall, z) for z in zs_in]
        + [(foot - .004, .006), (0, .006)]
    )
    bowl = K.revolve('bowl', prof, black, 72)
    if popcorn:
        fill = K.move(K.extrude('popcorn', K.circle(foot + .014, 24), .008, .026, pop, .004, 2), (0, 0, 0))
        bowl = K.join(bowl, fill)
        bowl.name = 'bowl'
    return [bowl]


@K.model
def microwave_black_mug(r=.045, height=.106, wall=.0045):
    """Black ceramic mug (~9 cm dia x 10.6 cm tall) with olive-green interior."""
    black = K.material('oven_table_mug_black', (.05, .05, .055), .30)
    green = K.material('oven_table_mug_green', (.20, .30, .06), .26)
    q = r - wall
    prof = [
        (0, 0), (r - .008, 0), (r, .014), (r, height - .006), (r - .002, height),
        (q + .001, height), (q, height - .006), (q, .008), (0, .008),
    ]
    mug = K.revolve('mug', prof, black, 48)
    K.paint(mug, green, lambda c, n: (c.x * n.x + c.y * n.y < -.01 or n.z > .6) and c.z > .006)
    path = K.smooth([(r - .002, 0, .082), (r + .022, 0, .080), (r + .028, 0, .054), (r + .020, 0, .025), (r - .002, 0, .022)], 5)
    mug = K.join(mug, K.sweep('handle', path, K.circle(.0055, 10), black, (0, 1, 0)))
    mug.name = 'mug'
    return [mug]


@K.model
def tall_soap_bottle(r=.028, height=.175):
    """Tall blue translucent-looking soap bottle on microwave top."""
    blue = K.material('oven_table_soap_blue', (.24, .58, .74), .24)
    cap = K.material('oven_table_soap_cap', (.08, .08, .09), .40)
    prof = [(0, 0), (r, 0), (r, height * .72), (r * .45, height * .84), (r * .45, height * .92), (r * .38, height), (0, height)]
    ob = K.revolve('bottle', prof, blue, 32)
    K.paint(ob, cap, lambda c, n: c.z > height * .86)
    return [ob]


@K.model
def white_tiled_bar(size=(.68, 1.35), ground=-.76):
    """Glossy white-tiled kitchen peninsula bar; z = 0 is the tile top surface."""
    tile = K.material('oven_table_bar_tile', (.88, .88, .86), .18)
    base = K.material('oven_table_bar_base', (.80, .80, .78), .45)
    lx, ly = size[0] / 2., size[1] / 2.
    return [
        K.box('top', (-lx, -ly, -.035), (lx, ly, 0.), tile, .004, 2),
        K.box('cabinet', (-lx + .03, -ly + .03, ground), (lx - .03, ly - .03, -.035), base),
    ]


@K.model
def electric_kettle(r_bot=.078, r_top=.066, height=.215):
    """Cordless black-and-glass electric kettle (drawn solid, dense rings every 5 mm on pushed body)."""
    black = K.material('oven_table_kettle_black', (.06, .06, .065), .28)
    glass = K.material('oven_table_kettle_glass', (.38, .40, .42), .14)
    steel = K.material('oven_table_kettle_steel', (.70, .71, .72), .22, .85)
    zs = list(np.linspace(.005, height - .015, 36))
    def r_at(z):
        t = z / height
        return r_bot + (r_top - r_bot) * t
    prof = [(0, 0), (r_bot - .004, 0)] + [(r_at(z), z) for z in zs] + [(r_top - .003, height), (0, height)]
    body = K.revolve('kettle', prof, black, 72)
    K.paint(body, glass, lambda c, n: .042 < c.z < height - .036)
    K.paint(body, steel, lambda c, n: .028 < c.z <= .042)
    # D-handle at +y (out of the way of -x push, matching video!)
    path = K.smooth([
        (0, r_top - .004, height - .025),
        (0, r_top + .038, height - .030),
        (0, r_bot + .042, height * .45),
        (0, r_bot + .032, .055),
        (0, r_bot - .004, .048),
    ], 6)
    sec = [(a * .009, b * .013) for a, b in K.circle(1., 14)]
    kettle = K.join(body, K.sweep('handle', path, sec, black, (1, 0, 0)))
    kettle.name = 'kettle'
    return [kettle]


@K.model
def paper_towel_roll(r=.062, length=.275):
    """White paper towel roll lying on its side along y (z=0 at bottom)."""
    paper = K.material('oven_table_ptowel', (.90, .90, .88), .90)
    core = K.material('oven_table_ptowel_core', (.48, .38, .28), .85)
    ob = K.revolve('roll', [(0, .002), (.020, .002), (.020, 0), (r, 0), (r, length), (.020, length), (.020, length - .002), (0, length - .002)], paper, 36)
    K.paint(ob, core, lambda c, n: np.hypot(c.x, c.y) < .024)
    return [K.move(ob, (0, length / 2., r), (90, 0, 0))]


@K.model
def microwave_spice_jar(r=.023, height=.090):
    """Small glass spice jar with dark lid."""
    body_m = K.material('oven_table_spice_body', (.36, .34, .30), .30)
    cap_m = K.material('oven_table_spice_cap', (.08, .08, .09), .40)
    ob = K.revolve('jar', [(0, 0), (r, 0), (r, height - .018), (r * .82, height - .014), (r * .82, height), (0, height)], body_m, 28)
    K.paint(ob, cap_m, lambda c, n: c.z > height - .016)
    return [ob]


@K.model
def narrow_black_table(size=(.50, 1.05), ground=-.73):
    """Narrow matte-black kitchen table beside the gas stove; z = 0 is its top surface."""
    black = K.material('oven_table_btable', (.06, .06, .065), .55)
    lx, ly = size[0] / 2., size[1] / 2.
    parts = [K.box('top', (-lx, -ly, -.026), (lx, ly, 0.), black, .003, 1)]
    for i, (x, y) in enumerate(((-lx + .04, -ly + .04), (lx - .04, -ly + .04), (-lx + .04, ly - .04), (lx - .04, ly - .04))):
        parts.append(K.box(f'leg_{i}', (x - .02, y - .02, ground), (x + .02, y + .02, -.026), black))
    return parts


@K.model
def wood_bowl(r_bot=.075, r_top=.150, height=.130, wall=.010, bottom=.013):
    """Large open flared wooden salad bowl (~28.4 cm rim dia x 11.8 cm tall)."""
    wood = K.material('oven_table_wbowl_wood', (.56, .40, .22), .48)
    stripe = K.material('oven_table_wbowl_dark', (.14, .09, .05), .50)
    prof = [
        (0, 0), (r_bot, 0), (r_bot + .018, .018), (r_bot + .045, .055), (r_top, height - .004),
        (r_top, height), (r_top - wall, height), (r_bot + .045 - wall, .055),
        (r_bot + .014 - wall, bottom + .006), (r_bot - .012, bottom), (0, bottom),
    ]
    bowl = K.revolve('bowl', prof, wood, 64)
    K.paint(bowl, stripe, lambda c, n: c.z < .055 and np.hypot(c.x, c.y) > r_bot + .005 and (int(np.arctan2(c.y, c.x) * 6 / pi) % 2 == 0))
    return [bowl]


@K.model
def microwave_yellow_can(r=.0285, height=.158):
    """Slim yellow-and-black aluminum beverage can (57 mm dia x 158 mm tall) with dense rings every 4.5 mm."""
    yellow = K.material('oven_table_can_yellow', (.84, .76, .10), .28, .25)
    black = K.material('oven_table_can_black', (.10, .10, .11), .32)
    alu = K.material('oven_table_can_alu', (.74, .75, .76), .24, .85)
    zs = list(np.linspace(.012, height - .016, 30))
    prof = (
        [(0, .003), (r - .006, .003), (r - .004, 0.), (r - .001, .007)]
        + [(r, z) for z in zs]
        + [(r - .005, height - .004), (r - .005, height), (r - .007, height), (r - .008, height - .003), (0, height - .003)]
    )
    can = K.revolve('can', prof, yellow, 64)
    K.paint(can, alu, lambda c, n: c.z > height - .014 or c.z < .010)
    K.paint(can, black, lambda c, n: .045 < c.z < .110 and c.x > 0.)
    return [can]


@K.model
def placemat(size=(.30, .42), thick=.0025):
    """Grey woven rectangular placemat lying flat on the black table."""
    grey = K.material('placemat', (.44, .44, .43), .88)
    lx, ly = size[0] / 2., size[1] / 2.
    return [K.box('mat', (-lx, -ly, 0.), (lx, ly, thick), grey)]


@K.model
def white_gas_stove(width=.76, depth=.66, ground=-.864):
    """White range with four gas burners, measured in stove_lid_on_pot. z = 0: top of the wires a pan stands on; x = 0: front edge, y = 0: middle.

    Two sunk dark trays, over each burner four bent wires (5.6 mm) that carry the pan, 38 mm above the white top."""
    white = K.material('oven_table_stove_white', (.87, .87, .85), .25)
    dark = K.material('oven_table_stove_grate', (.13, .125, .12), .45)
    wire = K.material('oven_table_stove_wire', (.30, .29, .28), .32, .75)
    grey = K.material('oven_table_stove_print', (.45, .47, .50), .5)
    lcd = K.material('oven_table_stove_lcd', (.03, .16, .10), .2, emit=.15)
    ly, top, q = width/2., -.038, .0028
    parts = [K.box('body', (0., -ly, ground), (depth, ly, top), white, .010, 3),
             K.extrude('back',
                       [(.488, top-.004), (depth, top-.004), (depth, .235), (.570, .235), (.558, .230), (.5345, .158), (.505, .050), (.494, -.010)],
                       -ly, ly, white, axes='xzy')]
    for side, y in enumerate((-.194, .194)):
        parts.append(K.box(f'tray_{side}', (.055, y-.1005, top-.003), (.475, y+.1005, top+.003), dark, .002, 1))
        for x0, x1 in ((.0565, .4735),):                          # the rim of the tray is a wire too
            for k, (a, b) in enumerate((((x0, y-.099), (x1, y-.099)), ((x0, y+.099), (x1, y+.099)),
                                        ((x0, y-.099), (x0, y+.099)), ((x1, y-.099), (x1, y+.099)))):
                parts.append(K.sweep(f'rim_{side}{k}', [(*a, top+.004), (*b, top+.004)], K.circle(.0025, 6), wire, (0, 0, 1)))
        for end, x in enumerate((.161, .369)):
            parts.append(K.revolve(f'burner_{side}{end}', [(0, 0), (.042, 0), (.042, .006), (.030, .010), (.030, .017), (0, .017)], dark, 24))
            K.move(parts[-1], (x, y, top+.001))
            for k in range(4):
                c, n = cos(pi/2*k), sin(pi/2*k)
                turn = lambda px, py: (x+c*px-n*py, y+n*px+c*py)                     # noqa: E731
                feet = (-.098, .096), (.004, .096)
                bent = [feet[0], (-.055, .060), (-.018, .030), (-.004, .0225), (.004, .032), (.005, .060), feet[1]]
                path = [(*turn(*p), -q) for p in K.smooth(bent, 5)]
                parts.append(K.sweep(f'wire_{side}{end}{k}', path, K.circle(q, 8), wire, (0, 0, 1)))
                for j, f in enumerate(feet):
                    parts.append(K.sweep(f'leg_{side}{end}{k}{j}', [(*turn(*f), top+.002), (*turn(*f), -q)], K.circle(q, 8), wire, (1, 0, 0)))
    face = lambda y, z: (.5345+(z-.158)*.327, y, z)                                 # noqa: E731
    def plate(name, y0, y1, z0, z1, mat, up=.0015):
        a, b = face(0, z0)[0], face(0, z1)[0]
        parts.append(K.extrude(name, [(a+.002, z0), (b+.002, z1), (b-up, z1), (a-up, z0)][::-1], y0, y1, mat, axes='xzy'))
    plate('lcd', .039, .081, .158, .178, lcd)
    for k in range(3):
        for j, y in enumerate((.112, .096, .022, .006)):
            plate(f'key_{k}{j}', y-.006, y+.006, .150+.013*k, .159+.013*k, grey)
    knob = K.revolve('knob', [(0, 0), (.024, 0), (.021, .018), (0, .018)], white, 32)
    parts.append(K.move(knob, face(-.058, .165), (0, -72, 0)) or knob)
    for k, y in enumerate((-.29, -.19, .19, .29)):
        ob = K.revolve(f'tap_{k}', [(0, 0), (.022, 0), (.019, .030), (0, .030)], white, 24)
        K.move(ob, (.001, y, -.090), (0, -90, 0))
        parts.append(ob)
    parts.append(K.box('oven_handle', (-.045, -.31, -.190), (-.022, .31, -.165), white, .008, 2))
    parts += [K.box(f'oven_arm_{k}', (-.030, y-.012, -.187), (.002, y+.012, -.168), white) for k, y in enumerate((-.29, .29))]
    return parts


@K.model
def potholder(size=(.17, .17), thick=.010):
    """Black quilted cloth potholder resting on the center strip of the stove."""
    black = K.material('potholder', (.06, .06, .065), .92)
    lx, ly = size[0] / 2., size[1] / 2.
    return [K.box('potholder', (-lx, -ly, 0.), (lx, ly, thick), black, .003, 2)]


@K.model
def microwave_saucepan(r=.0815, height=.081, wall=.003, reach=.251, tip=.104):
    """Dark-grey saucepan, 16 cm wide, 8 cm high, with a forked steel handle at -x that rises to `tip`, `reach` from the middle."""
    grey = K.material('oven_table_pan_grey', (.22, .23, .25), .32, .50)
    steel = K.material('oven_table_pan_steel', (.72, .73, .74), .22, .90)
    q = r-wall
    pan = K.revolve('pan', [(0, 0), (r-.012, 0), (r-.003, .004), (r-.0015, .012), (r-.0015, height-.004), (r, height-.001),
                            (r, height), (q, height), (q, height-.004), (q-.001, .010), (r-.012, .004),
                            (0, .004)], grey, 72)
    section = [(-.0055, -.0022), (.0055, -.0022), (.0055, .0022), (-.0055, .0022)]
    fork = [K.sweep(f'prong_{k}',
                    K.smooth([(-r+.006, s*.019, .050), (-r-.012, s*.018, .057), (-.118, s*.011, .080), (-.140, s*.004, .089)], 4),
                    section, steel, (0, 1, 0)) for k, s in enumerate((-1, 1))]
    strap = K.sweep('strap',
                    K.smooth([(-.134, 0., .087), (-.170, 0., .098), (-.215, 0., tip-.002), (-reach, 0., tip-.002)], 5),
                    [(-.011, -.002), (.011, -.002), (.011, .002), (-.011, .002)], steel, (0, 1, 0))
    for part in (*fork, strap):
        pan = K.join(pan, part)
    pan.name = 'pan'
    return [pan]


@K.model
def skillet(r=.1026, height=.043, wall=.003, foot=.070, reach=.268, tip=.076):
    """Small dark-grey frying pan with a steel handle at -x that rises to `tip`, `reach` from the middle."""
    grey = K.material('oven_table_skillet_grey', (.20, .21, .23), .35, .45)
    steel = K.material('oven_table_skillet_steel', (.72, .73, .74), .22, .90)
    prof = [(0, 0), (foot, 0), (foot+.017, .012), (foot+.027, .028), (r, height), (r-wall, height), (foot+.0235, .029),
            (foot+.0145, .014), (foot-.001, .004), (0, .004)]
    sk = K.revolve('skillet', prof, grey, 64)
    path = K.smooth([(-r+.006, 0., .031), (-r-.020, 0., .040), (-.190, 0., tip-.012), (-reach, 0., tip-.002)], 5)
    sk = K.join(sk, K.sweep('handle', path, [(-.011, -.002), (.011, -.002), (.011, .002), (-.011, .002)], steel, (0, 1, 0)))
    sk.name = 'skillet'
    return [sk]


@K.model
def microwave_glass_lid(r=.0845, lip_r=.0765, dome=.006, apex=.0425, wide=.009):
    """Glass pot lid (17 cm, drawn solid) with a steel rim and a steel strap bent like a staple along y: feet riveted down 52 mm from the middle, steep legs, flat arch 42 mm high.

    z = 0 is where the rim lies on a pot, the lip below it reaches 3.5 mm into the pot. In the pictures the strap is about 11 mm wide in the arch and 8 at the legs, the jaws
    closed to 9 mm on it: `wide`."""
    glass = K.material('oven_table_lid_glass', (.40, .42, .40), .14)
    steel = K.material('oven_table_lid_steel', (.74, .75, .76), .18, .92)
    lip, drop, t = lip_r-.0025, .0035, .003
    h = lambda q: .004+dome*max(0., 1.-(q/(r-.006))**2)                          # noqa: E731
    prof = [(0, h(0)-t), *((q, h(q)-t) for q in np.linspace(.012, lip-.003, 8)), (lip, -drop), (lip_r, -drop), (lip_r, 0.),
            (r-.002, 0.), (r, .002), (r, .005), (r-.004, .006),
            *((q, h(q)) for q in np.linspace(r-.008, .010, 9)), (0, h(0))]
    lid = K.revolve('lid', prof, glass, 72)
    K.paint(lid, steel, lambda c, n: np.hypot(c.x, c.y) > r-.007)
    z0, top, hw, hh = h(.052)+.0010, apex-.0015, wide/2., .0015
    half = [(.060, z0), (.047, z0), (.0435, z0+.004), (.0405, top-.013), (.0370, top-.0055), (.0290, top-.0020), (.0150, top-.0004), (0., top)]
    path = K.smooth([(0., -y, z) for y, z in half]+[(0., y, z) for y, z in half[-2::-1]], 3)
    lid = K.join(lid, K.sweep('strap', path, [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)], steel, (1, 0, 0)))
    for y in (-.053, .053):
        rivet = K.revolve('rivet', [(0, -.001), (.0032, -.001), (.0032, .002), (.0018, .003), (0, .003)], steel, 16)
        lid = K.join(lid, K.move(rivet, (0, y, z0+hh)))
    lid.name = 'lid'
    return [lid]