"""WEIRD lab kitchen sims: light wood butcher-block table room, dark sink counter room, and props."""
from math import cos, pi, sin

import bmesh

from models import kit as K


def _dense(ob, lo, hi, step):
    """Subdivide a closed mesh every `step` m along each axis so jaws always find mesh vertices within 4-5 mm."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    for i in range(3):
        s = step[i] if isinstance(step, tuple) else step
        n = max(1, round((hi[i] - lo[i]) / s))
        for k in range(1, n):
            co, no = [0., 0., 0.], [0., 0., 0.]
            co[i], no[i] = lo[i] + (hi[i] - lo[i]) * k / n, 1.
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    return ob


@K.model
def maple_wood_table(depth=.58, y0=-2.00, y1=0., ground=-.90):
    """WEIRD lab light maple butcher-block workbench with dark steel frame/legs, stools under, and background kitchen room.
    Origin (0, 0, 0) at front-left corner on tabletop surface; +x across table depth (into room), +y left along table length."""
    wood = K.material('wicker_maple', (.76, .62, .41), .38)
    wood_s = K.material('wicker_maple_dark', (.66, .51, .32), .42)
    steel = K.material('wicker_frame_black', (.09, .09, .10), .35, .55)
    floor_m = K.material('wicker_floor_grey', (.32, .33, .33), .55)
    wall = K.material('wicker_wall', (.80, .80, .78), .85)
    wall_c = K.material('wicker_concrete', (.58, .58, .56), .85)
    cab = K.material('wicker_oak_cab', (.52, .34, .18), .45)
    counter_m = K.material('wicker_dark_cnt', (.16, .17, .18), .35)
    fridge_m = K.material('wicker_fridge', (.42, .43, .44), .25, .85)
    stool_leg = K.material('wicker_orange_leg', (.78, .24, .10), .35, .40)
    lamp = K.material('wicker_lamp', (1., .98, .94), .5, emit=18.)

    t = .046
    top = K.box('table_top', (0., y0, -t), (depth, y1, 0.), wood, .004, 2)
    apron = K.box('apron', (.025, y0 + .02, -t - .065), (depth - .025, y1 - .02, -t - .0005), steel, .002, 1)
    parts = [top, apron]
    # Legs at y1-0.04, y0+0.04, and middle seam
    for idx, ly in enumerate((y1 - .05, y1 - 1.35, y0 + .05)):
        for jdx, lx in enumerate((.045, depth - .045)):
            parts.append(K.box(f'leg_{idx}_{jdx}', (lx - .022, ly - .022, ground + .001), (lx + .022, ly + .022, -t - .065), steel))
    # Wooden stools tucked under table (clear of robot and table top)
    for idx, sy in enumerate((y1 - .32, y1 - .82)):
        parts.append(K.move(K.revolve(f'stool_seat_{idx}', [(0, 0), (.165, 0), (.165, .028), (0, .028)], wood_s, 24), (.24, sy, -.22)))
        parts.append(K.box(f'stool_base_{idx}', (.14, sy - .10, ground + .001), (.34, sy + .10, -.221), stool_leg))

    # Background kitchen counter, cabinets, fridge far behind (+x > 1.55) so cameras are never blocked
    parts += [
        K.box('bg_counter', (1.65, -2.50, ground + .001), (2.30, 1.40, -.04), cab),
        K.box('bg_top', (1.62, -2.50, -.04), (2.30, 1.40, .01), counter_m),
        K.box('bg_upcab', (1.85, -2.20, .55), (2.30, 1.20, 1.28), cab),
        K.box('bg_fridge', (1.58, -2.45, ground + .001), (2.30, -1.55, 1.05), fridge_m, .008, 1),
        # Spacious enclosed room (no walls close to cameras)
        K.box('floor', (-2.40, -3.20, ground - .06), (2.45, 2.20, ground), floor_m),
        K.box('ceiling', (-2.40, -3.20, 1.95), (2.45, 2.20, 2.02), wall),
        K.box('wall_back', (2.32, -3.20, ground), (2.45, 2.20, 1.95), wall_c),
        K.box('wall_front', (-2.45, -3.20, ground), (-2.32, 2.20, 1.95), wall),
        K.box('wall_left', (-2.40, 2.12, ground), (2.45, 2.22, 1.95), wall),
        K.box('wall_right', (-2.40, -3.22, ground), (2.45, -3.12, 1.95), wall_c),
    ]
    for idx, (lx, ly) in enumerate(((.4, -.2), (.4, -1.2), (1.4, -.5), (-.8, -.5))):
        parts.append(K.box(f'lamp_{idx}', (lx - .30, ly - .30, 1.91), (lx + .30, ly + .30, 1.948), lamp))
    return parts


@K.model
def green_tape_roll(r_out=.0442, r_in=.0394, height=.0475):
    """Green painter's/masking tape roll (origin at bottom center, lying flat; smooth 64-sided rim for rolling)."""
    green = K.material('wicker_tape_green', (.12, .52, .25), .45)
    core = K.material('wicker_tape_core', (.86, .86, .84), .75)
    # Single closed solid ring with dense vertical rings (~4.3 mm) and 64 segments (~4.3 mm) along rim
    zs = [height * k / 11. for k in range(12)]
    prof = [(r_in, 0.), (r_out, 0.)] + [(r_out, z) for z in zs[1:-1]] + [(r_out, height), (r_in, height)] + [(r_in, z) for z in reversed(zs[1:-1])]
    roll = K.revolve('tape_roll', prof, green, 64)
    r_mid = (r_in + r_out) * .5
    K.paint(roll, core, lambda c, n: (c.x * c.x + c.y * c.y) ** .5 < r_mid and abs(n.z) < .5)
    return [roll]


@K.model
def pen_mug(r=.0403, height=.092, rgb=(.66, .14, .09)):
    """Red enamel/ceramic mug with side handle (origin at bottom center)."""
    body_m = K.material('wicker_mug_red', rgb, .22)
    wall = .0045
    prof = [
        (0., 0.), (r - .002, 0.), (r, .004), (r, height),
        (r - wall, height), (r - wall, .007), (0., .007),
    ]
    body = K.revolve('mug_body', prof, body_m, 36)
    h_pts = [
        (r - .003, 0., height * .76),
        (r + .022, 0., height * .74),
        (r + .028, 0., height * .50),
        (r + .022, 0., height * .26),
        (r - .003, 0., height * .24),
    ]
    handle = K.sweep('mug_handle', h_pts, K.circle(.0055, 12), body_m)
    return [body, handle]


@K.model
def wicker_basket(r_bot=.052, r_top=.070, height=.128):
    """Small woven wicker pen/supply basket (origin at bottom center)."""
    wicker = K.material('wicker_wicker', (.52, .37, .21), .72)
    wall = .007
    prof = [
        (0., 0.), (r_bot, 0.), (r_top, height),
        (r_top - wall, height), (r_bot - wall, .010), (0., .010),
    ]
    return [K.revolve('basket', prof, wicker, 32)]


@K.model
def wicker_pen(length=.145, r=.0050, rgb=(.10, .48, .22)):
    """Cylindrical pen/marker lying along +x (origin at center, resting height = r)."""
    mat = K.material('wicker_pen', rgb, .32)
    pts = [(-length / 2 + length * k / 8., 0., 0.) for k in range(9)]
    # Loft/revolve along z then rotate to lie along +x
    prof = [(0., -length / 2), (r * .45, -length / 2 + .014), (r, -length / 2 + .020), (r, length / 2 - .004), (r * .7, length / 2), (0., length / 2)]
    pen = K.revolve('pen', prof, mat, 16)
    return [K.move(pen, rot=(0., 90., 0.))]


@K.model
def blue_game_pad():
    """Blue-and-black DualShock-style game controller (origin at bottom center, grips pointing toward -x, front bumper at +x, width along y = 0.156 m, height 0.062 m)."""
    blue = K.material('wicker_pad_blue', (.12, .26, .62), .30)
    black = K.material('wicker_pad_black', (.09, .09, .10), .38)
    grey = K.material('wicker_pad_grey', (.32, .34, .36), .42)
    # Center bridge: x in [-0.025, 0.048], y in [-0.056, 0.056], z in [0.010, 0.052]
    center = K.box('pad_center', (-.025, -.056, .010), (.048, .056, .052), black, .012, 2)
    # Left & right ergonomic grips angled slightly outward, touching z=0 cleanly so it rests flat
    grips = []
    for side, s in (('l', 1.), ('r', -1.)):
        g_pts = [
            (.034, s * .048, .034),
            (.005, s * .058, .028),
            (-.028, s * .065, .022),
            (-.054, s * .068, .020),
        ]
        g = K.sweep(f'grip_{side}', g_pts, K.circle(.019, 16), blue)
        foot_b = K.box(f'foot_b_{side}', (-.056, s * .068 - .015, 0.), (-.022, s * .068 + .015, .020), black, .004, 1)
        foot_f = K.box(f'foot_f_{side}', (.018, s * .048 - .015, 0.), (.046, s * .048 + .015, .022), black, .004, 1)
        grips += [g, foot_b, foot_f]
    # Two thumbsticks + touchpad on top (top of sticks at 0.064 m, matching real PS4 controller)
    sticks = [
        K.move(K.revolve('stick_l', [(0, .050), (.006, .050), (.006, .059), (.011, .061), (.011, .065), (0, .065)], grey, 16), (-.004, .026, 0.)),
        K.move(K.revolve('stick_r', [(0, .050), (.006, .050), (.006, .059), (.011, .061), (.011, .065), (0, .065)], grey, 16), (-.004, -.026, 0.)),
        K.box('touchpad', (.014, -.026, .050), (.044, .026, .056), blue, .002, 1),
    ]
    return [center] + grips + sticks


@K.model
def wicker_red_cup(r_top=.080, r_bot=.058, height=.090):
    """Bright red wide soup mug/cup with side handle (origin at bottom center, handle along +y)."""
    red = K.material('wicker_soup_red', (.82, .12, .06), .24)
    wall = .0055
    prof = [
        (0., 0.), (r_bot, 0.), (r_bot + .012, height * .28), (r_top - .003, height * .72),
        (r_top, height), (r_top - wall, height), (r_top - wall - .003, height * .72),
        (r_bot - wall + .010, height * .28), (r_bot - wall, .008), (0., .008),
    ]
    body = K.revolve('cup_body', prof, red, 40)
    h_pts = [
        (0., r_top - .005, height * .82),
        (0., r_top + .024, height * .78),
        (0., r_top + .028, height * .50),
        (0., r_bot + .022, height * .24),
        (0., r_bot + .004, height * .22),
    ]
    handle = K.sweep('cup_handle', h_pts, K.circle(.0065, 12), red)
    return [body, handle]


@K.model
def wicker_red_plate(r=.148, height=.024):
    """Glossy red dinner plate (origin at bottom center)."""
    red = K.material('wicker_plate_red', (.76, .10, .06), .18)
    prof = [
        (0., 0.), (r * .58, 0.), (r * .74, .009), (r, height),
        (r - .004, height + .002), (r * .72, .014), (r * .56, .007), (0., .007),
    ]
    return [K.revolve('plate', prof, red, 48)]


@K.model
def tall_white_cup(r_top=.043, r_bot=.032, height=.110):
    """Tall cream-white plastic cup (origin at bottom center)."""
    white = K.material('tall_white_cup', (.90, .89, .85), .25)
    wall = .0038
    prof = [
        (0., 0.), (r_bot, 0.), (r_top, height),
        (r_top - wall, height), (r_bot - wall, .006), (0., .006),
    ]
    return [K.revolve('cup', prof, white, 32)]


@K.model
def wicker_small_bowl(r_top=.056, r_bot=.044, height=.056, rgb=(.16, .52, .22)):
    """Small round plastic/ceramic bowl (origin at bottom center)."""
    mat = K.material('wicker_bowl', rgb, .28)
    wall = .0045
    prof = [
        (0., 0.), (r_bot, 0.), (r_top, height),
        (r_top - wall, height), (r_bot - wall, .006), (0., .006),
    ]
    return [K.revolve('bowl', prof, mat, 32)]


# ==============================================================================
# Station 2: WEIRD lab dark kitchen counter, sink, gooseneck faucet & props
# ==============================================================================

@K.model
def wicker_counter(has_faucet_joint=False, y0=-1.35, y1=1.35, ground=-.92):
    """WEIRD lab dark grey kitchen counter with recessed stainless sink, gooseneck single-lever faucet,
    small RO faucet, dark grey subway tile backsplash, oak cabinets, stainless stove on right, and spacious enclosed room.
    Origin (0, 0, 0) at main faucet base on countertop; +x toward backsplash wall (+0.125), -x toward robot (-0.495), +y left (dish rack/kettle), -y right (stove)."""
    top_m = K.material('wicker_cnt_dark', (.16, .17, .17), .34)
    tile_m = K.material('wicker_tile_dark', (.18, .19, .19), .48)
    steel = K.material('wicker_sink_steel', (.58, .60, .62), .22, .90)
    chrome = K.material('wicker_chrome', (.74, .76, .78), .12, .95)
    oak = K.material('wicker_cnt_oak', (.52, .34, .18), .44)
    stove_m = K.material('wicker_stove', (.45, .46, .48), .25, .88)
    grate_m = K.material('wicker_grate', (.09, .09, .10), .50, .40)
    wall = K.material('wicker_cnt_wall', (.78, .78, .76), .85)
    floor_m = K.material('wicker_cnt_floor', (.32, .33, .33), .55)
    paper = K.material('wicker_note_paper', (.88, .88, .84), .85)
    lamp = K.material('wicker_cnt_lamp', (1., .98, .94), .5, emit=18.)

    # Countertop slab with sink cutout: sink x in [-0.435, -0.065], y in [-0.215, +0.175]
    sx0, sx1, sy0, sy1, sr = -.435, -.065, -.215, .175, .022

    def rrect(x0, x1, y0_, y1_, r, n=5):
        pts = []
        for cx, cy, a0 in ((x1 - r, y0_ + r, -pi / 2), (x1 - r, y1_ - r, 0.), (x0 + r, y1_ - r, pi / 2), (x0 + r, y0_ + r, pi)):
            for k in range(n + 1):
                a = a0 + (pi / 2) * k / n
                pts.append((cx + r * cos(a), cy + r * sin(a)))
        return pts

    # Countertop runs from y0 to y1, with stove cutout on right (y < -0.36)
    cnt = K.extrude('counter_top', [(-.495, -.36), (.130, -.36), (.130, y1), (-.495, y1)], -.038, 0., top_m, .003, 2)
    K.cut(cnt, K.extrude('sink_cut', rrect(sx0, sx1, sy0, sy1, sr), -.06, .06, top_m))

    # Recessed stainless steel sink basin + rim flange + drain
    sd, wt = -.185, .006
    rim = K.extrude('sink_rim', rrect(sx0 - .022, sx1 + .022, sy0 - .022, sy1 + .022, sr + .018), .0005, .0045, steel)
    K.cut(rim, K.extrude('sink_rim_cut', rrect(sx0, sx1, sy0, sy1, sr), -.02, .02, steel))
    basin = K.extrude('basin', rrect(sx0 - wt, sx1 + wt, sy0 - wt, sy1 + wt, sr + wt), sd - wt, -.001, steel)
    K.cut(basin, K.extrude('basin_in', rrect(sx0, sx1, sy0, sy1, sr), sd, .04, steel))
    drain = K.move(K.revolve('drain', [(0, 0), (.042, 0), (.042, .004), (.014, .004), (0, .005)], chrome, 24),
                   ((sx0 + sx1) / 2, (sy0 + sy1) / 2, sd + .0002))

    # Lower oak cabinets + dishwasher front on far left + stainless stove on right (y in [-1.15, -0.365])
    cab = K.box('lower_cab', (-.480, -.36, ground + .001), (.128, y1, -.0385), oak, .002, 1)
    K.cut(cab, K.box('cab_sink_cut', (sx0 - .02, sy0 - .02, sd - .03), (sx1 + .02, sy1 + .02, .02), oak))
    parts = [cnt, rim, basin, drain, cab]
    # Stainless stove on right (-y)
    parts += [
        K.box('stove_body', (-.520, -1.12, ground + .001), (.125, -.365, -.005), stove_m, .006, 1),
        K.box('stove_grate', (-.460, -1.08, -.004), (.040, -.405, .032), grate_m, .003, 1),
        # Dark grey subway tile backsplash + wall note + upper oak cabinets (non-overlapping x slabs)
        K.box('backsplash', (.131, y0, .0002), (.145, y1, .55), tile_m),
        K.box('wall_note', (.126, .01, .21), (.130, .20, .35), paper),
        K.box('upper_cab', (-.12, y0, .55), (.145, y1, 1.28), oak, .003, 1),
        # Spacious enclosed room (no wall close to cameras)
        K.box('wall_back', (.148, y0 - .80, ground), (.200, y1 + .80, 1.90), wall),
        K.box('wall_front', (-2.45, y0 - .80, ground), (-2.38, y1 + .80, 1.90), wall),
        K.box('wall_left', (-2.40, y1 + .75, ground), (.200, y1 + .82, 1.90), wall),
        K.box('wall_right', (-2.40, y0 - .82, ground), (.200, y0 - .75, 1.90), wall),
        K.box('floor', (-2.45, y0 - .82, ground - .06), (.200, y1 + .82, ground), floor_m),
        K.box('ceiling', (-2.45, y0 - .82, 1.88), (.200, y1 + .82, 1.95), wall),
    ]
    for idx, (lx, ly) in enumerate(((-.6, -.3), (-.6, .6), (-1.4, .2))):
        parts.append(K.box(f'lamp_{idx}', (lx - .30, ly - .30, 1.84), (lx + .30, ly + .30, 1.878), lamp))

    # Small drinking-water RO faucet to the right of main faucet (at y = -0.152)
    ro_base = K.move(K.revolve('ro_base', [(0, .0002), (.018, .0002), (.014, .025), (.009, .055), (0, .055)], chrome, 18), (.004, -.152, 0.))
    ro_pts = [(.004, -.152, .050), (.004, -.152, .145), (-.025, -.152, .190), (-.065, -.152, .188), (-.088, -.152, .155)]
    ro_spout = K.sweep('ro_spout', ro_pts, K.circle(.0055, 10), chrome)
    parts += [ro_base, ro_spout]

    # Main chrome pull-down gooseneck faucet at (0, 0, 0):
    # Base pedestal up to z=0.095 (just below lever dome at z=0.1061); measured gooseneck crest (-0.096, +0.043, +0.122), nozzle (-0.220, +0.051, +0.089)
    f_base = K.revolve('faucet_base', [(0, .0002), (.026, .0002), (.024, .018), (.018, .055), (.017, .095), (0, .095)], chrome, 24)
    gn_pts = [
        (-.012, .006, .062), (-.035, .021, .097), (-.096, .043, .122),
        (-.160, .048, .114), (-.205, .050, .098), (-.220, .051, .089),
    ]
    gn = K.sweep('faucet_spout', gn_pts, K.circle(.013, 16), chrome)
    parts += [f_base, gn]

    # Single top-mounted faucet lever: pivot at (+0.0090, +0.0089, +0.1061) (measured [0.7333, 0.0329, 0.2728] - [0.7243, 0.0240, 0.1667])
    # Start tip at (-0.0743, +0.0025, +0.0732) relative to pivot -> length 0.1043 m, angled 44.6 deg up-forward
    piv = (.0090, .0089, .1061)
    v0 = (-.0743, .0025, .0732)
    hub = K.revolve('lever', [(0, -.007), (.016, -.007), (.016, .008), (.012, .015), (0, .015)], chrome, 20)
    # Tapered chrome handle arm + ball tip matching real faucet lever (points every ~4 mm along arm)
    arm_pts = [
        (v0[0] * (k / 24.), v0[1] * (k / 24.), .008 * (1. - k / 24.) + v0[2] * (k / 24.) + .005 * sin(pi * k / 24.))
        for k in range(25)
    ]
    arm_m = K.sweep('lever_arm', arm_pts, K.circle(.0060, 12), chrome)
    tip_ball = K.move(K.revolve('lever_tip', [(0, -.0075), (.0068, -.0045), (.0082, 0.), (.0068, .005), (0, .0075)], chrome, 16), v0)
    lever = K.join(K.join(hub, arm_m), tip_ball)
    lever.name = 'lever'
    if has_faucet_joint:
        lever.location = piv
        parts.append(lever)
        # Positive rotation about +y tilts (-x, +z) vector upward/back toward +z (real valve mechanical stop ~22 deg, measured 17.5 deg)
        joints = dict(lever=dict(joint='hinge', axis=[0., 1., 0.], limits=[0., .385], q0=0.))
        return parts, joints
    parts.append(K.move(lever, piv))
    return parts


@K.model
def rice_box(thick=.035, width=.103, height=.195):
    """Tall slim green-and-cream rice/food carton (origin at bottom center; thickness along x, width along y, height along z)."""
    cream = K.material('wicker_box_cream', (.84, .82, .72), .55)
    green = K.material('wicker_box_green', (.16, .28, .12), .50)
    hx, hy = thick / 2., width / 2.
    box = K.box('rice_box', (-hx, -hy, 0.), (hx, hy, height), cream, .002, 1)
    # Paint narrow side edges and top green band (matching SEEDS of CHANGE box), then subdivide every 5 mm where jaws touch
    K.paint(box, green, lambda c, n: abs(n.y) > .7 or n.z > .7 or (abs(n.x) > .7 and c.z > height * .68))
    _dense(box, (-hx, -hy, 0.), (hx, hy, height), (.008, .005, .005))
    return [box]


@K.model
def wicker_kettle(r_bot=.072, r_top=.054, height=.230):
    """Brushed stainless steel electric kettle on square base (origin at bottom center, handle along -x)."""
    steel = K.material('wicker_kettle_steel', (.62, .64, .66), .20, .92)
    black = K.material('wicker_kettle_black', (.09, .09, .10), .35)
    base = K.box('kettle_base', (-.086, -.086, 0.), (.086, .086, .022), steel, .012, 2)
    body = K.revolve('kettle_body', [(0, .022), (r_bot, .022), (r_bot, .035), (r_top, height - .015), (r_top - .004, height), (0, height)], steel, 28)
    h_pts = [(-r_top + .004, 0., height - .030), (-r_top - .042, 0., height - .040), (-r_bot - .038, 0., .095), (-r_bot + .004, 0., .065)]
    handle = K.sweep('kettle_handle', h_pts, K.circle(.011, 12), black)
    return [base, body, handle]


@K.model
def chemex():
    """Hourglass glass coffee carafe with wooden collar (drawn pale and solid, origin at bottom center)."""
    glass = K.material('wicker_glass_pale', (.80, .82, .83), .16)
    wood = K.material('wicker_collar_wood', (.72, .54, .30), .42)
    prof = [(0, 0), (.058, 0), (.068, .055), (.034, .115), (.036, .148), (.068, .208), (.064, .208), (.032, .148), (0, .148)]
    carafe = K.revolve('chemex_body', prof, glass, 24)
    collar = K.revolve('chemex_collar', [(.034, .108), (.042, .112), (.042, .152), (.036, .154), (.034, .108)], wood, 24)
    return [carafe, collar]


@K.model
def wicker_sponge(lx=.075, ly=.112, h=.026):
    """Yellow-and-green kitchen scrub sponge (origin at bottom center)."""
    yellow = K.material('wicker_sponge_y', (.82, .74, .16), .80)
    green = K.material('wicker_sponge_g', (.14, .38, .22), .85)
    sp = K.box('sponge', (-lx / 2, -ly / 2, 0.), (lx / 2, ly / 2, h), yellow, .003, 1)
    K.paint(sp, green, lambda c, n: c.z > h * .68)
    return [sp]


@K.model
def wicker_dish_rack(lx=.31, ly=.41, h=.115, with_props=True, full=False):
    """Black wire dish drying rack with drain tray and side utensil caddy (origin at bottom center; x depth, y length along counter)."""
    black = K.material('wicker_rack_black', (.08, .08, .09), .40)
    orange = K.material('wicker_rack_orange', (.84, .24, .08), .25)
    white = K.material('wicker_rack_white', (.88, .88, .86), .22)
    hx, hy = lx / 2., ly / 2.
    tray = K.box('rack_tray', (-hx, -hy, 0.), (hx, hy, .016), black, .003, 1)
    # Perimeter wire frame rails (top rim + corner posts)
    parts = [
        tray,
        K.box('rail_f', (-hx, -hy, h - .012), (-hx + .012, hy, h), black),
        K.box('rail_b', (hx - .012, -hy, h - .012), (hx, hy, h), black),
        K.box('rail_l', (-hx, hy - .012, h - .012), (hx, hy, h), black),
        K.box('rail_r', (-hx, -hy, h - .012), (hx, -hy + .012, h), black),
        K.box('post_fl', (-hx, hy - .012, .016), (-hx + .012, hy, h - .012), black),
        K.box('post_fr', (-hx, -hy, .016), (-hx + .012, -hy + .012, h - .012), black),
        K.box('post_bl', (hx - .012, hy - .012, .016), (hx, hy, h - .012), black),
        K.box('post_br', (hx - .012, -hy, .016), (hx, -hy + .012, h - .012), black),
    ]
    if with_props:
        # Side utensil caddy and standing decorative dishes inside rack (background only)
        parts += [
            K.box('caddy', (-.08, hy - .095, .016), (.08, hy - .015, .135), black, .004, 1),
            K.move(K.revolve('bg_plate', [(0, -.005), (.095, -.005), (.095, .008), (0, .008)], orange, 24), (0., -.03, .11), rot=(0., 72., 20.)),
            K.move(K.revolve('bg_mug', [(0, .016), (.038, .016), (.040, .105), (0, .105)], white, 20), (.05, .04, 0.)),
        ]
    if full:                                              # what lies in it in the videos of 14 December, 04h44: fixed, nothing there moves
        purple, clear = K.material('wicker_uw_purple', (.24, .11, .44), .24), K.material('wicker_rack_tub', (.66, .70, .76), .22)
        parts += [
            K.move(K.revolve('lying_tumbler', [(0, 0), (.0235, 0), (.0235, .118), (0, .118)], purple, 28), (-.166, .062, .072), (0, 84, -6)),
            K.move(K.revolve('lying_mug', [(0, 0), (.040, 0), (.040, .090), (.036, .090), (.036, .006), (0, .006)], white, 28),
                   (-.085, -.030, .062), (0, -70, 30)),
            K.move(K.revolve('cup', [(0, 0), (.040, 0), (.040, .110), (0, .110)], white, 28), (-.015, -.075, .066)),
            K.box('tub', (.030, -.120, .050), (.170, .060, .165), clear, .02, 2),
            K.box('caddy_side', (-.02, .085, .040), (.12, .135, .150), black, .004, 1),
        ]
    return parts


@K.model
def purple_tumbler(r=.0235, height=.118):
    """Purple UW cylindrical insulated tumbler with clear/white flat lid (origin at bottom center; dense 4.5 mm rings along gripped body)."""
    purple = K.material('wicker_uw_purple', (.24, .11, .44), .24)
    lid_m = K.material('wicker_lid_clear', (.84, .85, .86), .18)
    # Dense vertical rings every ~4.5 mm along cylinder body so jaws always hit vertices
    body_h = height - .015
    zs = [.006 + (body_h - .006) * k / 22. for k in range(23)]
    prof = [(0., 0.), (r - .002, 0.), (r, .003)] + [(r, z) for z in zs] + [
        (r + .0006, body_h + .002), (r + .0006, height - .003), (r - .002, height), (0., height),
    ]
    body = K.revolve('tumbler_body', prof, purple, 36)
    K.paint(body, lid_m, lambda c, n: c.z > body_h)
    return [body]


@K.model
def blue_fork(length=.175, handle_w=.0072, handle_t=.0055, tine_w=.023):
    """Blue plastic fork lying flat along +x with realistic curved tine tips (origin at center-bottom, z=0; dense 4 mm vertices along gripped handle)."""
    blue = K.material('wicker_fork_blue', (.28, .44, .74), .30)
    # Handle along x in [-0.085, +0.030], head/tines along x in [+0.028, +0.090] with slight 3 mm upward scoop at tine tips
    handle = K.box('fork_handle', (-.085, -handle_w / 2., 0.), (.030, handle_w / 2., handle_t), blue, .0012, 1)
    _dense(handle, (-.085, -handle_w / 2., 0.), (.030, handle_w / 2., handle_t), (.0045, .0035, .0025))
    head = K.box('fork_head', (.028, -tine_w / 2., 0.), (.052, tine_w / 2., handle_t * .9), blue, .0012, 1)
    tines = []
    for k, ty in enumerate((-.0085, -.0028, .0028, .0085)):
        t = K.box(f'tine_{k}', (.050, ty - .0016, .0015), (.090, ty + .0016, .0050), blue, .0006, 1)
        t_tip = K.box(f'tine_tip_{k}', (.072, ty - .0016, .0045), (.090, ty + .0016, .0090), blue, .0006, 1)
        tines.append(K.join(t, t_tip))
    return [handle, head] + tines


@K.model
def wicker_white_mug(r=.041, height=.096, upside_down=False):
    """White ceramic mug with C-handle along +x (origin at bottom center; dense vertices on handle where jaws grip)."""
    white = K.material('wicker_mug_white', (.91, .91, .89), .18)
    wall = .005
    prof = [(0., 0.), (r - .002, 0.), (r, .004), (r, height), (r - wall, height), (r - wall, .008), (0., .008)]
    body = K.revolve('mug_body', prof, white, 36)
    # Handle thickness ~18.4 mm along y (recorded 18.7 mm!), dense points along curve
    h_pts = [
        (r - .004, 0., height * .78),
        (r + .018, 0., height * .76),
        (r + .029, 0., height * .64),
        (r + .031, 0., height * .50),
        (r + .029, 0., height * .36),
        (r + .018, 0., height * .24),
        (r - .004, 0., height * .22),
    ]
    handle = K.sweep('mug_handle', K.smooth(h_pts, 4), K.circle(.0092, 16), white)
    if upside_down:
        for ob in (body, handle):
            K.move(ob, (0., 0., height), rot=(180., 0., 0.))
    return [body, handle]


@K.model
def wicker_paper_towels(r=.030, height=.202):
    """Standing partial paper towel roll (origin at bottom center)."""
    white = K.material('wicker_towel_w', (.92, .91, .88), .85)
    core = K.material('wicker_towel_c', (.58, .44, .28), .80)
    prof = [(0.018, 0.), (r, 0.), (r, height), (0.018, height)]
    roll = K.revolve('towel_roll', prof, white, 24)
    K.paint(roll, core, lambda c, n: (c.x * c.x + c.y * c.y) ** .5 < .020)
    return [roll]
