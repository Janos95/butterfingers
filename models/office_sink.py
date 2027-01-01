"""Office kitchen DROID sims (Room B: black marbled sink counter, faucet, rack, soap, food box)."""
from math import cos, pi, radians, sin

from models import kit as K


@K.model
def office_sink_counter(y0=-1.40, y1=2.15, ground=-.90, sink=(-.455, -.075, -.128, .272), deep=.200):
    """Office kitchen counter with dark marbled stone top, recessed stainless sink, gooseneck faucet with hinged right wing lever,
    backsplash, white cabinets, upper cabinets, full enclosed kitchen walls/floor/ceiling, wall dispensers and lighting. sink: its opening (x0, x1, y0, y1).
    Origin (0, 0, 0) at the right tap pivot on the countertop; -x points into the room (toward the Franka), +x toward the wall, +y left along the counter."""
    stone = K.material('dark_marble', (.15, .16, .17), .28)
    steel = K.material('sink_steel', (.58, .60, .62), .22, .90)
    chrome = K.material('faucet_chrome', (.72, .74, .76), .12, .96)
    cab = K.material('cab_white', (.84, .84, .82), .45)
    wall = K.material('kitchen_wall', (.82, .82, .80), .85)
    wall_far = K.material('kitchen_wall_far', (.68, .69, .68), .85)
    floor_m = K.material('kitchen_floor', (.44, .43, .41), .55)
    black = K.material('disp_black', (.08, .08, .09), .35)
    paper = K.material('towel_paper', (.92, .92, .90), .85)

    # Countertop slab with rectangular rounded cutout for sink: x in [-0.455, -0.075], y in [-0.128, +0.272]
    sx0, sx1, sy0, sy1, sr = *sink, .026
    def rrect(x0, x1, y0_, y1_, r, n=5):
        pts = []
        for cx, cy, a0 in ((x1 - r, y0_ + r, -pi / 2), (x1 - r, y1_ - r, 0.), (x0 + r, y1_ - r, pi / 2), (x0 + r, y0_ + r, pi)):
            for k in range(n + 1):
                a = a0 + (pi / 2) * k / n
                pts.append((cx + r * cos(a), cy + r * sin(a)))
        return pts

    top = K.extrude('counter_top', [(-.525, y0), (.095, y0), (.095, y1), (-.525, y1)], -.036, 0., stone, .003, 2)
    K.cut(top, K.extrude('sink_cut', rrect(sx0, sx1, sy0, sy1, sr), -.06, .06, stone))

    # Recessed stainless steel sink basin (4 walls + floor at z=-0.200)
    sd, wt = -deep, .006
    basin_out = K.extrude('basin', rrect(sx0 - wt, sx1 + wt, sy0 - wt, sy1 + wt, sr + wt), sd - wt, -.001, steel)
    K.cut(basin_out, K.extrude('basin_in', rrect(sx0, sx1, sy0, sy1, sr), sd, .04, steel))
    drain = K.move(K.revolve('drain', [(0, 0), (.040, 0), (.040, .003), (.012, .003), (0, .004)], chrome, 28),
                   ((sx0 + sx1) / 2, (sy0 + sy1) / 2, sd + .0002))

    # Backsplash, white cabinets (hollowed under sink), doors, pulls, full room enclosure (no black void), upper cabinets, wall dispensers
    splash = K.box('splash', (.075, y0, .0002), (.095, y1, .105), stone, .002, 1)
    cabinet = K.box('cabinet', (-.508, y0, ground + .001), (.094, y1, -.0365), cab, .002, 1)
    K.cut(cabinet, K.box('cab_cut', (sx0 - .020, sy0 - .020, sd - .025), (sx1 + .020, sy1 + .020, .02), cab))
    parts = [top, basin_out, drain, splash, cabinet]
    for i, (ya, yb) in enumerate(((-.88, -.46), (-.45, -.03), (-.02, .40), (.41, .83), (.84, 1.26), (1.27, 1.69))):
        parts.append(K.box(f'door_{i}', (-.522, ya, ground + .10), (-.5085, yb, -.055), cab, .002, 1))
        py = yb - .04 if i % 2 == 0 else ya + .04
        parts.append(K.sweep(f'pull_{i}', [(-.5225, py, -.20), (-.548, py, -.20), (-.548, py, -.09), (-.5225, py, -.09)],
                             K.circle(.005, 10), chrome))
    parts += [
        K.box('wall_back', (.0955, y0 - .45, ground), (.155, y1 + .55, 1.40), wall),
        K.box('wall_far', (-2.40, y1 + .45, ground), (.155, y1 + .55, 1.40), wall_far),
        K.box('wall_near', (-2.40, y0 - .45, ground), (.155, y0 - .35, 1.40), wall),
        K.box('wall_front', (-2.40, y0 - .45, ground), (-2.32, y1 + .55, 1.40), wall_far),
        K.box('floor', (-2.40, y0 - .45, ground - .06), (.155, y1 + .55, ground), floor_m),
        K.box('ceiling', (-2.40, y0 - .45, 1.40), (.155, y1 + .55, 1.45), wall),
        # Upper white cabinets along the left counter run (matching real Room Cam 2; keep -y clear of outside camera)
        K.box('up_cab_l', (-.22, .45, .44), (.0945, 1.65, 1.22), cab, .003, 1),
        K.box('towel_disp', (.005, -.02, .32), (.0945, .34, .64), steel, .006, 2),
        K.box('towel_sheet', (.032, .04, .25), (.042, .26, .319), paper),
        K.box('soap_disp', (.015, -.24, .27), (.0945, -.14, .50), black, .008, 2),
    ]
    lamp = K.material('kitchen_lamp', (1., .98, .94), .5, emit=16.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((
        ((-.75, -.65, 1.36), (-.25, -.15, 1.398)),
        ((-.75, .15, 1.36), (-.25, .65, 1.398)),
        ((-.75, 1.05, 1.36), (-.25, 1.55, 1.398)),
        ((-1.65, .05, 1.36), (-1.15, .65, 1.398)),
    ))]

    # Centerset gooseneck faucet on deck plate: right tap at (0, 0), spout at (0, +0.101), left tap at (0, +0.202)
    parts.append(K.box('deck', (-.022, -.026, .0002), (.022, .228, .014), chrome, .004, 2))
    # Center gooseneck spout: analytic twist-free loft in the x-z plane (zero pinch at the arch crest)
    spout_base = K.move(K.revolve('spout_base', [(0, .014), (.017, .014), (.015, .040), (.011, .055), (0, .055)], chrome, 24), (0, .101, 0))
    arch_r, arch_z, sy = .0575, .236, .101
    spout_rings = []
    # Vertical stem up to arch start (0, sy, 0.050..arch_z)
    for z_s in (.050, .110, .175, arch_z):
        spout_rings.append((0., z_s, 0., 1.))
    # Smooth 180-deg semicircular arch from a=0 (x=0) to a=pi (x=-2*arch_r=-0.115)
    for k in range(1, 15):
        a = pi * k / 14.
        cx = -arch_r * (1. - cos(a))
        cz = arch_z + arch_r * sin(a)
        tx, tz = -sin(a), cos(a)
        spout_rings.append((cx, cz, tx, tz))
    # Short vertical nozzle drop down to z=0.212
    spout_rings.append((-2. * arch_r, .212, 0., -1.))
    r_pipe = .0085
    spout_loops = []
    for cx, cz, tx, tz in spout_rings:
        nx, nz = tz, -tx                                 # in-plane normal perpendicular to tangent (tx, 0, tz)
        spout_loops.append([
            (cx + r_pipe * nx * cos(2 * pi * k / 16),
             sy + r_pipe * sin(2 * pi * k / 16),
             cz + r_pipe * nz * cos(2 * pi * k / 16))
            for k in range(16)
        ])
    spout = K.loft('spout', spout_loops, chrome)
    # Left tap (fixed)
    ltap_base = K.move(K.revolve('ltap_base', [(0, .014), (.016, .014), (.014, .042), (.010, .068), (0, .068)], chrome, 24), (0, .202, 0))
    ang_l = radians(136.)
    ulx, uly = cos(ang_l), sin(ang_l)
    ltap_pts = [(ulx * r, .202 + uly * r, .075 + dz) for r, dz in ((0., 0.), (.040, .002), (.068, .016), (.092, .043))]
    ltap_arm = K.sweep('ltap_arm', ltap_pts, K.circle(.0065, 12), chrome)
    # Right tap base (stops at z=0.065 so hinged lever at z=0.0748 never cuts it)
    rtap_base = K.revolve('rtap_base', [(0, .014), (.016, .014), (.014, .040), (.010, .065), (0, .065)], chrome, 24)
    parts += [spout_base, spout, ltap_base, ltap_arm, rtap_base]

    # Hinged right wing tap lever: local origin at (0, 0, 0.0748), pointing along -136.1 deg when shut (q=0)
    ang0 = radians(-136.1)
    ux, uy = cos(ang0), sin(ang0)
    vx, vy = -uy, ux
    hub = K.revolve('lever', [(0, -.006), (.0105, -.006), (.0105, .009), (.008, .011), (0, .011)], chrome, 24)
    # Curved paddle blade from hub out to r=0.0925, z_local=+0.0435 (world z=0.1183)
    blade_rows = [
        (.008, .000, .0060, .0045),
        (.032, .001, .0055, .0040),
        (.054, .007, .0065, .0042),
        (.072, .021, .0090, .0045),
        (.086, .037, .0115, .0050),
        (.094, .044, .0095, .0045),
        (.097, .046, .0050, .0030),
    ]
    loops = []
    for r, dz, half_w, half_t in blade_rows:
        cx, cy = ux * r, uy * r
        loops.append([
            (cx + vx * half_w * cos(2 * pi * k / 16),
             cy + vy * half_w * cos(2 * pi * k / 16),
             dz + half_t * sin(2 * pi * k / 16))
            for k in range(16)
        ])
    lever = K.join(hub, K.loft('blade', loops, chrome))
    lever.location = (0., 0., .0748)
    parts.append(lever)

    # Vertical-axis hinge: positive q rotates clockwise from above (opening the right tap from -136.1 deg toward -170 deg)
    joints = dict(lever=dict(joint='hinge', axis=[0., 0., -1.], limits=[0., 1.40], q0=0.))
    return parts, joints


@K.model
def small_white_bowl(r=.062, height=.052):
    """Small white ceramic bowl (origin at center-bottom)."""
    white = K.material('bowl_white', (.92, .92, .90), .16)
    prof = [(0, 0), (r * .58, 0), (r * .88, height * .45), (r, height), (r - .005, height), (r * .82, height * .45), (r * .52, .006), (0, .006)]
    return [K.revolve('bowl', prof, white, 28)]


@K.model
def brown_kitchen_counter(ground=-.84):
    """L-shaped brown quartz office kitchen counter with white shaker cabinets, sink cutout (far left),
    backsplash, white walls, upper cabinets, toaster oven, kettle, paper towel roll, and whey bag.
    Origin (0, 0, 0) at inner L-corner on countertop surface (world [0.457, -0.584, 0.068]);
    main run goes along +y (x in [0, 0.62], y in [0, 1.80]), return goes along -x (x in [-0.70, 0.62], y in [-0.62, 0])."""
    stone = K.material('dining_stone', (.36, .31, .26), .30)
    cab = K.material('dining_cab', (.88, .88, .86), .42)
    wall = K.material('dining_wall', (.82, .81, .78), .85)
    floor_m = K.material('dining_floor', (.46, .37, .28), .52)
    steel = K.material('dining_steel', (.62, .63, .64), .24, .88)
    black = K.material('dining_black', (.10, .10, .11), .32)
    red_bag = K.material('whey_red', (.58, .12, .10), .50)
    paper = K.material('dining_paper', (.92, .91, .89), .85)

    # L-shaped countertop slab (z in [-0.036, 0.000])
    l_pts = [(.0, 1.80), (.62, 1.80), (.62, -.62), (-.70, -.62), (-.70, .0), (.0, .0)]
    top = K.extrude('counter_top', l_pts, -.036, 0., stone, .003, 2)
    # Backsplash along x=0.60 and y=-0.60
    bs_x = K.box('bs_x', (.595, -.60, .0002), (.620, 1.80, .100), stone, .002, 1)
    bs_y = K.box('bs_y', (-.70, -.620, .0002), (.594, -.595, .100), stone, .002, 1)
    # Lower white cabinets under both wings
    cab1 = K.box('cab_main', (.015, -.58, ground), (.615, 1.80, -.0365), cab, .002, 1)
    cab2 = K.box('cab_ret', (-.68, -.615, ground), (.014, -.015, -.0365), cab, .002, 1)
    parts = [top, bs_x, bs_y, cab1, cab2]
    # Cabinet doors and bar pulls along x=0.015 (y > 0) and y=-0.015 (x < 0)
    for i, (ya, yb) in enumerate(((.04, .46), (.48, .90), (.92, 1.34))):
        parts.append(K.box(f'door_m{i}', (.002, ya, ground + .08), (.0145, yb, -.055), cab, .002, 1))
        parts.append(K.sweep(f'pull_m{i}',
                             [(.0015, ya + .06, -.18), (-.024, ya + .06, -.18), (-.024, ya + .06, -.08), (.0015, ya + .06, -.08)],
                             K.circle(.005, 10), steel))
    parts.append(K.box('door_r0', (-.52, -.0145, ground + .08), (-.04, -.002, -.055), cab, .002, 1))
    # Walls, floor, upper white cabinets
    parts += [
        K.box('wall_x', (.6205, -.75, ground), (.70, 2.00, 1.45), wall),
        K.box('wall_y', (-.85, -.70, ground), (.62, -.6205, 1.45), wall),
        K.box('floor', (-1.50, -.75, ground - .06), (.70, 2.00, ground), floor_m),
        K.box('up_cab_x', (.28, -.61, .50), (.618, 1.80, 1.25), cab, .003, 1),
        K.box('up_cab_y', (-.70, -.618, .50), (.278, -.28, 1.25), cab, .003, 1),
        K.box('ceiling', (-1.50, -.75, 1.45), (.70, 2.00, 1.50), wall),
    ]
    lamp = K.material('dining_lamp', (1., .97, .92), .5, emit=16.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((
        ((-.45, -.25, 1.41), (.05, .25, 1.448)),
        ((-.45, .55, 1.41), (.05, 1.05, 1.448)),
        ((-1.15, .15, 1.41), (-.65, .65, 1.448)),
    ))]
    # Background appliances/props on counter (all clear of workspace x in [0.05..0.30], y in [0.10..0.45]):
    # Stainless toaster oven on the return wing behind the shaker bottle
    parts += [
        K.box('toaster_body', (.22, -.55, .0003), (.56, -.20, .235), steel, .006, 2),
        K.box('toaster_glass', (.218, -.51, .045), (.226, -.28, .190), black, .002, 1),
        # Electric kettle right of toaster
        K.move(K.revolve('kettle', [(0, .0003), (.072, .0003), (.075, .035), (.068, .165), (.058, .205), (0, .205)], steel, 24),
               (-.14, -.44, 0.)),
        # Paper towel roll against back wall
        K.move(K.revolve('paper_roll', [(0, .0003), (.068, .0003), (.068, .280), (.022, .280), (.022, .260), (0, .260)], paper, 24),
               (.46, .36, 0.)),
        # Protein whey bag behind white bowl
        K.box('whey_bag', (.40, .64, .0003), (.54, .92, .320), black, .012, 2),
        K.box('whey_label', (.398, .67, .12), (.404, .89, .24), red_bag),
    ]
    return parts


@K.model
def shaker_bottle(r_bot=.035, r_top=.043, height=.188, wall=.0035, powder=.045):
    """Translucent plastic shaker bottle with white protein powder at bottom (origin at center-bottom)."""
    clear = K.material('shaker_clear', (.78, .80, .82), .22)
    pow_m = K.material('shaker_powder', (.93, .91, .84), .80)
    prof = [
        (0, 0), (r_bot, 0), (r_top, height), (r_top - wall, height),
        (r_bot - wall, wall), (0, wall)
    ]
    cup = K.revolve('cup', prof, clear, 32)
    fill = K.revolve('powder', [(0, wall + .001), (r_bot - wall - .001, wall + .001),
                                (r_bot + (r_top - r_bot) * (powder / height) - wall - .001, powder), (0, powder)], pow_m, 24)
    return [cup, fill]


@K.model
def shaker_lid(r=.0500, height=.038, spout_w=.0360, spout_h=.0245, spout_x=-.017):
    """Black shaker bottle lid with recessed underside skirt (r_in=0.0465 around r_top=0.043 bottle)
    and raised white flip-cap spout block (origin at bottom rim). spout_w = 36.0 mm (~33 mm across beveled edges, matching 34.3 mm measured jaw width)."""
    black = K.material('lid_black', (.09, .09, .10), .30)
    white = K.material('lid_white', (.92, .92, .90), .25)
    # Recessed underside cavity (r_in=0.0465 > bottle r_top=0.043, 8 mm deep) so lid rests centered without snagging on lift
    prof = [
        (0, .008), (r - .0035, .008), (r - .0035, 0), (r, 0),
        (r, height * .65), (r * .86, height), (0, height)
    ]
    dome = K.revolve('dome', prof, black, 32)
    # White flip-cap spout ridge centered at (spout_x, 0), rising from height-0.003 to height+spout_h
    spout = K.box('spout', (spout_x - .016, -spout_w / 2, height - .003),
                  (spout_x + .016, spout_w / 2, height + spout_h), white, .0015, 2)
    return [dome, spout]


@K.model
def wood_office_table(x0=-.32, x1=.45, y0=-.55, y1=.80, ground=-.74):
    """Light natural wood office table in a bright room (origin on tabletop at [0.62, -0.24, -0.026])."""
    wood = K.material('office_wood', (.76, .67, .50), .48)
    leg_m = K.material('office_leg', (.18, .18, .19), .40, .60)
    floor_m = K.material('office_carpet', (.22, .23, .25), .85)
    wall = K.material('office_wall', (.86, .87, .85), .85)
    top = K.box('top', (x0, y0, -.030), (x1, y1, 0.), wood, .003, 2)
    parts = [top]
    for i, (lx, ly) in enumerate(((x0 + .05, y0 + .05), (x1 - .05, y0 + .05), (x0 + .05, y1 - .05), (x1 - .05, y1 - .05))):
        parts.append(K.box(f'leg_{i}', (lx - .022, ly - .022, ground), (lx + .022, ly + .022, -.0305), leg_m))
    parts += [
        K.box('floor', (-1.8, -1.8, ground - .05), (1.8, 1.8, ground), floor_m),
        K.box('wall_b', (1.15, -1.8, ground), (1.25, 1.8, 1.6), wall),
        K.box('wall_f', (-1.75, -1.8, ground), (-1.65, 1.8, 1.6), wall),
        K.box('wall_l', (-1.8, 1.45, ground), (1.25, 1.55, 1.6), wall),
        K.box('wall_r', (-1.8, -1.75, ground), (1.25, -1.65, 1.6), wall),
        K.box('ceiling', (-1.8, -1.8, 1.60), (1.8, 1.8, 1.65), wall),
    ]
    lamp = K.material('office_lamp', (1., .98, .94), .5, emit=16.)
    parts += [K.box(f'lamp_{i}', lo, hi, lamp) for i, (lo, hi) in enumerate((
        ((-.40, -.40, 1.56), (.10, .10, 1.598)),
        ((-.40, .40, 1.56), (.10, .90, 1.598)),
        ((.35, -.10, 1.56), (.85, .40, 1.598)),
        ((-.40, -1.10, 1.56), (.20, -.60, 1.598)),
    ))]
    return parts


@K.model
def cuisinart_toaster(w=.220, d=.225, h=.195, knob_r=.0099, knob_l=.027):
    """Brushed-steel 4-slice Cuisinart toaster with hinged right rotary browning knob.
    Origin on tabletop directly beneath the right browning knob front face (x=0 front face, -x toward robot, +y left along front)."""
    steel = K.material('toaster_steel', (.58, .60, .62), .22, .88)
    black = K.material('toaster_black', (.08, .08, .09), .34)
    white = K.material('toaster_mark', (.90, .90, .88), .40)
    # Main body sits behind x=0: x in [0, d], y in [-0.032, w-0.032], z in [0, h]
    y0, y1 = -.032, w - .032
    body = K.box('body', (0., y0, .006), (d, y1, h), steel, .016, 3)
    # 4 top toast slots
    for i, sy in enumerate((y0 + .035, y0 + .078, y0 + .135, y0 + .178)):
        K.cut(body, K.box(f'slot_{i}', (.032, sy - .011, h - .040), (d - .032, sy + .011, h + .02), black))
    # Dark side panels & feet
    parts = [
        body,
        K.box('side_l', (.008, y1 - .002, .010), (d - .008, y1 + .004, h - .014), black, .004, 1),
        K.box('side_r', (.008, y0 - .004, .010), (d - .008, y0 + .002, h - .014), black, .004, 1),
        K.box('base', (.008, y0 + .008, 0.), (d - .008, y1 - .008, .006), black),
        # Left fixed browning knob & chrome bezel at y = +0.140, z = 0.044 (positive z maps to -x outward after rot (0,-90,0))
        K.move(K.revolve('l_bezel', [(0, -.002), (.020, -.002), (.020, .002), (0, .002)], steel, 24), (0., .140, .044), (0, -90, 0)),
        K.move(K.revolve('l_knob', [(0, .002), (knob_r, .002), (knob_r, knob_l + .0005), (knob_r - .001, knob_l + .002), (0, knob_l + .002)], black, 20),
               (0., .140, .044), (0, -90, 0)),
        # Right dial chrome bezel around hinged knob (hole clear of knob)
        K.move(K.revolve('r_bezel', [(.013, -.002), (.021, -.002), (.021, .002), (.013, .002)], steel, 24), (0., 0., .044), (0, -90, 0)),
        # Front lift levers (black tabs above dials)
        K.box('lever_r', (-.018, -.010, .105), (.001, .010, .118), black, .002, 1),
        K.box('lever_l', (-.018, .130, .105), (.001, .150, .118), black, .002, 1),
    ]
    # Hinged right rotary browning knob centered at (0, 0, 0.044), protruding along -x by knob_l=24 mm
    # Diameter = 19.8 mm (2 * 0.0099) matching recorded 19.9 mm clamped jaw width, with a clear white pointer dot on its front face.
    cyl = K.move(K.revolve('knob', [(0, 0), (knob_r, 0), (knob_r, knob_l - .0015), (knob_r - .001, knob_l), (0, knob_l)], black, 24),
                 (0., 0., 0.), (0, -90, 0))
    mark = K.box('knob_mark', (-knob_l - .0012, -.0018, .002), (-knob_l + .001, .0018, knob_r - .0015), white)
    knob = K.join(cyl, mark)
    knob.location = (-.002, 0., .044)
    parts.append(knob)
    # Positive q around [+1, 0, 0] rotates CLOCKWISE when looking at the front face (-x)!
    joints = dict(knob=dict(joint='hinge', axis=[1., 0., 0.], limits=[-.5, 2.8], q0=0.))
    return parts, joints


@K.model
def wooden_spatula(handle_l=.173, blade_l=.150, handle_w=.0266, blade_w=.084, thick=.0045, handle_t=.0095):
    """Flat bamboo/wood slotted kitchen spatula (origin at center-bottom of handle tail end, extending along +x)."""
    wood = K.material('spatula_wood', (.76, .63, .42), .50)
    # Handle runs x in [0, handle_l], width handle_w=26.6 mm (~25.6 mm gap with full=True, within 2 mm of 24.3 mm and >22.8 mm end-cmd), thickness 9.5 mm
    # Flat blade runs x in [handle_l, handle_l+blade_l], width blade_w=84 mm, flat thick=4.5 mm with front 35 mm tip beveled to 1.2 mm
    x0, x1, x2 = 0., handle_l, handle_l + blade_l
    hw, bw = handle_w / 2, blade_w / 2
    pts = [
        (x0, -hw), (x1, -hw), (x1 + .022, -bw), (x2, -bw * .92),
        (x2, bw * .92), (x1 + .022, bw), (x1, hw), (x0, hw),
    ]
    sp = K.extrude('spatula', pts, 0., thick, wood, .0010, 1)
    # Front-only 35 mm tip bevel down to 1.2 mm so blade scoops smoothly while main blade stays flat under the bread
    K.cut(sp, K.extrude('blade_bevel', [
        (x2 - .035, thick + .01), (x2 + .01, thick + .01), (x2 + .01, .0012), (x2 - .035, thick)
    ], -bw - .02, bw + .02, wood, axes='xzy'))
    if handle_t > thick:
        grip = K.box('handle_pad', (x0 + .001, -hw + .0002, thick - .001), (x1 - .002, hw - .0002, handle_t), wood, .0005, 1)
        sp = K.join(sp, grip)
    return [sp]


@K.model
def toast_slice(lx=.122, ly=.112, h=.026):
    """Thick slice of white sandwich bread with golden-brown crust rim (origin at center-bottom)."""
    crumb = K.material('toast_crumb', (.94, .92, .84), .85)
    crust = K.material('toast_crust', (.74, .46, .16), .75)
    hx, hy = lx / 2, ly / 2
    body = K.box('bread', (-hx, -hy, 0.), (hx, hy, h), crust, .007, 2)
    top = K.box('crumb_top', (-hx + .006, -hy + .006, h - .002), (hx - .006, hy - .006, h + .0006), crumb, .001, 1)
    return [body, top]


@K.model
def office_sink_red_plate(r=.126, height=.022):
    """Red ceramic dinner plate with flat center and raised rim (origin at center-bottom, inner floor at z=0.0055)."""
    red = K.material('plate_red', (.68, .12, .08), .18)
    prof = [(0, 0), (r * .72, 0), (r * .90, height * .45), (r, height), (r - .004, height),
            (r * .86, height * .45), (r * .70, .0055), (0, .0055)]
    return [K.revolve('plate', prof, red, 36)]


@K.model
def grey_toaster_oven(open_door=False, riser=True):
    """Grey countertop toaster oven (with optional wooden riser crate; origin at front-center bottom on table, facing -x)."""
    grey = K.material('oven_grey', (.48, .50, .52), .28, .65)
    glass = K.material('oven_glass', (.14, .15, .16), .12, .20)
    wood = K.material('crate_wood', (.76, .64, .44), .55)
    black = K.material('oven_knob', (.15, .15, .16), .30)
    z0 = .068 if riser else .008
    parts = []
    if riser:
        parts.append(K.box('crate', (0., -.155, 0.), (.24, .155, z0), wood, .003, 1))
    else:
        for i, (fx, fy) in enumerate(((.02, -.15), (.22, -.15), (.02, .15), (.22, .15))):
            parts.append(K.box(f'foot_{i}', (fx - .015, fy - .015, 0.), (fx + .015, fy + .015, z0 + .002), black))
    # Oven shell: x in [-0.01, 0.25], y in [-0.185, 0.185], z in [z0, z0 + 0.207]
    shell = K.box('shell', (-.01, -.185, z0), (.25, .185, z0 + .207), grey, .010, 2)
    parts.append(shell)
    if open_door:
        K.cut(shell, K.box('cavity', (-.02, -.145, z0 + .024), (.22, .105, z0 + .180), grey))
        # Open glass door lying flat forward along -x near table level
        parts.append(K.box('door_open', (-.16, -.145, z0), (-.01, .105, z0 + .016), glass, .003, 1))
        parts.append(K.box('rack_tray', (.005, -.138, z0 + .072), (.21, .098, z0 + .080), grey))
    else:
        parts.append(K.box('door_closed', (-.016, -.145, z0 + .024), (-.008, .095, z0 + .180), glass, .003, 1))
        parts.append(K.box('handle', (-.034, -.09, z0 + .157), (-.015, .05, z0 + .174), grey, .003, 1))
    # Right side control dials
    for i, kz in enumerate((z0 + .067, z0 + .137)):
        parts.append(K.move(K.revolve(f'dial_{i}', [(0, 0), (.016, 0), (.016, .016), (0, .016)], black, 18),
                            (-.012, -.142, kz), (0, -90, 0)))
    return parts


@K.model
def black_bookend(w=.125, h=.145, foot=.065, t=.004):
    """Black bent-steel L-shaped bookend used as a scoop backstop on the table (origin at center-bottom of vertical wall facing -y)."""
    black = K.material('bookend_black', (.08, .08, .09), .38, .40)
    wall = K.box('wall', (-w / 2, 0., 0.), (w / 2, t, h), black, .001, 1)
    base = K.box('base', (-w / 2, t, 0.), (w / 2, t + foot, t), black, .001, 1)
    return [K.join(wall, base)]
