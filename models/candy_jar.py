"""Room A (white quartz kitchen counter with grey subway tiles, sink, faucets) and props DROID TRI+52ca9b6a sims.

Counter local frame (used by candy_kitchen_counter and episode clutter):
  z = 0: countertop surface
  x = +0.065: grey subway tile backsplash wall (+x points into the wall)
  x = -0.575: front edge of the 64 cm deep white quartz countertop
  y: runs right -> left along the counter (sink opening at y in [-0.44, +0.016]).
"""
from math import cos, radians, sin


from models import kit as K


def _wall_tiles(x0, y0, y1, z0, z1, tile, grout, h=.100, w=.440):
    """Subway-tile backsplash wall: flat grey base with raised tile faces so grout lines read crisply."""
    parts = [K.box('tile_backing', (x0, y0, z0), (x0+.025, y1, z1), grout)]
    z, row = z0, 0
    while z < z1-.005:
        zt = min(z+h-.003, z1)
        y = y0-(row % 2)*(w/2)
        while y < y1-.005:
            ya, yb = max(y, y0), min(y+w-.003, y1)
            if yb-ya > .01:
                parts.append(K.box(f'tile_{row}_{int((ya-y0)*100)}', (x0-.002, ya, z), (x0+.001, yb, zt), tile))
            y += w
        z += h
        row += 1
    return parts


@K.model
def candy_kitchen_counter(length=3.0, depth=.64, wall_x=.065, sink_x=(-.421, -.055), sink_y=(-.44, .016), counter_h=.91, cab_z=.54):
    """TRI+52ca9b6a office kitchen counter: white quartz top, undermount steel sink, chrome faucets, grey subway tiles, cabinets, floor."""
    quartz = K.material('counter_quartz', (.89, .89, .87), .22)
    steel = K.material('counter_sink_steel', (.52, .53, .55), .28, .85)
    chrome = K.material('counter_chrome', (.82, .84, .86), .12, .92)
    drain_m = K.material('counter_drain', (.08, .08, .09), .4, .5)
    tile = K.material('counter_subway_tile', (.48, .49, .50), .28)
    grout = K.material('counter_grout', (.72, .73, .72), .75)
    cab_dark = K.material('counter_cab_upper', (.07, .06, .06), .45)
    cab_wood = K.material('counter_cab_lower', (.24, .14, .09), .48)
    floor_m = K.material('counter_floor', (.32, .32, .34), .65)
    wall_m = K.material('counter_wall', (.84, .84, .82), .75)
    win_m = K.material('counter_window', (.94, .96, 1.0), .2, emit=2.2)
    lamp_m = K.material('counter_lamp', (1., .985, .95), .5, emit=18.)
    led_m = K.material('counter_led', (1., .98, .94), .5, emit=14.)

    x_front = wall_x-depth
    y0, y1 = -1.2, -1.2+length
    sx0, sx1 = sink_x
    sy0, sy1 = sink_y
    t = .038
    parts = [
        # Countertop slab around sink cutout (4 watertight boxes)
        K.box('top_left', (x_front, sy1, -t), (wall_x, y1, 0.), quartz, .002, 2),
        K.box('top_right', (x_front, y0, -t), (wall_x, sy0, 0.), quartz, .002, 2),
        K.box('top_front', (x_front, sy0, -t), (sx0, sy1, 0.), quartz, .002, 2),
        K.box('top_back', (sx1, sy0, -t), (wall_x, sy1, 0.), quartz, .002, 2),
        # White quartz backsplash curb along wall
        K.box('curb', (wall_x-.016, y0, 0.), (wall_x, y1, .095), quartz, .001, 1),
        # Undermount stainless steel sink basin
        K.box('sink_floor', (sx0-.01, sy0-.01, -.215), (sx1+.01, sy1+.01, -.200), steel),
        K.box('sink_w0', (sx0-.01, sy0-.01, -.200), (sx0, sy1+.01, -.001), steel),
        K.box('sink_w1', (sx1, sy0-.01, -.200), (sx1+.01, sy1+.01, -.001), steel),
        K.box('sink_w2', (sx0, sy0-.01, -.200), (sx1, sy0, -.001), steel),
        K.box('sink_w3', (sx0, sy1, -.200), (sx1, sy1+.01, -.001), steel),
        K.move(K.revolve('sink_drain', [(0, 0), (.048, 0), (.048, .004), (0, .004)], drain_m, 32), ((sx0+sx1)/2, (sy0+sy1)/2, -.1995)),
    ]
    # Small filter faucet (y ~ -0.06) and main tall gooseneck faucet (y ~ -0.22)
    for nm, fy, h_stem, reach, r_base, r_pipe in (
        ('faucet_sm', -.06, .16, .10, .022, .008),
        ('faucet_lg', -.22, .29, .17, .026, .011),
    ):
        fx = sx1+.038
        parts.append(K.move(K.revolve(f'{nm}_base', [(0, 0), (r_base, 0), (r_base, .006), (r_pipe*1.4, .010), (r_pipe*1.4, .055), (0, .055)], chrome, 28),
                            (fx, fy, 0.)))
        arc = [(fx, fy, .050), (fx, fy, h_stem*.75), (fx-reach*.30, fy, h_stem), (fx-reach*.75, fy, h_stem*.98), (fx-reach, fy, h_stem*.72)]
        parts.append(K.sweep(f'{nm}_neck', K.smooth(arc, 6), K.circle(r_pipe, 16), chrome, (0, 1, 0)))

    # Grey subway tile wall behind counter (y in [-1.0, +1.5], z in [0.095, 0.56])
    parts += _wall_tiles(wall_x, -1.0, 1.5, .095, .56, tile, grout)
    parts += [
        # Upper dark cabinet & under-cabinet LED bar + ceiling lamps
        K.box('upper_cab', (wall_x-.32, -.9, cab_z), (wall_x, 1.0, 1.35), cab_dark, .003, 1),
        K.box('under_led', (wall_x-.22, -.8, cab_z-.010), (wall_x-.16, .95, cab_z-.001), led_m),
        K.box('ceiling', (-2.4, y0-.6, 1.75), (wall_x+.08, y1+.8, 1.82), wall_m),
        K.box('lamp_0', (-1.0, -.5, 1.72), (-.2, .4, 1.749), lamp_m),
        K.box('lamp_1', (-1.0, .6, 1.72), (-.2, 1.4, 1.749), lamp_m),
        K.box('back_wall', (wall_x+.026, y0-.6, -counter_h), (wall_x+.08, y1+.8, 1.8), wall_m),
        # Lower brown wood cabinets under counter
        K.box('lower_cab', (x_front+.02, y0, -counter_h), (wall_x, y1, -t), cab_wood),
        # Floor & left bright window wall
        K.box('floor', (-2.4, y0-.6, -counter_h-.04), (wall_x+.08, y1+.8, -counter_h), floor_m),
        K.box('left_wall', (-2.4, y1+.4, -counter_h), (wall_x+.08, y1+.5, 1.8), wall_m),
        K.box('left_window', (-1.8, y1+.38, -.05), (-.3, y1+.41, 1.35), win_m),
    ]
    return K.cut_up(parts)


@K.model
def steel_jar_lid(r=.0575, skirt=.014, plug_r=.0425, plug_d=.012, knob_r=.0218, knob_h=.025):
    """Mirror-chrome round jar lid with underside rubber gasket collar and central cylindrical knob.

    z = 0 is the flat underside of the outer seating flange; the inner collar extends down to -plug_d
    so the lid seats securely into the slanted mouth of the penny candy jar and into the open wooden box.
    """
    chrome = K.material('lid_chrome', (.80, .82, .84), .12, .92)
    gasket = K.material('lid_gasket', (.10, .10, .11), .65)
    prof = [
        (0., -plug_d),
        (plug_r-.0035, -plug_d),
        (plug_r-.0005, -plug_d+.004),
        (plug_r, -.001),
        (plug_r+.001, 0.),
        (r-.001, 0.),
        (r, .0025),
        (r, skirt-.004),
        (r-.0025, skirt),
        (r-.010, skirt+.0018),
        (knob_r+.005, skirt+.0022),
        (knob_r, skirt+.0035),
        (knob_r, skirt+knob_h-.002),
        (knob_r-.002, skirt+knob_h),
        (0., skirt+knob_h),
    ]
    ob = K.revolve('lid', prof, chrome, 36)
    K.paint(ob, gasket, lambda c, n: c.z < -.0005)
    return [ob]


@K.model
def penny_candy_jar(mouth_tilt=41.7, r_in=.0490, r_out=.0570, mz=.1685):
    """Slanted-mouth glass penny candy jar filled with dark coffee beans.

    Origin (0, 0, 0) lies on the counter directly beneath the center of the slanted circular mouth rim.
    The mouth faces -x tilted up by `mouth_tilt` degrees from vertical (normal = [-sin(tilt), 0, cos(tilt)]).
    """
    glass = K.material('jar_glass', (.76, .80, .80), .08, .05)
    beans = K.material('jar_beans', (.14, .08, .045), .55)
    tilt = radians(mouth_tilt)
    nx, nz = -sin(tilt), cos(tilt)

    # Rounded-square glass jar body sitting on z = 0, extending behind/below the slanted mouth
    body = K.extrude('jar_body', K.rounded_rect((-.052, -.072), (.092, .072), .028, 6), 0., .212, beans, .012, 2)

    # Slice off the upper-front corner cleanly at the mouth seating plane (just 6 mm behind the lip)
    cutter = K.box('slice', (-.16, -.16, -.006), (.16, .16, .20), glass)
    K.move(cutter, (0., 0., mz), rot=(0., -mouth_tilt, 0.))
    K.cut(body, cutter)

    # Hollow circular glass neck/rim seated right at (0, 0, mz) aligned with normal [-sin(tilt), 0, cos(tilt)]
    # In local revolve frame (+z = outward normal): seating lip at z = 0, collar goes down to z = -0.022
    rim_prof = [
        (r_in, -.022),
        (r_out, -.022),
        (r_out+.002, -.005),
        (r_out+.002, -.001),
        (r_out-.001, 0.),
        (r_in+.002, 0.),
        (r_in, -.003),
    ]
    neck = K.revolve('jar_neck', rim_prof, glass, 36)
    K.move(neck, (0., 0., mz), rot=(0., -mouth_tilt, 0.))

    # Bore out the interior cylindrical cavity so the lid's inner plug drops cleanly inside the jar mouth
    bore = K.revolve('bore', [(0., -.045), (r_in, -.045), (r_in, .020), (0., .020)], beans, 36)
    K.move(bore, (0., 0., mz), rot=(0., -mouth_tilt, 0.))
    K.cut(body, bore)

    ob = K.join(body, neck)
    ob.name = 'jar'
    # Paint the outer glass rim and neck lip bright glass
    K.paint(ob, glass, lambda c, n: (c.x*nx+(c.z-mz)*nz) > -.016 and (c.y**2+(c.x*cos(tilt)+(c.z-mz)*sin(tilt))**2)**.5 > r_in-.001)
    return [ob]


@K.model
def open_wood_box(w=.126, d=.126, h=.086, wall=.009):
    """Open-top square wooden box (holding small wooden blocks at the bottom) that the steel lid starts on."""
    wood = K.material('wood_box', (.80, .72, .56), .55)
    yellow = K.material('blk_yellow', (.86, .78, .08), .5)
    green = K.material('blk_green', (.10, .48, .22), .5)
    blue = K.material('blk_blue', (.15, .30, .68), .5)
    hw, hd = w/2, d/2
    box = K.box('wood_box', (-hd, -hw, 0.), (hd, hw, h), wood, .001, 1)
    K.cut(box, K.box('cav', (-hd+wall, -hw+wall, .010), (hd-wall, hw-wall, h+.02), wood))
    # Decorative blocks resting well below the lid's plug (z = 0.011..0.042, 32 mm clear of lid plug!)
    b1 = K.move(K.box('b1', (-.025, -.012, .011), (.025, .012, .038), yellow, .001, 1), (.005, -.015, 0.), rot=(0, 0, 28))
    b2 = K.move(K.box('b2', (-.022, -.010, .011), (.022, .010, .034), green, .001, 1), (-.024, .010, 0.), rot=(0, 0, -10))
    b3 = K.move(K.box('b3', (-.015, -.015, .011), (.015, .015, .036), blue, .001, 1), (.018, .022, 0.), rot=(0, 0, 12))
    return [K.join(box, b1), b2, b3]


@K.model
def jar_lid_clutter():
    """Background fixed props on the counter for jar_lid_on, in counter frame (all clear of the arm)."""
    white_p = K.material('paper_towel', (.92, .91, .89), .85)
    wire = K.material('towel_stand', (.16, .16, .18), .3, .8)
    wood = K.material('rack_wood', (.68, .50, .30), .52)
    dark = K.material('rack_black', (.06, .06, .07), .4)
    foam = K.material('foam_beige', (.86, .82, .72), .75)
    bin_m = K.material('clear_bin', (.72, .75, .78), .25)
    bin_lbl = K.material('bin_label', (.25, .36, .62), .5)
    nap = K.material('napkin', (.93, .93, .91), .9)
    silver = K.material('recycle_bin', (.46, .47, .49), .3, .85)

    parts = [
        # Paper towel roll on wire base (counter y ~ +0.92, x ~ -0.35)
        K.move(K.revolve('pt_base', [(0, 0), (.088, 0), (.088, .012), (0, .012)], wire, 36), (-.35, .92, 0.)),
        K.move(K.revolve('pt_roll', [(0, .012), (.072, .012), (.072, .290), (.022, .290), (.022, .025), (0, .025)], white_p, 40), (-.35, .92, 0.)),
        # Silver recycling bin left of paper towels
        K.box('recycle', (-.44, 1.08, 0.), (-.16, 1.32, .22), silver, .015, 2),
        # Wooden coffee organizer rack behind the wooden box (counter x ~ -0.11, y ~ +0.64)
        K.box('rack_back', (-.04, .51, 0.), (-.025, .76, .185), wood),
        K.box('rack_l', (-.17, .745, 0.), (-.025, .76, .185), wood),
        K.box('rack_r', (-.17, .51, 0.), (-.025, .525, .185), wood),
        K.box('rack_shelf', (-.17, .525, .135), (-.04, .745, .148), wood),
        K.box('rack_bot', (-.17, .525, 0.), (-.04, .745, .012), dark),
        K.move(K.revolve('rack_can', [(0, .148), (.032, .148), (.032, .235), (0, .235)], dark, 24), (-.09, .57, 0.)),
        K.move(K.revolve('rack_cups', [(0, .148), (.035, .148), (.035, .195), (0, .195)], white_p, 24), (-.09, .70, 0.)),
        # Open foam clamshell container in front of wooden box (low, well clear of path)
        K.box('foam_a', (-.56, .51, 0.), (-.42, .61, .026), foam, .004, 2),
        K.box('foam_b', (-.56, .62, 0.), (-.42, .72, .024), foam, .004, 2),
        # Clear plastic bin between jar and sink (counter x ~ -0.22, y ~ +0.13)
        K.box('bin', (-.32, .05, 0.), (-.10, .22, .098), bin_m, .006, 2),
        K.box('bin_tag', (-.322, .08, .025), (-.318, .17, .068), bin_lbl),
        # Paper napkin on counter under the spoon
        K.box('napkin', (-.48, .25, 0.), (-.31, .43, .0012), nap),
    ]
    return parts


@K.model
def coffee_pod(r_bot=.0178, r_top=.0228, rim=.0242, h=.046, top_rgb=(.88, .32, .08), rings=0):
    """K-cup coffee pod: white tapered plastic cup with colored foil top lid. Origin at center of flat base (z = 0).
    rings: rows of points on the wall, so that jaws do not sink into it."""
    cup_m = K.material('pod_white', (.91, .91, .90), .35)
    foil_m = K.material('pod_foil', top_rgb, .25, .45)
    prof = [
        (0., 0.),
        (r_bot-.001, 0.),
        (r_bot, .0015),
        *[(r_bot+(r_top-r_bot)*k/(rings+1), .0015+(h-.005)*k/(rings+1)) for k in range(1, rings+1)],
        (r_top, h-.0035),
        (rim, h-.0025),
        (rim, h-.0008),
        (rim-.001, h),
        (0., h),
    ]
    ob = K.revolve('pod', prof, cup_m, 36)
    K.paint(ob, foil_m, lambda c, n: c.z > h-.0015 and n.z > .5)
    return [ob]


@K.model
def patterned_bowl(r_bot=.052, r_top=.084, h=.042, wall=.0035, beans=True):
    """White paper bowl with blue geometric patterned rim, optionally filled with coffee beans (solid)."""
    white = K.material('pbowl_white', (.92, .92, .91), .6)
    blue = K.material('pbowl_blue', (.18, .22, .48), .55)
    bean_m = K.material('pbowl_beans', (.14, .08, .045), .65)
    if beans:
        prof = [(0., 0.), (r_bot, 0.), (r_top-.010, h-.006), (r_top, h-.002), (r_top, h), (r_top-.012, h), (r_bot+.012, h*.48), (0., h*.52)]
        ob = K.revolve('bowl', prof, white, 48)
        K.paint(ob, blue, lambda c, n: c.z > h*.55 and (c.x**2+c.y**2)**.5 > r_bot+.015)
        K.paint(ob, bean_m, lambda c, n: c.z < h*.56 and n.z > .5 and (c.x**2+c.y**2)**.5 < r_bot+.016)
    else:
        prof = [
            (0., 0.), (r_bot, 0.), (r_top, h-.005), (r_top, h),
            (r_top-wall, h), (r_top-wall, h-.005), (r_bot-wall, wall), (0., wall),
        ]
        ob = K.revolve('bowl', prof, white, 24)
        K.paint(ob, blue, lambda c, n: c.z > h*.55 and (c.x**2+c.y**2)**.5 > r_bot+.010)
    return [ob]


@K.model
def cream_spoon(length=.145):
    """Lightweight cream plastic spoon resting flat on z = 0; handle end at x = 0, bowl at +x."""
    m = K.material('cream_plastic', (.88, .86, .74), .4)
    handle = K.box('sp_handle', (0., -.005, .001), (.098, .005, .0045), m, .001, 1)
    bowl = K.move(K.revolve('sp_bowl', [(0., 0.), (.016, .001), (.018, .006), (.016, .007), (.014, .003), (0., .002)], m, 24), (.122, 0., 0.))
    for v in bowl.data.vertices:
        v.co.x = .122+(v.co.x-.122)*1.35
    bowl.data.update()
    return [K.join(handle, bowl)]


@K.model
def pod_up_clutter():
    """Background fixed props on the counter for pod_up (in counter frame, clear of arm path)."""
    orange_m = K.material('tang_orange', (.92, .48, .04), .45)
    apple_m = K.material('apple_red', (.84, .34, .12), .32)
    pear_m = K.material('pear_green', (.58, .58, .18), .45)
    nap = K.material('pod_napkin', (.93, .93, .91), .88)
    plate_m = K.material('paper_plate', (.93, .93, .92), .65)
    cup_m = K.material('paper_cup', (.90, .90, .86), .6)
    grinder_m = K.material('grinder_black', (.06, .06, .07), .35)
    jar_m = K.material('bg_jar', (.15, .09, .05), .15)
    chrome = K.material('bg_chrome', (.80, .82, .84), .14, .9)

    parts = [
        # Tangerine on napkin behind bowl (counter x ~ -0.10, y ~ -0.15)
        K.box('nap', (-.20, -.22, 0.), (-.03, -.06, .001), nap),
        K.move(K.revolve('tangerine', [(0., 0.), (.018, .002), (.031, .016), (.032, .030), (.024, .045), (.010, .052), (0., .053)], orange_m, 28),
               (-.10, -.16, .001)),
        # Apple right of bowl (counter x ~ -0.31, y ~ -0.33)
        K.move(K.revolve('apple', [(0., 0.), (.022, .003), (.039, .022), (.040, .042), (.032, .064), (.014, .074), (0., .075)], apple_m, 28),
               (-.31, -.33, 0.)),
        # White paper plate right of apple (counter x ~ -0.20, y ~ -0.43)
        K.move(K.revolve('plate', [(0., 0.), (.065, 0.), (.095, .014), (.095, .016), (.062, .003), (0., .003)], plate_m, 36), (-.20, -.43, 0.)),
        # Pear & glass coffee jar left of standing pod (matches real c2.jpg position, clear of robot wrist!)
        K.move(K.revolve('pear', [(0., 0.), (.022, .005), (.029, .025), (.020, .055), (.013, .080), (0., .086)], pear_m, 24), (-.09, .09, 0.)),
        K.box('bg_jar_body', (-.22, .17, 0.), (-.06, .33, .175), jar_m, .035, 2),
        K.move(K.revolve('bg_jar_lid', [(0., 0.), (.054, 0.), (.054, .014), (.020, .016), (.020, .035), (0., .035)], chrome, 24),
               (-.18, .25, .155), rot=(0, -40, 0)),
        # Inverted paper cup in front of jar (counter x ~ -0.34, y ~ +0.28)
        K.move(K.revolve('inv_cup', [(0., 0.), (.041, 0.), (.030, .105), (0., .105)], cup_m, 28), (-.34, .28, 0.)),
        # Black coffee grinder far left
        K.box('grinder', (-.22, .48, 0.), (-.06, .64, .31), grinder_m, .012, 2),
    ]
    return parts


@K.model
def candy_white_bowl(r_bot=.046, r_top=.070, h=.048, wall=.0045):
    """Smooth white hollow bowl (origin at center of flat bottom on z = 0)."""
    m = K.material('wbowl_white', (.93, .93, .92), .22)
    prof = [
        (0., 0.), (r_bot, 0.), (r_top-.005, h-.005), (r_top, h-.002), (r_top, h),
        (r_top-wall, h), (r_top-.006-wall, h-.005), (r_bot-wall, wall), (0., wall),
    ]
    return [K.revolve('white_bowl', prof, m, 24)]


@K.model
def cracker_piece(r=.0105, rgb=(.68, .48, .24)):
    """Chunky rounded-octagonal baked snack/cracker nugget (>= 19 mm dia per D3 pour rule; origin at bottom z = 0)."""
    m = K.material('cracker', rgb, .75)
    prof = [(0., 0.), (r*.72, 0.), (r, r*.55), (r*.95, r*1.15), (r*.68, r*1.65), (0., r*1.65)]
    ob = K.revolve('cracker', prof, m, 8)
    for v in ob.data.vertices:
        v.co.x *= 1.18
    ob.data.update()
    return [ob]


@K.model
def pour_crackers_clutter():
    """Background fixed props for pour_crackers in counter frame (all clear of arm path)."""
    dark = K.material('keurig_black', (.06, .06, .07), .3)
    steel = K.material('keurig_steel', (.58, .60, .62), .25, .85)
    blue = K.material('keurig_screen', (.10, .42, .52), .15, emit=.2)
    car_m = K.material('carousel_black', (.10, .10, .12), .35, .6)
    wood = K.material('carousel_wood', (.55, .36, .18), .5)
    silver = K.material('bin_silver', (.50, .51, .53), .28, .85)
    white_p = K.material('pbowl_w2', (.92, .92, .91), .6)
    pblue = K.material('pbowl_b2', (.18, .22, .48), .55)
    carrot = K.material('carrot_orange', (.92, .42, .06), .5)
    tray_m = K.material('black_tray', (.08, .08, .09), .35)
    cup_m = K.material('bg_cup', (.90, .90, .87), .6)
    jar_m = K.material('bg_jar2', (.15, .09, .05), .15)
    chrome = K.material('bg_chrome2', (.80, .82, .84), .14, .9)

    # Counter frame: x = +0.065 is wall, x = -0.575 is front edge;
    # dst_bowl is at (~ -0.35, +0.42), src_bowl at (~ -0.49, +0.36), car_bowl at (~ -0.41, +0.14)
    parts = [
        # Keurig coffee maker behind/left of white bowl
        K.box('keurig_base', (-.42, .56, 0.), (-.08, .76, .035), dark, .006, 2),
        K.box('keurig_body', (-.26, .56, .035), (-.08, .76, .34), dark, .008, 2),
        K.box('keurig_head', (-.38, .58, .20), (-.25, .74, .34), steel, .008, 2),
        K.box('keurig_scr', (-.265, .565, .21), (-.255, .635, .32), blue),
        # K-cup carousel further left
        K.move(K.revolve('carousel_b', [(0, 0), (.095, 0), (.095, .018), (0, .018)], wood, 28), (-.36, .95, 0.)),
        K.move(K.revolve('carousel_t', [(0, .018), (.090, .018), (.090, .28), (0, .28)], car_m, 24), (-.36, .95, 0.)),
        # Silver recycling bin tucked back against the wall curb (clear of poured bowl!)
        K.box('recycle_bin', (-.15, .24, 0.), (-.005, .47, .23), silver, .015, 2),
        # Carrot patterned bowl to the right of src_bowl (fixed, clear of path)
        K.move(K.revolve('car_bowl', [(0, 0), (.050, 0), (.078, .042), (.078, .044), (.074, .044), (.046, .004), (0, .004)], white_p, 36), (-.41, .14, 0.)),
        K.move(K.box('carrot_a', (-.03, -.02, .005), (.03, -.005, .020), carrot, .004, 1), (-.41, .14, 0.)),
        K.move(K.box('carrot_b', (-.025, .005, .005), (.03, .022, .020), carrot, .004, 1), (-.41, .14, 0.)),
        # Glass coffee jar + black tray + paper cup further right
        K.box('jar_bg', (-.26, -.10, 0.), (-.10, .06, .185), jar_m, .025, 2),
        K.move(K.revolve('jar_lid_bg', [(0, 0), (.055, 0), (.055, .014), (.020, .016), (.020, .035), (0, .035)], chrome, 24),
               (-.21, -.02, .16), rot=(0, -40, 0)),
        K.box('btray', (-.46, -.28, 0.), (-.28, -.08, .042), tray_m, .005, 1),
        K.move(K.revolve('bcup', [(0, .042), (.030, .042), (.041, .145), (0, .145)], cup_m, 24), (-.37, -.18, 0.)),
    ]
    K.paint(parts[7], pblue, lambda c, n: c.z > .024)
    return parts




