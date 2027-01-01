"""(glove: kitchen appliances and dressers)."""
from models import kit as K

model = K.model


@model
def induction_toaster_oven(w=.42, d=.30, h=.318, hinge_z=.038, door_h=.268, handle_y=-.064, handle_z=.252, handle_r=.008):
    """White countertop electric toaster oven with bottom-hinged glass door, horizontal white handle bar, and 3 right dials.
    Origin on tabletop directly beneath the handle-grasp x on the bottom hinge line; front faces -y, +x along hinge axis."""
    white = K.material('induction_oven_white', (.92, .92, .91), .30)
    dark = K.material('induction_oven_inside', (.22, .23, .25), .45, .50)
    glass = K.material('induction_oven_glass', (.24, .27, .30), .10, .25)
    metal = K.material('induction_oven_rack', (.62, .64, .66), .25, .85)
    red = K.material('induction_oven_led', (.82, .14, .12), .25)
    foot_m = K.material('induction_oven_foot', (.14, .14, .15), .55)

    # Body spans x in [-0.26, +0.16] (width 0.42 m), y in [0, d], z in [0.015, h]
    x0, x1 = -.26, -.26 + w
    door_x0, door_x1 = -.245, .040
    body = K.box('body', (x0, 0., .015), (x1, d, h), white, .012, 3)
    # Recessed dark interior cavity behind the hinged door
    K.cut(body, K.box('cavity', (door_x0 + .012, -.02, hinge_z + .010), (door_x1 - .012, d - .030, h - .025), dark))

    parts = [body]
    # Rubber feet
    for i, (fx, fy) in enumerate(((x0 + .035, .04), (x1 - .035, .04), (x0 + .035, d - .04), (x1 - .035, d - .04))):
        parts.append(K.box(f'foot_{i}', (fx - .014, fy - .014, 0.), (fx + .014, fy + .014, .016), foot_m, .002, 1))
    # Interior wire rack shelf & tray
    parts.append(K.box('tray', (door_x0 + .020, .035, hinge_z + .050), (door_x1 - .020, d - .045, hinge_z + .056), metal))
    parts.append(K.box('rack', (door_x0 + .020, .040, hinge_z + .125), (door_x1 - .020, d - .050, hinge_z + .130), metal))
    # 3 vertical white rotary dials on right panel (x ~ +0.10) + red indicator light
    panel_x = door_x1 + .062
    for i, dz in enumerate((.245, .175, .105)):
        parts.append(K.move(K.revolve(f'dial_{i}', [(0, 0), (.022, 0), (.022, .018), (.020, .020), (0, .020)], white, 24),
                            (panel_x, .001, dz), (90, 0, 0)))
    parts.append(K.move(K.revolve('led', [(0, 0), (.006, 0), (.006, .006), (0, .006)], red, 16),
                        (panel_x - .015, .001, .055), (90, 0, 0)))

    # Bottom-hinged door (local origin at bottom hinge axis (0, 0, hinge_z); swings forward/down toward -y around [-1, 0, 0])
    frame = K.box('door', (door_x0, -.018, 0.), (door_x1, -.001, door_h), white, .004, 2)
    # Pale solid glass window pane slightly recessed on front of door
    pane = K.box('door_glass', (door_x0 + .024, -.0195, .024), (door_x1 - .024, -.015, door_h - .028), glass, .002, 1)
    # Horizontal cylindrical white handle bar + two mounting posts (right post x in [-0.0205, +0.0005], width 21.0 mm, flush with bar top at z=0.260 for zero retract snag)
    hx0, hx1 = door_x0 + .020, .0005
    bar = K.move(K.revolve('handle_bar', [(0, hx0), (handle_r, hx0), (handle_r, hx1), (0, hx1)], white, 24),
                 (0., handle_y, handle_z), (0, 90, 0))
    post_l = K.box('post_l', (hx0 + .004, handle_y, handle_z - .008), (hx0 + .020, -.016, handle_z + .008), white, .002, 1)
    post_r = K.box('post_r', (hx1 - .0210, handle_y, handle_z - .008), (hx1, -.016, handle_z + .008), white, .002, 1)
    door = frame
    for p in (pane, bar, post_l, post_r):
        door = K.join(door, p)
    door.location = (0., 0., hinge_z)
    parts.append(door)

    # Positive q around [1, 0, 0] swings +z forward and down toward -y (0 = closed vertical, ~1.38 rad = 79 deg open horizontal)
    joints = dict(door=dict(joint='hinge', axis=[1., 0., 0.], limits=[0., 1.38], q0=0.))
    return parts, joints


@model
def induction_hob(lx=.275, ly=.335, h=.052):
    """White portable cassette stove / induction cooker with recessed black burner pan and front knob.
    Origin at center-bottom on tabletop; top grate support at z = h."""
    white = K.material('induction_hob_white', (.92, .92, .91), .32)
    black = K.material('induction_hob_black', (.09, .09, .10), .35)
    body = K.box('hob_body', (-lx / 2, -ly / 2, 0.), (lx / 2, ly / 2, h - .004), white, .008, 2)
    K.cut(body, K.box('burner_well', (-lx * .38, -ly * .28, h - .022), (lx * .38, ly * .36, h + .01), black))
    parts = [
        body,
        # Black burner grate plate where the skillet rests at z = h
        K.box('grate', (-lx * .36, -ly * .26, h - .022), (lx * .36, ly * .34, h), black, .002, 1),
        # Front-left control knob
        K.move(K.revolve('knob', [(0, 0), (.016, 0), (.016, .012), (0, .012)], black, 20),
               (-lx * .28, -ly * .38, h - .004)),
    ]
    return parts


@model
def mint_skillet(lx=.155, ly=.125, h=.040, handle_l=.165, handle_w=.0185, handle_h=.020):
    """Square pale-mint nonstick tamagoyaki skillet with straight light-wood handle extending along +x.
    Origin at center-bottom of skillet body; handle bottom sits at z = 0.002 so it rests near the grate height."""
    mint = K.material('induction_skillet_mint', (.72, .83, .82), .28)
    wood = K.material('induction_skillet_wood', (.80, .70, .55), .52)
    red = K.material('induction_skillet_red', (.72, .18, .18), .35)
    hx, hy = lx / 2, ly / 2
    pan = K.box('pan', (-hx, -hy, 0.), (hx, hy, h), mint, .008, 2)
    K.cut(pan, K.box('pan_in', (-hx + .007, -hy + .007, .006), (hx - .007, hy - .007, h + .02), mint))
    # Short mint neck collar joining pan body to wooden handle
    neck = K.box('neck', (hx - .002, -.014, .008), (hx + .022, .014, .028), mint, .003, 1)
    # Straight wooden handle (width 18.5 mm matching 18.0 mm recorded jaw width, height 20 mm centered at z=0.015)
    handle = K.box('handle', (hx + .020, -handle_w / 2, .005), (hx + .020 + handle_l, handle_w / 2, .005 + handle_h), wood, .0035, 2)
    dot = K.box('temp_dot', (hx + .023, -.006, .005 + handle_h - .001), (hx + .035, .006, .005 + handle_h + .0012), red)
    return [pan, neck, handle, dot]


@model
def kidney_dresser(knob_d=.0220):
    """Cream-white kidney-shaped dressing table with fluted cylindrical pedestal, gold collar trim, and pull-out curved fluted drawer.
    Origin on the floor under the middle of the closed drawer front face; drawer slides along -y, brass knob at z=0.560."""
    from math import cos, pi, sin
    white = K.material('induction_kid_white', (.93, .92, .88), .30)
    gold = K.material('induction_kid_gold', (.82, .66, .34), .24, 1.)
    wood = K.material('induction_kid_wood', (.76, .58, .38), .48)

    # Fluted pedestal cylinder centered at (0, 0.20, z in [0, 0.720]), radius 0.20 -> front at y = 0
    cy, R = .200, .200
    n = 48
    ring = [((R + .004 * cos(24 * 2 * pi * k / n)) * cos(2 * pi * k / n),
             cy + (R + .004 * cos(24 * 2 * pi * k / n)) * sin(2 * pi * k / n)) for k in range(n)]
    ped = K.extrude('pedestal', ring, 0., .680, white)
    K.cut(ped, K.box('drawer_bay', (-.156, -.030, .440), (.156, .350, .676), white))

    # Gold recessed collar between fluted pedestal and kidney tabletop
    collar = K.move(K.revolve('collar', [(0, .680), (.186, .680), (.186, .722), (0, .722)], gold, 48), (0., cy, 0.))

    # Far fluted column leg on the +x side supporting the right lobe of the kidney tabletop (matches 0122_911)
    ring_r = [(.68 + (.092 + .003 * cos(16 * 2 * pi * k / 32)) * cos(2 * pi * k / 32),
               cy + (.092 + .003 * cos(16 * 2 * pi * k / 32)) * sin(2 * pi * k / 32)) for k in range(32)]
    leg_r = K.extrude('leg_r', ring_r, 0., .722, white)

    # Smooth kidney-shaped cream-white tabletop extending toward +x (z in [0.722, 0.754])
    pts = [
        (-.24, .18), (-.20, .36), (-.04, .44), (.22, .40), (.48, .44),
        (.70, .44), (.84, .34), (.88, .18), (.80, .06), (.64, .03),
        (.44, .10), (.22, .05), (.04, -.02), (-.12, -.02), (-.22, .05),
    ]
    top_curve = [(p.x, p.y) for p in K.smooth([(x, y, 0.) for x, y in pts], 4, True)]
    top = K.extrude('kidney_top', top_curve, .722, .754, white, .006, 2)
    parts = [ped, collar, leg_r, top]

    # Pull-out curved fluted drawer (slides along -y, knob at (0, 0, 0.560))
    m = 20
    front_arc = [(-.148 + .296 * k / m, .000 + .055 * (abs(-1 + 2 * k / m) ** 2) - .003 * cos(8 * pi * k / m)) for k in range(m + 1)]
    back_arc = [(x, y + .018) for x, y in front_arc[::-1]]
    d_front = K.extrude('drawer', front_arc + back_arc, .446, .670, white, .002, 1)
    tray = K.box('tray', (-.114, .042, .454), (.114, .325, .646), wood)
    K.cut(tray, K.box('hollow', (-.104, .052, .464), (.104, .315, .680), wood))
    r = knob_d / 2
    kprof = [(0, -.006), (.0060, -.006), (.0055, .018), (.0085, .020), (r, .021), (r, .0265), (r * .75, .028), (0, .0285)]
    knob = K.move(K.revolve('knob', kprof, gold, 32), (0., 0., .562), (90, 0, 0))
    drawer = K.join(K.join(d_front, tray), knob)
    drawer.name = 'drawer'

    return parts + [drawer], {'drawer': dict(joint='slide', axis=[0., -1., 0.], limits=[0., .27], q0=0.)}


@model
def induction_yellow_table(r=.30, h=.76):
    """Round pastel-yellow cafe pedestal table. Origin at center of tabletop (z=0), floor at z=-h."""
    yellow = K.material('induction_yel_top', (.90, .86, .48), .35)
    metal = K.material('induction_yel_leg', (.86, .86, .84), .32, .4)
    top = K.revolve('table_top', [(0, -.020), (r - .006, -.020), (r, -.014), (r, -.004), (r - .004, 0.), (0, 0.)], yellow, 64)
    stem = K.revolve('stem', [(0, -h + .018), (.028, -h + .018), (.028, -.020), (0, -.020)], metal, 24)
    base = K.revolve('base', [(0, -h), (.18, -h), (.18, -h + .010), (.05, -h + .022), (0, -h + .022)], metal, 36)
    return [top, stem, base]


@model
def induction_tissue_box(lx=.220, ly=.130, h=.094, wall=.009):
    """Rectangular woven rattan tissue box without lid. Origin at center-bottom on table."""
    rattan = K.material('induction_rattan', (.76, .62, .38), .72)
    inner = K.material('induction_rattan_in', (.66, .52, .31), .78)
    hx, hy = lx / 2, ly / 2
    box = K.box('tissue_box', (-hx, -hy, 0.), (hx, hy, h), rattan, .005, 2)
    K.cut(box, K.box('hollow', (-hx + wall, -hy + wall, .008), (hx - wall, hy - wall, h + .02), inner))
    return [box]


@model
def tissue_lid(lx=.224, ly=.134, h=.024, wall=.0045):
    """Rectangular woven rattan tissue box lid with central oval dispensing slot and 4.5 mm rim wall.
    Origin at center-bottom (resting rim at z=0, top face at z=h)."""
    rattan = K.material('induction_rattan_lid', (.78, .64, .40), .70)
    hx, hy = lx / 2, ly / 2
    lid = K.box('tissue_lid', (-hx, -hy, 0.), (hx, hy, h), rattan, .003, 2)
    # Hollow underside leaving 4.5 mm thin side walls (matches 4.4 mm recorded jaw grasp) and 6 mm top plate
    K.cut(lid, K.box('under', (-hx + wall, -hy + wall, -.01), (hx - wall, hy - wall, h - .006), rattan))
    # Central oblong tissue slot cut through top plate
    slot = K.extrude('slot', K.rounded_rect((-.052, -.014), (.052, .014), .013, 6), -.01, h + .02, rattan)
    K.cut(lid, slot)
    return [lid]


@model
def white_water_dispenser(q0=0., bottle=True):
    """White upright water dispenser scaled to the 280 mm door width measured from 0086_1179 (0.52 mm RMS circle fit).
    Origin on the floor under the middle of its front; lower door hinged on the left at (-0.135, 0.0147)."""
    from math import cos, pi, sin
    import numpy as np
    from models.doors import _no_children, water_jug
    white, shade = K.material('dispenser', (.86, .885, .885), .22), K.material('dispenser_shade', (.74, .77, .775), .3)
    dark = K.material('dispenser_dark', (.10, .11, .11), .5)
    steel, red = K.material('dispenser_tap', (.72, .75, .75), .25, .5), K.material('dispenser_red', (.78, .08, .07), .35)
    blue = K.material('dispenser_blue', (.20, .48, .70), .35)
    W, D, H, y0 = .143, .345, .820, .0275
    body = K.loft('dispenser', [[(x, y, z) for x, y in K.rounded_rect((-W+e, y0+f), (W-e, D), .016, 6)] for z, e, f in ((.022, 0, 0), (.372, 0, 0))], white)
    head = K.loft('head', [[(x, y, z) for x, y in K.rounded_rect((-W+e, y0+f), (W-e, D-e), .055-e*.3, 8)] for z, e, f in ((.3715, .004, .004),
            (.380, 0, 0), (.770, 0, 0), (.796, .004, .010), (.812, .014, .026), (.820, .030, .048))], white)
    K.join(body, head)
    niche = K.loft('niche', [[(-w, y, z0), (w, y, z0), (w, y, z1),
                              (-w, y, z1)] for y, w, z0, z1 in ((-.02, .100, .424, .722), (.02, .096, .424, .716),
                              (.125, .080, .424, .690))], shade)
    K.cut(body, K.bevel(niche, .010, 3))
    K.cut(body, K.box('cupboard', (-.116, 0, .058), (.116, D-.03, .350), shade, .006, 2))
    K.cut(body, K.move(K.revolve('socket', [(0, 0), (.036, 0), (.046, .040), (.046, .2), (0, .2)], shade, 40), (0, .180, .740)))
    parts = [body]
    rim = [(.092*cos(a), .080-.080*sin(a)*1.02) for a in np.linspace(pi, 0, 33)]
    tray = K.extrude('drip_tray', [(x, y) for x, y in rim][::-1], .4245, .4325, white, .002, 2)
    for i in range(6):
        y = .012+.0115*i
        w = .092*max(.05, 1-((.080-y)/.0816)**2)**.5-.010
        K.cut(tray, K.box('slot', (-w, y, .4275), (w, y+.0055, .44), dark))
    parts.append(tray)
    for i, (x, col) in enumerate(((-.038, red), (.038, blue))):
        tap = K.revolve(f'tap_{i}', [(0, .588), (.0085, .588), (.0100, .592), (.0100, .640), (.0125, .642), (.0125, .660), (0, .662)], steel, 24)
        K.move(tap, (x, .062, 0))
        K.join(tap, K.move(K.revolve('arm', [(0, 0), (.0095, 0), (.0095, .066), (0, .066)], steel, 20), (x, .062, .628), (-90, 0, 0)))
        parts.append(tap)
        parts.append(K.box(f'tap_lever_{i}', (x-.0095, .028, .6625), (x+.0095, .078, .6705), col, .003, 2))
    parts.append(K.box('tap_plate', (-.062, .1130, .585), (.062, .1185, .600), shade, .001, 1))
    sticker = K.material('dispenser_sticker', rough=.45, image=_no_children(K.TEX/'dispenser_sticker.png'))
    parts.append(K.fit_uv(K.box('sticker', (-.044, .1105, .470), (-.016, .1125, .528), sticker, .0002, 1), (-.044, .470), (-.016, .528), (0, 2)))
    for x in (-W+.045, W-.045):
        for y in (.09, D-.05):
            parts.append(K.move(K.revolve(f'dispenser_foot_{x:.1f}{y:.1f}', [(0, 0), (.016, 0), (.018, .003), (.018, .0218), (0, .0218)], dark, 20),
                                (x, y, 0)))
    if bottle:
        jug = water_jug(r=.120, height=.350, red=(.70, .10, .16))[0]
        parts.append(K.move(jug, (0, .180, .752+.350+.044), (180, 0, 0)))
    hx, hy, w = -.1350, .0147, .2795
    outline = [(-.0085, -hy+.010), (-.0055, -hy+.0030),
               (.0015, -hy)]+[(w-.012+.012*sin(a), -hy+.012-.012*cos(a)) for a in np.linspace(0, pi/2, 8)]+[(w, .0268-hy-.002),
               (w-.002, .0268-hy), (-.0065, .0268-hy), (-.0085, .0248-hy)]
    door = K.extrude('door', outline, .046, .366, white, .003, 3)
    K.cut(door, K.box('back', (.016, .0060-hy, .064), (w-.022, .04, .348), shade, .003, 2))
    return parts+[door], {'door': K.hinged(door, (hx, hy, 0), (0., 1.9), q0, (0., 0., -1.))}


@model
def induction_loft(**kw):
    """Same loft room as models's loft, with large angled walls/floor split by cut_up so BVH/edge lists never overflow."""
    return K.cut_up(K.MODELS['loft'](**kw))




