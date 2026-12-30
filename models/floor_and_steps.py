"""Floor recordings (trash can lid, dining chairs, dustpans)."""
from math import cos, pi, radians, sin

from models import kit as K
from models.doors import hinged
from models.kit import model


@model
def cream_lid_bin(width=.236, depth=.192, height=.320, lid_w=.214, skirt=.022, open_deg=101., stop_deg=105.,
                  rgb=(.86, .84, .77)):
    """Cream rectangular flip-top trash can with a left-hinged domed lid and grey right-side push latch.
    Origin on the floor under the middle of the left hinge line (x=0); bin extends to +x, y symmetric, lid opens toward -x/+z."""
    cream = K.material('cream_bin', rgb, .32)
    latch_mat = K.material('bin_latch', (.58, .59, .58), .35)
    bag_mat = K.material('bin_paper_bag', (.52, .38, .24), .85)
    rim_z = height - skirt - .002
    w0, w1 = -.004, width - .004
    hy = depth / 2
    # Slightly tapered rectangular body with rounded corners, hollow inside
    loops = []
    for z, inset in ((0., .018), (.006, .016), (rim_z - .014, .003), (rim_z - .012, 0.), (rim_z, 0.)):
        r = max(.018, .034 - inset * .5)
        loops.append([(x, y, z) for x, y in K.rounded_rect((w0 + inset, -hy + inset), (w1 - inset, hy - inset), r, 6)])
    body = K.loft('bin_body', loops, cream)
    hollow = K.loft('bin_hollow', [
        [(x, y, z) for x, y in K.rounded_rect((w0 + ins, -hy + ins), (w1 - ins, hy - ins), max(.014, .028 - ins * .4), 6)]
        for z, ins in ((.020, .024), (rim_z + .010, .010))
    ], cream)
    K.cut(body, hollow)
    # Hinge knuckle block protruding slightly on left rim (-x)
    knuckle = K.box('hinge_knuckle', (w0 - .014, -.042, rim_z - .030), (w0 + .004, .042, rim_z + .002), cream, .003, 2)
    K.join(body, knuckle)
    # Grey push-latch button on the right rim (+x), outside the closed lid edge
    latch = K.box('latch', (lid_w + .004, -.031, rim_z - .002), (w1 - .002, .031, height - .004), latch_mat, .0025, 2)
    # Brown paper bag / trash sitting deep inside the bin (untouched visual detail)
    bag = K.box('paper_bag', (.030, -.055, .022), (.165, .052, .160), bag_mat, .008, 2)

    # Hinged lid built in its own local frame around hinge (0, 0, height), closed at q=0 (extending along +x).
    # Top surface at z = +0.002, perimeter skirt extending down to z = -skirt + 0.002.
    # Clearance near x=0 so it clears the left rim throughout 0..stop_deg.
    ly = hy - .006
    lid_outer = K.loft('lid', [
        [(x, y, z) for x, y in K.rounded_rect((.014, -ly), (lid_w, ly), .028, 6)]
        for z in (-skirt + .002, -.002)
    ] + [
        [(x, y, .001) for x, y in K.rounded_rect((.016, -ly + .003), (lid_w - .003, ly - .003), .026, 6)],
        [(x, y, .0025) for x, y in K.rounded_rect((.032, -ly + .018), (lid_w - .018, ly - .018), .020, 6)],
    ], cream)
    lid_inner = K.extrude('lid_hollow', K.rounded_rect((.020, -ly + .006), (lid_w - .006, ly - .006), .022, 6),
                          -skirt - .010, -.003, cream)
    K.cut(lid_outer, lid_inner)
    # Hinge strap connecting lid body cleanly to hinge axis x=0
    strap = K.box('lid_strap', (.002, -.036, -.006), (.020, .036, .001), cream, .0015, 2)
    K.join(lid_outer, strap)
    joint = hinged(lid_outer, (0., 0., height), (0., radians(stop_deg)), radians(open_deg), axis=(0., -1., 0.))
    return [body, latch, bag, lid_outer], {'lid': joint}


@model
def dining_chair_grey(height=.795, rim=.0112, rgb=(.64, .64, .61)):
    """Light grey tweed upholstered dining chair with curved wrap-around backrest and black metal splayed legs.
    Origin on the floor directly under the top-center of the backrest (x=0, y=0); chair faces -y."""
    fabric = K.material('dining_grey_cloth', rgb, .88)
    black = K.material('dining_leg_black', (.04, .045, .05), .42)
    # Seat cushion (centered at y = -0.24, seat top at 0.465)
    seat = K.extrude('seat', K.rounded_rect((-.215, -.455), (.215, -.045), .06, 6), .405, .468, fabric, .020, 4)
    # Curved wrap-around backrest: vertical & uniform 2*rim (22.4 mm) in top 14 cm so jaws do not wedge on slope
    loops = []
    profile = K.smooth([
        (.400, .205, -.045, .155, .014),
        (.435, .225, -.035, .170, .0145),
        (.560, .245, -.015, .170, .0125),
        (.655, .248, .000, .148, rim),
        (height - .010, .240, .000, .125, rim),
        (height, .222, .000, .100, rim * .82),
    ], 4)
    u = [-1. + k / 12. for k in range(25)]
    for z, w, yc, wrap, t in profile:
        # Power 3.2 keeps the central grip span flat so yawing jaws do not wedge against curved wings
        inner = [(w * a, yc - wrap * abs(a) ** 3.2 - t, z) for a in u]
        outer = [((w + t * .5) * a, yc - wrap * abs(a) ** 3.2 + t, z) for a in u[::-1]]
        loops.append(inner + outer)
    back = K.loft('back', loops, fabric)
    parts = [seat, back]
    # Four splayed black metal legs + under-seat frame bars + clean outer side armrests/supports
    for i in (-1, 1):
        for j, (y_top, y_bot) in enumerate(((-.38, -.44), (-.08, -.02))):
            parts.append(K.loft(f'leg_{i}_{j}', [
                [(i * .170 + i * .055 * (1 - h / .408) + q * cos(2 * pi * k / 14),
                  y_top + (y_bot - y_top) * (1 - h / .408) + q * sin(2 * pi * k / 14), h)
                 for k in range(14)]
                for h, q in ((0., .009), (.408, .014))
            ], black))
        # Clean side frame bar under seat connecting front and rear leg tops
        parts.append(K.sweep(f'side_{i}', [
            (i * .170, -.38, .395), (i * .170, -.08, .395)
        ], K.circle(.010, 10), black))
    return parts


@model
def tall_dustpan(width=.250, depth=.220, wall=.076, pole=.485, r_pole=.0100, rgb=(.40, .74, .69)):
    """Turquoise long-handled lobby dustpan with flat standing pan base, aluminum pole and curved T-handle.
    Origin on the floor at the outer back-bottom pivot edge (x=0, y=0, z=0); pan extends toward -x, pole rises along +z."""
    teal = K.material('dustpan_teal', rgb, .32)
    alu = K.material('dustpan_alu', (.72, .74, .76), .28, .85)
    hy, t, rad = width / 2, .0040, .026
    # Outer pan footprint in XY: x in [-depth, 0], y in [-hy, +hy], rounded back corners at x=0
    def outline(d):
        r = max(.006, rad - d)
        return [
            (-depth + d, -hy + d),
            (-r, -hy + d),
            *[(-r + r * cos(a), -hy + r + (r - d) * sin(a)) for a in [-pi / 2 + pi / 2 * k / 6 for k in range(1, 7)]],
            *[( -r + r * cos(a),  hy - r + (r - d) * sin(a)) for a in [pi / 2 * k / 6 for k in range(7)]],
            (-depth + d, hy - d),
        ]
    pan = K.extrude('pan', outline(0.), 0., wall, teal)
    K.cut(pan, K.extrude('pan_hollow', outline(t), t, wall + .05, teal))
    # Sloped top cutout toward front lip (-x) so it is an open dustpan
    K.cut(pan, K.extrude('pan_slope', [
        (-depth - .02, .012), (-depth * .55, .032), (-depth * .18, wall - .002),
        (-depth * .18, wall + .05), (-depth - .02, wall + .05)
    ], -hy - .02, hy + .02, teal, axes='xzy'))
    # Pole centerline at x = -0.036 (so when rotated +90 deg around +y lying on back wall x=0,
    # pole centerline sits 36 mm above floor, matching w160 grip height and clearing floor cleanly)
    px = -.036
    mount = K.box('pole_mount', (px - .015, -.016, t - .0005), (-.001, .016, .062), teal, .003, 2)
    shaft = K.loft('pole', [
        [(px + r_pole * cos(2 * pi * k / 20), r_pole * sin(2 * pi * k / 20), z) for k in range(20)]
        for z in (.035, pole)
    ], alu)
    # Turquoise top collar + curved T-handle grip
    collar = K.loft('collar', [
        [(px + q * cos(2 * pi * k / 18), q * sin(2 * pi * k / 18), z) for k in range(18)]
        for z, q in ((pole - .030, .0115), (pole + .018, .0135))
    ], teal)
    handle = K.sweep('handle', [
        (px, -.055, pole + .016), (px, -.020, pole + .024), (px, .025, pole + .025),
        (px, .070, pole + .016), (px, .095, pole + .004)
    ], K.circle(.0115, 14), teal)
    return [pan, mount, shaft, collar, handle]


@model
def wood_steps(width=1.80, depth=.56, height=.24):
    """Two-tier raised wooden platform/steps along the wall (origin on floor at front-center, extending +y)."""
    wood = K.material('step_wood', (.48, .37, .26), .60)
    trim = K.material('step_trim', (.34, .24, .16), .55)
    s1 = K.box('step1', (-width / 2, 0., 0.), (width / 2, depth / 2, height / 2), wood, .004, 2)
    s2 = K.box('step2', (-width / 2, depth / 2 - .002, 0.), (width / 2, depth, height), wood, .004, 2)
    n1 = K.box('nose1', (-width / 2, -.002, height / 2 - .018), (width / 2, .012, height / 2 + .001), trim)
    n2 = K.box('nose2', (-width / 2, depth / 2 - .004, height - .018), (width / 2, depth / 2 + .010, height + .001), trim)
    return [s1, s2, n1, n2]


