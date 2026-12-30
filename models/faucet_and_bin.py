"""(TRI modern kitchen: sink/waste counter, spring faucet, metal bowl, green-wall kitchen)."""
from math import cos, pi, radians, sin

import bmesh
import bpy
import numpy as np

from models import kit as K
from models.kitchen_robot_stand import slab
from models.lab_tableware import cut_up
from models.kit import TEX, model
from models.room import ceiling, lamps


def _fine_box(name, lo, hi, mat, step=.005):
    """Axis-aligned box with grid vertices every <= step m on all 6 faces (prevents flat-face jaw sinking)."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    nx = max(1, int(np.ceil((x1 - x0) / step)))
    ny = max(1, int(np.ceil((y1 - y0) / step)))
    nz = max(1, int(np.ceil((z1 - z0) / step)))
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    zs = np.linspace(z0, z1, nz + 1)
    bm = bmesh.new()
    cache = {}

    def V(ix, iy, iz):
        k = (ix, iy, iz)
        if k not in cache:
            cache[k] = bm.verts.new((float(xs[ix]), float(ys[iy]), float(zs[iz])))
        return cache[k]

    def quad(a, b, c, d):
        bm.faces.new((a, b, c, d))

    for iy in range(ny):
        for iz in range(nz):
            quad(V(0, iy, iz), V(0, iy, iz + 1), V(0, iy + 1, iz + 1), V(0, iy + 1, iz))
            quad(V(nx, iy, iz), V(nx, iy + 1, iz), V(nx, iy + 1, iz + 1), V(nx, iy, iz + 1))
    for ix in range(nx):
        for iz in range(nz):
            quad(V(ix, 0, iz), V(ix + 1, 0, iz), V(ix + 1, 0, iz + 1), V(ix, 0, iz + 1))
            quad(V(ix, ny, iz), V(ix, ny, iz + 1), V(ix + 1, ny, iz + 1), V(ix + 1, ny, iz))
    for ix in range(nx):
        for iy in range(ny):
            quad(V(ix, iy, 0), V(ix, iy + 1, 0), V(ix + 1, iy + 1, 0), V(ix + 1, iy, 0))
            quad(V(ix, iy, nz), V(ix + 1, iy, nz), V(ix + 1, iy + 1, nz), V(ix, iy + 1, nz))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    return K._object(name, bm, mat)


def _pipe_arch(name, pts, r, mat, seg=18):
    """Smooth closed tube along a 3D polyline pts of radius r."""
    P = [np.asarray(p, float) for p in pts]
    loops = []
    prev_n = None
    for i, p in enumerate(P):
        t = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        t /= max(np.linalg.norm(t), 1e-9)
        if prev_n is None:
            ref = np.array([0., 1., 0.]) if abs(t[1]) < .8 else np.array([1., 0., 0.])
            n = np.cross(t, ref)
        else:
            n = prev_n - np.dot(prev_n, t) * t
            if np.linalg.norm(n) < 1e-6:
                n = np.cross(t, np.array([0., 0., 1.]))
        n /= np.linalg.norm(n)
        b = np.cross(t, n)
        prev_n = n
        ang = np.linspace(0, 2 * pi, seg, endpoint=False)
        loops.append([tuple(p + r * (cos(a) * n + sin(a) * b)) for a in ang])
    return K.loft(name, loops, mat)


@model
def spring_faucet(reach=.224, base_h=.070, riser_h=.175, arch_h=.420, noz_z0=.170, noz_z1=.290, noz_r=.017):
    """TRI modern kitchen brushed-nickel tall spring-coil faucet (Rank 2045).
    Origin at faucet base center on countertop (z = 0). At q = 0, spout points along -x.
    Joint 'spout' hinges around +z (positive q swings spout toward -y, i.e., to the right facing the sink)."""
    nickel = K.material('faucet_nickel', (.56, .57, .58), .25, .88)
    spring_m = K.material('faucet_spring', (.46, .47, .48), .28, .85)
    dark = K.material('faucet_noz_tip', (.22, .23, .24), .45, .50)

    # Static pedestal base (stays fixed on counter)
    base = K.revolve('faucet_base', [
        (0, 0), (.027, 0), (.027, .008), (.022, .012), (.022, base_h), (0, base_h)
    ], nickel, 28)
    # Small side lever stub on right side of pedestal (-y side)
    lever = K.box('faucet_lever', (-.008, -.085, .036), (.008, -.020, .050), nickel, .003, 1)

    # Articulated spout assembly (joined into ONE closed body 'spout')
    # 1. Riser column from base_h + 0.002 up to riser_h
    riser = K.revolve('spout_riser', [
        (0, base_h + .002), (.017, base_h + .002), (.017, riser_h), (.014, riser_h + .015), (0, riser_h + .015)
    ], nickel, 24)
    # 2. Horizontal/angled support bracket arm from riser (x=0, z=riser_h) to nozzle dock (x=-reach, z=noz_z1-.015)
    arm_pts = [(0., 0., riser_h - .015), (-reach * .5, 0., (riser_h + noz_z1 - .015) / 2), (-reach, 0., noz_z1 - .015)]
    arm = _pipe_arch('spout_arm', arm_pts, .0085, nickel, 14)
    # 3. Gooseneck spring-coil arch from riser top up to arch_h and down to nozzle top
    arch_pts = []
    n_arc = 18
    for i in range(n_arc + 1):
        u = i / n_arc
        # Smooth arch from (0, riser_h) -> (-reach/2, arch_h) -> (-reach, noz_z1)
        ax = -reach * (0.5 - 0.5 * cos(pi * u))
        if u < 0.15:
            az = riser_h + (arch_h - riser_h) * (u / 0.15) * 0.45
        elif u <= 0.85:
            th = pi * (u - 0.15) / 0.70
            az = riser_h + (arch_h - riser_h) * (0.45 + 0.55 * sin(th))
        else:
            t = (u - 0.85) / 0.15
            az = (riser_h + (arch_h - riser_h) * 0.45) * (1 - t) + noz_z1 * t
        arch_pts.append((ax, 0., az))
    coil = _pipe_arch('spout_coil', arch_pts, .0115, spring_m, 14)
    # 4. Vertical pull-down spray nozzle at (-reach, 0, noz_z0..noz_z1) with dense vertical rings (every ~6 mm)
    nz_steps = 20
    zs = np.linspace(noz_z0, noz_z1, nz_steps + 1)
    prof = [(0., float(zs[0]))]
    for z in zs:
        r = noz_r * (1.08 if z < noz_z0 + .028 else 0.90)
        prof.append((r, float(z)))
    prof.append((0., float(zs[-1])))
    nozzle = K.move(K.revolve('spout_nozzle', prof, nickel, 24), (-reach, 0., 0.))
    # Small dark spray button cap at bottom
    tip = K.move(K.revolve('spout_tip', [(0, noz_z0 - .003), (noz_r * .95, noz_z0 - .003),
                                         (noz_r * .95, noz_z0 + .001), (0, noz_z0 + .001)], dark, 20), (-reach, 0., 0.))

    sp = riser
    for p in (arm, coil, nozzle, tip):
        sp = K.join(sp, p)
    sp.name = 'spout'
    return [base, lever, sp], {'spout': dict(joint='hinge', axis=[0., 0., 1.], limits=[-radians(80.), radians(80.)], q0=0.)}


@model
def metal_bowl(r_top=.084, r_bot=.046, h=.072, wall=.0055, bow=.72, seg=48):
    """Shiny stainless-steel mixing bowl resting on z = 0 (Rank 2151).
    Dense vertical profile near the 6 mm rim so thin rim grips make crisp contact without jaw sinking.
    bow: how round the wall is, .5 almost upright at the rim, 1 a cone."""
    steel = K.material('faucet_bowl_steel', (.68, .69, .71), .18, .92)
    # Outer curve from base (r_bot, 0) to rolled rim (r_top, h), dense near top 25 mm
    out = [(0., 0.), (r_bot, 0.)]
    for u in np.concatenate([np.linspace(.08, .65, 8), np.linspace(.70, .96, 8)]):
        r = r_bot + (r_top - r_bot) * (u ** bow)
        out.append((float(r), float(h * u)))
    # Rolled rim lip (~6.2 mm thick radially to match 6.5 mm measured grip width)
    lip = .0062
    out += [(r_top + .0015, h - .002), (r_top + .0015, h), (r_top - lip * .45, h + .001), (r_top - lip, h)]
    inn = []
    for u in np.concatenate([np.linspace(.95, .70, 8), np.linspace(.62, .10, 7)]):
        r = (r_bot - wall) + ((r_top - lip) - (r_bot - wall)) * (u ** bow)
        inn.append((float(max(r, .01)), float(wall + (h - wall) * u)))
    inn += [(r_bot - wall, wall), (0., wall)]
    b = K.revolve('bowl', out + inn, steel, seg)
    return [b]


@model
def waste_cabinet(checkerboard_cab=.39, depth=.58, h_top=.90, counter_len=2.10, counter_depth=.62):
    """TRI modern kitchen counter with pull-out dark-charcoal waste bin drawer (Rank 2052).
    Origin at front-center of the closed waste drawer on the countertop surface (z = 0).
    +x goes into the counter/wall; +y is left (toward door & narrow drawers); -y is right (toward sink).
    Joint 'drawer' slides along -x (q > 0 is open)."""
    quartz = K.material('faucet_quartz', (.86, .86, .84), .24)
    charcoal = K.material('faucet_charcoal', (.14, .145, .155), .38)
    chrome = K.material('faucet_chrome', (.76, .77, .79), .18, .90)
    bin_white = K.material('faucet_bin_white', (.84, .84, .82), .45)
    compost_g = K.material('faucet_compost_g', (.22, .42, .16), .42)
    steel = K.material('faucet_sink_steel', (.50, .51, .53), .26, .88)
    glass_m = K.material('faucet_soap_g', (.72, .74, .73), .16)

    ct = .038
    hw = checkerboard_cab / 2
    y_left = .55
    y_right = -1.55
    # Sink cutout to the right of the waste cabinet: y in [-1.05, -0.34], x in [0.09, 0.51]
    sy0, sy1 = -1.05, -.34
    sx0, sx1 = .09, .51

    parts = [
        # Countertop around sink cutout (4 boxes)
        K.box('top_left', (0., sy1, -ct), (counter_depth, y_left, 0.), quartz, .002, 1),
        K.box('top_right', (0., y_right, -ct), (counter_depth, sy0, 0.), quartz, .002, 1),
        K.box('top_front', (0., sy0, -ct), (sx0, sy1, 0.), quartz, .002, 1),
        K.box('top_back', (sx1, sy0, -ct), (counter_depth, sy1, 0.), quartz, .002, 1),
        # Low backsplash curb along back
        K.box('back_curb', (counter_depth - .018, y_right, 0.), (counter_depth, y_left, .090), quartz),
        # Sink basin (visual)
        K.box('sink_fl', (sx0, sy0, -.215), (sx1, sy1, -.200), steel),
        K.box('sink_w0', (sx0 - .01, sy0, -.200), (sx0, sy1, -.001), steel),
        K.box('sink_w1', (sx1, sy0, -.200), (sx1 + .01, sy1, -.001), steel),
        K.box('sink_w2', (sx0, sy0 - .01, -.200), (sx1, sy0, -.001), steel),
        K.box('sink_w3', (sx0, sy1, -.200), (sx1, sy1 + .01, -.001), steel),
        # White wash tub sitting inside left half of sink
        K.box('wash_tub', (sx0 + .03, -.66, -.195), (sx1 - .03, sy1 - .02, -.025), bin_white, .008, 2),
        # Left drawer stack (y = +hw + 0.008 .. y_left)
        K.box('cab_left', (.015, hw + .008, -h_top), (counter_depth, y_left, -ct - .002), charcoal, .002, 1),
        K.box('pull_l1', (-.018, hw + .07, -.13), (.016, y_left - .07, -.114), chrome, .002, 1),
        K.box('pull_l2', (-.018, hw + .07, -.35), (.016, y_left - .07, -.334), chrome, .002, 1),
        # Right cabinet under sink (y = y_right .. -hw - 0.008)
        K.box('cab_right', (.015, y_right, -h_top), (counter_depth, -hw - .008, -ct - .002), charcoal, .002, 1),
        K.box('cab_back', (depth, -hw - .008, -h_top), (counter_depth, hw + .008, -ct - .002), charcoal),
        # Counter props: white/green compost bin on far left, soap bottle near sink
        K.box('compost_body', (.24, .22, .0004), (.46, .42, .175), bin_white, .012, 2),
        K.box('compost_lid', (.235, .215, .175), (.465, .425, .205), compost_g, .008, 2),
        K.move(K.revolve('soap_bottle', [(0, 0), (.036, 0), (.036, .12), (.015, .15), (.015, .19), (0, .19)], glass_m, 20), (.50, -.26, .0004)),
    ]

    # Moving pull-out waste bin drawer (tall charcoal front face + bar pull + 2 white bins inside)
    dz1 = -ct - .008   # top of drawer face (-0.046 below counter)
    dz0 = -h_top + .08
    ft = .022
    pull_z = dz1 - .040
    # Bar pull stands 26 mm proud in -x (from x = -0.026 to 0)
    dp = [
        K.box('wd_face', (0., -hw + .004, dz0), (ft, hw - .004, dz1), charcoal, .002, 1),
        K.box('wd_pull_bar', (-.028, -hw + .045, pull_z - .008), (-.014, hw - .045, pull_z + .008), chrome, .002, 1),
        K.box('wd_pull_sl', (-.015, hw - .065, pull_z - .007), (.002, hw - .050, pull_z + .007), chrome),
        K.box('wd_pull_sr', (-.015, -hw + .050, pull_z - .007), (.002, -hw + .065, pull_z + .007), chrome),
        # Wooden/metal sled frame + two white rectangular trash bins
        K.box('wd_sled', (ft, -hw + .022, dz0 + .02), (depth - .03, hw - .022, dz0 + .05), charcoal),
        K.box('wd_bin_f', (ft + .02, -hw + .032, dz0 + .05), (ft + .24, hw - .032, dz1 - .04), bin_white, .010, 2),
        K.box('wd_bin_b', (ft + .26, -hw + .032, dz0 + .05), (ft + .48, hw - .032, dz1 - .04), bin_white, .010, 2),
    ]
    d = dp[0]
    for p in dp[1:]:
        d = K.join(d, p)
    d.name = 'drawer'
    return cut_up(parts) + [d], {'drawer': dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .48], q0=0.)}


@model
def faucet_sink_counter(with_faucet=True, with_rack=True, with_pots=False, pots=((-.08, .44), (-.14, .56)), pitcher=(.042, .115)):
    """TRI modern kitchen sink counter (Ranks 2045 & 2151).
    Origin at faucet base center on the white-speckled quartz countertop (z = 0).
    +x goes toward the backsplash/window wall; -x is toward the robot/front edge (-0.54 m);
    +y is left (soap dispenser, wash tub, bowl start); -y is right (air-gap, metal sink half, dish rack)."""
    quartz = K.material('faucet_sc_quartz', (.86, .86, .84), .24)
    charcoal = K.material('faucet_sc_charcoal', (.14, .145, .155), .38)
    steel = K.material('faucet_sc_steel', (.50, .51, .53), .26, .88)
    chrome = K.material('faucet_sc_chrome', (.76, .77, .79), .18, .90)
    tub_w = K.material('faucet_sc_tub', (.85, .86, .86), .40)
    dark = K.material('faucet_sc_dark', (.10, .10, .11), .45)
    glass_m = K.material('faucet_sc_glass', (.72, .75, .74), .18)
    grid_m = K.material('faucet_sc_grid', (.62, .63, .65), .25, .85)

    ct = .038
    x_front, x_back = -.54, .09
    y_right, y_left = -1.25, 1.15
    # Sink cutout: x in [-0.46, -0.055], y in [-0.34, +0.34], floor at z = -0.228 (standard 9-inch deep sink)
    sx0, sx1 = -.46, -.055
    sy0, sy1 = -.34, .34
    sfz = -.228

    parts = [
        # Countertop slab around sink cutout
        K.box('top_left', (x_front, sy1, -ct), (x_back, y_left, 0.), quartz, .002, 1),
        K.box('top_right', (x_front, y_right, -ct), (x_back, sy0, 0.), quartz, .002, 1),
        K.box('top_front', (x_front, sy0, -ct), (sx0, sy1, 0.), quartz, .002, 1),
        K.box('top_back', (sx1, sy0, -ct), (x_back, sy1, 0.), quartz, .002, 1),
        # Undermount stainless steel sink basin (dense enough floor for bowl landing)
        K.box('sink_floor', (sx0 - .01, sy0 - .01, sfz - .015), (sx1 + .01, sy1 + .01, sfz), steel),
        K.box('sink_wf', (sx0 - .01, sy0 - .01, sfz), (sx0, sy1 + .01, -.001), steel),
        K.box('sink_wb', (sx1, sy0 - .01, sfz), (sx1 + .01, sy1 + .01, -.001), steel),
        K.box('sink_wr', (sx0, sy0 - .01, sfz), (sx1, sy0, -.001), steel),
        K.box('sink_wl', (sx0, sy1, sfz), (sx1, sy1 + .01, -.001), steel),
        # Low sink wire grid mat on the right half (z = sfz + 0.008)
        K.box('sink_grid', (sx0 + .015, sy0 + .015, sfz + .0005), (sx1 - .015, .00, sfz + .008), grid_m),
        # White plastic wash tub occupying left half of sink (y = +0.02 .. +0.32)
        K.box('tub_bot', (sx0 + .02, .02, sfz + .002), (sx1 - .02, sy1 - .02, sfz + .022), tub_w),
        K.box('tub_wf', (sx0 + .02, .02, sfz + .022), (sx0 + .035, sy1 - .02, -.025), tub_w),
        K.box('tub_wb', (sx1 - .035, .02, sfz + .022), (sx1 - .02, sy1 - .02, -.025), tub_w),
        K.box('tub_wl', (sx0 + .02, sy1 - .035, sfz + .022), (sx1 - .02, sy1 - .02, -.025), tub_w),
        K.box('tub_wr', (sx0 + .02, .02, sfz + .022), (sx1 - .02, .035, -.025), tub_w),
        # Dark lower cabinets
        K.box('cab_body', (x_front + .015, y_right, -.90), (x_back, y_left, sfz - .02), charcoal),
        K.box('cab_front_l', (x_front + .015, sy1, sfz - .02), (x_back, y_left, -ct - .002), charcoal),
        K.box('cab_front_r', (x_front + .015, y_right, sfz - .02), (x_back, sy0, -ct - .002), charcoal),
        K.box('cab_apron', (x_front + .015, sy0, sfz - .02), (sx0 - .015, sy1, -ct - .002), charcoal),
        # Built-in soap pump (y = +0.16) and air-gap cylinder (y = -0.165) behind sink
        K.move(K.revolve('soap_pump', [(0, 0), (.022, 0), (.022, .006), (.012, .010), (.012, .062), (0, .062)], chrome, 20), (0., .16, 0.)),
        K.move(K.revolve('air_gap', [(0, 0), (.020, 0), (.020, .052), (0, .052)], chrome, 20), (0., -.165, 0.)),
        # Glass hand soap bottle at y = +0.32
        K.move(K.revolve('soap_jar', [(0, 0), (.038, 0), (.038, .12), (.016, .15), (.016, .19), (0, .19)], glass_m, 24), (-.01, .32, .0004)),
    ]
    if with_rack:
        # Open wire dish drying rack on the right counter (y = -0.82 .. -0.34, clear of sink!)
        parts += [
            K.box('rack_base', (-.45, -.82, .0004), (-.08, -.34, .016), dark, .002, 1),
            K.box('rack_r1', (-.43, -.80, .095), (-.10, -.79, .105), chrome),
            K.box('rack_r2', (-.43, -.37, .095), (-.10, -.36, .105), chrome),
            K.box('rack_r3', (-.43, -.80, .095), (-.42, -.36, .105), chrome),
            K.box('rack_r4', (-.11, -.80, .095), (-.10, -.36, .105), chrome),
            K.box('rack_flat', (-.43, -.80, .016), (-.42, -.79, .095), chrome),
            K.box('rack_p2', (-.43, -.37, .016), (-.42, -.36, .095), chrome),
            K.box('rack_p3', (-.11, -.80, .016), (-.10, -.79, .095), chrome),
            K.box('rack_p4', (-.11, -.37, .016), (-.10, -.36, .095), chrome),
        ]
    if with_pots:
        # Small stainless pitcher & saucepan behind bowl in 2151; pots: their places, pitcher: radius and height
        parts += [
            K.move(K.revolve('saucepan', [(0, 0), (.065, 0), (.065, .095), (0, .095)], steel, 24), (*pots[0], .0004)),
            K.move(K.revolve('pitcher', [(0, 0), (pitcher[0], 0), (pitcher[0]-.004, pitcher[1]), (0, pitcher[1])], steel, 24), (*pots[1], .0004)),
        ]
    if with_faucet:
        # Static visual spring faucet for non-faucet tasks (like 2151)
        f_parts, _ = spring_faucet()
        parts += f_parts
    return cut_up(parts)


@model
def faucet_sink_room(floor=-.90):
    """Bright TRI modern kitchen room around sink & waste drawer (Ranks 2052, 2045, 2151)."""
    wall = K.material('faucet_wall', (.78, .78, .75), .85)
    wood_fl = K.material('faucet_floor', (.58, .44, .26), .60)
    win = K.material('faucet_window', (.96, .97, 1.0), .20, emit=2.6)
    white_cab = K.material('faucet_ucab', (.88, .88, .86), .42)
    X0, X1, Y0, Y1, H = -2.0, 1.8, -2.2, 2.2, 1.65
    parts = [
        K.box('floor', (X0 - .1, Y0 - .1, floor - .1), (X1 + .1, Y1 + .1, floor), wood_fl),
        K.box('wall_f', (X1, Y0, floor), (X1 + .1, Y1, H), wall),
        K.box('wall_b', (X0 - .1, Y0, floor), (X0, Y1, H), wall),
        K.box('wall_l', (X0, Y1, floor), (X1, Y1 + .1, H), wall),
        K.box('wall_r', (X0, Y0 - .1, floor), (X1, Y0, H), wall),
        # Bright window behind the sink counter
        K.box('window_pane', (1.15, -.80, .25), (1.20, .80, 1.25), win),
        # White upper cabinet hint on right
        K.box('ucab_r', (.75, -1.60, .65), (1.15, -.85, 1.40), white_cab),
        ceiling(X0, X1, Y0, Y1, H),
    ] + lamps(((.2, .0), (.6, .5), (.6, -.5)), H)
    return cut_up(parts)


@model
def metal_spoon(length=.180, handle_w=.0080, handle_h=.0120, bowl_l=.052, bowl_w=.034, bowl_h=.014):
    """Sturdy stainless kitchen spoon resting flat on z = 0, centered at handle grip point (0, 0), bowl along +x.
    Handle has dense vertices every 4 mm so narrow 8 mm grips hold cleanly without jaw sinking."""
    steel = K.material('faucet_sp_steel', (.72, .73, .75), .18, .92)
    h_len = length - bowl_l
    # Handle centered near x = 0: from x = -0.065 to x = +0.063
    handle = _fine_box('sp_handle', (-h_len * .52, -handle_w / 2, 0.), (h_len * .48, handle_w / 2, handle_h), steel, step=.004)
    # Tapered neck + shallow oval spoon bowl at +x end
    bx0 = h_len * .48
    bowl = K.box('sp_bowl', (bx0 - .002, -bowl_w / 2, 0.), (bx0 + bowl_l, bowl_w / 2, bowl_h), steel, .004, 2)
    s = K.join(handle, bowl)
    s.name = 'spoon'
    return [s]


@model
def black_ladle(cup_l=.042, cup_w=.0226, cup_h=.036, handle_l=.052, handle_w=.013, handle_h=.008):
    """Small matte black plastic coffee scoop/ladle resting flat on z = 0 (Rank 2147).
    Origin centered on the grasped scoop cup (0, 0, 0); slender handle extends along +x.
    Outer cup sidewalls along y = +-cup_w/2 have vertices every 4 mm so the 22.7 mm jaw grip never sinks in."""
    black = K.material('faucet_scoop_blk', (.055, .058, .062), .38)
    t = .0045
    # Scoop cup centered at x in [-cup_l/2, +cup_l/2], y in [-cup_w/2, +cup_w/2], z in [0, cup_h]
    cx0, cx1 = -cup_l / 2, cup_l / 2
    cy0, cy1 = -cup_w / 2, cup_w / 2
    cp = [
        _fine_box('cup_bot', (cx0, cy0, 0.), (cx1, cy1, t), black, step=.004),
        _fine_box('cup_wl', (cx0, cy1 - t, t), (cx1, cy1, cup_h), black, step=.004),
        _fine_box('cup_wr', (cx0, cy0, t), (cx1, cy0 + t, cup_h), black, step=.004),
        K.box('cup_wf', (cx0, cy0 + t, t), (cx0 + t, cy1 - t, cup_h), black),
        K.box('cup_wb', (cx1 - t, cy0 + t, t), (cx1, cy1 - t, cup_h), black),
        # Slender handle extending from scoop cup along +x (keeps COM centered near cup on cork lid)
        _fine_box('scoop_handle', (cx1 - .002, -handle_w / 2, .018),
                  (cx1 + handle_l, handle_w / 2, .018 + handle_h), black, step=.005),
    ]
    ob = cp[0]
    for p in cp[1:]:
        ob = K.join(ob, p)
    ob.name = 'ladle'
    return [ob]


@model
def faucet_glass_jar(r=.058, h=.194, lid_h=.032):
    """Clear cylindrical glass pitcher/jar with thick flat brown cork lid resting on z = 0 (Rank 2147).
    Top of cork lid at z = h (0.194 m); pale solid glass body per build_recipe (no real glass)."""
    glass = K.material('faucet_jar_glass', (.76, .79, .78), .14)
    cork = K.material('faucet_jar_cork', (.54, .37, .22), .78)
    body_h = h - lid_h
    body = K.revolve('jar_body', [
        (0, 0), (r, 0), (r, body_h), (r * .92, body_h + .002), (0, body_h + .002)
    ], glass, 32)
    lid = K.revolve('jar_lid', [
        (0, body_h), (r * 1.03, body_h), (r * 1.03, h - .003), (r * .98, h), (0, h)
    ], cork, 32)
    # Glass side handle
    h_pts = [(r * .95, 0., body_h * .82), (r + .032, 0., body_h * .76),
             (r + .035, 0., body_h * .30), (r * .95, 0., body_h * .24)]
    jhandle = _pipe_arch('jar_handle', h_pts, .0065, glass, 12)
    return [body, lid, jhandle]


@model
def faucet_green_kitchen(with_drawer=True, with_jar_props=False, pull_z=-.074):
    """TRI modern L-shaped green-wall kitchen corner (Ranks 2048, 2047, 2147).
    Origin at front-center of the top charcoal cutlery drawer on the white-speckled quartz countertop (z = 0).
    +x goes into the back wall (+0.62 m); +y goes left toward the inner L-corner; -y goes right toward green wall (-0.42 m).
    Joint 'drawer' slides along -x (q > 0 is open) when with_drawer=True."""
    quartz = K.material('faucet_gk_quartz', (.86, .86, .84), .24)
    charcoal = K.material('faucet_gk_charcoal', (.14, .145, .155), .38)
    chrome = K.material('faucet_gk_chrome', (.76, .77, .79), .18, .90)
    wood_dr = K.material('faucet_gk_wood', (.74, .62, .44), .55)
    tray_w = K.material('faucet_gk_tray', (.88, .88, .86), .42)
    white_cab = K.material('faucet_gk_ucab', (.88, .88, .86), .42)
    steel = K.material('faucet_gk_steel', (.54, .55, .57), .24, .88)
    dark = K.material('faucet_gk_dark', (.08, .08, .09), .38)
    plate_b = K.material('faucet_gk_plate', (.18, .44, .56), .32)
    paper_w = K.material('faucet_gk_paper', (.92, .91, .89), .75)

    ct = .036
    # Main wing along y in [-0.42, +0.92], x in [0, +0.62]; L-return wing along y in [+0.36, +0.92], x in [-0.75, 0]
    y_r, y_l = -.42, .92
    depth = .62
    h_top = .88
    dw = .58   # top cutlery drawer width (y in [-0.29, +0.29])
    hdw = dw / 2
    dz1 = -ct - .006   # -0.042
    dz0 = -.205

    parts = [
        # Main white quartz countertop (flush with drawer front plane x = 0)
        K.box('top_main', (0., y_r, -ct), (depth, y_l, 0.), quartz, .002, 1),
        # L-return wing countertop (left side, extending toward -x, clear of robot cart)
        K.box('top_return', (-.32, .50, -ct), (0., y_l, 0.), quartz, .002, 1),
        # Low quartz backsplash along back wall
        K.box('curb_main', (depth - .018, y_r, 0.), (depth, y_l, .090), quartz),
        # Lower charcoal cabinets (leaving cavity for top drawer at y in [-hdw, +hdw], z in [dz0, dz1])
        K.box('cab_below', (.015, y_r, -h_top), (depth, .50, dz0 - .006), charcoal, .002, 1),
        K.box('cab_right', (.015, y_r, dz0 - .006), (depth, -hdw - .008, -ct - .002), charcoal),
        K.box('cab_left', (.015, hdw + .008, dz0 - .006), (depth, .50, -ct - .002), charcoal),
        K.box('cab_back', (depth - .025, -hdw - .008, dz0 - .006), (depth, hdw + .008, -ct - .002), charcoal),
        K.box('cab_ret', (-.30, .50, -h_top), (depth, y_l, -ct - .002), charcoal, .002, 1),
        # Lower decorative bar pulls below the top drawer
        K.box('pull_mid', (-.024, -.16, -.31), (-.012, .16, -.296), chrome, .002, 1),
        K.box('pull_bot', (-.024, -.16, -.54), (-.012, .16, -.526), chrome, .002, 1),
        # Upper white cabinets + built-in stainless microwave (z = +0.52..+0.92 above counter)
        K.box('ucab_r', (.24, y_r, .52), (depth, -.12, 1.15), white_cab, .002, 1),
        K.box('ucab_l', (.24, .44, .52), (depth, y_l, 1.15), white_cab, .002, 1),
        K.box('u_shelf', (.24, -.12, .52), (depth, .44, .545), white_cab),
        K.box('micro_body', (.26, -.10, .545), (depth - .02, .42, .87), steel, .004, 1),
        K.box('micro_door', (.255, -.02, .565), (.262, .38, .85), dark),
        # Props on counter (well clear of spoon drop at x~0.17, y~-0.02 and scoop/jar)
        # Coffee maker on back-left of counter (x = 0.25..0.48, y = +0.08..+0.26)
        K.box('coffee_base', (.26, .08, .0004), (.48, .26, .030), steel, .003, 1),
        K.box('coffee_back', (.38, .09, .030), (.48, .25, .34), dark, .004, 1),
        K.box('coffee_top', (.26, .09, .24), (.48, .25, .34), dark, .004, 1),
        K.move(K.revolve('coffee_carafe', [(0, 0), (.065, 0), (.058, .19), (0, .19)], steel, 24), (.33, .17, .030)),
        # Decorative blue patterned plate leaning against backsplash
        K.move(K.revolve('blue_plate', [(0, 0), (.15, 0), (.15, .016), (0, .016)], plate_b, 28), (.54, .34, .16), (0, 82, 0)),
        # Toaster on left return counter
        K.box('toaster', (.26, .48, .0004), (.46, .68, .175), steel, .008, 2),
    ]
    if with_jar_props:
        # Paper towel roll standing on front-right & white cardboard tube for 2147
        parts += [
            K.move(K.revolve('paper_roll', [(0, 0), (.065, 0), (.065, .28), (0, .28)], paper_w, 24), (.16, -.28, .0004)),
            K.move(K.revolve('card_tube', [(0, 0), (.022, 0), (.022, .285), (0, .285)], paper_w, 18), (.20, .28, .0004)),
        ]

    # Top cutlery drawer (slides along -x; front face at x = 0.000..0.020, bar pull at x = -0.056..-0.044)
    ft0, ft = .000, .020
    bw = hdw - .010
    bd = depth - .06
    bt = .012
    bed_z = -.145  # cutlery tray bed at z = -0.145 (in 2047 TOP=0.093 -> z_world = -0.052, clears fingertips at -0.050)
    dp = [
        K.box('gk_dface', (ft0, -hdw + .004, dz0), (ft, hdw - .004, dz1), charcoal, .002, 1),
        # Horizontal brushed-steel bar pull standing proud of face for clean open-finger hook
        _fine_box('gk_pull_bar', (-.056, -.17, pull_z - .006), (-.044, .17, pull_z + .006), chrome, step=.006),
        K.box('gk_pull_sl', (-.044, .145, pull_z - .005), (ft0 + .002, .160, pull_z + .005), chrome),
        K.box('gk_pull_sr', (-.044, -.160, pull_z - .005), (ft0 + .002, -.145, pull_z + .005), chrome),
        # Maple wood drawer box + white cutlery tray floor & dividers
        K.box('gk_dfloor', (ft, -bw, dz0 + .008), (bd, bw, bed_z), tray_w),
        K.box('gk_dsl', (ft, bw - bt, bed_z), (bd, bw, dz1 - .015), wood_dr),
        K.box('gk_dsr', (ft, -bw, bed_z), (bd, -bw + bt, dz1 - .015), wood_dr),
        K.box('gk_dbk', (bd - bt, -bw + bt, bed_z), (bd, bw - bt, dz1 - .015), wood_dr),
        # Low white cutlery compartment dividers (clear of center spoon bay y in [-0.115, +0.115])
        K.box('gk_div_l', (ft + .02, .120, bed_z), (bd - .04, .135, bed_z + .028), tray_w),
        K.box('gk_div_r', (ft + .02, -.135, bed_z), (bd - .04, -.120, bed_z + .028), tray_w),
    ]
    d = dp[0]
    for p in dp[1:]:
        d = K.join(d, p)
    d.name = 'drawer'
    if with_drawer:
        return cut_up(parts) + [d], {'drawer': dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .38], q0=0.)}
    return cut_up(parts + [d])


@model
def green_room(floor=-.90):
    """TRI modern kitchen room with signature lime-green right accent wall (Ranks 2048, 2047, 2147)."""
    wall = K.material('faucet_gr_wall', (.84, .84, .82), .85)
    green = K.material('faucet_gr_green', (.44, .58, .18), .80)
    wood_fl = K.material('faucet_gr_floor', (.58, .44, .26), .60)
    win = K.material('faucet_gr_win', (.96, .97, 1.0), .20, emit=2.4)
    X0, X1, Y0, Y1, H = -2.0, 1.8, -2.0, 2.2, 1.65
    parts = [
        K.box('floor', (X0 - .1, Y0 - .1, floor - .1), (X1 + .1, Y1 + .1, floor), wood_fl),
        K.box('wall_f', (X1, Y0, floor), (X1 + .1, Y1, H), wall),
        K.box('wall_b', (X0 - .1, Y0, floor), (X0, Y1, H), wall),
        K.box('wall_l', (X0, Y1, floor), (X1, Y1 + .1, H), wall),
        K.box('wall_r', (X0, Y0 - .1, floor), (X1, Y0, H), green),
        # Small bright kitchen window on right side near green wall
        K.box('side_win', (.85, -.95, .20), (1.15, -.88, 1.05), win),
        ceiling(X0, X1, Y0, Y1, H),
    ] + lamps(((.2, .0), (.6, .5), (.6, -.5)), H)
    return cut_up(parts)
