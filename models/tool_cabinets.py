"""(DROID AUTOLab cabinets/drawers/bricks and GuptaLab office filing cabinets)."""
from math import cos, pi, radians, sin

from models import kit as K
from models.kitchen_robot_stand import _strips, slab
from models.lab_tableware import cut_up
from models.kit import TEX, model
from models.room import ceiling, lamps


def _u_handle(name, x, y, z, w, d, r, mat):
    """Chrome U-shaped drawer pull centered at (x, y, z), protruding toward -x."""
    hw = w / 2
    pts = [(x, y - hw, z), (x - d, y - hw, z), (x - d - .001, y - hw + .001, z),
           (x - d - .001, y + hw - .001, z), (x - d, y + hw, z), (x, y + hw, z)]
    return K.sweep(name, pts, K.circle(r, 12), mat, (0, 0, 1))


@model
def beige_cabinet(width=.382, depth=.560, height=.815, drawer='bottom', kick=.038, top=.020, pull=(.068, .065), label=(.175, .210)):
    """Two-drawer beige steel filing cabinet (GuptaLab). Origin at bottom-center of front face;
    body extends to +x (depth), -width/2..+width/2 in y, 0..height in z.
    drawer: 'bottom', 'top', 'both' (joints bottom_drawer and top_drawer) or None (fixed prop). Slides along -x (q > 0 is open).
    kick, top: height of the plate under the bottom drawer and of the rim above the top one; pull, label: heights of handle and label above the foot of the bottom, the top drawer."""
    beige = K.material('tool_cabinet_beige_steel', (.58, .55, .44), .40, .25)
    dark = K.material('tool_cabinet_cab_dark', (.14, .14, .14), .55, .40)
    chrome = K.material('tool_cabinet_cab_chrome', (.76, .77, .78), .18, .92)
    label_bg = K.material('tool_cabinet_label_paper', (.84, .85, .86), .75)
    tool_org = K.material('tool_cabinet_drawer_org', (.78, .24, .08), .45)
    tool_blk = K.material('tool_cabinet_drawer_blk', (.09, .09, .10), .50)

    t = .012   # outer shell wall thickness
    top_t = top
    bot_t = kick
    hw = width / 2
    # Outer shell: left, right, back, top, bottom
    parts = [
        K.box('side_l', (0, hw - t, 0), (depth, hw, height - top_t), beige, .002, 1),
        K.box('side_r', (0, -hw, 0), (depth, -hw + t, height - top_t), beige, .002, 1),
        K.box('back', (depth - t, -hw + t, 0), (depth, hw - t, height - top_t), beige, .002, 1),
        K.box('top', (-.002, -hw, height - top_t), (depth, hw, height), beige, .002, 1),
        K.box('bottom', (0, -hw + t, 0), (depth - t, hw - t, bot_t), beige, .001, 1),
    ]

    # Two drawer vertical bays: bottom bay and top bay
    mid_z = (bot_t + height - top_t) / 2
    gap = .005
    bays = {
        'bottom': (bot_t + gap, mid_z - gap),
        'top': (mid_z + gap, height - top_t - gap),
    }

    def make_drawer(tag, z0, z1, moving):
        # Front face sits flush at x=0..-face_t (face thickness 16mm), box extends into +x
        ft = .016
        bw = hw - t - .007  # 7 mm clearance on each side inside carcass
        bd = depth - t - .040
        bz0 = z0 + .004
        bz1 = z1 - .010
        bt = .006
        face = K.box(f'{tag}_face', (0, -hw + t + .003, z0), (ft, hw - t - .003, z1), beige, .002, 1)
        # Chrome U-handle + silver label holder
        zc = 0.5 * (z0 + z1)
        hz = z0 + pull[tag == 'top']
        hdl = _u_handle(f'{tag}_hdl', .001, 0, hz, .092, .026, .0045, chrome)
        lz = z0 + label[tag == 'top']
        lbl_frame = K.box(f'{tag}_lf', (-.003, -.042, lz - .030), (.001, .042, lz + .030), chrome, .001, 1)
        lbl_card = K.box(f'{tag}_lc', (-.0038, -.035, lz - .024), (-.0025, .035, lz + .024), label_bg)
        dp = [face, hdl, lbl_frame, lbl_card]
        if moving:
            # Open-top steel drawer box with rails & some fixed interior tool clutter
            dp += [
                K.box(f'{tag}_floor', (ft, -bw, bz0), (bd, bw, bz0 + bt), dark),
                K.box(f'{tag}_sl', (ft, bw - bt, bz0 + bt), (bd, bw, bz1 - .04), beige),
                K.box(f'{tag}_sr', (ft, -bw, bz0 + bt), (bd, -bw + bt, bz1 - .04), beige),
                K.box(f'{tag}_bk', (bd - bt, -bw + bt, bz0 + bt), (bd, bw - bt, bz1 - .04), dark),
                # Interior props (fixed to drawer)
                K.box(f'{tag}_clut1', (ft + .06, -.10, bz0 + bt), (ft + .26, .08, bz0 + .09), tool_blk, .004, 1),
                K.box(f'{tag}_clut2', (ft + .12, -.12, bz0 + .09), (ft + .28, -.02, bz0 + .14), tool_org, .004, 1),
            ]
        d = dp[0]
        for p in dp[1:]:
            d = K.join(d, p)
        d.name = ('drawer' if drawer != 'both' else f'{tag}_drawer') if moving else f'{tag}_fixed'
        return d

    moving = []
    for tag, (z0, z1) in bays.items():
        (moving if drawer in (tag, 'both') else parts).append(make_drawer(tag, z0, z1, drawer in (tag, 'both')))

    if not moving:
        return cut_up(parts)
    return cut_up(parts) + moving, {d.name: dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .38], q0=0.) for d in moving}


@model
def white_cabinet(width=.396, depth=.500, height=.700, drawer='top'):
    """Two-drawer white/light-grey metal filing cabinet (GuptaLab left cabinet).
    Origin at bottom-center of front face; body extends to +x, -width/2..+width/2 in y, 0..height in z.
    Drawers have a recessed angled pull strip along their top edge and a lock on top-right. drawer: as in beige_cabinet."""
    white = K.material('tool_cabinet_white_steel', (.76, .77, .76), .35, .18)
    dark = K.material('tool_cabinet_wcab_dark', (.10, .10, .11), .55, .35)
    chrome = K.material('tool_cabinet_wcab_lock', (.72, .73, .74), .20, .90)

    t = .012
    top_t = .034  # top frame rail containing lock
    bot_t = .020
    hw = width / 2
    parts = [
        K.box('checkerboard_side_l', (0, hw - t, 0), (depth, hw, height - top_t), white, .002, 1),
        K.box('checkerboard_side_r', (0, -hw, 0), (depth, -hw + t, height - top_t), white, .002, 1),
        K.box('checkerboard_back', (depth - t, -hw + t, 0), (depth, hw - t, height - top_t), white, .002, 1),
        K.box('checkerboard_top', (0, -hw, height - top_t), (depth, hw, height), white, .002, 1),
        K.box('checkerboard_bot', (0, -hw + t, 0), (depth - t, hw - t, bot_t), white, .001, 1),
        # Lock cylinder near top-right (toward -y in cabinet frame)
        K.move(K.revolve('checkerboard_lock', [(0, 0), (.009, 0), (.009, .004), (0, .004)], chrome, 20),
               (-.003, -hw + .042, height - .017), (0, -90, 0)),
    ]

    mid_z = (bot_t + height - top_t) / 2
    gap = .005
    bays = {
        'bottom': (bot_t + gap, mid_z - gap),
        'top': (mid_z + gap, height - top_t - gap),
    }

    def make_drawer(tag, z0, z1, moving):
        ft = .018
        bw = hw - t - .007
        bd = depth - t - .040
        bz0 = z0 + .004
        bz1 = z1 - .012
        bt = .006
        face = K.box(f'checkerboard_{tag}_face', (0, -hw + t + .003, z0), (ft, hw - t - .003, z1), white, .002, 1)
        # Subtle recessed shadow groove near top of front face
        groove = K.box(f'checkerboard_{tag}_grv', (-.0008, -hw + t + .008, z1 - .014), (.001, hw - t - .008, z1 - .005), dark)
        dp = [face, groove]
        if moving:
            dp += [
                K.box(f'checkerboard_{tag}_floor', (ft, -bw, bz0), (bd, bw, bz0 + bt), dark),
                K.box(f'checkerboard_{tag}_sl', (ft, bw - bt, bz0 + bt), (bd, bw, bz1 - .03), dark),
                K.box(f'checkerboard_{tag}_sr', (ft, -bw, bz0 + bt), (bd, -bw + bt, bz1 - .03), dark),
                K.box(f'checkerboard_{tag}_bk', (bd - bt, -bw + bt, bz0 + bt), (bd, bw - bt, bz1 - .03), dark),
            ]
        d = dp[0]
        for p in dp[1:]:
            d = K.join(d, p)
        d.name = ('drawer' if drawer != 'both' else f'{tag}_drawer') if moving else f'checkerboard_{tag}_fixed'
        return d

    moving = []
    for tag, (z0, z1) in bays.items():
        (moving if drawer in (tag, 'both') else parts).append(make_drawer(tag, z0, z1, drawer in (tag, 'both')))

    if not moving:
        return cut_up(parts)
    return cut_up(parts) + moving, {d.name: dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .38], q0=0.) for d in moving}


def _fine_box(name, lo, hi, mat, step=.004):
    """Closed axis-aligned box with mesh vertices spaced ~step (4 mm) along all edges and faces,
    so gripper jaws never sink into flat faces."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    lo, hi = K.Vector(lo), K.Vector(hi)
    for v in bm.verts:
        v.co = [(lo[i] + hi[i]) / 2 + v.co[i] * (hi[i] - lo[i]) for i in range(3)]
    for axis in range(3):
        span = hi[axis] - lo[axis]
        cuts = max(1, int(round(span / step)) - 1)
        if cuts > 0:
            edges = [e for e in bm.edges if abs(e.verts[0].co[axis] - e.verts[1].co[axis]) > 0.5 * span / (cuts + 1)]
            # Only edges parallel to this axis
            edges = [e for e in bm.edges
                     if abs(e.verts[0].co[axis] - e.verts[1].co[axis]) > 1e-5
                     and all(abs(e.verts[0].co[j] - e.verts[1].co[j]) < 1e-5 for j in range(3) if j != axis)]
            if edges:
                bmesh.ops.subdivide_edges(bm, edges=edges, cuts=cuts, use_grid_fill=True)
    return K._object(name, bm, mat)


@model
def stubby_driver(diam=.0340):
    """Stubby black-and-yellow screwdriver lying flat on z = 0, centered at handle middle.
    Handle runs along -x..+x (-0.032..+0.026), steel shaft along +x (+0.026..+0.058).
    Dense radial & axial rings (~4 mm spacing) for reliable jaw contact."""
    r = diam / 2
    black = K.material('tool_cabinet_drv_black', (.08, .08, .09), .55)
    yellow = K.material('tool_cabinet_drv_yellow', (.88, .76, .06), .42)
    steel = K.material('tool_cabinet_drv_steel', (.75, .76, .78), .22, .92)
    # Profile in (radius, z) then rotate so axis lies along +x and bottom rests on z = 0
    prof = [
        (0.0, -.032), (r * .72, -.032), (r * .92, -.029),
        (r * .98, -.024), (r, -.018), (r, -.012), (r, -.006),
        (r, 0.0), (r, .006), (r, .012), (r * .96, .018),
        (r * .84, .022), (r * .62, .025), (.0055, .026),
        (.0032, .028), (.0032, .036), (.0032, .044), (.0032, .052), (.0026, .058), (0.0, .058),
    ]
    ob = K.revolve('stubby_driver', prof, black, 28)
    K.paint(ob, yellow, lambda c, n: c.z < -.027 or (abs(c.z + .012) < .004 and abs(c.y) < .006))
    K.paint(ob, steel, lambda c, n: c.z > .0265)
    # Rotate +z -> +x (90 deg about +y) and lift by r so bottom rests on z = 0
    K.move(ob, (0, 0, r), (0, 90, 0))
    return [ob]


@model
def tool_cabinet(width=.660, depth=.500, height=.900):
    """AUTOLab Seville UltraHD rolling steel tool cabinet with wooden butcher-block top.
    Origin at front-center of wooden top surface (z = 0 is wood top; cabinet extends +x, -w/2..+w/2 in y, -height..0 in z).
    Top drawer slides along -x (q > 0 is open)."""
    wood = K.material('tool_cabinet_butcher_wood', rough=.38, image=_strips(TEX / 'sink_unit_wood.jpg', [.86, .74, .48], [.78, .65, .39], 6, 1, 23, 1.0))
    silver = K.material('tool_cabinet_cab_silver', (.62, .63, .64), .32, .75)
    steel = K.material('tool_cabinet_drawer_dark_steel', (.16, .17, .18), .30, .72)
    chrome = K.material('tool_cabinet_pull_chrome', (.78, .79, .80), .18, .92)
    liner = K.material('tool_cabinet_drawer_liner', (.08, .08, .09), .80)
    black_arch = K.material('tool_cabinet_arch_black', (.09, .09, .10), .50)
    card = K.material('tool_cabinet_arch_card', (.62, .50, .34), .75)
    t_org = K.material('tool_cabinet_t_org', (.85, .30, .06), .45)
    t_blu = K.material('tool_cabinet_t_blu', (.14, .28, .68), .45)
    t_yel = K.material('tool_cabinet_t_yel', (.88, .76, .08), .45)

    hw = width / 2
    wt = .038  # butcher block wood top thickness
    # Top drawer bay: z from -0.175 to -0.046 (height ~129 mm)
    dz0, dz1 = -.178, -.044
    t = .028  # silver outer frame side pillar width
    parts = [
        slab('wood_top', (-.010, -hw, -wt), (depth, hw, 0.), wood, .6, .003, 1),
        # Silver steel carcass around top drawer and lower body
        K.box('frame_l', (0, hw - t, -height), (depth, hw, -wt - .001), silver, .002, 1),
        K.box('frame_r', (0, -hw, -height), (depth, -hw + t, -wt - .001), silver, .002, 1),
        K.box('frame_back', (depth - .020, -hw + t, -height), (depth, hw - t, -wt - .001), silver),
        K.box('lower_body', (0, -hw + t, -height), (depth - .020, hw - t, dz0 - .005), steel, .002, 1),
        # Decorative lower drawer chrome pulls
        K.box('pull_2', (-.012, -.12, -.24), (0, .12, -.215), chrome, .002, 1),
        K.box('pull_3', (-.012, -.12, -.37), (0, .12, -.345), chrome, .002, 1),
        K.box('pull_4', (-.012, -.12, -.52), (0, .12, -.495), chrome, .002, 1),
        # Curved black arch on cardboard resting on far-left of wooden top (away from screwdriver)
        K.box('arch_pad', (.06, .14, .0004), (.44, .30, .022), card, .002, 1),
        K.box('arch_bar', (.09, .18, .022), (.41, .27, .062), black_arch, .004, 1),
    ]

    # Moving top drawer: front face at x = 0..0.018, open-top tray inside extending to x = depth - 0.045
    ft = .018
    bw = hw - t - .007  # 7 mm clearance per side
    bd = depth - .045
    bt = .008
    # Floor high enough that dropped screwdriver rests on the tool bed cleanly (as in video where drawer is full of tools)
    bed_z = dz0 + .035
    dp = [
        K.box('td_face', (0, -hw + t + .004, dz0), (ft, hw - t - .004, dz1), steel, .002, 1),
        K.box('td_pull', (-.012, -.09, (dz0 + dz1) / 2 - .014), (.001, .09, (dz0 + dz1) / 2 + .014), chrome, .002, 1),
        K.box('td_floor', (ft, -bw, dz0 + .004), (bd, bw, bed_z), liner),
        K.box('td_sl', (ft, bw - bt, bed_z), (bd, bw, dz1 - .010), silver),
        K.box('td_sr', (ft, -bw, bed_z), (bd, -bw + bt, dz1 - .010), silver),
        K.box('td_bk', (bd - bt, -bw + bt, bed_z), (bd, bw - bt, dz1 - .010), silver),
        # Low tool-clutter bumps fixed on the drawer bed (leaving clear drop pocket near center-front)
        K.box('td_t1', (.16, .10, bed_z), (.34, .22, bed_z + .026), t_org, .004, 1),
        K.box('td_t2', (.18, -.20, bed_z), (.36, -.08, bed_z + .024), t_blu, .004, 1),
        K.box('td_t3', (.30, -.04, bed_z), (.40, .10, bed_z + .022), t_yel, .004, 1),
    ]
    d = dp[0]
    for p in dp[1:]:
        d = K.join(d, p)
    d.name = 'drawer'
    return cut_up(parts) + [d], {'drawer': dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .38], q0=0.)}


@model
def tool_room(floor=-.90):
    """Dark AUTOLab room around the tool cabinet."""
    wall = K.material('tool_cabinet_tr_wall', (.28, .29, .30), .88)
    carpet = K.material('tool_cabinet_tr_carpet', (.15, .155, .17), .95)
    dark = K.material('tool_cabinet_tr_dark', (.08, .08, .09), .85)
    X0, X1, Y0, Y1, H = -2.2, 2.2, -2.2, 2.2, 1.85
    parts = [
        K.box('floor', (X0 - .1, Y0 - .1, floor - .1), (X1 + .1, Y1 + .1, floor), carpet),
        K.box('wall_f', (X1, Y0, floor), (X1 + .1, Y1, H), wall),
        K.box('wall_b', (X0 - .1, Y0, floor), (X0, Y1, H), wall),
        K.box('wall_l', (X0, Y1, floor), (X1, Y1 + .1, H), wall),
        K.box('wall_r', (X0, Y0 - .1, floor), (X1, Y0, H), wall),
        # Dark curtain behind cabinet
        K.box('curtain', (1.20, -.40, floor + .01), (1.28, 1.40, H - .05), dark),
        ceiling(X0, X1, Y0, Y1, H),
    ] + lamps(((.2, .0), (.6, .6), (.6, -.6)), H)
    return cut_up(parts)


@model
def duplo_brick(rgb=(.14, .65, .88), length=.0630, width=.0318, body_h=.0192, stud_h=.0045, upside_down=False, on_side=False):
    """Standard 2x4 Duplo brick resting on z = 0, centered in XY, long axis along X.
    All faces subdivided to ~4 mm mesh spacing so gripper pads never sink into flat faces."""
    mat = K.material(f'tool_cabinet_duplo_{int(rgb[0]*99)}_{int(rgb[1]*99)}_{int(rgb[2]*99)}', rgb, .32)
    body = _fine_box('brick_body', (-length / 2, -width / 2, 0.), (length / 2, width / 2, body_h), mat, step=.004)
    # 2 x 4 studs on top (15.8 mm pitch, radius 4.7 mm)
    pitch = length / 4
    sr = .0047
    for ix in range(4):
        for iy in range(2):
            sx = (ix - 1.5) * pitch
            sy = (iy - 0.5) * (width / 2)
            stud = K.revolve(f'stud_{ix}_{iy}', [(0, body_h - .0005), (sr, body_h - .0005),
                                                (sr, body_h + stud_h - .0006), (sr - .0006, body_h + stud_h),
                                                (0, body_h + stud_h)], mat, 16)
            K.move(stud, (sx, sy, 0))
            body = K.join(body, stud)
    total_h = body_h + stud_h
    if upside_down:
        K.move(body, (0, 0, total_h), (180, 0, 0))
    elif on_side:
        # Rest on side face (y = -width/2 -> z = 0), so z span is width, y span is total_h
        K.move(body, (0, -total_h / 2, width / 2), (90, 0, 0))
    body.name = 'brick'
    return [body]


@model
def workbench_cab(width=1.45, depth=.58, height=.90, dw=.445):
    """AUTOLab long wooden workbench over dark steel drawer cabinet (Rank 1423).
    Origin at front-center of the middle drawer bay on the wooden top surface (z = 0).
    Body extends +x (depth), -width/2..+width/2 in y, -height..0 in z.
    Middle top drawer slides along -x (q > 0 is open)."""
    wood = K.material('tool_cabinet_wb_wood', rough=.40, image=_strips(TEX / 'sink_unit_wood.jpg', [.82, .60, .28], [.74, .52, .22], 6, 1, 17, 1.0))
    steel = K.material('tool_cabinet_wb_steel', (.13, .14, .15), .32, .70)
    trim = K.material('tool_cabinet_wb_trim', (.62, .63, .64), .30, .75)
    chrome = K.material('tool_cabinet_wb_chrome', (.78, .79, .80), .18, .92)
    tray_wood = K.material('tool_cabinet_wb_tray', (.72, .54, .30), .50)
    white_box = K.material('tool_cabinet_wb_wbox', (.88, .88, .86), .55)
    book_bg = K.material('tool_cabinet_wb_book', (.80, .76, .66), .65)
    liner = K.material('tool_cabinet_wb_liner', (.12, .12, .13), .75)

    hw = width / 2
    hdw = dw / 2
    wt = .024
    # Overlay drawer face stands proud of the cabinet carcass & wooden top (x_carcass = +0.026)
    cx = .026
    # Top drawer bay directly below silver front trim bar: z from -0.175 to -0.055
    dz0, dz1 = -.175, -.055
    parts = [
        slab('wb_top', (cx, -hw, -wt), (depth, hw, 0.), wood, .7, .003, 1),
        # Silver trim strip below wooden top
        K.box('wb_trim', (cx, -hw, -wt - .014), (cx + .018, hw, -wt - .001), trim),
        # Left bank of drawers (y > hdw + 0.012)
        K.box('bank_l', (cx, hdw + .012, -height), (depth, hw, -wt - .015), steel, .002, 1),
        # Right bank of drawers (y < -hdw - 0.012)
        K.box('bank_r', (cx, -hw, -height), (depth, -hdw - .012, -wt - .015), steel, .002, 1),
        # Back & lower middle bank (below top drawer)
        K.box('bank_bk', (depth - .020, -hdw - .012, -height), (depth, hdw + .012, -wt - .015), steel),
        K.box('bank_mid_lo', (cx, -hdw - .012, -height), (depth - .020, hdw + .012, dz0 - .006), steel, .002, 1),
        # Background props on wooden workbench top (well clear of the blue brick at y~+0.09)
        K.box('wood_tray', (.18, .24, 0.), (.46, .66, .065), tray_wood, .002, 1),
        K.box('white_card', (.04, .28, 0.), (.16, .46, .085), white_box, .002, 1),
        K.box('books', (.24, -.12, .0004), (.48, .10, .145), book_bg, .003, 1),
        K.box('white_tall', (.14, -.30, .0004), (.24, -.21, .110), white_box, .002, 1),
    ]

    # Moving top-middle drawer
    ft = .022
    bw = hdw - .006
    bd = depth - .045
    bt = .008
    bed_z = dz0 + .022
    dp = [
        _fine_box('wb_dface', (0, -hdw + .004, dz0), (ft, hdw - .004, dz1), steel, step=.008),
        K.box('wb_dpull', (-.004, -.09, (dz0 + dz1) / 2 - .014), (.001, .09, (dz0 + dz1) / 2 + .014), chrome, .001, 1),
        K.box('wb_dfloor', (ft, -bw, dz0 + .004), (bd, bw, bed_z), liner),
        K.box('wb_dsl', (ft, bw - bt, bed_z), (bd, bw, dz1 - .010), trim),
        K.box('wb_dsr', (ft, -bw, bed_z), (bd, -bw + bt, dz1 - .010), trim),
        K.box('wb_dbk', (bd - bt, -bw + bt, bed_z), (bd, bw - bt, dz1 - .010), trim),
    ]
    d = dp[0]
    for p in dp[1:]:
        d = K.join(d, p)
    d.name = 'drawer'
    return cut_up(parts) + [d], {'drawer': dict(joint='slide', axis=[-1., 0., 0.], limits=[0., .32], q0=0.)}


@model
def workbench_room(floor=-.90):
    """AUTOLab room behind the wooden workbench (blue wall panels, carpet, ceiling)."""
    blue = K.material('tool_cabinet_wbr_blue', (.22, .45, .72), .75)
    wall = K.material('tool_cabinet_wbr_wall', (.35, .36, .37), .85)
    carpet = K.material('tool_cabinet_wbr_carpet', (.16, .165, .18), .95)
    X0, X1, Y0, Y1, H = -2.2, 1.30, -2.2, 2.2, 1.90
    parts = [
        K.box('floor', (X0 - .1, Y0 - .1, floor - .1), (X1 + .1, Y1 + .1, floor), carpet),
        K.box('wall_f', (X1, Y0, floor), (X1 + .1, Y1, H), wall),
        K.box('blue_panel', (X1 - .015, -1.0, .05), (X1 - .001, 1.2, 1.10), blue),
        K.box('wall_b', (X0 - .1, Y0, floor), (X0, Y1, H), wall),
        K.box('wall_l', (X0, Y1, floor), (X1, Y1 + .1, H), wall),
        K.box('wall_r', (X0, Y0 - .1, floor), (X1, Y0, H), wall),
        ceiling(X0, X1, Y0, Y1, H),
    ] + lamps(((.0, .0), (.4, .6), (.4, -.6)), H)
    return cut_up(parts)


@model
def tool_black_bowl(r=.100, height=.050, foot=.052, wall=.0045):
    """Matte black shallow plastic bowl standing on z = 0."""
    black = K.material('tool_cabinet_bowl_black', (.05, .052, .055), .35)
    line = K.smooth([(foot, .0010), (.072, .005), (.086, .016), (.095, .031), (r, height - .0012)], 6)
    inside = K.smooth([(0, .0050), (.045, .0052), (.068, .009), (.081, .018), (.090, .032), (r - wall, height - .0012)], 6)
    bowl = K.revolve('black_bowl', [(0, .0015), (foot - .004, .0015), (foot - .002, 0), (foot, 0)]
                     + [tuple(p) for p in line] + [(r - wall / 2, height)]
                     + [tuple(p) for p in inside[::-1]][:-1] + [(0, .0050)], black, 72)
    return [bowl]


@model
def rubiks_cube(size=.057):
    """Standard 3x3 Rubik's cube standing on z = 0, centered in XY."""
    blk = K.material('tool_cabinet_rc_blk', (.06, .06, .06), .40)
    cols = [
        K.material('tool_cabinet_rc_red', (.82, .12, .08), .35),
        K.material('tool_cabinet_rc_blu', (.08, .28, .78), .35),
        K.material('tool_cabinet_rc_org', (.92, .42, .05), .35),
        K.material('tool_cabinet_rc_grn', (.10, .62, .22), .35),
        K.material('tool_cabinet_rc_yel', (.92, .80, .06), .35),
        K.material('tool_cabinet_rc_wht', (.90, .90, .89), .35),
    ]
    h = size / 2
    cube = K.box('rc_body', (-h, -h, 0), (h, h, size), blk, .002, 2)
    # Paint each face a distinct sticker color
    K.paint(cube, cols[0], lambda c, n: n.z > .9 and abs(c.x) < h - .003 and abs(c.y) < h - .003)
    K.paint(cube, cols[1], lambda c, n: n.x < -.9 and abs(c.y) < h - .003 and .003 < c.z < size - .003)
    K.paint(cube, cols[5], lambda c, n: n.y < -.9 and abs(c.x) < h - .003 and .003 < c.z < size - .003)
    K.paint(cube, cols[3], lambda c, n: n.x > .9 and abs(c.y) < h - .003 and .003 < c.z < size - .003)
    K.paint(cube, cols[4], lambda c, n: n.y > .9 and abs(c.x) < h - .003 and .003 < c.z < size - .003)
    return [cube]


@model
def peach(r=.038, h=.068):
    """Artificial peach (pink/yellow body with small green leaf) resting on z = 0."""
    skin = K.material('tool_cabinet_peach_skin', (.88, .54, .34), .55)
    leaf = K.material('tool_cabinet_peach_leaf', (.16, .52, .18), .45)
    pts = [(0, 0), (r * .55, .003), (r * .88, .012), (r, .026), (r * .98, .042),
           (r * .82, .056), (r * .50, .065), (0, h)]
    ob = K.revolve('peach', pts, skin, 28)
    lf = K.box('leaf', (-.004, -.018, h - .004), (.004, .002, h + .004), leaf, .002, 1)
    return [K.join(ob, lf)]


@model
def cubby_desk(width=1.06, depth=.38, height=.72):
    """White cubby-shelf desk (AUTOLab 5d05c5aa). Origin at center of top surface (z = 0);
    x in [-depth/2, +depth/2], y in [-width/2, +width/2], z in [-height, 0]."""
    white = K.material('tool_cabinet_desk_white', (.88, .88, .87), .38)
    hw, hd = width / 2, depth / 2
    t = .018
    parts = [
        K.box('desk_top', (-hd, -hw, -t), (hd, hw, 0.), white, .002, 1),
        K.box('desk_bot', (-hd, -hw, -height), (hd, hw, -height + t), white, .002, 1),
        K.box('desk_sl', (-hd, hw - t, -height + t), (hd, hw, -t), white),
        K.box('desk_sr', (-hd, -hw, -height + t), (hd, -hw + t, -t), white),
        K.box('desk_div1', (-hd + .005, -hw / 3 - t / 2, -height + t), (hd - .005, -hw / 3 + t / 2, -t), white),
        K.box('desk_div2', (-hd + .005, hw / 3 - t / 2, -height + t), (hd - .005, hw / 3 + t / 2, -t), white),
        K.box('desk_mid', (-hd + .005, -hw + t, -height / 2 - t / 2), (hd - .005, hw - t, -height / 2 + t / 2), white),
    ]
    return cut_up(parts)


@model
def cubby_room(floor=-.72):
    """AUTOLab bright office room around the white cubby desk (whiteboard wall, door, background desk)."""
    wall = K.material('tool_cabinet_cr_wall', (.76, .77, .76), .80)
    carpet = K.material('tool_cabinet_cr_carpet', (.18, .185, .20), .95)
    desk_w = K.material('tool_cabinet_cr_desk', (.52, .42, .32), .55)
    black = K.material('tool_cabinet_cr_blk', (.08, .08, .09), .50)
    X0, X1, Y0, Y1, H = -2.0, 1.70, -2.0, 1.90, 1.95
    parts = [
        K.box('floor', (X0 - .1, Y0 - .1, floor - .1), (X1 + .1, Y1 + .1, floor), carpet),
        K.box('wall_f', (X1, Y0, floor), (X1 + .1, Y1, H), wall),
        K.box('wall_b', (X0 - .1, Y0, floor), (X0, Y1, H), wall),
        K.box('wall_l', (X0, Y1, floor), (X1, Y1 + .1, H), wall),
        K.box('wall_r', (X0, Y0 - .1, floor), (X1, Y0, H), wall),
        # Background brown desk & black case
        K.box('bg_desk', (1.05, -.85, -.05), (1.65, .60, -.01), desk_w, .003, 1),
        K.box('bg_case', (.95, .65, floor + .01), (1.35, 1.15, .12), black, .008, 1),
        ceiling(X0, X1, Y0, Y1, H),
    ] + lamps(((.2, .0), (.8, .5), (.8, -.5)), H)
    return cut_up(parts)
