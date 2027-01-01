"""Room 1 (TRI modern office white desk against slate-blue wall) and reusable props (TRI+52ca9b6a, 2023-11-14).

Desk local frame:
  z = 0: desk tabletop surface
  x = 0: slate-blue back wall surface (+x into wall, -x toward front edge at x = -depth)
  y: runs right -> left along the desk (facing the wall).
"""
from models import kit as K


def _dense_box(name, lo, hi, mat, step=.0045):
    import bmesh
    from mathutils import Vector
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    lo, hi = Vector(lo), Vector(hi)
    for v in bm.verts:
        v.co = [(lo[i]+hi[i])/2 + v.co[i]*(hi[i]-lo[i]) for i in range(3)]
    for axis in range(3):
        n = int((hi[axis] - lo[axis]) / step)
        if n >= 2:
            edges = [e for e in bm.edges if abs((e.verts[0].co - e.verts[1].co)[axis]) > .5 * (e.verts[0].co - e.verts[1].co).length]
            bmesh.ops.subdivide_edges(bm, edges=edges, cuts=n - 1, use_grid_fill=True)
    return K._object(name, bm, mat)


@K.model
def white_office_desk(length=5.5, depth=.76, desk_h=.80):
    """Long matte white office desk along a slate-blue wall with open bright office behind/around it."""
    top_m = K.material('sorter_desk_top', (.88, .88, .87), .32)
    leg_m = K.material('sorter_desk_leg', (.18, .19, .21), .45, .5)
    wall_m = K.material('sorter_slate_wall', (.42, .47, .53), .78)
    back_m = K.material('sorter_office_bg', (.72, .73, .75), .75)
    floor_m = K.material('sorter_floor', (.28, .29, .31), .72)
    ceil_m = K.material('sorter_ceil', (.88, .89, .90), .75)
    lamp_m = K.material('sorter_lamp', (1., .99, .96), .5, emit=18.)

    hl = length/2
    parts = [
        # Matte white tabletop (32 mm thick) + steel apron and legs
        K.box('desk_top', (-depth, -hl, -.032), (0., hl, 0.), top_m, .003, 1),
        K.box('desk_apron', (-depth+.05, -hl+.08, -.075), (-.05, hl-.08, -.032), leg_m),
        K.box('leg_l', (-depth+.06, hl-.14, -desk_h), (-.06, hl-.08, -.075), leg_m),
        K.box('leg_r', (-depth+.06, -hl+.08, -desk_h), (-.06, -hl+.14, -.075), leg_m),
        # Slate-blue back wall (wide & tall so no camera sees void)
        K.box('wall_slate', (0., -3.2, -desk_h), (.06, 3.2, 2.2), wall_m),
        # Surrounding open office shell (far away so cameras stay inside, no black void)
        K.box('floor', (-3.2, -3.2, -desk_h-.04), (.06, 3.2, -desk_h), floor_m),
        K.box('ceiling', (-3.2, -3.2, 2.15), (.06, 3.2, 2.22), ceil_m),
        K.box('far_wall', (-3.26, -3.2, -desk_h), (-3.2, 3.2, 2.2), back_m),
        K.box('side_wall_l', (-3.2, 3.16, -desk_h), (.06, 3.22, 2.2), back_m),
        K.box('side_wall_r', (-3.2, -3.22, -desk_h), (.06, -3.16, 2.2), back_m),
        # Bright overhead office LED light panels
        K.box('lamp_0', (-1.2, -1.2, 2.12), (-.1, 1.2, 2.149), lamp_m),
        K.box('lamp_1', (-2.4, -1.2, 2.12), (-1.5, 1.2, 2.149), lamp_m),
    ]
    return K.cut_up(parts)


@K.model
def shape_sorter(size=.140, wall=.0115, cap=0.):
    """Hollow birch-plywood shape-sorting cube (140 mm cube, 11.5 mm walls, open top at z = size, solid base at z = 0).

    Each side wall is built from closed box strips leaving a central cutout window so light passes through as in the video.
    If cap > 0, adds the small white bottle/pod lying on top of the cube (as seen in r305) of height `cap`.
    """
    wood = K.material('sorter_birch', (.80, .74, .56), .58)
    edge = K.material('sorter_birch_edge', (.72, .64, .46), .62)
    h = size/2
    w = wall
    # Cutout window spans [-0.022, +0.022] in width, [0.048, 0.098] in height on each side wall
    cw, z1, z2 = .022, .048, .098
    parts = [K.box('base', (-h, -h, 0.), (h, h, w), wood)]
    # +x and -x walls (full y width [-h, h])
    for sgn, nm in ((1, 'px'), (-1, 'nx')):
        x0, x1 = (h-w, h) if sgn > 0 else (-h, -h+w)
        parts += [
            K.box(f'{nm}_bot', (x0, -h, w), (x1, h, z1), wood),
            K.box(f'{nm}_top', (x0, -h, z2), (x1, h, size), wood),
            K.box(f'{nm}_l', (x0, -h, z1), (x1, -cw, z2), wood),
            K.box(f'{nm}_r', (x0, cw, z1), (x1, h, z2), wood),
        ]
    # +y and -y walls (between x walls: [-h+w, h-w])
    for sgn, nm in ((1, 'py'), (-1, 'ny')):
        y0, y1 = (h-w, h) if sgn > 0 else (-h, -h+w)
        parts += [
            K.box(f'{nm}_bot', (-h+w, y0, w), (h-w, y1, z1), wood),
            K.box(f'{nm}_top', (-h+w, y0, z2), (h-w, y1, size), wood),
            K.box(f'{nm}_l', (-h+w, y0, z1), (-cw, y1, z2), wood),
            K.box(f'{nm}_r', (cw, y0, z1), (h-w, y1, z2), wood),
        ]
    K.paint(parts[2], edge, lambda c, n: n.z > .8)
    if cap > 0:
        cap_m = K.material('sorter_cap_white', (.90, .90, .91), .35)
        # Small white bottle/pod lying on top-back of cube (supports leaning lid without encroaching on gripper path)
        parts.append(K.box('top_cap', (-h+.015, -h+.005, size), (h-.005, .025, size+cap), cap_m, .003, 1))
    return parts


@K.model
def clear_tote(lx=.27, ly=.17, h=.100, wall=.005):
    """Pale frosted rectangular storage tote (drawn pale solid since engine has no glass; origin at bottom center z = 0)."""
    body_m = K.material('sorter_tote_pale', (.84, .86, .88), .28)
    label_m = K.material('sorter_tote_label', (.16, .24, .44), .45)
    hx, hy, w = lx/2, ly/2, wall
    parts = [
        K.box('tote_bot', (-hx+.01, -hy+.01, 0.), (hx-.01, hy-.01, w), body_m),
        K.box('tote_px', (hx-w, -hy, 0.), (hx, hy, h), body_m),
        K.box('tote_nx', (-hx, -hy, 0.), (-hx+w, hy, h), body_m),
        K.box('tote_py', (-hx+w, hy-w, 0.), (hx-w, hy, h), body_m),
        K.box('tote_ny', (-hx+w, -hy, 0.), (hx-w, -hy+w, h), body_m),
        # Flanged lip around top rim
        K.box('lip_px', (hx-w, -hy-.008, h-.006), (hx+.008, hy+.008, h), body_m),
        K.box('lip_nx', (-hx-.008, -hy-.008, h-.006), (-hx+w, hy+.008, h), body_m),
        K.box('lip_py', (-hx+w, hy-w, h-.006), (hx-w, hy+.008, h), body_m),
        K.box('lip_ny', (-hx+w, -hy-.008, h-.006), (hx-w, -hy+w, h), body_m),
        # Blue-and-white Sterilite front sticker on -y face
        K.box('label', (-.045, -hy-.001, .020), (.045, -hy, .062), label_m),
    ]
    return parts


@K.model
def tote_lid(lx=.285, ly=.185, h=.018, wall=.004, recess=False):
    """White rectangular plastic storage tote lid (origin at bottom rim center z = 0, top at z = h).

    If recess=True, builds the Sterilite recessed center deck (z = 0..0.008) with a raised perimeter rim wall (z = 0.008..h)
    so top-down rim pinches grip the raised lip cleanly and edge drops stay well under 1 mm overlap.
    """
    m = K.material('sorter_lid_white', (.93, .93, .92), .30)
    hx, hy, w = lx/2, ly/2, wall
    if recess:
        d = .005
        return [
            K.box('lid_top', (-hx, -hy, 0.), (hx, hy, d), m),
            _dense_box('rim_px', (hx-w, -hy, d), (hx, hy, h), m, .005),
            _dense_box('rim_nx', (-hx, -hy, d), (-hx+w, hy, h), m, .005),
            _dense_box('rim_py', (-hx+w, hy-w, d), (hx-w, hy, h), m, .005),
            _dense_box('rim_ny', (-hx+w, -hy, d), (hx-w, -hy+w, h), m, .005),
        ]
    # Flat-faced top deck + wide perimeter flange (when wall >= 0.010, flat clamping shelf avoids bevel slip)
    if w >= .010:
        d = .005
        return [
            K.box('lid_top', (-hx, -hy, h-d), (hx, hy, h), m),
            K.box('rim_px', (hx-.028, -hy, 0.), (hx, hy, h-d), m),
            K.box('rim_nx', (-hx, -hy, 0.), (-hx+.028, hy, h-d), m),
            K.box('rim_py', (-hx+.028, hy-.028, 0.), (hx-.028, hy, h-d), m),
            K.box('rim_ny', (-hx+.028, -hy, 0.), (hx-.028, -hy+.028, h-d), m),
        ]
    return [
        K.box('lid_top', (-hx, -hy, h-w), (hx, hy, h), m, .002, 1),
        K.box('rim_px', (hx-w, -hy, 0.), (hx, hy, h-w), m),
        K.box('rim_nx', (-hx, -hy, 0.), (-hx+w, hy, h-w), m),
        K.box('rim_py', (-hx+w, hy-w, 0.), (hx-w, hy, h-w), m),
        K.box('rim_ny', (-hx+w, -hy, 0.), (hx-w, -hy+w, h-w), m),
    ]


@K.model
def wood_crate(lx=.165, ly=.125, h=.062, wall=.007, dense=False):
    """Open birch-wood toy crate with red front badge (Melissa & Doug style; origin at bottom center z = 0)."""
    wood = K.material('sorter_crate_wood', (.82, .76, .58), .58)
    red = K.material('sorter_crate_red', (.74, .14, .12), .45)
    hx, hy, w = lx/2, ly/2, wall
    if dense:
        mk = lambda nm, lo, hi, m: _dense_box(nm, lo, hi, m, .0045)
    else:
        mk = K.box
    return [
        K.box('c_bot', (-hx, -hy, 0.), (hx, hy, w), wood),
        mk('c_px', (hx-w, -hy, w), (hx, hy, h), wood),
        mk('c_nx', (-hx, -hy, w), (-hx+w, hy, h), wood),
        mk('c_py', (-hx+w, hy-w, w), (hx-w, hy, h), wood),
        mk('c_ny', (-hx+w, -hy, w), (hx-w, -hy+w, h), wood),
        K.box('c_badge', (-.026, -hy-.001, .024), (.026, -hy, .046), red),
    ]


@K.model
def red_block(lx=.031, ly=.036, h=.034):
    """Chunky bright-red painted wooden shape-sorter block (origin at bottom center z = 0, mesh points every ~4.5 mm)."""
    red = K.material('sorter_block_red', (.78, .12, .10), .45)
    return [_dense_box('block', (-lx/2, -ly/2, 0.), (lx/2, ly/2, h), red, .0045)]


@K.model
def shape_blue_bowl(r_bot=.050, r_top=.082, h=.068, wall=.004):
    """Sky-blue plastic bowl filled with dark colorful beads (for clear tote visual match; origin at bottom z = 0)."""
    blue = K.material('sorter_bowl_blue', (.18, .48, .66), .30)
    fill = K.material('sorter_bowl_fill', (.22, .20, .28), .75)
    prof = [(0., 0.), (r_bot, 0.), (r_top, h-.003), (r_top, h), (r_top-wall, h), (r_bot+.012, h*.58), (0., h*.60)]
    ob = K.revolve('blue_bowl', prof, blue, 32)
    K.paint(ob, fill, lambda c, n: c.z < h*.64 and n.z > .5 and (c.x**2+c.y**2)**.5 < r_top-.012)
    return [ob]


@K.model
def block_tower(side=.026, n=6, h=.026):
    """Wooden letter blocks standing on each other, the lowest and the middle one with a red mark (z = 0 is the desk)."""
    wood, red = K.material('sorter_tower_wood', (.84, .78, .60), .58), K.material('sorter_tower_red', (.70, .16, .12), .5)
    s = side/2
    return [K.box(f'block{i}', (-s, -s, i*h+.0002), (s, s, (i+1)*h), red if i == 1 else wood, .001, 1) for i in range(n)]


@K.model
def blue_cylinder(r=.016, length=.066):
    """Blue wooden cylinder lying on z = 0 along x."""
    return [K.move(K.revolve('blue_cyl', [(0, 0), (r, 0), (r, length), (0, length)], K.material('sorter_cyl_blue', (.03, .12, .52), .45), 28), (-length/2, 0, r), (0, 90, 0))]
