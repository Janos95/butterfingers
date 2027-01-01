"""(workshop tables: DROID TRI & WEIRD)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import _strips
from models.motions import _ply


@K.model
def sorter_slide(size=.139, wall=.0065, deep=.008, hole=.0345, at=(-.030, .0215)):
    """Shape-sorting box of birch plywood (139 mm cube) with a sliding lid joint along -y.
    q = 0 is fully closed (lid flush with -y face); q > 0 slides the lid out towards -y (limits [0, 0.10]).
    Grooves are cut into the +x, -x, and +y walls with 0.8 mm clearance so the lid clears the box body.
    """
    ply, a = _ply(), size/2
    lid_t = .0060
    z_top = size - deep
    z_bot = z_top - lid_t
    clr = .0008
    c = K.box('sorter', (-a, -a, 0), (a, a, size), ply, .0012, 2)
    K.cut(c, K.box('room', (-a+wall, -a+wall, wall), (a-wall, a-wall, size+.1), ply))
    K.cut(c, K.box('mouth', (-a+wall-.0030, -a-.1, z_bot-clr), (a-wall+.0030, -a+wall+.02, size+.1), ply))
    K.cut(c, K.box('groove', (-a+wall-.0030, -a-.02, z_bot-clr), (a-wall+.0030, a-wall+.0015, z_top+clr), ply))
    K.join(c, K.box('ledge', (-a+wall-.002, -a+.0015, z_bot-.0040), (a-wall+.002, -a+.0050, z_bot-clr-.0004), ply))
    side = lambda n, shape, u, v: K.cut(c, K.move(K.extrude(n, shape, -.01, .01, ply), (-a, u, v), (90, 0, -90)))
    side('tri', [(-.018, -.012), (.018, -.012), (0, .018)], .030, .095)
    side('oval', K.oval(0, 0, .024, .013, .013, 2, 32), -.030, .095)
    side('diamond', [(0, -.021), (.017, 0), (0, .021), (-.017, 0)], .004, .045)
    front = lambda n, shape, u, v: K.cut(c, K.move(K.extrude(n, shape, -.01, .01, ply), (u, -a, v), (90, 0, 0)))
    front('five', K.circle(.017, 5), .030, .088)
    front('cross', K.circle(.015, 6), -.032, .078)
    front('tri2', [(-.016, -.014), (.016, -.014), (0, .016)], .004, .038)
    lid = K.box('lid', (-a+wall-.0022, -a, z_bot), (a-wall+.0022, a-wall-.0004, z_top), ply, .0006, 1)
    q = hole/2
    K.cut(lid, K.extrude('square', K.rounded_rect((at[0]-q, at[1]-q), (at[0]+q, at[1]+q), .0022, 4), size-.05, size+.1, ply))
    K.cut(lid, K.extrude('clover', [(.027+(.0158+.0036*cos(4*t+pi))*cos(t), .021+(.0158+.0036*cos(4*t+pi))*sin(t)) for t in (2*pi*k/72 for k in range(72))], size-.05, size+.1, ply))
    K.cut(lid, K.extrude('triangle', [(-.027, -.013), (-.006, -.049), (.015, -.013)], size-.05, size+.1, ply))
    return [K.box_uv(c, .2), K.box_uv(lid, .2)], dict(lid=dict(joint='slide', axis=[0., -1., 0.], limits=[0., .10], q0=0.))


@K.model
def sorter_table(x0=.36, x1=.94, y0=-1.30, y1=1.30, ground=-.74, h=2.0):
    """Long white TRI workshop table (2023-10-12) in a bright lab room: warm slatted wood accent wall behind (+x),
    office chairs, glass conference partition on the -y end, window on the +y end, dark grey carpet floor.
    Origin on the table's top surface (z = 0) at robot x, y = 0.
    """
    white = K.material('sorter_tri_top', (.88, .88, .87), .26)
    edge = K.material('sorter_tri_edge', (.78, .78, .77), .35)
    leg = K.material('sorter_tri_leg', (.12, .12, .13), .45)
    carpet = K.material('sorter_tri_carpet', (.06, .065, .07), .95)
    wall = K.material('sorter_tri_wall', (.78, .78, .76), .90)
    wood_wall = K.material('sorter_tri_woodwall', rough=.55, image=_strips(K.TEX/'sorter_tri_woodwall.jpg', [.58, .41, .22], [.44, .30, .15], 12, 3, 71))
    glass = K.material('sorter_tri_glass', (.35, .42, .45), .15)
    window = K.material('sorter_tri_win', (.75, .86, .98), .4, emit=2.2)
    chair = K.material('sorter_tri_chair', (.58, .57, .53), .85)
    dark = K.material('sorter_tri_dark', (.04, .042, .045), .4)

    parts = [
        K.box('table_top', (x0, y0, -.030), (x1, y1, 0), white, .003, 2),
        K.box('apron', (x0+.05, y0+.05, -.070), (x1-.05, y1-.05, -.0302), edge),
    ]
    for xi in (x0+.06, x1-.06):
        for yi in (y0+.10, -.30, .60, y1-.10):
            parts.append(K.box(f'leg_{xi:.2f}_{yi:.2f}', (xi-.022, yi-.022, ground+.0002), (xi+.022, yi+.022, -.0702), leg, .003, 1))
    # Background laptop on the far -y side of the table (out of workspace)
    parts.append(K.box('laptop', (.50, -.76, .0003), (.76, -.44, .024), dark, .003, 1))
    # Office chair behind table (+x)
    parts += [
        K.box('chair_seat', (1.12, -.15, -.28), (1.58, .35, -.22), chair, .02, 3),
        K.box('chair_back', (1.52, -.13, -.20), (1.60, .33, .36), chair, .02, 3),
        K.box('chair_stem', (1.33, .08, ground+.0002), (1.39, .14, -.2802), leg),
    ]
    # Room enclosure
    X0, X1, Y0, Y1 = -1.6, 2.2, -2.2, 2.2
    parts += [
        K.box('floor', (X0-.1, Y0-.1, ground-.08), (X1+.1, Y1+.1, ground), carpet),
        K.box('wall_wood', (X1, Y0-.1, ground), (X1+.1, Y1+.1, h), wood_wall),
        K.box('wall_front', (X0-.1, Y0-.1, ground), (X0, Y1+.1, h), wall),
        K.box('wall_left', (X0, Y1, ground), (X1, Y1+.1, h), wall),
        K.box('wall_right', (X0, Y0-.1, ground), (X1, Y0, h), glass),
        K.box('win_pane', (X0+.2, Y1-.03, -.1), (X1-.2, Y1-.001, h-.2), window),
        K.box('ceiling', (X0-.1, Y0-.1, h+.0002), (X1+.1, Y1+.1, h+.08), K.material('sorter_tri_ceil', (.86, .86, .85), .9)),
    ]
    lamp = K.material('sorter_tri_lamp', (1., .99, .97), .5, emit=16.)
    for i, (xa, xb, ya, yb) in enumerate(((.3, .9, -.8, -.2), (.3, .9, .2, .8), (-.8, -.2, -.3, .3))):
        parts.append(K.box(f'lamp_{i}', (xa, ya, h-.04), (xb, yb, h-.0005), lamp))
    return parts


def _dense_box(name, lo, hi, mat, step=.0045):
    """Closed box with vertices spaced at most `step` m along all three axes (for held surfaces)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    ring = K.subdivide([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], step)
    nz = max(2, int(np.ceil((z1 - z0) / step)) + 1)
    zs = np.linspace(z0, z1, nz)
    return K.loft(name, [[(x, y, float(z)) for x, y in ring] for z in zs], mat)


@K.model
def sorter_white_mug(r=.0410, height=.098, wall=.0034, reach=.022, thick=.0060, strap=.013):
    """Matte off-white cylindrical mug with an angular trapezoidal handle toward +x. Stands on z = 0."""
    mat = K.material('sorter_white_mug_mat', (.82, .81, .76), .42)
    z_out = np.linspace(.004, height-.0012, 22)
    z_in = np.linspace(height-.0012, .008, 21)
    prof = (
        [(0, .0010), (r-.010, .0010), (r-.008, 0), (r-.003, 0)]
        + [(r, float(z)) for z in z_out]
        + [(r-.0010, height), (r-wall+.0010, height)]
        + [(r-wall, float(z)) for z in z_in]
        + [(r-wall-.004, .0055), (0, .0050)]
    )
    mug = K.revolve('white_mug', prof, mat, 72)
    line = K.smooth([
        (r-.002, 0, height-.006),
        (r+.010, 0, height-.010),
        (r+reach, 0, height-.024),
        (r+reach-.003, 0, .048),
        (r+.008, 0, .020),
        (r-.002, 0, .008),
    ], 4)
    ring = [(strap/2*cos(a), thick/2*sin(a)) for a in (2*pi*k/16 for k in range(16))]
    return [K.join(mug, K.sweep('handle', line, ring, mat, up=(0, 1, 0)))]


@K.model
def postit_box(w=.104, d=.112, h=.098, wall=.0055):
    """White desktop tilt-out organizer box (104x112x106 mm) with a pale milky-clear bottom-hinged tilt bin
    and a yellow sticky-note pad inside. Open front faces -y.
    Hinge `flap` around x-axis at bottom-front (y = -d/2 + 0.012, z = 0.016):
      angle = 0 deg -> flap completely shut;
      angle > 0 deg (up to 65 deg) -> flap tilts outward towards -y.
    """
    white = K.material('sorter_org_white', (.89, .89, .88), .28)
    clear = K.material('sorter_org_clear', (.76, .79, .82), .18)
    band = K.material('sorter_org_band', (.85, .86, .86), .45)
    note = K.material('sorter_org_note', (.90, .86, .52), .65)
    orange = K.material('sorter_org_base', (.78, .30, .10), .6)

    a, b = w/2, d/2
    body = K.box('housing', (-a, -b, 0), (a, b, h), white, .0025, 2)
    K.cut(body, K.box('cavity', (-a+wall, -b-.02, wall), (a-wall, b-wall, h-wall), white))
    # Open front-top recess so fingers can pinch behind the clear tilt-out lip (matches real organizer)
    K.cut(body, K.box('top_slot', (-a+wall, -b-.02, h-wall-.005), (a-wall, -b+.044, h+.02), white))

    hy, hz = -b + .012, .016
    bw = a - wall - .0025
    bh = h - wall - hz - .0025
    bd = .056
    ft = .0032
    # Dense meshes (~4.5 mm spacing) on all surfaces the jaws contact
    flap = _dense_box('flap', (-bw, -.012, .000), (bw, -.012+ft, bh), clear, .0045)
    K.join(flap, _dense_box('lip', (-.020, -.0152, bh-.008), (.020, -.0120, bh), clear, .004))
    K.join(flap, K.box('band', (-bw+.001, -.0124, bh*.55), (bw-.001, -.0118, bh*.68), band))
    K.join(flap, K.box('pocket_floor', (-bw, -.010, .004), (bw, .005, .008), clear))
    K.join(flap, _dense_box('pocket_back', (-bw, -.012+bd-ft, .036), (bw, -.012+bd, bh-.008), clear, .0045))
    cheek_poly = [(-.010, .004), (.005, .004), (-.012+bd, .036), (-.012+bd, bh-.010), (-.010, bh-.010)]
    for sx in (-1, 1):
        x0_ = bw - ft if sx > 0 else -bw
        x1_ = bw if sx > 0 else -bw + ft
        K.join(flap, K.extrude(f'cheek_{sx}', cheek_poly, x0_, x1_, clear, axes='yzx'))
    K.join(flap, K.box('notes_base', (-.038, -.004, .0085), (.038, .028, .0125), orange))
    K.join(flap, K.box('notes', (-.038, -.004, .0128), (.038, .028, .034), note, .001, 1))

    flap.location = (0., hy, hz)
    return [body, flap], dict(flap=dict(joint='hinge', axis=[1., 0., 0.], limits=[0., 1.38], q0=0.))


@K.model
def sorter_blue_bowl(r=.079, height=.062, foot=.044, wall=.0035, rgb=(.16, .46, .66)):
    """Light blue plastic bowl filled with colorful craft beads (one piece with bowl). Stands on z = 0."""
    bowl_mat = K.material('sorter_blue_bowl', rgb, .28)
    out = K.smooth([(foot, .0004), (foot+.006, .008), (r*.82, .026), (r*.95, .048), (r, height-.002)], 5)
    inn = K.smooth([(r-wall, height-.002), (r*.95-wall, .048), (r*.82-wall, .028), (foot-.002, .008), (0, .005)], 5)
    bowl = K.revolve('blue_bowl', [(0, 0), (foot, 0)]+[tuple(p) for p in out]+[(r-wall/2, height)]+[tuple(p) for p in inn], bowl_mat, 72)
    # Colorful bead mound inside
    f = K.TEX/'sorter_beads.jpg'
    if not f.exists():
        from PIL import Image
        g = np.random.default_rng(15)
        n = 256
        pal = np.array([[220, 55, 65], [50, 155, 95], [55, 95, 195], [235, 115, 70], [140, 75, 165]], np.uint8)
        im = pal[g.integers(0, len(pal), (n//4, n//4))].repeat(4, 0).repeat(4, 1)
        Image.fromarray(im).save(f, quality=90)
    beads = K.material('sorter_beads', rough=.5, image=f)
    mound = K.revolve('beads', [(0, .046), (r*.35, .045), (r*.68, .043), (r*.86, .040), (r*.86, .036), (0, .036)], beads, 48)
    K.box_uv(mound, .12)
    return [K.join(bowl, mound)]


@K.model
def dark_mug(r=.044, height=.106, wall=.0040, rgb=(.05, .14, .16)):
    """Dark teal ceramic camp mug with curved handle toward +x. Stands on z = 0."""
    mat = K.material('dark_mug', rgb, .20)
    mug = K.revolve('dark_mug',
                    [(0, .001), (r-.005, .001), (r-.003, 0), (r, .004), (r, height-.002), (r+.002, height), (r-wall, height), (r-wall, .008), (0, .006)],
                    mat, 64)
    line = K.smooth([(r-.002, 0, height-.022), (r+.024, 0, height-.020), (r+.032, 0, height*.52), (r+.022, 0, .022), (r-.002, 0, .020)], 4)
    return [K.join(mug, K.sweep('handle', line, K.circle(.006, 14), mat, up=(0, 1, 0)))]


@K.model
def sticky_pad(size=(.076, .076, .010), rgb=(.88, .86, .58)):
    """Square pale-yellow sticky-note pad lying on z = 0."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    return [K.box('sticky_pad', (-a, -b, 0), (a, b, h), K.material('sorter_sticky', rgb, .65), .0006, 1)]


@K.model
def wood_cube(size=.028, rgb=(.76, .68, .54)):
    """Small wooden alphabet block standing on z = 0."""
    a = size/2
    return [K.box('wood_cube', (-a, -a, 0), (a, a, size), K.material('wood_cube', rgb, .55), .0015, 2)]


@K.model
def sorter_cups_table(x0=.35, x1=1.02, y0=-.85, y1=.85, ground=-.78, h=2.0):
    """Butcher-block light maple workbench table in the WEIRD workshop (2023-12-06 / 2023-11-28),
    with black steel legs, dark shelving rack and yellow parts bins behind, grey cabinet on the left, dark carpet floor.
    Origin on the table's top surface (z = 0) at robot x, y = 0.
    """
    wood = K.material('sorter_butcher_top', rough=.34, image=_strips(K.TEX/'sorter_butcher_top.jpg', [.82, .68, .44], [.72, .56, .34], 16, 4, 53))
    steel = K.material('sorter_weird_steel', (.05, .052, .058), .45)
    carpet = K.material('sorter_weird_carpet', (.10, .105, .11), .92)
    wall = K.material('sorter_weird_wall', (.72, .72, .70), .90)
    cab = K.material('sorter_weird_cab', (.45, .46, .47), .40)
    bins = K.material('sorter_weird_bins', (.76, .68, .12), .45)

    top = K.box_uv(K.box('table_top', (x0, y0, -.044), (x1, y1, 0), wood, .003, 2), .85)
    parts = [top, K.box('frame', (x0+.03, y0+.03, -.090), (x1-.03, y1-.03, -.0442), steel)]
    for xi in (x0+.05, x1-.05):
        for yi in (y0+.06, y1-.06):
            parts.append(K.box(f'leg_{xi:.2f}_{yi:.2f}', (xi-.025, yi-.025, ground+.0002), (xi+.025, yi+.025, -.0902), steel, .003, 1))
    # Background workshop scenery: grey cabinet on -y/+x, black shelving & yellow bins on +x/+y
    parts += [
        K.box('grey_cabinet', (1.15, -.75, ground+.0002), (1.65, -.15, .55), cab, .005, 2),
        K.box('shelf_rack', (1.20, .05, ground+.0002), (1.70, 1.15, 1.35), steel, .004, 1),
        K.box('yellow_bins', (1.22, .35, .10), (1.55, 1.05, .95), bins, .004, 1),
    ]
    # Room enclosure
    X0, X1, Y0, Y1 = -1.6, 2.3, -2.0, 2.0
    parts += [
        K.box('floor', (X0-.1, Y0-.1, ground-.08), (X1+.1, Y1+.1, ground), carpet),
        K.box('wall_back', (X1, Y0-.1, ground), (X1+.1, Y1+.1, h), wall),
        K.box('wall_front', (X0-.1, Y0-.1, ground), (X0, Y1+.1, h), wall),
        K.box('wall_left', (X0, Y1, ground), (X1, Y1+.1, h), wall),
        K.box('wall_right', (X0, Y0-.1, ground), (X1, Y0, h), wall),
        K.box('ceiling', (X0-.1, Y0-.1, h+.0002), (X1+.1, Y1+.1, h+.08), K.material('sorter_weird_ceil', (.85, .85, .84), .9)),
    ]
    lamp = K.material('sorter_weird_lamp', (1., .98, .94), .5, emit=16.)
    for i, (xa, xb, ya, yb) in enumerate(((.2, .9, -.6, 0.), (.2, .9, .2, .8), (-.8, -.2, -.3, .3))):
        parts.append(K.box(f'lamp_{i}', (xa, ya, h-.04), (xb, yb, h-.0005), lamp))
    return parts


@K.model
def sorter_blue_cup(r_bot=.0305, r_top=.0405, height=.102, wall=.0028, rgb=(.025, .09, .50)):
    """Royal blue tapered plastic tumbler (61 mm base, 81 mm rim, 102 mm tall, 2.8 mm wall). Stands on z = 0."""
    mat = K.material('sorter_blue_cup', rgb, .26)
    ts = np.linspace(0., 1., 24)
    z_out = .0025 + ts * (height - .0037)
    r_out = r_bot + ts * (r_top - r_bot)
    ts_in = np.linspace(1., 0., 22)
    z_in = .0055 + ts_in * (height - .0067)
    r_in = (r_bot - wall) + ts_in * (r_top - r_bot)
    prof = (
        [(0, .0010), (r_bot-.005, .0010), (r_bot-.003, 0)]
        + [(float(r), float(z)) for r, z in zip(r_out, z_out)]
        + [(r_top-.0008, height), (r_top-wall+.0008, height)]
        + [(float(r), float(z)) for r, z in zip(r_in, z_in)]
        + [(0, .0045)]
    )
    return [K.revolve('blue_cup', prof, mat, 72)]


@K.model
def sorter_red_bowl(r=.076, height=.074, foot=.046, wall=.0035, rgb=(.80, .10, .04)):
    """Bright red-orange plastic bowl with small side pouring tabs. Stands on z = 0."""
    mat = K.material('sorter_red_bowl', rgb, .25)
    out = K.smooth([(foot, .0004), (foot+.006, .010), (r*.84, .032), (r*.96, .056), (r, height-.002)], 5)
    inn = K.smooth([(r-wall, height-.002), (r*.96-wall, .056), (r*.84-wall, .034), (foot-.002, .008), (0, .005)], 5)
    bowl = K.revolve('red_bowl', [(0, 0), (foot, 0)]+[tuple(p) for p in out]+[(r-wall/2, height)]+[tuple(p) for p in inn], mat, 72)
    return [bowl]


@K.model
def dark_red_mug(r=.042, height=.095, wall=.0038, rgb=(.45, .04, .04)):
    """Dark red ceramic mug with curved handle toward +x. Stands on z = 0."""
    mat = K.material('dark_red_mug', rgb, .22)
    mug = K.revolve('red_mug',
                    [(0, .001), (r-.005, .001), (r-.003, 0), (r, .004), (r, height-.002), (r+.0015, height), (r-wall, height), (r-wall, .007), (0, .005)],
                    mat, 64)
    line = K.smooth([(r-.002, 0, height-.018), (r+.022, 0, height-.016), (r+.028, 0, height*.50), (r+.020, 0, .020), (r-.002, 0, .018)], 4)
    return [K.join(mug, K.sweep('handle', line, K.circle(.0055, 14), mat, up=(0, 1, 0)))]


@K.model
def grey_can(r=.036, height=.092, rgb=(.68, .69, .70)):
    """Small grey cylindrical canister with dark cap details. Stands on z = 0."""
    mat = K.material('grey_can', rgb, .32)
    return [K.revolve('grey_can', [(0, 0), (r-.002, 0), (r, .002), (r, height-.002), (r-.002, height), (0, height)], mat, 56)]


@K.model
def sorter_expo_marker(length=.122, r=.0075, cap_rgb=(.32, .68, .85), body_rgb=(.88, .88, .86)):
    """Whiteboard marker lying along x on z = 0, cap toward +x (dense rings every ~4.5 mm)."""
    body = K.material('sorter_marker_body', body_rgb, .30)
    cap = K.material(f'sorter_marker_cap_{cap_rgb[0]:.2f}_{cap_rgb[1]:.2f}', cap_rgb, .30)
    a = length/2
    z_body = np.linspace(-a+.003, a-.032, 20)
    z_cap = np.linspace(a-.030, a-.004, 7)
    prof = (
        [(0, -a), (r*.85, -a)]
        + [(r, float(z)) for z in z_body]
        + [(r*1.04, float(z)) for z in z_cap]
        + [(r*.75, a), (0, a)]
    )
    m = K.revolve('marker', prof, body, 32)
    K.paint(m, cap, lambda c, n: c.z > a - .032)
    return [K.move(m, (0, 0, r*1.04), (0, 90, 0))]


@K.model
def clear_lunch_box(size=(.212, .092, .062), wall=.0045):
    """Rectangular clear/yellow bento lunchbox container (milky pale wall on top, yellow lower half). Stands on z = 0."""
    L, W, H = size
    a, b = L/2, W/2
    clear = K.material('sorter_lunch_clear', (.86, .87, .85), .24)
    yellow = K.material('sorter_lunch_yellow', (.88, .85, .10), .28)
    box = K.box('lunch_box', (-a, -b, 0), (a, b, H), clear, .008, 3)
    # Yellow lower tray fills bottom 70% inside clear upper rim (visible in video)
    K.cut(box, K.box('cavity', (-a+wall, -b+wall, H-.014), (a-wall, b-wall, H+.01), clear, .005, 2))
    K.paint(box, yellow, lambda c, n: c.z < H * .72)
    return [box]


@K.model
def sorter_red_lid(size=(.218, .108, .0114)):
    """Brick-red rectangular lunchbox lid with painted ArUco marker on top and 5 mm mesh spacing on held rim faces. Lies flat on z = 0."""
    L, W, T = size
    a, b = L/2, W/2
    f = K.TEX/'sorter_red_lid_top.jpg'
    if not f.exists():
        from PIL import Image
        im = np.full((256, 512, 3), [174, 42, 22], np.uint8)
        # Subtle recessed inner border shading
        im[28:228, 36:476] = [156, 36, 18]
        # White square ArUco sticker slightly off-center toward +x (matching real lid)
        im[46:210, 260:424] = [238, 238, 236]
        im[62:194, 276:408] = [18, 18, 20]
        # Simple 4x4 ArUco-style inner blocks
        cells = [(0, 1), (1, 1), (1, 2), (2, 0), (2, 2), (3, 1), (3, 3)]
        for r_, c_ in cells:
            y0, x0 = 78 + r_*25, 292 + c_*25
            im[y0:y0+25, x0:x0+25] = [238, 238, 236]
        Image.fromarray(im).save(f, quality=92)
    top_mat = K.material('sorter_red_lid_top', rough=.28, image=f)
    red_mat = K.material('sorter_red_lid', (.68, .16, .08), .28)
    lid = _dense_box('red_lid', (-a, -b, 0), (a, b, T), red_mat, .005)
    # Assign planar UVs to the top face and paint top_mat
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(lid.data)
    uv = bm.loops.layers.uv.verify()
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            loop[uv].uv = ((co.x + a) / L, (co.y + b) / W)
    bm.to_mesh(lid.data)
    bm.free()
    K.paint(lid, top_mat, lambda c, n: n.z > .8)
    return [lid]


@K.model
def sorter_green_bowl(r=.088, height=.078, foot=.050, wall=.004, rgb=(.34, .60, .10)):
    """Bright lime-green plastic mixing bowl with small side handle tab. Stands on z = 0."""
    mat = K.material('sorter_green_bowl', rgb, .26)
    out = K.smooth([(foot, .0004), (foot+.008, .012), (r*.84, .034), (r*.96, .060), (r, height-.002)], 5)
    inn = K.smooth([(r-wall, height-.002), (r*.96-wall, .060), (r*.84-wall, .036), (foot-.002, .010), (0, .006)], 5)
    bowl = K.revolve('green_bowl', [(0, 0), (foot, 0)]+[tuple(p) for p in out]+[(r-wall/2, height)]+[tuple(p) for p in inn], mat, 64)
    tab = K.box('tab', (r-.008, -.026, height-.010), (r+.032, .026, height), mat, .004, 2)
    return [K.join(bowl, tab)]
