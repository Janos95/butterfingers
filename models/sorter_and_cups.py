"""(workshop tables: DROID TRI & WEIRD)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.kitchen_robot_stand import _strips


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
