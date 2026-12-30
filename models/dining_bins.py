"""(DROID TRI+52ca9b6a: dining room bins, bedroom basket & iron, kitchen brush)."""
from math import cos, pi, radians, sin

import bmesh
from mathutils import Vector
import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import slab
from models.lab_tableware import cut_up
from models.kit import TEX, model


def _wood_dark(path):
    """Matte dark espresso wood grain for the dining table."""
    n = 512
    long = T._noise(n, n, (40, 4), 31)
    fine = T._noise(n, n, (180, 12), 32)
    return T._save(path, T._mix([.030, .026, .022], [.058, .050, .042], np.clip(.55*long+.45*fine, 0, 1)))


def _brick_tan(path):
    """Warm tan-brown brick wall for the dining room fireplace."""
    n = 512
    img = np.full((n, n, 3), [.36, .26, .18])
    row_h, col_w = 24, 64
    rng = np.random.default_rng(14)
    for r in range(0, n, row_h):
        off = (col_w//2) if ((r//row_h) % 2) else 0
        for c in range(-off, n, col_w):
            tone = rng.uniform(.78, 1.15)
            c0, c1 = max(0, c+3), min(n, c+col_w-2)
            r0, r1 = r+3, min(n, r+row_h-1)
            if c1 > c0 and r1 > r0:
                img[r0:r1, c0:c1] = np.clip(np.array([.44, .31, .21])*tone, 0, 1)
    grain = T._noise(n, n, (90, 90), 33)
    return T._save(path, np.clip(img*(.88+.22*grain[..., None]), 0, 1))


@model
def black_bin(r_bot=.094, r_top=.146, height=.270, wall=.0040, lip=.0115):
    """Matte black tapered round plastic wastebasket with rolled outer rim (~4-5 mm mesh spacing near rim). Origin at center of bottom (z=0)."""
    black = K.material('black_bin', (.028, .030, .033), .38)
    h_lip = .014
    ro_in = r_top - lip
    # Subdivide outer and inner walls so vertex spacing is ~5 mm where jaws touch
    out_wall = [(r_bot + s*(r_top-.004-r_bot), .004 + s*(height-h_lip-.004)) for s in np.linspace(0, 1, 24)]
    in_wall = [(r_top-wall-.004 + s*(r_bot-wall-(r_top-wall-.004)), (height-h_lip-.008) + s*(.006-(height-h_lip-.008))) for s in np.linspace(0, 1, 24)]
    prof = [
        (0., 0.),
        (r_bot-.004, 0.),
        *out_wall,
        (r_top, height-h_lip+.003),
        (r_top, height-h_lip+.008),
        (r_top, height-.002),
        (r_top-.002, height),
        ((r_top+ro_in)/2, height),
        (ro_in+.002, height),
        (ro_in, height-.002),
        (ro_in, height-h_lip+.005),
        (ro_in, height-h_lip),
        *in_wall,
        (0., .006),
    ]
    return [K.revolve('bin', prof, black, 144)]


@model
def dining_white_bin(a_bot=.086, b_bot=.066, a_top=.118, b_top=.095, height=.308, dip=.013, wall=.0045, lip=.0060):
    """Frosted-white oval tapered Rubbermaid wastebasket with gentle saddle rim (~4-5 mm mesh spacing near rim).
    Origin at center of bottom (z=0), major axis along x."""
    frosted = K.material('dining_white_bin', (.80, .82, .81), .42)
    label_m = K.material('dining_bins_white_bin_label', (.26, .27, .28), .45)
    red_m = K.material('dining_bins_white_bin_red', (.58, .08, .08), .40)
    n_th = 128
    # Denser z-levels near the rim (every ~4-5 mm in top 8 cm)
    zs = np.concatenate([np.linspace(0., 0.72, 16, endpoint=False), np.linspace(0.72, 1.0, 20)])
    n_z = len(zs) - 1
    th = np.linspace(0, 2*pi, n_th, endpoint=False)
    bm = bmesh.new()
    def rim_z(t):
        return height - dip*(sin(t)**2)

    out_rings, in_rings = [], []
    for s in zs:
        ring = []
        for t in th:
            zt = s * rim_z(t)
            a = a_bot + s*(a_top - a_bot)
            b = b_bot + s*(b_top - b_bot)
            ex = (lip - wall) * max(0., (s - 0.92)/0.08)
            ring.append(bm.verts.new(((a+ex)*cos(t), (b+ex)*sin(t), zt)))
        out_rings.append(ring)
    for s in zs[::-1]:
        ring = []
        for t in th:
            zt = 0.005 + s*(rim_z(t) - 0.005)
            a = (a_bot - wall) + s*((a_top - wall) - (a_bot - wall))
            b = (b_bot - wall) + s*((b_top - wall) - (b_bot - wall))
            ring.append(bm.verts.new((a*cos(t), b*sin(t), zt)))
        in_rings.append(ring)

    # Stitch outer wall
    for k in range(n_z):
        A, B = out_rings[k], out_rings[k+1]
        for i in range(n_th):
            j = (i+1) % n_th
            bm.faces.new((A[i], A[j], B[j], B[i]))
    # Stitch rim top
    A, B = out_rings[-1], in_rings[0]
    for i in range(n_th):
        j = (i+1) % n_th
        bm.faces.new((A[i], A[j], B[j], B[i]))
    # Stitch inner wall
    for k in range(n_z):
        A, B = in_rings[k], in_rings[k+1]
        for i in range(n_th):
            j = (i+1) % n_th
            bm.faces.new((A[i], A[j], B[j], B[i]))
    # Bottom outer cap & inner floor cap
    c_bot = bm.verts.new((0., 0., 0.))
    c_in = bm.verts.new((0., 0., 0.005))
    for i in range(n_th):
        j = (i+1) % n_th
        bm.faces.new((out_rings[0][j], out_rings[0][i], c_bot))
        bm.faces.new((in_rings[-1][i], in_rings[-1][j], c_in))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = K._object('white_bin', bm, frosted)
    # Paint Rubbermaid rectangular label on the -y outer face
    K.paint(ob, label_m, lambda c, n: n.y < -.6 and abs(c.x) < .036 and .075 < c.z < .165)
    K.paint(ob, red_m, lambda c, n: n.y < -.6 and abs(c.x) < .024 and .140 < c.z < .162)
    return [ob]


@model
def dark_dining_table(x0=.30, x1=1.62, y0=-.46, y1=.58, top_t=.040, ground=-.736):
    """Dark matte espresso wooden dining table of TRI 2023-12-13. Origin at z=0 = tabletop surface."""
    wood = K.material('dining_bins_dining_wood', rough=.42, image=_wood_dark(TEX/'dining_bins_dining_wood.jpg'))
    cloth = K.material('dining_bins_white_cloth', (.84, .84, .82), .88)
    blue_box = K.material('dining_bins_blue_box', (.09, .24, .54), .48)
    parts = [
        slab('top', (x0, y0, -top_t), (x1, y1, 0.), wood, .45, .002, 1),
        K.box('leg_0', (x0+.05, y0+.05, ground), (x0+.12, y0+.12, -top_t-.0002), wood),
        K.box('leg_1', (x1-.12, y0+.05, ground), (x1-.05, y0+.12, -top_t-.0002), wood),
        K.box('leg_2', (x0+.05, y1-.12, ground), (x0+.12, y1-.05, -top_t-.0002), wood),
        K.box('leg_3', (x1-.12, y1-.12, ground), (x1-.05, y1-.05, -top_t-.0002), wood),
    ]
    cut_up(parts)
    parts += [
        # Folded white cloth napkins on table near front (well clear of grasp, not cut_up)
        K.box('napkin_front', (.36, .14, .001), (.56, .34, .008), cloth, .002, 1),
        K.box('napkin_right', (.33, -.44, .001), (.46, -.34, .008), cloth, .002, 1),
        # Blue snack box lying flat further back on the table
        K.box('blue_box', (.86, -.24, .001), (1.02, -.12, .036), blue_box, .002, 1),
    ]
    return parts


@model
def dining_bins_room(ground=-.75):
    """Brick-walled dining room of TRI 2023-12-13: oak floor, tan brick fireplace wall, olive walls, bamboo blinds, cream sofa, warm ceiling lights."""
    floor = K.material('dining_bins_oak_floor', (.38, .24, .11), .45)
    brick = K.material('dining_bins_brick', rough=.82, image=_brick_tan(TEX/'dining_bins_brick.jpg'))
    wall = K.material('dining_bins_dr_wall', (.28, .25, .18), .82)
    ceil = K.material('dining_bins_dr_ceil', (.72, .70, .64), .85)
    sofa = K.material('dining_bins_sofa', (.78, .75, .68), .88)
    blind = K.material('dining_bins_bamboo', (.65, .58, .44), .70, emit=3.5)
    lamp = K.material('dining_bins_dr_lamp', (1.0, .92, .76), .4, emit=22.)
    parts = [
        slab('floor', (-1.5, -2.4, ground-.05), (3.2, 2.2, ground), floor, .8),
        slab('ceiling', (-1.5, -2.4, 2.08), (3.2, 2.2, 2.15), ceil, .8),
        slab('wall_brick', (2.6, -2.4, ground), (2.7, 2.2, 2.1), brick, .8),
        slab('wall_left', (-1.5, 1.55, ground), (2.7, 1.65, 2.1), wall, .8),
        slab('wall_right', (-1.5, -2.35, ground), (2.7, -2.25, 2.1), wall, .8),
        slab('wall_back', (-1.5, -2.4, ground), (-1.4, 2.2, 2.1), wall, .8),
        K.box('window_blind', (-.2, 1.50, .15), (1.8, 1.54, 1.55), blind),
        K.box('lamp_0', (.55, -.25, 1.98), (.95, .15, 2.04), lamp),
        K.box('lamp_1', (.40, -1.20, 1.98), (.80, -.80, 2.04), lamp),
        K.box('sofa', (.65, -2.15, ground), (2.25, -1.25, .12), sofa, .04, 2),
        K.box('sofa_back', (.65, -2.15, .12), (2.25, -1.90, .48), sofa, .04, 2),
    ]
    cut_up(parts)
    return parts
