"""Bedroom (DROID TRI+52ca9b6a 2024-01-02): plaid bed bedroom, white slotted laundry basket, blue ironing board, white clothes iron."""
from math import cos, pi, radians, sin

import bmesh
from mathutils import Vector
import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import slab
from models.lab_tableware import cut_up
from models.kit import TEX, model


def _plaid_bed(path):
    """Dark blue/charcoal and cream plaid comforter texture for TRI bedroom."""
    n, pitch = 512, 64
    y, x = np.mgrid[0:n, 0:n]
    px, py = (x % pitch)/pitch, (y % pitch)/pitch
    bx = (px < .18) | ((px > .42) & (px < .58))
    by = (py < .18) | ((py > .42) & (py < .58))
    fx = (px > .74) & (px < .80)
    fy = (py > .74) & (py < .80)
    c0, c1, c2 = np.array([.05, .07, .09]), np.array([.74, .73, .66]), np.array([.22, .25, .28])
    img = np.zeros((n, n, 3))
    img[:] = c0
    img[bx | by] = 0.5*(c0 + c2)
    img[bx & by] = c2
    img[fx | fy] = 0.5*(img[fx | fy] + c1)
    img[fx & fy] = c1
    grain = T._noise(n, n, (120, 120), 42)
    return T._save(path, np.clip(img*(.90+.18*grain[..., None]), 0, 1))


def _blue_cloth(path):
    """Deep royal blue padded fabric cover for the tabletop ironing board."""
    n = 256
    g = T._noise(n, n, (90, 90), 43)
    return T._save(path, T._mix([.035, .10, .24], [.06, .15, .33], g))


@model
def white_laundry_basket(top=(.560, .430), bot=(.450, .330), height=.290, wall=.005, rim=.0185):
    """White tapered rectangular laundry basket with rounded corners and rolled ~22 mm rim lip (dense 4-5 mm mesh on rim).
    Origin at center of bottom (z=0), long side along x."""
    white = K.material('dining_bins_bask_white', (.86, .87, .85), .40)
    dark_slot = K.material('dining_bins_bask_slot', (.18, .20, .21), .65)
    # Build closed rounded-rect shell lofted from bottom to top with wide rolled rim lip
    def rrect_pts(hx, hy, r, n_arc=6, seg_len=.005):
        pts = []
        corners = [(hx-r, hy-r, 0), (-hx+r, hy-r, pi/2), (-hx+r, -hy+r, pi), (hx-r, -hy+r, 3*pi/2)]
        for i, (cx, cy, a0) in enumerate(corners):
            for k in range(n_arc + 1):
                a = a0 + k*(pi/2)/n_arc
                pts.append((cx + r*cos(a), cy + r*sin(a)))
            # Subdivide straight edge to next corner every ~seg_len
            nx, ny, na0 = corners[(i+1) % 4]
            p0 = pts[-1]
            p1 = (nx + r*cos(na0), ny + r*sin(na0))
            dist = np.hypot(p1[0]-p0[0], p1[1]-p0[1])
            ns = max(2, int(round(dist / seg_len)))
            for m in range(1, ns):
                t = m / ns
                pts.append((p0[0] + t*(p1[0]-p0[0]), p0[1] + t*(p1[1]-p0[1])))
        return pts

    # Keep same point count on all rings by parameterizing by angle/index from a fixed template (~5-6 mm spacing along rim)
    base_pts = rrect_pts(bot[0]/2, bot[1]/2, .055, n_arc=10, seg_len=.006)
    n_p = len(base_pts)
    sx = (top[0]/2) / (bot[0]/2)
    sy = (top[1]/2) / (bot[1]/2)
    # Profile stations (scale_x, scale_y, z): outer bottom -> outer wall -> wide rim lip -> inner wall -> inner floor
    lip_h = .018
    # Compute scale ratios for outer lip & inner wall
    wx, wy = wall/(bot[0]/2), wall/(bot[1]/2)
    rx, ry = rim/(bot[0]/2), rim/(bot[1]/2)
    stations = [
        (0.98, 0.98, 0.0),
        (1.00, 1.00, 0.004),
    ]
    for f in np.linspace(0.15, 0.90, 8):
        stations.append((1.0 + f*(sx-1.0), 1.0 + f*(sy-1.0), f*height))
    # Rolled rim lip (dense every ~4 mm vertically!)
    stations += [
        (sx + 0.3*(rx-wx), sy + 0.3*(ry-wy), height - lip_h),
        (sx + (rx-wx), sy + (ry-wy), height - lip_h + .004),
        (sx + (rx-wx), sy + (ry-wy), height - .009),
        (sx + (rx-wx), sy + (ry-wy), height - .004),
        (sx + (rx-wx) - .002/(bot[0]/2), sy + (ry-wy) - .002/(bot[1]/2), height),
        (sx - wx + .002/(bot[0]/2), sy - wy + .002/(bot[1]/2), height),
        (sx - wx, sy - wy, height - .004),
        (sx - wx, sy - wy, height - .010),
        (sx - wx, sy - wy, height - lip_h),
    ]
    for f in np.linspace(0.88, 0.04, 8):
        stations.append((1.0 - wx + f*(sx-1.0), 1.0 - wy + f*(sy-1.0), 0.006 + f*(height - lip_h - 0.006)))

    bm = bmesh.new()
    rings = []
    for fx, fy, z in stations:
        rings.append([bm.verts.new((px*fx, py*fy, z)) for px, py in base_pts])
    for k in range(len(rings) - 1):
        A, B = rings[k], rings[k+1]
        for i in range(n_p):
            j = (i+1) % n_p
            bm.faces.new((A[i], A[j], B[j], B[i]))
    c_bot = bm.verts.new((0., 0., 0.))
    c_in = bm.verts.new((0., 0., 0.006))
    for i in range(n_p):
        j = (i+1) % n_p
        bm.faces.new((rings[0][j], rings[0][i], c_bot))
        bm.faces.new((rings[-1][i], rings[-1][j], c_in))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = K._object('basket', bm, white)
    # Paint dark slot pattern on the middle walls so it looks like a slotted laundry basket
    K.paint(ob, dark_slot, lambda c, n: abs(n.z) < .5 and .05 < c.z < height-.045 and ((int((c.x+.5)*32) % 2 == 0) if abs(n.y) > .5 else (int((c.y+.5)*32) % 2 == 0)) and (int(c.z*26) % 2 == 0))
    return [ob]


@model
def iron(length=.262, width=.116, height=.144, handle_w=.036):
    """White and grey steam clothes iron with pointed soleplate (+x), flat stable heel (-x), and arched top handle (~36 mm wide, dense 4-5 mm mesh).
    Origin at center of soleplate bottom (z=0), nose pointing +x."""
    white = K.material('dining_bins_iron_white', (.86, .87, .85), .32)
    grey = K.material('dining_bins_iron_grey', (.32, .34, .36), .42)
    metal = K.material('dining_bins_iron_plate', (.68, .70, .72), .22, .75)
    # Soleplate polygon (pointed at +x = +0.145, flat heel edge at -x = -0.117)
    hw = width/2
    sole_poly = [
        (-.117, -hw*.82), (-.050, -hw), (.020, -hw*.95), (.085, -hw*.66), (.135, -hw*.22), (.145, 0.),
        (.135, hw*.22), (.085, hw*.66), (.020, hw*.95), (-.050, hw), (-.117, hw*.82)
    ]
    plate = K.extrude('soleplate', sole_poly, 0., .012, metal, .0015, 1)
    # Lower body / water tank tapering up from soleplate (z=.012 to .072), keeping flat rear heel plane at x=-.117 so it stands upright cleanly!
    tank_poly = [
        (-.117, -hw*.78), (-.050, -hw*.90), (.020, -hw*.84), (.080, -hw*.55), (.125, -hw*.16), (.134, 0.),
        (.125, hw*.16), (.080, hw*.55), (.020, hw*.84), (-.050, hw*.90), (-.117, hw*.78)
    ]
    body = K.extrude('body', tank_poly, .0115, .058, grey, .004, 2)
    # Rear heel rest (flat back face at x=-.117, width 92 mm, z=.002..0.072) so the iron stands rock-solid upright on its heel without fouling the jaws!
    heel = K.box('heel', (-.117, -hw*.80, .002), (-.088, hw*.80, .072), white, .004, 2)
    # Rear narrow handle support connecting heel to rear of handle (36 mm wide, clears jaw_inner links!)
    rear_post = K.box('rear_post', (-.112, -handle_w/2, .068), (-.084, handle_w/2, .112), white, .003, 2)
    # Front riser pillar supporting the front of the handle
    riser = K.box('riser', (.025, -handle_w/2, .054), (.072, handle_w/2, .122), white, .003, 2)
    # Top arched handle bar: x from -0.108 to +0.068, y from -handle_w/2 to +handle_w/2, z from 0.104 to height (0.144)
    # Subdivide handle bar every 4-5 mm so jaws never sink into plain box faces!
    bm = bmesh.new()
    h_obj = K.box('handle', (-.108, -handle_w/2, .104), (.068, handle_w/2, height), white, .003, 2)
    bm.from_mesh(h_obj.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=6, use_grid_fill=True)
    bm.to_mesh(h_obj.data); bm.free()
    return [plate, body, heel, rear_post, riser, h_obj]


@model
def blue_ironing_board(length=.820, width=.300, thick=.024, leg_h=.035):
    """Tabletop blue padded ironing board with folding white T-legs. Origin at center of top surface (z=0), tapered nose toward -x."""
    blue = K.material('dining_bins_board_blue', rough=.82, image=_blue_cloth(TEX/'dining_bins_board_blue.jpg'))
    white = K.material('dining_bins_board_leg', (.86, .86, .85), .40)
    hw, hl = width/2, length/2
    poly = [
        (-hl, -hw*.36), (-hl+.06, -hw*.78), (-hl+.18, -hw), (hl-.03, -hw), (hl, -hw*.88),
        (hl, hw*.88), (hl-.03, hw), (-hl+.18, hw), (-hl+.06, hw*.78), (-hl, hw*.36)
    ]
    top = K.extrude('board_top', poly, -thick, 0., blue, .004, 2)
    parts = [top]
    for i, x in enumerate((-hl+.10, hl-.10)):
        parts.append(K.box(f'leg_{i}', (x-.014, -hw*.72, -thick-leg_h), (x+.014, hw*.72, -thick-.0005), white, .004, 1))
    return parts


@model
def ironing_bedroom(bed_z=-.098, floor_z=-.72):
    """Bedroom of TRI 2024-01-02: plaid bed (flat firm top at bed_z), wooden dresser, window with white blinds, tan walls, warm overhead lamps."""
    plaid = K.material('dining_bins_plaid2', rough=.92, image=_plaid_bed(TEX/'dining_bins_plaid2.jpg'))
    wall = K.material('dining_bins_bed2_wall', (.36, .34, .28), .85)
    ceil = K.material('dining_bins_bed2_ceil', (.76, .75, .72), .85)
    floor = K.material('dining_bins_bed2_floor', (.42, .34, .22), .55)
    wood = K.material('dining_bins_bed2_wood', (.26, .16, .08), .50)
    pillow = K.material('dining_bins_pillow', (.78, .76, .68), .90)
    blind = K.material('dining_bins_bed2_blind', (.88, .90, .92), .50, emit=6.0)
    lamp = K.material('dining_bins_bed2_lamp', (1.0, .94, .82), .4, emit=20.)
    parts = [
        # Bed top (firm flat surface at bed_z, well under ironing board / basket)
        slab('bed', (.22, -1.15, floor_z+.12), (2.10, .85, bed_z), plaid, .55, .02, 1),
        K.box('pillow', (1.30, -.15, bed_z+.001), (1.85, .55, bed_z+.14), pillow, .03, 2),
        K.box('dresser', (.25, -1.75, floor_z), (1.05, -1.25, .45), wood, .005, 1),
        slab('floor', (-1.5, -2.2, floor_z-.05), (2.6, 2.0, floor_z), floor, .8),
        slab('ceiling', (-1.5, -2.2, 2.05), (2.6, 2.0, 2.12), ceil, .8),
        slab('wall_far', (2.35, -2.2, floor_z), (2.45, 2.0, 2.1), wall, .8),
        slab('wall_right', (-1.5, -2.15, floor_z), (2.45, -2.05, 2.1), wall, .8),
        slab('wall_left', (-1.5, 1.85, floor_z), (2.45, 1.95, 2.1), wall, .8),
        slab('wall_back', (-1.5, -2.2, floor_z), (-1.4, 2.0, 2.1), wall, .8),
        K.box('window', (2.30, -.85, .15), (2.34, .25, 1.35), blind),
        K.box('lamp_0', (.55, -.25, 1.96), (.95, .15, 2.02), lamp),
        K.box('lamp_1', (1.35, -.45, 1.96), (1.75, -.05, 2.02), lamp),
    ]
    cut_up(parts)
    return parts
