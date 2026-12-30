"""Models for parcel_brick_chair (km13_5, EgoForce building_blocks YZB_2113_E_02, CC BY-NC 4.0).

Standard large interlocking bricks (Duplo scale, 16 mm stud pitch):
- 16 x 16 green baseplate (256 x 256 mm, 4 mm thick slab + 4.2 mm high studs)
- Modular bricks (nx x ny studs, height h) with beveled 8-sided studs (r=4.6 mm, h=4.2 mm)
  and square underside pockets (10.0 x 10.0 mm, 4.6 mm deep -> 0.40 mm radial play per side)
  so any brick drops cleanly onto any aligned stud(s) without binding or interference.
"""
from math import cos, pi, sin

from models import kit as K
from models.kit import model

PITCH = .0160
GAP = .0002                                              # 0.1 mm clearance per outer edge between adjacent bricks
STUD_R = .0046                                           # 9.2 mm diameter stud (0.40 mm radial play in 10.0 mm pocket)
STUD_H = .0042
STUD_BEVEL = .0007
POCK_HALF = .0050                                        # 10.0 x 10.0 mm square underside pocket
POCK_DEEP = .0046                                        # 0.4 mm deeper than stud height so brick rests squarely on deck


def _stud(name, cx, cy, z0, mat, n=8):
    """Beveled 8-sided stud on top of z0 (aligned with flats facing +-x, +-y)."""
    r, b, h = STUD_R, STUD_BEVEL, STUD_H
    # Rotate by pi/n so flat sides face +-x and +-y, matching the square pockets!
    ob = K.revolve(name, [(0, z0 - .0002), (r, z0 - .0002), (r, z0 + h - b), (r - b, z0 + h), (0, z0 + h)], mat, n)
    return K.move(ob, (cx, cy, 0), (0, 0, 180.0 / n))


def _brick_body(name, nx, ny, h, mat):
    """Closed brick solid of nx x ny studs, height h, origin at center of bottom plane (z = 0).
    Bottom has a 10.0 x 10.0 x 4.6 mm square pocket centered at every stud position (i, j),
    and top has a beveled 8-sided stud at every stud position (i, j).
    """
    wx, wy = nx * PITCH - GAP, ny * PITCH - GAP
    hx, hy = wx / 2, wy / 2
    body = K.box('body', (-hx, -hy, 0.), (hx, hy, h), mat)
    # Add a single midpoint cut ONLY on the 31.8 mm grip-end edges of 2x4 bricks (keeps top/bottom contact count tiny!)
    if wy > .022:
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(body.data)
        y_edges = [e for e in bm.edges if abs(e.verts[0].co.y - e.verts[1].co.y) > .020]
        if y_edges:
            bmesh.ops.subdivide_edges(bm, edges=y_edges, cuts=1, use_grid_fill=True)
        bm.to_mesh(body.data)
        bm.free()
    for ix in range(nx):
        cx = (ix - (nx - 1) / 2) * PITCH
        for iy in range(ny):
            cy = (iy - (ny - 1) / 2) * PITCH
            K.cut(body, K.box('pock', (cx - POCK_HALF, cy - POCK_HALF, -.001), (cx + POCK_HALF, cy + POCK_HALF, POCK_DEEP), mat))
    # Add studs cleanly joined (each stud is a separate closed mesh part in the same rigid body, or joined)
    out = [body]
    for ix in range(nx):
        cx = (ix - (nx - 1) / 2) * PITCH
        for iy in range(ny):
            cy = (iy - (ny - 1) / 2) * PITCH
            out.append(_stud(f'stud_{ix}_{iy}', cx, cy, h, mat))
    return out


COLORS = dict(
    green=(.22, .62, .14),
    yellow=(.94, .82, .06),
    orange=(.96, .34, .04),
    plate=(.30, .58, .12),
)


@model
def chair_plate(n=16, thick=.0040):
    """Green 16 x 16 stud baseplate (256 x 256 mm), top of flat deck at z = thick, bottom at z = 0."""
    m = K.material('parcel_plate_green', COLORS['plate'], .42)
    half = n * PITCH / 2 + .0010
    parts = [K.box('slab', (-half, -half, 0.), (half, half, thick), m, .0006, 1)]
    for ix in range(n):
        cx = (ix - (n - 1) / 2) * PITCH
        for iy in range(n):
            cy = (iy - (n - 1) / 2) * PITCH
            parts.append(_stud(f's_{ix}_{iy}', cx, cy, thick, m))
    return parts


@model
def chair_brick(nx=2, ny=4, h=.0192, color='orange'):
    """Interlocking brick (nx x ny studs, height h in m, color in COLORS). Origin at bottom center."""
    m = K.material(f'parcel_brick_{color}', COLORS[color], .35)
    return _brick_body(f'brick_{nx}x{ny}_{color}', nx, ny, h, m)


@model
def chair_table(size=(1.4, .9), ground=-.745):
    """White laboratory table from EgoForce. Top at z = 0."""
    from models.lab_tableware import cut_up
    white = K.material('parcel_table_white', (.86, .87, .88), .40)
    leg = K.material('parcel_table_leg', (.18, .19, .21), .50)
    w, d = size[0] / 2, size[1] / 2
    top = cut_up([K.box('top', (-w, -d, -.028), (w, d, 0.), white, .002, 1)])
    legs = [K.box(f'leg_{i}', (x - .025, y - .025, ground), (x + .025, y + .025, -.0282), leg)
            for i, (x, y) in enumerate(((-w + .06, -d + .06), (w - .06, -d + .06), (-w + .06, d - .06), (w - .06, d - .06)))]
    return top + legs


@model
def parcel_desk(size=(1.12, .56), ground=-.745):
    """Brown wood logistics desk + raised clamped yellow backing stand for label_on_parcel.
    Desk top at z = 0; yellow backing top at z = 0.0454 m, sharp right edge at x = 0.200 m so the
    bottom address label's 28 mm pull-end overhangs cleanly into open air for a single Franka arm.
    """
    from models.lab_tableware import cut_up
    wood = K.material('parcel_wood_desk', (.30, .14, .06), .45)
    leg = K.material('parcel_desk_leg', (.14, .15, .17), .50)
    clamp = K.material('parcel_clamp_block', (.20, .21, .23), .48)
    yellow = K.material('parcel_release_yellow', (.90, .80, .36), .42)
    white = K.material('parcel_unused_label', (.93, .92, .89), .60)
    black = K.material('parcel_barcode_ink', (.08, .08, .09), .50)
    w, d = size[0] / 2, size[1] / 2
    top = cut_up([K.box('desk', (-w, -d, -.032), (w, d, 0.), wood, .002, 1)])
    legs = [K.box(f'leg_{i}', (x - .024, y - .024, ground), (x + .024, y + .024, -.0322), leg)
            for i, (x, y) in enumerate(((-w + .05, -d + .05), (w - .05, -d + .05), (-w + .05, d - .05), (w - .05, d - .05)))]
    # Raised clamping stand on right side of desk (top of backing at z = 0.1000 m so horizontal Franka wrist clears desk!)
    stand = [
        K.box('clamp_block', (.055, -.115, 0.), (.200, .115, .0994), clamp),
        K.box('yellow_backing', (.055, -.115, .0994), (.200, .115, .1000), yellow),
    ]
    # Two decorative unused shipping labels on the upper rows of the yellow backing sheet (matching film)
    unused = []
    for k, yc in enumerate((.018, .080)):
        unused.append(K.box(f'unused_{k}', (.085, yc - .025, .1000), (.185, yc + .025, .10025), white))
        for j, bx in enumerate((.095, .100, .104, .110, .115, .120, .126)):
            unused.append(K.box(f'bar_{k}_{j}', (bx, yc - .014, .10025), (bx + .0016, yc + .012, .10035), black))
        unused.append(K.box(f'addr_{k}', (.136, yc - .012, .10025), (.174, yc + .008, .10035), black))
    return top + legs + stand + unused


@model
def orange_shipping_parcel():
    """Loose orange bubble-mailer parcel (220 x 196 x 47 mm, flat top plateau at z = 0.047 m) from AgiBotWorld2026 task 6687."""
    from models.lab_tableware import cut_up
    orange = K.material('parcel_parcel_orange', (.92, .26, .02), .36)
    # Beveled pillow mailer body (flat top z = 0.047 m spans ~196 x 172 mm) + thin heat-seal equator seam
    body = K.box('packet', (-.110, -.098, 0.), (.110, .098, .047), orange, .012, 3)
    seam = K.box('seal', (-.113, -.101, .019), (.113, .101, .021), orange, .0006, 1)
    return cut_up([body]) + [seam]
