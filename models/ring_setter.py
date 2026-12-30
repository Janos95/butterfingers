"""Models: metal CNC bit depth-collar ring setter.

Source: Internet Archive youtube-ol9U1gFK-mM (Naomi Wu, CC BY 3.0), 631 to 651 s.
Measured directly against the A3 cutting mat (10 mm grid = 44.65 px) and the
38.0 x 3.175 mm PCB endmill bit / 3.175 mm Bit Collar bag:
- Cutter (endmill): 38.0 mm long, 3.175 mm shank, ~11 mm fluted tip.
- Purple collar ring: 7.0 mm long, 7.0 mm OD, 3.48 mm ID (0.15 mm radial play).
- Steel inner sleeve: 11.5 mm long, 7.4 mm OD, 3.70 mm ID (0.26 mm radial play).
- Cap (male threaded): 21.5 mm knurled grip (11.6 mm OD) + 9.0 mm threaded nose
  (root 8.9 mm, crest 9.8 mm, 5 turns x 1.5 mm pitch; 7.9 mm inner bore with
  internal shoulder at z = -8.0 mm and 4.1 mm tip pocket down to z = -19.5 mm).
- Body (female threaded): 61.0 mm knurled barrel (11.6 mm OD) + 48.0 mm rear
  threaded rod (7.3 mm OD) + 9.5 mm rear knob (11.6 mm OD); female thread bore
  (wall 10.1 mm, crest 9.2 mm) + 8.1 mm inner chamber to z = +25.0 mm.

Both cap (male) and body (female) have local +Z pointing from cap toward body,
with z = 0 at the mating shoulder seam so helix.ridge / helix.seated match the
engine's coaxial thread orientation.
"""
from math import pi

import numpy as np
from PIL import Image, ImageDraw

from models import kit as K
from models.kit import model
from models.threads import ridge

# Shared geometry constants (metres)
CUTTER_LEN = 0.0380
CUTTER_R = 0.0015875        # 3.175 mm diameter shank
RING_LEN = 0.0070
RING_RO = 0.00350           # 7.0 mm OD
RING_RI = 0.00174           # 3.48 mm ID (0.15 mm radial play)
SLEEVE_LEN = 0.0115
SLEEVE_RO = 0.00370         # 7.4 mm OD
SLEEVE_RI = 0.00185         # 3.70 mm ID (0.26 mm radial play)

BARREL_R = 0.00580          # 11.6 mm OD
CAP_GRIP = 0.0215           # z in [-0.0215, 0.0]
CAP_BORE_R = 0.00395        # 7.9 mm ID
CAP_TIP_R = 0.00205         # 4.1 mm ID tip pocket
CAP_TIP_Z = -0.0195         # cutter tip floor
CAP_RING_Z = -0.0080        # purple ring seat shoulder

BODY_LEN = 0.0610           # z in [0.0, 0.0610]
ROD_LEN = 0.0480            # z in [0.0610, 0.1090]
KNOB_LEN = 0.0095           # z in [0.1090, 0.1185]
BODY_CHAMBER_R = 0.00405    # 8.1 mm ID chamber behind female thread
BODY_CHAMBER_Z = 0.0250

MALE_R = 0.00445            # 8.9 mm thread root
FEMALE_R = 0.00505          # 10.1 mm thread major bore
THREAD_DEPTH = 0.00045      # crest 4.90 mm (male) / 4.60 mm (female) -> 0.30 mm overlap
THREAD_FOOT = 0.00020       # stays inside wall: 4.45-0.20=4.25 > 3.95, 5.05+0.20=5.25 < 5.80
THREAD_Z0 = 0.00075
PER_TURN = 24


def _mm(pts):
    return [(r / 1000.0, z / 1000.0) for r, z in pts]


def _subdiv_z(r, z0, z1, step):
    """Return intermediate (r, z) points from z0 to z1 every ~step mm (inclusive of endpoints)."""
    n = max(1, round(abs(z1 - z0) / step))
    return [(r, z0 + (z1 - z0) * k / n) for k in range(n + 1)]


def _mats():
    return dict(
        knurl=K.material('setter_knurl_steel', (.68, .69, .67), .36, .82),
        steel=K.material('setter_bright_steel', (.76, .77, .78), .24, .88),
        dark_steel=K.material('setter_dark_steel', (.28, .29, .31), .38, .80),
        carbide=K.material('setter_carbide', (.20, .21, .23), .32, .85),
        purple=K.material('setter_purple_ring', (.46, .16, .66), .38, .0),
        bench=K.material('setter_bench', (.20, .19, .18), .85),
        wall=K.material('setter_wall', (.44, .45, .47), .90),
    )


def _mat_texture():
    """Generate a light tan cutting-mat grid texture (10 mm squares, 5 mm crosses)."""
    p = K.TEX / 'setter_cutting_mat.jpg'
    if p.exists():
        return p
    W, H = 1200, 800
    img = Image.new('RGB', (W, H), (176, 158, 134))
    draw = ImageDraw.Draw(img)
    # 600 x 400 mm mat -> 2 px/mm -> 10 mm grid = 20 px
    line_col = (124, 110, 92)
    major_col = (102, 90, 75)
    for x in range(0, W, 20):
        col = major_col if (x % 100 == 0) else line_col
        draw.line([(x, 0), (x, H)], fill=col, width=1)
    for y in range(0, H, 20):
        col = major_col if (y % 100 == 0) else line_col
        draw.line([(0, y), (W, y)], fill=col, width=1)
    # 5 mm cross ticks
    for x in range(10, W, 20):
        for y in range(10, H, 20):
            draw.line([(x - 2, y), (x + 2, y)], fill=line_col, width=1)
            draw.line([(x, y - 2), (x, y + 2)], fill=line_col, width=1)
    img.save(p, quality=92)
    return p


@model
def ring_cutter():
    """38.0 mm x 3.175 mm PCB endmill bit. Local +Z from cutting tip (z=0) to shank end (z=38 mm)."""
    M = _mats()
    r = CUTTER_R * 1000.0  # 1.5875 mm
    # Fluted cutting end: z = 0..10.5 mm (dark carbide ridges so tip end is unmistakable)
    tip_pts = [(0.0, 0.0), (0.70, 0.0), (1.10, 0.50)]
    for k in range(4):
        z = 1.0 + k * 2.2
        tip_pts += [(1.25, z), (0.98, z + 0.8), (1.28, z + 1.6)]
    tip_pts += [(1.35, 10.2), (r, 11.2), (0.0, 11.2)]
    tip = K.revolve('tip', _mm(tip_pts), M['carbide'], 24)

    # Smooth cylindrical 3.175 mm shank: z = 11.0..38.0 mm with dense axial rings every 2.4 mm for solid jaw grip
    shank_pts = [(0.0, 11.0), (r - 0.15, 11.0), (r, 11.2)]
    shank_pts += _subdiv_z(r, 11.2, 37.6, 2.4)[1:]
    shank_pts += [(r - 0.30, 38.0), (0.0, 38.0)]
    shank = K.revolve('shank', _mm(shank_pts), M['steel'], 24)
    return [tip, shank]


@model
def purple_ring():
    """Purple depth-stop collar ring: 7.0 mm OD x 3.48 mm ID x 7.0 mm long, z in [0, 7.0 mm]."""
    M = _mats()
    ro, ri, L = RING_RO * 1000.0, RING_RI * 1000.0, RING_LEN * 1000.0
    c_in, c_out = 0.35, 0.25
    pts = [
        (ri + c_in, 0.0), (ro - c_out, 0.0), (ro, c_out),
        *_subdiv_z(ro, c_out, L - c_out, 3.2)[1:],
        (ro - c_out, L), (ri + c_in, L), (ri, L - c_in),
        *_subdiv_z(ri, L - c_in, c_in, 3.2)[1:],
    ]
    return [K.revolve('ring', _mm(pts), M['purple'], 24)]


@model
def steel_sleeve():
    """Steel inner spacer sleeve: 7.4 mm OD x 3.70 mm ID x 11.5 mm long, z in [0, 11.5 mm]."""
    M = _mats()
    ro, ri, L = SLEEVE_RO * 1000.0, SLEEVE_RI * 1000.0, SLEEVE_LEN * 1000.0
    c_in, c_out = 0.40, 0.30
    pts = [
        (ri + c_in, 0.0), (ro - c_out, 0.0), (ro, c_out),
        *_subdiv_z(ro, c_out, L - c_out, 3.6)[1:],
        (ro - c_out, L), (ri + c_in, L), (ri, L - c_in),
        *_subdiv_z(ri, L - c_in, c_in, 3.6)[1:],
    ]
    return [K.revolve('sleeve', _mm(pts), M['steel'], 20)]


@model
def ring_cap(pitch=0.0015, turns=5.0):
    """Knurled male-threaded nose cap. Shoulder seam at z = 0, grip z in [-21.5, 0], thread in +Z."""
    M = _mats()
    R = BARREL_R * 1000.0           # 5.80 mm
    rb = CAP_BORE_R * 1000.0        # 3.95 mm
    rt = CAP_TIP_R * 1000.0         # 2.05 mm
    rm = MALE_R * 1000.0            # 4.45 mm
    grip = CAP_GRIP * 1000.0        # 21.5 mm
    z_tip = CAP_TIP_Z * 1000.0      # -19.5 mm
    z_ring = CAP_RING_Z * 1000.0    # -8.0 mm
    span_mm = pitch * turns * 1000.0
    z0_mm = THREAD_Z0 * 1000.0
    nose_mm = z0_mm + span_mm + 0.75

    # Clean cylindrical outer grip with axial subdivision rings every 5 mm (low tri count, flat jaw contact!)
    pts = [
        (0.0, -grip), (R - 0.5, -grip), (R, -grip + 0.5),
        *_subdiv_z(R, -grip + 0.5, -0.2, 5.0)[1:],
        (R, 0.0),
        (rm, 0.0),
        *_subdiv_z(rm, 0.0, nose_mm - 0.45, 4.0)[1:],
        (rm - 0.25, nose_mm),
        (rb + 0.25, nose_mm),
        (rb, nose_mm - 0.35),
        *_subdiv_z(rb, nose_mm - 0.35, z_ring, 5.0)[1:],
        (rt + 0.45, z_ring),
        (rt, z_ring - 0.45),
        *_subdiv_z(rt, z_ring - 0.45, z_tip, 5.5)[1:],
        (0.0, z_tip),
    ]
    shell = K.revolve('cap', _mm(pts), M['knurl'], 24)
    width = 0.5 * pitch
    th = ridge('thread', MALE_R, THREAD_DEPTH, width, pitch, turns, 0.0, THREAD_Z0, M['dark_steel'], PER_TURN, THREAD_FOOT, face=0.0)
    return [shell, th]


@model
def ring_body(pitch=0.0015, turns=5.0):
    """Knurled female-threaded main body + rear threaded rod + knob. Mouth face at z = 0, body in +Z."""
    M = _mats()
    R = BARREL_R * 1000.0            # 5.80 mm
    rf = FEMALE_R * 1000.0           # 5.05 mm
    rc = BODY_CHAMBER_R * 1000.0     # 4.05 mm
    zc = BODY_CHAMBER_Z * 1000.0     # 25.0 mm
    Lb = BODY_LEN * 1000.0           # 61.0 mm
    Lr = ROD_LEN * 1000.0            # 48.0 mm
    Lk = KNOB_LEN * 1000.0           # 9.5 mm
    span_mm = pitch * turns * 1000.0
    z0_mm = THREAD_Z0 * 1000.0
    microwave_end = z0_mm + span_mm + 0.50

    pts = [
        (rf + 0.25, 0.0), (R - 0.15, 0.0), (R, 0.20),
        *_subdiv_z(R, 0.20, Lb - 0.4, 7.5)[1:],
        (R - 0.4, Lb), (0.0, Lb),
        (0.0, zc), (rc, zc),
        *_subdiv_z(rc, zc, microwave_end + 0.5, 6.0)[1:],
        (rf, microwave_end),
        *_subdiv_z(rf, microwave_end, 0.40, 4.0)[1:],
    ]
    barrel = K.revolve('barrel', _mm(pts), M['knurl'], 24)

    width = 0.5 * pitch
    th = ridge('thread', FEMALE_R, -THREAD_DEPTH, width, pitch, turns, pi, THREAD_Z0, M['dark_steel'], PER_TURN, THREAD_FOOT, face=0.0)

    # Rear threaded rod (dark steel, 48 mm long) with 10 clean visual rings (low tri count!)
    r_rod = 3.65
    rod_pts = [(0.0, Lb - 0.5), (r_rod, Lb - 0.5)]
    for k in range(10):
        zr = Lb + 1.5 + k * 4.5
        rod_pts += [(r_rod, zr), (r_rod - 0.35, zr + 1.8), (r_rod, zr + 3.6)]
    rod_pts += [(r_rod, Lb + Lr + 0.5), (0.0, Lb + Lr + 0.5)]
    rod = K.revolve('rear_rod', _mm(rod_pts), M['dark_steel'], 16)

    z_k0, z_k1 = Lb + Lr, Lb + Lr + Lk
    knob_pts = [
        (0.0, z_k0), (R - 0.5, z_k0), (R, z_k0 + 0.5),
        (R, z_k0 + Lk * 0.5), (R, z_k1 - 0.8), (R - 0.8, z_k1), (0.0, z_k1),
    ]
    knob = K.revolve('rear_knob', _mm(knob_pts), M['steel'], 24)
    return [barrel, th, rod, knob]


@model
def tan_table():
    """Bench with tan A3-style cutting mat on top (z = 0). Leaves room beside table for two Franka pedestals."""
    M = _mats()
    lamp = K.material('setter_lamp', (1.0, 0.99, 0.97), .5, emit=7.0)
    mat_m = K.material('setter_mat', rough=.72, image=_mat_texture())
    top = K.box('mat', (-0.30, -0.20, -0.004), (0.30, 0.20, 0.0), mat_m)
    # Map UVs cleanly onto the top face of the mat
    uv = top.data.uv_layers.new(name='UVMap').data
    for poly in top.data.polygons:
        for li in poly.loop_indices:
            v = top.data.vertices[top.data.loops[li].vertex_index].co
            uv[li].uv = ((v.x + 0.30) / 0.60, (v.y + 0.20) / 0.40)
    return [
        K.box('light', (-0.80, -0.70, 1.24), (0.80, 0.60, 1.26), lamp),
        top,
        K.box('bench', (-0.36, -0.24, -0.032), (0.36, 0.24, -0.004), M['bench'], 0.003, 2),
        K.box('ground', (-1.8, -1.8, -0.77), (1.8, 1.6, -0.74), M['bench']),
        K.box('wall', (-1.8, 0.90, -0.74), (1.8, 0.93, 1.7), M['wall']),
    ]
