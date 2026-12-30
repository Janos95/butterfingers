"""Source: https://archive.org/details/youtube-ol9U1gFK-mM | 631–651 s | Licence: CC BY 3.0

chain of 5, two arms: assemble a metal CNC bit depth-collar ring setter in mid-air.

Recording: Internet Archive youtube-ol9U1gFK-mM (Naomi Wu, CC BY 3.0), 631 to 651 s.
Measured directly from 1080p frames against the A3 cutting mat (10 mm grid = 44.65 px)
and the 38.0 x 3.175 mm PCB endmill / 3.175 mm Bit Collar bag:
- Cutter (endmill): 38.0 mm long, 3.175 mm shank, ~11 mm darker fluted tip.
- Purple collar ring: 7.0 mm long, 7.0 mm OD, 3.48 mm ID (0.15 mm radial play).
- Steel inner sleeve: 11.5 mm long, 7.4 mm OD, 3.70 mm ID (0.26 mm radial play).
- Short male-threaded cap: 21.5 mm knurled grip (11.6 mm OD) + 9.0 mm threaded nose
  (root 8.9 mm, crest 9.8 mm), 7.9 mm inner bore with internal ring seat at z = -8.0 mm
  and 4.1 mm tip pocket down to z = -19.5 mm.
- Long female-threaded body: 61.0 mm knurled barrel (11.6 mm OD) + 48.0 mm rear threaded
  rod (7.3 mm OD) + 9.5 mm rear knob (11.6 mm OD); female thread + 8.1 mm inner chamber.

Handling difficulties (BRIEF 11:40 points 1, 2, 3, 5, 6):
- All 5 slim round parts start lying on their sides on the mat and are brought coaxial in mid-air.
- Both threaded barrels are loose cylinders held in mid-air while catching and turning the thread.
- Hidden mistakes once the cap screws flush onto the body: omitted steel sleeve, purple ring seated
  short of its internal shoulder, or sleeve and ring swapped — all allow the cap to close flush.

STAND-IN: thread shortened from ~8 turns to 5 turns (1.5 mm pitch, same ~9 mm nose length) using
analytic ridge contacts (engine/threads.py) matching the real mesh ridges; rear threaded rod + knob
are rigid with the body (screwed far out, as at 631-651 s); purple ring uses 0.15 mm radial play
with friction instead of an interference press-fit; weights estimated from metal/plastic volumes.
"""
import numpy as np
from scipy.spatial import cKDTree

from engine import threads
from engine.compile import mat_quat
from engine.materials import loose

# Shared geometry constants (matching models/ring_setter.py)
CUTTER_LEN = 0.0380
CUTTER_R = 0.0015875
RING_LEN = 0.0070
RING_RO = 0.00350
SLEEVE_LEN = 0.0115
SLEEVE_RO = 0.00370
BARREL_R = 0.00580
CAP_TIP_Z = -0.0195
CAP_RING_Z = -0.0080

MALE_R = 0.00445
FEMALE_R = 0.00505
THREAD_DEPTH = 0.00045
THREAD_FOOT = 0.00020
THREAD_Z0 = 0.00075
PITCH = 0.0015
TURNS = 5.0
PER_TURN = 24

CAP_SEAT = threads.seat(0.00548, 5e5, 0.20)


def _lay_quat(yaw_deg):
    """Quaternion placing local +Z horizontally at `yaw_deg` (from +X toward +Y) and local +X up."""
    a = np.radians(yaw_deg)
    z = np.array([np.cos(a), np.sin(a), 0.0])
    x = np.array([0.0, 0.0, 1.0])
    y = np.cross(z, x)
    return mat_quat(np.column_stack([x, y, z])).tolist()


LOOSE_NAMES = ('cap', 'ring', 'cutter', 'sleeve', 'body')

scene = dict(
    task='load_ring_setter',
    hands=2,
    head=[0.0, -0.5, 0.6],
    metric_contacts=True,
    exposure=0.55,
    title=(
        'Load the metal ring setter: put the purple ring on the cutter, insert the cutter '
        'cutting-end first all the way into the short cap with the purple ring seated all '
        'the way down inside the cap, slide the steel sleeve over the shank of the cutter '
        'behind the ring, and screw the long body straight onto the cap until no thread shows. '
        'Let go with both hands.'
    ),
    objects=[
        dict(name='cap', model='ring_cap', at=[-0.145, -0.015, BARREL_R + 0.0001],
             quat=_lay_quat(12.0), **{**loose('metal', 0.018), 'friction': 0.65, 'roll': 0.0015, 'thread_mu': 0.18},
             **CAP_SEAT),
        dict(name='ring', model='purple_ring', at=[-0.022, -0.048, RING_RO + 0.0001],
             quat=_lay_quat(-28.0), **{**loose('plastic', 0.0035), 'friction': 0.72, 'roll': 0.002}),
        dict(name='cutter', model='ring_cutter', at=[0.015, -0.030, CUTTER_R + 0.0001],
             quat=_lay_quat(14.0), **{**loose('metal', 0.0045), 'friction': 0.60, 'roll': 0.002}),
        dict(name='sleeve', model='steel_sleeve', at=[0.050, 0.045, SLEEVE_RO + 0.0001],
             quat=_lay_quat(22.0), **{**loose('metal', 0.0060), 'friction': 0.60, 'roll': 0.002}),
        dict(name='body', model='ring_body', at=[0.105, -0.055, BARREL_R + 0.0001],
             quat=_lay_quat(-12.0), **{**loose('metal', 0.055), 'friction': 0.65, 'roll': 0.0015, 'thread_mu': 0.18}),
        dict(name='table', model='tan_table', at=[0.0, 0.0, 0.0]),
    ],
    views=[
        dict(eye=(0.0, -0.52, 0.34), target=(-0.02, 0.0, 0.12), fov=48),
        dict(eye=(0.28, -0.38, 0.32), target=(-0.02, 0.0, 0.11), fov=48),
    ],
)


def _hands_clear(r, dist=0.012):
    work = np.vstack([r.points(n) for n in LOOSE_NAMES])
    hands = np.vstack([
        r.points(p) for p in ('hand', 'jaw_left', 'jaw_right', 'hand2', 'jaw_left2', 'jaw_right2')
        if p in r.e.names
    ])
    return float(cKDTree(work).query(hands, distance_upper_bound=dist + 0.02)[0].min())


def success(r):
    Rcap, pcap = r.frame('cap')
    Rb, pb = r.frame('body')
    Rcut, pcut = r.frame('cutter')
    Rr, pr = r.frame('ring')
    Rs, ps = r.frame('sleeve')

    # 1. Cutter inside cap, cutting tip first (local +z aligned with cap +z)
    cut_in_cap = Rcap.T @ (pcut - pcap)
    cut_align = float((Rcap.T @ Rcut)[2, 2])
    cut_rad = float(np.hypot(cut_in_cap[0], cut_in_cap[1]))
    cutter_in_cap = bool(
        cut_align > 0.96
        and cut_rad < 0.0018
        and -0.0205 < cut_in_cap[2] < -0.0160
    )

    # 2. Purple ring on the cutter AND seated all the way down against cap's internal shoulder (z = -8.0..-1.0 mm)
    ring_mid_w = pr + Rr @ np.array([0.0, 0.0, 0.5 * RING_LEN])
    ring_in_cut = Rcut.T @ (ring_mid_w - pcut)
    ring_in_cap = Rcap.T @ (ring_mid_w - pcap)
    ring_align_cut = float(abs((Rcut.T @ Rr)[2, 2]))
    ring_rad_cut = float(np.hypot(ring_in_cut[0], ring_in_cut[1]))
    ring_on_cutter = bool(
        ring_align_cut > 0.95
        and ring_rad_cut < 0.0012
        and 0.0100 < ring_in_cut[2] < 0.0200
    )
    ring_seated = bool(
        ring_on_cutter
        and np.hypot(ring_in_cap[0], ring_in_cap[1]) < 0.0015
        and -0.0060 < ring_in_cap[2] < -0.0030
    )

    # 3. Steel sleeve over cutter shank, seated in cap BEHIND the purple ring (ideal z_mid = +4.75 mm)
    slv_mid_w = ps + Rs @ np.array([0.0, 0.0, 0.5 * SLEEVE_LEN])
    slv_in_cut = Rcut.T @ (slv_mid_w - pcut)
    slv_in_cap = Rcap.T @ (slv_mid_w - pcap)
    slv_align = float(abs((Rcap.T @ Rs)[2, 2]))
    slv_rad_cut = float(np.hypot(slv_in_cut[0], slv_in_cut[1]))
    sleeve_seated = bool(
        slv_align > 0.95
        and slv_rad_cut < 0.0015
        and np.hypot(slv_in_cap[0], slv_in_cap[1]) < 0.0015
        and slv_in_cap[2] > ring_in_cap[2] + 0.0065
        and 0.0020 < slv_in_cap[2] < 0.0085
    )

    # 4. Long body screwed straight onto cap until no thread shows (seam gap = 0)
    rel_b = Rcap.T @ (pb - pcap)
    M_b = Rcap.T @ Rb
    body_tilt = float(np.degrees(np.arccos(np.clip(M_b[2, 2], -1.0, 1.0))))
    body_rad = float(np.hypot(rel_b[0], rel_b[1]))
    body_screwed = bool(
        body_tilt < 2.5
        and body_rad < 0.0010
        and -0.0008 < rel_b[2] < 0.0008
    )

    max_v = float(max(r.speed(n) for n in LOOSE_NAMES))
    clr = _hands_clear(r, 0.012)

    return dict(
        cutter_in_cap=cutter_in_cap,
        ring_seated=ring_seated,
        sleeve_seated=sleeve_seated,
        body_screwed=body_screwed,
        still=bool(max_v < 0.025),
        released=bool(clr > 0.012),
        seam_mm=float(rel_b[2] * 1e3),
        body_tilt_deg=body_tilt,
        ring_z_mm=float(ring_in_cap[2] * 1e3),
        sleeve_z_mm=float(slv_in_cap[2] * 1e3),
        cutter_z_mm=float(cut_in_cap[2] * 1e3),
        clear_mm=float(clr * 1e3),
        max_v=max_v,
    )
