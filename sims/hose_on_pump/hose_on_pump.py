"""Source: https://archive.org/details/youtube-miazzc_1uL8 | 146.4–158.3 s | Licence: CC BY 3.0

Connect the white fire hose to the Mark III fire pump outlet: unscrew the red hand-primer pump
and lay it aside, lift and turn the hose coupling, and screw its swivel ring onto the outlet at least 1.5 turns.

Recording: Internet Archive youtube-miazzc_1uL8 (National Interagency Fire Center / U.S. Forest Service,
Public.Resource.Org, 2010), 146.4-158.3 s, CC BY 3.0.
"""
from math import pi
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from engine import threads
from engine.strands import directors, strip

# Shared 1.5-inch NH fire hose thread parameters (matching models/hand_pump.py)
PITCH = .00282
R_MALE = .02385
OUT = .00140
WIDTH = .00160
FOOT = .00060
PLAY = .00035
R_FEM = R_MALE + OUT + PLAY
PER_TURN = 48
MALE_Z0 = .0420
MALE_TURNS = 5.5
MALE_FACE = .0600
RING_Z0 = -.0200
RING_TURNS = 3.5
HP_Z0 = -.0160
HP_TURNS = 3.0

# Pump placement: table top at z = 0, outlet centerline at x = 0, z = 0.20, pointing along -y.
# Volute front face at y = 0.14; outlet nipple runs y = 0.14 -> 0.080 (60 mm free length).
OUTLET_BASE = np.array([0.0, 0.14, 0.20])
OUTLET_TIP = np.array([0.0, 0.080, 0.20])
OUTLET_QUAT = np.array([np.sin(pi/4), 0.0, 0.0, np.cos(pi/4)])  # local +Z -> world -y, +Y -> +z, +X -> +x

# 1.5-inch NH threads live in models built in models/hand_pump.py; only bearing seat stiffness/radius here
OUTLET_SEAT = threads.seat(radius=.0212, stiffness=2e5, friction=.18)

# Hand pump starts on outlet by ~1.00 turn of thread (last turn of thread: dz = 0.01069 m ahead of tip,
# rotated 180 deg around +Z so female ridge starts centered in male groove with zero overlap).
HP_DZ = 0.01069
HP_START_POS = OUTLET_TIP + np.array([0.0, -HP_DZ, 0.0])
HP_START_QUAT = (Rotation.from_quat(OUTLET_QUAT) * Rotation.from_euler('z', 180, degrees=True)).as_quat()

# Hose coupling start: lies flat on the table on front-left, turned 106 deg away from the outlet
# (open threaded mouth -Z points left-back (-0.96, +0.28, 0), shank +Z points straight toward front-right anchor).
# Tilted by exact cylinder contact angle (4.26 deg) so both ring (R=31mm) and shank (R=24mm) rest flat on z=0.
# Hose runs straight and flat on the table (431 mm) to anchor at [0.20, -0.28], giving ~51 mm catenary slack
# when lifted and connected to the outlet (straight dist 380 mm), with zero initial stress and <1 mm drift at rest.
ANCHOR_POS = np.array([0.20, -0.28, 0.0])
COUP_POS = np.array([-0.29, -0.14, 0.0309])
_HOSE_DIR = (ANCHOR_POS[:2] - COUP_POS[:2])
_HOSE_YAW_DEG = float(np.degrees(np.arctan2(_HOSE_DIR[1], _HOSE_DIR[0])))  # ~ -15.9 deg from +x
ANCHOR_YAW = _HOSE_YAW_DEG + 180.0
_TILT_DEG = float(np.degrees(np.arctan2(0.031 - 0.024, 0.094)))
# Map local +Z -> horizontal along _HOSE_YAW_DEG, tilted down by _TILT_DEG; local +Y roughly +z (up)
_COUP_ROT = Rotation.from_euler('z', _HOSE_YAW_DEG - 90.0, degrees=True) * Rotation.from_euler('x', -90.0 - _TILT_DEG, degrees=True)
COUP_QUAT = _COUP_ROT.as_quat()

HOSE_STATIONS = 24
HOSE_LANES = 1
_FILE = Path(__file__).with_suffix('.npz')


def build_hose(coup_pos=COUP_POS, coup_quat=COUP_QUAT, n_stations=HOSE_STATIONS, lanes=HOSE_LANES):
    """Build flat white 38 mm (1.5-inch) rubber-lined fire hose as one stiff strand (engine.strands.strip).
    60 mm wide when flat (width=0.052 + thickness=0.008 skin), ~0.28 kg/m, EI ~ 0.003 N m^2, ~430 mm long.
    Lies straight and flat on the table at start; ~51 mm natural catenary slack when connected to the outlet.
    Stations [0, 1] stitched to `coupling` shank; station [-1] pinned to `hose_anchor/clamp` (pivots freely in yaw).
    """
    R = Rotation.from_quat(coup_quat).as_matrix()
    p0 = coup_pos + R @ np.array([0.0, 0.0, 0.084])
    end = ANCHOR_POS + np.array([0.0, 0.0, 0.0235])
    # Straight flat ramp from shank exit (z=24mm) gently down onto table (z=6mm) to anchor top (z=23.5mm)
    u = np.linspace(0.0, 1.0, n_stations)
    path = (1.0 - u[:, None]) * p0 + u[:, None] * end
    sag = np.sin(np.pi * u) ** 1.1
    path[:, 2] = np.maximum(0.0055, path[:, 2] - 0.017 * sag)
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())

    # Flat hose lies wide across the table surface: first across vector horizontal & perpendicular to shank axis
    t0 = path[1] - path[0]
    first_across = np.cross(np.array([0.0, 0.0, 1.0]), t0)
    first_across /= np.linalg.norm(first_across)
    across = directors(path, first_across)

    hose = strip(
        'hose', path, across, length,
        width=0.052, thickness=0.008, young=2.0e6, density=600.0, mu=0.65,
        closed=False, lanes=lanes,
        sewn={'coupling': [0, 1], 'hose_anchor/clamp': [-1]},
        slow=0.004, colour=(0.90, 0.88, 0.83),
    )
    hose['strip']['bend'] = (0.05, 0.05)
    hose['strip']['firm'] /= 10.0
    hose['strip']['side'] /= 50.0
    if _FILE.exists():
        z = np.load(_FILE)
        if 'hose_start' in z and z['hose_start'].shape == hose['start'].shape:
            hose['start'] = z['hose_start'].astype(float)
    return hose


def _start_pose(key, pos, quat):
    if _FILE.exists():
        z = np.load(_FILE)
        if key in z:
            v = z[key].astype(float)
            return v[:3].tolist(), v[3:7].tolist()
    return pos.tolist(), quat.tolist()


_hp_p, _hp_q = _start_pose('hp_start', HP_START_POS, HP_START_QUAT)
_cp_p, _cp_q = _start_pose('coup_start', COUP_POS, COUP_QUAT)

scene = dict(
    title='The red hand pump is off the brass outlet and resting on the table, and the dark coupling ring of the white hose is screwed straight onto the brass outlet by at least one and a half turns without twisting the hose. Let go and move both hands away.',
    task='ia14_1',
    hands=2,
    head=[0.0, -0.65, 0.65],
    clearance=.35,
    physics=dict(substeps=10, searches=5, fixed_steps=1),
    objects=[
        dict(name='pump_body', model='hand_pump_body', at=[0.0, 0.14, 0.0]),
        dict(name='outlet', model='pump_outlet', at=OUTLET_BASE.tolist(), quat=OUTLET_QUAT.tolist(),
             thread_fixed=True, friction=.4, **OUTLET_SEAT),
        dict(name='hand_pump', model='hand_pump', at=_hp_p, quat=_hp_q,
             mass=.42, friction=.55, thread_mu=.18, roll=1e-9),
        dict(name='coupling', model='hose_coupling', at=_cp_p, quat=_cp_q,
             mass=.26, friction=.55, roll=.0005,
             joints=dict(ring=dict(thread_mu=.18, damping=.002, friction=.005, mu=.55))),
        dict(name='hose_anchor', model='hose_anchor', at=ANCHOR_POS.tolist(), yaw=ANCHOR_YAW),
        dict(name='table', model='table', at=[0.0, -0.19, 0.0]),
        dict(name='room', model='room', at=[0.0, 0.0, 0.0]),
    ],
    sheets=[build_hose()],
    views=[
        dict(eye=(0.12, -0.82, 0.48), target=(-0.03, -0.02, 0.14), fov=48),
        dict(eye=(0.45, -0.68, 0.48), target=(-0.02, -0.02, 0.14), fov=46),
    ],
)


def _hose_twist_deg(x):
    p = x.reshape(HOSE_STATIONS, HOSE_LANES + 1, 3)
    c = p.mean(1)
    u = p[:, -1] - p[:, 0]
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    t = np.diff(c, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    tot = 0.0
    for k in range(len(t)):
        a = u[k] - np.dot(u[k], t[k]) * t[k]
        a /= max(np.linalg.norm(a), 1e-9)
        b = u[k + 1] - np.dot(u[k + 1], t[k]) * t[k]
        b /= max(np.linalg.norm(b), 1e-9)
        tot += np.arctan2(np.dot(np.cross(a, b), t[k]), np.clip(np.dot(a, b), -1.0, 1.0))
    return float(np.degrees(tot))


def success(r):
    R_out, p_out = r.frame('outlet')
    axis = R_out[:, 2]  # points along -y world (out of pump)
    tip = p_out + MALE_FACE * axis

    R_hp, p_hp = r.frame('hand_pump')
    hp_off = np.linalg.norm(p_hp - tip) > 0.12
    hp_still = r.speed('hand_pump') < 0.02

    R_ring, p_ring = r.frame('coupling/ring')
    align_cos = float(np.dot(R_ring[:, 2], axis))
    align_deg = float(np.degrees(np.arccos(np.clip(align_cos, -1.0, 1.0))))
    rel_ring = p_ring - tip
    axial_gap = float(np.dot(rel_ring, axis))
    radial_err = float(np.linalg.norm(rel_ring - axial_gap * axis))
    engaged_turns = (MALE_Z0 + MALE_TURNS * PITCH - (MALE_FACE + axial_gap + RING_Z0)) / PITCH

    hose = r.sheet('hose')
    twist_deg = _hose_twist_deg(hose.p)
    hose_still = r.speed('coupling') < 0.02 and hose.still() < 0.02

    return dict(
        hp_off=bool(hp_off),
        hp_still=bool(hp_still),
        hp_put_down=bool(r.falls('hand_pump') < 1.3),
        ring_turns=bool(engaged_turns >= 1.5),
        ring_straight=bool(align_deg < 3.0 and radial_err < 0.002),
        hose_untwisted=bool(abs(twist_deg) < 95.0),
        hose_still=bool(hose_still),
        released=bool(r.released('hand_pump', 'coupling', 'coupling/ring', clearance=.015) and hose.let_go()),
        engaged_turns=round(float(engaged_turns), 2),
        align_deg=round(align_deg, 2),
        radial_mm=round(radial_err * 1e3, 2),
        axial_mm=round(axial_gap * 1e3, 2),
        twist_deg=round(twist_deg, 1),
    )
