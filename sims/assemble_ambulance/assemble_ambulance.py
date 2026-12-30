"""Source: https://assembly-101.github.io/ (dataset) | 232–472 s | Licence: CC BY-NC 4.0

chain of 7: assemble the multi-layer nested body of a toy rescue ambulance van on its chassis.

Recording: Assembly101 (CC BY-NC 4.0, allowed by project owner), toy c08c,
nusar-2021_action_both_9035-c08c_9035_user_id_2021-02-04_172543 (C10115 top-down, C10118 side),
232 to 472 s (before the four repetitive wheels).

Measured from C10115 (~1.22 mm/px against 42 mm wheel / 125 mm chassis) and C10118 (~0.56 mm/px):
chassis 128 x 44 x 38 mm, two 2x2 hollow stud groups (13 mm pitch, 4.5 mm high);
black interior seat/console block 42 x 46 x 25 mm; grey front bumper 58 x 27.5 x 17.5 mm;
green cab shell 58 x 65 x 54 mm; grey beacon cab roof cap 41 x 55 x 19 mm;
green rear deck 85 x 64 mm with four 34 mm corner posts; white ambulance box 78 x 62 x 45 mm;
green rear roof hatch 59 x 56 x 9.8 mm.

Hidden mistakes tested with placed end states before building:
1. Black interior seat block rotated 180 deg (seats backward) or perched 4.5 mm high on top of
   the chassis studs: the green cab shell and grey beacon roof cap still close 100% flush over it
   with zero external gap, concealing it from both overhead wrist and elevated outside views.
2. Green rear deck rotated 180 deg under the white ambulance box: still seats flush on the rear
   studs and the white box drops over its four symmetric posts.
3. Grey front bumper tongue fits inside the front chassis keyway slot under the cab hood.

STAND-IN: black chassis fixed on the table (replaces the second steadying hand in the film, and
keeps loose stack height <= 3); dry-fit assembly without threaded screws/screwdriver or hinged rear
door; clearances >= 1.6 mm total play; weights guessed from plastic volume (12-38 g).
THE PATH IS OURS.
"""
import numpy as np

from engine.materials import loose

CHAS = np.array([0.0, 0.040, 0.0])  # fixed black chassis origin on table, +x front, +y left
CHAS_H = 0.038                      # chassis top surface z (m)
CAB_X, DECK_X = 0.034, -0.032       # front cab/interior and rear deck x offsets on chassis (m)

# Initial poses of the 7 loose rigid parts on the tabletop (x, y, z, yaw_deg).
# interior (165 deg) and rear_deck (170 deg) start nearly reversed so the player must orient them.
STARTS = dict(
    interior=(-0.155, 0.125, 0.0002, 135.0),
    bumper=(0.155, 0.055, 0.0002, -25.0),
    cab=(0.160, -0.095, 0.0072, 20.0),
    cab_roof=(0.165, 0.155, 0.0032, -15.0),
    rear_deck=(-0.160, -0.015, 0.0102, -135.0),
    white_box=(-0.155, -0.145, 0.0002, -15.0),
    roof_hatch=(0.010, -0.135, 0.0002, -12.0),
)

MASSES = dict(
    interior=0.022,
    bumper=0.012,
    cab=0.035,
    cab_roof=0.020,
    rear_deck=0.032,
    white_box=0.038,
    roof_hatch=0.016,
)

LOOSE_NAMES = tuple(STARTS.keys())

scene = dict(
    task='assemble_ambulance',
    exposure=0.12,
    title=(
        'Assemble the rescue ambulance van upright on the black chassis: seat the black seat block '
        'facing forward all the way down on the front studs, push the grey bumper fully into the '
        'front slot, and cover the front with the green cab and grey beacon roof cap; seat the green '
        'rear deck all the way down on the rear studs with its rear bumper step at the back, lower '
        'the white box fully onto its four corner posts with the lightbar at the rear, and seat the '
        'green roof hatch flat on the white roof studs. Leave the hand clear of the van.'
    ),
    objects=[
        dict(name='chassis', model='ambulance_chassis', at=CHAS.tolist(), yaw=0.0),
        *[
            dict(name=n, model=f'ambulance_{n}', at=[x, y, z], yaw=yaw, **loose('plastic', MASSES[n]))
            for n, (x, y, z, yaw) in STARTS.items()
        ],
        dict(name='table', model='ambulance_table', at=[0, 0, 0]),
    ],
    views=[
        dict(eye=(0.24, -0.44, 0.42), target=(0.00, 0.01, 0.04), fov=46),
        dict(eye=(-0.34, -0.34, 0.38), target=(0.00, 0.01, 0.04), fov=48),
    ],
)


def _hand_clear(r, dist=0.012):
    from scipy.spatial import cKDTree
    work = np.vstack([r.points(n) for n in LOOSE_NAMES])
    hand = np.vstack([r.points(p) for p in ('hand', 'jaw_left', 'jaw_right')])
    return float(cKDTree(work).query(hand, distance_upper_bound=dist + 0.01)[0].min())


def success(r):
    Rc, pc = r.frame('chassis')

    def rel(name, base_R, base_p, target_xyz, xy_tol, z_tol, fwd_min=0.985, up_min=0.996):
        A, q = r.frame(name)
        d = base_R.T @ (q - base_p) - np.asarray(target_xyz, float)
        B = base_R.T @ A
        xy = float(np.hypot(d[0], d[1]))
        dz = float(d[2])
        ok = bool(xy < xy_tol and abs(dz) < z_tol and B[0, 0] > fwd_min and B[2, 2] > up_min)
        return ok, xy * 1e3, dz * 1e3, float(B[0, 0]), A, q

    int_ok, int_xy, int_dz, int_fwd, _, _ = rel('interior', Rc, pc, (CAB_X, 0.0, CHAS_H), 0.0020, 0.0015)
    bmp_ok, bmp_xy, bmp_dz, bmp_fwd, _, _ = rel('bumper', Rc, pc, (0.068, 0.0, 0.0295), 0.0035, 0.0025, 0.97, 0.97)
    cab_ok, cab_xy, cab_dz, _, Rcab, pcab = rel('cab', Rc, pc, (CAB_X, 0.0, CHAS_H), 0.0030, 0.0018)
    cr_ok, cr_xy, cr_dz, _, _, _ = rel('cab_roof', Rcab, pcab, (0.0, 0.0, 0.047), 0.0028, 0.0018)

    dk_ok, dk_xy, dk_dz, dk_fwd, Rdk, pdk = rel('rear_deck', Rc, pc, (DECK_X, 0.0, CHAS_H), 0.0020, 0.0015)
    wb_ok, wb_xy, wb_dz, _, Rwb, pwb = rel('white_box', Rdk, pdk, (0.0, 0.0, 0.010), 0.0025, 0.0018)
    rh_ok, rh_xy, rh_dz, _, _, _ = rel('roof_hatch', Rwb, pwb, (0.0, 0.0, 0.038), 0.0022, 0.0018)

    max_v = float(max(r.speed(n) for n in LOOSE_NAMES))
    clr = _hand_clear(r, 0.012)

    return dict(
        interior_seated=int_ok,
        bumper_seated=bmp_ok,
        cab_seated=cab_ok,
        cab_roof_seated=cr_ok,
        rear_deck_seated=dk_ok,
        white_box_seated=wb_ok,
        roof_hatch_seated=rh_ok,
        still=bool(max_v < 0.02),
        released=bool(clr > 0.012),
        int_xy_mm=int_xy,
        int_dz_mm=int_dz,
        int_fwd=int_fwd,
        bmp_xy_mm=bmp_xy,
        cab_dz_mm=cab_dz,
        cr_dz_mm=cr_dz,
        dk_xy_mm=dk_xy,
        dk_dz_mm=dk_dz,
        dk_fwd=dk_fwd,
        wb_dz_mm=wb_dz,
        rh_dz_mm=rh_dz,
        clear_mm=clr * 1e3,
        max_v=max_v,
    )
