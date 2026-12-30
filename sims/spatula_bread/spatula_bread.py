"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-06-15/Thu_Jun_15_11%3A58%3A35_2023/recordings/MP4/23897859.mp4 | 0–6.917 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Use the wooden spatula to pick up the slice of bread from the red plate and hold it up. Recording: DROID ILIAD+j807b3f8+2023-06-15-11h-58m-35s.

The Franka arm grasps the wooden slotted spatula lying on the light wood table at 7.5-8.0 s (measured jaw width 24.3 mm),
slides its flat blade underneath the slice of white toast resting on the red ceramic plate at 14.0-22.0 s, and lifts the slice
of bread cleanly balanced on the spatula through 29.8 s (remaining held aloft at the end).

Measured: both calibrated room cameras (23897859 and 27904255, <= 1 px fit on arm) triangulate the tabletop height TOP = 0.008 m,
wooden spatula tail (0.427, -0.151, 0.008, 1.2 mm), neck (0.516, -0.017, 1.9 mm), blade tip (0.581, +0.080, 3.1 mm; length
278 mm, yaw +56.2 deg), red plate center (0.602, -0.225, 2.5 mm; r = 122 mm), toast slice center (0.578, -0.187, top 0.040),
stainless pot (0.686, -0.048, 2.3 mm), and grey toaster oven on wooden crate (0.79, -0.10).
Physics: MU['wood'], MU['food'], MU['glaze'], MU['metal'] from engine/materials.py; spatula 0.065 kg, toast 0.055 kg, plate 0.42 kg.
Guesses: bread slice weight (0.055 kg, rigid toy bread) and exact spatula blade bevel thickness (2.4 mm at front edge).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU

TOP = 0.008
SPAT_TAIL = (0.420, -0.161)                              # tail end (12 mm behind handle hole at 0.427, -0.151)
SPAT_YAW = 56.2
PLATE_AT = (0.602, -0.225)
BREAD_AT = (0.594, -0.202)

scene = dict(
    title='Use the wooden spatula to pick up the slice of bread from the red plate and hold it up',
    task='spatula_bread',
    exposure=0.55,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True))),
    real={'bread': 0.14},
    objects=[
        dict(name='table', model=('wood_office_table', dict(x0=-.35, x1=.55, y0=-.75, y1=.75)), at=[0.60, -0.10, TOP]),
        dict(name='oven', model=('grey_toaster_oven', dict(open_door=False, riser=False)), at=[0.79, -0.10, TOP + 0.0002]),
        dict(name='spatula', model='wooden_spatula', at=[*SPAT_TAIL, TOP + 0.0003], yaw=SPAT_YAW,
             mass=0.065, friction=MU['wood']),
        dict(name='plate', model='office_sink_red_plate', at=[*PLATE_AT, TOP + 0.0003],
             mass=0.42, friction=MU['glaze']),
        dict(name='bread', model='toast_slice', at=[*BREAD_AT, TOP + 0.0095], yaw=-32.,
             mass=0.055, friction=MU['food']),
        dict(name='pot', model=('plain_cup', dict(r=.048, height=.062, rgb=(.62, .64, .66))),
             at=[0.686, -0.048, TOP + 0.0003], mass=0.18, friction=MU['metal']),
        dict(name='cup', model=('plain_cup', dict(r=.040, height=.115, rgb=(.08, .08, .09))),
             at=[0.36, 0.09, TOP + 0.0003], mass=0.14, friction=MU['plastic']),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('spatula_bread'),
)


def success(r):
    bp = r.track('bread')
    dz_bread = float(bp[-1, 2] - bp[0, 2])
    # Bread must be lifted cleanly off the plate (> 6 cm higher), sitting flat and steady directly on top of the spatula blade
    lb = r.local(r.points('bread'), 'spatula')
    cx, cy = float(lb[:, 0].mean()), float(lb[:, 1].mean())
    z_gap = float(lb[:, 2].min() - 0.0045)
    vb = r.states[-50:, r.index('bread'), 7:10]
    vs = r.states[-50:, r.index('spatula'), 7:10]
    rel_v = float(np.linalg.norm(vb - vs, axis=1).max())
    lh = r.local(r.frame('hand')[1], 'spatula')
    return dict(
        lifted=dz_bread > 0.06,
        on_spatula=(0.15 < cx < 0.34) and (abs(cy) < 0.06) and (-0.005 < z_gap < 0.008),
        flat=r.tilt('bread') < 15,
        steady_on_spatula=rel_v < 0.03,
        spatula_held=(-0.01 < lh[0] < 0.18) and (abs(lh[1]) < 0.03) and (abs(lh[2]) < 0.03),
        plate_stays=float(np.linalg.norm(r.track('plate')[-1, :2] - r.track('plate')[0, :2])) < 0.08,
        bread_dz_mm=1e3 * dz_bread,
        blade_z_gap_mm=1e3 * z_gap,
        blade_cx_mm=1e3 * cx,
        rel_v_mms=1e3 * rel_v,
    )
