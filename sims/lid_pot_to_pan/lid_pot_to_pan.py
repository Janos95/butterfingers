"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-07/Fri_Jul__7_19%3A34%3A12_2023/recordings/MP4/25455306.mp4 | 0–5.93 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Remove the smoky lid from the teal-blue toy pot and place it on the teal-blue frying pan. Recording: DROID PennPAL+acda9df3+2023-07-07-19h-34m-12s (25.0 s, a person teleoperates a Franka, CC-BY 4.0).

Same 2023-07-07 table and kitchen toys as lid_pot_to_pot. The arm grips the smoky lid's grey top strap handle on the teal-blue stockpot (14.7 s, jaws 13 mm), lifts it ~8-10 cm,
carries it ~23 cm onto the teal-blue frying pan (19.0-20.5 s), releases cleanly (21.0 s), and retracts (22.5-25.0 s).
Measured in calibrated room cameras (refit.json, ~1-2 px) and verified via camera overlays against room1, room2, and wrist views.
Guesses: weights and friction from engine/materials.py (plastic), room behind cameras, translucent lid drawn opaque dark smoky grey (renderer has no glass).
Visibility note: ready reports HARD TO SEE from outside: blue_pot 0.41 (at best 0.46) because the opaque lid covers the top of blue_pot at the start.
Pot and lid measured again (circle fit, both room cameras, here and in 19h-43m-46s): rim 56.3 and 55.8 mm in radius with a thin wall, the lid 57.6, 62.4 and 62.5,
wider than the rim and lying askew. Before, the lid was .6 mm wider than a mouth with a 4.5 mm wall: pressed down it stuck, and the pot rose with it.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.022                                              # 2023-07-07 white table surface z
BLUE_POT = (.8057, -.2443)                               # teal-blue toy stockpot center: 16 mm along x and -9 mm along y from the lid's, both circles in both room cameras
PAN = (.730, -.014)                                      # teal-blue toy frying pan center (r=56.0 mm from circle fit)
LID = (.790, -.235)                                      # smoky lid, askew on the pot: under the hand that grips it

scene = dict(
    title='Remove the lid from the blue pot and put it on the blue pan',
    task='lid_pot_to_pan',
    exposure=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.013, full=True))),
    objects=[
        dict(name='table', model='breakfast_table', at=[.35, -.05, TOP], yaw=0.),
        dict(name='blue_pot', model=('blue_pot', dict(r=.0563, wall=.0020)), at=[*BLUE_POT, TOP + .0003], yaw=115., **loose('plastic', .10)),
        dict(name='pan', model=('toy_pan', dict(r=.0560)), at=[*PAN, TOP + .0003], yaw=5., **loose('plastic', .07)),
        dict(name='lid', model=('toy_lid', dict(r=.0605)), at=[*LID, TOP + .0703], yaw=-8., **loose('plastic', .045)),
        dict(name='black_pot', model='toy_pot', at=[.72, -.38, TOP + .0003], yaw=-84., **loose('plastic', .09)),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[.80, .44, TOP], yaw=112.),
        dict(name='tray', model='breakfast_black_tray', at=[.47, .14, TOP + .0003], yaw=25., **loose('plastic', .11)),
        dict(name='plate', model='grey_plate', at=[.93, -.42, TOP + .0003]),                    # fixed, like the cup that stands on it
        dict(name='cup_green', model=('small_toy_cup', dict(rgb=(.06, .48, .18))), at=[.92, -.41, TOP + .0055]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('lid_pot_to_pan'),
)


def success(r):
    lid, pan, pot = r.frame('lid')[1], r.frame('pan')[1], r.frame('blue_pot')[1]
    return dict(
        on_pan=np.linalg.norm(lid[:2] - pan[:2]) < .030 and TOP + .015 < lid[2] < TOP + .035,
        flat=r.tilt('lid') < 15,
        off_pot=np.linalg.norm(lid[:2] - pot[:2]) > .10,
        released=np.linalg.norm(r.points('lid') - r.frame('hand')[1], axis=1).min() > .03,
        still=max(r.speed('lid'), r.speed('pan'), r.speed('blue_pot')) < .03,
        put_down=max(r.falls('lid'), r.falls('blue_pot')) < 1.3,
        others_stand=all(r.tilt(n) < 30 for n in ('blue_pot', 'pan', 'black_pot')),
        err_mm=1e3 * np.linalg.norm(lid[:2] - pan[:2]),
    )
