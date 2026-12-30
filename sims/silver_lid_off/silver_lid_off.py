"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-05-31/Wed_May_31_10%3A03%3A18_2023/recordings/MP4/20540549.mp4 | 0–5.617 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Remove the silver lid from the silver pot. Recording: DROID REAL+4f8ca688+2023-05-31-10h-03m-18s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

A small stainless steel toy pot with a domed silver lid stands on a round white cafe table in the REAL lab,
alongside a folded striped dishcloth, a measuring cup with beans, red bowls, a red mug, a grey shaker, a
second covered silver pot, a toy tomato, and a brown cardboard box.
The arm lowers over the silver pot, pinches the lid's top arched loop handle at 14.2-14.6 s (jaw width 1.2 mm),
lifts the lid straight off the pot (15.0-17.0 s, nudging the pot slightly sideways), carries it ~10 cm sideways
and sets it flat on the white table (20.5-22.0 s), releasing cleanly at 22.3 s and retracting by 23.8 s.

Measured from the two calibrated room cameras (1 px arm outline fit): round white table center [0.70, -0.08]
at TOP=-0.1665 (r=0.465), pot rim r=0.0489 at z=-0.100 (height 66 mm) and bottom z=-0.1668, lid rim r=0.0520
(handle top z=-0.070 when on pot, matching recorded pad center z=-0.059 at grip and -0.119 at table release).
Guesses: object weights (pot 0.14 kg, lid 0.055 kg, mug 0.24 kg, tomato 0.045 kg), room walls and shelf.
Missing: toy broccoli next to tomato, coffee beans inside bowls modeled as a fixed flat layer.
Physics check: PASS silver_lid_off (start 30/32, friction x0.7 8/8, x1.5 6/8, width 3.0 vs 1.2 mm, extent 60 vs 60 mm).
Free-hand replay overlap 0.86 mm (< 1 mm); Franka arm demonstration overlap 0.98 mm (< 1 mm), 32/32 steady at 3 mm; sunk --arm 0.9 mm fine.
Camera check of 2026-12-23: room camera 20540549 was 5.1 degrees / 88 mm off when table and things were clicked. The scene stands about 2.4 cm off against the arm; pot and lid keep
their distances. This sim is no proof of how close the replay is to the video. To be rebuilt with better cameras. The same holds for the scene silver_lid_off_x made from it.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.1585
POT_H = .066
POT_XY = (.696, .176)
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.002, full=True, points=.005)))

scene = dict(
    title='Remove the silver lid from the silver pot and put it on the table',
    task='silver_lid_off',
    exposure=.5,
    arm=HAND,
    objects=[
        dict(name='pot', model='silver_pot', at=[*POT_XY, TOP + .0002], yaw=-58., **loose('metal', .14)),
        dict(name='lid', model='steel_silver_lid', at=[*POT_XY, TOP + POT_H + .0004], yaw=45., **loose('metal', .055)),
        dict(name='mug', model='ceramic_red_mug', at=[1.07, .025, TOP + .0002], yaw=120., **loose('glaze', .24)),
        dict(name='shaker', model='small_shaker', at=[.815, -.095, TOP + .0002], **loose('plastic', .08)),
        dict(name='tomato', model='cafe_tomato', at=[.925, -.265, TOP + .0002], **loose('plastic', .045)),
        # Fixed background props on the table (away from the hand path)
        dict(name='meas_cup', model='meas_cup', at=[.678, -.044, TOP], yaw=140.),
        dict(name='bowl_front', model='cafe_red_bowl', at=[.650, -.188, TOP]),
        dict(name='bowl_back', model='cafe_red_bowl', at=[.930, -.118, TOP]),
        dict(name='cloth', model='cafe_cloth', at=[.475, .045, TOP], yaw=192.),
        dict(name='box_bg', model='brown_box', at=[1.11, -.25, TOP], yaw=-25.),
        dict(name='table', model='cafe_table', at=[.700, -.080, TOP]),
        dict(name='stand', model='cafe_stand', at=[0, 0, 0]),
        dict(name='room', model='cafe_room', at=[0, 0, 0]),
    ],
    views=views('silver_lid_off'),
)


def success(r):
    lid = r.points('lid')
    pot = r.points('pot')
    lid_c = lid.mean(0)
    pot_c = pot.mean(0)
    apart = float(np.hypot(*(lid_c[:2] - pot_c[:2])))
    hand = float(np.linalg.norm(lid - r.frame('hand')[1], axis=1).min())
    return dict(
        put_down=r.falls('lid') < 1.,
        lid_on_table=-.005 < float(lid[:, 2].min()) - TOP < .010 and not 12 <= r.tilt('lid') <= 135,
        off_pot=apart > .075,
        pot_upright=r.tilt('pot') < 30 and -.004 < float(pot[:, 2].min()) - TOP < .006,
        pot_on_table=np.hypot(*(pot_c[:2] - np.array([.700, -.080]))) < .42,
        hand_clear=hand > .05,
        still=max(r.speed('lid'), r.speed('pot')) < .03,
        apart_mm=1e3 * apart,
        lid_z_mm=1e3 * (float(lid[:, 2].min()) - TOP),
    )

# things.py: silver_pot -> small silver pot (k)
# things.py: steel_silver_lid -> silver pot lid (k)
# things.py: ceramic_red_mug -> red mug (k)
# things.py: small_shaker -> grey shaker (k)
# things.py: cafe_tomato -> toy tomato (k)
