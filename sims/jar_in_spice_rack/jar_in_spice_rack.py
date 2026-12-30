"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-11/Thu_Jan_11_14%3A59%3A59_2024/recordings/MP4/28451778.mp4 | 0–3.35 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the spice jar from the blue ironing board and put it into the upper level of the spice rack. Recording: DROID TRI+52ca9b6a+2024-01-11-14h-59m-59s (14.1 s, a person teleoperates a Franka, CC-BY 4.0).

On a dark-blue cloth-covered ironing board in a bright bedroom, the arm grasps a 45 mm-cap spice jar standing beside a two-tier chrome spice rack (4.7 s, jaws 46 mm),
lifts it ~21 cm over the upper guard ring (5.5 to 9.5 s), inserts it vertically into the empty upper-tier slot (10.0 to 11.5 s), releases cleanly, and retracts high by 14.1 s.
Measured in calibrated room cameras (refit.json, 1-1 px) and verified via camera overlays against room1, room2, and wrist views.
Guesses: jar mass (0.16 kg) and plastic-cap friction from engine/materials.py, background bedroom furniture, clear glass drawn solid.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = .031                                               # blue ironing board top surface z
RACK = (.378, .218)                                      # two-tier spice rack center on ironing board
FLOOR = .1445                                            # upper tier floor height above board
JAR = (.281, .036)                                       # picked spice jar standing on ironing board

scene = dict(
    title='Put the green spice jar into the upper level of the spice rack',
    task='jar_in_spice_rack',
    exposure=.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.046, full=True, points=.005))),
    objects=[
        dict(name='board', model='dark_ironing_board', at=[.35, .14, TOP], yaw=115.),
        dict(name='rack', model=('chrome_spice_rack', dict(first=10., jars=(10, 55, 100, 145, 190, 235, 325), spin=False)), at=[*RACK, TOP + .0003]),
        dict(name='jar', model=('spice_rack_jar', dict(height=.104)), at=[*JAR, TOP + .0003], **loose('plastic', .18)),
        dict(name='jar_side', model=('spice_rack_jar', dict(height=.104, dark=True)), at=[.265, .105, TOP + .0003], **loose('plastic', .18)),
        dict(name='room', model='spice_bedroom', at=[.35, .14, TOP], yaw=115.),
        dict(name='stand', model=('robot_stand', dict(ground=TOP - .80)), at=[0, 0, 0]),
    ],
    views=views('jar_in_spice_rack'),
)


def success(r):
    p = r.points('jar')
    c = r.frame('jar')[1]
    return dict(
        put_down=r.falls('jar') < 1.,
        in_rack=np.linalg.norm(c[:2] - np.array(RACK)) < .098 and -.005 < p[:, 2].min() - (TOP + FLOOR) < .012,
        released=np.linalg.norm(p - r.frame('hand')[1], axis=1).min() > .02,
        still=r.speed('jar') < .03,
        side_stays=r.tilt('jar_side') < 30,
        err_mm=1e3 * np.linalg.norm(c[:2] - np.array(RACK)),
    )
