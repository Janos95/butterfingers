"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-16/Thu_Nov_16_10%3A38%3A02_2023/recordings/MP4/20252535.mp4 | 0–3.2 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the wooden stirrer out of the paper cup and place it on the counter. Recording: DROID TRI+52ca9b6a+2023-11-16-10h-38m-02s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

Room 2 (reuses Room A candy_kitchen_counter): white quartz kitchen counter with undermount stainless sink, chrome faucets, and grey subway tiles.
A wooden coffee stirrer stands upright inside a paper cup on the counter beside the sink, protruding ~85 mm above the rim.
The gripper approaches the upper stem, pinches the stirrer at 7.0-7.5 s (recorded held jaw width 2.4 mm), lifts it straight out of the paper cup (8.0-9.5 s),
carries it forward to the clear counter area beside the sink, sets it flat on the countertop (11.5-12.0 s), and releases cleanly by 13.0 s.

Measurements: pre-fitted room cameras (refit=True). Counter plane, cup, and stirrer aligned against both room views and wrist pre-grasp frames via `camera overlays`.
Guesses: wooden stirrer mass (0.005 kg), paper cup mass (0.045 kg weighted base), background props (blue bowl, glass jar, wooden organizer rack).
Not there: small cutlery/napkins far to the left on the counter (clear of arm path).
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import TRI, views
from engine.materials import loose

COUNTER_Z = .052
YAW = -32.0
O = np.array([.90, -.36, COUNTER_Z])
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    return [float(O[0]+c*x-s*y), float(O[1]+s*x+c*y), float(COUNTER_Z+z)]


# Stirrer rests at natural lean inside paper cup passing through pinch point [0.6896, -0.4257, 0.2648]
# Cup bottom inside r=0.023 (z=0.058), inner rim r=0.034 (z=0.160) -> natural resting tilt is ~19 deg when bottom is at r=-0.002 or ~22 deg at r=-0.008.
# Placing stirrer along AZ=-55 deg (leaning right in room2) passing through pinch [0.6896, -0.4257, 0.2648]:
AZ = np.radians(-45.0)
TILT_R = np.radians(12.0)
UZ = np.array([np.sin(TILT_R)*np.cos(AZ), np.sin(TILT_R)*np.sin(AZ), np.cos(TILT_R)])
UX = np.array([-np.sin(AZ), np.cos(AZ), 0.])
UY = np.cross(UZ, UX)
STIR_R = np.column_stack([UX, UY, UZ])
# Base of stirrer on cup floor z = COUNTER_Z + 0.007 so shaft at z = 0.2648 passes through pinch [0.6896, -0.4257, 0.2648]
_s_pinch = (0.2648 - (COUNTER_Z + .007)) / UZ[2]
STIR_AT = [float(0.6896 - _s_pinch * UZ[0]), float(-0.4257 - _s_pinch * UZ[1]), float(COUNTER_Z + .007)]
# Cup center placed so shaft at rim z = COUNTER_Z + 0.106 rests just inside inner rim (r = 0.029 along AZ)
_s_rim = (0.106 - .007) / UZ[2]
_rim_xy = np.array(STIR_AT[:2]) + _s_rim * UZ[:2]
CUP_XY = (float(_rim_xy[0] - .029 * np.cos(AZ)), float(_rim_xy[1] - .029 * np.sin(AZ)))

scene = dict(
    title='Take the wooden stirrer out of the paper cup and put it on the counter',
    task='wooden_stirrer_out',
    exposure=.4,
    arm=dict(hand=('robotiq_hand', dict(grip=.0025, full=True)), wrist=TRI),
    objects=[
        dict(name='counter', model=('candy_kitchen_counter', dict(cab_z=.60)), at=at(.0, -.46), yaw=YAW),
        dict(name='cup', model='window_paper_cup', at=[CUP_XY[0], CUP_XY[1], COUNTER_Z+.0003], **loose('paper', .055)),
        dict(name='stirrer', model='stirrer', at=STIR_AT, quat=mat_quat(STIR_R).tolist(), **loose('wood', .006)),
        dict(name='blue_bowl', model='shape_blue_bowl', at=at(-.35, -.02, 0.)),
        dict(name='bg_jar', model='penny_candy_jar', at=at(-.18, .12, 0.), yaw=YAW+15.),
        dict(name='bg_bowl', model='patterned_bowl', at=at(-.38, .35, 0.)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('wooden_stirrer_out'),
)


def success(r):
    sp = r.points('stirrer')
    cp = r.points('cup')
    ct = r.track('cup')
    return dict(
        put_down=r.falls('stirrer') < 1.3,
        out_of_cup=np.linalg.norm(sp[:, :2]-cp[:, :2].mean(0), axis=1).min() > .04,
        on_counter=-.003 < sp[:, 2].min() - COUNTER_Z < .010,
        flat=r.tilt('stirrer') > 75,
        cup_stays=r.tilt('cup') < 30 and np.linalg.norm(ct[-1] - ct[0]) < .06,
        still=r.speed('stirrer') < .03 and r.speed('cup') < .03,
        hand_clear=np.linalg.norm(sp - r.frame('hand')[1], axis=1).min() > .03,
    )

# things.py: stirrer | wooden stirrer | kitchen | stem
# things.py: window_paper_cup | paper cup | kitchen | rim
