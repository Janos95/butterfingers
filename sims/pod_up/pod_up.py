"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-27/Mon_Nov_27_17%3A23%3A34_2023/recordings/MP4/28451778.mp4 | 0–3.05 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the fallen orange-topped coffee pod upright on the kitchen counter. Recording: DROID TRI+52ca9b6a+2023-11-27-17h-23m-34s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

The arm takes the recorded joint angles (countertop level within 1 mm across 33 cm at z = 0.0525, wall yaw -6.63 deg from two electrical outlets).
The gripper descends over the fallen K-cup coffee pod lying on its side beside a blue-patterned paper bowl, closes on its tapered plastic body at 7.3 s
(measured jaw width 36.7 mm), lifts and rotates it 90 deg upright (8.4-9.5 s), sets it standing on its flat base on the counter beside a second upright
brown-topped coffee pod at 10.0 s, and opens and retreats clear by 11.3 s.

Measurements: candidate room cameras are pre-fitted (cal 0.94, 0.83). Counter height z = 0.0525 from upright pod base (2.5 mm), end pod base (5.1 mm),
and paper plate (0.9 mm); wall plane from two outlets (3.7-4.6 mm); fallen pod start and end poses (0.0-5.7 mm) cross-checked with gripper FK pads at
frame 105 (grip) and frame 143 (release) and wireframe projection onto both room views.
Guesses: pod mass (15 g), bowl+beans mass (0.18 kg), cream spoon mass (12 g), slight sidewall compliance represented by 1.5 mm narrower rigid cup radius
(matching 36.7 mm held jaw width within 2 mm), background props (tangerine, apple, pear, paper plate, inverted cup, jar, grinder), lower cabinets and floor.
Not there: wooden stir stick, fallen paper cup near front edge (clear of path), coffee grinder power cord.
The original wall of the pod had no points between its ends, and the recorded jaws sank 10 mm into it unnoticed. Now it has eight rows, and the hand is the one with
points every 5 mm; size and places are as before.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import MU

COUNTER_Z = .0525
YAW = -6.63
O = np.array([.8099, -.0941, COUNTER_Z])
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """Place in counter frame: x into wall (curb at 0.0, front edge at -0.575), y right->left along counter, z above countertop."""
    return [float(O[0]+c*x-s*y), float(O[1]+s*x+c*y), float(COUNTER_Z+z)]


# Fallen coffee pod lying naturally on its side on the counter (r_bot=17.8mm, rim=24.2mm, h=46mm => axis tilts +8.0 deg up from horizontal)
ALPHA = np.arcsin((.0242-.0178)/.046)
POD_AZ = np.radians(-120.3)                              # direction from narrow base toward wider foil rim
ax_z = np.array([np.cos(ALPHA)*np.cos(POD_AZ), np.cos(ALPHA)*np.sin(POD_AZ), np.sin(ALPHA)])
ax_x = np.cross([0., 0., 1.], ax_z); ax_x /= np.linalg.norm(ax_x)
ax_y = np.cross(ax_z, ax_x)
POD_LIE = np.stack([ax_x, ax_y, ax_z], 1)                # pod local +z along ax_z
POD_BASE = [.538, -.116, COUNTER_Z+.0178*np.cos(ALPHA)+.0003]

scene = dict(
    title='Stand the fallen coffee pod upright',
    task='pod_up',
    exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.037, full=True, points=.005))),
    objects=[
        # Counter shifted so sink_y=(-0.44, 0.016) aligns with the real sink at y_c ~ -0.80, curb at x_c ~ +0.02
        dict(name='counter', model='candy_kitchen_counter', at=at(-.030, -.80), yaw=YAW),
        dict(name='clutter', model='pod_up_clutter', at=at(0, 0), yaw=YAW),
        dict(name='pod', model=('coffee_pod', dict(rings=8)), at=POD_BASE, quat=mat_quat(POD_LIE).tolist(), mass=.015, friction=MU['plastic']),
        dict(name='pod_brown', model=('coffee_pod', dict(top_rgb=(.48, .32, .20))), at=[.646, -.105, COUNTER_Z+.0003], mass=.015, friction=MU['plastic']),
        dict(name='bowl', model='patterned_bowl', at=[.521, -.248, COUNTER_Z+.0003], mass=.18, friction=MU['paper']),
        dict(name='spoon', model='cream_spoon', at=[.437, -.197, COUNTER_Z+.0003], yaw=56., mass=.012, friction=MU['plastic']),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('pod_up'),
)


def success(r):
    p, t = r.points('pod'), r.track('pod')
    pb = r.track('pod_brown')
    return dict(
        upright=r.tilt('pod') < 8,
        on_counter=-.003 < p[:, 2].min()-COUNTER_Z < .005,
        was_lying=r.tilt('pod', 0) > 60,
        put_down=r.falls('pod') < 1., still=r.speed('pod') < .03,
        hand_clear=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
        others_stay=r.tilt('pod_brown') < 30 and np.linalg.norm(pb[-1]-pb[0]) < .06 and r.tilt('bowl') < 30 and np.linalg.norm(r.track('bowl')[-1]-r.track('bowl')[0]) < .06,
        tilt_deg=round(float(r.tilt('pod')), 1),
        moved_mm=round(float(1e3*np.linalg.norm(t[-1][:2]-t[0][:2])), 1),
    )

# things.py: coffee_pod | coffee pod | kitchen | body
# things.py: patterned_bowl | paper bowl | kitchen | rim
# things.py: cream_spoon | plastic spoon | kitchen | handle
