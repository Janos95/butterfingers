"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-29/Wed_Nov_29_17%3A18%3A49_2023/recordings/MP4/20252535.mp4 | 0–3.9 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pour the crackers from the patterned paper bowl into the white bowl. Recording: DROID TRI+52ca9b6a+2023-11-29-17h-18m-49s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

Note: candidates.json lists the wrong scene description ("white office tables by big windows"); the actual video is Room A (the same white kitchen
counter with grey subway tiles, Keurig coffee maker, K-cup carousel, and glass coffee jar).
The arm takes the recorded joint angles (level counter at z = 0.0725, wall yaw -22.02 deg, counter depth 63.5 cm verified by wireframe overlay on both
room cameras). The gripper pinches the rim of the blue-patterned paper bowl at 5.1 s (measured jaw width 0.7-1.2 mm, rim wall 2.0 mm), lifts and carries it
over the white bowl to its left (6.3-8.5 s), tilts past 90 deg to pour the cracker pieces into the white bowl (9.2-11.6 s), returns the empty paper
bowl upright to the counter (13.7-15.5 s), and opens clear by 16.0 s.

Per D3 (128 contact-pair limit), the ~10 small mixed cracker/nut pieces in the video are represented by 3 rigid rounded cracker nuggets (~24x21x19 mm, >= 15 mm)
so total loose bodies = 5 (two bowls + three pieces).
Measurements: candidate room cameras are pre-fitted (cal 0.86, 0.80). Source bowl rim/base (1.3-2.8 mm), target white bowl rim/base (5.1 mm), and carrot
bowl (4.7 mm) were triangulated in both room views and cross-checked with gripper FK pads at frame 72 (rim contact within 0.5 mm in z) and wireframe overlay.
Guesses: bowl masses (paper bowl 25 g, white bowl 0.25 kg), cracker piece mass (6 g each), background clutter (Keurig, carousel, recycling bin, carrot bowl, jar).
Not there: spoon resting inside the far-left edge of the white bowl, water bottle, cable draped across front of counter.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU

COUNTER_Z = .0725
YAW = -22.02
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
D_WALL = 1.0953                                          # backsplash curb front face along u_in
O = np.array([D_WALL*c, D_WALL*s, COUNTER_Z])            # wall line origin at y_c = 0


def at(x, y, z=0.):
    """Place in counter frame: x into wall (curb at +0.049, front edge at -0.575), y right->left along counter, z above countertop."""
    return [float(O[0]+c*x-s*y), float(O[1]+s*x+c*y), float(COUNTER_Z+z)]


SRC = .630, .138                                         # source blue-patterned paper bowl
DST = .772, .148                                         # target white bowl (left of source in room1)

scene = dict(
    title='Pour the crackers from the patterned bowl into the white bowl',
    task='pour_crackers',
    exposure=.4,
    arm=arm(grip=.002),
    objects=[
        # Extend counter depth to 0.68 m so front edge aligns with real counter edge in 2@5
        dict(name='counter', model=('candy_kitchen_counter', dict(depth=.68)), at=at(-.075, -.75), yaw=YAW),
        dict(name='clutter', model='pour_crackers_clutter', at=at(-.049, 0.), yaw=YAW),
        dict(name='src_bowl', model=('patterned_bowl', dict(r_bot=.045, r_top=.070, h=.044, wall=.0020, beans=False)),
             at=[SRC[0], SRC[1], COUNTER_Z+.0003], mass=.025, friction=MU['paper']),
        dict(name='dst_bowl', model='candy_white_bowl', at=[DST[0], DST[1], COUNTER_Z+.0003], mass=.25, friction=MU['glaze']),
        dict(name='cracker_0', model='cracker_piece', at=[SRC[0]-.015, SRC[1]-.012, COUNTER_Z+.0026], yaw=15., mass=.006, friction=MU['food']),
        dict(name='cracker_1', model=('cracker_piece', dict(rgb=(.56, .38, .18))), at=[SRC[0]+.016, SRC[1]-.008, COUNTER_Z+.0026], yaw=-25., mass=.006, friction=MU['food']),
        dict(name='cracker_2', model=('cracker_piece', dict(rgb=(.74, .56, .30))), at=[SRC[0]+.002, SRC[1]+.018, COUNTER_Z+.0026], yaw=50., mass=.006, friction=MU['food']),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('pour_crackers'),
)


def success(r):
    dst_pts = r.points('dst_bowl')
    src_pts = r.points('src_bowl')
    dt = r.track('dst_bowl')
    hand_p = r.frame('hand')[1]
    in_dst = 0
    for k in ('cracker_0', 'cracker_1', 'cracker_2'):
        p = r.points(k, of='dst_bowl')
        if np.hypot(*p[:, :2].T).max() < .080 and .002 < p[:, 2].min() < .042 and p[:, 2].max() < .070:
            in_dst += 1
    return dict(
        poured=in_dst == 3,
        src_returned=r.tilt('src_bowl') < 10 and -.003 < src_pts[:, 2].min()-COUNTER_Z < .006,
        dst_stays=r.tilt('dst_bowl') < 30 and np.linalg.norm(dt[-1]-dt[0]) < .06 and -.003 < dst_pts[:, 2].min()-COUNTER_Z < .005,
        still=r.speed('src_bowl') < .04 and r.speed('dst_bowl') < .02 and max(r.speed(k) for k in ('cracker_0', 'cracker_1', 'cracker_2')) < .05,
        hand_clear=min(np.linalg.norm(r.points(n)-hand_p, axis=1).min() for n in ('src_bowl', 'dst_bowl')) > .03,
        in_dst_count=in_dst,
    )

# things.py: candy_white_bowl | white bowl | kitchen | rim
# things.py: cracker_piece | cracker | kitchen | body
