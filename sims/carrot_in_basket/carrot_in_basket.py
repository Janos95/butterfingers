"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-30/Thu_Nov_30_16%3A55%3A27_2023/recordings/MP4/23804457.mp4 | 0–4.517 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the orange toy carrot and put it in the woven basket.
Recording: DROID WEIRD+5a211037+2023-11-30-16h-55m-27s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

Room 1 (WEIRD office kitchen): exact same dark-grey quartz counter as `kitchen_drawer_shut` and `strawberry_out`.
A bright orange plastic toy carrot lies flat on the counter in front of a shallow round woven straw basket holding a green bell pepper and a red
toy strawberry. The gripper grasps the thick upper body of the carrot at 9.6 s (recorded held jaw width 40 mm), lifts it ~10 cm, places it cleanly
inside the woven basket, releases at 12.6-13.0 s, and retracts clear through 19.0 s.

Measurements: pre-fitted room cameras (batch F33, 1-1 px, verified via `droid over`). Counter, basket, and carrot aligned via `camera overlays`.
Guesses: carrot mass (0.045 kg), fixed woven basket and background toaster.
Not there: distant small bowls and bottles far from the basket.
"""
import numpy as np

from models.scenes.robot_views import TRI, views
from engine.materials import loose

COUNTER_Z = .094
COUNTER_YAW = 21.0
BASKET_AT = [.808, .385, COUNTER_Z]

scene = dict(
    title='Put the orange toy carrot into the woven basket',
    task='carrot_in_basket',
    exposure=.4,
    arm=dict(hand=('robotiq_hand', dict(grip=.040, full=True, points=.005)), wrist=TRI),
    objects=[
        dict(name='kitchen', model=('dark_kitchen_counter', dict(up_x=.32, up_z=.62, sink_y=.92)), at=[.498, -.207, COUNTER_Z], yaw=COUNTER_YAW),
        dict(name='basket', model='woven_basket', at=BASKET_AT),
        dict(name='carrot', model=('toy_carrot', dict(length=.135, d_max=.044, d_tip=.012)), at=[.622, .378, COUNTER_Z + .001], yaw=33., **loose('plastic', .045)),
        dict(name='pepper', model='toy_pepper', at=[BASKET_AT[0] + .012, BASKET_AT[1] - .016, COUNTER_Z + .007]),
        dict(name='toaster', model='island_toaster', at=[.68, .68, COUNTER_Z], yaw=COUNTER_YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('carrot_in_basket'),
)


def success(r):
    cp = r.points('carrot')
    cc = cp.mean(0)
    return dict(
        in_basket=(np.hypot(cc[0] - BASKET_AT[0], cc[1] - BASKET_AT[1]) < .095) and (COUNTER_Z < cp[:, 2].min() < COUNTER_Z + .065),
        still=r.speed('carrot') < .03,
        hand_clear=np.linalg.norm(cp - r.frame('hand')[1], axis=1).min() > .03,
    )

# things.py: toy_carrot | orange toy carrot | kitchen | body
