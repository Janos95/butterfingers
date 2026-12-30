"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-14/Tue_Nov_14_14%3A54%3A19_2023/recordings/MP4/28451778.mp4 | 0–4.15 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the red wooden block into the wooden shape-sorter cube and move the small wooden crate off the tote onto the desk.
Recording: DROID TRI+52ca9b6a+2023-11-14-14h-54m-19s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

Room 1: long white office desk along a slate-blue wall, leveled with slope (0.042, 0.022).
Two-grasp sequence:
1. Approaches the red wooden block on the desk, grips it at 4.7-5.0 s (recorded held jaw width 31.2 mm), carries it over the open-top birch shape-sorter cube, and drops it inside at 8.4 s.
2. Moves to the small open wooden crate sitting on top of the lidded white storage tote, pinches its front wall at 11.7-12.0 s (recorded held jaw width 5.7 mm), lifts it off the tote, sets it down on the desk near the front edge at 16.5 s, and releases cleanly by 17.5 s.

Measurements: pre-fitted room cameras (refit=True). Desk plane shared with Room 1 (slope 0.042, 0.022). Red block, shape-sorter cube, tote, lid, and wooden crate aligned via `camera overlays` against room1, room2, and wrist grasp frames.
Guesses: red block mass (0.035 kg), wooden crate mass (0.14 kg), shape-sorter cube mass (0.42 kg).
Not there: loose small toys inside the wooden crate and clear tote (clear of jaw grasps).
"""
import numpy as np

from models.scenes.robot_views import TRI, views
from engine.materials import loose

DESK_Z = .0790
DESK_YAW = -6.0
WALL_O = np.array([1.01, 0.0, DESK_Z])
TOTE_H = .102
LID_H = .016

scene = dict(
    title='Put the red block in the wooden cube and move the crate onto the desk',
    task='sorter_toy_crate',
    exposure=.4,
    arm=dict(hand=('robotiq_hand', dict(grip=.0057, full=True, points=.005)), wrist=TRI),
    objects=[
        dict(name='desk', model='white_office_desk', at=[float(WALL_O[0]), float(WALL_O[1]), DESK_Z], yaw=DESK_YAW),
        dict(name='block', model=('red_block', dict(lx=.0315, ly=.0325, h=.038)), at=[.396, .240, DESK_Z+.0003], yaw=20., **loose('wood', .035)),
        dict(name='cube', model='shape_sorter', at=[.635, -.195, DESK_Z+.0003], yaw=-12., **loose('wood', .42)),
        dict(name='tote', model=('clear_tote', dict(lx=.22, ly=.34, h=TOTE_H)), at=[.70, .14, DESK_Z], yaw=-14.),
        dict(name='tote_lid', model=('tote_lid', dict(lx=.235, ly=.355, h=LID_H)), at=[.70, .14, DESK_Z+TOTE_H], yaw=-14.),
        dict(name='crate', model=('wood_crate', dict(lx=.155, ly=.125, h=.064, wall=.0057, dense=True)), at=[.720, .173, DESK_Z+TOTE_H+LID_H+.0005], yaw=-16., **loose('wood', .14)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('sorter_toy_crate'),
)


def success(r):
    bp = r.points('block')
    cp = r.points('cube')
    kp = r.points('crate')
    bc = bp.mean(0)
    cc = cp.mean(0)
    return dict(
        put_down=r.falls('crate') < 1. and r.falls('block') < 1.9,
        block_in_cube=(np.linalg.norm(bc[:2] - cc[:2]) < .065) and (DESK_Z < bc[2] < DESK_Z + .12),
        crate_on_desk=(-.003 < kp[:, 2].min() - DESK_Z < .010) and r.tilt('crate') < 12,
        still=r.speed('block') < .03 and r.speed('crate') < .03,
        hand_clear=np.linalg.norm(kp - r.frame('hand')[1], axis=1).min() > .03,
    )

# things.py: red_block | red wooden block | office | sides
# things.py: wood_crate | small wooden crate | office | wall
