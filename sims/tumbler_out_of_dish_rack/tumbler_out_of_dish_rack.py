"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-14/Thu_Dec_14_04%3A41%3A46_2023/recordings/MP4/23804457.mp4 | 0–5 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Remove the purple tumbler from the dish rack and place it on the kitchen counter.
Recording: DROID WEIRD+f1c42455+2023-12-14-04h-41m-46s (CC-BY 4.0).

The arm starts above the dark grey office kitchen counter with jaws open (85 mm).
It moves over the black wire dish rack, grips the upright 47 mm purple cylindrical tumbler at 11.3 s (recorded gap 47.3 mm),
lifts it straight out of the rack, carries it forward-left onto the dark countertop, releases it at 19.1 s, and pulls upward clear through 21.1 s.

Measured: both calibrated room cameras (23804457 and 28834630, <= 1 px fit on arm) and trajectory grip/release poses set countertop height, counter yaw (-17 deg), dish rack position, and tumbler diameter (47.3 mm).
Physics: all loose bodies use loose() from engine/materials.py (plastic for tumbler, paper for paper towel roll, metal for kettle).
Guesses: masses, tumbler interior.
Not modeled: small white cups inside rack, stray utensils.
DOUBTFUL tumbler_out_of_dish_rack: start 25/32 with the tumbler off by 5 mm and 4 deg (47 mm cylinder near rack corner; video width 47.4 vs 47.3 mm and extent 192 vs 192 mm match cleanly, sibling 04h47m14s passes at 0.85 mm).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import taken

TOP, YAW = -.055, -17.
RACK = (.605, -.255)
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0473, full=True, points=.005)))

scene = dict(
    title='Remove the purple tumbler from the dish rack and put it on the counter',
    task='tumbler_out_of_dish_rack',
    exposure=.55,
    arm=HAND,
    then=dict(seconds=1.5, move=(0, 0, 0)),
    objects=[
        dict(name='tumbler', model='purple_tumbler', at=[.577, -.132, TOP + .0162], **loose('plastic', .22)),
        dict(name='towels', model='wicker_paper_towels', at=[.435, .065, TOP + .0002], **loose('paper', .18)),
        dict(name='kettle', model='wicker_kettle', at=[.580, .440, TOP + .0002], yaw=-30., **loose('metal', .85)),
        dict(name='rack', model=('wicker_dish_rack', dict(with_props=False)), at=[RACK[0], RACK[1], TOP + .0002], yaw=YAW),
        dict(name='counter', model=('wicker_counter', dict(has_faucet_joint=False)), at=[.570, -.760, TOP], yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('tumbler_out_of_dish_rack'),
)


def success(r):
    p = r.points('tumbler')
    pr = r.points('tumbler', 'rack')
    out_of_rack = abs(pr[:, 0].mean()) > .165 or abs(pr[:, 1].mean()) > .215
    return dict(
        put_down=r.falls('tumbler') < 1.3,
        out_of_rack=bool(out_of_rack),
        taken=taken(r, 'tumbler'),                              # not knocked out
        on_counter=-.005 < p[:, 2].min() - TOP < .015,
        still=r.speed('tumbler') < .03,
        released=np.linalg.norm(p - r.frame('hand')[1], axis=1).min() > .03,
        others_stay=all(np.linalg.norm(r.track(n)[-1] - r.track(n)[0]) < .06 and r.tilt(n) < 30 for n in ('towels', 'kettle')),
    )
