"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-11/Tue_Jul_11_22%3A09%3A02_2023/recordings/MP4/23404442.mp4 | 0–5.78 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the oil bottle with the blue cap and put it on the white plate. Recording: DROID IRIS+226b9f35+2023-07-11-22h-09m-02s (25 s, a person teleoperates a Franka, CC-BY 4.0).

A granite kitchen counter at night, bottles and jars along the wall. The jaws close on the bottle's blue screw cap from above at 10 s (42 mm; the hand leans 20 degrees), lift it, carry it 49 cm to the right over a towel and a small carton,
set it on the plate at 21 to 23 s and open.
Measured in one fit of all three cameras on eight pictures: cap, foot and plate, 46 edges, 0 to 6 px, half of them under 2 (the room cameras corrected by 1 degree and 1 cm, the wrist camera by 2 degrees).
The closing jaws pull the bottle 2 cm along; when they open, it leans and rocks upright by 3 cm; so the hand waits 1.2 s more at the end. The counter's edges and the things on it by one click each, 1 to 4 cm.
The kitchen is the one of pot_to_front_burner, with the counter as long as measured here. The cap's side is a barrel, 2.6 mm thinner at its ends, because the hand leans when it closes and our pads do not give.
The bottle stands 3.9 mm from its fitted place, within the error and in the middle of the places where the replay ends as in the video: at the fitted one the recorded hand grips the cap at its edge (steady 18 of 32).
ready --physics: DOUBTFUL, start 21/32 with the bottle off by 5 mm and 4 deg (the recorded, leaning grip of the narrow cap has little room).
The Franka's path is our own: its wider hand cannot repeat the leaning grip.
Guessed: weights (bottle 330 g, a quarter full), the inner side of the kitchen. Left out: the small thing on the plate, a pink cloth, a rack at the sink.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

WRIST = [0.03744, -0.07097, 0.13743, 0.01277, 0.98588, 0.16584, -0.01933], 366.8, 0.             # as fitted here: 2 degrees and 3 mm from the one of the other sims of this house
TOP = .0470                                              # the counter
YAW = 7.2                                                # of the kitchen
ON = TOP+.0003
PLATE = .6021, -.2830

scene = dict(
    title='Pick up the oil bottle with the blue cap and put it on the white plate', task='oil_bottle_on_plate', exposure=.8,
    arm=dict(arm(wrist=WRIST), hand=('robotiq_hand', dict(grip=.0410, full=True))),
    objects=[
        dict(name='bottle', model='clear_oil_bottle', at=[.7115, .1952, ON], yaw=60, **loose('plastic', .330)),
        dict(name='plate', model=('bread_plate', dict(r=.1126, height=.0210)), at=[*PLATE, ON], **loose('glaze', .450)),
        dict(name='carton', model='play_juice_carton', at=[.6950, -.1050, ON], yaw=45, **loose('paper', .120)),
        dict(name='things', model='oil_things', at=[.027, .003, TOP]),
        dict(name='kitchen', model='oil_kitchen', at=[.3050, .6780, TOP+.0170], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=round(TOP+.0170-.838, 4))), at=[0, 0, 0]),
    ],
    views=views('oil_bottle_on_plate'),
)


def success(r):
    p, c = r.points('bottle'), r.frame('plate')[1]
    b, hand = r.frame('bottle')[1], np.linalg.norm(p-r.frame('hand')[1], axis=1).min()
    others, off = np.linalg.norm((t := r.track('carton'))[-1, :3]-t[0, :3]), np.hypot(*(b-c)[:2])
    moved = np.hypot(*(c-r.frame('plate', 0)[1])[:2])
    return dict(on_plate=off < .070 and .002 < p[:, 2].min()-c[2] < .016, rests=settled(r, 'bottle'), plate_stays=moved < .06 and abs(c[2]-TOP) < .06, others_stay=others < .06, put_down=r.falls('bottle') < 1.3,
                still=max(r.speed(n) for n in ('bottle', 'plate')) < .03, hand_clear=hand > .03,
                off_mm=1e3*off, low_mm=1e3*(p[:, 2].min()-c[2]), tilt=r.tilt('bottle'), fall=r.falls('bottle'), plate_mm=1e3*moved, others_mm=1e3*others, hand_mm=1e3*hand)
