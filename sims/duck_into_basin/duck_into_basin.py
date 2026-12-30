"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-16/Sun_Jul_16_17%3A50%3A10_2023/recordings/MP4/23404442.mp4 | 0–4.88 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the yellow rubber duck from the counter and put it in the sink. Recording: DROID IRIS+226b9f35+2023-07-16-17h-50m-10s (21 s, a person teleoperates a Franka, CC-BY 4.0).

The bathroom of granite_mixer_turn, 20 minutes later. The hand comes down over the duck on the counter's front edge, closes at 10.1 s round its head, from behind and in front (the real one gives to 5 mm), carries it 24 cm over the
oval basin, lowers it 13 cm and opens at 17.6 s.
Measured in one fit of all three cameras (corrected by up to 5 degrees): the duck by its outline in three pictures and its head (1 to 5 px; how it is turned by the wrist pictures), the basin's rim (1 to 5 px, the size of window_sink_vanity's fits), the counter's edges, which
stand 6.5 degrees out of the arm's square. The duck moved 11 mm so that the head lies between the jaws. Cup, jar, bottles, brush, cartons, towel by one click in one or two pictures (two agree to 1 cm).
Our duck is stiff: its head has two flat sides 26 mm apart from the start, and its beak sits 1 cm too low. Guesses: weights, the basin's depth and its drain in the middle (of window_sink_vanity; the real one is 12 cm nearer to the tap), the things' looks. Left out: dental things on a white dish, a second floss box, a plastic bag, the mirror's other side.
ready --physics: DOUBTFUL, width: jaws 25.9 mm apart, recorded 19.5 (the soft duck gives in the video, ours does not).
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = .0095                                              # the stone
MID, YAW = np.array([.5734, .1206]), 6.5                 # the basin's middle; the counter is turned
n = np.array([np.cos(np.radians(YAW)), np.sin(np.radians(YAW))])
ON = TOP+.0003

scene = dict(
    title='Pick up the yellow rubber duck and put it in the sink', task='duck_into_basin', exposure=.55,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0260, full=True, points=.005))),
    objects=[
        dict(name='duck', model='yellow_duck', at=[.3910, -.0480, ON], yaw=57., **loose('rubber', .045)),
        dict(name='soap', model='soap_pump', at=[.766, .268, ON], **loose('plastic', .26)),
        dict(name='rinse', model=('foam_can', dict(r=.043, height=.248, body=(.07, .36, .46), cap=(.04, .04, .05), top=.054)), at=[.711, .345, ON], **loose('plastic', .55)),
        dict(name='cup', model=('low_cup', dict(r=.040, foot=.036, height=.102, rgb=(.21, .70, .32))), at=[.5615, -.1200, ON], **loose('plastic', .12)),
        dict(name='tube', model='cream_tube', at=[.592, -.292, ON], yaw=-70, **loose('plastic', .09)),
        dict(name='floss', model='flat_floss_box', at=[.616, -.184, ON], yaw=20, **loose('plastic', .035)),
        dict(name='things', model='bath_things', at=[0, 0, TOP]),
        dict(name='sink', model='play_vanity', at=[*(MID+.286*n).round(4).tolist(), TOP], yaw=180+YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.850)), at=[0, 0, 0]),
    ],
    views=views('duck_into_basin'),
)


def success(r):
    p = r.points('duck')
    d = (p[:, :2]-MID)@np.array([n, [-n[1], n[0]]]).T/[.170, .198]
    hand = np.linalg.norm(p-r.frame('hand')[1], axis=1).min()
    others = max(np.linalg.norm((t := r.track(k))[-1, :3]-t[0, :3]) for k in ('soap', 'rinse', 'cup', 'tube', 'floss'))
    return dict(in_sink=np.hypot(*d.T).max() < 1. and p[:, 2].min() < TOP-.100, put_down=r.falls('duck') < 1.5, still=r.speed('duck') < .03, others_stay=others < .06, hand_clear=hand > .03,
                off_mm=1e3*np.hypot(*(p.mean(0)[:2]-MID)), low_mm=1e3*(p[:, 2].min()-TOP), fall=r.falls('duck'), others_mm=1e3*others, hand_mm=1e3*hand)
