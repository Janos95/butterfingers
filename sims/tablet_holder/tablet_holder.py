"""Source: https://huggingface.co/datasets/RekaAI/RekaDaily-10k-raw/blob/main/data/egocentric_household_tasks_imu/shard-00848.tar | 411–419 s | Licence: Apache-2.0

Reka AI, RekaDaily-10k-raw, c4a7ed98-da9d-464a-b9ac-af417b8e3030.mp4.
At 411 s the locking nut is off. It passes over the silver ball at 412–414 s,
then the cradle snaps on at 417–419 s. End before tightening. The stand is
held stationary and points up here so one hand can do both operations.
The two loose pieces begin on the table instead of in the person's hands.
From finger width assume a 22 mm ball, 40 mm nut and 64 x 140 mm holder.
Estimated mass, thread form, stem length and hidden socket profile. Model the
flex of each tongue as a sprung radial slide, with about 3 N per mm.
"""
import numpy as np

from engine.materials import loose
from tools.run import path

NUT, PLATE, POST = (-.108, -.042), (.110, -.042), (0., .075)
BALL = np.array([*POST, .136])

scene = dict(
    title='Slip the black nut over the silver ball, wide threaded opening up. Then press the tablet holder onto the ball until its socket snaps in. Let go of both parts. Leave the nut loose on the stem.',
    task='tablet_holder',
    objects=[
        dict(name='nut', model='swivel_nut', at=[*NUT, .0001], **loose('plastic', .011)),
        dict(name='holder', model='tablet_cradle', at=[*PLATE, .0081], **loose('plastic', .115),
             joints={f'petal{i}': dict(mass=.002, friction=.04, mu=.18, damping=3., stiffness=3000., rest=0.) for i in range(4)}),
        dict(name='stand', model='tablet_boom', at=[*POST, 0]),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.34, -.47, .32), target=(0, .04, .076), fov=38),
           dict(eye=(-.38, -.23, .38), target=(0, .03, .072), fov=45)],
)


def demo():
    keys = []

    def go(t, xy, z, gap):
        keys.append((t, (*xy, z), np.eye(3), gap))

    go(0, NUT, .18, .065)
    go(.9, NUT, .010, .059)
    go(1.3, NUT, .010, .034)
    go(1.6, NUT, .010, .034)
    go(2.6, NUT, .190, .034)
    go(3.6, POST, .190, .034)
    go(4.4, POST, .125, .034)
    go(4.7, POST, .125, .034)
    go(5., POST, .125, .059)
    go(5.7, POST, .210, .065)
    go(6.6, PLATE, .175, .080)
    go(7.6, PLATE, .030, .080)
    go(8., PLATE, .030, .057)
    go(8.3, PLATE, .030, .057)
    go(9.6, PLATE, .220, .057)
    go(10.6, POST, .220, .057)
    go(11.2, POST, .180, .057)
    go(12., POST, .157, .057)
    go(12.4, POST, .157, .057)
    go(12.8, POST, .157, .080)
    go(13.6, POST, .27, .080)
    go(14.2, POST, .27, .080)
    return path(keys)


def success(r):
    R, p = r.frame('nut')
    axis = R.T @ (BALL-p)
    offset = np.linalg.norm(r.frame('holder')[1]-BALL)
    return dict(on_stem=np.linalg.norm(axis[:2]) < .009 and .024 < axis[2] < .050 and R[2, 2] > .9,
                snapped=offset < .002, steady=r.speed('holder') < .03 and r.speed('nut') < .03,
                released=r.released('nut', 'holder'), socket_error_mm=1000*offset)
