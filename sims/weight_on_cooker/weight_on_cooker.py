"""Source: https://hd-epic.github.io/ (dataset) | 986.8–989.5 s | Licence: CC BY-NC 4.0

A home cook seats the loose weight of an Indian pressure cooker on its steam pipe before cooking.

From HD-EPIC, P04-20240415-184003, 986.8-989.5 s (CC BY-NC 4.0, NOT for commercial use). Only sizes and places are taken from the film.
Measured against the 50 cm bamboo board: lid 197 mm across, weight 34 mm across and standing upside down (hole up) on the worktop beside the board, 41 cm from the cooker,
its metal core 20 mm across and 9-10 mm longer than the black cap, the hole in it 9-10 mm, the steam pipe's stem about 6.5 mm with a blue head; the pot stands loose on a wire grid.
Guessed, for the film gives 1 mm at best: stem 7.2 mm, head 8.6 mm, 26 mm long; hole 10 mm wide and 22 mm deep (.7 mm of play a side at the head); .085 kg and 1.25 kg; friction.
What is hard: the weight must be turned over by 180 degrees, so by laying it down and gripping again, and its hole is under the weight and the hand while it goes over the pipe.
The path is ours, not the cook's: hands only in the film, and there the weight is turned in the fingers.
Passes when the pipe is in the hole down to its end, the weight upright and let go, and the cooker still where it was.
"""
import numpy as np

from engine.materials import loose

POT, WEIGHT, RACK = (0., .300), (.400, .185), (.080, .250)
BOARD = .030                                             # the bamboo board's top above the worktop
SEATED = .1534                                           # the weight's lower end above the pot's foot when the pipe's tip meets the end of its hole

scene = dict(
    title='Seat the black weight upright on the steam pipe in the middle of the pressure cooker lid, with the pipe all the way inside the hole in the weight.', task='hdepic_P04-20240415-184003_986', exposure=.5, clearance=.7,
    objects=[
        dict(name='weight', model='black_weight', at=[*WEIGHT, .0391], quat=[1., 0., 0., 0.], **loose('plastic', .085)),
        dict(name='cooker', model='aluminium_cooker', at=[*POT, BOARD+.0251], yaw=-5., **loose('metal', 1.25)),
        dict(name='rack', model='steel_grid', at=[*RACK, BOARD+.0001]),
        dict(name='kitchen', model='pressure_cooker_kitchen', at=[0, 0, 0]),
        dict(name='room', model='shell', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.45, -.45, .65), target=(.12, .25, .10), fov=52), dict(eye=(.30, .02, .40), target=(.02, .29, .20), fov=40)],
)


def success(r):
    R, t = r.frame('weight')
    Q, q = r.frame('cooker')
    x, y, z = (t-q) @ Q
    lean = np.degrees(np.arccos(np.clip(R[:, 2] @ Q[:, 2], -1, 1)))
    return dict(on_the_pipe=np.hypot(x, y) < .004 and abs(z-SEATED) < .0025, upright=lean < 8, cooker_stands=r.tilt('cooker') < 2. and np.linalg.norm(r.track('cooker')[-1][:2]-r.track('cooker')[0][:2]) < .05,
                still=r.speed('weight') < .03, released=np.linalg.norm(r.points('weight')-r.frame('hand')[1], axis=1).min() > .04, off_mm=1e3*np.hypot(x, y), high_mm=1e3*(z-SEATED), lean_deg=lean)
