"""Source: https://rh20t.github.io/ (dataset) | 0.1–57.3 s | Licence: CC BY-SA 4.0

RH20T cfg1 episode 3709 task 120 scene 2, .1–57.3 s CC BY-SA 4.0.
E27 selected by proportions (~half globe diameter). TIS 4 Part 1 fig A.3
cap and holder midrange dimensions. Socket and bar clamp move together on table.
Estimated clamp mass, friction and preload. Button on 2 N/mm spring.
The cap sits crooked on the first thread at reset (4.6 degrees; the film
appears steeper, but starts at 10 degrees and up toppled without support).
Our Franka path straightens the bulb and uses repeated clockwise strokes.
Closed round thread surfaces with the matching E27 arc contact solver.
"""
import numpy as np
from engine.threads import seat

scene = dict(
    title='Screw the bulb into the clamped socket until it sits upright and fully seated.',
    task='RH20T_3709', exposure=.62, metric_contacts=True,
    objects=[dict(name='bulb', model='screw_lamp', at=[0, 0, .042145],
                  quat=[0, .0401318, 0, .9991944], mass=.046, friction=.3, thread_mu=.18, roll=1e-9, **seat(.014, 2e5)),
             dict(name='holder', model='clamped_socket', at=[0, 0, 0], mass=.68, friction=.5),
             dict(name='bench', model='ivory_workbench', at=[0, 0, 0])],
    views=[dict(eye=(.24, -.31, .325), target=(.015, 0, .06), fov=42),
           dict(eye=(-.13, -.35, .13), target=(.016, 0, .064), fov=38)])


def success(r):
    pos = r.local(r.track('bulb')[-1], 'holder')
    gap = pos[2]-.024
    return dict(seated=abs(gap) < .00035, centred=np.hypot(*pos[:2]) < .0004,
                pressed=r.angle('holder/pad') > .0006,
                upright=r.tilt('bulb') < 1.5, still=r.speed('bulb') < .02,
                above_seat_mm=gap*1000)
