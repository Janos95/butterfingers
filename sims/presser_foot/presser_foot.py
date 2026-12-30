"""Source: https://www.youtube.com/watch?v=TGM-99i1lNs | 75–92 s | Licence: CC BY

YouTube TGM-99i1lNs, 75-92 s (CC BY). A metal presser foot is laid under the raised holder of a sewing machine, then the lever behind the needle is let down and the holder snaps onto the pin of the foot.
Measured in the close-ups at 84-90 s on the foot (19 x 35 mm, common size): holder's ankle 7.5 mm wide, about 1 mm of play between cheek and ear, pin 4.3 mm up, head 65 mm above the plate. Guessed: groove 2.2 mm for the pin of 2 mm, spring of the holder 20-30 N, of the catch 5 N, lift 6.5 mm,
lever (never seen: here it points back, turns about the left-right axis). In the film the foot comes from the hand; here it lies on the bed beside the plate.
The hand works from behind the machine, the person from the front. The machine is fixed and simplified (no thread, no needle threader, the lever's housing open at the back).
Checks: Franka 3 of 3 and with six rests of 10 s; still fails; 25 mm off fails 5 of 5; the foot 2 to 3 mm too far back is not caught, though the holder then stands down on it and it looks right; no lost contacts; 1.5 times real time."""
import numpy as np

from engine.materials import loose

# as in models/sewing_machine.py: plate above the table, pin above the sole, groove (y, z)
BED, PIN_H, PIN_Y, SEAT = .085, .0043, .007, .0116
AT = [0, 0, BED+.0001]
scene = dict(
    title='Put the loose metal presser foot under the raised holder of the sewing machine, toes towards the front, then push the lever behind the needle down so that the holder snaps onto the pin of the foot, and let go',
    task='presser_foot', exposure=1.15,
    objects=[dict(name='foot', model='presser_foot', at=[.085, .035, BED-.0005], yaw=20, **loose('metal', .016)),
             dict(name='machine', model='sewing_machine', at=AT, joints=dict(bar=dict(mass=.12, friction=.5, damping=80., mu=.2, stiffness=1500., rest=-.02), latch=dict(mass=.004, friction=.1, damping=2., mu=.2, stiffness=2500., rest=-.002))),
             dict(name='lifter', model='presser_lifter', at=AT, joints=dict(lever=dict(mass=.03, friction=.02, damping=.002, mu=.2))),
             dict(name='table', model='sewing_table', at=[.08, .05, 0]),
             dict(name='studio', model='sewing_studio', at=[.08, .05, 0]),
             dict(name='room', model=('loft', dict(x0=-2.2, x1=2.4, y0=-2.6, y1=1.6, floor='planks', back='white', left='white')), at=[0, 0, -.74])],
    views=[dict(eye=(-.20, -.30, .24), target=(.01, .01, .10), fov=42), dict(eye=(.10, .42, .34), target=(.02, .02, .11), fov=45)])


def success(r):
    R, p = r.frame('machine/bar')
    F, f = r.frame('foot')
    d = R.T @ (f+F @ [0, 0, PIN_H]-p)-[0, PIN_Y, SEAT]    # the pin's middle, seen from the groove
    return dict(pin_in_groove=abs(d[0]) < .0013 and np.hypot(d[1], d[2]) < .0004, catch_closed=r.angle('machine/latch') < .0004,
                holder_down=r.angle('lifter/lever') > 60, straight=abs(F[0, 0]) > .97 and F[1, 1] > .97,
                still=r.speed('foot') < .01, released=r.distance('hand', 'foot') > .03,
                dx_mm=1e3*d[0], dy_mm=1e3*d[1], dz_mm=1e3*d[2])
