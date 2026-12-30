"""Source: https://holoassist.github.io/ (dataset) | 19.5–26.5 s | Licence: CDLA-Permissive-2.0

Put the clear water tank back behind the capsule machine. HoloAssist z128-aug-10-22-nespresso, 19.5 to 26.5 s and again 31 to 38 s (CDLA-Permissive-2.0); shapes also from R101-2Aug-Nespresso.

The tank's nozzle (r 4.4 mm, tapered) has to go into a seal ring (r 5.2 mm, mouth 6.2 mm) behind the machine, under the tank's own floor, while the tank passes over a tongue that sticks out below. From above
and from the hand the ring is behind the machine or under the tank. More than about 2 mm aside the tank stands 7 mm too high and leans by 1 to 2.5 degrees, which looks nearly right.
Measured: machine 110 x 323 x 232 mm (another film of the same type); tank 98 x 72 x 222 mm by its size beside the machine. The path is ours: straight down, with 1.5 mm of correction.
Guesses: play of nozzle and ring, the shape of tongue and tank floor (seen through the clear wall only), weights (tank .19, lid .03, machine 2.8 kg).
Stand-ins: no water in the tank; the ring is stiff, not rubber; the cord is fixed.
"""
import numpy as np

from engine.materials import loose

SEAL, FLOOR, LONG, RIM = (138., 0., 18.), 25., 14., 222.      # as in models/coffee_and_tools.py, mm
MACHINE, YAW = (.02, .13), 90.
SEAT = (MACHINE[0], MACHINE[1]+SEAL[0]*.001)             # the seal, on the counter
START, TURN = (-.28, .12, .10), 125.                     # the tank in the hand at the start

scene = dict(
    title='Stand the clear water tank level on the counter behind the coffee machine, flat side against the machine and nozzle seated in the red ring. Leave the machine in place and draw the gripper back.',
    task='tank_behind_machine', exposure=1.3, holding=.0058,
    objects=[
        dict(name='tank', model='clear_tank', at=[*START], yaw=TURN, **loose('plastic', .19), joints={'lid': dict(mass=.03, friction=.02, damping=.0005, mu=.25, angle=177)}),
        dict(name='machine', model='black_machine', at=[*MACHINE, 0], yaw=YAW, **loose('rubber', 2.8)),
        dict(name='pack', model='coffee_pack', at=[-.150, .030, 0], yaw=-28, **loose('paper', .10)),
        dict(name='counter', model='steel_counter', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.45, -.55, .60), target=(-.05, .16, .10), fov=52), dict(eye=(.55, .30, .45), target=(.02, .22, .10), fov=45)],
)


def success(r):
    x, y, z = r.local(r.track('tank')[-1][:3], 'machine')    # the tank's origin lies on the counter under its nozzle
    off = np.hypot(x-SEAL[0]*.001, y)
    a, b = r.track('machine')[0][:3], r.track('machine')[-1][:3]
    return dict(down=abs(z) < .0015, over_the_seal=off < .003, level=r.tilt('tank') < 1., machine_stays=np.linalg.norm(a-b) < .03 and r.tilt('machine') < 2, still=r.speed('tank') < .03,
                released=np.linalg.norm(r.points('tank')-r.frame('hand')[1], axis=1).min() > .03, high_mm=1e3*z, off_mm=1e3*off, tilt=r.tilt('tank'))
