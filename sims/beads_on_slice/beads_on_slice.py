"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-24/Tue_Oct_24_14%3A12%3A14_2023/recordings/MP4/20252535.mp4 | 0–6.817 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Two glass beads with the fish slice from the table onto the toaster oven.

Recording: DROID TRI+52ca9b6a+2023-10-24-14h-12m-14s (CC BY 4.0). World: the base of the recorded arm. A Robotiq hand takes the slice at its orange handle (96 = 6.4 s; it lies over the oven's open door), lays the
blade flat on the table, pushes it under the two beads, which the keyboard's edge stops (200 to 230), lifts them and slides them off onto the oven (320). THE PATH IS OURS, by the same steps.

Measured with one room camera (.7 of its outline fits; the other camera's place is not known) and the plane of the table, +-1.5 cm in place, +-10 % in size: oven 36 cm wide, 22 high, door 17 cm deep, 4 to 5 cm above the
table; slice 33 cm long, blade 11.5 x 7.8 cm, handle 10.5 x 2 cm; keyboard 44 cm; beads 20 mm across, 1 and 3 cm before the keyboard's edge.
Guesses: blade 1 mm thick (the least that the engine takes; real ones have .8 to 1), its angle to the handle 33 degrees, beads 10.5 mm high with a flat middle below, weights, friction, the oven's depth.
Left out: the bowl of filter paper, jars and wires behind the keyboard.
"""
import numpy as np

from engine.materials import loose

OVEN, OYAW = np.array([.7525, .184]), -5.5
E, N = np.array([-.903, -.430]), np.array([-.430, .903])  # along the keyboard's edge, and away from it
CORNER = np.array([.627, .024])
b1, b2 = CORNER+.064*E+.0112*N, CORNER+.066*E+.0322*N
kb = CORNER+.2225*E-.0755*N
HIGH, WIDE, DEEP = .222, .360, .250

scene = dict(
    title='Use the orange-handled spatula to lift the two glass beads off the table and slide them onto the top of the white oven, without touching the beads with the gripper', task='beads_on_slice', exposure=.7,
    objects=[
        dict(name='slice', model='steel_fish_slice', at=[.6422, .1994, .0438], quat=[-.0028, -.2361, -.0114, .9717], mass=.115, friction=.4, roll=.0005, dense={'actuator_steel': 7.8, 'actuator_orange': 1.15}),
        dict(name='bead_1', model='glass_bead', at=[*b1.tolist(), .0001], **loose('glass', .0062)),
        dict(name='bead_2', model='glass_bead', at=[*b2.tolist(), .0001], yaw=40, **loose('glass', .0062)),
        dict(name='oven', model='bead_oven', at=[*OVEN.tolist(), 0], yaw=OYAW),
        dict(name='keyboard', model=('keyboard', dict(size=(.445, .150), rake=.008)), at=[*kb.tolist(), .0002], yaw=25.5+180),
        dict(name='room', model='case_wood_table', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.25, .66, .31), target=(.62, .05, .08), fov=60), dict(eye=(.22, -.45, .50), target=(.62, .10, .08), fov=50)],
)


def success(r):
    c, out = {}, {}
    hand = r.track('hand')[::3]
    for b in ('bead_1', 'bead_2'):
        x, y, z = r.local(r.frame(b)[1], 'oven')
        c[f'{b}_on_oven'] = bool(-.002 < x < DEEP and abs(y) < WIDE/2+.002 and HIGH-.004 < z < HIGH+.014)
        c[f'{b}_still'] = bool(r.speed(b) < .03)
        c[f'{b}_not_gripped'] = bool(np.linalg.norm(r.track(b)[::3]-hand, axis=1).min() > .045)      # the middle between the pads: no finger was at the bead
        out[f'{b}_z_mm'] = 1e3*z
    return {**c, **out}
