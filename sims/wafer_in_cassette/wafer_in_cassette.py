"""Source: https://www.youtube.com/watch?v=GOnVmfyR_Ig | 90–98.4 s | Licence: CC BY

A silicon wafer is put into the first slot of its cassette with wafer tweezers.

From the film "Wafer Handling" of nano@stanford, YouTube GOnVmfyR_Ig, 90-98.4 s (Creative Commons Attribution). Seen there: a 100 mm wafer with one flat, hanging from tweezers with green plastic tips
(12.5 mm wide, 18 mm long) that hold it 9 mm deep at its upper left rim; a white cassette whose end with a crossbar looks to the front, the other end closed with a round dip; the wafer goes into the slot behind the crossbar,
flat down, and in the end stands about level with the cassette's top.
Sizes that the film does not give are those of the trade: wafer .525 mm thick with a 32.5 mm flat; cassette 142.2 x 116 x 110 mm for 25 wafers, slots 4.76 mm apart, the first 13.97 mm from the end, their floor 1.6 mm wide (Miraial's
list for 100 mm). Guessed: the teeth's length (4.6 mm) and slant, the walls' slope at the bottom, the length of the tweezers (132 mm), weights (wafer computed: 9.6 g; tweezers 18 g; cassette .25 kg), friction.
What is hard: the disc is a line when seen along its plane, both of its rims must meet the same one of 25 equal white slots (crosswise by one slot is 2.7 degrees), the tweezers' tips are 5 cm from the jaws and the wrist camera sees
neither the tips nor the wafer.
STAND-INS: the legs of the tweezers do not bend; one turns about a hinge at the closed end (spring 1.15 N m per radian), and its lower part gives way sideways by .5 N per mm, as two bending strips of spring steel of about
.9 mm would: so the tips press with 4 to 5 N at most, however hard the jaws close. The cassette stands on the bench; in the film the other hand holds it, tilted.
The path is ours. Passes when both rims stand in the first slot, the wafer all the way down, upright and still, the tweezers away from it (they may be put down or dropped), the cassette standing.
"""
import numpy as np

from engine.materials import MU, loose

PITCH, FIRST, LENGTH = .00476, .01397, .1422             # as in models/pressure_cooker.py
SLOT = -LENGTH/2+FIRST                                   # the first slot, in the cassette
SEAT = .0544                                             # the wafer's middle above the bench when it stands in its slot
YAW = -18.                                               # how the cassette stands
# How things rest in the closed hand, as the engine finds them: the spring at its stop, the lower leg pushed aside. Begun anywhere else, they jump into this within .2 s and no player can start.
WAFER = dict(at=[-.175691, -.057090, .124961], quat=[-.020406, .050680, .109388, .992497])
TWEEZERS = dict(at=[-.217131, -.068103, .220902], quat=[-.115187, -.175790, .769829, .602655])
SPRING, BEND = -.0700, .009249

scene = dict(
    title='Use the tweezers to seat the silicon wafer upright all the way down in the first slot of the white cassette, next to the crossbar. Move the tweezers clear of the wafer.',
    task='yt_GOnVmfyR_Ig_90', exposure=1.7, holding=.0023, clearance=1., physics=dict(iterations=16),          # with the usual 4 the wafer begins to shake between the tips by itself after some seconds, and falls when lifted
    objects=[
        dict(name='wafer', model='wafer', **WAFER, **loose('glass', .0096)),
        dict(name='tweezers', model='green_tweezers', **TWEEZERS, mass=.010, friction=.5, joints={'spring': dict(q0=SPRING, mass=.005, friction=0., damping=.002, stiffness=1.15, rest=.075, mu=.5), 'bend': dict(q0=BEND, mass=.003, friction=0., damping=2., stiffness=500., rest=0., mu=.5)}),
        dict(name='cassette', model='wafer_cassette', at=[0, 0, .0001], yaw=YAW, **loose('plastic', .25)),
        dict(name='bench', model='dark_bench', at=[0, 0, 0]),
        dict(name='room', model=('shell', dict(half=(1.8, 1.8), floor=-.90, high=1.5, back=.70, rgb=(.66, .66, .65))), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.10, -.42, .28), target=(-.03, -.02, .08), fov=46), dict(eye=(.02, -.26, .20), target=(-.01, -.05, .08), fov=44)],
)


def success(r):
    R, t = r.frame('wafer')
    Q, q = r.frame('cassette')
    p, n = Q.T @ (t-q), Q.T @ R[:, 1]                    # the wafer's middle and its axis, seen from the cassette
    edge = max(abs(p[1]-SLOT+s*.045*n[0]/n[1]) for s in (-1, 1))         # how far its left and right rim are from the middle of the first slot
    off = np.linalg.norm(r.points('tweezers')-t, axis=1).min()
    return dict(in_first_slot=edge < .0015, all_the_way_down=abs(p[2]-SEAT) < .0015 and abs(p[0]) < .003, upright=abs(n[2]) < .10, still=r.speed('wafer') < .02, cassette_stands=r.tilt('cassette') < 2,
                tweezers_away=off > .055, edge_mm=1e3*edge, high_mm=1e3*(p[2]-SEAT), across_mm=1e3*p[0], lean=n[2])
