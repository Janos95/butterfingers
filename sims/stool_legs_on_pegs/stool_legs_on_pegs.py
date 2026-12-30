"""Source: https://holoassist.github.io/ (dataset) | 101–143 s | Licence: CDLA-Permissive-2.0

Set the crossed legs of a small stool onto its upside-down seat, all four pegs of the seat in the holes of the leg tubes. HoloAssist z022-june-21-22-marius_assemble, 101 to 143 s (CDLA-Permissive-2.0).

IKEA MARIUS: seat 320 mm, feet 45 cm high (known), all else read from the pictures against the seat: tube 20 mm, pegs 7.2 mm thick (+-.7) and 120 mm from the middle (+-3), collars 41 mm and 85 mm out, small holes through the
top of the tubes 5.4 mm. The pegs' height (11 mm, +-2) from one slanted view. Never seen, so guessed: the tubes' lower holes, 9 mm (.9 mm of play all round), weights (seat .25, each tube .53 kg), friction of the bolt.
Start as at 101 s: one tube is turned by 8.7, the other by 6.5 degrees from the pegs, middle 3 mm off; the tubes lie on the collars of the finger holes, beside the pegs. No tables' clutter.
THE PATH IS OURS: the film shows two hands. Jaws in two opposite corners of the cross beside the bolt, light squeeze (the tubes are scissors), up 17 mm, turn, down, let go: legs .9 mm from the pegs' middle, .7 mm above the floor.
Checked (engine of 27 Dec, 22:00): .5 mm off 4 of 4 pass, 1 mm 3 of 4, 2 mm 2 of 4, 3 mm 0 of 4; nothing, always open, fist and 25 mm beside the goal fail; 0 of 32 random tries near the goal; passes with rests of 10 s; overflow 0.
"""
import numpy as np

from engine.materials import loose

PEG_AT, FLOOR = .120, .0035
A, B, OFF = 8.7, 6.8, (.0015, -.0025)                     # degrees that each tube is turned from the pegs; where the bolt is, from the seat's middle
TURN = 45.                                               # how the seat lies on the table

scene = dict(
    title='The white stool seat lies upside down. Set the crossed stool legs onto it so that all four small pegs of the seat sit in the holes of the leg tubes and the tubes lie down on the seat, then let go',
    task='stool_legs_on_pegs', exposure=.7, clearance=.9,
    objects=[
        dict(name='seat', model='small_stool_seat', at=[0, 0, .0001], yaw=TURN, **loose('plastic', .25)),
        dict(name='legs', model='stool_legs', at=[*OFF, FLOOR+.0052], yaw=TURN+A, **loose('lacquer', .53),
             joints=dict(second=dict(mass=.53, friction=.30, damping=.02, mu=.45, angle=B-A))),
        dict(name='table', model='stool_assembly_table', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.7, floor='planks', back='white', left='white')), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(.80, .0, .72), target=(0, 0, .12), fov=50), dict(eye=(.1, -.55, .60), target=(0, 0, .02), fov=45)],
)


def success(r):
    far, high = [], []
    for name, turn in (('legs', 0), ('legs/second', 90)):
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        R, t = r.frame(name)
        for k in (-1, 1):
            p = r.local(R @ np.array([k*PEG_AT*c, k*PEG_AT*s, 0])+t, 'seat')          # the middle of a tube's lower hole, seen from the seat
            far.append(min(np.hypot(*(p[:2]-q)) for q in PEG_AT*np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])))
            high.append(p[2]-FLOOR)
    return dict(on_the_pegs=max(far) < .0025, all_the_way_down=-.002 < min(high) and max(high) < .0025, seat_lies=r.tilt('seat') < 2 and abs(r.frame('seat')[1][2]) < .004, still=r.speed('legs') < .03,
                released=np.linalg.norm(r.points('legs', 'hand'), axis=1).min() > .02 and np.linalg.norm(r.points('legs/second', 'hand'), axis=1).min() > .02, far_mm=1e3*max(far), high_mm=1e3*max(high))
