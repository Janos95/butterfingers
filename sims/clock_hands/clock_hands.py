"""Source: https://www.youtube.com/watch?v=Sl5q-Pz-1Tk | 104–136 s | Licence: CC BY

Press the three hands of a wall clock onto the shafts in the middle of the dial, one over the other. built for hardness; not measured finely.

Film: youtube Sl5q-Pz-1Tk (CC BY), 104 to 136 s: on a finished resin clock that lies on the table the hour hand is pushed onto the wide tube, then the minute hand onto the narrow one, then the second hand onto the pin; at the end they point to XI, I and XII.
Measured in pictures of 1080 lines with the dial taken for 300 mm: nut 9.6, hub 8.7, hour hand 88, minute hand 126, second hand 84 mm from hole to tip. Shafts of a common quartz clockwork: 5.0, 3.1 and just under 1 mm.
THE PATH IS OURS, with the Franka. In the film the hands lie on one another beside the clock, here side by side. Before that the person screws the nut on: it is on already.
Guesses: heights of the shafts and hubs (3 mm each), the force of the fit, weights. Stand-ins: the narrow hole of a hand is a hole with .06 mm of play and small pads on springs in its wall (4 N each), the blades do not bend, the clock is fixed on the table, its shafts do not turn.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import MU, loose

TOP, NUT, STEP = .0200, .0030, .0032                     # as CLOCK in models/shaver_and_clock.py
CLOCK = np.array([.500, -.060])
SEATS = [TOP+NUT, TOP+NUT+STEP, TOP+NUT+2*STEP]          # where the under sides of the three hubs end
AIM = [11, 1, 12]                                        # the numeral each one points to
LIE = 125.
HANDS = [('hour', .505, .148, .00435, .0025, .088), ('minute', .470, .124, .0039, .0025, .126), ('second', .538, .171, .0025, .0024, .084)]     # where the hub stands, its radius, under side of the blade, length


def lying(x, y, r, z, tip):
    """A hand on the table: it stands on the front edge of its hub and on its tip."""
    a = np.arctan2(z, tip-r); b = np.radians(LIE)
    c, s = np.cos(b), np.sin(b)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return np.array([x, y, r*np.sin(a)+.00005]), R, a


def spring(n, k=8000., mass=.0001):                      # n newton when the shaft has pushed the pad .1 mm back
    return dict(mass=mass, stiffness=k, rest=-(n/k-.0001), damping=1.5, friction=0., mu=.25)


scene = dict(
    title='Mount the three golden hands on the clock that lies on the table, in this order: the hour hand (the shorter of the two broad ones) on the wide tube in the middle of the dial, pointing to XI; over it the minute hand (the long broad one) on the narrow tube, pointing to I; on top the thin second hand on the pin, pointing to XII. Press each one straight down as far as it goes, so that all three are level and none touches another. Then move the hand away',
    task='clock_hands', exposure=.45, clearance=0., physics=dict(iterations=12),      # light things in jaws that shut hard need more rounds
    objects=[
        *[dict(name=n, model=f'clock_{n}_hand', at=lying(x, y, r, z, tip)[0].tolist(), quat=mat_quat(lying(x, y, r, z, tip)[1]).tolist(), **loose('metal', m),
               joints={f'pad_{i}': spring(f) for i in range(k)}) for (n, x, y, r, z, tip), m, k, f in zip(HANDS, (.0025, .0030, .0010), (3, 3, 1), (4., 4., 1.5))],
        dict(name='clock', model='clock_dial', at=[*CLOCK.tolist(), 0], yaw=90, mu=.25),
        dict(name='desk', model='shaver_desk', at=[.12, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=2.2, y0=-2.2, y1=2.0, floor='planks', back='white', left='white')), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(.93, .02, .46), target=(.49, .02, .01), fov=40), dict(eye=(.66, .10, .13), target=(.50, -.055, .028), fov=36)],
)


def success(r):
    out = {}
    for (n, *_), z, h in zip(HANDS, SEATS, AIM):
        R, t = r.frame(n)
        off = (np.degrees(np.arctan2(R[1, 0], R[0, 0]))-(180-30*h)+180) % 360-180
        out[f'{n}_on'] = bool(np.linalg.norm(t[:2]-CLOCK) < .0006 and abs(t[2]-z) < .0005 and R[2, 2] > np.cos(np.radians(1.5)))
        out[f'{n}_points_right'] = bool(abs(off) < 8)
        out[f'{n}_mm_deg'] = [round(1e3*(t[2]-z), 2), round(off, 1)]
    names = [n for n, *_ in HANDS]
    mm = {k: v for k, v in out.items() if k.endswith('mm_deg')}
    ok = {k: v for k, v in out.items() if not k.endswith('mm_deg')}
    return dict(**ok, still=max(r.speed(n) for n in names) < .03, released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in names) > .01, **{k: v[0] for k, v in mm.items()}, **{k.replace('mm_deg', 'deg'): v[1] for k, v in mm.items()})
