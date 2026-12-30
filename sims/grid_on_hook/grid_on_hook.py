"""Source: https://hd-epic.github.io/ (dataset) | 100.5–103.5 s | Licence: CC BY-NC 4.0

Hang the grill grid by its handle on a hook under the shelf, among the kitchen tools. built for hardness; not measured finely.

Film: HD-EPIC P05-20240425-171455 (CC BY-NC 4.0: NON-COMMERCIAL), 100.5 to 103.5 s: a hand takes the round wire grill by its handle from the white pan it lies in, turns to the shelf, and hangs the wire loop at the handle's end
on one of the hooks under it. Six hooks, some 15 to 20 mm apart: a measuring cup, a thin steel tool, a free one, a turner, a free one, a ladle (it hangs from a rail farther right and lower in reality).
Measured by eye in pictures of 1080 lines: the pan is taken for 28 cm, from it the grid 24 cm, handle 15 cm, its double loop 26 mm wide outside; hooks of 3 mm wire, some 3 cm tall. The loop passes a hook's tip with 10 mm to
either side; over the tip the bend is 11 mm wide, the two wires of the loop together 9.6 mm.
Guesses: the width of the hooks' bend and where they point (40 degrees to the left of the viewer), weights (grid .38 kg), height of the shelf (60 cm over the counter), the corner of the room: there the shelf stands on the wall
to the left of the window, here behind the counter. THE PATH IS OURS, with the Franka (the film shows hands only).
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

HOOK = dict(wire=.0015, R=.0070, drop=.0235)             # as in models/shaver_and_clock.py
UNDER, DEG = .600, 140.
PLACES = ((.700, .188), (.713, .170), (.713, .151), (.700, .128), (.714, .114), (.702, .050))             # cup, peeler, free, turner, free, ladle
BEND = UNDER-HOOK['drop']                                # height of the middle of the hooks' bends
TIP = np.array([np.cos(np.radians(DEG)), np.sin(np.radians(DEG)), 0])
PAN, DIRECTION, LEAN = np.array([.450, -.190]), 30., 7.6                  # where the pan stands, where the handle points, how far it leans up on the rim
a, b = np.radians(DIRECTION), np.radians(LEAN)
AXES = np.array([[np.cos(a)*np.cos(b), -np.sin(a), -np.cos(a)*np.sin(b)], [np.sin(a)*np.cos(b), np.cos(a), -np.sin(a)*np.sin(b)], [np.sin(b), 0, np.cos(b)]])
GRID = np.array([*(PAN+.004*AXES[:2, 0]), .0335])
EYE = .0062-.0013                                         # inside radius of the wire eye
hung = lambda k: [*PLACES[k], BEND-HOOK['R']+HOOK['wire']-EYE]


def tilted(k, degrees):
    """Hang the offset bowl below its support, turning about the inside top of the eye."""
    t = np.radians(degrees)
    up = TIP*np.sin(t)+[0, 0, np.cos(t)]
    across = np.array([-TIP[1], TIP[0], 0])
    q = np.column_stack([np.cross(across, up), across, up])
    at = hung(k)+EYE*(np.array([0, 0, 1])-up)
    return dict(at=at.tolist(), quat=mat_quat(q).tolist())


scene = dict(
    title='Take the round wire grill out of the white pan and hang it by the loop at the end of its handle on one of the hooks under the shelf, so that the kitchen tools there stay hanging too. Then move the hand away', task='grid_on_hook', exposure=.6, start_over='path first',
    objects=[
        dict(name='grill', model='wire_grill', at=GRID.tolist(), quat=mat_quat(AXES).tolist(), **loose('metal', .38)),
        dict(name='pan', model='white_pan', at=[*PAN.tolist(), .0001], **loose('glaze', .90)),
        dict(name='cup', model=('grill_tool', dict(kind='cup')), **tilted(0, 6.7), **loose('metal', .06)),
        dict(name='peeler', model=('grill_tool', dict(kind='peeler')), at=hung(1), yaw=DEG, **loose('metal', .05)),
        dict(name='turner', model='grill_tool', at=hung(3), yaw=DEG, **loose('metal', .12)),
        dict(name='ladle', model=('grill_tool', dict(kind='ladle')), **tilted(5, -5.35), **loose('plastic', .09)),
        dict(name='shelf', model='wooden_shelf', at=[0, 0, 0]),
        dict(name='counter', model='grill_counter', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=1.2, y0=-2.2, y1=2.0, floor='planks', back='white', left='white')), at=[0, 0, -.90]),
    ],
    views=[dict(eye=(.15, .75, .75), target=(.62, .10, .42), fov=48), dict(eye=(.45, .40, .66), target=(.70, .16, .56), fov=30)],
)


def success(r):
    p = np.array([[.2664, 0, z] for z in (-.0032, .0032)])                 # the tops of the two wire loops, in the grill's frame
    R, t = r.frame('grill')
    q = p @ R.T+t
    on = []
    for x, y in PLACES:                                  # any hook: the wire lies in the bend, between shank and tip
        d = q-[x, y, BEND]
        u, v = d @ TIP, d @ [-TIP[1], TIP[0], 0]
        on.append(bool(((np.abs(u) < HOOK['R']) & (np.abs(v) < .010) & (d[:, 2] < .003) & (d[:, 2] > -HOOK['R'])).any()))
    low = lambda n: r.points(n)[:, 2].min()
    return dict(on_a_hook=any(on), hangs=low('grill') > .10, hangs_still=r.speed('grill') < .10, tools_still_hang=all(low(n) > .10 for n in ('cup', 'peeler', 'turner', 'ladle')), released=np.linalg.norm(r.points('grill', 'hand'), axis=1).min() > .03,
                hook=on.index(True) if any(on) else -1, high_mm=1e3*low('grill'))
