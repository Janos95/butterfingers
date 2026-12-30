"""Source: https://hd-epic.github.io/ (dataset) | 541.5–543.6 s | Licence: CC BY-NC 4.0

Hang the hand grater on the free S hook at the right end of the rail.
Recording: HD-EPIC (CC BY-NC 4.0, NON-COMMERCIAL), P01-20240202-161948, 541.5 to 543.6 s: the grater comes in the right hand, held by its handle below the hole; the hole goes over the tip of the hook, the hand lets go.

Sizes: the grater is a Microplane paddle grater in its guard, 330 mm long and 78 wide (the maker's), and everything else on it and in its plane is read against that from the film, to about 8 %: handle 34 mm wide,
hole 10 x 17 mm, rail 17 mm thick, S hooks of 2.8 mm wire and 6 cm height, 69 mm from the free hook to that of the gloves, shelf 7.5 cm above the rail, tiles 200 x 100 mm. Height of the rail over the counter 50 cm.
The lower loop is 14.8 mm wide inside for a handle end of 12.2 mm; tip in hole: 3.6 mm of room to each side, about 2.5 mm up and down, and all of it lies behind the handle while the hand works. The hook only hangs
on the rail and gives way when it is pushed.
Guesses: thickness of the handle, shape of the hooks' ends, weights (grater 190 g, hook 7 g, gloves 160 g), friction, how far the rail stands from the wall (15 cm), what the boiler measures.
STAND-IN: the two oven gloves are one stiff piece with their hook (it swings on the rail); in reality they are soft cloth. Tongs, bag and spatulas further left are left out.

THE PATH IS OURS.
"""
import numpy as np

from engine.materials import loose

Z = .50                                                  # the rail over the counter
LOW, LOOP, WIRE = .0400, .0088, .0014                    # as in models/table_frame_and_fittings.py
HOLE = [.030, -.260, Z-.130]                             # where the hole is at the start

scene = dict(
    title='Hang the grater by the hole at the end of its handle on the free black hook at the right end of the rail, next to the red oven gloves, and let go of it',
    task='grater_on_s_hook', exposure=1.0, floor=-.90, holding=.0340, clearance=3.,
    objects=[
        dict(name='grater', model='grater', at=HOLE, **loose('plastic', .19)),
        dict(name='hook', model='s_hook', at=[0, 0, Z], **loose('metal', .007)),
        dict(name='gloves', model='oven_gloves', at=[-.069, 0, Z], **loose('cloth', .16)),
        dict(name='rail', model='shelf_rail', at=[0, 0, Z]),
        dict(name='room', model=('round_table_room', dict(high=.90, half=2.4)), at=[0, -2.147, 0]),
    ],
    views=[dict(eye=(.25, -.80, .75), target=(0, -.05, .42), fov=45), dict(eye=(-.6, -.6, .55), target=(0, -.05, .42), fov=45)],
)


def success(r):
    w = r.points('hook', 'grater')                       # the wire, seen from the handle: which of it is inside the hole
    inside = (np.abs(w[:, 0]) < .0062) & (np.abs(w[:, 2]) < .0098) & (np.abs(w[:, 1]) < .0050)
    a = np.array([[0, 0, -LOW-LOOP]])@r.frame('hook')[0].T+r.frame('hook')[1]
    on_rail = abs(r.frame('hook')[1][2]-Z) < .004 and np.hypot(*(r.frame('hook')[1][1:]-[0, Z])) < .006
    return dict(on_the_hook=int(inside.sum()) >= 8 and abs(r.frame('grater')[1][2]-a[0, 2]) < .015, hook_on_rail=bool(on_rail), swings_gently=r.speed('grater') < .35,
                released=np.linalg.norm(r.points('grater', 'hand'), axis=1).min() > .03, points_in_hole=float(inside.sum()))
