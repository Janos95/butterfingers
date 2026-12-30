"""Source: https://archive.org/details/ReassemblingTheEngine | 12:48–15:56 | Licence: PUBLIC DOMAIN

Timing gears of a small aircraft engine: camshaft gear on by its marks, gear case cover over seven studs, cap into the cover's opening.

Recording: "Reassembling the Engine", training film of the US Office of Education, 1945 (archive.org ReassemblingTheEngine, Public Domain Mark 1.0), 12:48 to 15:56:
the big gear is shown with its timing mark, put on the camshaft, turned until mark and holes agree, screwed down; then gasket, cover over the studs, nuts, later the part in the cover's opening.

What makes it hard: the camshaft stands one tooth off at the start. A gear lowered onto the dowel where that stands meshes and sits just as deep, one tooth late.
It has to be turned with the dowel already in its hole and the teeth still above the small gear (a window of 5 mm), or the shafts before. The marks can still be seen through the cover's round opening, not any more with the cap in it.
Dowel and bore have .55 mm of play a side, the studs' holes .7 mm, the cap .6 mm, the teeth .35 mm.

STAND-INs: the engine stands with its front up, in the film it looks sideways; sizes are estimates from the hands in the film; form and place of the marks are ours (one tooth of the big gear, two of the small one),
the film is too coarse to show them; the dowel holds the gear, no screws and wire; gasket and nuts left out; cover plainer than the real one, with a rib to hold it by; the cap stands for the part that closes the opening later.
At reset, doing nothing fails; the path (34 s) passes, also with 10 s rests at every pause, 60 s with the dowel just in and 60 s turned, 25 mm aside on the way, .4 and .8 mm aside at every part; the same path without
the turn fails on the marks alone. Gear pressed on beside the dowel or half a tooth off: it stays up, leaning on the small gear, with ordinary and with ten times finer steps alike. No contact lost. The path is ours; the player's outside camera is placed by hand.
"""
import numpy as np

from engine.materials import hinge, loose

ENGINE, FACE = (.47, -.03, 0.), .120                      # the engine's front on the bench, height of the face of its gear case
CAM, CRANK, TOOTH = -.042, .042, 360/56                  # the two shafts along x, one tooth of the camshaft gear in degrees
GEAR, COVER, CAP = [.335, .215], [.585, .225], [.665, -.10]
SEAT = FACE+.0020                                        # the camshaft's flange, on which the gear's hub comes to lie

scene = dict(
    task='timing_gears',
    title='Close the front of the engine. In the end the big gear sits all the way down on the camshaft, its marked tooth in the gap between the two marked teeth of the small gear, the grey cover lies flat on the gear case over all seven studs, and the black cap sits flat in the round opening of the cover',
    holding=.003, physics=dict(fixed_steps=1),
    objects=[
        dict(name='engine', model='engine_front', at=[*ENGINE], joints=dict(crank=hinge(1.5, .03, friction=.30, damping=.02, q0=0.), cam=hinge(1.2, .03, friction=.20, damping=.02, q0=np.radians(TOOTH)))),
        dict(name='gear', model='cam_gear', at=[*GEAR, .0002], yaw=-35., **loose('metal', .62)),
        dict(name='cover', model='gear_cover', at=[*COVER, .0002], yaw=8., **loose('metal', .85)),
        dict(name='cap', model='gear_cap', at=[*CAP, .0072], **loose('plastic', .06)),
        dict(name='table', model='key_table', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.47, -.56, .56), target=(.48, .05, .07), fov=45)],
)


def success(r):
    E = np.array(ENGINE)
    def seat(name, x, z):
        R, p = r.frame(name); q = p-E-(x, 0, z)
        return R, bool(np.hypot(*q[:2]) < .0015 and abs(q[2]) < .0010 and R[2, 2] > .9998)
    G, down = seat('gear', CAM, SEAT); C, over = seat('cover', 0, FACE); _, cap = seat('cap', CRANK, FACE+.042)
    yaw = np.degrees(np.arctan2(G[1, 0], G[0, 0])); late = (yaw+r.angle('engine/crank')/2+90) % 180-90      # the small gear turns twice for one turn of the big one
    return dict(gear_down=down, marks_meet=bool(abs(late) < TOOTH/3), cover_down=over and bool(C[0, 0] > .999), cap_down=cap,
                let_go=bool(min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ('gear', 'cover', 'cap')) > .010), still=bool(max(r.speed(n) for n in ('gear', 'cover', 'cap')) < .01), off_deg=late)
