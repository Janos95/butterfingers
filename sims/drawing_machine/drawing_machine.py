"""Source: https://diode.zone/videos/watch/1d728fa9-2cef-4b77-b519-67d791ee7576 | 549–673 s | Licence: CC BY 3.0 DE

chain, two arms. Put a small drawing machine together: turning disc, wheel under the deck, crank wheel on the motor, slotted arm over two pins. Film: BitBastelei, diode.zone 1d728fa9-2cef-4b77-b519-67d791ee7576, 549 to 673 s, CC BY 3.0 DE (watched only).

As in the film the disc's shaft goes down through the orange holder and the deck, and the lower wheel is pushed onto its end from below. That push lifts the disc: only when disc and wheel are pressed together do both sit; otherwise the disc drops back
on the holder and the wheel hangs a few mm lower on the shaft, out of sight under the deck, and all later steps can still be done. Then the crank wheel, turned to the flats of the motor's shaft, and the arm: hole over the crank pin, slot over the thin pin at the edge.
Sizes by eye from the film, scale from the yellow toy gear motor (70 x 22.5 x 19 mm, shaft 5.4 with flats 3.7 apart), +- 5 %: disc 125, wheels 36, deck 168 x 110 on legs of 40, arm 165 x 13 x 3. Guesses: shaft 2 mm, .25 mm of air in the holder (a side), .3 mm round the pins, .08 mm at the flats; 4.5 N to push the lower wheel; weights .110, .032, .006, .007, .005 kg.
Workshop from the overhead view. The leaflet and carton art are original, the positions of the fixed spares and tools, workshop cabinets and lighting are inferred.
Hidden: the lower wheel under the deck; its bore while it goes on; the holder's hole under the disc.
STAND-IN: the tight bore of the lower wheel is a tongue on a spring (6.5 N on the shaft); the crank wheel has no press fit; the motor's gear is stiff; pins, battery box and legs are one piece with the deck, both pins upright (in the film the thin one leans); the small sleeve on it is there from the start.
At the start the disc leans on the kit's carton (in the film the person takes it from the table; flat on the table no jaws get under it).
Path: our own, 48 s with both arms: the right hand holds the machine in the air while the left brings the disc, tips it onto its right legs; the left hand holds the wheel under the shaft, the right one lets go and presses the disc down.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Q

from engine.materials import loose, MU

DECK, HOLDER, AXIS, SHAFT, PIN = (.040, .043), .051, -.054, .028, (.083, .010)      # as in library/drawing_machine.py, metres in the deck's frame
SEAT, TOP, HALF, CRANK, SLOT = .0625, .0695, .0037, .014, (.044, .088)
DISC, CARTON, WHEEL, CRANKED, ARM = -.270, .120, np.array([-.230, -.110]), np.array([.105, -.175]), np.array([.225, .060])     # x of the disc and front of the carton on which it leans; the loose parts
LEAN = 14.                                                                          # the disc leans on the carton by so much
a = np.radians(LEAN)
grip = dict(mass=.002, stiffness=3000., rest=-.0020, damping=4., friction=0., mu=.35)     # 6.5 N on the shaft, so about 4.5 N to push it through
scene = dict(
    title='Put the drawing machine together: the round disc sits on the orange holder with its thin shaft down through the deck, the plain yellow wheel is pushed onto that shaft from below so far that the disc has no play up or down, the yellow wheel with the pin sits all the way down on the motor, and the wooden arm lies on it, its hole over that pin and its slot over the thin pin at the edge', task='drawing_machine', hands=2, exposure=1.35, physics=dict(iterations=16),     # with fewer steps the 5 g arm rattles in the jaws and jumps out while the hand turns
    objects=[
        dict(name='machine', model='plot_deck', at=[0, 0, .0002], **loose('wood', .110)),
        dict(name='disc', model='plot_disc', at=[DISC, CARTON-.0625*np.sin(a)-.0100*np.cos(a)-.0002, .0625*np.cos(a)+.0100*np.sin(a)+.0002], quat=Q.from_euler('x', -90-LEAN, degrees=True).as_quat().tolist(), **loose('wood', .032)),
        dict(name='wheel', model='plot_wheel', at=[*WHEEL, HALF+.0002], yaw=20, **loose('plastic', .006), joints=dict(tongue=grip)),
        dict(name='crank', model='plot_crank', at=[*CRANKED, .0002], yaw=60, **loose('plastic', .007)),
        dict(name='arm', model='plot_arm', at=[*ARM, .0002], yaw=-90, **loose('wood', .005)),
        dict(name='carton', model=('plot_box', dict()), at=[DISC, CARTON-(.0625*2*np.cos(a)-.080)*np.tan(a)+.0003, 0]),
        dict(name='desk', model=('plot_desk', dict()), at=[0, 0, 0]),
        dict(name='room', model='plot_room', at=[0, 0, -.74]),
    ],
    views=[dict(eye=(-.01, -.64, .43), target=(-.025, -.015, .05), fov=45), dict(eye=(-.35, -.45, .12), target=(-.03, 0, .05), fov=45)],
)


def success(r):
    P = {k: r.frame(k) for k in ('machine', 'disc', 'wheel', 'crank', 'arm')}
    M, m = P['machine']
    seen = {k: (M.T @ R, M.T @ (t-m)) for k, (R, t) in P.items()}
    lean = lambda R: np.degrees(np.arccos(min(1., abs(R[2, 2]))))
    (D, d), (W, w), (C, c), (A, h) = (seen[k] for k in ('disc', 'wheel', 'crank', 'arm'))
    play = D.T @ (w-d)
    gap = -(play[2]+HALF)-(HOLDER-DECK[0])                                         # what disc and wheel can still move along the shaft
    q = C @ [0, CRANK, 0]+c                                                       # crank pin where the arm lies
    a, b = A.T @ (np.array([q[0], q[1], TOP])-h), A.T @ (np.array([*PIN, TOP])-h)
    free = min(np.linalg.norm(r.points(k, g), axis=1).min() for k in P for g in ('hand', 'hand2'))
    return dict(disc_on_holder=bool(np.hypot(d[0]-AXIS, d[1]) < .0012 and d[2]-HOLDER < .0012 and D[2, 2] > .998), wheel_on_shaft=bool(np.hypot(*play[:2]) < .0006 and lean(D.T @ W) < 2), no_play=bool(gap < .0007),
                crank_down=bool(np.hypot(c[0]-SHAFT, c[1]) < .0006 and abs(c[2]-SEAT) < .0006 and C[2, 2] > .999), arm_on_pins=bool(np.hypot(*a[:2]) < .0008 and SLOT[0]-.001 < b[0] < SLOT[1]+.001 and abs(b[1]) < .0010 and lean(A) < 3 and abs(h[2]-TOP) < .0015),
                stands=bool(M[2, 2] > .9995 and abs(m[2]) < .001), still=max(r.speed(k) for k in P) < .03, let_go=free > .01,
                play_mm=1e3*gap, disc_mm=1e3*(d[2]-HOLDER), crank_mm=1e3*(c[2]-SEAT), arm_mm=1e3*(h[2]-TOP), hole_mm=1e3*np.hypot(*a[:2]), slot_mm=1e3*b[0], beside_mm=1e3*b[1], arm_deg=lean(A), wheel_mm=1e3*np.hypot(*play[:2]), axis_mm=1e3*np.hypot(d[0]-AXIS, d[1]), shaft_mm=1e3*np.hypot(c[0]-SHAFT, c[1]))
