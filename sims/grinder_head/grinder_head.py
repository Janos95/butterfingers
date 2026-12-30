"""Source: https://huggingface.co/datasets/KratosWen/IMPACT (dataset) | 0–98 s | Licence: CC BY-NC-SA 4.0

Put the head of an angle grinder together: rotor, small gear, rear ring, bearing plate.

Recording: KIT IMPACT v1.1, ER07AD15_Reassembly_A_004, 0-98 s, head camera and top camera (KratosWen/IMPACT, CC BY-NC-SA 4.0, non-commercial; this task under the same licence): rotor from behind with the bevel gear held inside
the housing, adapter plate on the back, bearing plate on top.
In 55 films of this set people close the bearing plate before the back plate (here the blue ring) is on, and find it up to 188 s later. Takes the place of grinder_bearing_plate and fan_through_pinion (single steps of the same machine).
STAND-INS: the housing is fixed on a rest instead of held in the hand; no nut on the shaft, no screws: every part stays by its seat.
GUESSES: all sizes (hands and part bins in the picture as scale; housing 80 x 94 mm, shaft 8/12 mm, gear 18 mm, crown 44 mm), plays .15 mm (shaft, gear), .3 mm (ring, plate) a side, masses, friction.
"""
import numpy as np

A = 32/1e3                                               # height of the shaft's axis in its tray
HOUSE = np.array([0, .06, .081])


def yaw(d):
    return [0., 0., float(np.sin(np.radians(d)/2)), float(np.cos(np.radians(d)/2))]


def put(x, y, z, d, off):
    """place of a frame whose point (off, 0, 0) shall be at x, y"""
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    return dict(at=[x-c*off, y-s*off, z], quat=yaw(d))


ROTOR, GEAR, RING, PLATE = put(.17, -.11, A, -14, .110), put(-.16, -.10, .0140, -75, .020), put(.27, .10, .0331, 35, .0575), dict(at=[-.27, .05, .0172], quat=yaw(25))
scene = dict(
    title='Put the head of the angle grinder together. At the end the rotor is pushed into the housing until its white fan touches it; the small gear sits on the shaft hard against the shoulder, no gap, its narrow end towards '
          'the tip of the shaft; the blue ring sits flat against the back of the housing; the plate with the spindle lies flat on top with its four holes over those of the housing. Nobody holds anything any more.',
    task='grinder_head', hands=2, head=[0, -.62, .62], exposure=.8, clearance=.15,
    objects=[
        dict(name='rotor', model='grinder_rotor', mass=.230, friction=.25, **{**ROTOR, 'at': [*ROTOR['at'][:2], A+.0002]}),
        dict(name='gear', model='grinder_pinion', mass=.018, friction=.25, **{**GEAR, 'at': [*GEAR['at'][:2], .0160]}),
        dict(name='ring', model='grinder_ring', mass=.045, friction=.25, **RING),
        dict(name='plate', model='grinder_plate', mass=.150, friction=.3, joints=dict(spindle=dict(mass=.160, friction=.008, damping=.001)), **PLATE),
        dict(name='housing', model='grinder_housing', at=HOUSE.tolist()),
        dict(name='tray', model='grinder_trays', **ROTOR),
        dict(name='nest', model='grinder_nest', **GEAR),
        dict(name='table', model='game_desk', at=[0, 0, 0]),
        dict(name='room', model='assembly_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(0, -.62, .60), target=(0, .02, .05), fov=48), dict(eye=(.16, -.26, .30), target=(.02, .06, .06), fov=45)],
)
AXIS = np.array([0, 0, -.0235])


def success(r):
    R, t = r.frame('rotor'); G, g = r.frame('gear')
    turn, home = r.local(np.array([t, t+R[:, 0]]), 'housing')-AXIS
    rotor = abs(turn[0]) < .0008 and np.linalg.norm((home-turn)[1:]) < .02
    d = R.T@(g-t)
    P, p = r.frame('plate'); c = np.array([[x, y, 0.] for x in (-.035, .035) for y in (-.041, .041)]); q = r.local(c@P.T+p, 'housing')
    holes = np.linalg.norm(q[:, None, :2]-c[None, :, :2], axis=-1).min(1).max()
    B, b = r.frame('ring'); back = np.array([[.040, y, z] for y in (-.03, .03) for z in (-.03, .03)]); u = r.local(back@B.T+b, 'housing')
    near = [np.linalg.norm(r.points(n, h), axis=1).min() for n in ('rotor', 'gear', 'ring', 'plate', 'plate/spindle') for h in ('hand', 'hand2')]
    return dict(rotor_in=bool(rotor), gear_on_shoulder=bool(abs(d[0]) < .0008 and np.linalg.norm(d[1:]) < .0006 and R[:, 0]@G[:, 0] > .99), ring_flat=bool(np.abs(u[:, 0]-.040).max() < .0008 and np.linalg.norm(u.mean(0)[1:]-AXIS[1:]) < .001),
                plate_flat=bool(np.abs(q[:, 2]).max() < .0006 and P[2, 2] > .99), holes_in_line=bool(holes < .0012), still=max(r.speed(n) for n in ('rotor', 'gear', 'ring', 'plate')) < .02, let_go=min(near) > .01,
                rotor_mm=1e3*turn[0], gear_mm=1e3*d[0], ring_mm=1e3*np.abs(u[:, 0]-.040).max(), plate_mm=1e3*np.abs(q[:, 2]).max(), holes_mm=1e3*holes)
