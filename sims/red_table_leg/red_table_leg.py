"""Source: https://huggingface.co/datasets/RekaAI/RekaDaily-10k-raw/blob/main/data/egocentric_household_tasks_imu/shard-00790.tar | 168–242 s | Licence: Apache-2.0

Reka AI, RekaDaily-10k-raw b6270be4-1cce-4601-83de-34c4b1a213a0.
The end bore takes a barrel nut. A stud screws in from the diagonal flat.
Turn the assembly over and feed the stud through the steel corner strap.
Estimated from fingers: 48 mm square leg, 420 mm long, M8 by 50 stud,
12 by 22 cross dowel. Bore depths, clearance, masses and bracket size estimated.
The bench replaces the floor. The leg starts upright, the nut stands on
the bench and the stud rests across a spare leg for access by the jaws.
Only the working corner of the stationary tabletop has a steel strap.
The task ends at insertion, before fastening on the far side.
The side bore is estimated at 8.9 mm. At 10 mm the nut shifted too far
when inverted. The saved calls finish approaching the leg before closing
the jaws (the automatic conversion closed 17.3 mm early).
"""
import numpy as np
from engine.materials import loose
from tools.run import path

scene = dict(
    title='Insert the silver barrel nut into the top of the standing red leg, slot along the side hole. Screw the stud through that hole into the nut. Turn the leg over and slide the stud through the metal corner bracket, leaving the leg standing on the upturned tabletop.',
    task='red_table_leg', exposure=.65, metric_contacts=True, start_over='path first',
    objects=[
        dict(name='leg', model='red_leg', at=[0, .12, .0001], **loose('lacquer', .48)),
        dict(name='barrel', model='red_cross_dowel', at=[-.16, .08, .0111], quat=[-1, 0, 0, 1],
             **loose('metal', .015), thread_mu=.15),
        dict(name='stud', model=('metric_stud', dict(d=.008, pitch=.00125, length=.05)),
             at=[.11, -.071, .0522], quat=[-1, 0, 0, 1], **loose('metal', .016), thread_mu=.15),
        dict(name='spare', model='red_leg', at=[-.21, -.028, .0241], quat=[.270598, .653281, .270598, .653281], **loose('lacquer', .48)),
        dict(name='corner', model='red_corner', at=[.125, .20, 0]),
        dict(name='table', model='table', at=[0, .10, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.51, -.59, .65), target=(.04, .14, .20), fov=42),
           dict(eye=(-.16, -.12, .56), target=(0, .12, .397), fov=26)],
)


def success(r):
    L, l = r.frame('leg')
    B, b = r.frame('barrel')
    S, s = r.frame('stud')
    p = L.T @ (b-l)
    tip = s+.05*S[:, 2]
    q = B.T @ (tip-b)
    end = l+.42*L[:, 2]
    return dict(seated=np.linalg.norm(p-[0, .006, .398]) < .001,
                threaded=np.linalg.norm(q[:2]) < .0006 and abs(B[:, 2]@S[:, 2]) > .999 and abs(q[2]) < .0025,
                through=np.linalg.norm((s-[.125, .221, .039])[[0, 2]]) < .0017 and s[1] > .221 and tip[1] < .219,
                standing=L[2, 2] < -.999 and abs(end[2]-.017) < .0015,
                free=r.released('leg') and r.speed('leg') < .02)


def demo():
    I = np.eye(3)
    H = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

    def turn(degrees):
        a = np.radians(degrees)
        c, s = np.cos(a), np.sin(a)
        return H @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    x, z = -.0003, .398
    g = .0055
    keys = [
        (6.75, (.015, -.065, .49), I, .03),
        (7.5, (.11, -.10, .14), H, .03),
        (7.8, (.11, -.065, .052), H, .03),
        (8.1, (.11, -.065, .052), H, .03),
        (8.45, (.11, -.065, .052), H, g),
        (8.7, (.11, -.065, .052), H, g),
        (10.3, (.11, -.065, z), H, g),
        (11.1, (x, .032, z), H, g),
        (11.7, (x, .065, z), H, g),
        (12.2, (x, .079, z), H, g),
        (12.5, (x, .07965, z), H, g),
    ]
    # Advance one pitch per turn, resetting the wrist after each 240 degrees.
    for i in range(1, 5):
        keys.append((12.5+i*.3, (x, .07965+i*.00125/6, z), turn(i*60), g))
    for _ in range(2):
        a, (_, y, _), R, _ = keys[-1]
        keys.extend([(a+.16, (x, y, z), R, g), (a+.41, (x, y, z), R, .0096)])
        for i in range(5):
            keys.append((a+.56+i*.25, (x, y, z), turn(240-i*60), .0096))
        keys.extend([(a+1.72, (x, y, z), H, .0096), (a+1.97, (x, y, z), H, g)])
        for i in range(5):
            keys.append((a+2.13+i*.25, (x, y+i*.00125/6, z), turn(i*60), g))
    a, p, R, _ = keys[-1]
    keys.extend([(a+.2, p, R, g), (a+.45, p, R, .03), (a+.6, p, R, .03),
                 (a+1.1, (x, -.006, z), R, .03),
                 (a+1.55, (x, -.006, z), turn(120), .03)])

    # Grasp two parallel faces near the centre of mass and invert the leg.
    def side(yaw, roll):
        a = np.radians(yaw)
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ turn(roll)

    R = side(-45, 0)
    mid = np.array([0, .12, .210])
    a = keys[-1][0]
    keys.extend([
        (a+.6, (0, -.015, .38), H, .035),
        (a+1.4, mid+.11*R[:, 2], R, .069),
        (a+2.2, mid, R, .069),
        (a+2.6, mid, R, .046),
        (a+2.9, mid, R, .046),
        (a+3.5, (0, .12, .31), R, .046),
    ])
    for i in range(1, 13):
        u = i/12
        keys.append((a+3.5+u*3, (.125*u, .12+.02*u, .31),
                     side(-45-90*u, -180*u), .046))
    R = side(-135, 180)
    keys.extend([
        (a+7.4, (.125, .14, .2273), R, .046),
        (a+8.5, (.125, .20, .2273), R, .046),
        (a+8.8, (.125, .20, .2273), R, .046),
        (a+9.1, (.125, .20, .2273), R, .07),
        (a+11.4, np.array([.125, .20, .2273])+.11*R[:, 2], R, .07),
    ])
    return path([
        (0, (-.16, .08, .14), I, .03),
        (.7, (-.16, .08, .016), I, .03),
        (1., (-.16, .08, .016), I, .0095),
        (1.3, (-.16, .08, .016), I, .0095),
        (3.2, (-.16, .08, .475), I, .0095),
        (4., (0, .126, .475), I, .0095),
        (4.6, (0, .126, .438), I, .0095),
        (5., (0, .126, .430), I, .0095),
        (5.3, (0, .126, .430), I, .0095),
        (5.6, (0, .126, .430), I, .03),
        (6., (0, .126, .48), I, .03),
    ] + keys)
