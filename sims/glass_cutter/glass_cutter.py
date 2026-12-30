"""Source: https://figshare.com/articles/media/An_Open-Source_Low-Cost_Thin-Layer_Chromatography_Plate_Cutter/30614962 | 262–282 s | Licence: CC BY-NC 4.0

"An Open-Source Low-Cost Thin-Layer Chromatography Plate Cutter", supplement film, 262-282 s, figshare 30614962, CC BY-NC 4.0 (non-commercial). A chain for two arms: the slide of a cutter for glass plates.
In the film: both steel rods go through the red carriage, both rod ends at once into the end block that is screwed to the metal plate, the second end block onto the two free ends, the small cutter block into the slot of the carriage.
Sizes: rods 287 mm long (maker), bearings 15 mm outside for 8 mm rods (usual size), everything else from the picture straight from above against the rod.
Guessed: weights, height of rods and blocks, holes 15.5 mm deep, play .2 mm (carriage) and .3 mm (end blocks) all round, 1.5 to 1.8 mm chamfers.
Changed: the bearings (hammered in before) are plain steel bores; the two screws under the second block are left out, the rods hold it; the rods lie in two low strips so that they do not roll; the cutter block stands upright at the start and has no turning wheel; plate lies with its long side from left to right.
What is hidden: the holes of the blocks look at each other, along the rods; how deep a rod is in a block; the second block needs both ends at once, and a rod that was drawn back or stands askew keeps it out; without the carriage on the rods the whole thing has to be taken apart again."""
import numpy as np

T = .0002
AXIS, HALF, LONG, INNER, DEEP = .020, .021, .287, .1285, .0155     # as in models/glass_cutter.py
P0 = np.array([0, .07, .004+T])                                   # the plate
START = dict(carriage=(-.215, -.125, 70), rod1=(.03, -.105, 0), rod2=(.03, -.145, 0), end=(.265, -.035, 20), cutter=(.25, .165, 15))
AT = dict(plate=dict(at=P0.tolist()), **{n: dict(at=[x, y, (.011 if 'rod' in n else 0)+T], yaw=a) for n, (x, y, a) in START.items()})
MASS = dict(plate=1.3, rod1=.113, rod2=.113, carriage=.14, end=.07, cutter=.018)
scene = dict(
    title='Build the slide on the metal plate: both steel rods run through the red carriage and sit all the way in the holes of both grey blocks, the loose grey block stands flat on the plate, the small red block stands in the slot of the carriage, and both hands have let go',
    task='glass_cutter', hands=2, head=[0, -.62, .72], exposure=.8, metric_contacts=True,
    objects=[*[dict(name=n, model='glass_cutting_head' if n == 'cutter' else 'glass_cutter_'+('rod' if 'rod' in n else n), mass=MASS[n], friction=dict(plate=.7, end=.35).get(n, .2), roll=.0005, **AT[n]) for n in MASS],
             dict(name='table', model='glass_cutter_table', at=[0, 0, 0]),
             dict(name='rest', model='glass_cutter_rest', at=[.03, -.125, 0]),
             dict(name='room', model=('loft', dict(x0=-2.2, x1=2.4, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.60])],
    views=[dict(eye=(0, -.62, .55), target=(.01, .015, .01), fov=46), dict(eye=(.62, -.42, .42), target=(.03, .02, .01), fov=42)])


def success(r):
    P, p = r.frame('plate')
    out, num = {}, {}
    E, e = r.frame('end')
    d, q = P.T @ (e-p), P.T @ E
    out['end_place'] = bool(abs(d[2]) < .001 and abs(d[1]) < .002 and abs(d[0]-INNER) < .003 and q[0, 0] > .9995 and q[2, 2] > .9995)
    num.update({f'end_{a}_mm': 1e3*float(x) for a, x in zip('xyz', d-[INNER, 0, 0])})
    C, c = r.frame('carriage')
    k, w = P.T @ (c-p), P.T @ C
    out['carriage'] = bool(abs(w[0, 0]) > .999 and abs(k[2]+w[2, 2]*.013-AXIS) < .0012 and abs(k[1]) < .0015 and abs(k[0]) < INNER)
    sides = []
    for n in ('rod1', 'rod2'):
        R, o = r.frame(n)
        a, b = sorted((P.T @ (o+s*LONG/2*R[:, 0]-p) for s in (-1, 1)), key=lambda x: x[0])
        side = np.sign(a[1])
        off = max(float(np.hypot(x[1]-side*HALF, x[2]-AXIS)) for x in (a, b))
        left, right = -INNER-float(a[0]), float(b[0])-float(d[0])
        num[n+'_left_mm'], num[n+'_right_mm'], num[n+'_off_mm'] = 1e3*left, 1e3*right, 1e3*off
        out[n] = left > .012 and right > .012 and off < .0012
        sides.append(side)
    M, m = r.frame('cutter')
    u, v = C.T @ (m-c), C.T @ M
    low = float((P.T @ (m-p))[2])-(0 if M[2, 2] > 0 else .040)
    out['cutter'] = bool(abs(v[2, 2]) > .99 and abs(u[0]) < .003 and abs(u[1]) < .003 and -.001 < low < .0075)
    num.update(carriage_x_mm=1e3*float(k[0]), carriage_y_mm=1e3*float(k[1]), carriage_z_mm=1e3*float(k[2]+w[2, 2]*.013-AXIS), cutter_x_mm=1e3*float(u[0]), cutter_y_mm=1e3*float(u[1]), cutter_low_mm=1e3*low)
    parts = list(MASS)
    return dict(**out, two_sides=sides[0]*sides[1] < 0, still=max(r.speed(n) for n in parts) < .02,
                released=min(r.distance(h, n) for h in ('hand', 'hand2') for n in parts) > .02, **num)
