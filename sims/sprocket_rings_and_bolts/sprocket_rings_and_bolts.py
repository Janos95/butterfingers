"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 52–250 s | Licence: CC BY 4.0

a chain of six steps. Put the two lock rings over the splined shaft into its groove, turn their holes over the threads of the chain wheel, screw both bolts in. Somebody does that on a small motorcycle.

Recording: HomER v2 (toloka/homer-v2, CC BY 4.0), id 744. World: on the floor under the end of the shaft, y into the machine, z up.

Measured by the chain (428, 12.7 mm a link; +-.5 mm): holes 30 apart, ears 11 wide, wheel 49 across, shaft .331 over the tiles (+-20 mm, by the size of the tiles). Guesses: rings 2.0 thick in a groove of 4.2; six splines 17 across,
.38 mm to spare in the opening; holes of the rings 6.6 for bolts M6 x 14; 7 mm of thread in the wheel. So the bolt meets the thread only when both rings stand within about 2 degrees of it, and the front ring hides the back one.
Turned a little in its groove a ring can no longer fall off: that is what the splines are for.
Left out: the shaft's cap, pedal, stand and swing arm's details; the ratchet that tightens the bolts at the end (two turns are asked for here). Wheel, chain and shaft stand still. Weights and friction are guesses.
Stand-ins: none for what is touched; the hall behind the machine is ours.
THE PATH (130 s) IS OURS, found with the Franka: each ring by its edges off the floor, over the splines at 45 degrees and pushed into the groove with both finger ends; the first bolt goes through both rings where they stand, takes them
along to 75 degrees and is started by swinging the hand round it, then turned by four strokes at its head; so also the second, which first lifts the rings' lower holes, hanging .5 mm too low, up to the thread.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

UP, HOLE, TURN = .331, .015, 75.                         # the shaft over the floor; the holes from the shaft; how the line of the holes stands (as in models/gripper_screw_and_meter.py)
RING, GROOVE = .0020, .0042
CENTER = np.array([0, 0, UP])
t = np.radians(TURN)
HOLES = CENTER+np.array([[HOLE*np.cos(t), 0, HOLE*np.sin(t)], [-HOLE*np.cos(t), 0, -HOLE*np.sin(t)]])
IN = [-.70710678, 0, 0, .70710678]                       # local z into the wheel (+y)


def yaw(d):
    c, s = np.cos(np.radians(d)), np.sin(np.radians(d))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def lying(d):                                            # a bolt on a flat of its head and its tip, the tip away from the viewer, turned by d
    a = np.arctan2(.005-.003, .014)
    z = np.array([0, np.cos(a), -np.sin(a)]); x = np.array([1., 0, 0])
    return yaw(d) @ np.stack([x, np.cross(z, x), z], 1)


def bolt(name, x, y, d):
    R = lying(d); return dict(name=name, model='sprocket_bolt', at=[x, y, .00505/np.cos(np.arctan2(.002, .014))], quat=mat_quat(R).tolist(), thread_mu=.15, **loose('metal', .006))


scene = dict(
    title='Lock the chain wheel on its shaft: put both flat metal rings over the splined shaft into its groove in front of the wheel and turn them so that their holes lie over the two threaded holes of the wheel. Then screw each of the two bolts through both rings into the wheel, at least two full turns deep, and let go',
    task='sprocket_rings_and_bolts', exposure=1.1, metric_contacts=True,
    physics=dict(fixed_steps=1, rigid_margin=.0001, substeps=20, searches=10),      # bolts in the rings' holes would else count as a tight fit: ten times finer steps, .015 of real time
    objects=[
        dict(name='ring_1', model='sprocket_ring', at=[.060, -.275, .00105], quat=mat_quat(yaw(12)).tolist(), **loose('metal', .007)),
        dict(name='ring_2', model='sprocket_ring', at=[.122, -.270, .00105], quat=mat_quat(yaw(14)).tolist(), **loose('metal', .007)),
        bolt('bolt_1', .074, -.345, 8.), bolt('bolt_2', .108, -.343, 33.),
        *[dict(name=f'bore_{i}', model=('metric_nut', dict(height=.0069, flats=.0095, play=.00015, sectors=24)), at=(HOLES[i]+[0, .00005, 0]).tolist(), quat=IN, thread_fixed=True) for i in (0, 1)],
        dict(name='drive', model='motorcycle_drive', at=CENTER.tolist()),
        dict(name='floor', model='yellow_floor', at=[0, -.17, 0]),
        dict(name='room', model=('work_hall', dict(back='red_brick', y1=.54)), at=[0, 0, 0])],
    views=[dict(eye=(.16, -.42, .50), target=(.02, -.06, .24), fov=48), dict(eye=(.08, -.16, .39), target=(0, 0, .331), fov=30), dict(eye=(.09, -.56, .22), target=(.09, -.30, 0), fov=35)],
)


def success(r):
    out, holes = {}, []
    for n in ('ring_1', 'ring_2'):
        R, p = r.frame(n); q = p-CENTER
        out[n+'_in_groove'] = np.hypot(q[0], q[2]) < .0012 and -GROOVE+RING/2-.0002 < q[1] < -RING/2+.0002 and abs(R[1, 2]) > .998
    used = []
    for n in ('bolt_1', 'bolt_2'):
        R, p = r.frame(n); tip = p+R @ [0, 0, .014]
        d = [np.hypot(tip[0]-h[0], tip[2]-h[2]) for h in HOLES]; i = int(np.argmin(d)); used.append(i)
        out[n+'_in'] = d[i] < .001 and tip[1] > .0020 and R[1, 2] > .998
        out[n+'_mm'] = 1e3*tip[1]
    return dict(out, two_holes=used[0] != used[1], still=max(r.speed(n) for n in ('ring_1', 'ring_2', 'bolt_1', 'bolt_2')) < .03,
                released=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ('ring_1', 'ring_2', 'bolt_1', 'bolt_2')) > .010)
