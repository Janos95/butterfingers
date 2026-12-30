"""Source: https://huggingface.co/datasets/RekaAI/RekaDaily-10k-raw (dataset) | 10–172 s | Licence: Apache-2.0

Fit a knob lock into a door. A chain in ROUGH form.

Recording: RekaAI/RekaDaily-10k-raw, egocentric_household_tasks_imu, shard-00398, 5a452b44-a5a3-4c95-bfb2-b54bbfa1c8f3.mp4, 10 to 172 s (Apache-2.0). The body of the lock goes into the round hole, its hook takes the end of the latch inside the
door; a plate comes over the shaft and the two bolts, a steel cover over the plate, the knob on to the shaft until its catch snaps; then the knob is turned and the latch watched. World: the door's inner face looks towards -y, its free edge is at +x.
What looks right and is not: a body that sits in the hole without holding the latch (turned half round, or the shaft turned while it goes in, which draws the hook back past the latch's cross head): it goes in all the way, plate, cover and knob go on
just as well and hide it, and only the last turn of the knob shows it: the latch stays out. A knob 2 to 3 mm short of its catch looks finished too.
The knob turns the shaft, the shaft is geared to the hook (.9 rad, 10.5 mm), the hook draws the latch by contact alone; springs push all of it back.
Sizes: hole 54, backset 60, door 35, plate 64, cover 72, knob 52 (usual for such locks, and as the film shows them beside each other, +-10 %). GUESSED: everything inside the door (the film cannot show it; made after the way such locks work: a slotted
hook that takes the cross head of the latch), plays of .5 to 1 mm, springs (latch 3 N, knob's catch 3 to 6 N), weights.
STAND-INS: one arm works on one side of the door, so the outer half (cover, knob, two bolts) is already on, and it comes with the bolts; the plate hangs on the bolts and is held by cover and knob, without its two screws; a piece of the door stands on a bench.
"""
import numpy as np

from engine.materials import loose

DOOR = np.array([0., 0., .1505])
Q = [.70710678, 0., 0., .70710678]                        # the door's own z axis points to the person (-y)
yaw = lambda a: [0., 0., float(np.sin(np.radians(a)/2)), float(np.cos(np.radians(a)/2))]
scene = dict(
    title="Fit the lock into the door: its brass body sits all the way in the round hole and its hook holds the end of the latch, the flat brass plate is on the two bolts, the steel cover lies flat on the door over it, and the knob has snapped on to the shaft; turning the knob must pull the latch into the edge of the door",
    task='door_knob_lock', exposure=1.1, floor=-.75,
    objects=[
        dict(name='door', model='orange_lock_door', at=DOOR.tolist(), quat=Q, joints=dict(latch=dict(mass=.040, friction=.2, damping=2., stiffness=250., rest=-.012))),
        dict(name='body', model='lock_body', at=[-.115, -.235, .0347], quat=yaw(-110.), **loose('metal', .20),
             joints=dict(shaft=dict(mass=.045, friction=.002, damping=.001, stiffness=.05, rest=-.6), hook=dict(mass=.020, friction=.05, damping=.5, gear=dict(source='body/shaft', ratio=.0105/.9)))),
        dict(name='plate', model='lock_plate', at=[.000, -.235, .0002], quat=yaw(-35.), **loose('metal', .060)),
        dict(name='cover', model='lock_cover', at=[.110, -.235, .0002], **loose('metal', .050)),
        dict(name='knob', model='lock_knob', at=[.055, -.330, .0002], quat=yaw(40.), **loose('metal', .120), joints=dict(tongue=dict(mass=.002, friction=.1, damping=2., stiffness=1200., rest=-.0025))),
        dict(name='bench', model='brown_lab_bench', at=[0, 0, 0])],
    views=[dict(eye=(-.30, -.52, .36), target=(0, -.12, .10), fov=48), dict(eye=(.36, -.30, .30), target=(.01, -.08, .11), fov=48)],
)


def success(r):
    rd, d = r.frame('door'); f = {n: (rd.T@r.frame(n)[0], rd.T@(r.frame(n)[1]-d)) for n in ('body', 'plate', 'cover', 'knob')}
    (Rb, b), (_, p), (Rc, c), (Rk, k) = (f[n] for n in ('body', 'plate', 'cover', 'knob'))
    head = Rb.T@(np.array([.0101-r.angle('door/latch'), 0, -.0175])-b)             # the latch's cross head as the body sees it
    lip = .0118-r.angle('body/hook')
    return dict(body_in=bool(abs(b[2]) < .0012 and np.hypot(*b[:2]) < .003 and Rb[2, 2] > .996), hooked=bool(lip-.0070 < head[0] < lip and abs(head[1]) < .003 and Rb[0, 0] > .97), plate_flat=bool(abs(p[2]) < .0012 and np.hypot(*p[:2]) < .002),
                cover_flat=bool(abs(c[2]) < .0014 and np.hypot(*c[:2]) < .0030 and Rc[2, 2] > .999), knob_snapped=bool(abs(k[2]-.0140) < .0012 and r.angle('knob/tongue') < .0008 and np.hypot(*k[:2]) < .003), released=r.released('knob', hands=('hand',), clearance=.010),
                still=max(r.speed(n) for n in ('body', 'plate', 'cover', 'knob')) < .01, body_mm=1e3*float(b[2]), plate_mm=1e3*float(p[2]), cover_mm=1e3*float(c[2]), knob_mm=1e3*float(k[2]-.014), head_mm=1e3*float(head[0]))
