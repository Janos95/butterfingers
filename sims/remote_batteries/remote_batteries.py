"""Source: https://huggingface.co/datasets/agibot-world/AgiBotWorld2026 (dataset) | 21–53 s | Licence: CC BY-NC-SA 4.0 + Apache-2.0

two AAA batteries into an open remote control, each the right way round. Not counted before it is finished; stand-ins below.

AgiBot World 2026 (Hugging Face, CC BY-NC-SA 4.0), ReinforcementLearning, task 7093, episode_000070, 21 to 53 s: the right arm grips each battery along its length, brings its minus end against the spring, lets go
and presses the other end down with closed jaws. The left arm holds the remote down all the time: here it is fixed to the table in that place. A person lays the batteries ready one after the other; here both lie
there from the start, where they lay in the film's first second. Second source for how the battery goes in: lerobot/aloha_static_battery (Apache-2.0), episode 24.

Sizes: the battery is the scale (AAA, IEC R03: at most 44.5 x 10.5 mm; 44.4 x 10.4 taken). In the pictures the remote is 1.15 batteries wide and about 3 long, the bay lies across its end: 52 x 140 mm, 18 thick
(guess, from the batteries and two walls). Play: .5 mm along the remote, .8 for both.
Spring: Lee Spring LB 024A 01 AAA (catalogue, "Battery Spring Series"): 9.02 mm free, 6.7 N at 4.95 mm, so 1.64 N/mm. The bay is 49.3 mm long: a battery in it presses the spring to 4.9 mm.

Stand-ins: the spring moves only along its axis, it does not lean; the remote does not slide or tip. Prints and marks are drawn, not copied. Friction and weights guessed. The path is ours.

Tried 27 December: the minus end goes in at 25 degrees and pushes the spring back to 4 mm, only then does the plus end come down past its wall; let go before that, the spring lifts it onto the rim and 60 N from above do not press
it in. Put 3 mm beside, it fails to three sides of four. 32 random hands from the start and 32 with one battery in and the other at its slot: none. Half of those that ram the held battery into the one that lies there
press it 5 to 7 mm into the bay's wall, and 2 to 5 of the 32 lose a contact (`overflow`); it went in for none.
"""
import numpy as np

from engine.materials import loose

YAW = 107.                                               # of the remote: its far end leans to the left, the bay is at the near end
SPRING = dict(mass=.002, friction=.05, damping=1., stiffness=1640., rest=0., mu=.3)
SLOTS = {1: (-.06065, -1), 2: (-.04995, 1)}              # along the remote, side of the plus contact: models/tweezers_and_remote.py
SEAT = .0092

scene = dict(
    title='Put both batteries into the open remote control, each the right way round, and press them in until they lie flat', task='remote_batteries', exposure=.5, clearance=.5,
    objects=[
        dict(name='remote', model='battery_remote', at=[0, 0, 0], yaw=YAW, joints={'spring1': SPRING, 'spring2': SPRING}),
        dict(name='battery1', model='battery', at=[.170, .150, .0053], yaw=68, **loose('metal', .0115)),
        dict(name='battery2', model='battery', at=[.300, .110, .0053], yaw=105, **loose('metal', .0115)),
        dict(name='cover', model='remote_battery_cover', at=[.060, .235, .0001], yaw=80, **loose('plastic', .009)),
        dict(name='table', model=('brown_table', dict(y0=-.30, y1=.55)), at=[0, 0, 0]),
        dict(name='room', model=('work_hall', dict(floor='concrete', back='white')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.12, -.36, .36), target=(.05, .0, .0), fov=46), dict(eye=(-.03, -.22, .16), target=(.017, -.053, .01), fov=36)],
)


def seated(r, name):
    """The slot in which a battery lies flat, or None; is its plus end at the plus contact; mm above its seat, degrees askew."""
    (R, t), (Rm, tm) = r.frame(name), r.frame('remote')
    x, y, z = (t-tm) @ Rm
    d = Rm.T @ R[:, 0]
    askew = np.degrees(np.arccos(min(1, abs(d[1]))))
    k = min(SLOTS, key=lambda k: abs(SLOTS[k][0]-x))
    ok = abs(SLOTS[k][0]-x) < .0015 and abs(y) < .0025 and abs(z-SEAT) < .0010 and askew < 3
    return (k if ok else None), d[1]*SLOTS[k][1] > 0, 1e3*(z-SEAT), askew


def success(r):
    a, b = seated(r, 'battery1'), seated(r, 'battery2')
    return dict(lie_flat=a[0] is not None and b[0] is not None and a[0] != b[0], right_way_round=bool(a[1] and b[1]), still=max(r.speed('battery1'), r.speed('battery2')) < .02,
                released=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('battery1', 'battery2')) > .03,
                high1_mm=a[2], high2_mm=b[2], askew1=a[3], askew2=b[3])
