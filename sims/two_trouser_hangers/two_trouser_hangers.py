"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0334/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=14385.360,14411.000 | 14385.360–14411.000 s | Licence: CC BY 4.0

Two repetitions of the recorded single-hanger task. HiFi-UMI-2K hang_the_empty_hanger__0334_732 (CC BY 4.0).

In the film a person with a hand-held gripper takes the upper of two brown trouser hangers off the table (it falls once), carries it to the tree and hangs its hook over a branch; the second stays on the table. The simulation extends the task by repeating the placement with the second hanger.
HIDDEN: at the tree the board and the palm are in front of the hook, and the hook's opening is not in the wrist picture together with the branch's tip; the room camera sees it from 1 to 2 m. Mistakes show after letting go.
Measured in wrist frames against the gripper's own width of opening (30 to 32 mm on the board): board 230 x 33 x 10, clips 48 wide, hook of 3.6 mm wire, 42 across inside. The tree is the one of hanger_on_tree_rack (same room, same thing): branches 18 thick, 10 to 15 cm long.
Gap: 12 mm all round between the hook's wire and a branch whose tip goes through it in the middle.
GUESSED: weights (.21 kg), frictions. Other than in the room: the tree stands .95 m from the table's middle instead of about 1.5, so that one arm that does not walk reaches both. Left out: the things on the floor and the clothes. PATH: our own.
"""
import numpy as np

FLOOR = -.75
scene = dict(
    title='Hang the top brown trouser hanger by its hook on the coat tree, then repeat with the second brown hanger. Leave both hanging.', task='two_trouser_hangers', exposure=.5, floor=FLOOR, start_over='path first',
    objects=[
        dict(name='hanger', model='trouser_hanger', at=[-0.41958, 0.10138, 0.01739], quat=[-0.00987, -0.03135, -0.30563, 0.95158], mass=.21, friction=.4, roll=.0005),
        dict(name='other', model='trouser_hanger', at=[-0.38496, 0.14798, 0.00846], quat=[9e-05, -2e-05, -0.39913, 0.91689], mass=.21, friction=.4, roll=.0005),
        dict(name='pale', model='wide_hanger', at=[-0.33012, 0.34536, 0.00697], quat=[0.03581, -0.00465, -0.12902, 0.99098], mass=.17, friction=.5, roll=.0005, joints={'hook': dict(mass=.02, friction=.02, damping=.0005)}),
        dict(name='tree', model='branch_rack', at=[.40, .36, FLOOR+.0003], yaw=84., mass=1.6, friction=.5, roll=.0005),
        dict(name='lamp', model='dark_lamp', at=[-.62, .46, .0002], mass=1.2, friction=.5, roll=.0005),
        dict(name='table', model='hanger_table', at=[-.52, .28, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.2, y1=1.6, floor='grey', back='brick', left='white')), at=[0, 0, FLOOR]),
    ],
    views=[dict(eye=(.10, -.95, .95), target=(-.05, .25, .30), fov=60), dict(eye=(-.95, -.35, .60), target=(-.38, .18, .02), fov=45)],
)


TREE = ((1.617, -116, 32, .112), (1.476, 151, 38, .150), (1.379, 53, 29.5, .096), (1.265, -29, 27.7, .101), (1.075, 106, 28, .099), (.959, 20, 30, .095), (.809, -68, 28, .111), (.689, 200, 28, .111))     # the model's branches: height at the pole, way, rise, length
RING, INSIDE = np.array([.0033, .0845]), .0205             # middle of the hook's bend in the hanger's own frame, and the bend's inner radius


def branch_in_hook(r, name, i=-1):
    """How far each branch passes from the middle of the hook's bend, where it goes through the hook's plane (m; inf: it does not go through)."""
    out = []
    for z, a, up, length in TREE:
        a, up = np.radians([a, up])
        d = np.array([np.cos(a)*np.cos(up), np.sin(a)*np.cos(up), np.sin(up)])
        R, t = r.frame('tree', i)
        p, q = (r.local(R @ (np.array([0, 0, z])+d*u)+t, name, i) for u in (.016, length))
        out.append(np.linalg.norm(p[:2]+p[2]/(p[2]-q[2])*(q-p)[:2]-RING) if p[2]*q[2] < 0 else np.inf)
    return np.array(out)


def success(r):
    ring = [branch_in_hook(r, n).min() for n in ('hanger', 'other')]
    away = min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('hanger', 'other'))
    return dict(first=ring[0] < INSIDE, second=ring[1] < INSIDE, let_go=away > .015, still=max(r.speed('hanger'), r.speed('other')) < .35, tree_stands=r.tilt('tree') < 5,
                off_mm=1e3*min(max(ring), 9.), away_mm=1e3*away)
