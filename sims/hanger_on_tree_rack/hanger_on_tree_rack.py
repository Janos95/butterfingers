"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0331/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=12709.720,12718.000 | 12709.720–12718.000 s | Licence: CC BY 4.0

Hang the wide wooden hanger on a branch of the tree rack. Recording: hifi4_hang_the_hanger_on_the_rack__0331_852, right hand, TABLE_Z 1.50 (the floor), --lean .057 .020
--shift .0045 .0047 .0059 (the hand moves by this so that the hanger, whose fitted place overlapped the jaws by 6 mm, lies between them and stays where the film shows it).

The jaws hold the hanger from the start by its right limb, 7 cm from the middle and deep in the jaws (19 mm wide). They bring the steel hook over the fourth branch from above (3.0 s),
let it down at the branch's root, open (4.4 s) and go back. The steel hook turns in the wood, as in the film, and the rack only stands on the floor.
Measured from the film: hanger 460 mm wide (+-5), wood 17-19 mm high, hook of 3.6 mm wire with 32-35 mm of room; rack 1.72 m high, branches 18 mm thick. Guessed: thickness of the wood
(12 mm), the weights, and the third leg of the rack, which is hidden.
The recorded path misses the branch: it carries the hook about 15 mm too low, and the stiff pads let the tapered limb turn by 5-10 degrees. `demo` is therefore the recorded path moved by
up to 2 cm in the hanger's own plane while the hook goes on; the start, the turns, the letting go and the way back are the person's.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import hinge, loose
from tools.run import SIMS


def rodrigues(v):
    a = np.linalg.norm(v)
    return quat_mat(np.r_[v/max(a, 1e-12)*np.sin(a/2), np.cos(a/2)])



BRANCHES = ((1.617, -116, 32, .112), (1.476, 151, 38, .150), (1.379, 53, 29.5, .096), (1.265, -29, 27.7, .101), (1.075, 106, 28, .099), (.959, 20, 30, .095), (.809, -68, 28, .111), (.689, 200, 28, .111))     # as in the model
POLE = (-.0402, .4399)
IN_HAND = rodrigues(np.array([.3829, .1421, -.9776]))      # frame fitted to six wrist and six head views, used for the path
# Seat the tapered limb between the pads 67 mm from the middle, 3 mm into the grip.
SPOT, TURN = np.array([-.01589, .06490, .06009]), np.array([.35552, .19303, -.98189])
hand = np.load(SIMS/'hanger_on_tree_rack/hanger_on_tree_rack.npz')['source_goals'][0, 0]
R = quat_mat(hand[3:7])
HANGER = dict(at=(hand[:3]+R @ SPOT).tolist(), quat=mat_quat(R @ rodrigues(TURN)).tolist())

scene = dict(
    title='Hang the wooden coat hanger by its hook on one of the branches of the coat rack', task='hifi4_hang_the_hanger_on_the_rack__0331_852', exposure=.5, holding=.019, back=0.032, floor=0.,
    objects=[
        dict(name='hanger', model='wide_hanger', **HANGER, **loose('wood', .17), joints={'hook': hinge(.020, .040)}),
        dict(name='rack', model='branch_rack', at=[*POLE, .0003], **loose('wood', 1.6)),
        dict(name='shelf', model='slotted_shelf', at=[.330, .560, 0], yaw=-24),
        dict(name='cola', model='cola_bottle', at=[.445, .625, 1.3753], yaw=20),
        dict(name='tea', model=('label_bottle', dict(cap=(.92, .92, .90), band=(.86, .66, .16))), at=[.520, .600, 1.3753]),
        dict(name='step', model='plank_step', at=[-.72, .92, 0], yaw=8),
        dict(name='strip', model='power_strip', at=[-.42, .82, .2203], yaw=70),
        dict(name='chair', model='office_chair', at=[-1.35, -.15, 0], yaw=70),
        dict(name='chair2', model='office_chair', at=[-1.75, .75, 0], yaw=120),
        dict(name='room', model=('loft', dict(x0=-3.2, x1=2.6, y0=-2.4, y1=2.3, floor='epoxy', back='windows', left='white', right='white')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.55, -.55, 1.55), target=(-.02, .36, 1.16), fov=50), dict(eye=(-.80, -.30, 1.50), target=(-.02, .38, 1.14), fov=50)],
)


# at which second, and how far the hanger is moved from where the recorded hand carries it, in its own frame (m: along it, up)
AWAY = ((0, 0, 0), (1.4, 0, 0), (2.4, 0.0122, -0.0085), (2.7, 0.0122, -0.012), (2.95, 0.0121, 0.0168), (3.45, 0.0089, 0.01), (4.5, 0.0089, 0.01), (5.2, 0, 0))
WIDE = 0.0203                                             # what the jaws are told while they hold it (the glove measured 19 mm; its soft pads give way)


def demo(away=AWAY, wide=WIDE):
    g = np.load(SIMS/'hanger_on_tree_rack/hanger_on_tree_rack.npz')['source_goals'].astype(float)
    t = np.arange(len(g))/100
    a = np.array(away)
    w = np.stack([np.convolve(np.pad(np.interp(t, a[:, 0], a[:, k]), 10, 'edge'), np.ones(21)/21, 'valid') for k in (1, 2)], 1)
    for i in range(len(g)):
        g[i, 0, :3] += quat_mat(g[i, 0, 3:7]) @ IN_HAND[:, :2] @ w[i]
    g[:430, 0, 7] = np.maximum(g[:430, 0, 7], wide)
    return np.concatenate([g, np.repeat(g[-1:], 100, 0)])


def branch_in_hook(r, i=-1):
    """Where each branch passes through the hook's plane, as (x, y, how far out along the branch) in the hook's own frame: x along the hanger, y up, 0 where the wire leaves the wood."""
    out = []
    for z, a, up, length in BRANCHES:
        a, up = np.radians([a, up])
        d = np.array([np.cos(a)*np.cos(up), np.sin(a)*np.cos(up), np.sin(up)])
        R, t = r.frame('rack', i)
        p, q = (r.local(R @ (np.array([0, 0, z])+d*u)+t, 'hanger/hook', i) for u in (.016, length))
        k = p[2]/(p[2]-q[2]) if p[2]*q[2] < 0 else np.nan          # nan: the branch does not pass through
        out.append([*(p+k*(q-p))[:2], .016+k*(length-.016)])
    return np.array(out)


def success(r):
    x = branch_in_hook(r)
    in_hook = (x[:, 0] > -.036) & (x[:, 0] < .018) & (x[:, 1] > .045) & (x[:, 1] < .0795)      # inside the ring of wire, whose top is at 79 mm and whose tip is at 71 mm
    away = np.linalg.norm(np.concatenate([r.points('hanger'), r.points('hanger/hook')])-r.frame('hand')[1], axis=1).min()
    return dict(on_a_branch=bool(np.nansum(in_hook)), let_go=away > .05, hangs_still=r.speed('hanger') < .35, rack_stands=r.tilt('rack') < 5, away_mm=1e3*away)
