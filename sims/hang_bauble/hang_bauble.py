"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_train/resolve/main/videos/observation.images.right_wrist/chunk-000/file-047.mp4#t=242.5,263.5 | 242.5–263.5 s | Licence: Apache-2.0

XDOF ABC-130k train episode 1018, 72–93 s, right wrist and top camera.
The right hand carries a dark bauble out of the orange bin, works its gold
loop over the end of a fir branch and lets go. One active arm here.
Estimated against the jaws: 44 mm globe, ~60 mm loop beyond the cap,
26 cm tray, 29 cm tree. Masses, friction and braid stiffness estimated.
The stationary tree and tray are fixed. Needle clusters are solid, with
the projecting wire branch represented at its compressed thickness.
"""
import numpy as np

from tools.run import path

BALL = np.array([.16, .43167, .026])
TREE = np.array([-.085, .55, 0])
BRANCH = TREE + np.array([[0, 0, .136], [0, -.090, .147], [0, -.135, .192]])
# Half of the cord after the globe rolls onto its side, in mm from the centre.
half = np.array([[-5.25, 26.89, -15.67], [-11.1, 34.53, -18.52], [-16.12, 43.1, -20.15],
                 [-19.18, 52.65, -20.81], [-19.61, 57.67, -20.89], [-17.64, 67.5, -20.9],
                 [-11.63, 75.48, -20.9], [-2.5, 79.44, -20.9]])
loop = BALL + .001*np.vstack([half, half[::-1]*[-1, 1, 1]])
scene = dict(
    title='Hang the dark bauble from the orange tray by its gold loop on the bare front branch of the little fir tree and let go',
    task='abc_130k_train_1018_hang_bauble', exposure=1.,
    objects=[
        dict(name='bauble', model='cocoa_bauble', at=BALL.tolist(), quat=[-.262622, 0, 0, .964899], mass=.012, friction=.55),
        dict(name='tree', model='tabletop_fir', at=TREE.tolist()),
        dict(name='tray', model='tangerine_tray', at=[.16, .45, 0]),
        dict(name='table', model='table', at=[0, .10, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    cables=[dict(name='loop', radius=.0011, density=.002, EI=1.8e-6, friction=.5, step=.005,
                 rgb=(1., .72, .16), points=loop.tolist(),
                 start=dict(to='bauble', at=[-.003, .028, 0], dir=[-.7, 1, 0]),
                 end=dict(to='bauble', at=[.003, .028, 0], dir=[.7, 1, 0]))],
    views=[dict(eye=(.32, -.22, .58), target=(.03, .45, .085), fov=43),
           dict(eye=(-.42, .07, .37), target=(.015, .43, .105), fov=52)],
)


def threaded(p):
    """Count signed branch crossings of a fan spanning the loop."""
    centre = p.mean(axis=0)
    u = p-centre
    v = np.roll(u, -1, axis=0)
    normals = np.cross(u, v)
    count = 0
    for start, end in zip(BRANCH, BRANCH[1:]):
        d = end-start
        det = normals @ d
        ok = abs(det) > 1e-14
        w = start-centre
        x = np.cross(w, v[ok]) @ d / det[ok]
        y = np.cross(u[ok], w) @ d / det[ok]
        t = -(normals[ok] @ w) / det[ok]
        hit = (x >= 0) & (y > 0) & (x+y <= 1) & (t >= 0) & (t < 1)
        count += np.sign(det[ok][hit]).sum()
    return count != 0


def success(r):
    cord = r.nodes[-1, 1:-1]
    return dict(branch_through_loop=threaded(cord), suspended=r.points('bauble')[:, 2].min() > .01,
                hanging_from_cord=r.points('bauble')[:, 2].max() < cord[:, 2].max(),
                released=r.released('bauble') and np.linalg.norm(r.local(cord, 'hand'), axis=1).min() > .06,
                settled=r.speed('bauble') < .08)

def demo():
    down = np.eye(3)
    a = np.radians(33)
    tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    above = np.array([-.085, .341, .234])
    low = np.array([-.085, .393, .129])
    gap = .042
    return path([
        (0, [.10, .29, .23], down, .074),
        (.85, BALL+[0, 0, .09], down, .074),
        (1.5, BALL, down, .074), (1.9, BALL, down, gap),
        (2.15, BALL, down, gap), (3., BALL+[0, 0, .176], down, gap),
        (4.4, above, tilt, gap), (4.6, above, tilt, gap),
        (5.15, [-.085, .364, .196], tilt, gap),
        (5.6, low, tilt, gap), (5.9, low, tilt, gap),
        (6.25, low, tilt, .076), (7., low+.14*tilt[:, 2], tilt, .076),
        (9.5, low+.14*tilt[:, 2], tilt, .076),
    ])
