"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0104/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9700.12,9716.28 | 9700.12–9716.28 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K ep. 604. Lift the black bag by its drawstrings and pull apart.
Scale estimated from gripper span. The mouth narrows to about three fifths
of the width of the bag. Estimated cotton, thickness, friction, cord stiffness.
Stand-in for the hidden casing: two flat cords, each looping through a slot
at the opposite end of the rim and sliding under sewn cloth guides. The two faces stay together
as the empty bag lifts, so they are represented by one double-weight sheet. Robot path is ours.
"""
import numpy as np
from engine.materials import SHEETS, layers
from engine.strands import webbing

CLOTH = layers('shirt', 2)
Y = -.105


def bag():
    x = np.r_[-110, -100, np.arange(-90, 91, 15), 100, 110]
    y = np.r_[0, 5, 17, 23, 35, 40, np.arange(66, 301, 26)]
    p = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    tri = []
    for i, (u, v) in enumerate(p):
        if u == 110 or v == 300 or (u, v) in ((-100, 23), (90, 5)):
            continue
        j = i+len(y)
        tri.extend(((i, j, j+1), (i, j+1, i+1)))
    start = np.c_[p*.001, np.interp(p[:, 1], [40, 80], [.0054, .0007])]
    # Cloth guides stitched to the bag at each end. Their arches provide
    # clearance for the sliding drawcords. Each has its own flat pattern.
    flat = list(p[tri]*.001)
    for i in range(3, 14, 2):
        j = len(start)
        a = i*len(y)
        u = x[i]*.001
        start = np.vstack([start, [[u+dx, v, .0118] for v in (.006, .034)
                                   for dx in (-.006, .006)]])
        faces = np.array([[0, 2, 1], [1, 2, 4], [1, 4, 3], [3, 4, 5]])
        pattern = np.array([[0, -9], [-6, 0], [6, 0], [-6, 28], [6, 28], [0, 37]])
        flat.extend(pattern[faces]*.001)
        tri.extend(np.array([a, j, j+1, j+2, j+3, a+5])[faces])
    return dict(name='bag', stuff=CLOTH, net=(start, np.array(tri), np.array(flat)),
                start=start+[0, Y-.020, 0], colour=(.027, .029, .035))


def loop(s):
    # One run above the rim, the other below. Each U-turn fits in a slot.
    radius = .0038
    half = np.linspace(-np.pi/2, np.pi/2, 5)
    a, b = -.095, .175
    line = np.linspace(a, b, 35)[1:-1]
    x = np.r_[line, b+radius*np.cos(half), line[::-1], a-radius*np.cos(half)]
    z = np.r_[line*0-1, np.sin(half), 1+line*0, -np.sin(half)]
    path = np.c_[s*x, Y+s*.009+0*x, .0054+radius*z]
    length = np.linalg.norm(np.roll(path, 1, axis=0)-path, axis=1).sum()
    m = dict(SHEETS['shirt'], weight=1.4, along=18000., across=6000.,
             shear=1200., bend=(.00010, .00008), half=.0015, core=.00055,
             firm=4000., mu=.27, rub=(0., 0., 0.), fold=0.)
    cord = webbing('right' if s == 1 else 'left', path, [0, 1, 0], length,
                   .005, m, lanes=1, closed=True, colour=(.05, .047, .045))
    flat, triangles, corners = cord['net']
    stations = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    corners[:, :, 0] = np.interp(corners[:, :, 0], np.linspace(0, length, len(path)+1), np.r_[stations, length])
    return cord


pouch = bag()
rim = pouch['net'][0][:, 1] <= .04
scene = dict(
    task='drawstring_bag', hands=2, physics=dict(substeps=2, searches=2), head=[0, -.48, .66], exposure=.7,
    title='Lift the black bag by its two drawcords and pull them apart to gather the mouth to about three fifths of its original width or less. Finish holding both cords out to the sides with the bag hanging clear of the table.',
    objects=[dict(name=n, model=n, at=[0, 0, 0]) for n in ('table', 'room')],
    sheets=[pouch, loop(1), loop(-1)],
    views=[dict(eye=(.16, -.87, .76), target=(0, -.045, .22), fov=48),
           dict(eye=(.12, -.29, .78), target=(0, 0, .04), fov=46)])


def success(r):
    p = r.sheet('bag').p
    mouth = p[rim]
    span = np.linalg.norm(mouth[:, None]-mouth, axis=2).max()
    hands = [r.frame(h)[1] for h in ('hand', 'hand2')]
    dist = [np.linalg.norm(r.sheet(n).p-h, axis=1).min()
            for n, h in zip(('right', 'left'), hands)]
    return dict(gathered=span < .145, lifted=p[:, 2].min() > .02,
                cords_apart=hands[0][0]-hands[1][0] > .40, held=max(dist) < .014,
                width_mm=span*1000, low_mm=p[:, 2].min()*1000, grip_mm=max(dist)*1000)


def demo():
    from tools.run import path

    def pull(s):
        turn = np.array([[0, -s, 0], [s, 0, 0], [0, 0, 1]])
        def key(t, x, z, gap=0.):
            return t, [s*x, Y+s*.009, z], turn, gap
        return path([key(0, .145, .045, .032), key(.22, .145, .009, .032),
                     key(.34, .145, .009, .032), key(.68, .145, .009),
                     key(.80, .145, .009), key(1.98, .16, .39),
                     key(2.43, .219, .478), key(2.70, .219, .478)])
    return np.concatenate([pull(1), pull(-1)], axis=1)
