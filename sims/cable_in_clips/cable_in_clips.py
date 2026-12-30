"""Source: https://sites.google.com/view/cablerouting/data (dataset) | 0–97 s | Licence: CC BY 4.0

Press the cable into all three metal clips on the table. Berkeley Cable Routing, trajectory 87 (CC BY 4.0), 97 s.

The robot of the recording lifts the cable left of each clip, turns it into the direction of the slot, pushes it down, and goes on: right clip, middle, left. The same table is seen from above, from the front and from the wrist.
Measured in the picture from above by the table's holes, 25.4 mm apart (1.25 mm a pixel): places of the clips, all turned by 45 degrees; plate 89 x 28 mm; slot 10.6 mm (+-1.5) between two walls of 9 mm, 29 mm high; cable 7 mm
(+-.5), so 1.8 mm to spare on either side; how the cable lies at the start. Guesses: weight and stiffness of the cable, friction, how far its ends hang over the table's edges. STAND-IN: the coloured marks on the cable are left out,
the holes of the table are painted. The jaws are 14 mm thick each and hide the slot from the wrist camera while the cable goes in. The path is ours.
"""
import numpy as np

CLIPS = [(-.2286, 0.), (0., 0.), (.1778, .0508)]          # left, middle, right
GAP, SLOT, TOP, WIDE = .0106, .0043, .029, .028           # as in models/clips_and_printer.py
A, D = np.array([1, 1])/2**.5, np.array([1, -1])/2**.5    # along the clips, and along their slots
R = .0035
# how it lies: laid down as seen from above, then left alone until it was still (the real one keeps bends: ours lies up to 12 mm straighter)
LIES = [(-0.6799, 0.0443, -0.0810), (-0.6516, 0.0356, -0.0504), (-0.6218, 0.0265, -0.0213), (-0.5878, 0.0161, 0.0010), (-0.5480, 0.0040, 0.0084), (-0.5073, -0.0084, 0.0067),
        (-0.4666, -0.0208, 0.0043), (-0.4258, -0.0331, 0.0037), (-0.3849, -0.0450, 0.0037), (-0.3438, -0.0560, 0.0037), (-0.3023, -0.0658, 0.0037), (-0.2606, -0.0746, 0.0037), (-0.2187, -0.0823, 0.0037),
        (-0.1766, -0.0889, 0.0037), (-0.1343, -0.0935, 0.0037), (-0.0917, -0.0952, 0.0037), (-0.0491, -0.0941, 0.0037), (-0.0066, -0.0909, 0.0037), (0.0357, -0.0860, 0.0037), (0.0777, -0.0790, 0.0037),
        (0.1193, -0.0696, 0.0037), (0.1601, -0.0575, 0.0037), (0.2003, -0.0433, 0.0037), (0.2401, -0.0281, 0.0037), (0.2798, -0.0127, 0.0038), (0.3195, 0.0027, 0.0052), (0.3592, 0.0181, 0.0073),
        (0.3986, 0.0335, 0.0042), (0.4349, 0.0476, -0.0115), (0.4684, 0.0607, -0.0343), (0.4945, 0.0709, -0.0537)]

scene = dict(
    title='Press the white cable down into the slots of all three metal clips on the table, and let go of it', task='cable_in_clips', exposure=1.,
    objects=[
        dict(name='table', model='cable_table', at=[0, 0, 0]),
        *[dict(name=f'clip_{i}', model='cable_clip', at=[*c, .0001], yaw=45) for i, c in enumerate(CLIPS)],
        dict(name='frame', model='cable_frame', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.2, y0=-2.4, y1=1.5, floor='grey', back='white', left='white')), at=[0, 0, -.75]),
    ],
    cables=[dict(name='cable', radius=R, density=.050, EI=3e-4, friction=.4, step=.0085, rgb=(.88, .88, .86), rough=.7,
                 points=LIES)],
    views=[dict(eye=(0, -.75, .55), target=(-.03, .02, 0), fov=50), dict(eye=(-.03, -.12, .75), target=(-.03, 0, 0), fov=55)],
)


def inside(x, clip):
    """How the cable x runs through a clip: the largest distance from the middle of its slot and the greatest height, both over the whole width of the clip, in m."""
    p = (x[:, :2]-clip) @ np.c_[D, A]
    n = np.linspace(0, len(x)-1, 8*len(x))
    d, a, z = (np.interp(n, np.arange(len(x)), v) for v in (p[:, 0], p[:, 1]-SLOT, x[:, 2]))
    k = (np.abs(d) < WIDE/2) & (np.abs(a) < .03)
    if not k.any() or np.ptp(d[k]) < WIDE-.002:
        return 1., 1.
    return float(np.abs(a[k]).max()), float(z[k].max())


def success(r):
    x = r.nodes[-1, :, :3]
    at = [inside(x, np.array(c)) for c in CLIPS]
    hand = np.linalg.norm(x-r.states[-1, r.index('hand'), :3], axis=1).min()
    return dict(**{f'in_{n}_clip': a < GAP/2 and z < TOP-.007 for n, (a, z) in zip(('left', 'middle', 'right'), at)},
                still=np.linalg.norm(x-r.nodes[-50, :, :3], axis=1).max() < .003, released=hand > .04, highest_mm=1e3*max(z for _, z in at))
