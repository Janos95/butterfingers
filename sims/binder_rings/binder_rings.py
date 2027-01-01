"""Source: https://huggingface.co/datasets/toloka/homer-v2/viewer/default/train?row=250 | 123–135.5 s | Licence: CC BY 4.0

Toloka HomER recording 251. The top sheet curls up at the edge in the first frame.
Here both short ends curl up so two robot hands can pinch there, keeping the
margin free. Two loose sheets over the fixed remainder of the pile. The
spring and dry friction approximate the curl and hysteresis of creased paper.
Assume 280 x 220 mm paper, 80 mm ring spacing, 3 mm wire and 8 mm punches.
Stand-in: thick stock (0.6 mm, 16 g), two spring hinges for the bow,
no twist or curl across the width. Binder and filed stack fixed.
Dimensions, mass, stiffness, damping and friction estimated. Own motion.
"""
import numpy as np

START = (0, -.238, .01492)
CURL = .74


def ends(angle):
    return {part: dict(q0=angle, stiffness=.003, rest=.85, friction=.00132)
            for part in ('near', 'far')}

scene = dict(
    title='Lift just the curled top sheet off the left pile of the blue binder, leaving the next sheet there. File the lifted sheet on the right stack. Thread both open rings on that side through the two holes along the sheet’s left margin, lay the sheet flat and let go.',
    task='binder_rings', hands=2, passing={'next': .025}, head=[.42, 0, .68],
    objects=[dict(name='page', model='ledger_sheet', at=START, mass=.008, friction=.5, joints=ends(CURL)),
             dict(name='next', model='ledger_sheet', at=[.003, -.236, .01431],
                  mass=.008, friction=.5, joints=ends(0.)),
             dict(name='binder', model='open_ring_file', at=[0, 0, 0]),
             dict(name='table', model='table', at=[0, -.19, 0]),
             dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(.39, -.06, .73), target=(0, 0, .065), fov=46),
           dict(eye=(.035, -.20, .38), target=(0, .06, .03), fov=43)])


def success(r):
    rot, p = r.frame('page')
    holes = p + np.array([[-.04], [.04]])*rot[:, 0]
    err = np.linalg.norm(holes[:, :2]-[[-.04, .019], [.04, .019]], axis=1)
    points = np.vstack([r.points(name) for name in ('page', 'page/near', 'page/far')])
    other = np.vstack([r.points(n) for n in ('next', 'next/near', 'next/far')])
    return dict(next_on_pile=other[:, 2].max() < .02 and other[:, 1].max() < 0
                and np.linalg.norm(r.frame('next')[1]-[0, -.238, .0143]) < .025,
                threaded=err.max() < .00255, stacked=rot[2, 2] > .99 and
                points[:, 2].max() < .019 and points[:, 2].min() > .013,
                released=r.released('page'), steady=r.speed('page') < .01,
                offset_mm=1000*err.max(), high_mm=1000*points[:, 2].max())


def demo():
    from tools.run import path

    def side(s):
        c, h = np.cos(CURL), np.sin(CURL)
        R = np.array([[-s*h, 0, s*c], [0, -s, 0], [c, 0, h]])
        def pose(t, xyz, gap=0., back=0.):
            return t, np.array(xyz)+[s*.068, .070, 0]+(.066+back)*R[:, 2], R, gap
        def smooth(t, x, z):
            return t, [s*x, .116-s*.047, z], np.diag([-s, -s, 1]), .024
        keys = [pose(-1.4, START, .014, .102), pose(-1., START, .014, .045),
                pose(-.65, START, .014), pose(-.39, START, .014), pose(-.15, START),
                pose(.12, START), pose(.65, (0, -.19, .135)), pose(.95, (0, -.075, .156)),
                pose(1.35, (0, .013, .083)), pose(1.7, (0, .013, .047)),
                pose(1.85, (0, .016, .041)), pose(2., (0, .019, .034)),
                pose(2.35, (0, .019, .016)), pose(2.6, (0, .019, .016)),
                pose(2.77, (0, .019, .016), .024),
                pose(3.1, (0, .019, .016), .024, .075),
                pose(3.45, (0, .019, .095), .024, .09),
                smooth(4.18, .084, .139), smooth(4.6, .084, .068)]
        for i, a in enumerate(np.linspace(.76, .022, 8)):
            keys.append(smooth(4.74+.09*i, .0417+.058*np.cos(a), .0234+.058*np.sin(a)))
        keys += [smooth(5.6, .0997, .0247), smooth(6.1, .100, .119),
                 smooth(6.55, .155, .155)]
        return path([(t+1.4, *k) for t, *k in keys])
    return np.concatenate([side(1), side(-1)], axis=1)
