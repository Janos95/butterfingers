"""Source: https://archive.org/details/InspectingReconditioningPistonAssembly | 942–1003 s | Licence: PUBLIC DOMAIN

Three spring rings go onto an aircraft piston, two arms.

From the training film "Inspecting & Reconditioning Piston Assembly" (United States Office of Education, 1940s, public domain, archive.org), 942 to 1003 s: the mechanic shows
which side of the ring is up, hooks its two ends on small pliers, spreads it with them, holds the other side with the right hand, lowers it level over the crown, lets it close in its groove; then the next two.
Sizes: bore 3.875 inch (98.4 mm) from the ratio of piston, pin hole and hand; rings 2.4 by 3.8 mm (3/32 inch) with .15 mm of play in the groove (usual for such engines), their stiffness from the formula of a
curved bar of cast iron. STAND-INS: each ring bends at three hinges instead of everywhere; the pliers' shape is judged from the film.
"""
import numpy as np

RINGS = ('ring_1', 'ring_2', 'ring_3'); GROOVES = (.0680, .0744, .0808)
bend = dict(stiffness=15.2, rest=0., friction=.004, damping=.004, mu=.35, mass=.0054)
scene = dict(
    title='Fit the three loose rings into the three empty grooves of the piston, one in each, all the way round. Each ring has a small white mark beside its gap on one of its two flat faces; that face must be up. At the end the piston stands on the bench and everything is let go.',
    task='ia11_4', hands=2, head=[0, -.55, .55], exposure=1.5, physics=dict(substeps=20, fixed_steps=1),            # the ring has .15 mm of play in its groove: the ten times finer steps for such fits change nothing here and cost ten times the time
    objects=[dict(name='piston', model='piston', at=[0, 0, 0], mass=.85, friction=.35),
             *[dict(name=n, model='piston_ring', at=p, quat=q, mass=.0054, friction=.35, joints=dict(east=bend, west=bend, end=bend)) for n, p, q in zip(RINGS, ([-.17, .02, 0], [-.29, .02, .0024], [.17, .02, 0]), ([0, 0, 0, 1], [0, 1, 0, 0], [0, 0, 0, 1]))],      # the second lies with its mark down
             dict(name='pliers', model='ring_pliers', at=[.02, .18, 0], mass=.055, friction=.9, joints=dict(arm=dict(stiffness=.2, rest=-3., friction=.003, damping=.004, mu=.9, mass=.055))),
             dict(name='bench', model='piston_bench', at=[0, 0, 0])],
    views=[dict(eye=(-.36, -.34, .44), target=(-.05, .04, .03), fov=48), dict(eye=(-.30, -.20, .16), target=(0, .02, .06), fov=40)])


def success(r):
    P, p = r.frame('piston'); up, high = [], []
    for n in RINGS:
        for k in ('', '/east', '/west', '/end'):
            R, q = r.frame(n+k); high.append(P[:, 2]@(q+R[:, 2]*.0012-p)); up.append(P[:, 2]@R[:, 2])
    high, up = np.reshape(high, (3, 4)), np.reshape(up, (3, 4)); order = np.argsort(high.mean(1)); off = np.abs(high[order]-np.array(GROOVES)[:, None])
    return dict(in_grooves=off.max() < .0004, marks_up=up.min() > .99, standing=r.tilt('piston') < 2, released=r.released(*RINGS, 'pliers', clearance=.010), off_mm=1e3*off.max(), up=up.min())
