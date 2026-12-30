"""Source: https://epic-kitchens.github.io/2024 (dataset) | 1702.6–1720.7 s | Licence: CC BY-NC 4.0

EPIC-KITCHENS-100 P22_109, 1702.6–1720.7 s. CC BY-NC 4.0, non-commercial.
At 854 x 480 clip 672 frame .75 the crown is 91 px across with a 14 px
bore and about 5 px wall. Clip 665 at 3.75 s shows the 43 px central
well in a 93 px boss and the ceramic to the right. Clip 673 shows a
~70 px crown against the 45 px small cap. Estimated 92 mm rapid burner,
14 mm bore, underside collar and pin clearances inferred. Both pieces
start on the drainer seen in 653. In the film the other hand carries
the cap while the right works. The loose cap waits in the rack here.
"""
import numpy as np

scene=dict(task='P22_109_672', exposure=.76,
    title='Seat the metal burner crown level over the centre pins. Centre the black cap flat on the crown, smooth side up.',
    objects=[dict(name='ring',model='centre_crown',at=[.45,.063,.013],yaw=61,mass=.133,friction=.34),
             dict(name='cap',model='black_enamel_cap',at=[.45,-.0926,.051],quat=[-.70710678,0,0,.70710678],mass=.21,friction=.36),
             dict(name='kitchen',model='five_burner_hob',at=[0,0,0])],
    views=[dict(eye=(.24,-.65,.71),target=(.17,0,.035),fov=50),
           dict(eye=(-.255,-.49,.56),target=(.185,0,.025),fov=56)])


def success(r):
    M,p=r.frame('ring')
    A,q=r.frame('cap')
    pin=np.linalg.norm((p+M@[.037,0,0])[:2]-[.037,0])
    return dict(pins=pin<.001 and np.linalg.norm((p+M@[-.026,-.026,0])[:2]+[.026,.026])<.001,
                seated=abs(p[2]-.014)+.046*np.linalg.norm(M[:2,2])<.0007,
                capped=np.linalg.norm(q[:2]-p[:2])<.0016 and abs(q[2]-p[2]-.015)+.048*np.linalg.norm(A[:2,2])<.0007 and A[2,2]>0,
                still=max(r.speed('ring'),r.speed('cap'))<.02)
