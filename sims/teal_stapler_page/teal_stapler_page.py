"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0055/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=11363.680,11375.240 | 11363.680–11375.240 s | Licence: CC BY 4.0

HiFi-UMI-2K staple_the_paper_with_the_stapler__0055_660,
CC BY 4.0. Precurled paper. Our Franka path slides the loose stapler onto the curled corner and presses.
The sheet must cover the anvil centre with the driver within 0.59 mm of it.
No staple metal or puncture simulated. Spring rate and preload estimated.
In the paused run sheet contact pushes the open hinge up to .195 rad vs the .145 stop.
Full closure on the sheet is measured before rebound.
Full 640x512 wrist 4.3–4.8 s: 80–95 px stapler, 17–20 wide, clear
throat at anvil ~10 px. Estimate length 142 mm, clearance 16.6. Head
2.55 s paper ~70 x 48 px versus ~42 stapler. Edge turned up in wrist.
"""
import numpy as np
from engine.materials import loose
from engine.soft import grid

flat, tri = grid((.220,.148), .01)
# Preserve the measured upward curl as rest curvature.
page = np.column_stack((flat,.014*(np.maximum(flat[:,0]-.070,0)/.040)**2))

scene = dict(task='hifi4_staple_the_paper_with_the_stapler__0055_660',
             title='Get the edge of the white paper between the jaws of the teal stapler and press it shut on the paper',
             sheets=[dict(name='page', stuff='paper', net=(page,tri), at=[-.101,-.072,.00025],
                          yaw=np.radians(9), colour=(.95,.96,.98))],
             objects=[dict(name='stapler', model='stapling_teal_stapler', at=[.098, .073, .0001], yaw=213,
                           **loose('plastic', .114), joints=dict(arm=dict(mass=.088, stiffness=3.,
                                                                         rest=.09+.145, friction=.014, damping=.03))),
                      dict(name='desk', model='stapling_bench', at=[0, 0, 0]),
                      dict(name='light', model='store_lamps', at=[0, 0, 0])],
             views=[dict(eye=(.19, -.5, .48), target=(0, 0, .02), fov=47),
                    dict(eye=(-.31, -.38, .39), target=(.02, 0, .02), fov=51)])


def on_anvil(triangles):
    # Is the centre of the staple line covered, at the steel plate?
    p = triangles - [.059, 0, .0135]
    a, b = p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]
    det = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    k = abs(det) > 1e-12
    x, y, z = -p[k, 0].T
    u = (x*b[k, 1]-y*b[k, 0])/det[k]
    v = (y*a[k, 0]-x*a[k, 1])/det[k]
    return np.any((u >= 0) & (v >= 0) & (u+v <= 1) & (abs(u*a[k, 2]+v*b[k, 2]-z) < .0005))


def success(r):
    # The driver springs back after the hand lifts.
    for i in np.flatnonzero(r.states[:, r.index('stapler/arm'), 13] < .005):
        if on_anvil(r.local(r.sheet('page', i).p[tri], 'stapler', i)):
            return dict(pressed_on_paper=True)
    return dict(pressed_on_paper=False)
