"""Source: https://holoassist.github.io/ (dataset) | 48–78 s | Licence: CDLA-Permissive-2.0

HoloAssist R124-15Aug-ATV 48–78 s (CDLA-Permissive-2.0).
Eye about 12 px across vs fingertip 9 px (~18 mm), lever ~28 px between axes,
rod about 5 px thick. Length incl unseen far end, stops, joint design and
12 mm shaft with .35 mm radial play are estimates. No splines confirmed.
Casting anchored by a zero-travel slide. Own Franka path. Plain shaft stands in for possible splines.
At rest the seated lever can rattle within the .35 mm play, especially after long holds.
The end of the rod begins turned to its stop, where the lever's weight takes it, so nothing falls at the start.
The path waits .9 s after withdrawing. The rod and lever remain free on all four pivots.
"""
import numpy as np
from engine.materials import hinge

scene = dict(
    task='atv_shift_arm', clearance=.35, start_over='path', exposure=.6,
    title='Swing the short metal arm at the end of the rod up and push its hole fully onto the engine shaft. Let go and move the hand away.',
    objects=[
        dict(name='link', model='shift_linkage', at=[0, 0, .148], joints=dict(
            swivel=dict(hinge(.016, .420, 'fold'), q0=-.081), rod=hinge(.25, .420, 'fold'),
            end=dict(hinge(.016, .010, 'fold'), q0=-.48), lever=hinge(.090, .056, 'fold'))),
        dict(name='motor', model='atv_motor', at=[0, 0, 0], joints=dict(casting=dict(mass=12., friction=0., damping=0.))),
        dict(name='room', model=('loft', dict(x0=-2., x1=2., y0=-2., y1=1.)), at=[0, 0, -.45])],
    views=[dict(eye=(.27, -.51, .274), target=(.35, 0, .158), fov=43),
           dict(eye=(.684, -.31, .242), target=(.411, .012, .15), fov=42)])


def success(r):
    body = 'link/lever'
    # Both ends of the cylindrical bore must surround the shaft, beyond its bevel.
    R, t = r.frame(body)
    p = r.local(np.array([[0, .0104, -.056], [0, .0216, -.056]]) @ R.T+t, 'motor/casting')
    off = np.linalg.norm(p[:, [0, 2]]-[.420, .204], axis=1).max()
    return dict(seated=off < .00055 and p[:, 1].min() > .0045 and p[:, 1].max() < .0253,
                still=r.speed(body) < .02, released=np.linalg.norm(r.points(body, 'hand'), axis=1).min() > .04,
                offset_mm=off*1000)
