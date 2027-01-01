"""Source: https://archive.org/details/youtube-QnqaBwe0RmE?start=1282 | 1282.5–1300.5 s | Licence: CC BY 3.0

US Department of Defense. Fit the pivoting shoe to a reciprocating saw.
At 1287 the post looks about 3/4 of a thumb across. Assuming an 18 mm
thumb gives 14 mm stock, about 55 mm to the hinge, and an 88 mm foot.
The blade is almost edge on. Its width, the hidden socket, clearances,
masses, pivot drag and key torque are estimates. Start on the edge of
the foot instead of in the operator's fingers. The resting saw is fixed.
Model the engaged key's first clockwise swing as a resisted hinge. The
clip ends during the turn, before any test of clamping or key removal.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from engine.materials import hinge, loose
from tools.run import path


def rot(axis, angle):
    return Rotation.from_euler(axis, angle, degrees=True).as_matrix()


SAW = np.array([.110, .055, .048])
START = np.array([-.112, .085, .02055])
INITIAL = rot('z', -62) @ rot('y', 14.9)
scene = dict(
    title='Turn the loose saw shoe so the blade passes through its window. Slide the notched post into the upper socket past the screw. Hold the shoe there while turning the L key clockwise about a quarter turn as seen from above.',
    task='saw_shoe', hands=2, exposure=1.1,
    objects=[
        dict(name='shoe', model='pivot_shoe', at=START.tolist(),
             quat=Rotation.from_matrix(INITIAL).as_quat().tolist(), **loose('metal', .091),
             joints=dict(post=hinge(.068, .055, friction=.038))),
        dict(name='saw', model='reciprocating_saw', at=SAW.tolist(),
             joints=dict(key=hinge(.017, .075, friction=.095))),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.255, -.39, .385), target=(.012, .043, .05), fov=44),
           dict(eye=(-.19, .421, .423), target=(.006, .055, .045), fov=48)],
)


def success(r):
    # Measure the post centreline at the socket mouth and under the screw.
    def seated(i):
        R, p = r.frame('shoe/post', i)
        axis = R[:, 0]
        d = p-SAW
        if axis[0] < .95 or d[0]+.055*axis[0] < .020:
            return False
        for x in (0, .015):
            if max(abs((d+axis*((x-d[0])/axis[0]))[1:])) > .0015:
                return False
        # The blade should cross the foot inside its window, not beside it.
        B, t = r.frame('shoe', i)
        if abs(B[0, 0]) < .8:
            return False
        blade = SAW+[0, -.031, 0]-t
        x = (-.0105-blade@B[:, 0])/B[0, 0]
        _, y, z = (blade+[x, 0, 0])@B
        return -.151 < x < 0 and -.046 < y < -.021 and abs(z) < .011

    angle = r.angle('saw/key')
    i = len(r.states)-1
    while i > 0 and seated(i-1):
        i -= 1
    swing = angle-r.angle('saw/key', i)
    return dict(fitted=seated(-1), turned_in_place=swing > 65, clockwise=angle > 65,
                steady=r.speed('shoe', .2) < .03, turn_deg=swing, key_deg=angle)


def demo():
    # Pinch the solid end of the frame across its two flat faces.
    point = np.array([-.0105, -.060, .010])
    grip = rot('x', 51)

    def foot(t, p, R=np.eye(3), gap=.006):
        return t, p+R@point, R@grip, gap

    left = [foot(0, START+[0, 0, .135], INITIAL, .040),
            foot(.9, START, INITIAL, .040), foot(1.2, START, INITIAL, .040),
            foot(1.55, START, INITIAL), foot(1.85, START, INITIAL),
            foot(2.5, START+[0, 0, .065], INITIAL),
            foot(3.6, [-.092, .055, .074]),
            foot(4.1, [-.079, .055, .048]), foot(4.4, [-.079, .055, .048]),
            foot(5.7, [.042, .055, .048]), foot(6.65, [.087, .055, .048]),
            foot(9.8, [.087, .055, .048])]
    pivot = SAW+[.015, 0, .061]

    def key(t, a=0, z=0, gap=.003):
        R = rot('z', -a)
        return t, pivot+R@[-.047, 0, z], R@rot('z', 90)@rot('y', 28), gap

    right = [key(0, z=.115, gap=.032), key(6.6, z=.115, gap=.032),
             key(7.35, gap=.032), key(7.6, gap=.032), key(7.9), key(8.15)]
    right += [key(8.15+.1*i, 6*i) for i in range(1, 15)]
    right.append(key(9.8, 84))
    return np.concatenate([path(right), path(left)], axis=1)
