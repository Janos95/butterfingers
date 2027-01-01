"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-18/Tue_Jul_18_22%3A45%3A45_2023/recordings/MP4/29838012.mp4 | 0–6.62 s (whole 60 fps export) | Licence: CC BY 4.0

Khazatsky et al., DROID. Turn the case onto the other face and peel it open.
Estimated from folded spectacles and the wrist view: 164 mm long with a
roughly equilateral 67 mm section. Estimated masses, leather fold springs
and breakaway torque. Model the reinforced sides as rigid between folds.
"""
import numpy as np

from engine.materials import catch
from tools.run import path


scene = dict(
    title='Roll the blue glasses case onto its other solid side and peel the lid open. Leave it resting open, white lining up, with the glasses inside.',
    task='blue_case_open', exposure=1.2,
    objects=[
        dict(name='case', model='blue_tri_fold', at=[.045, .40, .0002], mass=.054, friction=.78,
             joints=dict(lid=dict(mass=.020, damping=.0012, friction=.001, mu=.65,
                                  stiffness=.0018, rest=.55, **catch(.36, .06)),
                         lip=dict(mass=.005, damping=.00015, friction=.00035, mu=.65,
                                  stiffness=.0012, rest=.85))),
        dict(name='glasses', model='wire_glasses', at=[.050, .40, .0064], mass=.023, friction=.47),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.22, .06, .29), target=(0, .4, .03), fov=45),
           dict(eye=(-.24, .23, .36), target=(0, .4, .03), fov=46)],
)


def success(r):
    angle = r.angle('case/lid')
    lining = r.frame('case/lid')[0] @ [-.87, 0, -.5]
    base = r.frame('case')[0] @ [.866, 0, -.5]
    p = r.points('glasses', 'case').mean(axis=0)
    return dict(open=angle > 95, white_up=lining[2] > .8, turned=base[2] > .9,
                inside=abs(p[1]) < .079 and abs(p[0]) < .032 and 0 < p[2] < .058,
                clear=r.released('case', 'glasses'), steady=r.speed('case') < .03 and r.speed('case/lid') < .03,
                degrees=angle)


def demo():
    def pose(t, x, z, gap=72):
        return t + (.42 if t >= 2.55 else 0), (x*.001, .4, z*.001), np.eye(3), gap*.001

    return path([pose(0, 125, 165, 6),
                 pose(0.65, 83, 74, 6),
                 pose(0.95, 68, 52, 6),
                 pose(1.2, 46, 66, 6),
                 pose(1.43, 20, 74, 6),
                 pose(1.6, 0, 73, 6),
                 pose(1.82, -21, 60, 6),
                 pose(2.25, -25, 100, 6),
                 pose(2.55, -23, 85, 76),
                 pose(2.87, -41, 45, 76),
                 pose(3.02, -50, 50, 76),
                 pose(3.22, -59, 62, 76),
                 pose(3.52, -75, 69, 76),
                 pose(3.89, -104, 65, 76),
                 pose(4.21, -132, 50, 76),
                 pose(4.5, -151, 39, 76),
                 pose(5, -148, 110, 76),
                 pose(5.7, -148, 110, 76)])
