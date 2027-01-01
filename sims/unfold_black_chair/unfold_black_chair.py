"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0335/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=11296.48,11305.0 | 11296.48–11305.0 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K, chunk 0335 episode 614, head camera.
Hold the back of the black folding chair, swing the seat out and leave it standing.
Estimated from the head view assuming a 39 cm seat, with a 45 cm sitting height.
The underside is obscured. Modelled as a gravity-deployed pair of legs pivoting
beneath the front of the cushion, with stops at vertical. Rear shoes, masses,
hinge resistance and placement by the table are estimates.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from tools.run import path

scene = dict(
    title='Unfold the black chair and let go with the seat level and all four feet on the floor',
    task='unfold_black_chair', hands=2, floor=-.437, exposure=1.,
    objects=[
        dict(name='chair', model='black_folding_chair', at=[0, 0, .0002], mass=1.25, friction=.62,
             joints=dict(seat=dict(mass=.72, angle=82., friction=.68, damping=.50, mu=.58),
                         front=dict(mass=.55, angle=82., friction=.008, damping=.08, mu=.58))),
        dict(name='table', model='white_leg_table', at=[-.315, .39, .303]),
        dict(name='room', model=('storage_hall', dict(floor='planks', x0=-2.6, x1=2.6, y0=-2.6, y1=3.0)), at=[0, 0, .303]),
    ],
    views=[dict(eye=(.93, -1.43, .78), target=(.10, 0, .01), fov=43),
           dict(eye=(-.46, -1.25, .45), target=(.11, 0, .02), fov=48)])


def demo():
    def turn(deg):
        return Rotation.from_euler('y', deg, degrees=True).as_matrix()

    def edge(t, a, gap=.026, radius=.365):
        return t, turn(-a) @ [radius, -.085, 0], turn(90-a), gap

    def back(t, gap=.022, height=.37):
        return t, turn(-8) @ [0, .085, height]+[-.026, 0, 0], turn(-8), gap

    right = [(0, (.18, -.16, .49), turn(8), .074), edge(.55, 82, .074, .465), edge(1, 82, .074), edge(1.5, 82), edge(1.7, 82)]
    for t in np.linspace(0, 1, 41):
        right.append(edge(1.8+3*t, 41*(1+np.cos(np.pi*t))))
    right += [edge(5.1, 0), edge(5.61, 0, .075), edge(6.2, 0, .075, .48), edge(7, 0, .075, .48)]
    left = [(0, (-.20, .155, .49), turn(-8), .072), back(.5, .072, .465), back(.8, .072), back(1.32), back(5.4), back(5.92, .072),
            back(6.4, .072, .48), back(7, .072, .48)]
    return np.concatenate([path(right), path(left)], axis=1)


def success(r):
    parts = ('chair', 'chair/seat', 'chair/front')
    def grounded(name):
        p = r.points(name)
        return all(abs(p[r.points(name, name)[:, 1]*s > 0, 2].min()+.437) < .008 for s in (-1, 1))

    return dict(opened=r.angle('chair/seat') < 5, legs_down=r.angle('chair/front') < 6,
                level=r.tilt('chair/seat') < 5, upright=r.tilt('chair') < 5,
                rear=grounded('chair'), front=grounded('chair/front'), clear=r.released('chair'),
                still=max(r.speed(n) for n in parts) < .04,
                seat_deg=r.angle('chair/seat'), legs_deg=r.angle('chair/front'))
