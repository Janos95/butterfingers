"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Put_Phone_Case/resolve/main/videos/observation.images.head_stereo_left/chunk-000/file-000.mp4#t=174.5,192.6 | 174.5–192.6 s | Licence: Apache-2.0

Unitree Robotics, episode 5, 11–29.1 s. A white phone lies screen up beyond
a clear case. The right gripper picks it up across its width and brings it
toward the robot. The grippers press at the ends. Both arms press on the
screen near the ends. The case is loose on a birch tabletop.
Estimated from the apparent proportions assuming a 140 mm phone: 68 mm wide,
9 mm thick, spacing on the table about 19 cm. Masses, friction, side play,
rim profile and stiffness are guesses. Each corner's stretch is approximated
by a spring hinge at the base of the long wall (~2 N for 1.4 mm deflection).
"""
import numpy as np

from engine.materials import loose
from tools.run import path

RIMS = [f'rim{i}{j}' for i in range(2) for j in range(2)]
scene = dict(
    title='Put the white phone screen up in the clear case. Press it down until all four corners are under the lip, then let go.',
    task='fit_phone_case', hands=2,
    objects=[
        dict(name='phone', model='white_smartphone', at=[.025, .26, .0001], yaw=-15, **loose('metal', .145)),
        dict(name='case', model='clear_phone_shell', at=[0, .07, .0001], **loose('rubber', .027),
             joints={n: dict(mass=.0013, friction=0., damping=.00018, stiffness=.14, rest=0., mu=.45) for n in RIMS}),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(.05, -.19, .45), target=(.01, .16, .015), fov=39),
           dict(eye=(-.22, -.12, .16), target=(0, .07, .014), fov=34)])


def success(r):
    p = r.points('phone', 'case')
    # Innermost point along each retaining edge, transformed to phone coordinates.
    tips = np.array([r.local(t + a @ [0, -.0032, .0098], 'phone')
                     for a, t in (r.frame('case/'+n) for n in RIMS)])
    return dict(seated=p[:, 2].min() > .001 and p[:, 2].max() < .0113,
                inside=abs(p[:, 0]).max() < .071 and abs(p[:, 1]).max() < .0348,
                screen_up=r.frame('phone')[0][2, 2] > .95,
                retained=np.all(abs(tips[:, 1]) < .034) and np.all(tips[:, 2] > .009),
                released=r.released('phone', 'case'), still=max(r.speed('phone'), r.speed('case')) < .03,
                high_mm=p[:, 2].max()*1000, overlap_mm=(.034-abs(tips[:, 1]).max())*1000)


def demo():
    def pose(time, x, y, z, yaw, gap):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        return time, (x, y, z), np.array([[-s, -c, 0], [c, -s, 0], [0, 0, 1]]), gap

    def take(t, z, gap=.080):
        return pose(t, .025, .26, z, -15, gap)

    def place(t, z, gap=.008):
        return pose(t, 0., .07, z, 0., gap)

    pick = [pose(0., .17, .185, .17, -15, .080), take(.65, .12), take(1., .04),
            take(1.45, .0093), take(1.7, .0093), take(2., .0093, .063), take(2.25, .0093, .063),
            take(2.8, .065, .063), place(4.1, .065, .063), place(4.7, .023, .063), place(4.95, .023, .063),
            place(5.25, .023, .080), place(5.65, .085, .080)]

    # Lean the wrists away from one another while the tips press both ends.
    def press(s):
        tilt = np.radians(28)*s
        c, h = np.cos(tilt), np.sin(tilt)
        rot = np.array([[0, -c, h], [s, 0, 0], [0, h, c]]) @ np.diag([1, s, 1])

        def end(t, x, z, gap=.012):
            return t, (s*x, .07, z), rot, gap

        start = pick if s == 1 else [end(0, .19, .15), end(5.65, .19, .15)]
        return path(start + [end(6.5, .108, .101), end(7., .048, .050),
                             end(7.5, .048, .021), end(7.8, .048, .018),
                             end(8.1, .048, .018), end(8.7, .135, .118)])

    return np.concatenate([press(1), press(-1)], axis=1)
