"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0257/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=417.24,440.8 | 417.24–440.8 s | Licence: CC BY 4.0

Simple World Lab, episode 21. The right gripper exchanges two sprays, each with a
single cut end visible. Estimated against the open jaws: 29 cm sprays, 13 cm
vase with a 4 cm mouth. Masses, friction, wire stiffness and depth are guesses.
Two spring hinges approximate bending of the lower stem. The fabric blooms
and leaves are represented by their undeformed envelopes.
"""
import numpy as np
from engine.compile import mat_quat
from tools.run import path


def pitch(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def spray(name, at, angle):
    def flex(mass):
        return dict(mass=mass, stiffness=.36, damping=.003, friction=0., rest=0., mu=.55)
    return dict(name=name, model=('flower_spray', dict(pink=name == 'pink')),
                at=at, quat=mat_quat(pitch(angle)).tolist(), mass=.023, friction=.65,
                dense=dict(wrapped_wire=1., foliage=.09, silk0=.028, silk1=.028, pollen=.12),
                joints=dict(bend=flex(.004), tip=flex(.004)))


scene = dict(
    title='Take the white flowers out of the vase and lay them on the table to its left. Put the pink flowers stem first in the vase. Leave the vase upright in place and let go.',
    task='change_flowers', exposure=1.3,
    objects=[
        dict(name='vase', model='bud_vase', at=[0, .425, .0001], mass=.255, friction=.42),
        spray('white', [0, .425, .0093], 0),
        spray('pink', [.235, .258, .0052], -76),
        dict(name='table', model='watch_desk', at=[0, .41, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.32, -.39, .63), target=(0, .415, .126), fov=50),
           dict(eye=(-.52, -.10, .405), target=(0, .415, .126), fov=56)],
)


def success(r):
    bottom = r.points('pink/tip', 'vase')
    white = r.points('white')
    return dict(white_left=white[:, 0].max() < r.frame('vase')[1][0]-.04,
                laid_down=white[:, 2].min() < .01 and abs(r.frame('white')[0][2, 2]) < .55,
                inserted=bottom[:, 2].min() < .03 and np.linalg.norm(bottom[:, :2], axis=1).max() < .039,
                pink_up=r.tilt('pink') < 32, vase_up=r.tilt('vase') < 12,
                in_place=np.linalg.norm(r.track('vase')[-1]-r.track('vase')[0]) < .06,
                still=max(r.speed(k) for k in ('white', 'pink', 'vase')) < .03,
                released=r.released('pink', 'white', 'vase'))


def demo():
    up, flat = pitch(90), pitch(14.5)
    open_gap, hold = .055, .0125
    neck = np.array([0, .425, .169])
    left = np.array([-.227, .415, .048])
    right = np.array([.235, .413, .0414])
    return path([
        (0, (.115, .20, .25), pitch(52), open_gap),
        (1., (0, .32, .169), up, open_gap),
        (1.7, neck, up, open_gap), (2.14, neck, up, hold), (2.35, neck, up, hold),
        (3.45, (0, .425, .335), up, hold),
        (4.2, (-.16, .425, .33), up, hold),
        (5.45, (-.227, .415, .166), flat, hold),
        (6.35, left, flat, hold), (6.79, left, flat, open_gap),
        (7.65, (-.227, .37, .239), flat, open_gap),
        (8.55, (0, .34, .245), flat, open_gap),
        (9.55, (.235, .38, .174), flat, open_gap),
        (10.45, right, flat, open_gap), (10.89, right, flat, hold), (11.1, right, flat, hold),
        (12., (.235, .413, .196), flat, hold),
        (13.45, (.151, .425, .34), up, hold),
        (14.45, (0, .425, .337), up, hold),
        (15.7, (0, .425, .181), up, hold), (16.14, (0, .425, .181), up, open_gap),
        (17., (0, .26, .181), up, open_gap),
        (18., (.15, .197, .24), pitch(50), open_gap)])
