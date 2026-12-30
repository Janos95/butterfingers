"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0292/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5030.840,5043.640 | 5030.840–5043.640 s | Licence: CC BY 4.0

Take the green cup off the tray and hold it up. Scene after the recording hifi4_take_the_cup_out_of_the_cup_holder__0292_286, right hand.
Simple World Lab, HiFi-UMI-2K, episode 0292_286, head camera.

The six-sided cup stands on a grey-green tray on a small round table.
The demonstration is scripted. In the recording the jaws, as wide open as they go (55.5 mm), lean 45 degrees and the tapered cup wedges between their soft pads. Rigid pads touch the taper with one edge only and
push the cup out in front, with the path shifted by up to 25 mm in any direction and 20 mm in height. The script takes the same two flat sides from the same side and carries the cup to where the
recording has it at 9.2 s, but holds the hand nearly level and takes the cup 3 cm lower, where it is 48 mm wide,
with the jaws opened to 76 mm first, so that a cup standing 5 mm aside still goes between them.
Width of the cup between the jaws: 55.1 mm. Its height from four wrist frames (5 mm), its place along the fingers from the grip. Tray, table and tub from the head video, a fisheye: to 2 to 3 cm.
"""
import numpy as np

from engine.materials import loose
from tools.run import path

scene = dict(
    title='Take the green cup off the tray and hold it up', task='hifi4_take_the_cup_out_of_the_cup_holder__0292_286', exposure=1.,
    objects=[
        dict(name='cup', model='vanity_hex_cup', at=[-.0670, .4780, .0040], yaw=37.7, **loose('plastic', .045)),
        dict(name='tray', model='vanity_tray', at=[-.007, .530, .0003], yaw=-22, **loose('plastic', .33)),
        dict(name='tub', model=('board_tray', dict(size=(.100, .085, .055))), at=[.236, .600, .0003], yaw=15, **loose('plastic', .060)),
        dict(name='table', model=('vanity_round_table', dict(r=.300, ground=-.616)), at=[.068, .480, 0]),
        dict(name='chair', model='office_chair', at=[-1.10, .95, -.62], yaw=40),
        dict(name='desk', model=('block', dict(size=(.60, 1.3, .70), rgb=(.80, .81, .81))), at=[1.05, .10, -.6198], yaw=-25),
        dict(name='room', model=('storage_hall', dict(floor='concrete', x0=-2.4, x1=2.6, y0=-2.6, y1=3.2, left='brick', back='windows', right='plain')), at=[0, 0, .12]),
    ],
    views=[dict(eye=(-.62, .02, .50), target=(-.02, .45, .08), fov=50), dict(eye=(.62, .02, .50), target=(-.02, .45, .08), fov=50)],
)


def demo():
    def turned(yaw, down):                               # columns: across the jaws, up, against the fingers
        a, b = np.radians(yaw), np.radians(down)
        x, z = np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a)*np.cos(b), -np.cos(a)*np.cos(b), np.sin(b)])
        return np.column_stack([x, np.cross(z, x), z])
    hold, level, cup = turned(37.7, 18), turned(25, 0), np.array([-.067, .478, .004+.040])
    back = hold[:, 2]
    return path([(0, (.02, .20, .30), hold, .002), (1.6, cup+.13*back, hold, .0760), (2.8, cup, hold, .0760), (3.4, cup, hold, .0470), (3.6, cup, hold, .0470), (4.8, cup+[0, 0, .13], hold, .0470),
                 (6.2, (.052, .313, .345), level, .0470), (7.2, (.052, .313, .365), level, .0470)])


def success(r):
    z = r.points('cup')[:, 2]
    n = np.linalg.norm(r.points('cup', 'hand'), axis=1).argmin()                # the point of the cup nearest to the hand: the cup may swing in the grip, it may not slip
    return dict(lifted=z.min()-r.points('cup', i=0)[:, 2].min() > .03, held=np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min() < .06, firm=np.ptp([r.points('cup', 'hand', i)[n] for i in range(-50, 0)], axis=0).max() < .006,
                slow=r.speed('cup') < .5, tray_stays=np.linalg.norm(r.track('tray')[-1]-r.track('tray')[0]) < .06, low_m=float(z.min()))
