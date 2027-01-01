"""Source: https://huggingface.co/datasets/TacVerse/xtac-umi-g1-press-rubber-plug/resolve/main/videos/observation.images.head_right/chunk-000/file-002.mp4#t=94.333,187.133 | 94.333–187.133 s | Licence: CC BY-SA 4.0

TacVerse episode 20. Press four grey rubber stoppers into glass vials clamped in a vise.
Estimated against an assumed 26 mm stopper head: 29 mm bottles, 198 mm vise,
15 mm stems. The bore, depth, mass, friction and compression are guesses.
The vise and the glass it clamps are fixed together. Two sectors of the rubber
bead slide against springs, about 2 N per side at half a mm compression.
The scripted wrist turns the three sideways stoppers in one grasp in place of
the handoffs in the recording. The closed fingers finish each press.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from engine.compile import mat_quat
from engine.materials import loose
from tools.run import path

SPRING = dict(mass=.00055, friction=0., damping=2.5, stiffness=4000., rest=0., mu=.9)
NAMES = ['one', 'two', 'three', 'four']
MOUTHS = np.array([[-.05, .04+.029*(1.5-i), .075] for i in range(4)])
LEAN = 90-np.degrees(np.arctan2(5.55, 13.5))


def turn(axis, angle):
    return Rotation.from_euler(axis, angle, degrees=True).as_matrix()


def start(i):
    if not i:
        return np.array([.094, -.139, .0001]), np.eye(3)
    R = turn('z', [0, 26, 19, -9][i]) @ turn('y', LEAN)
    return np.array([[0, .036, -.030, -.102][i], [-.139, -.140, -.137, -.139][i],
                     .00745*R[0:2, 2].dot(R[0:2, 2])**.5-.002*R[2, 2]+.0001]), R


scene = dict(
    title='Press one grey rubber stopper into each of the four glass vials in the vise. Seat all four flat against the rims, narrow ends inside, then withdraw the hand.',
    task='stopper_vials',
    objects=[dict(name=n, model='vial_stop', at=start(i)[0].tolist(), quat=mat_quat(start(i)[1]).tolist(),
                  joints=dict(near=SPRING, far=SPRING), **loose('rubber', .006))
             for i, n in enumerate(NAMES)] + [
        dict(name='vise', model='vial_vise', at=[-.05, .04, 0], friction=.4),
        dict(name='table', model='slot_white_table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(-.25, .315, .47), target=(0, -.036, .033), fov=43),
           dict(eye=(-.36, -.14, .25), target=(-.025, -.015, .045), fov=49)])


def success(r):
    seated = set()
    for name in NAMES:
        R, tip = r.frame(name)
        centre = tip+.015*R[:, 2]
        dist = np.linalg.norm(MOUTHS[:, :2]-centre[:2], axis=1)
        # Entire underside of the flange within 1.5 mm of the lip.
        if min(dist) < .002 and R[2, 2] > 0 and abs(centre[2]-.075)+.013*np.linalg.norm(R[:2, 2]) < .0015:
            seated.add(int(np.argmin(dist)))
    return dict(all_four=len(seated) == 4, seated=len(seated),
                still=max(r.speed(n) for n in NAMES) < .02, released=r.released(*NAMES))


def demo():
    keys = []
    def go(dt, p, R, gap):
        keys.append(((keys[-1][0] if keys else 0)+dt, p, R, gap))

    down = np.eye(3)
    for i, mouth in enumerate(MOUTHS):
        tip, R = start(i)
        grip = tip+.0185*R[:, 2]
        relative = turn('y', -33) @ turn('z', -90) if i else down
        pick = R @ relative
        place = turn('z', 90) @ relative if i else down
        go(.86, grip+[0, 0, .125], pick, .040)
        go(.59, grip+[0, 0, .024], pick, .040)
        go(.32, grip, pick, .040)
        go(.16, grip, pick, .040)
        go(.23, grip, pick, .020)
        go(.18, grip, pick, .020)
        go(.55, grip+[0, 0, .105], pick, .020)
        go(1.16, mouth+[0, 0, .085], place, .020)
        go(.45, mouth+[0, 0, .025], place, .020)
        seat = mouth+[0, 0, .0125]
        go(.35, seat, place, .020)
        go(.16, seat, place, .020)
        go(.24, seat, place, .040)
        go(.14, seat, place, .040)
        go(.34, mouth+[0, 0, .055], place, .040)
        go(.62, mouth+[0, 0, .042], down, .001)
        go(.29, mouth+[0, 0, .024], down, .001)
        go(.32, mouth+[0, 0, .0153], down, .001)
        go(.22, mouth+[0, 0, .0153], down, .001)
        go(.48, mouth+[0, 0, .089], down, .010)
    go(.85, [.17, -.06, .18], down, .042)
    return path(keys)
