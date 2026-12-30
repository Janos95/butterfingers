"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-19/Wed_Jul_19_17%3A32%3A21_2023/recordings/MP4/25455306.mp4 | 0–7.867 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A wooden spatula with a yellow silicone blade leans in a mint-green mixing bowl with four toy fries; the hand takes it by the shaft, stirs for twenty seconds and lets go of it in the bowl. The first stir.

Rebuilt from DROID PennPAL+acda9df3+2023-07-19-17h-32m-21s (CC-BY 4.0), a speckled kitchen counter: 7.5 s the jaws shut on the shaft, 9 to 29 s round and round, the blade pushes bowl and fries about, 30 s the hand opens
and the spatula falls against the rim. Ours does the same; the bowl moves 9 cm. The rule counts the way of the blade as seen from the bowl (.97 m here, .5 asked), so pushing the bowl about is no stirring. Who lets go
after half a metre and leaves everything in the bowl has done it too: `an earlier replay` says "passes: drop" for that reason.
Cameras: wrist camera and both room cameras fitted together to the bowl's rim and foot and to the spatula's corners in several frames, 1 to 3 px, the blade's far corners up to 9 px.
Path: recorded, no option needed; the counter's slope (.0181 along x, -.0039 along y) is that of this recording.
Bowl, spatula and fries begin where they came to rest in the sim from the places clicked in the pictures.
Guessed: weights (bowl 140 g, spatula 45 g, a fry 7 g), the fries' thickness, what the walls hide. The silicone blade is stiff here.
Outside camera: found with `tools.view --exact`, behind the arm's shoulder, high enough to look into the bowl; the quick search chose a place from which the bowl's own wall hides the fries.
`ready --physics` DOUBTFUL: friction x1.5: 3/8; else 31 of 32 (start), 32 of 32 (hand and Franka at 3 mm)."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0322, -.0747, .1401, .00025, .98802, .15428, .00207], 370.1, 0.
TOP = .0417                                              # the counter
BOWL = (.5582, .0989)
SPATULA = (.4793, -.0802, .2079), (-.1738, .2252, .5138, .8094)     # clicked in three cameras, then left to lie down by itself
MIDDLE = np.array([.2505, 0, -.004])                      # of the blade, in the spatula's frame
FRIES = 'fry_a', 'fry_b', 'fry_c', 'fry_d'
LYING = (((.5523, .1226, .0471), (.0479, -.0230, .9631, .2638)), ((.5511, .1073, .0452), (.0042, -.0106, .9637, .2669)),
         ((.5439, .0950, .0453), (.0107, -.0025, .9580, .2866)), ((.5368, .0810, .0466), (.0434, .0995, .9526, .2842)))


scene = dict(
    title='Stir the fries in the green bowl with the spatula and leave it in the bowl', task='stir_fries', exposure=.62,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0150, full=True, points=.005))),
    objects=[
        dict(name='bowl', model='mint_mixing_bowl', at=[*BOWL, TOP], **loose('plastic', .140)),
        dict(name='spatula', model='silicone_spatula', at=list(SPATULA[0]), quat=list(SPATULA[1]), **loose('wood', .045)),
        *(dict(name=n, model=('toy_fry', dict(length=.050, w=.013)), at=list(p), quat=list(q), **loose('plastic', .007)) for n, (p, q) in zip(FRIES, LYING)),
        dict(name='kitchen', model='specked_kitchen', at=[0, 0, TOP], yaw=23.9),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('stir_fries'),
)


def success(r):
    ticks = range(0, len(r.states), 5)
    turn, at = zip(*(r.frame('bowl', i) for i in ticks))                    # everything below is seen from the bowl, so pushing the bowl about is no stirring
    seen = lambda name, p, i, k: (r.frame(name, i)[0] @ p+r.frame(name, i)[1]-at[k]) @ turn[k]
    way, last = 0., None                                                    # the way of the blade's middle inside the bowl, in steps over 5 mm (trembling does not count)
    for k, i in enumerate(ticks):
        p = seen('spatula', MIDDLE, i, k)
        inside = np.hypot(*p[:2]) < .083 and p[2] < .081
        if last is not None and inside and np.linalg.norm((p-last)[:2]) > .005:
            way += np.linalg.norm((p-last)[:2])
        if last is None or not inside or np.linalg.norm((p-last)[:2]) > .005:
            last = p if inside else None
    shift = {}
    for n in FRIES:
        q = np.array([seen(n, np.zeros(3), i, k) for k, i in enumerate(ticks)])
        shift[n] = np.linalg.norm(q-q[0], axis=1).max()
    in_bowl = lambda p: np.all((np.hypot(p[:, 0], p[:, 1]) < .083) & (p[:, 2] < .081) & (p[:, 2] > 0))
    return dict(stirred=way > .5, fries_moved=sum(v > .015 for v in shift.values()) >= 2, fries_in=all(in_bowl(r.points(n, 'bowl')) for n in FRIES),
                blade_in=bool(in_bowl(r.local(r.frame('spatula')[0] @ MIDDLE+r.frame('spatula')[1], 'bowl')[None])),
                bowl_stands=r.tilt('bowl') < 3 and abs(r.frame('bowl')[1][2]-TOP) < .003, still=max(r.speed(n) for n in ('spatula', 'bowl', *FRIES)) < .05,
                released=np.linalg.norm(r.points('spatula')-r.frame('hand')[1], axis=1).min() > .03, way_m=float(way), shift_mm=1e3*sorted(shift.values())[-2])
