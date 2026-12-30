"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0014/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=16573.800,16596.280 | 16573.800–16596.280 s | Licence: CC BY 4.0

Put the inner pot into the rice cooker, then the steamer tray into the pot. Recording: hifi4_put_the_inner_pot_and_the_steamer_tray_into_the_rice_cooker__0014_1131, 3 to 20.5 s, one hand.

Measured, by a fit of the wrist camera to the hand path while the hand waits over the cooker (13 pictures, .6 pixels), and by the head's camera for the table:
pot 137 mm high, its rim 113.4 mm in radius (+-4) with a step at 107.6 and a ledge down to 104.6; it stands 191 mm above the table in the cooker, 3.5 mm of play on each side in the mouth.
Tray 106.8 mm in radius, so .8 mm of play on each side in the step, on a ledge 3 mm wide: that decides. Its rim is 6 mm wide and does not bend in the film. The wall of the pot reads .7 to 2.2 mm in the jaws, 2 is taken.
Weights are computed (pot .58 kg aluminium, tray .115 kg) or guessed (cooker 2.7 kg), friction is guessed. How deep the ledge lies (5.5 mm) and the feet of pot and cooker are guesses too, and so is the pattern of the holes.

THE PATH IS OURS, not the recorded one: the person holds the pot with soft wide pads. Here it hangs 8 degrees askew in the jaws, the tray 17.
The pot is gripped right under its lip and let go 22 mm above its seat: any lower and the outer finger stands on the cooker's mouth. The tray goes in with its far edge first.
The Franka lets go of the pot 4 mm further to the left than the glove hand (rice_cooker_pot_tray.npz), because the pot hangs otherwise in its jaws; else the two paths are the same.
"""
import numpy as np

from engine.materials import hinge, loose

POT, TRAY, COOKER = (-.233, .345), (-.419, .1445), (.210, .289)
FLOOR = -.74

scene = dict(
    title='Put the black inner pot into the rice cooker, then lay the white steamer tray with the holes flat onto the ledge inside the rim of the pot', task='hifi4_put_the_inner_pot_and_the_steamer_tray_into_the_rice_cooker__0014_1131', exposure=.6, clearance=.8,
    objects=[
        dict(name='pot', model='rice_pot', at=[*POT, 0], **loose('metal', .58)),
        dict(name='tray', model='white_tray', at=[*TRAY, 0], yaw=15, **loose('plastic', .115)),
        dict(name='cooker', model='rice_cooker', at=[*COOKER, 0], yaw=4, **loose('plastic', 2.7), joints={'lid': {**hinge(.70, .27), 'stiffness': .5, 'rest': 2.4}}),
        dict(name='oil', model='oil', at=[-.080, .441, 0], yaw=-15, **loose('plastic', .24)),
        dict(name='plant', model=('potted_plant', dict(r=.030, height=.055, spread=.050)), at=[-.255, .538, 0], **loose('glaze', .20)),
        dict(name='cake', model='cake', at=[.470, .395, 0], yaw=200, **loose('glaze', .33)),
        dict(name='table', model=('table', dict(x0=-.60, x1=.62, y0=-.08, y1=.62, white=True)), at=[0, 0, 0], yaw=1),
        dict(name='grey_chair', model=('shell_chair', dict(rgb=(.46, .48, .48))), at=[-.80, .62, FLOOR], yaw=50),
        dict(name='near_chair', model=('shell_chair', dict(rgb=(.46, .48, .48))), at=[-.42, -.32, FLOOR], yaw=170),
        dict(name='black_chair', model=('shell_chair', dict(rgb=(.05, .05, .055))), at=[-.02, .98, FLOOR], yaw=5),
        dict(name='office_chair', model='office_chair', at=[-.95, 1.6, FLOOR], yaw=20),
        dict(name='room', model=('work_hall', dict(floor='concrete', back='white')), at=[0, 0, 0], yaw=2),
    ],
    views=[dict(eye=(.10, -.75, .85), target=(-.05, .25, .08), fov=60), dict(eye=(.62, -.35, .62), target=(.10, .28, .12), fov=52)],
)


def success(r):
    p, t = r.points('pot', 'cooker'), r.points('tray', 'pot')
    lip, rim = p[np.linalg.norm(r.points('pot', 'pot')[:, :2], axis=1) > .110], t[np.linalg.norm(r.points('tray', 'tray')[:, :2], axis=1) > .105]
    hand = r.frame('hand')[1]
    return dict(pot_in_cooker=np.abs(lip[:, 2]-.1872).max() < .008 and np.linalg.norm(lip[:, :2].mean(0)) < .010,         # its lip lies on the mouth all round: 183.5 to 191 mm above the table
                tray_in_pot=rim[:, 2].min() > .1300 and rim[:, 2].max() < .1385 and np.linalg.norm(rim[:, :2].mean(0)) < .005,         # its rim lies on the ledge (131.5 mm) all round
                cooker_stands=r.tilt('cooker') < 3, still=max(r.speed('pot'), r.speed('tray')) < .03,
                released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in ('pot', 'tray')) > .05)
