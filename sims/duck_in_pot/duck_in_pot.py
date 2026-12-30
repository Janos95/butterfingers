"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-07-14/Fri_Jul_14_17%3A14%3A35_2023/recordings/MP4/22008760.mp4 | 0–1.567 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the orange rubber duck into the steel pot. Recording: DROID AUTOLab+84bd5053+2023-07-14-17h-14m-35s (a person teleoperates a Franka, CC-BY 4.0).

The duck stands beside the pot with its beak towards the robot; the jaws take it round its body (3.8 s, 38 mm by the recording), lift it over the rim and let go inside the pot (5.2 s).
Measured: pot from its rim and its foot in both room cameras (1 to 2 px), duck from both room cameras and from the closing jaws, table height from the pot's foot, the table's long edges in both cameras.
The Franka's path is ours, not the recorded one: along that its wide palm comes down on the pot's rim. It does the same, the duck lifted over the rim and let go 4 to 5 cm above its last place, but takes it at the head
(23 mm wide; the recorded hand holds the body, 38 mm), so that the palm stays 2 cm clear of the rim; the pot does not move (0.1 mm).
Guesses: masses (duck 25 g, hollow rubber; pot 180 g), the room behind the curtain.
The duck is one firm body with a flat spot below; the real one is soft rubber."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0315, -.0690, .1248, -.00175, -.98517, -.17138, .00779], 356.5, 0.       # AUTOLab's wrist camera, fitted on five recordings
TABLE = -.038
POT = [.5338, .1950]

scene = dict(
    title='Put the orange rubber duck into the pot', task='duck_in_pot', exposure=.7,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0380, full=True, points=.005))),
    objects=[
        dict(name='duck', model=('rubber_duck', dict(length=.058)), at=[.549, .0535, TABLE+.0003], yaw=192., **loose('rubber', .025)),
        dict(name='pot', model=('tall_pot', dict(height=.0612, handle=.0508)), at=[*POT, TABLE+.0003], yaw=31., **loose('metal', .180)),
        dict(name='dumbbell', model='toy_dumbbell', at=[.5455, -.1410, TABLE+.0003], yaw=-68., **loose('plastic', .030)),
        dict(name='bench', model=('ring_sorting_bench', dict(ground=-.70-TABLE)), at=[.318, -.530, TABLE], yaw=4.1),
        dict(name='stand', model='ring_sorting_stand', at=[0, 0, 0]),
        dict(name='room', model=('ring_sorting_room', dict(fringe=((1.02, -1.05), (.84, 1.45)), stool=None, cabinet=None, chairs=((.1, -1.6, 80), (1.9, 1.4, 60)))), at=[0, 0, 0]),
    ],
    views=views('duck_in_pot'),
)


def success(r):
    p, q, t = r.points('duck', of='pot'), r.points('duck'), r.track('pot')
    return dict(in_pot=bool(np.hypot(*p[:, :2].T).max() < .0460 and p[:, 2].min() < .020 and p[:, 2].min() > -.001),
                put_down=r.falls('duck') < 1.6,                                   # the recording lets go with the duck 4 cm above the pot's floor
                pot_stays=np.linalg.norm(t[-1]-t[0]) < .06 and r.tilt('pot') < 30, still=max(r.speed('duck'), r.speed('pot')) < .03,
                released=np.linalg.norm(q-r.frame('hand')[1], axis=1).min() > .04,
                pot_moved_mm=1e3*np.linalg.norm(t[-1]-t[0]))
