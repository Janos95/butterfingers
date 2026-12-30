"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-11/Tue_Jul_11_13%3A39%3A05_2023/recordings/MP4/23404442.mp4 | 0–3.8 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move a pot with a wooden spoon in it from the middle of the stove to its front left coil. Recording: DROID IRIS+226b9f35+2023-07-11-13h-39m-05s (16.2 s; a person teleoperates a Franka,
CC-BY 4.0; its texts: "Move object into or out of container", in the list of recordings "Place the pot on the front left plate of the stove").

The jaws close on the pot's rim, one finger inside (5.2 to 5.9 s), and push the pot 3 cm aside while they close; they lift it 1 cm, carry it 21 cm to the left and set it on the coil (12.5 s);
they open at 14.0 s. Hand, pot (r 112 mm) and stove are those of glass_lid_off, one day later: the arm's table stood 11.5 cm lower. Stove: four coils in both room cameras
(1 to 7 px) and its corners (1 cm); pot: rim circles before, during and after the grip (1 to 5 px); spoon: both ends of what shows of its handle, laid into the pot by its shape.
The pot stands on the enamel at the start. In the video the pot ends with its middle at (.561, .116), here at (.557, .110).
Guesses: masses (pot .95, spoon .045 kg), friction of steel, the spoon's underside, the oven, jug and machine on the left counter, the tools in the holder (fixed), what lies on the right one.
The lid's glass is drawn solid.
`ready --physics` DOUBTFUL: friction x1.5: 0/8 (the pot then ends 10 mm nearer to the arm's middle, 37 mm from the coil's; the rule allows 35, the video ends 19 mm off)."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import MU, loose

UP = .115                                                 # the stove's zero above the arm's foot
STOVE, YAW = (.3805, -.0705), -3.3
POT, TURN = (.5410, -.0900), 14.3

scene = dict(
    title='Move the pot with the spoon to the front left burner of the stove', task='pot_to_front_burner', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0055, full=True, points=.005))),
    objects=[
        dict(name='pot', model='copper_pot_dense', at=[*POT, UP-.019+.0004], yaw=TURN, mass=.95, friction=MU['metal']),
        dict(name='spoon', model='olive_spoon', at=[.4679, -.2370, .2535], quat=[-.13854, .22359, .50815, .82012], **loose('wood', .045)),
        dict(name='kitchen', model=('round_stove', dict(ground=-.838)), at=[*STOVE, UP], yaw=YAW),
        dict(name='stand', model=('black_low_stand', dict(ground=-.7228)), at=[0, 0, 0]),
    ],
    views=views('pot_to_front_burner'), real={'pot': .015},
)


def success(r):
    p, c, s = r.points('pot'), r.frame('pot')[1], r.points('spoon')
    x, y = r.local(c[None], 'kitchen')[0][:2]             # from the middle of the stove's front edge
    return dict(on_burner=np.hypot(x-.1695, y-.2155) < .035 and p[:, 2].min() > UP-.0125, upright=r.tilt('pot') < 4, spoon_in_pot=np.linalg.norm(s[s[:, 2].argmin()][:2]-c[:2]) < .11, put_down=r.falls('pot') < 1., still=r.speed('pot', last=.5) < .02,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03)
