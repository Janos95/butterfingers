"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-03/Wed_Jan__3_14%3A00%3A43_2024/recordings/MP4/28451778.mp4 | 4.47–6.15 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a lying measuring jug by its rim and stand it upright on a pot holder. Recording: DROID TRI+52ca9b6a+2024-01-03-14h-00m-43s (a person teleoperates a Franka, CC-BY 4.0).

A milky one-litre jug lies on its side on a pine chest, its mouth towards the front left, its handle resting on a black bag of popcorn. One jaw goes into the mouth, one stays outside; as they close on the rim (20.0 to 21.0 s
of the recording, 2.1 to 3.1 s here) the jug comes up from its side, is lifted at 21 s, carried 20 cm to the front right and set down on the grey pot holder at 23.5 s, let go at 24.0 s.
Only the third grip of the recording is played, from 17.9 s on, when the jaws are open and the jug lies still; the kept path is unchanged. Before that the hand lifts the upside-down jug by its handle, sets it down again and
tips it over: left out, as how it falls and rolls is chance.
Measured in both room cameras: size (foot 103 mm, mouth 128 mm, 119 mm high) and both places of the jug from rim, outline, spout and handle at once, lying and standing (1 to 5 pixels); the chest's top at .0918 and the pot
holder 13 mm thick from the same fit; chest and board from their edges; it is the chest, jug and room of bottle_upright, built longer here. The jug starts where it comes to rest by itself (settled state, 3 degrees from
the measured pose). Guessed: weight .11 kg (its surface times 2 mm), wall 2.2 mm, the bag as one stiff pillow just high enough for the handle; spoon, avocado and sweets are left out. Friction from engine/materials.py.
For the Franka, approach from the mouth along the wall, one finger inside and the other outside. Turn the jug up in the air, then lower it onto the pad.
This is our own path. The unchanged Robotiq recording still grips the rim obliquely here, unlike the real soft pads that let it swing flat.
Weak: the pot holder is soft in reality and stiff here, so the arm presses on it for a moment as it sets the jug down. The renderer has no clear plastic: the jug is drawn milky and solid.
"""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

TOP, CORNER, YAW = .0918, (.245, -1.248), -87.           # the chest: height of its top, front right corner, turn
PAD, THICK = (.379, .098), .0132

scene = dict(
    start_over='path first',
    title='Stand the milky measuring jug upright on the grey pot holder', task='jug_onto_pot_holder', exposure=-.3,
    arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.0024, full=True, points=.005))),
    objects=[
        dict(name='jug', model='jug', at=[.5077, .2059, .1429], quat=[-.2633, -.6103, -.3874, .6388], **loose('plastic', .11)),
        dict(name='pot_holder', model=('square_pot_holder', dict(size=.190)), at=[*PAD, TOP+.0001], yaw=3.8),
        dict(name='snack', model=('small_snack_bag', dict(size=(.130, .080, .0538), main=(.02, .02, .02), spot=(.75, .60, .08))), at=[.585, .303, TOP+.0002], yaw=-43),
        dict(name='remote', model='black_remote', at=[.405, .483, TOP+.0002], yaw=-85),
        dict(name='things', model='chest_things', at=[*CORNER, TOP], yaw=YAW),
        dict(name='chest', model='pine_top', at=[*CORNER, TOP], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.94)), at=[0, 0, 0]),
        dict(name='room', model=('chest_room', dict(ground=-.94)), at=[*CORNER, TOP], yaw=YAW),
    ],
    views=views('jug_onto_pot_holder'),
)


def success(r):
    j, a = r.points('jug'), np.radians(3.8)
    d = r.track('jug')[-1][:2]-PAD
    x, y = np.cos(a)*d[0]+np.sin(a)*d[1], np.cos(a)*d[1]-np.sin(a)*d[0]
    return dict(upright=r.tilt('jug') < 5, on_pot_holder=abs(x) < .095 and abs(y) < .095 and -.003 < j[:, 2].min()-TOP-THICK < .004, put_down=r.falls('jug') < 1., still=r.speed('jug') < .03,
                released=np.linalg.norm(j-r.frame('hand')[1], axis=1).min() > .025, x_mm=1e3*x, y_mm=1e3*y)
