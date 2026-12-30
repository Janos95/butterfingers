"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-07-28/Fri_Jul_28_15%3A09%3A09_2023/recordings/MP4/20521388.mp4 | 0–1.3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the can of corn. Recording: DROID RAIL+80edfcb1+2023-07-28-15h-09m-09s (a person teleoperates a Franka, CC-BY 4.0).

5.2 s: the jaws take the toy can across its body (64 mm); it is lifted 13 cm over the pot and the cloth, swings back and is put down between lid and cloth at 10.7 s.
Measured in the two room pictures (their cameras fitted anew to the arm's outline): the desk's corners and height, then every thing as a point on the desk or a circle at its rim, checked by drawing the model over both pictures (a few pixels off at most). The desk is taken as level; the fit says it may lean by up to 1.5 degrees.
The can is 64 mm wide and 56 mm high. The cloth is one stiff piece of 1 to 3 mm; the real can stands with one edge on it as well. Lid, pot and potato are loose and not touched.
Guesses: the weights, friction by material; the shelf at the side, clamps, chairs and the room are simplified."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

Z = -.1115                                                 # the desk's top

scene = dict(
    title='Put the can of corn down between the silver lid and the blue cloth', task='can_beside_lid', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0636, full=True, points=.005))),
    objects=[
        dict(name='can', model='corn_can', at=[.6155, .1775, Z+.0002], yaw=215, **loose('plastic', .06)),
        dict(name='lid', model=('small_lid', dict(n=48)), at=[.5438, .0826, Z+.0002], **loose('metal', .045)),
        dict(name='pot', model=('small_pot', dict(n=48)), at=[.6835, .0477, Z+.0002], yaw=-35, **loose('metal', .09)),
        dict(name='potato', model=('potato', dict(length=.0640, width=.0400, height=.0300)), at=[.4822, .1880, Z+.0002], yaw=192, **loose('plastic', .02)),
        dict(name='cloth', model=('corn_cloth', dict(outline=((.530, -.015), (.581, -.005), (.706, -.012), (.780, -.072), (.788, -.235), (.723, -.293), (.534, -.307), (.473, -.248), (.473, -.070)), mid=(.630, -.150), h=.004, seed=4, folds=1, flat=.35, rgb=(.04, .40, .78), pads=((.738, -.045, .0015, .045, -40), (.749, -.264, .0015, .045, 45), (.513, -.272, .0015, .045, -45), (.503, -.045, .0015, .045, 45)))), at=[0, 0, Z+.0002]),
        dict(name='desk', model=('walnut_desk', dict(size=(.450, .612), shelf=(.445, .640, .1365))), at=[0.4366, -0.335, Z], yaw=5.0),
        dict(name='stand', model='rail_stand_low', at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('can_beside_lid'),
)


def success(r):
    q, q0, l = r.frame('can')[1], r.frame('can', 0)[1], r.frame('lid')[1]
    return dict(beside_lid=.079 < np.linalg.norm((q-l)[:2]) < .115 and q[1] < l[1]-.030, before_cloth=q[1] > -.015, on_the_desk=abs(r.points('can')[:, 2].min()-Z) < .006, rests=settled(r, 'can'), was_elsewhere=q0[1] > .15, put_down=r.falls('can') < 1.3, still=r.speed('can') < .03,
                others_stand=max(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) for n in ('lid', 'pot', 'potato')) < .06,
                released=np.linalg.norm(r.points('can')-r.frame('hand')[1], axis=1).min() > .03)
