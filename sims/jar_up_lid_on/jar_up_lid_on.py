"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-25/Wed_Oct_25_15%3A20%3A21_2023/recordings/MP4/20252535.mp4 | 0–8.05 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand a lying spice jar up and lay a round lid on it. Recording: DROID TRI+52ca9b6a+2023-10-25-15h-20m-21s (34.3 s; a person teleoperates a Franka, CC-BY 4.0).

The hand takes the lying square glass jar across its body (jaws shut 4.8 to 5.2 s, 43 mm), lifts it, turns it upright and stands it on the towel (jaws open 12 s). Then it reaches for the small grey lid that lies
flat on the towel: three tries, 19.0 to 23.8 s, before it lies in the jaws (44 mm); it goes up, over the jar and down on the jar's sifter cap (jaws open 33.8 s). The recording ends there; the hand waits 1 s more.
Measured in both room cameras: the jar by its corners, the lid as a circle (r 22 mm, 8 mm high), the towel, what stands around by single points. The room is that of the other sims of that day.
The towel's height is NOT as measured: the cameras put its face at -.064 (beads, mug and holder give -.064 to -.070). There the fingers of the recorded hand press 4 to 6 mm into it, which the real towel, soft
and 4.5 mm thick on wood, allows and the hard board here does not: the lid falls off. At -.067 it ends 15 mm beside the cap's middle, at -.0705 (third try) all passes. So the table stands up to 6.5 mm too low.
Guesses: masses (jar with spice .14 kg, lid 20 g), the lid's underside (a flat plate with an edge; it lies on the cap, it is not screwed), friction. Mug, bowls, cables and the clock radio are fixed."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0705                                             # the towel's face
WOOD = TOP-.0045                                         # the table's top under it
FLOOR = WOOD-.742
JAR, WAY = (.3171, .1291), -23.8                         # the lying jar: middle of its base, the way to its cap
LID = (.3238, .0128)
CAP = .0985                                              # height of the jar with its sifter cap


def lying(deg):
    from engine.compile import mat_quat
    a = np.radians(deg)
    z, y = np.array([np.cos(a), np.sin(a), 0]), np.array([0, 0, 1.])
    return mat_quat(np.column_stack([np.cross(y, z), y, z])).tolist()


scene = dict(
    title='Stand the square spice jar up, then put the round grey lid on top of it', task='jar_up_lid_on', exposure=.1,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0434, full=True, points=.005))),
    objects=[
        dict(name='room', model='dining_doors', at=[0, 0, WOOD]),
        dict(name='table', model='brown_dining_table', at=[.089, -.380, WOOD], yaw=-10.7),
        dict(name='towel', model='table_towel', at=[.089, -.380, WOOD], yaw=-10.7),
        dict(name='jar', model='dining_spice_jar', at=[*JAR, TOP+.0222], quat=lying(WAY), **loose('glass', .14)),
        dict(name='lid', model='flat_jar_lid', at=[*LID, TOP+.0002], **loose('metal', .020)),
        dict(name='things', model='towel_things', at=[0, 0, WOOD]),
        dict(name='radio', model='clock_radio', at=[.8120, .4240, WOOD+.0002], yaw=209),
        dict(name='stand', model=('robot_stand', dict(ground=FLOOR)), at=[0, 0, 0]),
    ],
    views=views('jar_up_lid_on'),
    then=dict(seconds=1., move=(0, 0, 0)),
)


def success(r):
    jar, lid = r.frame('jar')[1], r.frame('lid')[1]
    return dict(jar_up=r.tilt('jar') < 5 and abs(jar[2]-TOP) < .008, lid_on_jar=np.linalg.norm(lid[:2]-jar[:2]) < .012 and abs(lid[2]-jar[2]-CAP) < .003, lid_flat=r.tilt('lid') < 4,
                put_down=r.falls('jar') < 1. and r.falls('lid') < 1., still=max(r.speed(n, last=.4) for n in ('jar', 'lid')) < .02,
                hand_clear=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03)
