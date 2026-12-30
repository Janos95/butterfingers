"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-10/Mon_Jul_10_16%3A24%3A35_2023/recordings/MP4/23404442.mp4 | 0–4.067 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID IRIS+938130c4+2023-07-10-16h-24m-35s (rank 2203): on the granite counter of mug_off_mug a salt grinder stands on its foot, leaning, in a steel bowl; it is taken out and stood on the counter.
What happens: at 5.5-6.2 s a finger pad lands on the crown (here the hand is held up 4 mm by it, 46 N, then moves aside as the operator does), the jaws close on the crown at 9.8 s (50 mm), lift it over the rim and let go at 15.6 s
about 1 cm above the counter and 10 degrees askew; it rights itself. It ends 9 mm from where the video has it, (.750, .042) here and (.749, .037) there.
Measured: both room cameras fit (FINE); grinder top with both cameras, rays 0.3 mm apart; both bowls by circles through clicks on their rims (steel r 97 mm at z .137, pale r 85 mm at z .080). Counter, sink, wall and cupboards are those of
mug_off_mug, recorded five minutes later at the same counter, shifted by what the cameras say; that sim is unchanged.
Guesses: all weights; the depth of the bowls inside; the second jar leans in the bowl where it came to rest. The crown is clear plastic in reality, here pale and solid. Cloth, cream flask, pan, paper cup, saucer, soap
and the cup with the picture stand fixed.
What else the table can carry: put the grinder back into a bowl, the green bottle or the mug to another side, the grinder beside either bowl.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP, YAW = .0148, -11.3                                  # as in mug_off_mug, five minutes later at the same counter
BOWL = (.5769, .2234)

scene = dict(
    title='Take the salt grinder with the red label out of the steel bowl and stand it on the counter', task='bottle_out_of_steel_bowl', exposure=.3,
    then=dict(seconds=1., move=(0, 0, 0)),
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0503, full=True, points=.005))),
    objects=[
        dict(name='room', model=('seasonings_counter', dict(ground=-.838-TOP)), at=[0, 0, TOP], yaw=YAW),
        dict(name='grinder', model='salt_grinder', at=[.5549, .2144, .0174], quat=[.0110, -.0070, .9770, -.2130], **loose('plastic', .19)),
        dict(name='steel_bowl', model='seasonings_steel_bowl', at=[*BOWL, TOP+.0003], **loose('metal', .30)),
        dict(name='spice', model='spice_bottle', at=[.6139, .1934, .0343], quat=[-.4195, -.2640, -.0513, .8669], **loose('plastic', .11)),
        dict(name='pale_bowl', model='seasonings_pale_bowl', at=[.5813, .0181, TOP+.0003], **loose('glaze', .38)),
        dict(name='green_bottle', model='seasonings_green_bottle', at=[.6348, -.1472, TOP+.0003], yaw=150, **loose('plastic', .55)),
        dict(name='mug', model='white_tall_mug', at=[.8055, -.1616, TOP+.0003], yaw=185, **loose('glaze', .36)),
        dict(name='holly_cup', model='holly_cup', at=[.9080, -.1010, TOP+.0003], yaw=125),
        dict(name='things', model='seasonings_counter_things', at=[0, 0, TOP]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('bottle_out_of_steel_bowl'),
)


def success(r):
    p, c, bowl = r.points('grinder'), r.frame('grinder')[1], r.frame('steel_bowl')[1]
    moved = lambda n: np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1])
    return dict(on_counter=-.002 < p[:, 2].min()-TOP < .003, upright=r.tilt('grinder') < 5, out_of_bowl=np.linalg.norm(c[:2]-bowl[:2]) > .125, put_down=r.falls('grinder') < 1.3, still=r.speed('grinder', last=.5) < .02,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, bowl_stays=moved('steel_bowl') < .06 and r.tilt('steel_bowl') < 30,
                jar_stays=np.linalg.norm(r.frame('spice')[1][:2]-bowl[:2]) < .080 and r.points('spice')[:, 2].min() < bowl[2]+.040,
                others_stay=all(moved(n) < .06 and r.tilt(n) < 30 for n in ('pale_bowl', 'green_bottle', 'mug')))
