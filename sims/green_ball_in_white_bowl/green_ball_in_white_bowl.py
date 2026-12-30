"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-08-23/Wed_Aug_23_21%3A26%3A53_2023/recordings/MP4/25455306.mp4 | 0–1.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the green ball from the paper plate into the white bowl.
Recording: DROID PennPAL+acda9df3+2023-08-23-21h-26m-53s (a person teleoperates a Franka, CC-BY 4.0).

7.0 s: the fingers shut on the green ball (38 mm) that lies on a paper plate, lift it, carry it 26 cm to the right and open over the bowl at 11.4 s; it comes to rest beside the yellow and the purple ball that lie in there from the start.
Measured in the two room pictures (cameras fitted anew to the arm's outline): table, plate and bowl as circles, the tray by its corners, checked by drawing the models over both pictures.
The bowl is 177 mm wide and 68 mm high, the plate 223 mm wide.
The balls are taken as hollow plastic, 18 g each.
Guesses: the weights, friction by material, the exact places of the two balls in the bowl (they roll to its middle anyway).
The bottle, the stand with mugs and the markers at the back are fixed; the room is simplified.
Weak: with ball and plate 5 mm and 4 degrees off the recorded hand gets 26 of 32 (28 wanted)."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.090                                              # the table's top
ball = lambda name, x, y, up, rgb, tag: dict(name=name, model=('play_ball', dict(r=.0190, rgb=rgb, tag=tag)), at=[x, y, TOP+up], **loose('plastic', .018))

scene = dict(
    title='Put the green ball into the white bowl', task='green_ball_in_white_bowl', exposure=.5, start_over='path first',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.038, full=True, points=.005))),
    objects=[
        ball('green_ball', .4402, .1360, .0237, (.05, .74, .48), 'green'),
        dict(name='bowl', model=('conference_white_bowl', dict(r=.0885, h=.0680)), at=[.5190, -.1165, TOP+.0002], **loose('glaze', .30)),
        ball('yellow_ball', .5465, -.1123, .0290, (.86, .84, .12), 'yellow'),
        ball('purple_ball', .5026, -.1290, .0290, (.64, .18, .50), 'purple'),
        dict(name='plate', model=('paper_plate', dict(r=.1114)), at=[.4241, .1350, TOP+.0002], **loose('paper', .020)),
        dict(name='tray', model='round_cutlery_tray', at=[.6166, -.2415, TOP+.0002], yaw=207, **loose('paper', .11)),
        dict(name='room', model='conf_table', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('green_ball_in_white_bowl'),
)


def success(r):
    c, b = r.points('green_ball').mean(0), r.frame('bowl')[1]
    return dict(in_bowl=np.linalg.norm(c[:2]-b[:2]) < .062 and .018 < c[2]-b[2] < .060, bowl_stays=np.linalg.norm(b-r.frame('bowl', 0)[1]) < .06 and r.tilt('bowl') < 30,
                others_stay=all(np.linalg.norm((r.points(n).mean(0)-b)[:2]) < .080 for n in ('yellow_ball', 'purple_ball')) and np.linalg.norm(r.frame('tray')[1]-r.frame('tray', 0)[1]) < .06,
                put_down=r.falls('green_ball') < 1.3, still=r.speed('green_ball') < .06, let_go=np.linalg.norm(r.points('green_ball')-r.frame('hand')[1], axis=1).min() > .03)
