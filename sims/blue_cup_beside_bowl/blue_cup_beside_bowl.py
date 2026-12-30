"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-17/Wed_May_17_09%3A36%3A50_2023/recordings/MP4/23404442.mp4 | 0–2.217 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a party cup by its rim and put it down on the other side of a bowl. Recording: DROID IRIS+7dfa2da3+2023-05-17-09h-36m-50s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws close on the rim of the cup, one finger inside of it (4.4 s), carry it over the bowl and let go when it is a little above the counter (8.0 s).
Both room cameras were fitted anew to the arm's outline. The rims of cup (at the start and in the end) and bowl were fitted as circles in both cameras (1 to 8 mm); tray, books, wall cabinet, thermostat and the counter's edge were
clicked in both (0.4 to 6 mm). The rolled rim is 5 mm thick, what the jaws read. The cup ends 1.2 cm from where it stands in the video. Guesses: the weights, what lies under the sweets, all of the room but the row with the counter.
No other recording shows the same task: 09h-36m-11s pours sweets with this cup, 09h-46m-37s has no bowl.
Left out: the sink and small things at the counter's far end, cables, chairs, the papers on the cabinets.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW = -.032, -4.6                                   # the counter's upper side and the direction of its edge, seen from the arm
scene = dict(
    title='Put the blue cup down on the other side of the green bowl', task='blue_cup_beside_bowl', arm=dict(arm(), hand=('robotiq_hand', dict(grip=.005, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='marble_counter', at=[.3275, -.372, TOP], yaw=YAW),
        dict(name='cup', model='turquoise_party_cup', at=[.5095, -.0775, TOP+.0003], **loose('plastic', .02)),
        dict(name='bowl', model='candy_bowl', at=[.511, .073, TOP+.0003], **loose('plastic', .30)),
        dict(name='tray', model='foil_tray', at=[.758, -.156, TOP+.0003], yaw=83.),
        dict(name='stand', model='candy_stand', at=[0, 0, 0]),
    ],
    views=views('blue_cup_beside_bowl'), real={'cup': .150},
)


def success(r):
    cup, bowl = r.frame('cup')[1], r.frame('bowl')[1]
    start = (r.frame('cup', 0)[1]-r.frame('bowl', 0)[1])[:2]
    end = (cup-bowl)[:2]
    across = -start @ end / max(np.linalg.norm(start), 1e-6)
    return dict(other_side=across > .10 and across > .60*np.linalg.norm(end), beside=np.linalg.norm(cup[:2]-bowl[:2]) < .36, on_counter=abs(r.points('cup')[:, 2].min()-TOP) < .006, rests=settled(r, 'cup'), bowl_stays=np.linalg.norm(bowl[:2]-r.frame('bowl', 0)[1][:2]) < .06 and r.tilt('bowl') < 30,
                put_down=r.falls('cup') < 1., still=r.speed('cup', last=.3) < .02, let_go=np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min() > .02, end_x_mm=1e3*cup[0], end_y_mm=1e3*cup[1])
