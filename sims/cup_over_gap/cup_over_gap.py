"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-22/Wed_Nov_22_20%3A40%3A27_2023/recordings/MP4/23804457.mp4 | 0–4.97 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

The large red measuring cup is picked up by its wall, carried over the gap between two workbenches past the bowls and the small cups, and set down on the other bench. DROID WEIRD+f61abce9+2023-11-22-20h-40m-27s, 21 s (CC-BY 4.0).
The room is that of cup_into_bowl, 44 s later; the room cameras are that recording's, too: their pictures are the same to a pixel, while the fit of this one's own is 7 to 20 cm away."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

YAW, CORNER = -2.3, (.1550, -.0430, .0398)       # the right bench's front corner at the gap, its top
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
TOP = CORNER[2]
scene = dict(
    title='Put the large red measuring cup on the other table, next to the small measuring cups and away from the bowls', task='cup_over_gap', exposure=.30, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.003, full=True, points=.005))),
    objects=[
        dict(name='lab', model=('maple_dark_lab', dict(gap=.016, left=1.55)), at=list(CORNER), yaw=YAW),
        dict(name='cup', model=('measuring_cup', dict(r=.0440, h=.0469, low=.0415, long=.088, rise=.03, cores=0)), at=[.3965, .0341, TOP+.0001], yaw=137.4, **loose('plastic', .055)),
        dict(name='bowl', model=('small_bowl', dict(h=.0785)), at=[.5120, -.2395, TOP+.0001], **loose('plastic', .16)),
        dict(name='half_cup', model=('measuring_cup', dict(r=.0405, h=.0405, low=.0340, long=.072, cores=13)), at=[.4177, -.3283, .0507], quat=[.1347, .0954, -.8049, .5699], **loose('plastic', .045)),
        dict(name='third_cup', model='measuring_cup', at=[.3269, -.3428, .0477], quat=[-.1618, .0142, .9830, .0860], **loose('plastic', .035)),
        dict(name='small_cup', model=('measuring_cup', dict(r=.0270, h=.0300, low=.0235, long=.062)), at=[.4329, -.4276, .0470], quat=[.1344, .0360, -.9565, .2563], **loose('plastic', .028)),
        dict(name='lime_bowl', model=('small_bowl', dict(r=.0660, h=.0450, foot=.0420, wall=.0018, rgb=(.70, .66, .03), power=.9)), at=[.3205, -.1390, TOP+.0001], **loose('plastic', .045)),
        dict(name='board', model='checker_board', at=[.5340, -.5270, TOP+.0001], yaw=62),
        dict(name='board_left', model='checker_board', at=[.610, .850, TOP+.0001], yaw=70),
        dict(name='cloth', model=('black_folded_cloth', dict(size=(.225, .20))), at=[.603, .130, TOP+.0001], yaw=-6),
        dict(name='laptop', model='grey_laptop', at=[.250, -1.031, TOP+.0001], yaw=3),
        dict(name='pens', model='markers', at=[.265, -.842, TOP+.0001], yaw=2),
        dict(name='soap', model='blue_pump', at=[.42, -1.36, TOP+.0002], yaw=40),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('cup_over_gap'),
)


def success(r):
    at, end = r.frame('cup', 0)[1], r.frame('cup')[1]
    return dict(over_the_gap=end[1] < -.40 and abs(end[0]-.26) < .12, near_cups=min(np.linalg.norm(end[:2]-r.frame(n)[1][:2]) for n in ('half_cup', 'third_cup', 'small_cup')) < .20,
                rests=settled(r, 'cup') and abs(r.points('cup')[:, 2].min()-at[2]) < .004, others_stay=all(np.linalg.norm((r.frame(n)[1]-r.frame(n, 0)[1])[:2]) < .06 for n in ('bowl', 'half_cup', 'third_cup', 'small_cup', 'lime_bowl')),
                released=np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls('cup') < 1., still=r.speed('cup') < .03)
