"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-12-13/Wed_Dec_13_12%3A32%3A18_2023/recordings/MP4/23404442.mp4 | 0–3.68 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press the upper arm of the black stapler down. Recording: DROID IRIS+f94b8622+2023-12-13-12h-32m-18s (a person teleoperates a Franka, CC-BY 4.0), 16 s.

The closed fingers come 36 cm to the stapler on an oak table (8.5 s), push its upper arm down (9.5 to 11.7 s) and leave. Red book, small bright box and two grey erasers lie around it.
Measured with both room cameras: stapler nose and tail (rays 2 and 0.5 mm apart, 178 mm), book (2 to 5 mm), box and erasers (2 to 10 mm), table -.130 with its edges to 2 cm. In room camera 2 the nose
goes down by 14 pixels, that is 17 to 20 mm, and the finger tip by 15 mm from the first touch: 7 degrees about the back end; here 7.5. The base stays where it is in the video.
Guesses: the spring (3 N at the finger at first, 7 N at the end), weight .40 kg, the stapler's profile under the arm, the room. In reality the arm springs back up, here too. Left out: a glass, a
paper cup and a pen at the far end of the table, the cable that hangs before the wrist camera.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.130

scene = dict(
    title='Press the upper arm of the black stapler all the way down', task='stapler_down', exposure=.6,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))), real={'stapler/arm': 7.},
    objects=[
        dict(name='room', model='toaster_lounge', at=[0, 0, 0]),
        dict(name='stapler', model='black_stapler', at=[.6350, .0365, TOP+.0002], yaw=101.5, **loose('rubber', .40), joints={'arm': dict(mass=.09, friction=.005, damping=.03, mu=.25)}),
        dict(name='book', model='red_book', at=[.6925, -.1800, TOP], yaw=-5., **loose('paper', 1.1)),
        dict(name='box', model='quiz_box', at=[.5480, .2380, TOP+.0002], yaw=13., **loose('paper', .16)),
        dict(name='eraser', model='grey_eraser', at=[.7440, .2680, TOP+.0002], yaw=52.6, **loose('plastic', .06)),
        dict(name='eraser_b', model='grey_eraser', at=[.7900, .2010, TOP+.0002], yaw=52.6, **loose('plastic', .06)),
    ],
    then=dict(seconds=.5, move=(0, 0, 0)), views=views('stapler_down'),
)


def success(r):
    way = np.array([r.angle('stapler/arm', i) for i in range(len(r.states))])
    slid = np.linalg.norm(r.frame('stapler')[1][:2]-r.frame('stapler', 0)[1][:2])
    return dict(pressed=way.max() > 6., let_go=way[-1] < 1.5, stapler_stays=r.tilt('stapler') < 30 and slid < .06, deepest_deg=way.max(), slid_mm=1e3*slid)
