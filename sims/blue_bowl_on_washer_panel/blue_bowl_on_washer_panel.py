"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-30/Mon_Oct_30_17%3A48%3A29_2023/recordings/MP4/20252535.mp4 | 0–2.53 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the blue bowl off the detergent box and put it on top of the control panel behind it. Recording: DROID TRI+52ca9b6a+2023-10-30-17h-48m-29s (10 s, a person teleoperates a Franka, CC-BY 4.0).

What happens: a small bowl of blue plastic stands on a carton of washing powder on the left one of two machines. The jaws close over its wall at 4.3 s and pull it 2 cm along the box, carry it 20 cm to the right and back over
the machine's control panel, and let go at 8.8 s; it stands on the panel's flat top edge, 36 mm wide, and hangs over it at the back.

Measured in both room cameras: both machines' tops (one height), the box, the bowl at the start and at the end (its rim), the panel's front line, top height and right end, the board over the gap, the clamp, the cup.
Guessed: weights (bowl 40 g, box 1.5 kg), the bowl's foot (84 mm across), the back of the machines, the rest of the room; the clear bag is drawn as a pale lump. The box has an invented print.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW = -.0095, 10.                                       # the tops of both machines; how they stand to the arm
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
PANEL = TOP+.1870                                            # the top edge of the left machine's control panel

scene = dict(
    title='Take the blue bowl off the orange detergent box and set it on the flat top of the control panel with the two dials', task='blue_bowl_on_washer_panel',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0035, full=True, points=.005))), then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='bowl', model=('wide_bowl', dict(r=.0625, foot=.0420, height=.0520, rgb=(.14, .60, .80))), at=[.5240, .3616, TOP+.2197], **loose('plastic', .040)),
        dict(name='box', model='detergent_box', at=[.4800, .2080, TOP+.0002], yaw=5.35, **loose('paper', 1.5)),
        dict(name='cup', model='mug_down', at=[.390, -.265, TOP+.0002], **loose('plastic', .035)),
        dict(name='tumbler', model=('tripod_tumbler', dict(rim=.0400, foot=.0300, height=.120, rgb=(.10, .52, .44))), at=[.570, -.540, TOP+.0002], **loose('plastic', .040)),
        dict(name='dish', model=('wide_bowl', dict(r=.0700, foot=.0520, height=.0500, rgb=(.85, .22, .05))), at=[.440, -.560, TOP+.0002], **loose('plastic', .050)),
        dict(name='clamp', model='board_holder', at=[0, 0, TOP]),
        dict(name='things', model='laundry_things', at=[0, 0, TOP+.0008]),
        dict(name='machines', model='washers', at=[0, 0, TOP], yaw=YAW),
        dict(name='room', model='window_laundry_room', at=[0, 0, TOP], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.930)), at=[0, 0, 0]),
    ],
    views=views('blue_bowl_on_washer_panel'),
)


def success(r):
    x, y, z = r.frame('bowl')[1]
    u, v, low = C*x+S*y, -S*x+C*y, 1e3*(z-PANEL)
    hand = np.linalg.norm(r.points('bowl')-r.frame('hand')[1], axis=1).min()
    return dict(on_the_panel=.755 < u < .855 and 0 < v < .675 and -3 < low < 12, rests=settled(r, 'bowl'), put_down=r.falls('bowl') < 1.3, still=r.speed('bowl') < .03, released=hand > .03,
                u_mm=1e3*u, v_mm=1e3*v, low_mm=low, tilt=r.tilt('bowl'), falls=r.falls('bowl'), hand_mm=1e3*hand)
