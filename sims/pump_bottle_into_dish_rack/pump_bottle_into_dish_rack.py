"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-31/Tue_Oct_31_17%3A03%3A54_2023/recordings/MP4/20252535.mp4 | 0–1.07 s, 2.45–4.87 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the clear pump bottle in the dish rack. Recording: DROID TRI+52ca9b6a+2023-10-31-17h-03m-54s (21 s; a person teleoperates a Franka, CC-BY 4.0), from 0 to 4.3 and from 9.8 to 20.6 s.

The hand starts over the dish rack; in its first wrist picture the bottle stands at the very edge, half cut off. It goes 45 cm to the right as the arm sees it, lowers itself, shuts its jaws on the white collar of the pump (5.6 s, 34 mm),
lifts the bottle 28 cm, turns it half round, stands it on the wires in the rack beside the paddles and lets go (14 s).
Cut out: a first try at 5 s, in which the jaws slip off the collar, and the way back. The hand stands within 13 mm of the same place at 4.3 and at 9.8 s; there the two parts are blended over half a second. With that try the stiff collar was pushed 24 mm away here, in the video not at all. The training start stands off to the side (first place in `work`), so far that the wrist picture does not show the thing; only the outside picture does.

Measured: collar and nozzle at both ends from both room cameras (rays pass within 3 mm), the rack's corners (it stands on the counter without longer feet), counter edge, the cutlery tray's corners from the wrist camera, the bottle's sides from its outlines in three cameras.
Guessed: weight (60 g, nearly empty), the wall. Not there: the last centimetre of soap in the bottle, some of the knives in the box, the third and fourth spoon in the tray, the text on the label.
Room, rack, tray and teal cup are those built for the other recordings of this kitchen."""
from pathlib import Path

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = .0008

scene = dict(
    title='Take the clear pump bottle and stand it in the dish rack', task='pump_bottle_into_dish_rack', exposure=.6, start_over='path start',
    work=[[0.42, 0.17, TOP+.12], *np.load(Path(__file__).with_name('pump_bottle_into_dish_rack.npz'))['work'].round(3).tolist()],         # the first: where the arm waits, so that the wrist picture does not show the thing
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.034, full=True, points=.005))), then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='bottle', model='clear_pump_bottle', at=[.5932, -.4377, TOP+.0002], yaw=4., **loose('plastic', .06)),
        dict(name='rack', model='wire_dish_rack', at=[.5490, .0540, TOP+.0002], yaw=111.6),
        dict(name='tray', model='grey_tray', at=[.7035, -.2590, TOP+.0002], yaw=.5),
        dict(name='teal', model=('tripod_tumbler', dict(rim=.029, foot=.041, height=.176, wall=.005, rgb=(.02, .40, .36), n=40)), at=[.7060, .2020, TOP+.0002]),
        dict(name='things', model='dana_things', at=[0, 0, TOP]),
        dict(name='room', model=('trolley_room', dict(stuff='rack', ends=(-.579, .404))), at=[.3706, 0, TOP], yaw=13.7),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.90)), at=[0, 0, 0]),
    ],
    views=views('pump_bottle_into_dish_rack'),
)


def success(r):
    b = r.points('bottle', of='rack')
    low = b[b[:, 2] < b[:, 2].min()+.012]
    return dict(in_rack=np.abs(b[:, 0]).max() < .195 and np.abs(b[:, 1]).max() < .152 and low[:, 0].min() > -.110 and .040 < b[:, 2].min() < .060, upright=r.tilt('bottle') < 9, put_down=r.falls('bottle') < 1.3, still=r.speed('bottle') < .03,
                let_go=np.linalg.norm(r.points('bottle')-r.frame('hand')[1], axis=1).min() > .03,
                bottle_falls=r.falls('bottle'), bottle_tilt=r.tilt('bottle'), low_mm=1e3*b[:, 2].min())
