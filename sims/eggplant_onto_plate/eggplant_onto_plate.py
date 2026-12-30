"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-06-18/Sun_Jun_18_20%3A51%3A19_2023/recordings/MP4/25455306.mp4 | 0–2.817 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the purple toy eggplant out of the red checked basket and put it on the grey plate. Recording: DROID PennPAL+acda9df3+2023-06-18-20h-51m-19s (a person teleoperates a Franka, CC-BY 4.0).

The white lab table with toy kitchen things. The jaws take the eggplant from between the other fruit at 6.6 s, lift it 14 cm and let it fall 11 cm onto the plate at 9.3 s, as in the video.
Cameras: both room cameras fitted to the arm's outline. Measured: all places by rays from both, 3 to 10 mm. The wrist camera is that of clip_on_peg (same arm).
The real eggplant is plush: ours is stiff and has the flat place between the jaws from the start (21.5 mm, the recorded jaws stand 20.7), flat places all round and more resistance to rolling (3 mm, a tenth of its radius, guessed), because a plush ball does not roll on.
It ends 2 to 7 cm from the middle of the plate, in the video about 1 cm. Guessed: what carries it in the basket (a fruit that no picture shows) and all weights. Basket, saucer and burger are loose; the other fruit is one piece with the basket.
Not as in the room: grey walls instead of the kitchen behind the arm."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0322, -.0747, .1401, .00025, .98802, .15428, .00207], 370.1, 0.         # the wrist camera of the same arm, fitted to a chessboard (clip_on_peg)
TOP = -.0530                                             # the table
BASKET, PLATE = (.4092, .1439), (.5548, -.0844)

scene = dict(
    title='Take the purple toy eggplant out of the red checked basket and put it on the grey plate', task='eggplant_onto_plate', exposure=1.,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0207, full=True, points=.005))),
    objects=[
        dict(name='eggplant', model='purple_eggplant', at=[.3475, .1046, .0543], quat=[.0026, -.0221, -.0611, .9979], **dict(loose('cloth', .035), roll=.003)),     # stuffed cloth: rolling costs it more than something hard (guessed)
        dict(name='plate', model='fry_plate', at=[*PLATE, TOP+.0002], **loose('plastic', .110)),
        dict(name='burger', model=('toy_burger', dict(r=.0350, height=.0640)), at=[.6650, .1360, TOP+.0036], **loose('plastic', .040)),
        dict(name='pot', model=('toy_pot', dict(r=.0560, height=.0870)), at=[.7890, -.1350, TOP+.0002], yaw=195, **loose('plastic', .100)),
        dict(name='basket', model='vegetable_basket', at=[*BASKET, TOP+.0002], yaw=-10, **loose('paper', .450)),
        dict(name='saucer', model=('small_saucer', dict(r=.0500, height=.0120)), at=[.6650, .1360, TOP+.0002], **loose('plastic', .025)),
        dict(name='corn', model='corn_dish', at=[.6900, -.2350, TOP+.0002], yaw=60),
        dict(name='pan', model='toy_pan', at=[.8250, -.3250, TOP+.0002], yaw=-110),
        dict(name='tray', model='breakfast_black_tray', at=[.9380, .1450, TOP+.0002], yaw=5),
        dict(name='blue_pot', model=('blue_pot', dict(height=.0860)), at=[.9550, -.3080, TOP+.0002], yaw=30),
        dict(name='kettle', model='teal_kettle', at=[1.1200, -.3200, TOP+.0002], yaw=-60),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[1.3150, -.1200, TOP+.0002], yaw=-14),
        dict(name='table', model=('breakfast_table', dict(depth=1.75, y0=-.600, y1=.362)), at=[.2450, 0., TOP], yaw=1.5),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('eggplant_onto_plate'),
)


def success(r):
    c = r.frame('plate')[1]
    p = r.points('eggplant')
    b = r.frame('basket')[1]
    hand = np.linalg.norm(p-r.frame('hand')[1], axis=1).min()
    return dict(on_plate=np.hypot(*(p-c)[:, :2].T).max() < .122 and p[:, 2].min() < c[2]+.012, plate_stays=np.hypot(*(c-r.frame('plate', 0)[1])[:2]) < .06 and r.tilt('plate') < 30 and abs(c[2]-TOP) < .06,
                basket_stands=r.tilt('basket') < 30 and np.hypot(*(b-r.frame('basket', 0)[1])[:2]) < .06, put_down=r.falls('eggplant') < 1.6, still=max(r.speed(n) for n in ('eggplant', 'plate')) < .03, hand_clear=hand > .03,
                off_mm=1e3*np.hypot(*(p.mean(0)-c)[:2]), low_mm=1e3*(p[:, 2].min()-c[2]), fall=r.falls('eggplant'), basket_mm=1e3*np.hypot(*(b-r.frame('basket', 0)[1])[:2]), hand_mm=1e3*hand)
