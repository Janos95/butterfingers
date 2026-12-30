"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-05-17/Wed_May_17_10%3A48%3A39_2023/recordings/MP4/20540549.mp4 | 0–3.317 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the steel lid with the knob on the small steel pot. Recording: DROID REAL+4f8ca688+2023-05-17-10h-48m-39s (a person teleoperates a Franka, CC-BY 4.0).

A white tray on a round table. The jaws take the lid by its knob (5.5 s, 17 mm), carry it 20 cm and press it down on the pot, a little off, then push it 6 mm sideways until it lies in the pot's lip (open at 12.8 s).
Measured: rims of pot and lid, mug, table and the corners of the tray in both room cameras (table 2 px, corners of the tray 3 to 10 mm); the floor of the tray from the feet of what stands on it.
Lid and lip are 0.8 mm smaller and 0.7 mm wider in radius than the circles that fit best, within what a pixel is worth there: with the first sizes the lid had 1 mm of room and the hand, 3 mm off, missed it in 18 of 32.
The lid has 2.3 mm of room on each side in the lip (`clearance`).
Guesses: masses (lid 45 g, pot 110 g). Left out: eggs, green bottle, tomatoes and a whisk on the table behind the tray.
Rule: the lid's middle lies less than 9 mm from the pot's, at the height of the lip, flat, let go; the pot stands where it stood (5 cm), the others too.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP, TABLE = -.0368, -.0615                               # floor of the tray, table
MID = np.array([.6858, .0384])                            # of the round table
POT, LID = (.5892, -.1840), (.6015, .0136)
HIGH = .0371                                              # of the pot

scene = dict(
    title='Put the small steel lid on the small steel pot',
    task='knob_lid_on_pot', exposure=.5, clearance=2.3, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.017, full=True, points=.005))),
    objects=[
        dict(name='lid', model=('folding_knob_lid', dict(r=.0470)), at=[*LID, TOP+.0002], **loose('metal', .045)),
        dict(name='pot', model=('low_pot', dict(lip=.0506)), at=[*POT, TOP+.0002], yaw=28, **loose('metal', .11)),
        dict(name='mug', model=('folding_red_mug', dict(r=.0451, height=.0765)), at=[.5299, .2408, TOP+.0002], yaw=95, **loose('glaze', .15)),
        dict(name='shaker', model=('small_shaker', dict(r=.021, height=.066, rgb=(.80, .80, .78))), at=[.612, .143, TOP+.0002], **loose('plastic', .06)),
        dict(name='white_mug', model=('cafe_white_mug', dict(r=.040, height=.092)), at=[.735, .222, TOP+.0002], yaw=60, **loose('glaze', .33)),
        dict(name='towel', model=('white_towel', dict(size=(.170, .150), low=.008, high=.020, back=.55, stripes=False)), at=[.450, .075, TOP], yaw=78),
        dict(name='tray', model=('cafe_white_tray', dict(size=(.620, .430), rim=.0415, thick=-TABLE+TOP)), at=[.5640, .0654, TABLE], yaw=83.6),
        dict(name='steel_pot', model='silver_pot', at=[.940, .232, TABLE], yaw=20),
        dict(name='steel_lid', model='steel_silver_lid', at=[.940, .232, TABLE+.0660]),
        dict(name='red_plate', model=('folding_deep_plate', dict(r=.125, height=.024)), at=[.990, .020, TABLE]),
        dict(name='red_bowl', model=('cafe_red_bowl', dict(r=.080, height=.055)), at=[.990, .020, TABLE+.0070]),
        dict(name='board', model='switchboard', at=[.698, -.375, TABLE], yaw=22),
        dict(name='table', model=('cafe_table', dict(r=.4657, ground=-.785)), at=[*MID, TABLE]),
        dict(name='chair', model=('white_folding_chair', dict(ground=-.85)), at=[1.10, -.86, 0], yaw=205),
        dict(name='stand', model=('cafe_stand', dict(ground=-.85, x_front=.200)), at=[0, 0, 0]),
        dict(name='room', model=('cafe_room', dict(ground=-.85)), at=[0, 0, 0]),
    ],
    views=views('knob_lid_on_pot'),
)


def success(r):
    l, p = r.frame('lid')[1], r.frame('pot')[1]
    q = r.points('lid')
    return dict(on_pot=np.linalg.norm((l-p)[:2]) < .009 and HIGH-.007 < l[2]-p[2] < HIGH+.006, flat=r.tilt('lid') < 7, pot_stands=r.tilt('pot') < 30 and abs(p[2]-TOP) < .06,
                pot_stays=np.linalg.norm((p-r.frame('pot', 0)[1])[:2]) < .06, put_down=r.falls('lid') < 1., still=max(r.speed('lid'), r.speed('pot')) < .03,
                released=np.linalg.norm(q-r.frame('hand')[1], axis=1).min() > .03,
                others_stay=all(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) < .06 and r.tilt(n) < 30 for n in ('mug', 'shaker', 'white_mug')),
                off_mm=1e3*np.linalg.norm((l-p)[:2]), height_mm=1e3*(l[2]-p[2]))
