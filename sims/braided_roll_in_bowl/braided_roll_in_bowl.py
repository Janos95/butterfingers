"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-06-21/Wed_Jun_21_12%3A52%3A30_2023/recordings/MP4/20521388.mp4 | 0–2.65 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A yellow plaited toy loaf is put into a wide orange bowl. DROID RAIL+80edfcb1+2023-06-21-12h-52m-30s, 11 s (CC-BY 4.0). (The text of DROID says grapes; it is a loaf.)

The jaws close on it at 5.5 s (42 mm) and turn it straight by about 30 degrees, lift it 18 cm, carry it 22 cm and let go at 9.4 s, a few mm above the bowl's floor. A croissant that touches the bowl stays on the table.
Measured with both room cameras: the bowl's rim as a circle (half of the edge points within 1 px; radius 81 mm, 49.5 mm high), the loaf's two ends, cloth, spoon and croissant by points (rays within 1 to 6 mm), the table's height
by a crumb on it and by the lowest finger tip, its corners within 2 to 8 mm (they are round). Table, cardboard and lab are those of green_block_right.
In the video the bowl slides 2 cm away from the arm as the hand lets go in it. Guesses: weights, the loaf's plaits, the cloth (one stiff flat piece, fixed), the room.
The path of the recorded hand is unedited. The Franka's is ours: with the recorded one its wider hand stood on the bowl's rim; it grips the loaf the same way, 12 degrees tilted, and lets go 4 cm over the floor of the bowl,
which then does not slide.
The rule: the loaf in the bowl, off the table, carried and put down by the hand, the bowl upright and within 8 cm of its place, the croissant not in it, all still, the hand out of the bowl."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

DESK, YAW = (.4335, -.2800, -.0172), 2.0
Z = DESK[2]
BOWL = (.6777, -.2085)


scene = dict(
    title='Put the yellow braided bread into the orange bowl', task='braided_roll_in_bowl', exposure=.9, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.042, full=True, points=.005))),
    objects=[
        dict(name='bread', model='braided_roll', at=[.4856, -.1512, Z+.0002], yaw=70.9, **loose('plastic', .035)),
        dict(name='bowl', model='wide_orange_bowl', at=[*BOWL, Z+.0002], **loose('plastic', .090)),
        dict(name='croissant', model='croissant', at=[.6500, -.1300, Z+.0002], yaw=22., **loose('plastic', .020)),
        dict(name='spoon', model='child_spoon', at=[.6557, -.0642, Z+.0002], yaw=-126.2, **loose('plastic', .030)),
        dict(name='cloth', model=('pot_yellow_cloth', dict(corners=((.116, -.066), (.091, .080), (-.061, .057), (-.028, -.090)))), at=[.6040, .0970, Z+.0002]),
        dict(name='desk', model=('cherry_desk', dict(size=(.350, .605), ground=-.76, card=.185, plank=(.420, .530, .045), pale=True)), at=[*DESK], yaw=YAW),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.130, .165))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('braided_roll_in_bowl'),
)


def success(r):
    p, c = r.points('bread', 'bowl'), r.points('croissant', 'bowl')
    b = r.track('bowl')
    hand = np.linalg.norm(r.points('bread')-r.frame('hand')[1], axis=1).min()
    return dict(put_down=r.falls('bread') < 1.3, in_bowl=.001 < p[:, 2].min() < .025 and np.hypot(*p.mean(0)[:2]) < .050 and np.linalg.norm(p[:, :2], axis=1).max() < .079, bowl_stands=r.tilt('bowl') < 30 and np.linalg.norm((b[-1]-b[0])[:2]) < .08,
                only_the_bread=not (np.linalg.norm(c[:, :2], axis=1).min() < .070 and c[:, 2].min() > .001), still=r.speed('bread', last=.3) < .03, released=hand > .02,
                low_mm=1e3*p[:, 2].min(), off_middle_mm=1e3*np.hypot(*p.mean(0)[:2]), bowl_mm=1e3*np.linalg.norm((b[-1]-b[0])[:2]), fall=r.falls('bread'), hand_mm=1e3*hand)
