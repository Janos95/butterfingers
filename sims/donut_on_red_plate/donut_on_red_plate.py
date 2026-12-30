"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-16/Mon_Oct_16_10%3A59%3A09_2023/recordings/MP4/20521388.mp4 | 0–1.67 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A brown toy donut with black icing is put on an orange-red plate. DROID RAIL+d027f2ae+2023-10-16-10h-59m-09s, 7 s (CC-BY 4.0), the recorded path unedited.

The jaws close on it at 3.6 s (60 mm, 1.4 cm beside its middle), lift it 13 cm, carry it 15 cm and let go at 6.1 s on the plate, right of its middle.
Measured with both room cameras: the plate's rim (radius 91.7 mm, 20 mm high) and the donut's outline as circles (1 px), ball and block by points (rays within 4 mm), the table's height by a crumb on it and the lowest finger tip,
its corners (within 6 mm). The donut: 63 to 65 mm wide by the pictures and by the jaws beside its middle. Table, cardboard and lab are those of green_block_right.
Guesses: weights, the ball (a hard one that does not roll away by itself), the donut's height (30 mm), the room.
The rule: the donut flat on the plate's floor, inside its rim, carried and put down by the hand, the plate within 4 cm of its place, ball and block not moved, all still, the hand off it."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

DESK, YAW = (.4560, -.2925, -.0025), 3.07
Z = DESK[2]
PLATE = (.6186, .1567)


scene = dict(
    title='Put the donut on the red plate', task='donut_on_red_plate', exposure=.9, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.060, full=True, points=.005))),
    objects=[
        dict(name='donut', model='donut', at=[.4730, .0845, Z+.0002], yaw=10., **loose('plastic', .040)),
        dict(name='plate', model='orange_red_plate', at=[*PLATE, Z+.0002], **loose('plastic', .075)),
        dict(name='ball', model='mint_ball', at=[.7103, -.2009, Z+.0002], **loose('foam', .030)),
        dict(name='block', model='flat_green_block', at=[.7349, -.0403, Z+.0002], yaw=-81., **loose('wood', .016)),
        dict(name='desk', model=('cherry_desk', dict(size=(.340, .600), ground=-.75, card=.185, plank=(.420, .530, .045), pale=True)), at=[*DESK], yaw=YAW),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.130, .165))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('donut_on_red_plate'),
)


def success(r):
    p, b = r.points('donut', 'plate'), r.track('plate')
    hand = np.linalg.norm(r.points('donut')-r.frame('hand')[1], axis=1).min()
    return dict(put_down=r.falls('donut') < 1.3, on_plate=.001 < p[:, 2].min() < .012 and np.linalg.norm(p[:, :2], axis=1).max() < .0915, rests=settled(r, 'donut'), plate_stays=r.tilt('plate') < 30 and np.linalg.norm((b[-1]-b[0])[:2]) < .06,
                others_stay=all(np.linalg.norm((r.track(n)[-1]-r.track(n)[0])[:2]) < .06 for n in ('ball', 'block')), still=r.speed('donut', last=.3) < .03, released=hand > .02,
                low_mm=1e3*p[:, 2].min(), reach_mm=1e3*np.linalg.norm(p[:, :2], axis=1).max(), plate_mm=1e3*np.linalg.norm((b[-1]-b[0])[:2]), fall=r.falls('donut'), hand_mm=1e3*hand)
