"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-12-13/Wed_Dec_13_17%3A28%3A13_2023/recordings/MP4/22008760.mp4 | 0–2.38 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID AUTOLab+7cb094d5+2023-12-13-17h-28m-13s, the first 9.5 s of 25 (CC-BY 4.0): a soft toy radish goes from a paper plate into an empty blue carton, at night.

Only the first of three steps. Afterwards the video lays a plastic knife and a spoon on the plate; the closing jaws turn the knife from its flat side onto its edge, which we did not try to build.
Measured by rays from the two room cameras: round table (450 mm), plate, carton (240 x 157 x 230 mm, 1 to 6 mm), knife and spoon, the radish in the hand (8 mm).
The radish is plush and the jaws squeeze its lower half to 15 mm. Ours is stiff and has this flat place from the start. It lies where the hand meets it at 3.7 s; in the video the first finger had pushed it 3 cm there.
Plate, knife and spoon lie where they are after the grip: the leaves drag the plate along by 4 cm. The paper tag on its string is left out.
Guesses: the weights (radish 45 g, carton 160 g), how the leaves stand, the room behind the windows. What else stands on the table is fixed.
put_down < 2.4 m/s: the video lets the radish go over the rim, 27 cm above the carton's floor, which alone makes 2.3; ours falls at 1.9 to 2.1."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, FLOOR = .0985, -.64
BOX, TURN = (.7690, .2775), 7.5
scene = dict(
    title='Put the red toy radish from the paper plate into the blue box', task='radish_in_box', exposure=-.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.015, full=True, points=.005))),
    objects=[
        dict(name='room', model=('evening_office', dict(ground=FLOOR)), at=[2.05, .05, 0], yaw=148.),
        dict(name='table', model=('evening_round_table', dict(height=TOP-FLOOR-.0004)), at=[.567, .149, TOP]),
        dict(name='plate', model=('paper_plate', dict(r=.1113)), at=[.3441, .0663, TOP+.0002], **loose('paper', .016)),
        dict(name='radish', model='plush_radish', at=[.33348, .07867, .13594], quat=[.00589, .00784, .9993, .03612], **loose('cloth', .045)),
        dict(name='box', model='snack_carton', at=[*BOX, TOP+.0002], yaw=TURN, **loose('paper', .16)),
        dict(name='knife', model='black_knife', at=[.21874, .19955, .09869], quat=[-.07985, -.0962, -.26957, .95483], **loose('plastic', .005)),
        dict(name='spoon', model='tape_black_spoon', at=[.2355, .0000, TOP+.0002], yaw=-20., **loose('plastic', .005)),
        dict(name='stand', model=('robot_stand', dict(ground=FLOOR+.0004)), at=[0, 0, 0]),
    ],
    views=views('radish_in_box'),
)


def success(r):
    R, m = r.frame('box')
    p = (r.points('radish')-m)@R                                                        # the radish as the carton sees it
    hand = np.linalg.norm(r.points('radish')-r.frame('hand')[1], axis=1).min()
    # put_down 2.4 m/s, not 2 like the others: the video itself drops the radish 27 cm (2.3 m/s). Allowed for this sim only.
    return dict(in_box=np.abs(p[:, 0]).max() < .121 and np.abs(p[:, 1]).max() < .080 and p[:, 2].max() < .235 and p[:, 2].min() < .020, box_stands=r.tilt('box') < 30 and abs(m[2]-TOP) < .06,
                box_stays=np.hypot(*(m[:2]-r.track('box')[0, :2])) < .06, was_out=r.track('radish')[0][2] < TOP+.10, put_down=r.falls('radish') < 2.4 and r.falls('knife') < 1.4, still=max(r.speed(n) for n in ('radish', 'box')) < .03, hand_clear=hand > .03,
                low_mm=1e3*p[:, 2].min(), high_mm=1e3*p[:, 2].max(), box_mm=1e3*np.hypot(*(m[:2]-r.track('box')[0, :2])), fall_radish=r.falls('radish'), hand_mm=1e3*hand)
