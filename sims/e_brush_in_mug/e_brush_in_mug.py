"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-16/Sun_Jul_16_17%3A26%3A39_2023/recordings/MP4/23404442.mp4 | 0–6.1 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lift the electric toothbrush from its stand and put it in the green mug. Recording: DROID IRIS+226b9f35+2023-07-16-17h-26m-39s (a person teleoperates a Franka, CC-BY 4.0; its text: "Move object to a new position and orientation (ex: grasping, relocating, flipping)").

The brush stands on its charging stand; the hand takes it below the neck, lifts it over the mug's rim and lets it slide in. The real stand has a peg that goes into the brush's foot; here the foot is flat and the stand has none.
Where everything stands, what is measured, guessed and left out: models/scenes/bathroom.py.
"""
from models.scenes.bathroom import at, bath, in_mug, stands

THINGS = dict(towel='folded', paste=(.375, .3531, -6.6), tubes=((.331, .359, 81.4, 'white'), (.3205, .3952, 48.8, 'grey')), stand=(.197, .345), peg=False)
scene = bath('Lift the electric toothbrush from its stand and put it in the green mug', 'e_brush_in_mug', .026, jar=None, brush=dict(stands(.197, .345, -30), at=at(.197, .345, .0225)),
             mug=stands(.265, .310, 48), floss=(.317, .292), things=THINGS)


def success(r):
    p = r.points('brush')
    return dict(in_mug=in_mug(r, 'brush'), put_down=r.falls('brush') < 1.3, still=r.speed('brush', last=.3) < .03, let_go=bool(((p-r.frame('hand')[1])**2).sum(1).min()**.5 > .02))
