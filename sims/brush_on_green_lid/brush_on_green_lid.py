"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-04/Mon_Dec__4_13%3A55%3A35_2023/recordings/MP4/28451778.mp4 | 0–2.033 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put a small scrubbing brush on the green lid of a tin. Recording: DROID TRI+52ca9b6a+2023-12-04-13h-55m-35s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The hand comes from above, closes on the brush's dark grip near its front end (21 mm, 4.4 s), lifts it 15 cm, carries it over and puts it down on its bristles across the lid
(7.6 s), opens and goes up. Same table and day as can_out_of_carrier, other things on it.
Measured in both room cameras (DOUBTFUL .54 and FINE .66, their outlines lie on the arm; rays 1 to 4 mm apart): the lid's middle and width, the brush's nose, can, tape, orange tin, bowl; the tin's height (75 mm) from how
much higher the hand lets go than it grips. The brush lies here where it was gripped: in the video the opening hand first pushes it there from 2 cm further away.
Guesses: the weights, how the grip is joined to the brush, all undersides, bag, box and napkins at the window (by eye), the print.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from tools.run import SIMS

T = -.0885                                               # the table against the arm's foot, as in can_out_of_carrier
HIGH = .0755                                             # the tin with its lid

PAPER, TURN = (.585, .188), 30.                          # the white square of kitchen paper: middle, turn


def table_with_brush(name, title):
    """The black table with the brush, the same for both places it is put on."""
    return dict(title=title, task=name, exposure=-.25, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.021, full=True, points=.005))), objects=[
        dict(name='brush', model='small_scrub_brush', at=[.7268, .3204, T+.0003], yaw=23., **loose('plastic', .080)),
        dict(name='tin', model='lidded_tin', at=[.815, .291, T+.0003], yaw=140., **loose('metal', .260)),
        dict(name='tape', model='counter_tape_roll', at=[.850, .155, T], yaw=30.),
        dict(name='can', model='counter_yellow_can', at=[.851, .157, T+.0012], yaw=60.),
        dict(name='orange_tin', model='orange_tin', at=[.685, .135, T+.0010], yaw=-60.),
        dict(name='bowl', model=('pale_bowl', dict(r=.060, height=.062, foot=.030, rgb=(.80, .80, .52), nuts=False)), at=[.597, .048, T]),
        dict(name='paper', model='paper_and_card', at=[*PAPER, T], yaw=TURN),
        dict(name='cards', model='cards', at=[.375, .128, T], yaw=35.),
        dict(name='punnet', model='oat_tray', at=[.755, -.039, T+.0010], yaw=25.),
        dict(name='carton', model=('green_carrier', dict(full=True)), at=[.507, -.279, T], yaw=20.),
        dict(name='snacks', model='snack_boxes', at=[.850, -.370, T]),
        dict(name='room', model='sun_room', at=[0, 0, T]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ], real={'brush': .15}, views=views('brush_on_green_lid'), work=np.load(SIMS/'brush_on_green_lid/brush_on_green_lid.npz')['work'].round(3).tolist())          # the arm waits at the same place for both, seen by the same camera


scene = table_with_brush('brush_on_green_lid', 'Stand the black and white brush beside the green lid on the lid, bristles down')


def success(r):
    p, q = r.track('brush'), r.track('tin')
    return dict(on_lid=abs(p[-1][2]-q[-1][2]-HIGH) < .006, over_lid=float(np.linalg.norm((p[-1]-q[-1])[:2])) < .040, bristles_down=r.tilt('brush') < 6, still=r.speed('brush') < .02, tin_stays=float(np.linalg.norm((q[-1]-q[0])[:2])) < .06 and r.tilt('tin') < 30,
                put_down=r.falls('brush') < 1.3, hand_off=r.distance('hand', 'brush') > .04, off_mm=round(1e3*float(np.linalg.norm((p[-1]-q[-1])[:2])), 1), tin_mm=round(1e3*float(np.linalg.norm((q[-1]-q[0])[:2])), 1))
