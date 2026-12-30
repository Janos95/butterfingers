"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-25/Thu_May_25_19%3A07%3A03_2023/recordings/MP4/23897859.mp4 | 0–4.43 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

The black glass lid is lifted off a small grey pot by its knob and laid on the table. DROID ILIAD+7ae1bcff+2023-05-25-19h-07m-03s, 19 s (CC-BY 4.0).

0 to 9 s the hand comes across the table; 11.8 s (frame 165) the jaws close on the knob (30 mm), lift the lid 4 cm, carry it 22 cm to the arm's right and let go at 17.6 s with the lid 1.5 cm above the table.
Measured with both room cameras (both FINE): rims of pot, lid (start and end) and bowl as circles (half of the edge points within 1 to 2 px), tool box, brick, block and bolt by their corners (rays within 0.1 to 5 mm),
the table's edges on its plane. Lid 12.7 cm, pot 12.3 cm wide, 6 cm high; the lid's rim lies 6 mm above the table in the end, so a skirt of 5.5 mm that stood in the pot. The knob's top is 26 to 29 mm above the rim by four
clicks, 30 in the model, and the fingers reach only 6 to 8 mm down on it, as in the video.
Guesses: weights, the skirt's play in the pot (3 mm), the jar's and the lamp's shape, the room beyond the table (sofa, carton, black partition from the two pictures). The lid is drawn near black, not as smoked glass.
The tool box stands 12 mm higher than its model, on a board. Tool box, jar, lamp, bottle do not move.
The path of the recorded hand is unedited. The Franka's is ours: with the recorded one its fingers slid off the knob; it grips the knob 7 degrees tilted and lays the lid down at the same place, letting go lower.
The rule: the lid flat on the table beside the pot (middles over 13.5 cm apart: they do not touch; 22 in the video), carried and put down by the hand, no more than 36 cm away, the pot in its place, everything still, the hand off it.
In the video the lid comes down on the small flat block with two holes, which it hides, and lies askew on its edge, by 5 degrees in the replay: `flat` allows 9."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0560
POT, LID = (.4520, .4530), (.4530, .4525)


scene = dict(
    title='Take the black lid off the small grey pot and lay it down beside the pot', task='small_pot_lid_beside', exposure=1.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.030, full=True, points=.005))),
    objects=[
        dict(name='lab', model='oak_lab', at=[0, 0, TOP]),
        dict(name='pot', model='small_grey_pot', at=[*POT, TOP+.0002], yaw=50., **loose('metal', .45)),
        dict(name='lid', model='pot_black_lid', at=[*LID, TOP+.0002+.0604+.0002], yaw=0., **loose('plastic', .16)),
        dict(name='bowl', model='pot_green_bowl', at=[.5093, -.0593, TOP+.0002], yaw=-65., **loose('plastic', .11)),
        dict(name='lemon', model=('lemon', dict(width=.054, length=.070)), at=[.4960, -.0840, TOP+.0046], yaw=20., **loose('plastic', .05)),
        dict(name='tool_box', model='toy_tool_box', at=[.6748, .3847, TOP+.0120], yaw=-80.),
        dict(name='board', model=('block', dict(size=(.236, .100, .0116), r=.001, rgb=(.80, .68, .46))), at=[.6700, .3870, TOP+.0002], yaw=-80.),
        dict(name='brick', model='plate_brick', at=[.5784, .1187, TOP+.0002], yaw=-23., **loose('plastic', .03)),
        dict(name='block', model='hole_block', at=[.4766, .2296, TOP+.0002], yaw=-49.2, **loose('wood', .022)),
        dict(name='bolt', model='grey_bolt', at=[.5245, .3240, TOP+.0002], yaw=-39.),
        dict(name='jar', model='block_jar', at=[.8280, .4813, TOP+.0002]),
        dict(name='lamp', model='wood_lamp', at=[.8359, .0308, TOP+.0002], yaw=101.),
        dict(name='cleaner', model=('water_bottle', dict(r=.036, height=.215, rgb=(.10, .13, .62), label=(.70, .10, .10))), at=[1.105, -.182, TOP+.0002]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    marks={'grey pot': [[POT[0]+.0620*np.cos(a), POT[1]+.0620*np.sin(a), TOP+.030] for a in np.linspace(0, 6.2832, 13)]},       # to be seen as well, not behind the lamp
    views=views('small_pot_lid_beside'),
)


def success(r):
    lid, pot = r.frame('lid')[1], r.frame('pot')[1]      # side by side they touch at .119
    low = r.points('lid')[:, 2].min()-TOP
    hand = np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min()
    return dict(put_down=r.falls('lid') < 1.3, off_pot=.115 < np.linalg.norm((lid-pot)[:2]) < .36, on_table=-.003 < low < .003, flat=not 9 <= r.tilt('lid') <= 135, still=r.speed('lid', last=.3) < .03, released=hand > .02,
                pot_stays=np.linalg.norm((r.track('pot')[-1]-r.track('pot')[0])[:2]) < .06 and r.tilt('pot') < 30,
                apart_mm=1e3*np.linalg.norm((lid-pot)[:2]), low_mm=1e3*low, tilt=r.tilt('lid'), fall=r.falls('lid'), hand_mm=1e3*hand)
