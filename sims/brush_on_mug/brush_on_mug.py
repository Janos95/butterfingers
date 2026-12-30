"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-10/Wed_Jan_10_16%3A17%3A11_2024/recordings/MP4/20252535.mp4 | 0–3.667 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2024-01-10-16h-17m-11s: a dish brush with an open, hooked handle is picked up from a tiled kitchen bar and hung with the handle on the rim of a mug. The first sim that hangs one thing on the rim of another.

5.0 s the jaws shut on the bent end of the handle (22 mm read, 18 to 19 mm measured in the wrist picture), 5.5 to 10 s it is carried with the hand turned by 65 degrees, 10.5 to 11.5 s the handle's open end goes over the rim, 11.7 to 12.2 s it is let go.
The brush ends hanging, its handle inside, the bristles outside. The mug slides 5 and 8 mm in the sim (at the first touch, at the end), 3 and 9 mm in the video; the brush's lower end hangs 15 mm above the tiles.
Measured in both room cameras (`droid fix ... again` calls both FINE; one stood 9.6 degrees off before): the bar by the joints of its tiles (within 2 mm), the mug by circles on rim and foot, the brush by points. The mug was then moved 5 mm in y, which is
within the measuring error, to where the recorded hand hangs the brush: our brush turns 5.7 degrees to lie flat on the pads, the real one about half of that. 28 of 37 mug places within 6 mm pass, and 33 of 37 brush places within 4 mm and 4 degrees.
Walls and furniture are right to 1 to 5 cm. Guessed: weights, what the cameras do not show. Simplified: glass drawn solid, knife block and clutter. No physics value was tuned."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, YAW, CORNER = .1700, 61.68, (.3363, -.2155)         # the tiles' top, the turn of the bar's front edge, the edge's joint at the free corner
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
RIM = .1045                                              # height of the mug


def bar(x, y, z=0.):
    """A point of the bar's frame (models/tiled_bar.py) in the arm's."""
    return [float(CORNER[0]+C*x-S*y), float(CORNER[1]+S*x+C*y), float(TOP+z)]


scene = dict(
    title='Hang the white dish brush on the rim of the mug, its black handle inside the mug and its bristles outside', task='brush_on_mug', exposure=.1,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0196, full=True, points=.005))),
    objects=[
        dict(name='brush', model='hook_brush', at=[.5815, .0785, TOP+.0002], yaw=-87., **loose('plastic', .070)),
        dict(name='mug', model='green_mug', at=[.6210, .1555, TOP+.0002], yaw=38., **loose('glaze', .38)),
        dict(name='kettle', model='black_glass_kettle', at=[.604, -.146, TOP+.0002], yaw=187.),
        dict(name='roll', model='leaning_roll', at=bar(.093, -.385, .0002), yaw=YAW+180),
        dict(name='laptop', model='black_laptop', at=bar(.867, -.420, .0002), yaw=YAW-14.8),
        dict(name='clutter', model='bar_clutter', at=bar(0, 0), yaw=YAW),
        dict(name='bar', model='tiled_bar', at=bar(0, 0), yaw=YAW),
        dict(name='room', model='small_house', at=bar(0, 0), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=round(TOP-.930, 4))), at=[0, 0, 0]),
    ],
    views=views('brush_on_mug'),
)


def success(r):
    R, p = r.frame('brush')
    Q, m = r.frame('mug')
    tip, plate = (Q.T @ (p+R @ np.array(q)-m) for q in ((.0830, 0, .0545), (.0500, 0, .0260)))     # the handle's open end and the plate's middle, seen from the mug
    low = r.points('brush')[:, 2].min()-TOP
    hand = np.linalg.norm(r.points('brush')-r.frame('hand')[1], axis=1).min()
    return dict(handle_inside=np.hypot(*tip[:2]) < .044 and tip[2] < RIM-.02, plate_outside=np.hypot(*plate[:2]) > .046, off_the_counter=low > .002, mug_upright=r.tilt('mug') < 30 and abs(m[2]-TOP) < .06,
                still=r.speed('brush') < .05 and r.speed('mug') < .03, released=hand > .03, low_mm=1e3*low, hand_mm=1e3*hand)
