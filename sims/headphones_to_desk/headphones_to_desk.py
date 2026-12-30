"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-07-28/Fri_Jul_28_10%3A30%3A39_2023/recordings/MP4/23897859.mp4 | 0–5.47 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the black headphones off the shelf of the hutch and lay them on the desk. Recording: DROID ILIAD+5e938e3b+2023-07-28-10h-30m-39s (24 s, a person teleoperates a Franka, CC-BY 4.0).

The headphones lie on their side on the shelf, the right cup on a flat black thing. The jaws take the headband from above and outside (8 s, 19 mm), draw the headphones out, turn them upright, carry them down
past the microphone and lay them on the mat behind the keyboard (22 s).

Desk, hutch, keyboard, mouse and glue are those of esc_key, recorded 41 s earlier in the same room; only the yellow can stands elsewhere (at the right edge). Measured: the headphones (band 113 mm in
radius, 35 mm wide, 19 mm thick; cups 108 x 96 mm) in both room cameras and the wrist camera, 1 to 2 px while the hand holds them; their place on the shelf in five wrist frames and one room camera. By those they lie
13 mm nearer to the arm, where the open jaw would come down on the band; the hand's place in the wrist picture is no better known than that. They were then left to settle for five seconds.
Guesses: weight (430 g), the headphones as one stiff body. The real cups turn in their yokes: on the shelf the left one looks up by about 40 degrees, in the air hardly at all; here it is 25 all the time.
Left out: the cables, the cable's plug, the letters on the mat. Weak: the shelf's height is from one flat view and may be 5 mm off; only 33 other starts, the
shelf leaves the headphones little room (2.6 cm).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU, loose

DESK, YAW, SHIFT, SHELF = -.027, -2.07, (-.044, .054), .461  # the desk of esc_key, same day and room
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
TURN, ESC = -95.9, (.500, .124)
u, v = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))


def at(x, y, z=0.):
    """A place on the desk."""
    return [SHIFT[0]+c*x-s*y, SHIFT[1]+s*x+c*y, DESK+z]


scene = dict(
    title='Take the black headphones off the shelf and put them on the desk', task='headphones_to_desk', exposure=.6, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.019, full=True, points=.005))),
    objects=[
        dict(name='headphones', model=('headphones', dict(left=25.)), at=[0.8834, 0.2566, 0.4942], quat=[-0.3627, 0.7346, 0.5101, -0.2619], **loose('leather', .43)),
        dict(name='desk', model=('hutch_desk', dict(mic=(.804, -.211, 37., .370, .235))), at=at(0, 0), yaw=YAW),
        dict(name='slab', model=('dark_flat_box', dict(size=(.180, .165, .008))), at=[*at(1.000, .064)[:2], SHELF+.0003], yaw=YAW),
        dict(name='keyboard', model='compact_keyboard', at=[ESC[0]+u*.1645+v*.0525, ESC[1]+v*.1645-u*.0525, DESK+.0032], yaw=TURN),
        dict(name='can', model=('foam_can', dict(r=.0330, height=.122, body=(.72, .62, .06), cap=(.70, .70, .71), top=.012, label=(.62, .45, .05))), at=[.755, -.388, DESK+.0003], mass=.37, friction=MU['metal']),
        dict(name='glue', model=('foam_can', dict(r=.0185, height=.118, body=(.88, .88, .88), cap=(.80, .06, .04), top=.030, label=(.70, .71, .74))), at=[.474, .216, DESK+.0003], mass=.06, friction=MU['plastic']),
        dict(name='mouse', model='gaming_mouse', at=at(.463, -.402, .0003), yaw=-67, mass=.11, friction=MU['plastic']),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('headphones_to_desk'),
)


def success(r):
    p = r.points('headphones')
    q = (p[:, :2]-SHIFT) @ np.array([[c, -s], [s, c]])
    return dict(on_the_desk=-.004 < p[:, 2].min()-DESK < .045 and p[:, 2].max() < DESK+.21 and q[:, 0].mean() > .33 and q[:, 0].mean() < 1.0 and abs(q[:, 1].mean()-.1) < .5, still=r.speed('headphones') < .03,
                put_down=r.falls('headphones') < 1., released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, low_mm=1e3*(p[:, 2].min()-DESK), high_mm=1e3*(p[:, 2].max()-DESK), fall=r.falls('headphones'))
