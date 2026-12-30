"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-06-11/Sun_Jun_11_16%3A42%3A32_2023/recordings/MP4/23897859.mp4 | 0–8.867 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID ILIAD+j807b3f8+2023-06-11-16h-42m-32s: a navy steel mug is taken out of the sink and hung by its handle on the two hooks over the dish rack.

8.7 s: the jaws close over the rim of the mug (one finger inside, 4 mm); it is lifted out of the sink, carried 65 cm to the left and laid on its side. 22 to 29 s: the handle, on top now, is pushed over the tips
of the two hooks from the room's side; 29.5 s: the jaws open, the mug swings 20 degrees to its rest and hangs. (DROID, CC-BY 4.0.)
Measured in both room cameras (FINE): counter, tap, hooks (tips within 1 to 2 px), the mug (96 mm wide, 105 high) and the corners of its handle while the hand carries it (four points, six frames, 1 to 6 mm; the sim's handle
is within 3 mm of them across the hand and 5 to 10 along it); the sink's right wall and depth from the wrist picture (5 mm).
The mug hangs by the last 4 and 17 mm of the two hooks, as the picture of the end shows it, so a push
a few mm short ends on one hook or none: the rule asks for one hook at least.
Guesses: the mug's weight (330 g, steel, double wall)."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, FLOOR = -.048, -.173                                # the counter, the sink's floor
YAW, TAP, HOOKS = -18.4, (.700, -.565), (.6814, .1226)
MUG = (.3819, -.5257)

scene = dict(
    title='Take the blue mug out of the sink and hang it by its handle on a hook over the dish rack', task='mug_on_rack_hook', exposure=.5,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.006, full=True, points=.005))),
    objects=[
        dict(name='counter', model=('office_sink_counter', dict(sink=(-.455, -.075, -.150, .272), deep=.125)), at=[*TAP, TOP], yaw=YAW),
        dict(name='rack', model='hook_rack', at=[*HOOKS, TOP+.0002], yaw=-19.5),
        dict(name='mug', model='steel_mug', at=[*MUG, FLOOR+.0004], yaw=-24., **loose('metal', .33)),
        dict(name='bowl', model='small_white_bowl', at=[.625, -.775, TOP+.0003]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('mug_on_rack_hook'),
)


def on_hooks(r):
    """How many of the two rods towards the room pass through the hole of the mug's handle."""
    R, o = r.frame('mug')
    c, s = np.cos(np.radians(-19.5)), np.sin(np.radians(-19.5))
    n = 0
    for y, tip in ((.0155, -.1130), (-.0150, -.1150)):
        x = np.linspace(tip, -.040, 60)
        rod = np.c_[HOOKS[0]+c*x-s*y, HOOKS[1]+s*x+c*y, np.full(60, TOP+.3517)+np.clip(-.1010-x, 0, .012)*.6]
        p = (rod-o)@R                                    # in the mug's own frame: the strap of the handle fills y -.0075 to .0075
        n += any((abs(p[:, 1]) < .006) & (p[:, 0] > .0475) & (p[:, 0] < .0750) & (p[:, 2] > .0285) & (p[:, 2] < .0825))
    return n


def success(r):
    R, o = r.frame('mug')
    middle = (o+.0525*R[:, 2])[2]                        # it hangs when its middle is well below the rods that go through its handle, however far it has swung
    hand = np.linalg.norm(r.points('mug')-r.frame('hand')[1], axis=1).min()
    return dict(out_of_sink=o[2] > TOP+.10, on_hook=on_hooks(r) >= 1, hangs=middle < TOP+.3517-.030 and r.falls('mug') < 1.,
                released=hand > .03, still=r.speed('mug') < .03)
