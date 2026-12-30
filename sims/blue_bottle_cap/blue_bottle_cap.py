"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-10/Thu_Aug_10_08%3A59%3A39_2023/recordings/MP4/20252535.mp4 | about 0–2.133 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Draw the clear cap off a purple spray bottle and put it on the table. Recording: DROID TRI+938130c4+2023-08-10-08h-59m-39s (a person teleoperates a Franka, CC-BY 4.0).

A long table with bowls of snacks, a remote, a steel flask and a wooden sorter. The jaws take the cap from above (3.5 s, 24 mm), draw it off (4.7 s), carry it a hand's width and let go of it 5 cm above the table (8.2 s); it falls and rolls a little.
Cut at 9.0 s: afterwards the recorded hand knocks against the bottle; `then` lifts the hand instead.
Measured: bottle, cap, bowls, remote, flask, sorter and tissues in both room cameras and the wrist camera (1 to 2 pixels).
Not as in reality: the cap is loose and the bottle stands still; in the video the tight cap drags the bottle 3 cm along before it comes off. The table slopes by .04 along x; here it is level.
Guessed: weights (cap 6 g, bottle 160 g), what the bags and bowls hold.
The rule asks for the cap on the table, beside the bowls, let go and still, the bottle standing."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, BOTTLE = -.0310, (.3985, -.0497)                     # table at the bottle; where the bottle stands
BOWLS = ((.3268, -.1854, .085), (.1983, .0908, .085), (.3827, .0728, .078))
THINGS = (('book', .572, -.113, 43, (.192, .245, .046)), ('slab', .468, -.325, 3, (.100, .220, .018), (.84, .85, .85)), ('slab', 1.95, -.05, 20, (.20, .05, .02), (.03, .03, .035)))

scene = dict(
    title='Take the frosted cap off the purple spray bottle and put it on the table', task='blue_bottle_cap', exposure=.6, then=dict(seconds=1.5, move=(0, 0, .12)), arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0236, full=True, points=.005))),
    objects=[
        dict(name='cap', model=('spray_cap', dict(opacity=.65)), at=[*BOTTLE, TOP+.1565], **loose('plastic', .006)),
        dict(name='bottle', model='grill_spray_bottle', at=[*BOTTLE, TOP+.0002], yaw=150., **loose('plastic', .16)),
        dict(name='bowl', model='block_bowl', at=[.3827, .0728, TOP+.0002], yaw=45., **loose('plastic', .12)),
        dict(name='remote', model='dark_remote', at=[.507, .031, TOP+.0002], yaw=39.8, **loose('plastic', .11)),
        dict(name='flask', model='yeti', at=[.5622, .2600, TOP+.0002], yaw=60., **loose('metal', .75)),
        dict(name='box', model=('sorter_box', dict(out=.055)), at=[.6483, .1173, TOP+.0002], yaw=-70.),
        dict(name='tissues', model='grey_tissue_box', at=[.5704, -.1210, TOP+.0464], yaw=40.),
        dict(name='crackers', model='snack_bowl', at=[.3268, -.1854, TOP+.0002], yaw=-60.),
        dict(name='paper_bowl', model=('snack_bowl', dict(bag=False)), at=[.1983, .0908, TOP+.0002]),
        dict(name='plates', model='paper_plates', at=[.2395, .3076, TOP+.0002]),
        dict(name='carton', model='brown_open_carton', at=[.420, .390, TOP], yaw=-55.6),
        dict(name='tub', model='clear_box', at=[.985, .170, TOP+.0002], yaw=129.),
        dict(name='tub_lid', model='box_lid', at=[1.140, .470, TOP+.0002], yaw=22.),
        dict(name='laptop', model=('silver_laptop', dict(q0=112.4, fixed=True)), at=[1.560, .330, TOP], yaw=-55.),
        dict(name='room', model=('white_long_table', dict(things=THINGS)), at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('blue_bottle_cap'),
)


def success(r):
    p, c = r.points('cap'), r.frame('cap')[1]
    low, mid = p[:, 2].min()-TOP, p.mean(0)
    return dict(on_table=low < .004 and mid[2]-TOP < .030, beside_bowls=all(np.hypot(mid[0]-x, mid[1]-y) > q for x, y, q in BOWLS), bottle_stands=r.tilt('bottle') < 30,
                put_down=r.falls('cap') < 1.3, still=r.speed('cap') < .05, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, off_bottle_mm=1e3*np.linalg.norm((c-r.frame('bottle')[1])[:2]))
