"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-07/Mon_Aug__7_18%3A13%3A58_2023/recordings/MP4/23404442.mp4 | 0–2.6 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open a laptop that is ajar. Recording: DROID TRI+938130c4+2023-08-07-18h-13m-58s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles; its jaws stay open the whole time. The lid stands 10 degrees open. One finger goes into the gap under its front edge (3 to 5 s), lifts it and pushes it on until it
stands upright (9 s); then the hand goes away.
Room, table and arm as in laptop_shut, 20 minutes earlier; one room camera was moved since, both were fitted anew. Laptop and wooden box from 24 clicks in both room cameras in one fit (2 px on average, 6 at
most): the lid goes from 10.4 to 89.3 degrees, the table stands at the same height as in the other sim to 1 mm. The laptop's base has the same corners in the pictures before and after, so it is fixed.
The lid's hinge: a laptop's lid holds where it is left, and in the video it does so at 10 degrees already, so its friction must be more than its weight there (.60 Nm for .55 kg); .75 Nm is taken, not the .45 of the
other sim, whose lid never rests that low. Guesses: this weight and all others. Fixed: the small toys, bottle, tray, tissue box, storage box, screen. Not there: the paper plate, the carton's lid, the cables.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose

TOP, FRONT, YAW, BOX, START = -.1957, (.4098, .2524), -43.9, (.6827, .1326), 10.4
THINGS = (('block', .356, .012, 133, (.058, .028, .014), 'yellow'), ('block', .495, -.043, 20, (.030, .024, .024), 'blue'), ('wedge', .545, -.068, 30), ('block', .461, -.141, 38, (.058, .028, .028), 'yellow'),
          ('octagon', .4735, -.178, 0), ('block', .531, -.158, 45, (.052, .028, .028), 'blue'), ('tray', .681, -.110, 7), ('tissue', .855, -.315, 30), ('carton', 1.215, -.255, 65))

scene = dict(
    title='Open the laptop at least 65 degrees', task='laptop_open', exposure=.8, real={'laptop/lid': 89}, arm=arm(),
    objects=[
        dict(name='room', model=('white_grey_room', dict(things=THINGS, heaps=((.625, -.290, 60, .115, .075, .055), (1.075, .385, 0, .050, .035, .055)), sign=(.426, -.440, 107))), at=[0, 0, TOP]),
        dict(name='far', model='far_things', at=[0, 0, TOP]),
        dict(name='toybox', model='clear_box', at=[1.275, .035, TOP+.0002], yaw=95),
        dict(name='toylid', model='box_lid', at=[1.275, .035, TOP+.1165], yaw=95),
        dict(name='laptop', model=('silver_laptop', dict(q0=START)), at=[*FRONT, TOP], yaw=YAW, joints={'lid': dict(hinge(.55, .226, 'stiff'), angle=START, friction=.75)}),
        dict(name='box', model='sorter_box', at=[*BOX, TOP+.0002], yaw=-169.0, **loose('wood', .60)),
        dict(name='tumbler', model='black_tumbler', at=[.4985, .0308, TOP], **loose('metal', .36)),
        dict(name='cup', model=('paper_cup', dict(r=.0450, foot=.0300, height=.132, twigs=True)), at=[.850, .530, TOP+.0002], yaw=30, **loose('paper', .015)),
        dict(name='spray', model='small_spray', at=[1.005, .468, TOP], **loose('plastic', .08)),
        dict(name='bottle', model='yeti', at=[.470, -.3005, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('laptop_open'),
)


def success(r):
    q, near = r.angle('laptop/lid'), ('box', 'tumbler', 'cup', 'spray')
    return dict(open=q > 65, was_ajar=r.angle('laptop/lid', 0) < 15, still=abs(q-r.angle('laptop/lid', -min(30, len(r.states)))) < 1, others_stand=all(r.tilt(n) < 30 for n in near), open_deg=q,
                others_there=all(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) < .06 for n in near))
