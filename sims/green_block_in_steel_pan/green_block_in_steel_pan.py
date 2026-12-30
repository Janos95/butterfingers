"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-06/Fri_Oct__6_09%3A56%3A59_2023/recordings/MP4/20521388.mp4 | 0–1.05 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the green wooden block into the steel frying pan.
Recording: DROID RAIL+d027f2ae+2023-10-06-09h-56m-59s (a person teleoperates a Franka, CC-BY 4.0).

4.2 s: the fingers shut on the cube (40 mm) at the near left of the desk, lift it 12 cm, carry it 33 cm to the right over the pepper and open over the pan at 7.2 s; the cube stands flat on the pan's floor.
Measured in the two room pictures (cameras fitted anew to the arm's outline): the desk's edges, then every thing as a point or a circle on the desk, checked by drawing the models over both pictures.
The desk is taken as level; the block and the pan were then shifted by 3 mm, the distance by which the pictures lag behind the hand.
Same desk as frying_pan_right, filmed 37 s earlier: its models of pan, pepper, doughnut, tomato, cloth and shelf are used again.
In the recording the cube pushes the pan about 2 cm away while it is set down; here the pan moves less.
The rule allows 3 cm.
The recorded path stood in 21 of 32 tries with the Franka 3 mm off: its path is therefore ours, same grip, same place.
Guesses: the weights, friction by material.
Left out: a strip of green tape on the desk.
The room is simplified."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

Z = -.0524                                                 # the desk's top

scene = dict(
    title='Put the green block into the steel frying pan', task='green_block_in_steel_pan', exposure=.4, start_over='path first',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.037, full=True, points=.005))),
    objects=[
        dict(name='block', model='octagonal_block', at=[.5593, .1564, Z+.0002], yaw=0, **loose('wood', .030)),
        dict(name='pan', model='corn_steel_pan', at=[.5871, -.1767, Z+.0002], yaw=-80, **loose('metal', .16)),
        dict(name='pepper', model=('bell_pepper', dict(r=.0251, height=.0540, rgb=(.90, .17, .03))), at=[.6502, .0105, Z+.0002], yaw=30, **loose('plastic', .03)),
        dict(name='doughnut', model='doughnut', at=[.7620, -.0259, Z+.0002], **loose('plastic', .03)),
        dict(name='tomato', model=('cafe_tomato', dict(r=.0215)), at=[.7430, -.1390, Z+.0002], **loose('plastic', .03)),
        dict(name='yellow', model=('stacking_block', dict(size=(.0420, .0290, .0420), rgb=(.86, .84, .04))), at=[.7520, -.2290, Z+.0002], yaw=68, **loose('wood', .03)),
        dict(name='cloth', model=('corn_cloth', dict(outline=((.630, .203), (.690, .165), (.754, .126), (.830, .180), (.848, .250), (.760, .262), (.660, .262)), mid=(.745, .205), h=.022, seed=4)), at=[.014, .010, Z+.0002]),
        dict(name='desk', model=('walnut_desk', dict(size=(.470, .630), shelf=(.475, .670, .1400))), at=[.4670, -.2810, Z], yaw=2.0),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.120, .240))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('green_block_in_steel_pan'),
)


def success(r):
    R, p = r.frame('pan')
    q = (r.points('block')-p) @ R
    others = 'pepper', 'doughnut', 'tomato', 'yellow'
    return dict(in_pan=np.hypot(q[:, 0], q[:, 1]).max() < .066 and q[:, 2].max() < .055, on_its_floor=q[:, 2].min() < .008, pan_stays=np.linalg.norm(p-r.frame('pan', 0)[1]) < .06 and r.tilt('pan') < 30,
                others_stay=max(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) for n in others) < .06,
                put_down=r.falls('block') < 1.3, still=r.speed('block') < .05, let_go=np.linalg.norm(r.points('block')-r.frame('hand')[1], axis=1).min() > .03)
