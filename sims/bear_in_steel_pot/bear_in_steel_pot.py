"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-05-28/Sun_May_28_16%3A47%3A28_2023/recordings/MP4/20521388.mp4 | 0–4.48 s (54 fps video, 3.6× the robot’s speed) | Licence: CC BY 4.0

Pick up the orange toy from the stove and put it in the steel pot in the sink. Recording: DROID RAIL+t3d58310+2023-05-28-16h-47m-28s (17 s, a person teleoperates a Franka, CC-BY 4.0).

The birch toy kitchen of bottle_toy_sink. The orange toy, a stack of round lumps, lies among the dials between four burners. The hand looks for it a while, closes on its lower end (10.5 to 10.9 s, 40 mm), carries it 32 cm over the front
burner to the sink, lowers it into the steel pot that stands there and opens (14.9 s).
Measured: the kitchen's place, the pot and the toy in one fit with small corrections of the three cameras (burners, sink, 1 to 3 px); the counter's height from the fingertips, which touch it at the grip. All of it then moved
8 mm sideways and 6 mm down, so that the jaws close round the middle of the toy and their tips do not cut into the counter. Kitchen: sizes from three other recordings. Guessed: weights, the pot's wall, the room.
ready --physics: DOUBTFUL, friction x1.5: 2/8.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

SINK = -.0702                                            # its floor, below the counter
KITCHEN, YAW = (.5103, -.0512, -.1835), -88.3
POT = .0989, .0981
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """A place on the kitchen: x to the right and y to the back from the front left corner of the sink, z above the counter."""
    return [round(float(KITCHEN[0]+c*x-s*y), 4), round(float(KITCHEN[1]+s*x+c*y), 4), round(KITCHEN[2]+z, 4)]


scene = dict(
    title='Pick up the orange toy from the stove and put it in the steel pot in the sink', task='bear_in_steel_pot', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0400, full=True, points=.005))),
    objects=[
        dict(name='bear', model='orange_bear', at=at(-.1876, .1645, .0133), yaw=round(YAW-47.5, 1), **loose('plastic', .030)),
        dict(name='pot', model=('small_steel_pot', dict(r=.0624, height=.0650)), at=at(*POT, SINK+.0011), yaw=YAW, **loose('metal', .180)),
        dict(name='kitchen', model=('yellow_kitchen', dict(ground=-.60)), at=at(0, 0), yaw=YAW),
        dict(name='stand', model=('rail_stand', dict(ground=round(KITCHEN[2]-.60, 4))), at=[0, 0, 0]),
        dict(name='room', model=('rail_lab', dict(ground=round(KITCHEN[2]-.60, 4))), at=[0, 0, 0]),
    ],
    views=views('bear_in_steel_pot'),
)


def success(r):
    p, q = r.points('bear'), r.frame('pot')[1]
    hand = np.linalg.norm(p-r.frame('hand')[1], axis=1).min()
    return dict(in_pot=np.hypot(*(p-q)[:, :2].T).max() < .0640 and .001 < p[:, 2].min()-q[2] < .015, pot_stays=np.hypot(*(q-r.frame('pot', 0)[1])[:2]) < .04 and r.tilt('pot') < 5 and abs(q[2]-r.frame('pot', 0)[1][2]) < .004,
                put_down=r.falls('bear') < 1.5, still=max(r.speed(n) for n in ('bear', 'pot')) < .03, hand_clear=hand > .03,
                off_mm=1e3*np.hypot(*(p.mean(0)-q)[:2]), low_mm=1e3*(p[:, 2].min()-q[2]), fall=r.falls('bear'), pot_mm=1e3*np.hypot(*(q-r.frame('pot', 0)[1])[:2]), hand_mm=1e3*hand)
