"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-06-30/Fri_Jun_30_13%3A29%3A12_2023/recordings/MP4/20521388.mp4 | 0–3.85 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Two steps at the toy kitchen: the corn from the wooden counter onto the red plate, then the tap away from over the sink. Recording: DROID RAIL+80edfcb1+2023-06-30-13h-29m-12s (23.3 s; a person teleoperates a Franka, CC-BY 4.0).

The way back of corn_off_tap_over. The jaws take the corn at 4.5 s, lay it on the plate at 7 s, grip the tap's cone at 12.8 s and bring the spout from over the sink to beside it, until 14.5 s.
Only the first 15.4 s are used, until the jaws are open and off the cone; the kept path is unchanged. Afterwards the hand carries the plush flower, squeezed to half its size, which a stiff model cannot do,
and on the way there the Franka's wider palm would hang on the post of the wall: that post already keeps it up to 4 cm beside the recorded path while its jaws open.
In the video the corn ends at (.596, .127), here 7 mm from there. The real spout is at 72 degrees at the start, 11 while it is held at the end, and springs back to 16 when the jaws let go (the real tap leans and gives); here it stays at 8.
Measured in the two room cameras (repaired `droid fix`, outlines looked at): the kitchen from seven marks and the ring of the tap's foot, all within 2.7 pixels; the spout's angles from its cone in both cameras; plate, corn, carrot and flower from their outlines.
Kitchen, plate and corn are the models of corn_off_tap_over, measured there.
Weak: the real pipe stands 3 mm nearer the arm than the ring of its foot, ours straight above it.
Guessed: the weights of corn (40 g), plate (60 g) and spout, the friction of its joint. Friction was not tuned. The flower, the carrot and the flower boxes are fixed, nothing touches them.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose

FOOT, YAW = (.6760, -.2263, -.2008), 2.23
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
START = 72                                          # degrees the spout stands over the sink at the start


def at(x, y, z=0.):
    """A place seen from the tap's foot: x away from the arm, y to the left, z above the sink's ledge."""
    return [FOOT[0]+c*x-s*y, FOOT[1]+s*x+c*y, FOOT[2]+z]


scene = dict(
    title='Put the corn on the red plate and turn the spout of the grey tap away from the sink', task='corn_on_tap_away', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.027, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model=('toy_kitchen', dict(turn=START, ground=-.6411, planters=(-.019, -.010, -.005), fine=True, slim=True)), at=at(0, 0), yaw=YAW, joints={'spout': dict(mass=.06, friction=.2, damping=.005, mu=.5, limits=[-.255, 1.9199])}),
        dict(name='plate', model=('rail_red_plate', dict(floor=.0755)), at=[.6126, .1264, FOOT[2]-.0043], **loose('plastic', .06)),
        dict(name='corn', model=('toy_corn', dict(length=.094, r=.0150)), at=[.5175, .2409, FOOT[2]-.0043], yaw=22.4, **loose('plastic', .04)),
        dict(name='carrot', model=('plush_carrot', dict(length=.084)), at=[.6343, .0050, FOOT[2]-.0043], yaw=170.5),
        dict(name='flower', model='flower', at=[.5040, .0455, FOOT[2]-.0044], yaw=20),
        dict(name='stand', model='rail_stand', at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    real={'kitchen/spout': -56},                    # degrees the spout turns in the video, after it has sprung back by 5
    views=views('corn_on_tap_away'),
)


def success(r):
    q, q0, corn, low = r.angle('kitchen/spout'), r.angle('kitchen/spout', 0), r.points('corn').mean(0), r.points('corn')[:, 2].min()
    beside = np.linalg.norm(corn[:2]-r.frame('plate')[1][:2])
    return dict(corn_on_the_plate=beside < .060 and abs(low-(r.frame('plate')[1][2]+.0022)) < .004 and abs(90-r.tilt('corn', axis=(1, 0, 0))) < 10, plate_upright=r.tilt('plate') < 30, beside_the_sink=-20 < q < 30, was_over_the_sink=q0 > 50,
                put_down=r.falls('corn') < 1., still=abs(q-r.angle('kitchen/spout', -min(30, len(r.states)))) < 1 and r.speed('corn', .2) < .03, turned_deg=q-q0, corn_cm=100*beside)
