"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-06-17/Sat_Jun_17_11%3A50%3A34_2023/recordings/MP4/20540549.mp4 | 0–3.867 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the glass lid, which lies on two folded towels, on the black pot. Recording: DROID REAL+de601749+2023-06-17-11h-50m-34s (a person teleoperates a Franka, CC-BY 4.0).

The hand grips the lid's knob at 5.7 s (46 mm), carries the lid in an arc over the pot, lets it down at 12 to 14 s, lets go at 15 s and rises.

Measured: both room cameras' stored poses were wrong in this session (20540549 by 17 degrees, 23960472 by 1): fitted again to the arm's fingertips and outline over two recordings (1.4 and 1.0 px), so the room
pictures are ours; the wrist camera is fitted to towels, pot, lid and table in three frames. Table, pot, lid, bowl: circles in both cameras (about 1 px); knob: its outline (disc 60 mm, ball 46 mm; the jaws recorded 45);
towels, doors, boards: triangulated corners.
The lid's start is 1.4 mm further left than the circle fitted to its band in the video and 3.9 mm from the clicks on its knob: from there (pose fit: the middle of 24 of 37 places within 6 mm where both hands pass)
its ring falls into the pot. In the video the held lid runs 3 to 4 mm further left than it did here from the clicked place, all the way.
With the hand up to 3 mm off 27 of 32 pass with the recorded hand, 24 of 32 with the Franka's arm (.52 mm overlap); with 1 mm 32 of 32 with the arm: the ring has 3.2 mm of room on each side.
ready --physics: DOUBTFUL black_pot_lid_on: start 24/32 with the lid off by 5 mm and 4 deg (more than the ring's room); the other checks are ok.
Second recording, 11h-52m-48s, with pot, lid and towels at their own places there: passes.
Guessed: masses (pot 1.2 kg, lid .55 kg), friction, the depth of the ring under the lid (5.5 mm) and its play in the pot (3.2 mm all round): no camera sees them. The lid is drawn as a pale solid dome, our pictures
know no glass: on the pot the real one looks dark. Towels are stiff flat pieces. The last second, in which the hand rises 5 cm, is not in the recording, which ends as it begins to."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU, loose

TABLE = -.2280
LENS = [.0371, -.0755, .1386, -.0022, .9855, .1697, -.0069], 366.8, 0.


def table(pot, lid, lid_yaw=0.):
    """The round table with its things; both lid sims use it. pot, lid: places in the arm's frame."""
    return [
        dict(name='room', model='small_room', at=[0, 0, 0]),
        dict(name='stand', model=('robot_stand', dict(ground=-.955)), at=[0, 0, 0]),
        dict(name='table', model='pot_table', at=[.683, -.033, TABLE]),
        dict(name='towels', model='towels', at=[0, 0, TABLE], friction=MU['cloth']),
        dict(name='things', model='small_things', at=[0, 0, TABLE]),
        dict(name='pot', model='black_pot', at=pot, yaw=29, **loose('metal', 1.2)),
        dict(name='lid', model='pot_towels_lid', at=lid, yaw=lid_yaw, **loose('plastic', .55)),
        dict(name='bowl', model='pot_red_bowl', at=[.891, .006, TABLE+.0002], **loose('plastic', .09)),
        dict(name='cup', model='steel_cup', at=[.846, .172, TABLE+.0002], yaw=70, **loose('metal', .14)),
    ]


scene = dict(
    title='Put the glass lid on the black pot', task='black_pot_lid_on', exposure=.25, arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.046, full=True))),
    objects=table([.6006, -.1285, TABLE+.0047], [.5790, .1714, TABLE+.0127]),
    views=views('black_pot_lid_on'), then=dict(seconds=1., move=[0, 0, .05]), clearance=3.2,
)


def success(r):
    lid, pot = r.frame('lid')[1], r.frame('pot')[1]
    p, start = r.track('pot'), r.frame('lid', 0)[1]
    return dict(lid_on_pot=np.linalg.norm((lid-pot)[:2]) < .006, seated=abs(lid[2]-pot[2]-.1055) < .003 and r.tilt('lid') < 3, was_beside=np.linalg.norm((start-pot)[:2]) > .15,
                pot_stands=r.tilt('pot') < 30 and np.linalg.norm(p[-1]-p[0]) < .06, released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls('lid') < 1., still=r.speed('lid') < .03)
