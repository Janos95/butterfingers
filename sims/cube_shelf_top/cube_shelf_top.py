"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-10-13/Fri_Oct_13_20%3A19%3A06_2023/recordings/MP4/22008760.mp4 | 0–2.083 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the puzzle cube out of the top compartment of a narrow white unit and put it on top of the unit. Recording: DROID AUTOLab+84bd5053+2023-10-13-20h-19m-06s (a person teleoperates a Franka, CC-BY 4.0).

The hand comes to the open front, grips the cube at 4.4 s (57 mm between the pads), pulls it out, lifts it past the front edge, lets go on top of the unit at 7.5 s and leaves.

Measured: unit .315 wide, .290 deep, boards 14 mm, its corner and turn, and the cube, by one fit of clicked corners in both room cameras and the wrist camera. The room camera 24400334's
calibration is about 27 degrees off in this session and the wrist's is unusable (MOUNT): both were fitted, so their pictures are ours and not an independent proof. The cube stands 7 mm
further right than the clicks in the room say: the wrist picture says so too, and only there no finger lands on it (28 of 37 places within 6 mm pass with both hands).
Why this recording: of three with the same motion, 20h-12m-07s turns the Franka's sixth joint past its end, and in 20h-18m-20s the cube stands so near the side board that the Franka's palm
touches it (16 of 32 at 3 mm; the recorded hand 32 of 32).
Second recording, 20h-18m-20s: from this sim's start its path misses the cube, which stood 5 cm further right; with the cube at that recording's own place, nothing else changed, it passes (37 of 37 places).
ready --physics: DOUBTFUL, "start 26/32 with the cube off by 5 mm and 4 deg": jaws open 85 mm round a cube of 57 mm that is turned 8 degrees.
Guesses: .095 kg; the cube's back and bottom colours. Left out: the metal poles in front, papers and small things on the desk; the picture on the wall is a grey sheet; the far office is a plain wall.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

CORNER, YAW = (.5906, .0641, .4661), 2.44                # front left upper corner of the unit in the arm's frame
MOUNT = [.0309, -.0751, .1227, .0021, .9760, .2161, -.0275], 366.1, 0.
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(X, D, z=0.):
    """A place on the unit: X to the right along its front, D behind its front, z from its top (m)."""
    return [round(CORNER[0]+c*D+s*X, 4), round(CORNER[1]+s*D-c*X, 4), round(CORNER[2]+z, 4)]


scene = dict(
    title='Take the puzzle cube out of the top compartment of the white shelf and put it on top of the shelf', task='cube_shelf_top', exposure=0.,
    arm=dict(arm(wrist=MOUNT), hand=('robotiq_hand', dict(grip=.057, full=True))),
    objects=[
        dict(name='room', model='cubby_board_room', at=[0, 0, 0]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
        dict(name='shelf', model='white_cubby', at=at(0, 0), yaw=YAW),
        dict(name='boxes', model='cubby_boxes', at=at(0, 0), yaw=YAW),
        dict(name='cube', model='puzzle_cube', at=at(.1539, .0500, -.2978), yaw=YAW+8.3, **loose('plastic', .095)),
    ],
    views=views('cube_shelf_top'),
)


def success(r):
    p = r.points('cube', of='shelf')                     # in the unit's frame: x inwards, y to the left, z up from its top
    m = p.mean(0)
    return dict(on_top=0 < m[0] < .290 and -.315 < m[1] < 0 and abs(p[:, 2].min()) < .004, hand_clear=np.linalg.norm(r.points('cube').mean(0)-r.frame('hand')[1]) > .08, put_down=r.falls('cube') < 1., still=r.speed('cube') < .02)
