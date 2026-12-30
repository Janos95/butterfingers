"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-23/Mon_Oct_23_17%3A05%3A04_2023/recordings/MP4/28451778.mp4 | 0–2.73 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull a light wooden chair out from under a table by its top rail. Recording: DROID TRI+52ca9b6a+2023-10-23-17h-05m-04s (11.6 s).

The jaws come down over the top rail 8 cm right of its middle (4.7 s), draw the chair 34 cm back while it turns by 16 degrees, and open at 8.9 s.
Measured: the chair's rail, posts, seat and lattice from both room cameras and the wrist camera (only while the hand stands still), the floor from a speck and the mat's corner in two wrist pictures (.80 m below the
arm, 4 mm apart), the table's edge, the things on it and the walls from the room cameras. World levelled by .018, .008: the hand keeps its height to 3 mm while the chair slides, the table and the door frames agree
to half a degree. The chair stands where the closing jaws find its rail: within 5 mm of where the pictures say.
Guessed: the chair's weight (5.5 kg), the shape of its legs below the seat (hidden), all physics values. The cloth hangs stiffly, its lemons are painted anew; the cables, the robot's screen and what stands behind it are left out."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import GLIDE, loose

TOP, FLOOR = -.0310, -.8000
AT, YAW = (.5665, .2724), -47.0                          # the chair, at the start
OTHERS = [(1.53, .30, 220), (1.775, -.985, 135), (1.06, -1.13, 122), (.150, -.850, 47)]        # the other chairs round the table

scene = dict(
    title='Pull the chair at least 22 cm out from under the table with the lemon tablecloth', task='chair_from_table', exposure=-.35,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0263, full=True, points=.005))),
    objects=[
        dict(name='room', model='lemon_room', at=[0, 0, 0]),
        dict(name='table', model='lemon_table', at=[-.001, -.443, TOP], yaw=38.4),
        dict(name='chair', model='lattice_chair', at=[*AT, FLOOR+.0002], yaw=YAW, **loose('wood', 5.5, glide=GLIDE)),
        dict(name='things', model='lemon_things', at=[0, 0, TOP]),
        *[dict(name=f'other_{i}', model='lattice_chair', at=[x, y, FLOOR+.0002], yaw=a) for i, (x, y, a) in enumerate(OTHERS)],
        dict(name='post', model='stanchion', at=[2.60, .03, FLOOR], yaw=40),
        dict(name='stand', model=('robot_stand', dict(ground=FLOOR)), at=[0, 0, 0]),
    ],
    real={'chair': 0.},                                      # it slides: the closed hand rises by 4 mm at most, while it tilts by some 12 degrees about the rail
    views=views('chair_from_table'),
)


def success(r):
    m, at = r.frame('chair')
    ahead = np.array([np.cos(np.radians(YAW)), np.sin(np.radians(YAW))])
    back = float((r.frame('chair', 0)[1][:2]-at[:2]) @ ahead)       # how far it came out from where it stood, away from the table
    return dict(out=back > .22, stands=r.tilt('chair') < 3 and abs(at[2]-FLOOR) < .01, still=r.speed('chair') < .02, hand_clear=np.linalg.norm(r.points('chair')-r.frame('hand')[1], axis=1).min() > .05, back_cm=100*back)
