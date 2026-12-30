"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-07-21/Fri_Jul_21_12%3A59%3A06_2023/recordings/MP4/22008760.mp4 | 0–2.033 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the blue ring off its peg and put it on the table. Recording: DROID AUTOLab+84bd5053+2023-07-21-12h-59m-06s
(a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws close on the ring on peg 2 (5.0 s), 40 mm wide by the recording, lift it off, carry it 15 cm to the right and let go with it on the table (7.4 s).
The table's height comes from the hand while it lets go (2 mm lower since 24 December: the real finger tips reach 2 mm further than the CAD's); rack, ring and table's screw holes from the wrist camera, 2 to 5 mm; both room cameras were off (up to 12 degrees) and were solved anew from
17 points on the rack and the ring: 1 px, and the arm's outline lies within 3 px.
Guesses: masses, the ring's hole (9 mm on a peg of 6.4), the room behind the table."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

BLUE = (.05, .28, .64)                                                           # as in ring_sorting_lab.py
TABLE, TURN = -.040, 3.2                                                         # TURN: peg 1 to peg 5
LENS = [.0315, -.0690, .1248, -.00175, -.98517, -.17138, .00779], 356.5, 0.       # AUTOLab's wrist camera, fitted on five recordings
RACK = np.array([.6352, -.0019])
PEG2 = RACK-.041*np.array([np.cos(np.radians(TURN)), np.sin(np.radians(TURN))])

scene = dict(
    title='Take the blue ring off the wooden rack and put it on the table', task='ring_off_peg', exposure=.35,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0380, full=True))),
    objects=[
        dict(name='ring', model=('painted_ring', dict(rgb=BLUE, r=.0190)), at=[*map(float, PEG2), TABLE+.0166], **loose('wood', .0070)),
        dict(name='rack', model=('ring_rack', dict(rings=())), at=[*map(float, RACK), TABLE], yaw=TURN, **loose('wood', .130)),
        dict(name='bench', model=('ring_sorting_bench', dict(ground=-.70-TABLE)), at=[.255, -.665, TABLE]),
        dict(name='stand', model='ring_sorting_stand', at=[0, 0, 0]),
        dict(name='room', model=('ring_sorting_room', dict(fringe=None, stool=(1.20, .45), cabinet=(1.55, -.75, -20.), chairs=((1.95, .55, -20), (1.7, 1.4, 60), (.6, -2.0, 100)))), at=[0, 0, 0]),
    ],
    views=views('ring_off_peg'),
)


def success(r):
    p, rack, t = r.points('ring'), r.points('rack'), r.track('rack')
    far = np.hypot(*(p[::7, None, :2]-rack[None, ::5, :2]).T).min()
    return dict(on_table=-.002 < p[:, 2].min()-TABLE < .003, rests=settled(r, 'ring'), beside_rack=far > .010,
                rack_stays=np.linalg.norm(t[-1]-t[0]) < .06 and r.tilt('rack') < 30, put_down=r.falls('ring') < 1., still=max(r.speed('ring'), r.speed('rack')) < .02,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .04,
                beside_mm=1e3*far, rack_moved_mm=1e3*np.linalg.norm(t[-1]-t[0]))
