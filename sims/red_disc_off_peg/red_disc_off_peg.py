"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-11-07/Tue_Nov__7_14%3A47%3A43_2023/recordings/MP4/22008760.mp4 | 0–3.583 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID AUTOLab+9aed6d7a+2023-11-07-14h-47m-43s (rank 2529): the upper of two red discs is drawn off the last peg of a number board (1 to 5) and laid on the table.
What happens: the jaws close on the upper disc at 6.9 s (39 mm), lift it straight off its peg and let it go at 10.4 s, lying flat; in the video it ends at (.498, -.245), here 4 mm beside that.
The package speaks of an orange disc and ten discs:
in the video it is a red one, and the board carries two red, an orange and a blue disc.
Measured: both room cameras fit (FINE); table height .103 from both, and from the grip: 3 mm higher and the jaws take both red discs.
The board from both cameras, then moved 8 mm along the jaws, since hand and cameras do not agree about peg 5;
its size is that of the board of ring_off_peg (same lab), whose room, table and models are used here; that sim is unchanged.
The wrist camera sits as fitted there.
The board slides 18 mm while the disc is drawn off, as it does a little in the video.
The jaws themselves do not move.
Guesses: all weights; the play of 3 mm on the peg.
Scissors, tray, key, carton, yellow block and the discs lying at the edge stand fixed.
What else the table can carry: the green cube to a side or into the tray's place, each of the four discs off its peg (two of them red: only the upper one can be meant), a disc laid left or right of the cube.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

RED, ORANGE, BLUE = (.78, .12, .01), (.86, .33, .0), (.05, .28, .64)               # RED as in seasonings.py, the others as in ring_sorting_lab.py
TABLE, TURN = .103, -113.4                                                       # TURN: peg 1 to peg 5
LENS = [.0315, -.0690, .1248, -.00175, -.98517, -.17138, .00779], 356.5, 0.       # AUTOLab's wrist camera, fitted on five recordings (ring_off_peg)
RACK = np.array([.6664, -.1230])
D = np.array([np.cos(np.radians(TURN)), np.sin(np.radians(TURN))])
peg = lambda n: [*map(float, RACK+.041*(n-3)*D)]
FIRST = TABLE+.0168

scene = dict(
    title='Take the top red disc off the last peg of the number board and lay it on the table', task='red_disc_off_peg', exposure=.35,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0387, full=True, points=.005))),
    objects=[
        dict(name='top_disc', model=('wide_disc', dict(rgb=RED)), at=[*peg(5), FIRST+.0099], **loose('wood', .0070)),
        dict(name='low_disc', model=('wide_disc', dict(rgb=RED)), at=[*peg(5), FIRST], yaw=40, **loose('wood', .0070)),
        dict(name='orange_disc', model=('wide_disc', dict(rgb=ORANGE)), at=[*peg(4), FIRST], yaw=80, **loose('wood', .0070)),
        dict(name='blue_disc', model=('wide_disc', dict(rgb=BLUE)), at=[*peg(1), FIRST], yaw=10, **loose('wood', .0070)),
        dict(name='rack', model=('ring_rack', dict(rings=())), at=[*map(float, RACK), TABLE+.0002], yaw=TURN, **loose('wood', .130)),
        dict(name='green_cube', model=('stacking_block', dict(size=(.030, .030, .032), rgb=(.03, .30, .20))), at=[.5900, -.0440, TABLE+.0003], yaw=-12, **loose('wood', .020)),
        dict(name='toys', model='table_toys', at=[0, 0, TABLE]),
        dict(name='big_orange', model=('wide_disc', dict(rgb=ORANGE)), at=[.4215, -.2600, TABLE+.0002]),
        dict(name='bench', model=('ring_sorting_bench', dict(ground=-.70-TABLE)), at=[.0845, -.7706, TABLE], yaw=-15.5),
        dict(name='stand', model='ring_sorting_stand', at=[0, 0, 0]),
        dict(name='room', model=('ring_sorting_room', dict(fringe=((1.75, -1.55), (.35, -1.75)), black=(((1.75, -1.50), (1.95, .20)), ((.30, -1.75), (-.9, -1.75))), stool=None, cabinet=None, chairs=((1.55, 1.25, 200), (.2, 1.7, 60), (2.6, 1.9, 100)))), at=[0, 0, 0]),
    ],
    views=views('red_disc_off_peg'),
)


def success(r):
    p, rack, t = r.points('top_disc'), r.points('rack'), r.track('rack')
    far = np.hypot(*(p[::7, None, :2]-rack[None, ::5, :2]).T).min()
    moved = lambda n: np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1])
    return dict(on_table=-.002 < p[:, 2].min()-TABLE < .003, flat=min(r.tilt('top_disc'), 180-r.tilt('top_disc')) < 5, beside_rack=far > .010,
                rack_stays=np.linalg.norm(t[-1]-t[0]) < .06 and r.tilt('rack') < 30, others_stay=all(np.linalg.norm(r.points(n, 'rack').mean(0)-r.points(n, 'rack', 0).mean(0)) < .06 for n in ('low_disc', 'orange_disc', 'blue_disc')) and moved('green_cube') < .06,
                put_down=r.falls('top_disc') < 1., still=max(r.speed('top_disc'), r.speed('rack')) < .02, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .04,
                beside_mm=1e3*far, rack_moved_mm=1e3*np.linalg.norm(t[-1]-t[0]))
