"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0068/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4889.840,4901.760 | 4889.840–4901.760 s | Licence: CC BY 4.0

Shut a box file that lies open on a table.
Recording: hifi4_close_the_folder__0068_339, right hand, TABLE_Z .757.
The case lies on the table with its spine flat and its cover upright behind it.
The hand comes in from the left at the height of the cover's upper edge, closes over the edge while it already moves
(4.4 to 4.9 s), swings the cover over to the front (to 6.0 s), lets it go and presses it down (6.8 s).
Cover and spine are one piece on one hinge, the crease at the bottom: the tips stay 259 to
264 mm from the crease while the cover turns by about 82 degrees, on a circle of 277 mm fitted to 1.2 mm rms.
Outline of case, cover and table: from wrist frames laid on the table's top.
Guesses: mass and friction of the cover, the crease between spine and cover does not bend, what lies in the case, the room.
At the moment the jaws shut on the moving cover (4.8 s) the recorded hand overlaps it by 1.02 mm (0.8 to 1.1 mm for covers 1.5 to 2 mm thick and 1 mm more or less deep); the Franka's, on its own path, stays at 0.03 mm.
A second recording of the file, 356, laid on the crease that its own path draws (268 mm, 1.0 mm rms), shuts it too.
That path is ours (fitting the path again would overwrite it)."""
import numpy as np

from engine.compile import mat_quat
from engine.materials import GLIDE, hinge, loose

FLOOR = -.74
YAW = 33.5                                               # from the crease to the free edge of the shut file
F, N = np.array([np.cos(np.radians(YAW)), np.sin(np.radians(YAW))]), np.array([-np.sin(np.radians(YAW)), np.cos(np.radians(YAW))])
CREASE = -.085*F+.1345*N                                 # its middle
PEN = np.array([[.206, .500], [.248, .352]])             # both ends of the marker, cap first
ALONG, UP = np.array([*(PEN[1]-PEN[0])/np.linalg.norm(PEN[1]-PEN[0]), 0]), np.array([0, 0, 1.])

scene = dict(
    title='Close the box file', task='hifi4_close_the_folder__0068_339', exposure=.5,
    objects=[
        dict(name='file', model='cream_box_file', at=[*CREASE.tolist(), .0002], yaw=YAW, joints={'cover': hinge(mass=.25, width=.2675)}),
        dict(name='table', model=('veined_table', dict(size=(.72, .75))), at=[.0385, .357, 0], yaw=32),
        dict(name='clip', model='bulldog_clip', at=[.020, .500, .0009], yaw=150),
        dict(name='marker', model='board_marker', at=[*PEN.mean(0).tolist(), .0104], quat=[float(v) for v in mat_quat(np.column_stack([UP, np.cross(ALONG, UP), ALONG]))]),
        dict(name='chair', model='office_chair', at=[-.84, .06, FLOOR], yaw=70, **loose('metal', 11., glide=GLIDE)),
        dict(name='chair2', model=('shell_chair', dict(rgb=(.12, .18, .30))), at=[.70, 1.25, FLOOR], yaw=150),
        dict(name='room', model=('loft', dict(x0=-3.6, x1=3.0, y0=-2.6, y1=3.4, floor='grey', back='white', left='white')), at=[0, 0, FLOOR]),
    ],
    views=[dict(eye=(.62, -.40, .66), target=(-.05, .18, .06), fov=52), dict(eye=(-.70, -.30, .60), target=(-.02, .18, .06), fov=52)],
)


def success(r):
    q = r.angle('file/cover')
    return dict(shut=q < 2, was_open=r.angle('file/cover', 0) > 70, still=abs(q-r.angle('file/cover', -50)) < .5, hand_away=np.linalg.norm(r.points('file/cover')-r.frame('hand')[1], axis=1).min() > .08,
                cover_deg=q)
