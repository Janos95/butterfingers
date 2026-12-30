"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-08-16/Wed_Aug_16_17%3A13%3A27_2023/recordings/MP4/25455306.mp4 | 0–7.317 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the blue spring clip off the table and hang it by its loop on a peg of the black stand.
Recording: DROID PennPAL+acda9df3+2023-08-16-17h-13m-27s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

In the video: 10.1 to 10.6 s the jaws shut on the wire rings of the clip's spring; 12 to 23 s it is carried over and its loop is threaded onto the peg that points away from the
outside camera, on the second pair from below; 24.1 to 24.2 s it is let go and swings down.

Measured. Both room cameras and the wrist camera by the chessboard on the table (squares of 40 mm) in twelve wrist pictures, the finger pins and the clip's own track, in one fit (1.9 pixels):
the cameras that came with the recording were up to 90 pixels off. The table lies 43 mm below the arm's foot. The stand's foot by its rim in three cameras; its pole leans by 1.2 degrees; the pegs
by both room cameras and the wrist pictures of 23.7 to 29.8 s (3 pixels). The clip by its pin and its rings; one handle rests on the stand's foot, as in the video. Tape, cup, flask, tissue box, papers by their outlines.

Guessed: all weights (clip 55 g, stand 1.4 kg). No friction is tuned, nothing is moved for the replay; the stand may stand 6 mm elsewhere (36 of 37 places pass), the clip too (34 of 37).
Not as in the video: in the last 0.3 s before the jaws open the peg turns the clip off in the jaws; in the video it stays straight until they open. It then hangs on the same peg.
Simple: the clip is one stiff piece, spring and all; the bits of the tag sheets are made up; people, cables and most of the office are left out; the arm stands on the usual DROID table.
`seen_arm` says WRONG for camera 25455306: 3 pixels off at the grip, 18 (12 mm) at the end. The board on the table lies right in the same pictures to 2 pixels, so we take the camera for right and
the recorded joints for a little off there (the fit gets better with joint 5 turned by 1.2 degrees).
`ready --physics` DOUBTFUL: 27 of 32 with clip and stand 5 mm and 4 degrees off; with friction x1.5 4 of 8.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0322, -.0747, .1401, .00025, .98802, .15428, .00207], 370.1, 0.         # the wrist camera, fitted to the chessboard in twelve pictures and the finger pins
TOP = -.0430                                             # the table
TREE = .6410, .0850


def clip(x, y, z, yaw, a, b):
    """The lying clip: its loop's tip, where its handles point, and how its under side rises along it (a) and across (b)."""
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    u, v = np.array([c, s, a]), np.array([-s, c, b])
    u /= np.linalg.norm(u); n = np.cross(u, v); n /= np.linalg.norm(n)
    return dict(at=[x, y, z], quat=mat_quat(np.stack([u, np.cross(n, u), n], 1)))


scene = dict(
    title='Hang the blue clip on a peg of the black stand', task='clip_on_peg', exposure=2.2,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0550, full=True, points=.005))),
    objects=[
        dict(name='clip', model='spring_clip', **clip(.5943, -.0776, TOP+.004, 108.3, .048, -.18), **loose('plastic', .055)),
        dict(name='stand', model='black_peg_tree', at=[*TREE, TOP+.0002], **loose('wood', 1.4)),
        dict(name='tape', model='grey_tape_roll', at=[.825, .240, TOP+.0014], **loose('plastic', .30)),
        dict(name='cup', model='lidded_paper_cup', at=[.968, .268, TOP+.0014], **loose('paper', .040)),
        dict(name='flask', model='red_steel_flask', at=[1.062, .236, TOP+.0002], yaw=40., **loose('metal', .32)),
        dict(name='table', model='bow_handle_table', at=[0, 0, TOP]),
        dict(name='room', model='bow_handle_office', at=[0, 0, TOP]),
        dict(name='robot_stand', model=('robot_stand', dict(ground=round(TOP-.735, 4))), at=[0, 0, 0]),
    ],
    views=views('clip_on_peg'),
)


def success(r):
    p, tree = r.points('clip'), r.frame('stand')[1]
    x = r.frame('clip')[1]
    off = np.hypot(*(p-tree)[:, :2].T).min()             # its nearest point from the pole's foot
    return dict(hangs=p[:, 2].min() > TOP+.05 and off < .10, calm=r.speed('clip') < .35, stand_stands=r.tilt('stand') < 30 and abs(tree[2]-TOP) < .06,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                not_thrown=r.falls('clip') < 1.2, fall=r.falls('clip'), low_mm=1e3*(p[:, 2].min()-TOP), off_mm=1e3*off, x_mm=1e3*x[0], y_mm=1e3*x[1], z_mm=1e3*(x[2]-TOP))
