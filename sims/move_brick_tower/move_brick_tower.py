"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-06-12/Mon_Jun_12_19%3A30%3A41_2023/recordings/MP4/23897859.mp4 | 0–3.68 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Two big toy bricks clipped together, a blue one with a green one on its rear half, are carried 23 cm and set down among other bricks. DROID ILIAD+j807b3f8+2023-06-12-19h-30m-41s, 16 s, unedited for the recorded hand.
The Franka closes 2.7 mm farther along the tower (towards its upper brick) to get the pads onto it. It rejoins the recorded path during the lift.

The jaws close on the 62 mm wide tower at 8.6 s, it is carried over the lying bricks and let go at 13.7 s right beside the lying yellow brick, which is pushed 1 to 2 cm in the video.
Measured with both room cameras: the tower's near edge above and below (2 mm), its two other lower corners in the table's plane; one stud is 31.3 mm, one layer 40 mm high; table z -.112. Its start is
moved by 2 mm along the jaws, by the gaps left and right of it in the frames of the way down (97 to 105). The other bricks: their lower
edges in the plane of the table from one or both cameras (about 1 cm). The tower is one body here; in the video the two bricks never come apart.
Guesses: weights; which of the lying bricks are one or two studs thick; the bench behind the table stands for a laboratory full of things. Bricks away from the path are fixed.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.112
scene = dict(
    back=.014,                                           # the tower is taller than the Franka's fingers are long: its palm pressed the tower onto the table, 11.5 mm deep
    title='Put the tower of a blue and a green brick down directly beside the yellow brick closest to it', task='move_brick_tower', arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.062, full=True))),
    objects=[
        dict(name='room', model=('wooden_office', dict(table=(.304, 1.065, -.544, .720), back=3.2, left=2.4, right=-2.6, ground=-.63, h=2.0, board=False, wall_rgb=(.52, .53, .55))), at=[0, 0, TOP], yaw=9.5),
        dict(name='bench', model='office_bench', at=[1.062, .270, TOP], yaw=9.5),
        dict(name='tower', model='brick_tower', at=[.5364, -.0812, TOP+.0003], yaw=47., **loose('plastic', .045)),
        dict(name='red', model=('small_brick', dict(nx=4, ny=1, colour='red')), at=[0.5753, 0.3580, TOP+0.0158], quat=[0.5913, -0.3877, -0.3877, 0.5913]),
        dict(name='green_1', model=('small_brick', dict(nx=2, ny=1, colour='green')), at=[.677, .300, TOP+.0003], yaw=-67.),
        dict(name='blue_1', model=('small_brick', dict(nx=4, ny=1, colour='blue')), at=[0.7286, 0.1576, TOP+0.0159], quat=[0.3276, 0.6267, 0.6267, 0.3276], **loose('plastic', .035)),
        dict(name='blue_2', model=('small_brick', dict(nx=4, ny=2, colour='blue')), at=[0.5852, 0.2032, TOP+0.0316], quat=[0.1993, 0.6785, 0.6785, 0.1993], **loose('plastic', .06)),
        dict(name='green_2', model=('small_brick', dict(nx=2, ny=1, colour='green')), at=[0.5600, 0.1258, TOP+0.0159], quat=[0.5998, 0.3744, 0.3744, 0.5998], **loose('plastic', .02)),
        dict(name='blue_3', model=('small_brick', dict(nx=2, ny=1, colour='blue')), at=[0.4554, 0.1511, TOP+0.0158], quat=[0.4483, 0.5468, 0.5468, 0.4483]),
        dict(name='green_3', model=('small_brick', dict(nx=2, ny=1, colour='green')), at=[0.4455, 0.1580, TOP+0.0158], quat=[0.5, -0.5, -0.5, 0.5]),
        dict(name='yellow', model=('small_brick', dict(nx=3, ny=1, colour='yellow')), at=[0.6430, 0.0415, TOP+0.0159], quat=[0.6708, 0.2236, 0.2236, 0.6708], **loose('plastic', .028)),
        dict(name='yellow_2', model=('small_brick', dict(nx=3, ny=1, colour='yellow', layers=2)), at=[.890, .141, TOP+.0003], yaw=48.),
        dict(name='blue_4', model=('small_brick', dict(nx=2, ny=1, colour='blue')), at=[0.7678, 0.0004, TOP+0.0158], quat=[0.665, -0.2403, -0.2403, 0.665]),
        dict(name='blue_5', model=('small_brick', dict(nx=4, ny=1, colour='blue')), at=[0.8254, -0.0260, TOP+0.0158], quat=[0.5477, 0.4472, 0.4472, 0.5477]),
        dict(name='blue_6', model=('small_brick', dict(nx=4, ny=1, colour='blue')), at=[0.9100, -0.1400, TOP+0.0158], quat=[-0.1531, 0.6903, 0.6903, -0.1531]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('move_brick_tower'),
)


def success(r):
    p = np.abs(r.points('tower', 'yellow')-[0, 0, .028])-[.0470, .0157, .0285]          # the yellow brick is a box in its own frame
    gap = np.linalg.norm(np.maximum(p, 0), axis=1).min()
    low = r.points('tower')[:, 2].min()-TOP
    pushed = np.linalg.norm(r.track('yellow')[-1]-r.track('yellow')[0])                 # the tower comes to the brick, not the brick to the tower
    return dict(put_down=r.falls('tower') < 1., brick_stays=pushed < .06, beside=gap < .030, stands=r.tilt('tower') < 5, on_table=-.004 < low < .004, still=r.speed('tower', last=.3) < .03,
                let_go=np.linalg.norm(r.points('tower')-r.frame('hand')[1], axis=1).min() > .02, gap_mm=1e3*gap, pushed_mm=1e3*pushed)
