"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-03-06/Mon_Mar__6_17_45_53_2023/recordings/MP4/23404442.mp4 | 0–1.217 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the bowl along the kitchen counter. Recording: DROID IRIS+ef107c48+2023-03-06-17h-45m-53s
(a person teleoperates a Franka, CC-BY 4.0; its instruction: "Move object to a new position and orientation (ex: grasping, relocating, flipping)").

The arm takes the recorded joint angles. The second room camera had been turned by 11 degrees after DROID calibrated it: its place was fitted again to the arm's
outline and to six points on the counter (2.6 px, the points meet within 2 mm). Bowl: circle fitted to its rim in both cameras (1 px); counter, cabinets, toasters
and packages measured in both. Guesses: masses and friction."""
import numpy as np

from models.scenes.robot_views import arm, views

TOP = .037
LENS = [.0291, -.0752, .1369, -.00347, .98606, .16632, .00311], 347.3, 0.   # wrist camera fitted to finger pins, drawer, bowl and counter in the first picture: 4 px, 6 mm from its place in April

scene = dict(
    title='Move the bowl at least 10 cm to the right along the counter', task='bowl_right_on_counter', exposure=.42, then=dict(seconds=1.5, move=(0, 0, 0)), arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0045, full=True))),
    objects=[
        dict(name='bowl', model='melamine_bowl', at=[.4917, .2840, TOP], mass=.16, friction=.3),
        dict(name='marker', model='fine_marker', at=[.7050, .1560, TOP+.0059], yaw=118, mass=.010, friction=.4),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
        dict(name='kitchen', model='kitchen_corner', at=[0, 0, 0]),
    ],
    views=views('bowl_right_on_counter'),
)


def success(r):
    b, t, m = r.points('bowl'), r.track('bowl'), r.track('marker')
    way = t[-1]-t[0]
    right, depth = np.array([[.9474, .3201], [.3201, -.9474]]) @ way[:2]  # outside view
    return dict(bowl_right=right > .10 and abs(depth) < right, bowl_on_counter=-.003 < b[:, 2].min()-TOP < .003 and r.tilt('bowl') < 4,
                hand_clear=np.linalg.norm(b-r.frame('hand')[1], axis=1).min() > .03,
                marker_stays=np.linalg.norm(m[-1]-m[0]) < .06 and abs(m[-1][2]-m[0][2]) < .06, put_down=r.falls('bowl') < 1., still=r.speed('bowl') < .03,
                bowl_travel_mm=1e3*np.linalg.norm(way), marker_moved_mm=1e3*np.linalg.norm(m[-1]-m[0]))
