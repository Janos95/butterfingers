"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-07-27/Thu_Jul_27_09%3A20%3A40_2023/recordings/MP4/22008760.mp4 | 0–1.85 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the orange cup and put it into the black bowl. Recording: DROID AUTOLab+84bd5053+2023-07-27-09h-20m-40s
(a person teleoperates a Franka, CC-BY 4.0; its instruction: "put orange cup in black bowl").

The arm takes the recorded joint angles. One jaw goes into the cup, one stays outside: it is held by its wall (2.5 to 3.1 s), carried 20 cm to the right, let go over the bowl at 6.0 s and drops the last
centimetres; it ends standing in the bowl.
Table height, rims of cup and bowl: circles and points clicked in both room cameras (rays within 1 mm); the mallet: its axis on the table. The wrist camera's lens is fitted (5 px).
The bowl's flat floor (90 mm wide) from the wrist picture, its height from where the cup stands at the end. Guesses: masses, wall of the cup (3.5 mm), the room behind the table."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TABLE = -.025
LENS = [.0315, -.0690, .1248, -.00175, -.98517, -.17138, .00779], 356.5, 0.       # AUTOLab's wrist camera, fitted on five recordings

scene = dict(
    title='Put the orange cup into the black bowl', task='cup_in_bowl', exposure=.45,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0035, full=True))),
    objects=[
        dict(name='cup', model=('low_cup', dict(r=.0379, foot=.0293, height=.086, wall=.0035, rgb=(.92, .38, .0), rough=.45)), at=[.5629, .2237, TABLE], **loose('plastic', .075)),
        dict(name='bowl', model='black_bowl', at=[.5726, .0072, TABLE], **loose('plastic', .16)),
        dict(name='mallet', model='mallet', at=[.4432, .1484, TABLE], yaw=-26., **loose('wood', .040)),
        dict(name='bench', model=('ring_sorting_bench', dict(ground=-.70-TABLE)), at=[.303, -.645, TABLE]),
        dict(name='stand', model='ring_sorting_stand', at=[0, 0, 0]),
        dict(name='room', model=('ring_sorting_room', dict(stool=(.5, .95))), at=[0, 0, 0]),
    ],
    views=views('cup_in_bowl'),
)


def success(r):
    c, b, t = r.points('cup', of='bowl'), r.points('bowl'), r.track('bowl')
    hand = r.frame('hand')[1]
    return dict(in_bowl=np.hypot(*c[:, :2].T).max() < .090 and .001 < c[:, 2].min() < .025,
                bowl_stays=np.linalg.norm(t[-1]-t[0]) < .06 and r.tilt('bowl') < 30 and abs(b[:, 2].min()-TABLE) < .06,
                released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in ('cup', 'bowl')) > .04,
                mallet_stays=np.linalg.norm(r.track('mallet')[-1]-r.track('mallet')[0]) < .06, put_down=r.falls('cup') < 1., still=max(r.speed('cup'), r.speed('bowl')) < .02,
                cup_tilt=r.tilt('cup'), cup_low_mm=1e3*c[:, 2].min(), cup_reach_mm=1e3*np.hypot(*c[:, :2].T).max(), bowl_moved_mm=1e3*np.linalg.norm(t[-1]-t[0]))
