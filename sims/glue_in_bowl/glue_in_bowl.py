"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-04-07/Fri_Apr__7_14%3A08%3A13_2023/recordings/MP4/23404442.mp4 | 0–1.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the glue stick into the bowl. Recording: DROID IRIS+ef107c48+2023-04-07-14h-08m-13s
(a person teleoperates a Franka, CC-BY 4.0; its instruction: "Pick up the glue stick and put it in the bowl").

The arm takes the recorded joint angles. The bowl is the one of marker_out_and_bowl_aside; its rim is a circle fitted to its outline in both room cameras (2 to 4 px),
the glue stick's ends were clicked in both. The table's height comes from bowl, glue stick, mouse and the table's outline (-.137 to -.143). Guesses: masses and friction.
The stick may still rock in the bowl at the end, as it does in the video."""
import numpy as np

from models.scenes.robot_views import arm, views

TABLE = -.139
# This day's wrist camera, fitted to the finger pins and the glue stick's end in 6 wrist pictures (3 px rms).
LENS = [.0324, -.0771, .1417, -.00125, .98549, .16962, -.00562], 347.3, 0.

scene = dict(
    title='Put the glue stick into the bowl', task='glue_in_bowl', exposure=.3, arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.031, full=True))),
    objects=[
        dict(name='bowl', model=('mosaic_bowl', dict(lift=.005)), at=[.5729, -.0730, TABLE], mass=.42, friction=.3),
        dict(name='glue', model='glue_stick', at=[.4060, .0719, TABLE+.0156], yaw=16.3, mass=.050, friction=.4),
        dict(name='mouse', model='computer_mouse', at=[.8253, -.1438, TABLE], yaw=64, mass=.09),
        dict(name='table', model='birch_round_table', at=[.788, .174, TABLE], yaw=20),
        dict(name='clutter', model='birch_table_clutter', at=[0, 0, TABLE]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
        dict(name='room', model='lounge_room', at=[0, 0, 0]),
    ],
    then=dict(seconds=1.5, move=(0, 0, 0)),              # the recording ends right after the drop: the arm waits
    views=views('glue_in_bowl'),
)


def success(r):
    b, g, t = r.points('bowl'), r.points('glue', of='bowl'), r.track('bowl')
    return dict(in_bowl=np.hypot(*g[:, :2].mean(0)) < .070 and np.hypot(*g[:, :2].T).max() < .125 and .010 < g[:, 2].min() < .034,
                bowl_stays=np.linalg.norm(t[-1]-t[0]) < .06, bowl_on_table=-.003 < b[:, 2].min()-TABLE < .003 and r.tilt('bowl') < 4,
                hand_clear=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('bowl', 'glue')) > .03,
                mouse_stays=np.linalg.norm(r.track('mouse')[-1]-r.track('mouse')[0]) < .06,
                put_down=r.falls('glue') < 1.3, still=r.speed('bowl') < .02 and r.speed('glue') < .12, glue_speed=r.speed('glue'), bowl_moved_mm=1e3*np.linalg.norm(t[-1]-t[0]), glue_reach_mm=1e3*np.hypot(*g[:, :2].T).max())
