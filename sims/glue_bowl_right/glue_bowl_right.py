"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-04-07/Fri_Apr__7_14%3A06%3A47_2023/recordings/MP4/23404442.mp4 | 0–1.917 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the bowl, with a glue stick in it, to the right. Recording: DROID IRIS+ef107c48+2023-04-07-14h-06m-47s
(a person teleoperates a Franka, CC-BY 4.0; its instruction: "Move the bowl to the right"; from our outside camera, which faces the arm, it is to the left).

The arm takes the recorded joint angles. Table and things as in glue_in_bowl, a minute earlier and without the drill. The bowl's rim is a circle fitted to
its outline in both room cameras (2 to 5 px), the glue stick's ends were clicked in both. Guesses: masses and friction.
The stick may still rock in the bowl at the end, as it does in the video."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.success import settled

TABLE = -.139
# This day's wrist camera, fitted to the finger pins and the glue stick's end in 6 wrist pictures (3 px rms).
LENS = [.0324, -.0771, .1417, -.00125, .98549, .16962, -.00562], 347.3, 0.

scene = dict(
    title='Move the bowl to the left', task='glue_bowl_right', exposure=.3, arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.012, full=True))),
    objects=[
        dict(name='bowl', model=('mosaic_bowl', dict(lift=.005)), at=[.5159, .0702, TABLE], mass=.42, friction=.3),
        dict(name='glue', model='glue_stick', at=[.5215, .0810, TABLE+.0320], yaw=23.5, mass=.050, friction=.4),
        dict(name='mouse', model='computer_mouse', at=[.8253, -.1438, TABLE], yaw=64, mass=.09),
        dict(name='table', model='birch_round_table', at=[.788, .174, TABLE], yaw=20),
        dict(name='clutter', model=('birch_table_clutter', dict(drill=False)), at=[0, 0, TABLE]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
        dict(name='room', model='lounge_room', at=[0, 0, 0]),
    ],
    views=views('glue_bowl_right'),
)


def success(r):
    b, g, t = r.points('bowl'), r.points('glue', of='bowl'), r.track('bowl')
    return dict(bowl_right=t[-1][1]-t[0][1] < -.09, bowl_on_table=-.003 < b[:, 2].min()-TABLE < .003 and settled(r, 'bowl'),
                glue_inside=np.hypot(*g[:, :2].T).max() < .098 and .010 < g[:, 2].min() < .034 and g[:, 2].max() < .085,
                hand_clear=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('bowl', 'glue')) > .03,
                mouse_stays=np.linalg.norm(r.track('mouse')[-1]-r.track('mouse')[0]) < .06,
                put_down=r.falls('bowl') < 1., still=r.speed('bowl') < .02 and r.speed('glue') < .12, glue_speed=r.speed('glue'), bowl_travel_mm=1e3*np.linalg.norm(t[-1]-t[0]))
