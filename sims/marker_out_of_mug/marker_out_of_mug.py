"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-04-07/Fri_Apr__7_13_34_38_2023/recordings/MP4/23404442.mp4 | 0–1.817 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the marker out of the mug and drop it on the table. Recording: DROID IRIS+ef107c48+2023-04-07-13h-34m-38s
(a person teleoperates a Franka, CC-BY 4.0; its instruction, "Open the bottom drawer", belongs to another episode).

The arm takes the recorded joint angles. The round table of glue_in_bowl, an hour earlier. The mug's rim is a circle fitted to its outline in both room cameras
(3 px), the marker's cap was clicked in both; it is as thick as the recorded jaws say (23 mm). The marker falls 8 cm and rolls away from the mug, in the video too.
Guesses: masses and friction.
Camera check of 2026-12-23: not done, the recording's folder holds no videos."""
import numpy as np

from models.scenes.robot_views import arm, views

TABLE = -.139
# This day's wrist camera, fitted to the finger pins and the glue stick's end in 6 wrist pictures of glue_in_bowl (3 px rms).
LENS = [.0324, -.0771, .1417, -.00125, .98549, .16962, -.00562], 347.3, 0.


def along(d):
    """Orientation of a thing whose x axis points along d."""
    d = np.array(d)/np.linalg.norm(d)
    q = np.array([0, -d[2], d[1], 1+d[0]])
    return [float(x) for x in q/np.linalg.norm(q)]


scene = dict(
    title='Take the marker out of the mug and lay it on the table', task='marker_out_of_mug', exposure=.34, arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.023, full=True))),
    objects=[
        dict(name='mug', model='wide_flower_cup', at=[.5973, .0879, TABLE], yaw=23, mass=.36, friction=.3),
        dict(name='marker', model='king_marker', at=[.6060, .0980, -.0700], quat=along([.761, .201, .617]), mass=.035, friction=.4),
        dict(name='table', model='birch_round_table', at=[1.055, .030, TABLE], yaw=10),
        dict(name='clutter', model='birch_table_accessories', at=[0, 0, TABLE]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
        dict(name='room', model=('lounge_room', dict(turn=-11, shift=(.379, .051), tile=(.2757, -.2235, 27.3, 1., .27))), at=[0, 0, 0]),
    ],
    then=dict(seconds=1.5, move=(0, 0, 0)),              # the recording ends while the marker still rolls: the arm waits
    views=views('marker_out_of_mug'),
)


def success(r):
    b, m, t = r.points('mug'), r.points('marker'), r.track('mug')
    out = np.hypot(*(m[:, :2]-t[-1][:2]).T).min()
    return dict(marker_out=out > .062, marker_on_table=-.003 < m[:, 2].min()-TABLE < .020 and m[:, 2].max()-TABLE < .045,
                mug_stays=np.linalg.norm(t[-1]-t[0]) < .06, mug_on_table=-.003 < b[:, 2].min()-TABLE < .003 and r.tilt('mug') < 4,
                hand_clear=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('mug', 'marker')) > .03,
                put_down=r.falls('marker') < 1.5, still=r.speed('mug') < .02 and r.speed('marker') < .3, marker_speed=r.speed('marker'), mug_moved_mm=1e3*np.linalg.norm(t[-1]-t[0]), marker_gap_mm=1e3*out)
