"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-10/Thu_Aug_10_16%3A26%3A26_2023/recordings/MP4/20252535.mp4 | 0–3.13 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Bring the black remote round the shape sorter and lay it in front of the wooden tray with the cubes. Recording: DROID TRI+938130c4+2023-08-10-16h-26m-26s (12.6 s, CC-BY 4.0).

4.9 s the jaws close round the long sides of the remote (47 mm), carry it 22 cm past the shape sorter and lay it down at 11.3 s, 1 cm from the tray.
Table's edge, sorter, tray and remote: corners in both room cameras, 3 to 5 mm; length and height of the remote from the hand camera.
The replay ends 9 mm from the real remote.
Guesses: remote 85 g, tray with cubes 280 g and of one piece, sorter 600 g; plates, bowls, book, bottles, cap, laptop and the black cloth do not move.
The rule: the remote lies flat on the table, no more than 6 cm of room between it and the tray, on the side from which the outside camera looks; tray and sorter were not pushed."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, REMOTE, TRAY, BOX = -.1165, (.5395, -.3210), (.4090, -.0220), (.5380, -.1545)
scene = dict(
    title='Put the black remote in front of the wooden tray with the cubes', task='remote_beside_tray', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.047, full=True, points=.005))),
    objects=[
        dict(name='room', model='slate_table', at=[0, 0, TOP]),
        dict(name='remote', model='fire_remote', at=[*REMOTE, TOP+.0002], yaw=5.4, **loose('plastic', .085)),
        dict(name='tray', model='cube_tray', at=[*TRAY, TOP+.0002], yaw=5.4, **loose('wood', .28)),
        dict(name='box', model=('sorter_box', dict(out=.045)), at=[*BOX, TOP+.0002], yaw=87.4, **loose('wood', .60)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('remote_beside_tray'),
)


def success(r):
    p, q = r.frame('remote'), r.frame('tray')
    t = np.array([[.9603, -.2789], [.2789, .9603]]) @ (p[1]-q[1])[:2]  # outside view
    gap = np.linalg.norm(np.maximum(np.abs((r.points('remote')-q[1]) @ q[0])[:, :2]-.065, 0), axis=1).min()
    hand = np.linalg.norm(r.points('remote')-r.frame('hand')[1], axis=1).min()
    return dict(beside=gap < .10, at_that_side=t[1] < -.065 and abs(t[0]) < .09, rests=settled(r, 'remote') and abs(r.points('remote')[:, 2].min()-TOP) < .004,
                others_stand=all(r.tilt(n) < 30 and np.linalg.norm(r.track(n)[-1, :2]-r.track(n)[0, :2]) < .06 for n in ('tray', 'box')),
                put_down=r.falls('remote') < 1.3, still=r.speed('remote') < .03, hand_clear=hand > .02,
                gap_mm=1e3*gap, along_mm=1e3*t[0], out_mm=-1e3*t[1], fall=r.falls('remote'), hand_mm=1e3*hand)
