"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-11/Thu_May_11_14%3A14%3A42_2023/recordings/MP4/23404442.mp4 | 0–4.633 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the marker out of the bowl and lay it on the table, then move the bowl to the left. Recording: DROID IRIS+7dfa2da3+2023-05-11-14h-14m-42s
(a person teleoperates a Franka, CC-BY 4.0; its instruction: "Remove the marker from the bowl, then move the bowl to the left"; seen from the outside camera it goes to the right).

The arm takes the recorded joint angles. Everything on the table was clicked in both room cameras, whose rays meet within 1-4 mm; the bowl's rim is a circle
fitted to its outline in both. The finger tips come within 4 mm of the bowl's floor when they take the marker, and let it drop from some 30 mm above the table.
The real marker stays where it falls, ours rolls about 30 mm on. Guesses: 420 g for the bowl, 12 g for the marker, friction, the bowl's 6 mm wall: the recorded
jaws stop at 13 mm on marker and rim alike, ours close to 8."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views

TABLE, YAW = -.113, 12.3                                 # height of the table; its turn seen from the arm

scene = dict(
    title='Take the marker out of the bowl, then move the bowl at least 12 cm to the right', task='marker_out_and_bowl_aside', exposure=.3, arm=arm(.013, IRIS),
    objects=[
        dict(name='bowl', model='mosaic_bowl', at=[.4638, -.0935, TABLE], mass=.42, friction=.4),
        dict(name='marker', model='orange_marker', at=[.4628, -.1028, TABLE+.0174], yaw=-10.5, mass=.012, friction=.6),
        dict(name='tape', model='duct_tape', at=[.390, .279, TABLE], mass=.45),
        dict(name='table', model='white_square_table', at=[.398, -.388, TABLE], yaw=YAW),
        dict(name='clothes', model='hoodie_and_cloth', at=[0, 0, TABLE]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
        dict(name='room', model='white_office', at=[0, 0, 0], yaw=YAW),
    ],
    views=views('marker_out_and_bowl_aside'),
)


def success(r):
    b, m, t = r.points('bowl'), r.points('marker'), r.track('bowl')
    c = (b.max(0)+b.min(0))/2
    out = np.hypot(*(m[:, :2]-c[:2]).T).min()
    return dict(marker_out=out > .10, marker_on_table=-.003 < m[:, 2].min()-TABLE < .004 and m[:, 2].max()-TABLE < .022,
                bowl_right=(t[-1]-t[0])[:2] @ [.65, .76] > .12 and abs((t[-1]-t[0])[:2] @ [-.76, .65]) < 1.3*((t[-1]-t[0])[:2] @ [.65, .76]), bowl_on_table=-.003 < b[:, 2].min()-TABLE < .003 and r.tilt('bowl') < 4,
                hand_clear=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('bowl', 'marker')) > .03,
                tape_stays=np.linalg.norm(r.track('tape')[-1]-r.track('tape')[0]) < .06 and r.tilt('tape') < 30,
                put_down=r.falls('bowl') < 1. and r.falls('marker') < 1.3,
                still=max(r.speed('bowl'), r.speed('marker')) < .02, bowl_travel_mm=1e3*np.linalg.norm(t[-1]-t[0]), marker_gap_mm=1e3*(out-.0997))
