"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-09-25/Mon_Sep_25_09%3A27%3A26_2023/recordings/MP4/20252535.mp4 | 0–6.82 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+22cb038f+2023-09-25-09h-27m-26s, 29 s (CC-BY 4.0): the dark mug is pulled forward by its rim, then the orange marker is taken out of it and laid on the table beside it.

9 to 13 s the jaws hold the mug's rim and pull it 11 cm along the table; 19.7 s they take the marker by its white end, lift it out and lay it down at 25 s. Table height, mug and marker measured by rays from the two room cameras through the clicks of several frames, the marker's place in the mug from both.
Not measured: the mug's floor (12 mm thick), the weights (450 g, 18 g) and what stands in the dark behind the table. In the video the marker sits wedged a little higher and the mug comes 3 cm further. The blind replay hangs on where the pulled mug ends: it passes with all friction x0.85, but with x0.7 the mug stops 1 cm short and the hand misses the marker, and with x1.5 the mug tips over as it is pulled."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0300
MUG = (.1868, -.0078)
END, WAY = np.array([.1440, -.0050, .0716]), np.array([.6854, -.0394, -.7271])       # the marker's white end and its axis down into the mug


def along(d):
    """Orientation of a thing whose x axis points along d."""
    d = np.array(d)/np.linalg.norm(d)
    q = np.array([0, -d[2], d[1], 1+d[0]])
    return [float(x) for x in q/np.linalg.norm(q)]


scene = dict(
    title='Move the mug about 10 cm away from the robot, then take the marker out of it and lay it on the table', task='marker_beside_mug', exposure=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0176, full=True, points=.005))),
    objects=[
        dict(name='mug', model='teal_mug', at=[*MUG, TOP+.0002], yaw=-64, **loose('glaze', .45)),
        dict(name='marker', model='tape_expo_marker', at=[float(x) for x in END+.0583*WAY], quat=along(WAY), **loose('plastic', .018)),
        dict(name='table', model='tape_table', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=-.74, x1=.088)), at=[0, 0, 0]),
        dict(name='lab', model='tape_lab', at=[0, 0, TOP]),
    ],
    views=views('marker_beside_mug'),
)


def success(r):
    m, t = r.points('marker'), r.track('mug')
    gone = float(t[-1][0]-t[0][0])
    out = float(np.hypot(*(m[:, :2]-t[-1][:2]).T).min())
    hand = min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('mug', 'marker'))
    return dict(mug_forward=.055 < gone < .30, mug_stands=r.tilt('mug') < 30 and abs(t[-1][2]-t[0][2]) < .06, marker_out=out > .058, marker_on_table=-.003 < m[:, 2].min()-TOP < .004 and m[:, 2].max()-TOP < .030,
                put_down=r.falls('marker') < 1.4 and r.falls('mug') < 1., still=r.speed('mug') < .02 and r.speed('marker') < .05, hand_clear=hand > .02,
                forward_mm=1e3*gone, out_mm=1e3*out, hand_mm=1e3*hand, marker_x=1e3*m[:, 0].mean(), marker_y=1e3*m[:, 1].mean(), mug_x=1e3*t[-1][0], mug_y=1e3*t[-1][1])
