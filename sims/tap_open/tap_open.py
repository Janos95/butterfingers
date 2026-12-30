"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-07-19/Wed_Jul_19_13%3A51%3A04_2023/recordings/MP4/23897859.mp4 | 0–1.783 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the tap: grip its lever from above and lift it. Recording: DROID ILIAD+5e938e3b+2023-07-19-13h-51m-04s (a person teleoperates a Franka, CC-BY 4.0).

Twenty seconds before the recording of `tap_shut`, with nothing moved in between: scene, places and physics are that sim's, measured there (this
recording was not used for it); only the lever begins shut. The jaws come down over the lever's end, close on it (5.5 to 6 s) and pull it up.
Not there: the water, the towel on the right.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU

TOP, YAW, TAP = .057, 152.4, (.8405, -.3192)
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """A place seen from the tap: x into the room, y along the wall, z above the stone."""
    return [TAP[0]+c*x-s*y, TAP[1]+s*x+c*y, TOP+z]


scene = dict(
    title='Open the tap', task='tap_open', exposure=.4, arm=arm(),
    objects=[
        dict(name='vanity', model='granite_vanity', at=at(0, 0), yaw=YAW, joints={'lever': dict(mass=.12, friction=.5, damping=.02, mu=MU['metal'], angle=0)}),
        dict(name='soap', model=('foam_can', dict(r=.031, height=.168, body=(.22, .42, .10), cap=(.03, .03, .03), top=.045, label=(.62, .74, .50))), at=at(.022, .203, .0003), mass=.42, friction=MU['plastic']),
        dict(name='cup', model=('low_cup', dict(r=.040, foot=.036, height=.108, rgb=(.42, .41, .40), rough=.3)), at=at(.117, -.246, .0003), mass=.16, friction=MU['metal']),
        dict(name='tube', model='paste_tube', at=at(.062, -.114, .0003), yaw=YAW+80, mass=.09, friction=MU['plastic']),
        dict(name='spray', model=('foam_can', dict(r=.0265, height=.195)), at=at(.414, .257, .0003), mass=.22, friction=MU['metal']),
        dict(name='stick', model=('foam_can', dict(r=.0165, height=.114, body=(.90, .90, .88), top=.036, label=(.75, .77, .80))), at=at(.437, .189, .0003), mass=.06, friction=MU['plastic']),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
        dict(name='toilet', model='plain_toilet', at=at(.30, 1.25, -.86), yaw=YAW+90),
    ],
    views=views('tap_open'),
)


def success(r):
    q = r.angle('vanity/lever')
    return dict(open=q > 20, still=abs(q-r.angle('vanity/lever', -min(30, len(r.states)))) < 1, others_stand=all(r.tilt(n) < 30 for n in ('soap', 'cup', 'tube', 'spray', 'stick')), turned_deg=q-r.angle('vanity/lever', 0))
