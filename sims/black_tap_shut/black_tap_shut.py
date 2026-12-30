"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-04/Mon_Dec__4_15%3A08%3A07_2023/recordings/MP4/20252535.mp4 | 0–1.3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Shut the running dark tap by pushing its raised lever down. Recording: DROID TRI+52ca9b6a+2023-12-04-15h-08m-07s (5.5 s; a person teleoperates a Franka, CC-BY 4.0).

The hand starts over the dish rack with the tap 81 degrees outside of its first wrist picture, swings over to the tap and presses the end of the lever down with one open finger (3 to 4 s).
The training start stands above the place where the recorded path begins (`start_over`).

Measured in both room cameras and the wrist camera, laid over the video at 0, 3.3 and 4.2 s: place of the tap, its lever (16.4 degrees above shut at the start), spout, sink, rack with cups, window sill.
Guessed: the lever's end stops (0 and 27 degrees) and its friction (the table's for a stiff hinge). The running water is left out, and so is the lever's turning to the side for hot and cold."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU, hinge

O, YAW = (.687, .2986, .045), 7.3                         # the middle of the tap's foot on the counter; direction from there to the wall


def at(x, y, z=0.):
    """A place in the counter's axes."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [round(float(O[0]+c*x-s*y), 4), round(float(O[1]+s*x+c*y), 4), round(O[2]+z, 4)]


scene = dict(
    title='Shut the dark tap: push its raised lever down', task='black_tap_shut', exposure=.3, real={'tap/lever': 16.4}, arm=arm(),
    then=dict(seconds=.5, move=(0, 0, 0)),
    objects=[
        dict(name='tap', model='dark_tap', at=at(0, 0, .0002), yaw=YAW, joints={'lever': dict(hinge(.12, .11, 'stiff'), mu=MU['metal'])}),
        dict(name='sink', model='dark_sink', at=at(0, 0), yaw=YAW),
        dict(name='rack', model='dark_rack', at=at(-.338, -.395), yaw=YAW-1),
        dict(name='stand', model=('robot_stand', dict(ground=-.815)), at=[0, 0, 0]),
    ],
    views=views('black_tap_shut'), start_over='path start',
)


def success(r):
    q = np.degrees(r.states[:, r.index('tap/lever'), 13])
    return dict(shut=q[-1] < 4, still=abs(q[-20:]-q[-1]).max() < 1, let_go=np.linalg.norm(r.points('tap/lever')-r.frame('hand')[1], axis=1).min() > .03, end_deg=q[-1], start_deg=q[0])
