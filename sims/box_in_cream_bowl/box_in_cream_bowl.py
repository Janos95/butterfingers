"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-06-25/Sun_Jun_25_17%3A57%3A41_2023/recordings/MP4/25455306.mp4 | 0–4.567 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the small brown chocolate box into the cream bowl. Recording: DROID PennPAL+acda9df3+2023-06-25-17h-57m-41s (a person teleoperates a Franka, CC-BY 4.0).

The box lies flat between a black oven tray and a big grey plate. The jaws take it across its width (10.6 s, 48 mm by the recording), carry it 7 cm and let go just above the bowl (15.0 s): it is nearly
as long as the bowl is wide and stays lying askew in it, one end on the rim. Coming down, a jaw pushes the bowl 1.5 cm along, in the video as here.
Measured: only one room camera sees the table; box (76 x 48 x 15 mm) and height of the table from its corners in that camera and the wrist camera together (rays within 1.2 mm), the rest from the room camera on the
table's plane.
The bowl's rim (79 mm wide, 38 mm above the table) was fitted before and after that push, apart.
Guesses: masses (box 40 g, bowl 70 g). Left out: spoon, kettle, pan, basket of toy fruit, burger."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.030
BOWL = (.5667, .1579)

scene = dict(
    title='Put the small brown chocolate box into the cream bowl', task='box_in_cream_bowl', exposure=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0480, full=True, points=.005))),
    objects=[
        dict(name='box', model='chocolate_box', at=[.5607, .0880, TOP+.0003], yaw=147.5, **loose('paper', .040)),
        dict(name='bowl', model=('marker_cream_bowl', dict(r=.0395, height=.038)), at=[*BOWL, TOP+.0003], **loose('glaze', .070)),
        dict(name='tray', model='breakfast_black_tray', at=[.4100, .0150, TOP+.0003], yaw=88., **loose('plastic', .11)),
        dict(name='plate', model=('grey_plate', dict(r=.128, height=.016)), at=[.7480, -.0080, TOP+.0003], **loose('plastic', .11)),
        dict(name='pot', model='blue_pot', at=[.930, .070, TOP+.0003], yaw=20., **loose('plastic', .10)),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[.610, .338, TOP], yaw=77.),
        dict(name='table', model=('breakfast_table', dict(depth=.95, y0=-.70, y1=1.09)), at=[.19, -.05, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('box_in_cream_bowl'),
)


def success(r):
    p, q, t = r.points('box', of='bowl'), r.points('box'), r.track('bowl')
    low = p[p[:, 2].argmin()]
    return dict(in_the_bowl=bool(np.hypot(*low[:2]) < .036 and .001 < low[2] < .028 and np.hypot(*p[:, :2].mean(0)) < .030), off_the_table=q[:, 2].min() > TOP+.003,
                put_down=r.falls('box') < 1., bowl_stays=np.linalg.norm(t[-1]-t[0]) < .10 and r.tilt('bowl') < 30, still=max(r.speed('box'), r.speed('bowl')) < .03,
                released=np.linalg.norm(q-r.frame('hand')[1], axis=1).min() > .04,
                low_mm=1e3*low[2], tilt=r.tilt('box'))
