"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-06-20/Tue_Jun_20_03%3A21%3A57_2023/recordings/MP4/20103212.mp4 | 0–1.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the white vial from the purple sheet into the empty half of the wooden tray.
Recording: DROID CLVR+236539bc+2023-06-20-03h-21m-57s (a person teleoperates a Franka, CC-BY 4.0).

7.0 s: the fingers shut across a small brown glass bottle with white label and cap (26 mm thick, 58 mm long) that lies on a purple sheet, lift it 16 cm, carry it over the wall of a shallow wooden tray and lay it down in the empty one of its two halves at 11.2 s.
Measured in the two room pictures (cameras fitted anew to the arm's outline): the desk, then bottle, tray and all that lies in it, checked by drawing the models over both pictures.
The clear box with bottles stands so close that a finger passes its corner by a few mm, here as in the recording.
The other half of the tray holds two more such bottles and a fat blue marker, all loose; they do not move.
Guesses: the weights (40 g a bottle, 200 g the tray), friction by material.
The clear box, the clear bowl and the bottles in them are fixed.
Left out: a second loose bottle on the purple sheet, beside the box, so that the text fits one thing only.
The room is simplified."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0570                                             # the desk's top
vial = lambda name, x, y, up, yaw: dict(name=name, model='vial', at=[x, y, round(TOP+up, 4)], yaw=yaw, **loose('glass', .040))
TRAY, TURN = (.7230, -.0785), -4.9

scene = dict(
    title='Put the white vial that lies on the purple sheet into the empty half of the wooden tray', task='white_bottle_in_wooden_tray', exposure=.7, start_over='path first',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.026, full=True, points=.005))),
    objects=[
        vial('bottle', .5310, .0510, .0143, -110.4),
        dict(name='tray', model='parted_tray', at=[*TRAY, TOP+.0002], yaw=TURN, **loose('wood', .20)),
        vial('second', .6458, -.0252, .0174, -157.3),
        vial('third', .7916, -.0385, .0174, -95),
        dict(name='marker', model='vial_blue_marker', at=[.6815, -.0360, TOP+.0136], yaw=20.7, **loose('plastic', .022)),
        dict(name='box', model='vial_box', at=[.3880, .1400, TOP+.0012], yaw=52),
        dict(name='room', model='kaist_desk', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('white_bottle_in_wooden_tray'),
)


def success(r):
    R, p = r.frame('tray')
    q, others = (r.points('bottle')-p) @ R, ('second', 'third', 'marker')
    return dict(in_empty_half=np.abs(q[:, 0]).max() < .128 and -.0870 < q[:, 1].min() and q[:, 1].max() < .0005, on_its_floor=q[:, 2].min() < .008 and q[:, 2].max() < .036,
                tray_stays=np.linalg.norm(p-r.frame('tray', 0)[1]) < .06 and r.tilt('tray') < 30, others_stay=all(np.linalg.norm((r.frame(n)[1]-p) @ R-(r.frame(n, 0)[1]-r.frame('tray', 0)[1]) @ r.frame('tray', 0)[0]) < .06 for n in others),
                put_down=r.falls('bottle') < 1.3, still=r.speed('bottle') < .05, let_go=np.linalg.norm(r.points('bottle')-r.frame('hand')[1], axis=1).min() > .03)
