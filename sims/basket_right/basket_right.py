"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-06-16/Fri_Jun_16_16%3A13%3A01_2023/recordings/MP4/25455306.mp4 | 0–2.267 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Drag a basket of cloth fruit from in front of the sink to its right (left in the picture of the outside camera). Recording: DROID PennPAL+c5f808b7+2023-06-16-16h-13m-01s, a sibling of 16h-15m-31s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. One finger goes into the basket, the jaws close on its long wall (6.0 s, 7.3 mm), drag it 22 cm along the counter, where it rises on one edge by up to 13 degrees as in the video,
and open (7.6 s). Both room cameras were fitted anew to the arm's outline (1.4 px each). Drain, tap, bottle, cups, the cloth pineapple and tomato and the basket's corners were clicked in both cameras (1 to 6 mm).
The basket is thin cardboard whose walls bend; here it is stiff, and the middle of the held wall is drawn as it stands between the jaws, bent in by 13 mm. The jaws close to 2 mm on it, the real ones to 7 mm,
because real cardboard buckles between them. Its fruit is one block with it. Guesses: the weights (.25 kg basket with fruit). The full bottle and the tap stay fixed, nobody touches them.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

CUP = dict(r=.039, foot=.026, height=.071, wall=.002, rough=.3)
TOP = .0355
scene = dict(
    title='Drag the basket of fruit away from the sink to the side where the tomato and the pineapple lie', task='basket_right', exposure=-1.1, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.009, full=True))),
    objects=[
        dict(name='sink', model=('sink', dict(spout=161.6)), at=[.7295, -.0155, TOP], yaw=-2.2),
        dict(name='basket', model=('red_basket', dict(rim=(.262, .181), floor=(.206, .132), aside=.012, bow=.013)), at=[.3459, -.0240, TOP+.0003], yaw=195.8, **loose('paper', .25)),
        dict(name='bottle', model=('blue_label_bottle', dict(r=.0365, height=.295)), at=[.734, .196, TOP+.0003], yaw=200),
        dict(name='green_cup', model=('low_cup', dict(CUP, rgb=(.03, .50, .16))), at=[.655, .306, TOP+.0003], **loose('plastic', .035)),
        dict(name='orange_cup', model=('low_cup', dict(CUP, rgb=(.90, .36, .02))), at=[.772, -.195, TOP+.0003], **loose('plastic', .035)),
        dict(name='blue_cup', model=('low_cup', dict(CUP, rgb=(.02, .06, .42))), at=[.705, -.384, TOP+.0003], **loose('plastic', .035)),
        dict(name='pineapple', model='pineapple', at=[.645, -.324, TOP+.0003], yaw=45.8, **loose('cloth', .06)),
        dict(name='tomato', model='flat_tomato', at=[.503, -.310, TOP+.0003], **loose('cloth', .05)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('basket_right'),
)


def success(r):
    # dragged: some wide starts have the basket 3 mm from its place, where a knock did it
    p, move = r.frame('basket')[1], lambda n: np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1])
    return dict(beside_sink=p[1] < -.10 and .28 < p[0] < .60, dragged=r.frame('basket', 0)[1][1]-p[1] > .08, on_counter=r.tilt('basket') < 5 and abs(p[2]-TOP) < .01, still=r.speed('basket', last=.3) < .05, let_go=np.linalg.norm(r.points('basket')-r.frame('hand')[1], axis=1).min() > .02,
                others_stay=all(r.tilt(n) < 30 and move(n) < .06 for n in ('green_cup', 'orange_cup', 'blue_cup')) and move('pineapple') < .06 and move('tomato') < .06, moved_mm=1e3*np.linalg.norm(p-r.frame('basket', 0)[1]))
