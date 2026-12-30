"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-30/Tue_Jan_30_16%3A19%3A55_2024/recordings/MP4/28451778.mp4 | 0–2.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2024-01-30-16h-19m-55s: the small saucepan with a green cloth in it is taken by its rim and put into the front left corner of a white table in a bay window.

6.5 s the jaws shut over the rim (one inside, one outside), 7 to 10 s carried 34 cm at up to 9 cm height, 10.2 s the jaws open. The saucepan of pan_lid_on in another room.
Measured in both room cameras (`droid fix ... again` calls both FINE): table, pan at the start and at the end (the sim's pan ends 5 mm from the video's), oven, bottles, paper roll, walls and window.
Rim 5 to 6 mm thick where it is held (DROID reads 7 mm). Guessed: weight .60 kg with the cloth; the cloth is stiff and in one piece with the pan. Clear plastic is drawn pale and solid; the bottle that lies there is crushed in the video.
Tuned: `back`: the recording holds the rim 25 mm above the finger tips, the Franka's pads end at 21 mm, so its hand stays 6 mm back (with 18 the pan swung down and slipped off). No physics value was tuned."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW, CORNER = -.0300, -17.2, (.5104, .5828)         # the desk's top, its turn, its front left corner in the arm's frame
PAN = (.6038, .0282)
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def room(x, y, z=0.):
    """A point of the desk's frame (models/bay_window.py) in the arm's."""
    return [float(CORNER[0]+C*x-S*y), float(CORNER[1]+S*x+C*y), float(TOP+z)]


scene = dict(
    title='Put the small saucepan into the front right corner of the white table', task='pan_to_corner', exposure=.2, back=.006,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0062, full=True, points=.005))),
    objects=[
        dict(name='pan', model=('dining_saucepan', dict(cloth=True)), at=[*PAN, TOP+.0002], yaw=112.4, **loose('metal', .60)),
        dict(name='roll', model='black_paper_roll', at=[.838, .222, TOP+.0002], yaw=-115),
        dict(name='bottle', model='clear_water_bottle', at=[.728, .385, TOP+.0002]),
        dict(name='bottle_lying', model='clear_water_bottle', at=[.672, .248, TOP+.0320], quat=[-.1711, .6861, .1711, .6861]),
        dict(name='oven', model='small_oven', at=[.5503, -.3350, TOP+.0002], yaw=-42.),
        dict(name='bottle_top', model='clear_water_bottle', at=[.590, -.500, TOP+.2034]),
        dict(name='bottle_back', model='clear_water_bottle', at=[.850, -.345, TOP+.0002]),
        dict(name='bottle_right', model='clear_water_bottle', at=[.750, -.640, TOP+.0002]),
        dict(name='bag', model='crisps_bag', at=[.640, -.690, TOP], yaw=-25),
        dict(name='car', model='small_toy_car', at=[.552, -.410, TOP+.2034], yaw=-68),
        dict(name='cloth', model=('green_cloth', dict(outline=((-.075, .100), (-.130, .030), (-.110, -.030), (-.140, -.090), (-.060, -.110), (.040, -.075), (.110, -.020), (.095, .040), (.020, .075)))), at=[.735, -.330, TOP+.2032]),
        dict(name='napkins', model=('napkins', dict(outline=((-.010, .110), (-.150, .020), (-.205, -.115), (-.020, -.170), (.020, -.150), (.250, -.150), (.310, .050), (.230, .125), (.060, .010)))), at=[.870, .010, TOP]),
        dict(name='sweet', model='sweet_red', at=[.763, -.079, TOP+.0016]),
        dict(name='room', model=('white_bay_room', dict(light=2.6)), at=room(0, 0), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=round(TOP-.755, 4))), at=[0, 0, 0]),
    ],
    views=views('pan_to_corner'),
)


def success(r):
    pan = r.frame('pan')[1]
    d = pan[:2]-CORNER
    along, out = C*d[0]+S*d[1], S*d[0]-C*d[1]            # how far the pan's middle is from the left edge's corner along x, and from that edge
    hand = np.linalg.norm(r.points('pan')-r.frame('hand')[1], axis=1).min()
    return dict(near_the_front=.05 < along < .27, near_the_left=.05 < out < .27, on_the_table=abs(r.points('pan')[:, 2].min()-TOP) < .003, rests=settled(r, 'pan'), put_down=r.falls('pan') < 1., still=r.speed('pan') < .02, released=hand > .02,
                along_mm=1e3*along, out_mm=1e3*out, hand_mm=1e3*hand)
