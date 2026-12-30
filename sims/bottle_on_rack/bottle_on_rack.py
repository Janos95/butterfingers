"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-26/Thu_Oct_26_13%3A34%3A14_2023/recordings/MP4/28451778.mp4 | 0–5.13 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put a small shampoo bottle on the top shelf of a wire shoe rack. Recording: DROID TRI+52ca9b6a+2023-10-26-13h-34m-14s (22.0 s, a person teleoperates a Franka, CC-BY 4.0).

The jaws take the standing bottle from above by its narrow sides, carry it over the rack and let go just above the wires; it then tips over and stays lying on the top shelf, as in the video.
Chest, rack, shoes and spray bottle were triangulated in both room cameras, the bottle's turn (80 degrees) is from the wrist picture in the grip.
NOT in the recording: the last 1.5 s. It ends as soon as the jaws are open; here the hand then goes 9 cm back and 6 cm up. Not as in the video: the bottle tips over towards the other side
(which way is chance: it is let go nearly upright), and lies about 10 cm from the real place. Bottle 75 g and the shoes' inner shape are guesses; the bag beside the spray bottle is left out.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.064                                              # the top of the chest of drawers
RACK, YAW = (.645, -.336), 3.5                           # the rack's front post at the near end, how it stands
SHELF = TOP+.314+.0033                                   # upper side of the wires of the top shelf
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def on(x, y, z=0.):
    """A place in the rack's frame."""
    return [RACK[0]+c*x-s*y, RACK[1]+s*x+c*y, TOP+z]


def bedroom(bottle=((.521, -.218), 80.)):
    low, high = .140+.0088, .314+.0088
    return [
        dict(name='bottle', model='small_shampoo', at=[*bottle[0], TOP+.0002], yaw=bottle[1], **loose('plastic', .075)),
        dict(name='rack', model='window_shoe_rack', at=[*RACK, TOP+.0002], yaw=YAW),
        dict(name='shoe_top', model='grey_shoe', at=on(.135, .375, high), yaw=YAW-172),
        dict(name='cleaner', model='cleaner', at=on(.175, .690, high), yaw=YAW+15),
        dict(name='paper', model='wrap', at=on(.075, .610, high), yaw=YAW+75),
        dict(name='slipper', model=('grey_shoe', dict(kind='slipper')), at=on(.140, .215, low), yaw=YAW-15),
        dict(name='shoe_low', model='grey_shoe', at=on(.135, .345, low), yaw=YAW-12),
        dict(name='slipper_2', model=('grey_shoe', dict(kind='slipper')), at=on(.140, .490, low), yaw=YAW+8),
        dict(name='tissues', model='tissues', at=[.500, .205, TOP+.0002], yaw=YAW),
        dict(name='room', model='dark_bedroom', at=[0, 0, 0]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ]


scene = dict(
    title='Put the green shampoo bottle on the top shelf of the shoe rack', task='bottle_on_rack', exposure=1.7,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.026, full=True, points=.005))),
    objects=bedroom(),
    views=views('bottle_on_rack'),
)


def on_shelf(r, body, z=SHELF):
    """Its middle over the shelf, none of it below the wires, not much of it beyond the rails."""
    p = r.points(body, 'rack')
    m = (p.min(0)+p.max(0))/2
    return .010 < m[0] < .275 and .010 < m[1] < .790 and -.045 < p[:, 0].min() and p[:, 0].max() < .330 and -.012 < p[:, 2].min()-(z-TOP) < .012


def success(r):
    p = r.points('bottle')
    return dict(on_top_shelf=on_shelf(r, 'bottle'), released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .025, still=r.speed('bottle') < .03, put_down=r.falls('bottle') < 1.3, lowest_mm=1e3*(p[:, 2].min()-SHELF))
