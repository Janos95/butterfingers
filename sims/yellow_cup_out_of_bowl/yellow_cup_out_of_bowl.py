"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0076/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13103.440,13116.360 | 13103.440–13116.360 s | Licence: CC BY 4.0

Take the yellow cup out of the brown bowl and put it on the table. Recording: hifi4_arrange_the_tableware__0076_809, right hand, seconds 1.2 to 5.8, the first of four things it moves.

The cup stands in a small bowl that stands on a white plate. The hand comes in leaning, one finger into the cup, closes over its wall (4.4 mm) at 2.5 s, lifts it out by 2.9 s and stands it on the cloth
beside the plate at 4.7 s. Sizes: cup, bowl and plate from head and wrist frames through cameras fitted to the hand path (camera fit, 1 to 2 px), walls from the jaws. TABLE_Z .615, and the path
4 mm to the side: from 0 to 11 mm more or less height the demonstration passes, this is the middle. The table is of the same recording as tan_bowl_off_plate, which takes .608; both are within the
error of the camera fit.
Guesses: weights (cup .05, bowl .14, plate .20 kg), the brick wall and the shelves are placed by eye, the back of the room is made up; the fruit in the wooden tray is left out."""
import numpy as np

from engine.materials import loose
from engine.success import settled

YAW, MID = -13., (.27, .085)
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
PLATE, BOWL = [.133, .2165], [.137, .2145]
ON = .0055                                                # how high the bowl stands on the plate


def at(x, y, z=0.):
    """A place seen from the middle of the table, x along its long side."""
    return [MID[0]+c*x-s*y, MID[1]+s*x+c*y, z]


def room():
    return [
        dict(name='table', model='draped_table', at=at(0, 0), yaw=YAW),
        dict(name='tray', model=('food_tray', dict(size=(.105, .145, .045), rgb=(.74, .585, .39))), at=at(.325, .235, .0003), yaw=YAW+90, **loose('wood', .07)),
        dict(name='chair', model=('shell_chair', dict(rgb=(.035, .06, .16))), at=at(-.66, .02, -.74), yaw=YAW+90),
        dict(name='shelf', model=('open_shelf', dict(rows=5, cols=2)), at=at(-.30, 1.45, -.74), yaw=YAW),
        dict(name='shelf2', model=('open_shelf', dict(rows=5, cols=2)), at=at(.62, 1.45, -.74), yaw=YAW),
        dict(name='room', model=('loft', dict(x0=-3.0, x1=2.6, y0=-2.6, y1=1.75, floor='white', back='brick', left='white', right='white')), at=at(0, 0, -.74), yaw=YAW),
    ]


VIEWS = [dict(eye=at(-.45, -.80, .55), target=at(-.10, .10, .02), fov=52), dict(eye=at(.55, -.60, .55), target=at(-.05, .10, .02), fov=50)]
scene = dict(
    title='Take the yellow cup out of the brown bowl and put it on the blue table', task='hifi4_arrange_the_tableware__0076_809', exposure=.3,
    objects=[
        dict(name='cup', model='cloth_yellow_cup', at=[.134, .2205, ON+.0055+.0006], **loose('plastic', .05)),
        dict(name='bowl', model='tan_bowl', at=[*BOWL, ON+.0003], **loose('plastic', .14)),
        dict(name='plate', model='small_white_plate', at=[*PLATE, .0002], **loose('glaze', .20)),
        *room(),
    ],
    views=VIEWS,
)


def on_table(r, name):
    p = r.points(name, 'table')
    return -.003 < p[:, 2].min() < .004 and abs(p[:, 0]).max() < .41 and abs(p[:, 1]).max() < .32


def still_there(r, name, most=.06):
    return np.linalg.norm(np.ptp(r.track(name), axis=0)) < most and r.tilt(name) < 8


def success(r):
    return dict(on_table=on_table(r, 'cup'), rests=settled(r, 'cup'), put_down=r.falls('cup') < 1.3, still=r.speed('cup') < .02, bowl_stays=still_there(r, 'bowl'), plate_stays=still_there(r, 'plate'),
                released=r.distance('hand', 'cup') > .09)
