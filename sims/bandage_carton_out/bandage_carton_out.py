"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0132/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=6273.400,6281.800 | 6273.400–6281.800 s | Licence: CC BY 4.0

Take the bandage out of the drawer.
Recording: hifi3_take_the_bandage_out_of_the_drawer.
The drawer is pulled past its stops and hangs down by 36 degrees; the carton of plasters has slid against its front board.
The hand comes in square to the
drawer's floor, takes the carton by its long sides at 5.6 s and shows it to the camera until the end.
The drawer (inner size, place and slope), the carton in it
and the hutch were fitted to clicked points of the wrist video, 3 px off on average.
The carton's thickness is seen to about 5 mm only."""
import numpy as np

from engine.compile import mat_quat
from engine.success import in_jaws

YAW, TABLE, TILT = 17.3, .6965, 36.3
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
DESK = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
u, v = np.cos(np.radians(TILT)), np.sin(np.radians(TILT))
FLOOR = DESK@np.array([[1, 0, 0], [0, u, -v], [0, v, u]])                 # frame of the drawer's floor
CORNER = np.array([.0094, .2411, TABLE-.9395])
HUTCH = np.array([-.1303, .6158, .5002])-DESK@[.30, 0, 0]
SIZE, SPIN = (.0728, .104, .021), np.radians(32.)
SPOT = np.array([.1214, .0194, .0003])                                    # middle of the carton's lower edge on the drawer's floor
R = FLOOR@np.array([[np.cos(SPIN), -np.sin(SPIN), 0], [np.sin(SPIN), np.cos(SPIN), 0], [0, 0, 1.]])


def at(x, y, z=0.):
    """A point in the hutch's frame, on the desk."""
    p = HUTCH+DESK@[x, y, 0]
    return [float(p[0]), float(p[1]), z]


scene = dict(
    title='Take the bandage out of the drawer and hold it up', task='hifi3_take_the_bandage_out_of_the_drawer', exposure=1.0,
    objects=[
        dict(name='carton', model=('bandage_carton', dict(size=SIZE)), at=(CORNER+FLOOR@SPOT+R@[0, SIZE[1]/2, 0]).tolist(), quat=mat_quat(R).tolist(), mass=.030, friction=.7),
        dict(name='drawer', model=('tipped_drawer', dict(top=.2430)), at=CORNER.tolist(), yaw=YAW, friction=.7),
        dict(name='hutch', model=('ledge_hutch', dict(depth=.20, widths=(.180, .300, .235), tall=.500, shelves=(-.190, -.190, -.247), lined=True)), at=HUTCH.tolist(), yaw=YAW),
        dict(name='vase', model=('rose_vase', dict(height=.215, r=.040, petals=(.92, .80, .45), accent=(.88, .52, .30))), at=[-.326, .339, .0002], mass=.5),
        dict(name='room', model=('storage_hall', dict(x0=-1.8, x1=2.4, y0=-2.8, y1=0., floor='concrete')), at=at(0, .2025), yaw=YAW),
    ],
    views=[dict(eye=(-.42, -.30, .42), target=(.05, .32, -.06), fov=56), dict(eye=(.40, -.18, .25), target=(.08, .32, -.14), fov=48)],
)


def success(r):
    # Out of the drawer and off the desk, between the jaws, print towards the hand; the vase stands.
    p, hand = r.points('carton'), r.frame('hand')
    return dict(firm=np.ptp([r.local(r.frame('carton', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                others_stay=np.linalg.norm(r.track('vase')[-1]-r.track('vase')[0]) < .06 and abs(r.tilt('vase')-r.tilt('vase', 0)) < 30,
                lifted=p[:, 2].min() > .01, held=np.linalg.norm(p.mean(0)-hand[1]) < .05 or in_jaws(r, 'carton'), vase_stands=r.frame('vase')[0][2, 2] > .87)
