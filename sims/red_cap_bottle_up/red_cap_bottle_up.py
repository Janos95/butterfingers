"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0100/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=7300.520,7312.680 | 7300.520–7312.680 s | Licence: CC BY 4.0

HiFi-UMI take_the_iodophor_out_of_the_storage_box__0100_533, left hand. A small brown bottle with a red cap stands in the open front half of a grey drawer box with a cream lid, on a white table at a
brick wall. The hand comes from the front left, closes on the red cap at 5.8 s (34.6 mm) and lifts the bottle out; the recording ends with it held up, leaning. The path is as recorded.
Measured from two pictures of the head camera and two of the wrist camera together: the table's height and corners (within 2 cm), the box's place and turn, the bottle and the vase (within 8 mm). Bottle and box were then moved
together by 19 mm so that the cap stands between the jaws, as it does in the film. Bottle, box and lid are the models of iodophor_out (the same products); this box is 12 mm deeper than there.
Guessed: the weights (bottle 130 g, box 620 g), the box's inside behind the lid, chairs, red case, the flowers' form, the rest of the room.
Third sim of this bottle in such a box, but with another room, table, side of approach and hand.
ready --physics: DOUBTFUL start 21/32 with the bottle + box off by 5 mm and 4 deg: the recorded jaws open only 49 mm for the 35 mm cap."""
import numpy as np

from engine.materials import loose

GROUND = -.74
MID, YAW = (-.127, .403), 23.3                             # the table
BOX = 30.1                                                 # the box's turn


def on(u, v, z=0.):
    """A place seen from the middle of the table."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [float(MID[0]+c*u-s*v), float(MID[1]+s*u+c*v), z]


scene = dict(
    title='Take the small bottle with the red cap out of the grey box and hold it up', task='hifi4_take_the_iodophor_out_of_the_storage_box__0100_533', exposure=.8,
    objects=[
        dict(name='bottle', model='iodophor', at=[-.144, .3936, .0044], yaw=215, **loose('plastic', .13)),
        dict(name='box', model=('storage_box', dict(depth=.2685, rgb=(.36, .37, .38), top_rgb=(.84, .82, .72))), at=[-.1815, .2710, .0002], yaw=BOX, **loose('plastic', .62)),
        dict(name='table', model=('white_desk', dict(size=(.875, .670))), at=on(0, 0), yaw=YAW),
        dict(name='flowers', model=('flower_pot', dict(r=.027, height=.095, blooms=12, bloom=.021, spread=.050, petal=(.62, .70, .90), eye=(.80, .84, .95), petals=6, pot=(.60, .84, .60))), at=on(.174, .250, .0002), yaw=0, **loose('glaze', .35)),
        dict(name='chair', model='office_chair', at=on(.80, -.05, GROUND), yaw=YAW-100),
        dict(name='chair2', model=('shell_chair', dict(rgb=(.16, .14, .11))), at=on(-.80, .02, GROUND), yaw=YAW+80),
        dict(name='case', model=('block', dict(size=(.24, .42, .42), rgb=(.62, .05, .05))), at=on(-1.30, .08, GROUND), yaw=YAW+15),
        dict(name='room', model=('work_hall', dict(floor='planks', back='brick', y1=.40)), at=on(0, 0), yaw=YAW),
    ],
    views=[dict(eye=(-.28, -.42, .55), target=(-.13, .40, .05), fov=50), dict(eye=(.55, .05, .50), target=(-.13, .40, .05), fov=50)],
)


def success(r):
    box = r.track('box')
    return dict(firm=np.ptp([r.local(r.frame('bottle', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005, lifted=r.points('bottle')[:, 2].min() > r.points('box')[:, 2].max(),
                held=np.linalg.norm(r.points('bottle')-r.frame('hand')[1], axis=1).min() < .03, quiet=r.speed('bottle') < .5, flowers_stay=r.tilt('flowers') < 30 and np.linalg.norm(r.track('flowers')[-1]-r.track('flowers')[0]) < .06, box_stays=r.tilt('box') < 30 and np.linalg.norm(box[-1]-box[0]) < .06)
